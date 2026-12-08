#!/usr/bin/env python3
"""TokaMark Per-Task Adaptation & Evaluation for IGNITE-MAST-v1-Small (v4 Backbone).

Standalone script (zero edits to tracked `src/` files) that reuses the exact official
TokaMark data loaders, continuous input adapters, hybrid readout heads, `masked_smooth_nrmse`,
`harness.score`, and sealed-test guard from `benchmark_v3.py`, while loading an
`IGNITEv4Model` checkpoint (e.g., `IGNITE-MAST-v1-Small`, 299M RMSNorm/QK-Norm/SwiGLU/RoPE).

Supports three adaptation modes:
  - `lora`:   Freeze pretrained v4 backbone weights; inject LoRA (qkv/proj/SwiGLU/act_cross)
              + train specialized continuous input adapters, actuator residual, and output heads.
  - `frozen`: Freeze pretrained v4 backbone weights completely (only `out_norm` + specialized
              input adapters & output readout heads trainable).
  - `full`:   Differential-LR full fine-tuning of the v4 backbone + specialized heads.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import csv
import dataclasses
import datetime
import hashlib
import json
import math
import os
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch import Tensor
from torch.nn.parallel import DistributedDataParallel as DDP

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from tokamak_foundation_model.ignite.mast.v3 import benchmark_v3 as bv3
from tokamak_foundation_model.ignite.mast.v3 import dynamics_v3 as dv3
from tokamak_foundation_model.ignite.mast.v3 import group5_tasks as g5
from tokamak_foundation_model.ignite.mast.v4 import dynamics_v4 as dv4
from tokamak_foundation_model.ignite.mast import paths

baselines = bv3.baselines
harness = bv3.harness
headroom_direct = bv3.headroom_direct
headroom_table = bv3.headroom_table
tasks = bv3.tasks

DEFAULT_V1_SMALL_CKPT = Path(
    "/models/intermediate/mast/v4_5ms/runs/v4_300m_discrete_matched/dynamics_step06000.pt"
)
DEFAULT_V4_ACT_STATS = Path("/models/intermediate/mast/v4_5ms/codecs/actuator_stats_v4.npz")
DEFAULT_V3_ACT_STATS = Path("/models/intermediate/mast/v3_5ms/codecs/actuator_stats_v3.npz")
CKPT_FORMAT_V4_ADAPT = "ignite_mast_v4_tokamark_adapt_v1"


def _load_actuator_mu_sd_v4_54(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Load real (54,) actuator mu/sd matching v4 pretraining; NEVER silently fall back to (0, 1)."""
    p = Path(path)
    if not p.is_file():
        if DEFAULT_V4_ACT_STATS.is_file():
            p = DEFAULT_V4_ACT_STATS
        elif DEFAULT_V3_ACT_STATS.is_file():
            p = DEFAULT_V3_ACT_STATS
        else:
            raise FileNotFoundError(
                f"Actuator stats file missing: {path} (checked {DEFAULT_V4_ACT_STATS} and {DEFAULT_V3_ACT_STATS})"
            )
    if p.suffix == ".npz":
        doc = np.load(p)
        mu = np.asarray(doc["mu"], dtype=np.float32)[:54]
        sd = np.asarray(doc["sd"], dtype=np.float32)[:54]
    else:
        mu, sd = bv3.load_actuator_mu_sd_v3(str(p))
        mu = np.asarray(mu, dtype=np.float32)[:54]
        sd = np.asarray(sd, dtype=np.float32)[:54]
    if mu.shape != (54,) or sd.shape != (54,) or float(sd.max()) < 100.0:
        raise ValueError(
            f"Invalid actuator stats loaded from {p}: shape={mu.shape}/{sd.shape}, sd_max={float(sd.max())}"
        )
    sd = np.where(np.isfinite(sd) & (sd > 1e-12), sd, 1.0).astype(np.float32)
    mu = np.where(np.isfinite(mu), mu, 0.0).astype(np.float32)
    return mu, sd


def _expand_acts_108_to_v4(acts_108: Tensor, target_act_dim: int) -> Tensor:
    """Map v3 packed actuators `(B, F, 108)` (`[vals_54, mask_54]`) into v4 packed layout.

    In v4 (`actuator_dim = 128`, `2 * 64`), indices `0..53` are 100% identical to v3 and
    indices `54..63` are the 10 extra Tier-1 channels (zero-filled with validity mask = 0).
    """
    if acts_108.shape[-1] == target_act_dim:
        return acts_108
    if acts_108.shape[-1] != 108 or target_act_dim < 108 or target_act_dim % 2 != 0:
        raise ValueError(f"Cannot map acts shape {tuple(acts_108.shape)} to target_act_dim={target_act_dim}")
    d_raw = target_act_dim // 2
    pad_raw = d_raw - 54
    vals = acts_108[..., :54]
    mask = acts_108[..., 54:]
    zeros = acts_108.new_zeros((*acts_108.shape[:-1], pad_raw))
    return torch.cat([vals, zeros, mask, zeros], dim=-1)


class LoRALinearV4(bv3.LoRALinearV3):
    """LoRA wrapper exposing `in_features` / `out_features` required by `_QKNormMHA`."""

    @property
    def in_features(self) -> int:
        return int(self.base.in_features)

    @property
    def out_features(self) -> int:
        return int(self.base.out_features)


def apply_lora_to_ignite_v4(
    model: dv4.IGNITEv4Model,
    *,
    rank: int = 32,
    alpha: float = 64.0,
    dropout: float = 0.05,
    train_heads: bool = False,
) -> None:
    """Freeze base v4 weights, wrap attention/SwiGLU/act_cross linears with LoRA, keep `out_norm` trainable."""
    for p in model.parameters():
        p.requires_grad_(False)
    for blk in model.blocks:
        blk.spatial.qkv = LoRALinearV4(blk.spatial.qkv, rank=rank, alpha=alpha, dropout=dropout)  # type: ignore[assignment]
        blk.spatial.proj = LoRALinearV4(blk.spatial.proj, rank=rank, alpha=alpha, dropout=dropout)  # type: ignore[assignment]
        blk.temporal.qkv = LoRALinearV4(blk.temporal.qkv, rank=rank, alpha=alpha, dropout=dropout)  # type: ignore[assignment]
        blk.temporal.proj = LoRALinearV4(blk.temporal.proj, rank=rank, alpha=alpha, dropout=dropout)  # type: ignore[assignment]
        blk.ffn.w1 = LoRALinearV4(blk.ffn.w1, rank=rank, alpha=alpha, dropout=dropout)  # type: ignore[assignment]
        blk.ffn.w2 = LoRALinearV4(blk.ffn.w2, rank=rank, alpha=alpha, dropout=dropout)  # type: ignore[assignment]
        blk.ffn.w3 = LoRALinearV4(blk.ffn.w3, rank=rank, alpha=alpha, dropout=dropout)  # type: ignore[assignment]
    if model.act_cross is not None:
        model.act_cross.q = LoRALinearV4(model.act_cross.q, rank=rank, alpha=alpha, dropout=dropout)  # type: ignore[assignment]
        model.act_cross.kv = LoRALinearV4(model.act_cross.kv, rank=rank, alpha=alpha, dropout=dropout)  # type: ignore[assignment]
        model.act_cross.o = LoRALinearV4(model.act_cross.o, rank=rank, alpha=alpha, dropout=dropout)  # type: ignore[assignment]
    for p in model.out_norm.parameters():
        p.requires_grad_(True)
    # Unfreeze small v4 conditioning embeddings (~0.4M params) so N(0, 0.02) norms are not drowned by input adapters
    for submod_name in ("pos_embed", "modality_embed"):
        submod = getattr(model.tok, submod_name, None)
        if submod is not None:
            for p in submod.parameters():
                p.requires_grad_(True)
    for submod_name in ("device_embed", "act_embed"):
        submod = getattr(model, submod_name, None)
        if submod is not None and (submod_name != "act_embed" or model.act_cross is not None):
            for p in submod.parameters():
                p.requires_grad_(True)
    if train_heads:
        for p in model.tok.heads.parameters():
            p.requires_grad_(True)


def freeze_ignite_v4_backbone(model: dv4.IGNITEv4Model) -> None:
    """Freeze all pretrained v4 weights except final `out_norm`."""
    for p in model.parameters():
        p.requires_grad_(False)
    for p in model.out_norm.parameters():
        p.requires_grad_(True)


class BenchmarkAdaptModelV4(nn.Module):
    """Per-task adapted `IGNITEv4Model` on exact 5 ms TokaMark windows."""

    def __init__(
        self,
        task: tasks.TaskSpec,
        cfg: bv3.BenchmarkAdaptConfigV3,
        *,
        use_ema_pretrained: bool = False,
        backbone_cfg_override: dv4.IGNITEv4Config | None = None,
    ) -> None:
        super().__init__()
        if cfg.ft_mode not in ("full", "lora", "frozen"):
            raise ValueError(f"ft_mode must be 'full', 'lora', or 'frozen', got {cfg.ft_mode!r}")

        self.task = task
        self.cfg = cfg
        self.geom = bv3.compute_task_frame_geometry_v3(task, history_s=cfg.history_s)
        active_mods = bv3.task_active_modalities_v3(task)

        grad_ckpt_mode = "full" if bool(cfg.grad_checkpointing) else "none"
        if backbone_cfg_override is not None:
            sub_cfg = dataclasses.replace(
                backbone_cfg_override,
                dropout=float(cfg.dropout),
                grad_ckpt_mode=grad_ckpt_mode,
            )
            self.backbone = dv4.IGNITEv4Model(sub_cfg)
        elif cfg.init == "pretrained":
            if not cfg.ckpt_path or not Path(cfg.ckpt_path).is_file():
                raise FileNotFoundError(f"Pretrained v4 checkpoint not found: {cfg.ckpt_path}")
            full_v4, _, _ = dv4.load_v4_checkpoint(
                cfg.ckpt_path,
                device="cpu",
                dropout=float(cfg.dropout),
                grad_ckpt_mode=grad_ckpt_mode,
                use_ema=bool(use_ema_pretrained),
            )
            self.backbone = full_v4.slice_modalities(active_mods)
            del full_v4
        else:
            raise ValueError("v4_tokamark_adapt requires init='pretrained' or backbone_cfg_override")

        if cfg.ft_mode == "lora":
            apply_lora_to_ignite_v4(
                self.backbone,
                rank=cfg.lora_rank,
                alpha=cfg.lora_alpha,
                dropout=cfg.lora_dropout,
                train_heads=False,
            )
        elif cfg.ft_mode == "frozen":
            freeze_ignite_v4_backbone(self.backbone)
        elif cfg.ft_mode == "full":
            # Pretraining token prediction heads are unused during TokaMark encode(); freeze for clean DDP
            if hasattr(self.backbone, "tok") and hasattr(self.backbone.tok, "heads"):
                for p in self.backbone.tok.heads.parameters():
                    p.requires_grad_(False)

        self.sub_cfg = self.backbone.cfg
        d_model = int(self.sub_cfg.d_model)

        mu_np, sd_np = _load_actuator_mu_sd_v4_54(cfg.actuator_stats_path)
        self.register_buffer("act_mu", torch.from_numpy(mu_np).to(torch.float32), persistent=True)
        self.register_buffer("act_sd", torch.from_numpy(sd_np).to(torch.float32), persistent=True)

        self._input_specs_by_mod: dict[str, list[tasks.SignalSpec]] = {}
        for s in task.inputs:
            self._input_specs_by_mod.setdefault(bv3.SIGNAL_TO_MODALITY_V3[s.name], []).append(s)

        self.input_adapters = nn.ModuleDict()
        for m_name, specs in self._input_specs_by_mod.items():
            if m_name == "magnetics_slow":
                self.input_adapters[m_name] = bv3._MagneticsSlow5msInputAdapter(specs, d_model)
            elif m_name in ("dalpha", "sxr_lower", "sxr_upper"):
                self.input_adapters[m_name] = bv3._FastTS5msInputAdapter(specs[0], self.geom.f_in, d_model)
            elif m_name in ("mirnov_cc", "mirnov_omv"):
                self.input_adapters[m_name] = bv3._Mirnov5msInputAdapter(specs[0], self.geom.f_in, d_model)
            elif m_name in ("thomson_te", "thomson_ne"):
                self.input_adapters[m_name] = bv3._Thomson5msInputAdapter(specs[0], d_model)
            elif m_name == "efit_shape_psi":
                self.input_adapters[m_name] = bv3._EFITShape5msInputAdapter(specs, d_model)
            else:
                raise ValueError(f"Unsupported input modality {m_name!r} for task {task.name}")

        self.act_res_proj: nn.Linear | None = None
        if cfg.use_act_residual and len(task.actuators) > 0:
            self.act_res_proj = bv3._zero_linear(
                nn.Linear(bv3._SUBFRAME_BINS_V3 * 2 * bv3._N_COMPACT_ACT, d_model)
            )

        self.output_heads = nn.ModuleDict()
        self._output_mod_map: dict[str, str] = {}
        self.last_valid_skip = nn.ParameterDict()
        in_names = {s.name for s in task.inputs}

        for s in task.outputs:
            m_name = bv3.SIGNAL_TO_MODALITY_V3[s.name]
            self._output_mod_map[s.name] = m_name
            self.output_heads[s.name] = bv3._SignalReadoutHeadV3(
                s, m_name, d_model, self.geom, task.n_out(s)
            )
            if cfg.use_last_valid_skip and (s.name in in_names and not self.geom.inverse):
                self.last_valid_skip[s.name] = nn.Parameter(
                    torch.ones((*s.values_shape, 1), dtype=torch.float32)
                )

    def _run_input_adapter(
        self,
        m_name: str,
        inputs_phys: Mapping[str, Tensor],
        inputs_std: Mapping[str, Tensor],
        b: int,
        n_frames: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tensor:
        adapter = self.input_adapters[m_name]
        if m_name in ("magnetics_slow", "efit_shape_psi"):
            return adapter(inputs_std, b, n_frames, device, dtype)
        sig_name = self._input_specs_by_mod[m_name][0].name
        if m_name in ("mirnov_cc", "mirnov_omv"):
            return adapter(inputs_phys[sig_name], n_frames=n_frames)
        return adapter(inputs_std[sig_name], n_frames=n_frames)

    def forward(
        self,
        inputs_phys: Mapping[str, Tensor],
        inputs_std: Mapping[str, Tensor],
        actuators_phys: Mapping[str, Tensor],
        last_valid_std: Mapping[str, Tensor] | None = None,
        *,
        future_obs_phys: Mapping[str, Tensor] | None = None,
        future_obs_std: Mapping[str, Tensor] | None = None,
    ) -> dict[str, Tensor]:
        ref = next(iter(inputs_std.values())) if inputs_std else next(iter(actuators_phys.values()))
        b = int(ref.shape[0])
        device = ref.device
        emb_dtype = self.backbone.tok.modality_embed.weight.dtype

        acts_108, subframe_feat = bv3.build_tokamark_actuator_tensor_v3(
            actuators_phys,
            self.task,
            f_in=self.geom.f_in,
            f_total=self.geom.f_total,
            mu_54=self.act_mu,
            sd_54=self.act_sd,
            batch_size=b,
            device=device,
            dtype=emb_dtype,
            return_subframe=(self.act_res_proj is not None),
            history_s=self.geom.history_s,
            inverse_zero_future_target=self.geom.inverse,
        )
        acts_v4 = _expand_acts_108_to_v4(acts_108, int(self.sub_cfg.actuator_dim))

        act_res: Tensor | None = None
        if self.act_res_proj is not None and subframe_feat is not None:
            act_res = self.act_res_proj(subframe_feat.to(self.act_res_proj.weight.dtype)).unsqueeze(2).to(emb_dtype)

        f_in = self.geom.f_in
        f_tot = self.geom.f_total

        code_part: dict[str, Tensor] = {}
        for m in self.sub_cfg.modalities:
            mask_ids = torch.full((b, f_tot, m.n_tok), m.mask_id, dtype=torch.long, device=device)
            base = self.backbone.tok.code_vectors(m.name, mask_ids)
            if m.name in self.input_adapters:
                has_hist = any(s.name in inputs_std for s in self._input_specs_by_mod[m.name])
                if has_hist:
                    res_in = self._run_input_adapter(
                        m.name, inputs_phys, inputs_std, b, f_in, device, emb_dtype
                    )
                    if f_in == f_tot:
                        base = base + res_in.to(base.dtype)
                    else:
                        pad_t = base.new_zeros((b, f_tot - f_in, m.n_tok, self.sub_cfg.d_model))
                        base = base + torch.cat([res_in.to(base.dtype), pad_t], dim=1)
            if act_res is not None:
                base = base + act_res
            code_part[m.name] = base

        h_full = self.backbone.encode(
            code_part,
            acts_v4,
            device_id=0,
            temporal_causal=(not bool(self.cfg.use_inverse_bidirectional)),
        )
        h = self.backbone.tok._strip_prefix(h_full)
        h_out = h[:, self.geom.f_out_start : self.geom.f_out_end, :, :]
        mod_slices = dict(
            zip(
                (m.name for m in self.sub_cfg.modalities),
                self.sub_cfg.modality_token_slices(),
            )
        )

        preds: dict[str, Tensor] = {}
        for s in self.task.outputs:
            m_name = self._output_mod_map[s.name]
            lo, hi = mod_slices[m_name]
            y = self.output_heads[s.name](h_out[:, :, lo:hi, :])
            if last_valid_std is not None and s.name in self.last_valid_skip and s.name in last_valid_std:
                lv = last_valid_std[s.name].float()
                lv_clean = torch.where(torch.isfinite(lv), lv, torch.zeros_like(lv))
                y = y + self.last_valid_skip[s.name].float().unsqueeze(0) * lv_clean.unsqueeze(-1)
            preds[s.name] = y
        return preds


def _save_v4_adapt_ckpt(
    path: Path,
    model: BenchmarkAdaptModelV4,
    cfg: bv3.BenchmarkAdaptConfigV3,
    task: tasks.TaskSpec,
    *,
    step: int,
    val_nrmse: float,
    raw_model: BenchmarkAdaptModelV4 | None = None,
    opt: torch.optim.Optimizer | None = None,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    payload: dict[str, Any] = {
        "format": CKPT_FORMAT_V4_ADAPT,
        "state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "cfg": asdict(cfg),
        "backbone_cfg": model.sub_cfg.to_dict(),
        "task": task.name,
        "step": int(step),
        "val_nrmse": float(val_nrmse),
        "val_shots": int(cfg.val_shots),
    }
    if raw_model is not None:
        payload["model_state"] = {k: v.detach().cpu() for k, v in raw_model.state_dict().items()}
    if opt is not None:
        payload["opt_state"] = opt.state_dict()
    torch.save(payload, tmp)
    tmp.replace(path)
    return path


def _compat_load_state_dict(model: BenchmarkAdaptModelV4, state: dict[str, Tensor]) -> None:
    """Load adapt checkpoint state cleanly even if legacy (64,) vs (54,) act_mu/act_sd buffers differ."""
    st = dict(state)
    for k in ("act_mu", "act_sd"):
        if k in st and hasattr(model, k):
            tgt = getattr(model, k)
            if isinstance(tgt, Tensor) and st[k].shape != tgt.shape:
                if st[k].numel() >= tgt.numel():
                    st[k] = st[k][: tgt.numel()].to(dtype=tgt.dtype)
    model.load_state_dict(st, strict=True)


def load_v4_adapt_model(
    task: tasks.TaskSpec,
    ckpt_path: Path | str,
    device: str | torch.device = "cpu",
) -> tuple[BenchmarkAdaptModelV4, bv3.BenchmarkAdaptConfigV3, dict[str, Any]]:
    saved = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
    if saved.get("format") != CKPT_FORMAT_V4_ADAPT:
        raise ValueError(f"Expected format {CKPT_FORMAT_V4_ADAPT!r}, got {saved.get('format')!r}")
    cfg = bv3.BenchmarkAdaptConfigV3(**saved["cfg"])
    bcfg = dv4.IGNITEv4Config.from_dict(saved["backbone_cfg"])
    model = BenchmarkAdaptModelV4(task, cfg, backbone_cfg_override=bcfg)
    _compat_load_state_dict(model, saved["state"])
    return model.to(device).eval(), cfg, saved


def _init_ddp_if_needed(device: str | torch.device) -> tuple[int, int, int, torch.device]:
    """Return (rank, world_size, local_rank, dev). Initializes NCCL DDP when launched via torchrun."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        torch.cuda.set_device(local_rank)
        if not dist.is_initialized():
            dist.init_process_group(
                backend="nccl",
                timeout=datetime.timedelta(minutes=90),
                device_id=torch.device(f"cuda:{local_rank}"),
            )
        dev = torch.device(f"cuda:{local_rank}")
        return rank, world_size, local_rank, dev
    return 0, 1, 0, torch.device(device)


def train_adapt_v4(
    task_name: str,
    cfg: bv3.BenchmarkAdaptConfigV3,
    out_dir: Path | str,
    *,
    device: str | torch.device = "cuda:0",
    num_workers: int = 8,
    use_ema_pretrained: bool = False,
    resume_adapt_ckpt: str = "",
    force: bool = False,
) -> Path:
    rank, world_size, local_rank, dev = _init_ddp_if_needed(device)
    is_main = (rank == 0)

    out_path = Path(out_dir)
    if is_main:
        out_path = paths.prepare_write_root(out_path)
    if world_size > 1:
        dist.barrier()
    best_path = out_path / "best.pt"
    last_path = out_path / "last.pt"
    if is_main and best_path.exists() and not force and not resume_adapt_ckpt:
        raise FileExistsError(f"{best_path} exists; pass --force 1 to overwrite")

    task = bv3.load_benchmark_task_v3(task_name)
    # BUG FIX #1: Always resolve history_s to match model.geom.history_s so data loader & actuator alignment match!
    if not task.markovian and cfg.history_s is None:
        _geom = bv3.compute_task_frame_geometry_v3(task, history_s=None)
        cfg = replace(cfg, history_s=float(_geom.history_s))
    if is_main:
        dv3.save_json_atomic(
            {"task": task.name, "cfg": asdict(cfg), "format": CKPT_FORMAT_V4_ADAPT, "world_size": world_size},
            out_path / "config.json",
            indent=2,
        )
    torch.manual_seed(cfg.seed + rank * 1009)
    np.random.seed(cfg.seed + rank * 1009)

    model = BenchmarkAdaptModelV4(task, cfg, use_ema_pretrained=use_ema_pretrained).to(dev)
    start_step = 0
    best_nrmse = math.inf
    r_saved: dict[str, Any] | None = None
    if resume_adapt_ckpt:
        r_saved = torch.load(Path(resume_adapt_ckpt), map_location="cpu", weights_only=False)
        _compat_load_state_dict(model, r_saved.get("model_state", r_saved["state"]))
        start_step = int(r_saved.get("step", 0))
        saved_vs = r_saved.get("val_shots", r_saved.get("cfg", {}).get("val_shots"))
        if saved_vs is not None and int(saved_vs) == int(cfg.val_shots):
            best_nrmse = float(r_saved.get("val_nrmse", math.inf))
        else:
            best_nrmse = math.inf
        if is_main:
            print(
                f"[v4_adapt] RESUMED from {resume_adapt_ckpt} at step={start_step} "
                f"(best_val={best_nrmse:.4f}, opt_state={'opt_state' in r_saved})",
                flush=True,
            )

    n_tot = sum(p.numel() for p in model.parameters()) / 1e6
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    per_rank_bs = max(1, int(cfg.batch_size) // world_size)
    cfg_rank = replace(cfg, batch_size=per_rank_bs, seed=cfg.seed + rank * 1009 + start_step * 7919)
    if is_main:
        print(
            f"[v4_adapt] {task.name} ft_mode={cfg.ft_mode} total={n_tot:.1f}M trainable={n_tr:.2f}M "
            f"world_size={world_size} per_gpu_bs={per_rank_bs} global_bs={per_rank_bs * world_size}x{cfg.accum_steps} "
            f"steps={start_step}->{cfg.max_steps} history_s={cfg.history_s} skip={cfg.use_last_valid_skip} "
            f"bidir={bool(cfg.use_inverse_bidirectional)} "
            f"wd={cfg.weight_decay:.3g} bb_lr={cfg.backbone_lr:.1e} hd_lr={cfg.head_lr:.1e} loss={cfg.loss_type}",
            flush=True,
        )

    ema = copy.deepcopy(model).eval().requires_grad_(False)
    if r_saved is not None:
        _compat_load_state_dict(ema, r_saved["state"])
    train_model: nn.Module = model
    if world_size > 1:
        train_model = DDP(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=(not bool(cfg.grad_checkpointing)),
            static_graph=bool(cfg.grad_checkpointing),
        )

    opt = bv3._build_adapt_optimizer(model, cfg)  # type: ignore[arg-type]
    if r_saved is not None and "opt_state" in r_saved:
        try:
            opt.load_state_dict(r_saved["opt_state"])
        except Exception as exc:
            if is_main:
                print(f"[v4_adapt] WARN: could not restore opt_state ({exc}); using fresh optimizer", flush=True)
    r_saved = None
    params = [p for p in model.parameters() if p.requires_grad]
    accum_steps = max(1, int(cfg.accum_steps))
    loss_type = str(cfg.loss_type or "smooth_nrmse")

    log_path = out_path / "train_log.csv"
    if is_main and not (resume_adapt_ckpt and log_path.exists()):
        with log_path.open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(["step", "train_loss", "val_nrmse", "seconds"])

    def _validate(step_idx: int) -> float:
        assert ema is not None
        if is_main:
            bv3.validate_split_hygiene_v3("val_select", role="select")
        val_shots = bv3._evenly_spaced_shots(tasks.split_shots("val_select"), int(cfg.val_shots))
        pred = bv3._blind_to_targets_any(bv3.make_adapt_predict_fn_v3(ema, task, dev))  # type: ignore[arg-type]
        if world_size == 1:
            res = harness.score(
                task,
                pred,
                out_path / "val" / f"step_{step_idx:06d}",
                split="val_select",
                shots=val_shots,
                history_s=model.geom.history_s if not task.markovian else None,
                num_workers=num_workers,
                batch_size=max(128, cfg.batch_size),
            )
            return float(res.task_nrmse)
        from tokamark.evaluator import WindowMetricsAccumulator, compute_metrics
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        my_shots = val_shots[rank::world_size]
        acc = WindowMetricsAccumulator(task=task.name)
        if my_shots:
            batches = harness.iter_windows(
                task,
                my_shots,
                test_mode=True,
                history_s=model.geom.history_s if not task.markovian else None,
                num_workers=max(2, min(4, len(my_shots))),
                batch_size=64,
            )
            for batch in batches:
                predictions = pred(batch)
                checked = {
                    name: harness._check_prediction(name, predictions.get(name), target)
                    for name, target in batch.targets.items()
                }
                n = len(batch.shot_ids)
                for name, target in batch.targets.items():
                    acc.add_batch(
                        y_target=target.astype(np.float64).reshape(n, -1),
                        y_pred=checked[name].astype(np.float64).reshape(n, -1),
                        shot_ids=batch.shot_ids,
                        window_indices=batch.window_indices,
                        feature_name=name,
                    )
        local_df = acc.to_dataframe()
        gathered: list[Any] = [None] * world_size
        dist.all_gather_object(gathered, local_df)
        val_score = math.nan
        if is_main:
            dfs = [g for g in gathered if g is not None and len(g) > 0]
            merged_acc = WindowMetricsAccumulator(task=task.name)
            merged_acc._chunks = dfs
            val_dir = paths.prepare_write_root(out_path / "val" / f"step_{step_idx:06d}")
            table = compute_metrics(
                task=task.name,
                output_dir=val_dir,
                window_metrics_accumulator=merged_acc,
                save_shot_metrics=True,
                save_task_metrics=True,
            )
            val_score = float(table.loc[task.name, "NRMSE_mean"])
        dist.barrier()
        return val_score

    stream = bv3._iter_train_batches_endless(task, cfg_rank, num_workers=max(2, num_workers // world_size))
    started = time.monotonic()
    win_loss, win_n = 0.0, 0
    steps_run = 0

    for step in range(start_step + 1, int(cfg.max_steps) + 1):
        mult = bv3._adapt_lr_mult(step - 1, cfg)
        for pg in opt.param_groups:
            pg["lr"] = pg["base_lr"] * mult

        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        finite = True
        for acc_i in range(accum_steps):
            batch = next(stream)
            in_phys, in_std, act_phys, lv_std, tgt_std, fut_phys, fut_std = bv3._batch_to_tensors_v3(
                batch, task, dev, include_targets=True
            )
            train_model.train()
            sync_ctx = (
                train_model.no_sync()
                if (world_size > 1 and acc_i < accum_steps - 1 and not bool(cfg.grad_checkpointing))
                else contextlib.nullcontext()
            )
            with sync_ctx:
                with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                    pred_std = train_model(
                        in_phys, in_std, act_phys, lv_std,
                        future_obs_phys=fut_phys, future_obs_std=fut_std,
                    )
                if loss_type == "smooth_nrmse":
                    loss = bv3.masked_smooth_nrmse(pred_std, tgt_std, huber_delta=float(cfg.huber_delta))
                else:
                    loss = headroom_direct.masked_mse(pred_std, tgt_std)
                lv = float(loss.detach())
                if not math.isfinite(lv):
                    finite = False
                else:
                    (loss / float(accum_steps)).backward()
                    step_loss += lv / float(accum_steps)

        if world_size > 1:
            fin_t = torch.tensor(1 if finite else 0, device=dev, dtype=torch.int32)
            dist.all_reduce(fin_t, op=dist.ReduceOp.MIN)
            finite = bool(fin_t.item() == 1)

        if finite:
            gn = float(torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip))
            if math.isfinite(gn):
                opt.step()
                win_loss += step_loss
                win_n += 1
            else:
                opt.zero_grad(set_to_none=True)
        else:
            opt.zero_grad(set_to_none=True)

        if ema is not None:
            bv3._update_ema(ema, model, min(cfg.ema_decay, (1 + step) / (10 + step)))
        steps_run += 1

        if is_main and (steps_run == 1 or step % 200 == 0):
            elapsed_s = max(time.monotonic() - started, 1e-6)
            print(
                f"[v4_adapt] {task.name} ({cfg.ft_mode}, {world_size}GPU) step={step}/{cfg.max_steps} "
                f"loss={win_loss / max(win_n, 1):.5f} lr={opt.param_groups[0]['lr']:.2e} "
                f"({steps_run / elapsed_s:.2f} step/s, elapsed={elapsed_s:.1f}s)",
                flush=True,
            )

        if (cfg.val_every > 0 and step % cfg.val_every == 0) or step == cfg.max_steps:
            val_nrmse = _validate(step)
            if is_main:
                elapsed_s = time.monotonic() - started
                with log_path.open("a", newline="", encoding="utf-8") as f:
                    csv.writer(f).writerow([step, win_loss / max(win_n, 1), val_nrmse, f"{elapsed_s:.1f}"])
                _save_v4_adapt_ckpt(
                    last_path, ema, cfg, task, step=step, val_nrmse=val_nrmse, raw_model=model, opt=opt
                )
                improved = math.isfinite(val_nrmse) and val_nrmse < best_nrmse
                if improved:
                    best_nrmse = val_nrmse
                    _save_v4_adapt_ckpt(best_path, ema, cfg, task, step=step, val_nrmse=val_nrmse)
                print(
                    f"[v4_adapt] {task.name} ({cfg.ft_mode}, {world_size}GPU) VAL step={step}/{cfg.max_steps} "
                    f"val_select_nrmse={val_nrmse:.4f} best={best_nrmse:.4f}"
                    f"{' *BEST*' if improved else ''} (elapsed={elapsed_s:.1f}s)",
                    flush=True,
                )
                win_loss, win_n = 0.0, 0
            if world_size > 1:
                dist.barrier()

    return best_path


def eval_adapt_v4(
    task_name: str,
    ckpt_path: Path | str,
    out_dir: Path | str,
    *,
    split: str = "val_report",
    allow_sealed_test: bool = False,
    device: str | torch.device = "cuda:0",
    num_workers: int = 8,
    batch_size: int = 128,
    max_shots: int = 0,
    shard_idx: int = 0,
    num_shards: int = 1,
) -> dict[str, Any]:
    import pickle
    import pandas as pd
    from tokamark.evaluator import WindowMetricsAccumulator, aggregate_windows_metrics, compute_metrics

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    own_pg = False
    if world_size > 1:
        if not dist.is_initialized():
            torch.cuda.set_device(local_rank)
            dist.init_process_group(
                backend="nccl",
                timeout=datetime.timedelta(minutes=90),
                device_id=torch.device(f"cuda:{local_rank}"),
            )
            own_pg = True
        dev = torch.device(f"cuda:{local_rank}")
    else:
        dev = torch.device(device)
    is_main = (rank == 0)

    task = bv3.load_benchmark_task_v3(task_name)
    model, cfg, saved = load_v4_adapt_model(task, ckpt_path, dev)
    mode_tag = f"v4_adapt_{cfg.ft_mode}"
    if is_main:
        bv3.check_sealed_test_guard(
            split,
            task_name=task.name,
            mode=mode_tag,
            allow_sealed_test=allow_sealed_test,
        )
    if world_size > 1:
        dist.barrier()

    out_path = paths.prepare_write_root(Path(out_dir)) if is_main else Path(out_dir)
    shots = list(tasks.split_shots(split))
    if max_shots > 0 and max_shots < len(shots):
        idx = np.linspace(0, len(shots) - 1, int(max_shots), dtype=int)
        shots = [shots[int(i)] for i in dict.fromkeys(idx.tolist())]
    if int(num_shards) > 1:
        shots = shots[int(shard_idx)::int(num_shards)]
    pred_fn = bv3._blind_to_targets_any(bv3.make_adapt_predict_fn_v3(model, task, dev))  # type: ignore[arg-type]

    if world_size == 1:
        res = harness.score(
            task,
            pred_fn,
            out_path / f"eval_{split}",
            split=split,
            shots=shots,
            history_s=model.geom.history_s if not task.markovian else None,
            num_workers=min(int(num_workers), max(1, len(shots))),
            batch_size=int(batch_size),
        )
        per_shot_vals = res.per_shot["NRMSE"].dropna().to_numpy(dtype=np.float64)
        ci_lo, ci_hi = headroom_table.bootstrap_ci(per_shot_vals)
        record = {
            "task": task.name,
            "split": split,
            "mode": mode_tag,
            "ckpt_path": str(ckpt_path),
            "pretrained_ckpt": str(cfg.ckpt_path),
            "step": int(saved["step"]),
            "val_select_nrmse": float(saved["val_nrmse"]),
            "nrmse": float(res.task_nrmse),
            "ci_lo": float(ci_lo),
            "ci_hi": float(ci_hi),
            "n_shots": int(len(res.per_shot)),
            "n_windows": int(res.n_windows),
            "per_signal": [
                {"feature_name": str(r.feature_name), "nrmse": float(r.NRMSE)}
                for r in res.per_signal.itertuples(index=False)
            ],
        }
        dv3.save_json_atomic(record, out_path / "score.json", indent=2)
        print(
            f"[v4_adapt_eval] {task.name} ({cfg.ft_mode}, {split}): "
            f"NRMSE={record['nrmse']:.4f} [{record['ci_lo']:.4f}, {record['ci_hi']:.4f}] "
            f"(shots={record['n_shots']}, windows={record['n_windows']})",
            flush=True,
        )
        return record

    # Exact multi-GPU shot-sharded evaluation (100% mathematically identical to harness.score)
    my_shots = shots[rank::world_size]
    t0 = time.monotonic()
    acc = WindowMetricsAccumulator(task=task.name)
    seen: set[tuple[int, int]] = set()
    if my_shots:
        batches = harness.iter_windows(
            task,
            my_shots,
            test_mode=True,
            history_s=model.geom.history_s if not task.markovian else None,
            num_workers=min(int(num_workers), max(1, len(my_shots))),
            batch_size=int(batch_size),
        )
        for batch in batches:
            pairs = list(zip(batch.shot_ids.tolist(), batch.window_indices.tolist()))
            if len(set(pairs)) != len(pairs) or seen.intersection(pairs):
                raise ValueError(f"task {task.name}: duplicate (shot, window) pair on rank {rank}")
            predictions = pred_fn(batch)
            checked = {
                name: harness._check_prediction(name, predictions.get(name), target)
                for name, target in batch.targets.items()
            }
            n = len(batch.shot_ids)
            for name, target in batch.targets.items():
                acc.add_batch(
                    y_target=target.astype(np.float64).reshape(n, -1),
                    y_pred=checked[name].astype(np.float64).reshape(n, -1),
                    shot_ids=batch.shot_ids,
                    window_indices=batch.window_indices,
                    feature_name=name,
                )
            seen.update(pairs)
    local_df = acc.to_dataframe()
    print(
        f"[v4_adapt_eval] rank {rank}/{world_size} {task.name} ({split}) finished "
        f"{len(my_shots)} shots / {len(seen)} windows in {time.monotonic() - t0:.1f}s",
        flush=True,
    )
    gathered: list[Any] = [None] * world_size
    dist.all_gather_object(gathered, (local_df, len(seen)))

    record: dict[str, Any] = {}
    if is_main:
        dfs = [g[0] for g in gathered if g[0] is not None and len(g[0]) > 0]
        total_windows = sum(int(g[1]) for g in gathered)
        if int(num_shards) > 1:
            shard_df = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()
            shard_file = out_path / f"shard_{int(shard_idx)}_of_{int(num_shards)}.pkl"
            payload = {
                "task": task.name,
                "split": split,
                "mode": mode_tag,
                "ckpt_path": str(ckpt_path),
                "pretrained_ckpt": str(cfg.ckpt_path),
                "step": int(saved["step"]),
                "val_select_nrmse": float(saved["val_nrmse"]),
                "shard_idx": int(shard_idx),
                "num_shards": int(num_shards),
                "world_size": int(world_size),
                "n_windows": int(total_windows),
                "df": shard_df,
            }
            with shard_file.open("wb") as f:
                pickle.dump(payload, f)
            print(
                f"[v4_adapt_eval] SAVED SHARD {shard_idx}/{num_shards} {task.name} ({split}, {world_size}GPU): "
                f"windows={total_windows}, rows={len(shard_df)}, elapsed={time.monotonic() - t0:.1f}s -> {shard_file}",
                flush=True,
            )
            record = {"shard_file": str(shard_file), "n_windows": int(total_windows)}
        else:
            if not dfs:
                raise ValueError(f"task {task.name}: no windows were scored across {world_size} ranks")
            merged_acc = WindowMetricsAccumulator(task=task.name)
            merged_acc._chunks = dfs
            eval_out_dir = paths.prepare_write_root(out_path / f"eval_{split}")
            table = compute_metrics(
                task=task.name,
                output_dir=eval_out_dir,
                window_metrics_accumulator=merged_acc,
                save_shot_metrics=True,
                save_task_metrics=True,
            )
            task_nrmse = float(table.loc[task.name, "NRMSE_mean"])
            signals = table.drop(index=task.name)["NRMSE_mean"]
            if not np.isfinite(task_nrmse):
                raise RuntimeError(f"task {task.name}: TokaMark task score is not finite ({task_nrmse})")
            per_signal = pd.DataFrame({"feature_name": signals.index.astype(str), "NRMSE": signals.to_numpy()})
            _, shots_table, _ = aggregate_windows_metrics(merged_acc.to_dataframe())
            per_shot = pd.DataFrame({"shot_id": shots_table.index.to_numpy(), "NRMSE": shots_table["NRMSE"].to_numpy()})
            shot_mean = float(per_shot["NRMSE"].mean())
            if not abs(shot_mean - task_nrmse) <= 1e-9 * max(1.0, abs(task_nrmse)):
                raise RuntimeError(f"task {task.name}: shot_mean {shot_mean} != task_nrmse {task_nrmse}")
            per_shot_vals = per_shot["NRMSE"].dropna().to_numpy(dtype=np.float64)
            ci_lo, ci_hi = headroom_table.bootstrap_ci(per_shot_vals)
            record = {
                "task": task.name,
                "split": split,
                "mode": mode_tag,
                "ckpt_path": str(ckpt_path),
                "pretrained_ckpt": str(cfg.ckpt_path),
                "step": int(saved["step"]),
                "val_select_nrmse": float(saved["val_nrmse"]),
                "nrmse": float(task_nrmse),
                "ci_lo": float(ci_lo),
                "ci_hi": float(ci_hi),
                "n_shots": int(len(per_shot)),
                "n_windows": int(total_windows),
                "eval_world_size": int(world_size),
                "per_signal": [
                    {"feature_name": str(r.feature_name), "nrmse": float(r.NRMSE)}
                    for r in per_signal.itertuples(index=False)
                ],
            }
            dv3.save_json_atomic(record, out_path / "score.json", indent=2)
            print(
                f"[v4_adapt_eval] {task.name} ({cfg.ft_mode}, {split}, {world_size}GPU): "
                f"NRMSE={record['nrmse']:.4f} [{record['ci_lo']:.4f}, {record['ci_hi']:.4f}] "
                f"(shots={record['n_shots']}, windows={record['n_windows']}, elapsed={time.monotonic() - t0:.1f}s)",
                flush=True,
            )
    dist.barrier()
    if own_pg:
        dist.destroy_process_group()
    return record


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="TokaMark Adaptation for IGNITE-MAST-v1-Small (v4 backbone)")
    p.add_argument("--mode", choices=["train", "eval", "train_and_eval"], required=True)
    p.add_argument("--task", required=True)
    p.add_argument("--ckpt", default=str(DEFAULT_V1_SMALL_CKPT), help="Pretrained v4 checkpoint (for train)")
    p.add_argument("--adapt_ckpt", default="", help="Trained adapt best.pt (for eval)")
    p.add_argument("--resume_adapt_ckpt", default="", help="Resume adapt training from last.pt/best.pt (supports multi-GPU DDP!)")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--ft_mode", choices=["lora", "frozen", "full"], default="lora")
    p.add_argument("--lora_rank", type=int, default=32)
    p.add_argument("--lora_alpha", type=float, default=64.0)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--history_s", type=float, default=-1.0, help="<=0 means None (task default)")
    p.add_argument("--max_steps", type=int, default=6000)
    p.add_argument("--warmup_steps", type=int, default=300)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--accum_steps", type=int, default=1)
    p.add_argument("--backbone_lr", type=float, default=3e-4)
    p.add_argument("--head_lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=0.02)
    p.add_argument("--use_last_valid_skip", type=int, default=-1, help="-1=auto (False for task_4-5/spectrograms), 0=False, 1=True")
    p.add_argument("--bidirectional", type=int, default=0, help="1=bidirectional temporal attention across history + known future actuators + masked target queries")
    p.add_argument("--shuffle_pool_factor", type=int, default=16)
    p.add_argument("--loss_type", choices=["smooth_nrmse", "mse"], default="smooth_nrmse")
    p.add_argument("--huber_delta", type=float, default=4.0)
    p.add_argument("--val_every", type=int, default=1000)
    p.add_argument("--val_shots", type=int, default=100)
    p.add_argument("--eval_split", default="val_report")
    p.add_argument("--allow_sealed_test", action="store_true")
    p.add_argument("--eval_batch_size", type=int, default=128)
    p.add_argument("--max_shots", type=int, default=0, help="Optional shot cap for non-test sanity checks")
    p.add_argument("--shard_idx", type=int, default=0, help="Multi-node eval shard index (0..num_shards-1)")
    p.add_argument("--num_shards", type=int, default=1, help="Total multi-node eval shards")
    p.add_argument("--grad_checkpointing", type=int, default=0)
    p.add_argument("--use_ema_pretrained", type=int, default=0)
    p.add_argument("--actuator_stats_path", default=str(DEFAULT_V4_ACT_STATS))
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--num_workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--force", type=int, default=0)
    args = p.parse_args(argv)

    if int(args.use_last_valid_skip) < 0:
        _tk = bv3.load_benchmark_task_v3(args.task)
        use_lv_skip = not (
            _tk.name == "task_4-5" or any(s.name in tasks.SPECTROGRAM_SIGNALS for s in _tk.outputs)
        )
    else:
        use_lv_skip = bool(int(args.use_last_valid_skip))

    cfg = bv3.BenchmarkAdaptConfigV3(
        init="pretrained",
        ckpt_path=str(args.ckpt),
        actuator_stats_path=str(args.actuator_stats_path),
        ft_mode=str(args.ft_mode),
        readout_mode="hybrid",
        lora_rank=int(args.lora_rank),
        lora_alpha=float(args.lora_alpha),
        lora_dropout=float(args.lora_dropout),
        dropout=float(args.dropout),
        history_s=(None if float(args.history_s) <= 0.0 else float(args.history_s)),
        max_steps=int(args.max_steps),
        warmup_steps=int(args.warmup_steps),
        batch_size=int(args.batch_size),
        accum_steps=int(args.accum_steps),
        backbone_lr=float(args.backbone_lr),
        head_lr=float(args.head_lr),
        weight_decay=float(args.weight_decay),
        use_last_valid_skip=bool(use_lv_skip),
        use_inverse_bidirectional=bool(int(args.bidirectional)),
        shuffle_pool_factor=int(args.shuffle_pool_factor),
        loss_type=str(args.loss_type),
        huber_delta=float(args.huber_delta),
        val_every=int(args.val_every),
        val_shots=int(args.val_shots),
        grad_checkpointing=bool(args.grad_checkpointing),
        use_compile=False,
        seed=int(args.seed),
    )

    if args.mode in ("train", "train_and_eval"):
        best_p = train_adapt_v4(
            args.task,
            cfg,
            args.out_dir,
            device=args.device,
            num_workers=int(args.num_workers),
            use_ema_pretrained=bool(args.use_ema_pretrained),
            resume_adapt_ckpt=str(args.resume_adapt_ckpt),
            force=bool(args.force),
        )
        if args.mode == "train_and_eval":
            eval_dev = f"cuda:{os.environ.get('LOCAL_RANK', '0')}" if int(os.environ.get("WORLD_SIZE", "1")) > 1 else args.device
            eval_adapt_v4(
                args.task,
                best_p,
                Path(args.out_dir) / f"eval_{args.eval_split}",
                split=args.eval_split,
                allow_sealed_test=bool(args.allow_sealed_test),
                device=eval_dev,
                num_workers=int(args.num_workers),
                batch_size=int(args.eval_batch_size),
                max_shots=int(args.max_shots),
            )
        if dist.is_initialized():
            dist.barrier()
            dist.destroy_process_group()
    else:
        ckpt = Path(args.adapt_ckpt) if args.adapt_ckpt else (Path(args.out_dir) / "best.pt")
        eval_adapt_v4(
            args.task,
            ckpt,
            Path(args.out_dir) / f"eval_{args.eval_split}",
            split=args.eval_split,
            allow_sealed_test=bool(args.allow_sealed_test),
            device=args.device,
            num_workers=int(args.num_workers),
            batch_size=int(args.eval_batch_size),
            max_shots=int(args.max_shots),
            shard_idx=int(args.shard_idx),
            num_shards=int(args.num_shards),
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
