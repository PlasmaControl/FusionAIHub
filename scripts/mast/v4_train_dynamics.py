#!/usr/bin/env python3
"""Train IGNITE FAIR-MAST v4 (5 ms, up to ~1B params) dynamics model (16-GPU NVLink ready).

Multi-node launch example (4 nodes x 4 NVL72 GPUs = 16 GPUs over node0-3):
    torchrun --nnodes=4 --nproc_per_node=4 --rdzv_backend=c10d \\
        --rdzv_endpoint=172.25.231.20:29500 \\
        scripts/mast/v4_train_dynamics.py \\
        --preset v4_1b --optimizer muon --lr_schedule wsd --lr 5e-4 \\
        --grad_ckpt 0 --preload_ram 1 --compile 1 --fp8 1 --ema 1 \\
        --batch_size 2 --accum_steps 4 --steps 12000 \\
        --out_dir /models/intermediate/mast/v4_5ms/runs/v4_1b
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
import math
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

from tokamak_foundation_model.ignite.mast.v4 import dynamics_v4 as dv4
from tokamak_foundation_model.ignite.mast.v4.muon import build_v4_optimizer


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="IGNITE FAIR-MAST v4 (5 ms, 1B-scale) Phase-B dynamics trainer",
        add_help=True,
    )
    p.add_argument("--cache_dir", default=str(dv4.DEFAULT_CACHE_DIR))
    p.add_argument("--out_dir", required=True)
    p.add_argument("--ddp_backend", default="auto", choices=("auto", "nccl", "gloo"))
    p.add_argument("--force_cpu", type=int, default=0)
    p.add_argument(
        "--preset",
        default="v4_1b",
        choices=("custom", "smoke_d512", "d1024_L16", "d1024_L24", "v4_1b"),
    )

    # Architecture (used when --preset custom)
    p.add_argument("--d_model", type=int, default=1536)
    p.add_argument("--depth", type=int, default=24)
    p.add_argument("--n_heads", type=int, default=24)
    p.add_argument("--ffn_mult", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--grad_ckpt", default="0", choices=("0", "1", "none", "full", "selective"))
    p.add_argument("--act_cross_attn", type=int, default=1)
    p.add_argument("--actuator_dim", type=int, default=0, help="0 = auto-detect from first cached shot or 128")
    p.add_argument("--rope_base", type=float, default=10000.0)
    p.add_argument("--tau_char_s", type=float, default=0.050)
    p.add_argument("--device_name", default="mast", choices=tuple(dv4.DEVICE_ID_MAP.keys()))
    p.add_argument("--window_frames", type=int, default=dv4.TRAIN_FRAMES)
    p.add_argument("--use_termination_head", type=int, default=1)
    p.add_argument("--term_loss_weight", type=float, default=0.1)
    p.add_argument("--z_loss_weight", type=float, default=1e-4)

    # Performance & precision
    p.add_argument("--compile", type=int, default=0)
    p.add_argument("--fp8", type=int, default=0, help="TorchAO rowwise FP8 on blocks.* (graceful BF16 fallback)")
    p.add_argument("--amp_bf16", type=int, default=1)
    p.add_argument("--preload_ram", type=int, default=1)
    p.add_argument("--bucket_cap_mb", type=int, default=64)

    # Optimization, WSD schedule & EMA
    p.add_argument("--optimizer", default="muon", choices=("muon", "adamw"))
    p.add_argument("--lr_schedule", default="wsd", choices=("wsd", "cosine"))
    p.add_argument("--steps", type=int, default=12_000)
    p.add_argument("--max_steps", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=2)
    p.add_argument("--accum_steps", type=int, default=4)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--min_lr_ratio", type=float, default=0.0)
    p.add_argument("--warmup_steps", type=int, default=600)
    p.add_argument("--decay_steps", type=int, default=-1, help="-1 = 20%% of total steps")
    p.add_argument("--decay_shape", default="sqrt", choices=("sqrt", "linear", "cosine"))
    p.add_argument("--beta1", type=float, default=0.9)
    p.add_argument("--beta2", type=float, default=0.95)
    p.add_argument("--weight_decay", type=float, default=0.05, help="Muon decoupled weight decay")
    p.add_argument("--adamw_weight_decay", type=float, default=0.01)
    p.add_argument(
        "--head_weight_decay_json",
        default="",
        help="Optional JSON dict of per-modality decoupled WD applied to tok.heads.<m>.weight right after optimizer.step(), e.g. '{\"dalpha\":0.5,\"hxr_disruption\":0.5}'",
    )
    p.add_argument("--muon_momentum", type=float, default=0.95)
    p.add_argument("--muon_ns_steps", type=int, default=5)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--ema", type=int, default=1)
    p.add_argument("--ema_decay", type=float, default=0.999)
    p.add_argument("--ema_every", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)

    # Scheduled sampling & masking
    p.add_argument("--ss_final_frac", type=float, default=0.75)
    p.add_argument("--ss_ramp_steps", type=int, default=2000)
    p.add_argument("--ss_prob", type=float, default=0.5, help="Probability of running SS on a microbatch")
    p.add_argument("--p_k0_zero", type=float, default=0.15)
    p.add_argument("--p_k0_one", type=float, default=0.25)
    p.add_argument("--k0_hist_min", type=int, default=4)
    p.add_argument("--k0_hist_max", type=int, default=60)
    p.add_argument("--p_mod_subset_drop", type=float, default=0.30)
    p.add_argument("--p_act_subset_mask", type=float, default=0.30)
    p.add_argument("--act_drop_p", type=float, default=0.10)
    p.add_argument("--p_group5_inverse", type=float, default=0.10)
    p.add_argument("--p_full_target_mask", type=float, default=0.0)
    p.add_argument("--dirichlet_alpha", type=float, default=0.0)
    p.add_argument("--p_consec_block_mask", type=float, default=0.0)
    p.add_argument("--use_mode_embed", type=int, default=0)
    p.add_argument("--n_reg_tokens", type=int, default=0, help="Learnable register tokens per frame (Darcet et al. 2024)")
    p.add_argument("--p_bidir_mode", type=float, default=0.0)
    p.add_argument("--label_smoothing", type=float, default=0.0)
    p.add_argument("--mirnov_label_smoothing", type=float, default=0.05)
    p.add_argument("--fastts_label_smoothing", type=float, default=0.0)
    p.add_argument(
        "--per_mod_label_smoothing_json",
        default="",
        help="Optional JSON dict of training-only per-modality label smoothing overrides, e.g. '{\"dalpha\":0.05,\"hxr_disruption\":0.05}' (never applied in validation)",
    )
    p.add_argument("--mod_weights_preset", default="default", choices=("default", "fpp_balanced"))
    p.add_argument("--mod_weights_json", default="")
    p.add_argument(
        "--exclude_modalities",
        default="",
        help="Comma-separated modality names to exclude at load time (zero re-caching), e.g. efit_scalars,efit_shape_psi,eq_profiles,summary_extra",
    )

    # Data & hygiene
    p.add_argument("--oversample_parquet", default="")
    p.add_argument("--no_oversample", action="store_true")
    p.add_argument("--train_cap", type=int, default=0)
    p.add_argument("--window_sample", default="live", choices=("live", "first"))
    p.add_argument("--val_window_sample", default="first", choices=("live", "first"))

    # Checkpointing & logging
    p.add_argument("--log_every", type=int, default=50)
    p.add_argument("--val_every", type=int, default=1000)
    p.add_argument("--val_windows", type=int, default=32)
    p.add_argument("--val_gen_k0", type=int, default=20)
    p.add_argument("--ckpt_every", type=int, default=1000)
    p.add_argument("--snapshot_every", type=int, default=1000)
    p.add_argument("--resume", default="")
    p.add_argument("--warm_start", default="")
    p.add_argument("--eval_only", type=int, default=0, help="If 1, run pure-CE validation and exit")
    return p


def _parse_grad_ckpt_mode(val: str) -> str:
    s = str(val).strip().lower()
    if s in ("0", "none", "false"):
        return "none"
    if s in ("1", "full", "true"):
        return "full"
    if s == "selective":
        return "selective"
    raise ValueError(f"Unsupported --grad_ckpt {val!r}")


def _compute_lr(
    step: int,
    total_steps: int,
    base_lr: float,
    *,
    schedule: str,
    warmup_steps: int,
    decay_steps: int | None,
    min_lr_ratio: float,
    decay_shape: str,
) -> float:
    if schedule == "wsd":
        return dv4.wsd_lr(
            step,
            total_steps,
            base_lr,
            warmup_steps=warmup_steps,
            decay_steps=decay_steps,
            min_lr_ratio=min_lr_ratio,
            decay_shape=decay_shape,
        )
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * float(step + 1) / float(warmup_steps)
    denom = max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, float(step - warmup_steps) / float(denom)))
    cos_val = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (float(min_lr_ratio) + (1.0 - float(min_lr_ratio)) * cos_val)


def maybe_enable_fp8(model: torch.nn.Module, *, enable: bool, is_main: bool = True) -> bool:
    """Apply TorchAO rowwise FP8 to ``blocks.*`` linears with graceful BF16 fallback."""
    if not enable:
        return False
    first_p = next(model.parameters(), None)
    if first_p is None or not first_p.is_cuda:
        if is_main:
            warnings.warn(
                "[v4_train_dynamics] --fp8 1 requested on non-CUDA device; falling back to FP32/BF16.",
                RuntimeWarning,
                stacklevel=2,
            )
        return False
    try:
        from torchao.float8 import Float8LinearConfig, convert_to_float8_training  # type: ignore[import-not-found]
    except Exception as exc:
        if is_main:
            warnings.warn(
                f"[v4_train_dynamics] TorchAO FP8 unavailable ({exc}); falling back cleanly to BF16.",
                RuntimeWarning,
                stacklevel=2,
            )
        return False

    def _module_filter_fn(mod: torch.nn.Module, fqn: str) -> bool:
        return (
            isinstance(mod, torch.nn.Linear)
            and fqn.startswith("blocks.")
            and (mod.in_features % 16 == 0)
            and (mod.out_features % 16 == 0)
        )

    fp8_cfg = Float8LinearConfig.from_recipe_name("rowwise")
    convert_to_float8_training(model, config=fp8_cfg, module_filter_fn=_module_filter_fn)
    if is_main:
        print("[v4_train_dynamics] Enabled TorchAO rowwise FP8 on blocks.* Linear layers.", flush=True)
    return True


def _move_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    out: dict[str, Any] = {
        "shots": batch["shots"],
        "device_id": batch["device_id"].to(device, non_blocking=True),
        "codes": {k: v.to(device, non_blocking=True) for k, v in batch["codes"].items()},
        "soft_hi_weight": {
            k: v.to(device, non_blocking=True) for k, v in batch["soft_hi_weight"].items()
        },
        "actuators": batch["actuators"].to(device, non_blocking=True),
        "live": batch["live"].to(device, non_blocking=True),
        "present": batch["present"].to(device, non_blocking=True),
        "phase_id": batch["phase_id"].to(device, non_blocking=True),
        "hazard_target": batch["hazard_target"].to(device, non_blocking=True),
        "hazard_mask": batch["hazard_mask"].to(device, non_blocking=True),
        "ttd_targets": batch["ttd_targets"].to(device, non_blocking=True),
    }
    if "premasked" in batch:
        pm = batch["premasked"]
        out["premasked"] = {
            "masked_codes": {k: v.to(device, non_blocking=True) for k, v in pm["masked_codes"].items()},
            "masked_soft_hi_weight": {
                k: v.to(device, non_blocking=True) for k, v in pm["masked_soft_hi_weight"].items()
            },
            "target_mask": {k: v.to(device, non_blocking=True) for k, v in pm["target_mask"].items()},
            "actuators": pm["actuators"].to(device, non_blocking=True),
            "act_null": pm["act_null"].to(device, non_blocking=True),
            "k0_per_sample": pm["k0_per_sample"].to(device, non_blocking=True),
        }
    return out


def _detect_actuator_dim(cache_dir: Path, train_shots: list[str], requested: int) -> int:
    if requested > 0:
        return int(requested)
    if train_shots:
        sample = torch.load(cache_dir / f"{train_shots[0]}.pt", map_location="cpu", weights_only=False)
        if "actuators" in sample:
            return int(sample["actuators"].shape[-1])
    return dv4.ACTUATOR_DIM_V4


@torch.no_grad()
def _run_validation(
    raw_model: dv4.IGNITEv4Model,
    val_loader: DataLoader,
    mod_weights: dict[str, float],
    mask_cfg: dv4.V4MaskConfig,
    ddp: dv4.DDPContextV4,
    *,
    max_windows: int,
    gen_k0: int,
    use_bf16: bool,
    ema: dv4.ModelEMAV4 | None = None,
) -> tuple[float, dict[str, float], float, dict[str, float]]:
    raw_model.eval()
    ctx_mgr = ema.apply_to(raw_model) if ema is not None else contextlib.nullcontext()
    gen = torch.Generator(device=ddp.device).manual_seed(1234 + ddp.rank)
    amp_enabled = bool(use_bf16 and ddp.device.type == "cuda")
    # Disable training label smoothing during validation so CE is exact NLL in nats
    eval_mask_cfg = dataclasses.replace(mask_cfg, label_smoothing=0.0, per_mod_label_smoothing={})

    masked_losses: list[float] = []
    gen_losses: list[float] = []
    mod_names = [m.name for m in raw_model.cfg.modalities]
    masked_pm: dict[str, list[float]] = {k: [] for k in mod_names}
    gen_pm: dict[str, list[float]] = {k: [] for k in mod_names}
    seen = 0

    with ctx_mgr:
        for raw_batch in val_loader:
            batch = _move_batch(raw_batch, ddp.device)
            bsz = int(batch["actuators"].shape[0])
            with torch.autocast(device_type=ddp.device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                pm_m: dict[str, float] = {}
                m_out_m: dict[str, torch.Tensor] = {}
                l_m = raw_model.training_loss(
                    batch["codes"],
                    batch["actuators"],
                    soft_hi_weight=batch["soft_hi_weight"],
                    present=batch["present"],
                    live=batch["live"],
                    mod_weights=mod_weights,
                    ss_frac=0.0,
                    mask_cfg=eval_mask_cfg,
                    generator=gen,
                    per_modality=pm_m,
                    ratio_override=0.5,
                    history_frames_override=0,
                    device_id=batch["device_id"],
                    phase_id=batch["phase_id"],
                    hazard_target=batch["hazard_target"],
                    hazard_mask=batch["hazard_mask"],
                    ttd_targets=batch["ttd_targets"],
                    term_loss_weight=0.0,
                    z_loss_weight=0.0,
                    metrics_out=m_out_m,
                )
                ce_m = float(m_out_m["ce_loss"].detach()) if "ce_loss" in m_out_m else float(l_m.detach())
                masked_losses.append(ce_m)
                for k, v in pm_m.items():
                    if k in masked_pm and math.isfinite(float(v)):
                        masked_pm[k].append(float(v))

                n_fr = int(batch["actuators"].shape[1])
                k0_eff = min(max(1, int(gen_k0)), max(1, n_fr - 1)) if n_fr > 1 else 0
                pm_g: dict[str, float] = {}
                m_out_g: dict[str, torch.Tensor] = {}
                l_g = raw_model.training_loss(
                    batch["codes"],
                    batch["actuators"],
                    soft_hi_weight=batch["soft_hi_weight"],
                    present=batch["present"],
                    live=batch["live"],
                    mod_weights=mod_weights,
                    ss_frac=0.0,
                    mask_cfg=eval_mask_cfg,
                    generator=gen,
                    per_modality=pm_g,
                    ratio_override=1.0,
                    history_frames_override=k0_eff,
                    device_id=batch["device_id"],
                    phase_id=batch["phase_id"],
                    hazard_target=batch["hazard_target"],
                    hazard_mask=batch["hazard_mask"],
                    ttd_targets=batch["ttd_targets"],
                    term_loss_weight=0.0,
                    z_loss_weight=0.0,
                    metrics_out=m_out_g,
                )
                ce_g = float(m_out_g["ce_loss"].detach()) if "ce_loss" in m_out_g else float(l_g.detach())
                gen_losses.append(ce_g)
                for k, v in pm_g.items():
                    if k in gen_pm and math.isfinite(float(v)):
                        gen_pm[k].append(float(v))

            seen += bsz
            if max_windows > 0 and seen >= max_windows:
                break

    val_sum = float(np.sum(masked_losses)) if masked_losses else 0.0
    gen_sum = float(np.sum(gen_losses)) if gen_losses else 0.0
    n_local = float(len(masked_losses))

    if ddp.world_size > 1 and dist.is_initialized():
        # All-reduce scalar CE sums/counts AND per-modality CE sums/counts across ALL DDP ranks
        n_m = len(mod_names)
        buf = torch.zeros((4, max(1, n_m)), device=ddp.device, dtype=torch.float64)
        for idx_m, mk in enumerate(mod_names):
            buf[0, idx_m] = float(np.sum(masked_pm[mk])) if masked_pm[mk] else 0.0
            buf[1, idx_m] = float(len(masked_pm[mk]))
            buf[2, idx_m] = float(np.sum(gen_pm[mk])) if gen_pm[mk] else 0.0
            buf[3, idx_m] = float(len(gen_pm[mk]))
        stats = torch.tensor([val_sum, gen_sum, n_local], device=ddp.device, dtype=torch.float64)
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        dist.all_reduce(buf, op=dist.ReduceOp.SUM)
        denom = float(stats[2].item())
        val_loss = float(stats[0].item()) / denom if denom > 0.0 else float("nan")
        gen_loss = float(stats[1].item()) / denom if denom > 0.0 else float("nan")
        val_permod = {
            mk: float(buf[0, idx_m].item()) / float(buf[1, idx_m].item())
            for idx_m, mk in enumerate(mod_names)
            if float(buf[1, idx_m].item()) > 0.0
        }
        gen_permod = {
            mk: float(buf[2, idx_m].item()) / float(buf[3, idx_m].item())
            for idx_m, mk in enumerate(mod_names)
            if float(buf[3, idx_m].item()) > 0.0
        }
    else:
        val_loss = val_sum / n_local if n_local > 0.0 else float("nan")
        gen_loss = gen_sum / n_local if n_local > 0.0 else float("nan")
        val_permod = {k: float(np.mean(v)) for k, v in masked_pm.items() if v}
        gen_permod = {k: float(np.mean(v)) for k, v in gen_pm.items() if v}

    raw_model.train()
    return val_loss, val_permod, gen_loss, gen_permod


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, sort_keys=False) + "\n")


class _TrainingLossWrapper(torch.nn.Module):
    """Wraps ``IGNITEv4Model.training_loss`` as ``forward()`` so ``DDP(static_graph=True)`` overlaps all-reduce."""

    def __init__(self, inner: dv4.IGNITEv4Model) -> None:
        super().__init__()
        self.inner = inner

    def forward(self, **kwargs: Any) -> torch.Tensor:
        return self.inner.training_loss(**kwargs)


def run(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    ddp = dv4.init_ddp_v4(args.ddp_backend, force_cpu=bool(int(args.force_cpu)))
    cache_dir = Path(args.cache_dir)
    out_dir = Path(args.out_dir)
    total_steps = int(args.max_steps) if args.max_steps is not None else int(args.steps)
    grad_ckpt_mode = _parse_grad_ckpt_mode(args.grad_ckpt)

    if (cache_dir / "_codec_manifest.json").is_file():
        modalities = dv4.modality_specs_from_v4_manifest(cache_dir)
    else:
        modalities = dv4.CANONICAL_MODALITIES_V4

    excluded_mods = dv4.parse_exclude_modalities(args.exclude_modalities)
    if excluded_mods:
        modalities = dv4.filter_modality_specs(modalities, excluded_mods)
        if ddp.is_main:
            print(
                f"[v4_train] Excluded {len(excluded_mods)} modalities: {list(excluded_mods)} -> "
                f"active={len(modalities)} modalities, S={sum(m.n_tok for m in modalities)} tok/f",
                flush=True,
            )

    if ddp.is_main:
        out_dir.mkdir(parents=True, exist_ok=True)

    train_shots, val_shots, _test_held_out = dv4.resolve_v4_split(
        cache_dir,
        out_dir=out_dir if ddp.is_main else None,
        train_cap=int(args.train_cap),
        write=ddp.is_main,
        log=print if ddp.is_main else None,
    )
    if not train_shots:
        raise RuntimeError(f"No cached train shots found in {cache_dir}")

    act_dim = _detect_actuator_dim(cache_dir, train_shots, int(args.actuator_dim))
    dev_id_int = dv4.DEVICE_ID_MAP[str(args.device_name).strip().lower()]

    common_overrides = dict(
        modalities=modalities,
        excluded_modalities=excluded_mods,
        dropout=float(args.dropout),
        grad_ckpt_mode=grad_ckpt_mode,
        dt_s=dv4.DT_FRAME_S,
        rope_base=float(args.rope_base),
        rope_t_ref_s=dv4.DT_FRAME_S,
        tau_char_s=float(args.tau_char_s),
        actuator_dim=act_dim,
        act_cross_attn=bool(int(args.act_cross_attn)),
        default_device_id=dev_id_int,
        use_mode_embed=bool(int(args.use_mode_embed)),
        n_reg_tokens=int(args.n_reg_tokens),
        use_termination_head=bool(int(args.use_termination_head)),
        z_loss_weight=float(args.z_loss_weight),
        ss_ramp_final_frac=float(args.ss_final_frac),
        ss_ramp_steps=int(args.ss_ramp_steps),
        train_frames=int(args.window_frames),
    )
    if args.preset == "custom":
        cfg = dv4.IGNITEv4Config(
            d_model=int(args.d_model),
            depth=int(args.depth),
            n_heads=int(args.n_heads),
            ffn_mult=int(args.ffn_mult),
            **common_overrides,
        )
    else:
        cfg = dv4.IGNITEv4Config.from_preset(args.preset, **common_overrides)

    per_mod_ls = {
        "mirnov_omv": float(args.mirnov_label_smoothing),
        "mirnov_cc": float(args.mirnov_label_smoothing),
    }
    if float(args.fastts_label_smoothing) > 0.0:
        for _fm in ("dalpha", "sxr_upper", "sxr_lower", "sxr_tangential"):
            per_mod_ls[_fm] = float(args.fastts_label_smoothing)
    if str(args.per_mod_label_smoothing_json).strip():
        _extra_ls = json.loads(str(args.per_mod_label_smoothing_json).strip())
        if not isinstance(_extra_ls, dict):
            raise ValueError("--per_mod_label_smoothing_json must be a JSON object")
        for _k, _v in _extra_ls.items():
            per_mod_ls[str(_k)] = float(_v)
    mask_cfg = dv4.V4MaskConfig(
        p_k0_zero=float(args.p_k0_zero),
        p_k0_one=float(args.p_k0_one),
        k0_hist_min=int(args.k0_hist_min),
        k0_hist_max=int(args.k0_hist_max),
        p_mod_subset_drop=float(args.p_mod_subset_drop),
        p_act_subset_mask=float(args.p_act_subset_mask),
        act_drop_p=float(args.act_drop_p),
        p_group5_inverse=float(args.p_group5_inverse),
        p_full_target_mask=float(args.p_full_target_mask),
        dirichlet_alpha=float(args.dirichlet_alpha),
        p_consec_block_mask=float(args.p_consec_block_mask),
        label_smoothing=float(args.label_smoothing),
        per_mod_label_smoothing=per_mod_ls,
    )
    bidir_mask_cfg = dv4.V4MaskConfig(
        p_k0_zero=1.0,
        p_k0_one=0.0,
        k0_hist_min=int(args.k0_hist_min),
        k0_hist_max=int(args.k0_hist_max),
        p_mod_subset_drop=float(args.p_mod_subset_drop),
        p_act_subset_mask=float(args.p_act_subset_mask),
        act_drop_p=float(args.act_drop_p),
        p_group5_inverse=0.50,
        p_full_target_mask=float(args.p_full_target_mask),
        dirichlet_alpha=float(args.dirichlet_alpha),
        p_consec_block_mask=0.0,
        label_smoothing=float(args.label_smoothing),
        per_mod_label_smoothing=per_mod_ls,
    )
    mod_weights = dv4.resolve_mod_weights_v4(
        args.mod_weights_json, [m.name for m in cfg.modalities], preset=args.mod_weights_preset
    )
    head_wd_map: dict[str, float] = {}
    if str(args.head_weight_decay_json).strip():
        _hwd_obj = json.loads(str(args.head_weight_decay_json).strip())
        if not isinstance(_hwd_obj, dict):
            raise ValueError("--head_weight_decay_json must be a JSON object")
        _valid_mods = {m.name for m in cfg.modalities}
        for _k, _v in _hwd_obj.items():
            if str(_k) not in _valid_mods:
                raise ValueError(f"Unknown modality {_k!r} in --head_weight_decay_json")
            _fv = float(_v)
            if _fv < 0.0:
                raise ValueError(f"Negative head weight decay {_fv} for {_k!r}")
            if _fv > 0.0:
                head_wd_map[str(_k)] = _fv

    oversample_weights = None
    if not args.no_oversample:
        cand_pq = (
            Path(args.oversample_parquet)
            if str(args.oversample_parquet).strip()
            else cache_dir / "tokeye_elm_oversample.parquet"
        )
        oversample_weights = dv4.load_oversample_weights(cand_pq)

    torch.manual_seed(int(args.seed) + ddp.rank)
    np.random.seed(int(args.seed) + ddp.rank)

    raw_model = dv4.IGNITEv4Model(cfg).to(ddp.device)
    fp8_active = maybe_enable_fp8(raw_model, enable=bool(int(args.fp8)), is_main=ddp.is_main)

    optimizer = build_v4_optimizer(
        raw_model,
        optimizer_type=args.optimizer,
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
        adamw_weight_decay=float(args.adamw_weight_decay),
        beta1=float(args.beta1),
        beta2=float(args.beta2),
        muon_momentum=float(args.muon_momentum),
        muon_ns_steps=int(args.muon_ns_steps),
    )

    ema: dv4.ModelEMAV4 | None = (
        dv4.ModelEMAV4(raw_model, decay=float(args.ema_decay), update_every=int(args.ema_every))
        if bool(int(args.ema))
        else None
    )

    start_step = 0
    resume_path = str(args.resume).strip()
    warm_start_path = str(args.warm_start).strip()
    if resume_path:
        ckpt = torch.load(Path(resume_path), map_location="cpu", weights_only=False)
        raw_model.load_state_dict(ckpt["model"], strict=True)
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
            # Re-apply CLI weight decay so --resume never silently reverts to checkpoint WD.
            if hasattr(optimizer, "muon") and getattr(optimizer, "muon", None) is not None:
                for _pg in optimizer.muon.param_groups:
                    _pg["weight_decay"] = float(args.weight_decay)
            if hasattr(optimizer, "adamw") and getattr(optimizer, "adamw", None) is not None:
                for _pg in optimizer.adamw.param_groups:
                    if float(_pg.get("weight_decay", 0.0)) > 0.0:
                        _pg["weight_decay"] = float(args.adamw_weight_decay)
            elif not hasattr(optimizer, "muon"):
                for _pg in optimizer.param_groups:
                    if float(_pg.get("weight_decay", 0.0)) > 0.0:
                        _pg["weight_decay"] = float(args.adamw_weight_decay)
        if ema is not None and "ema" in ckpt:
            ema.load_state_dict(ckpt["ema"])
        start_step = int(ckpt.get("step", 0))
        if ddp.is_main:
            _drop_mods = [m.p for m in raw_model.modules() if isinstance(m, torch.nn.Dropout)]
            _wds = [float(pg.get("weight_decay", 0.0)) for pg in optimizer.param_groups]
            print(
                f"[v4_train_dynamics] resumed from {resume_path} at step {start_step} | "
                f"cfg.dropout={cfg.dropout} (nn.Dropout modules={len(_drop_mods)}, "
                f"p_set={sorted(set(_drop_mods))}) | active_wds={_wds} | "
                f"train_per_mod_ls={per_mod_ls}",
                flush=True,
            )
    elif warm_start_path:
        ckpt = torch.load(Path(warm_start_path), map_location="cpu", weights_only=False)
        raw_model.load_state_dict(ckpt["model"], strict=False)
        if ddp.is_main:
            print(f"[v4_train_dynamics] warm-started weights from {warm_start_path}", flush=True)

    train_module: torch.nn.Module = _TrainingLossWrapper(raw_model)
    if bool(int(args.compile)):
        train_module = torch.compile(train_module, fullgraph=False)  # type: ignore[assignment]

    if ddp.world_size > 1 and dist.is_initialized():
        ddp_kwargs: dict[str, Any] = {
            "gradient_as_bucket_view": True,
            "static_graph": int(args.accum_steps) == 1,
            "bucket_cap_mb": int(args.bucket_cap_mb),
        }
        if ddp.device.type == "cuda":
            ddp_kwargs["device_ids"] = [ddp.local_rank]
            ddp_kwargs["output_device"] = ddp.local_rank
        train_module = DDP(train_module, **ddp_kwargs)

    if ddp.is_main:
        n_params = sum(p.numel() for p in raw_model.parameters())
        cfg_doc = {
            "format": "ignite_mast_v4",
            "preset": args.preset,
            "model_cfg": cfg.to_dict(),
            "mask_cfg": {
                "p_k0_zero": mask_cfg.p_k0_zero,
                "p_k0_one": mask_cfg.p_k0_one,
                "k0_hist_min": mask_cfg.k0_hist_min,
                "k0_hist_max": mask_cfg.k0_hist_max,
                "p_mod_subset_drop": mask_cfg.p_mod_subset_drop,
                "p_act_subset_mask": mask_cfg.p_act_subset_mask,
                "act_drop_p": mask_cfg.act_drop_p,
                "p_group5_inverse": mask_cfg.p_group5_inverse,
                "label_smoothing": mask_cfg.label_smoothing,
                "per_mod_label_smoothing": mask_cfg.per_mod_label_smoothing,
            },
            "mod_weights": mod_weights,
            "n_params": int(n_params),
            "optimizer": args.optimizer,
            "lr_schedule": args.lr_schedule,
            "grad_ckpt_mode": grad_ckpt_mode,
            "fp8_active": fp8_active,
            "compile": bool(int(args.compile)),
            "preload_ram": bool(int(args.preload_ram)),
            "ema": bool(int(args.ema)),
            "steps": total_steps,
            "start_step": start_step,
            "batch_size": int(args.batch_size),
            "accum_steps": int(args.accum_steps),
            "world_size": ddp.world_size,
            "effective_batch": int(args.batch_size) * ddp.world_size * int(args.accum_steps),
            "ddp_backend": ddp.backend,
            "lr": float(args.lr),
            "dropout": float(cfg.dropout),
            "ss_final_frac": float(args.ss_final_frac),
            "ss_prob": float(args.ss_prob),
            "ss_ramp_steps": int(args.ss_ramp_steps),
            "weight_decay": float(args.weight_decay),
            "adamw_weight_decay": float(args.adamw_weight_decay),
            "head_weight_decay": head_wd_map,
            "seed": int(args.seed),
            "val_windows": int(args.val_windows),
            "val_gen_k0": int(args.val_gen_k0),
            "warmup_steps": int(args.warmup_steps),
            "decay_steps": None if int(args.decay_steps) < 0 else int(args.decay_steps),
            "n_train_shots": len(train_shots),
            "n_val_shots": len(val_shots),
            "test_held_out": True,
        }
        dv4.save_json_atomic(cfg_doc, out_dir / "config.json", indent=2)
        print(
            f"[v4_train_dynamics] {n_params / 1e6:.2f}M params | preset={args.preset} "
            f"d={cfg.d_model} L={cfg.depth} H={cfg.n_heads} | S={cfg.tokens_per_frame} tok/f | "
            f"opt={args.optimizer} sched={args.lr_schedule} ckpt={grad_ckpt_mode} fp8={fp8_active} "
            f"ram={bool(int(args.preload_ram))} | world={ddp.world_size} ({ddp.backend}) | "
            f"eff_bs={cfg_doc['effective_batch']}",
            flush=True,
        )

    train_ds = dv4.V4FrameCodeDataset(
        cache_dir,
        train_shots,
        cfg.modalities,
        window_frames=cfg.train_frames,
        use_live=True,
        mask_absent=True,
        window_sample=args.window_sample,
        oversample_weights=oversample_weights,
        preload_ram=bool(int(args.preload_ram)),
        device_id=dev_id_int,
        seed=int(args.seed),
    )
    train_collator = dv4.V4TrainingCollator(
        cfg, mask_cfg=mask_cfg, sample_masks=True, seed=int(args.seed) + 1009 * (ddp.rank + 1)
    )
    train_sampler = (
        DistributedSampler(
            train_ds, num_replicas=ddp.world_size, rank=ddp.rank, shuffle=True, drop_last=False
        )
        if ddp.world_size > 1
        else None
    )
    nw = int(args.num_workers)
    train_loader = DataLoader(
        train_ds,
        batch_size=int(args.batch_size),
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=nw,
        collate_fn=train_collator,
        pin_memory=(ddp.device.type == "cuda"),
        persistent_workers=(nw > 0),
        prefetch_factor=(4 if nw > 0 else None),
        drop_last=False,
    )

    val_loader: DataLoader | None = None
    if val_shots:
        val_rng = np.random.default_rng(int(args.seed) + 777)
        val_shots_eval = [val_shots[i] for i in val_rng.permutation(len(val_shots))]
        val_ds = dv4.V4FrameCodeDataset(
            cache_dir,
            val_shots_eval,
            cfg.modalities,
            window_frames=cfg.train_frames,
            use_live=True,
            mask_absent=True,
            window_sample=args.val_window_sample,
            preload_ram=bool(int(args.preload_ram)),
            device_id=dev_id_int,
            seed=int(args.seed) + 777,
        )
        val_collator = dv4.V4TrainingCollator(cfg, mask_cfg=mask_cfg, sample_masks=False)
        val_sampler = (
            DistributedSampler(
                val_ds, num_replicas=ddp.world_size, rank=ddp.rank, shuffle=False, drop_last=False
            )
            if ddp.world_size > 1
            else None
        )
        val_nw = min(nw, 2)
        val_loader = DataLoader(
            val_ds,
            batch_size=min(int(args.batch_size), max(1, len(val_ds))),
            shuffle=False,
            sampler=val_sampler,
            num_workers=val_nw,
            collate_fn=val_collator,
            pin_memory=(ddp.device.type == "cuda"),
        )

    if bool(int(args.eval_only)):
        assert val_loader is not None, "--eval_only requires validation shots"
        val_ce, val_pm, gen_ce, gen_pm = _run_validation(
            raw_model,
            val_loader,
            mod_weights,
            mask_cfg,
            ddp,
            max_windows=int(args.val_windows),
            gen_k0=int(args.val_gen_k0),
            use_bf16=bool(int(args.amp_bf16)),
            ema=ema,
        )
        if ddp.is_main:
            eval_doc = {
                "step": int(start_step),
                "val_ce": val_ce,
                "gen_ce": gen_ce,
                "val_permod": val_pm,
                "gen_permod": gen_pm,
                "val_windows": int(args.val_windows),
                "val_gen_k0": int(args.val_gen_k0),
                "label_smoothing_in_eval": 0.0,
            }
            dv4.save_json_atomic(eval_doc, out_dir / "eval_only_metrics.json", indent=2)
            print(f"[v4_eval_only] step={start_step} val_ce={val_ce:.4f} gen_ce={gen_ce:.4f}", flush=True)
        if ddp.world_size > 1 and dist.is_initialized():
            dist.barrier()
            dist.destroy_process_group()
        return 0

    amp_enabled = bool(int(args.amp_bf16) and ddp.device.type == "cuda")
    accum_steps = max(1, int(args.accum_steps))
    decay_steps_arg = None if int(args.decay_steps) < 0 else int(args.decay_steps)
    train_gen = torch.Generator(device=ddp.device).manual_seed(int(args.seed) + 2027 * (ddp.rank + 1))
    ss_rng = np.random.default_rng(int(args.seed) + 3037)

    epoch = 0
    data_iter = iter(train_loader)
    hist_path = out_dir / "loss_history.jsonl"
    best_val_loss = float("inf")
    bidir_rng = np.random.default_rng(int(args.seed) + 4099)
    bidir_cpu_gen = torch.Generator(device="cpu").manual_seed(int(args.seed) + 5101 + ddp.rank)
    p_bidir = float(args.p_bidir_mode)
    train_module.train()

    for step in range(start_step + 1, total_steps + 1):
        t0 = time.monotonic()
        lr_now = _compute_lr(
            step - 1,
            total_steps,
            float(args.lr),
            schedule=args.lr_schedule,
            warmup_steps=int(args.warmup_steps),
            decay_steps=decay_steps_arg,
            min_lr_ratio=float(args.min_lr_ratio),
            decay_shape=args.decay_shape,
        )
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now
        ss_now = round(raw_model.ss_fraction(step - 1) * 20.0) / 20.0

        optimizer.zero_grad(set_to_none=True)
        loss_acc = 0.0
        ce_acc = 0.0
        z_acc = 0.0
        term_acc = 0.0

        for micro_i in range(accum_steps):
            try:
                raw_batch = next(data_iter)
            except StopIteration:
                epoch += 1
                train_ds.set_epoch(epoch)
                if train_sampler is not None:
                    train_sampler.set_epoch(epoch)
                data_iter = iter(train_loader)
                raw_batch = next(data_iter)

            is_bidir_micro = p_bidir > 0.0 and float(bidir_rng.random()) < p_bidir
            if is_bidir_micro:
                # Precompute bidir masks on CPU before H2D transfer -> zero CUDA sync & zero torch.compile graph breaks!
                mb_b = dv4.sample_v4_training_masks(
                    raw_batch["codes"],
                    raw_batch["actuators"],
                    cfg,
                    soft_hi_weight=raw_batch.get("soft_hi_weight"),
                    mask_cfg=bidir_mask_cfg,
                    generator=bidir_cpu_gen,
                )
                raw_batch = dict(raw_batch)
                raw_batch["premasked"] = {
                    "masked_codes": mb_b.masked_codes,
                    "masked_soft_hi_weight": mb_b.masked_soft_hi_weight,
                    "target_mask": mb_b.target_mask,
                    "actuators": mb_b.actuators,
                    "act_null": mb_b.act_null,
                    "k0_per_sample": mb_b.k0_per_sample,
                }
            batch = _move_batch(raw_batch, ddp.device)
            use_ss_micro = (not is_bidir_micro) and ss_now > 0.0 and float(ss_rng.random()) < float(args.ss_prob)
            sync_ctx = (
                train_module.no_sync()
                if isinstance(train_module, DDP) and (micro_i < accum_steps - 1)
                else contextlib.nullcontext()
            )
            metrics_out: dict[str, torch.Tensor] = {}
            with sync_ctx:
                with torch.autocast(
                    device_type=ddp.device.type, dtype=torch.bfloat16, enabled=amp_enabled
                ):
                    loss = train_module(
                        codes=batch["codes"],
                        actuators=batch["actuators"],
                        soft_hi_weight=batch["soft_hi_weight"],
                        present=batch["present"],
                        live=batch["live"],
                        mod_weights=mod_weights,
                        ss_frac=ss_now if use_ss_micro else 0.0,
                        mask_cfg=bidir_mask_cfg if is_bidir_micro else mask_cfg,
                        premasked=batch.get("premasked"),
                        generator=train_gen,
                        device_id=batch["device_id"],
                        phase_id=batch["phase_id"],
                        hazard_target=batch["hazard_target"],
                        hazard_mask=batch["hazard_mask"],
                        ttd_targets=batch["ttd_targets"],
                        term_loss_weight=0.0 if is_bidir_micro else float(args.term_loss_weight),
                        metrics_out=metrics_out,
                        temporal_causal=not is_bidir_micro,
                        mode_id=1 if is_bidir_micro else 0,
                    )
                (loss / float(accum_steps)).backward()

            loss_acc += float(loss.detach()) / float(accum_steps)
            ce_acc += float(metrics_out.get("ce_loss", loss.detach())) / float(accum_steps)
            z_acc += float(metrics_out.get("z_loss", 0.0)) / float(accum_steps)
            term_acc += float(metrics_out.get("term_loss", 0.0)) / float(accum_steps)

        grad_norm = float(torch.nn.utils.clip_grad_norm_(raw_model.parameters(), float(args.grad_clip)))
        if math.isfinite(loss_acc) and math.isfinite(grad_norm):
            optimizer.step()
            if head_wd_map:
                with torch.no_grad():
                    for _mname, _hwd in head_wd_map.items():
                        if _mname in raw_model.tok.heads:
                            _hw = getattr(raw_model.tok.heads[_mname], "weight", None)
                            if _hw is not None:
                                _hw.mul_(1.0 - lr_now * _hwd)
            if ema is not None:
                ema.update(raw_model, step)
        else:
            optimizer.zero_grad(set_to_none=True)

        dt_step = time.monotonic() - t0
        do_log = (step % max(1, int(args.log_every)) == 0) or step == 1 or step == total_steps
        do_val = val_loader is not None and (
            (int(args.val_every) > 0 and step % int(args.val_every) == 0) or step == total_steps
        )
        do_snap = (int(args.snapshot_every) > 0 and step % int(args.snapshot_every) == 0) or (
            step == total_steps
        )
        do_ckpt = (int(args.ckpt_every) > 0 and step % int(args.ckpt_every) == 0) or do_snap

        rec: dict[str, Any] = {
            "step": step,
            "loss": loss_acc,
            "ce_loss": ce_acc,
            "z_loss": z_acc,
            "term_loss": term_acc,
            "lr": lr_now,
            "ss": ss_now,
            "grad_norm": grad_norm,
            "sec_per_step": round(dt_step, 4),
        }

        if do_val:
            assert val_loader is not None
            val_loss, val_pm, gen_loss, gen_pm = _run_validation(
                raw_model,
                val_loader,
                mod_weights,
                mask_cfg,
                ddp,
                max_windows=int(args.val_windows),
                gen_k0=int(args.val_gen_k0),
                use_bf16=bool(int(args.amp_bf16)),
                ema=ema,
            )
            rec["val_loss"] = val_loss
            rec["gen_loss"] = gen_loss
            rec["val_ce"] = val_loss
            rec["gen_ce"] = gen_loss
            rec["val_permod"] = val_pm
            rec["gen_permod"] = gen_pm
            if ddp.is_main and math.isfinite(val_loss) and val_loss < best_val_loss:
                best_val_loss = val_loss
                dv4.save_v4_checkpoint(
                    out_dir / "dynamics_best_val.pt",
                    raw_model,
                    optimizer=optimizer,
                    ema=ema,
                    step=step,
                    extra={"val_loss": val_loss, "gen_loss": gen_loss},
                )

        if ddp.is_main and (do_log or do_val):
            _append_jsonl(hist_path, rec)
            if do_val:
                dv4.export_train_logs_and_metrics_v4(out_dir)
                print(
                    f"[v4_train_dynamics] step {step}/{total_steps} loss={loss_acc:.4f} "
                    f"(ce={ce_acc:.4f} z={z_acc:.5f} term={term_acc:.4f}) "
                    f"val={rec['val_loss']:.4f} gen={rec['gen_loss']:.4f} "
                    f"lr={lr_now:.2e} gnorm={grad_norm:.2f} ({dt_step:.2f}s/step)",
                    flush=True,
                )
            else:
                print(
                    f"[v4_train_dynamics] step {step}/{total_steps} loss={loss_acc:.4f} "
                    f"(ce={ce_acc:.4f} z={z_acc:.5f} term={term_acc:.4f}) "
                    f"lr={lr_now:.2e} gnorm={grad_norm:.2f} ({dt_step:.2f}s/step)",
                    flush=True,
                )

        if ddp.is_main and do_ckpt:
            dv4.save_v4_checkpoint(
                out_dir / "dynamics_latest.pt", raw_model, optimizer=optimizer, ema=ema, step=step
            )
        if ddp.is_main and do_snap:
            dv4.save_v4_checkpoint(
                out_dir / f"dynamics_step{step:05d}.pt",
                raw_model,
                optimizer=optimizer,
                ema=ema,
                step=step,
            )

    if ddp.world_size > 1 and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
