#!/usr/bin/env python3
"""Exp B — Matched-Capacity Continuous MSE Baseline for FAIR-MAST v4 (5 ms).

Trains a matched-backbone continuous autoregressive MSE Transformer
(``IGNITEv4ContinuousMSEModel``, identical ``FactorizedSTBlockV4`` / ``DualClockTemporalRoPE`` /
``ActuatorCrossAttentionV4`` / ``TerminationHeadV4`` trunk as ``IGNITEv4Model``) directly on all
19 FAIR-MAST v4 modalities (596 tokens/frame):
  - 7 FSQ continuous-latent modalities (``mirnov_omv``, ``mirnov_cc``, ``dalpha``, ``sxr_upper``,
    ``sxr_lower``, ``sxr_tangential``, ``camera_rgb``): continuous 4-D FSQ coordinates in ``[-1, 1]^4``
    decoded directly through each frozen Phase-A / Camera decoder WITHOUT discrete snapping.
  - 12 Ordered-256 continuous modalities (``camera_rgb_stats``, ``efit_scalars``, ``efit_shape_psi``,
    ``thomson_te``, ``thomson_ne``, ``magnetics_slow``, ``actuators_out``, ``sxr_level_stats``,
    ``bolometer``, ``summary_extra``, ``eq_profiles``, ``cxrs``): continuous standardized physical/PCA
    values reconstructed from exact soft two-bin pairs (``<1e-5`` error) and decoded continuously back
    to physical SI units.

At evaluation (``--mode eval`` or ``--mode train_and_eval``), runs deterministic KV-cached continuous
autoregressive rollouts (``k0=20, horizon=100``), decodes all 19 modalities continuously (zero
discrete sampling), scores apples-to-apples through ``eval_v3.evaluate_decoded_cohort_v3`` (exact
``S_phys``, Mirnov JTFS-KAD / Sharp2D / TokEye F1, Camera PSNR / SSIM / FWD, 29-signal slow NRMSE)
plus 50 kHz Subich spectral bandwidth (``f_eff``), v4 Tier-1 metrics, ``<EOS>`` TTD survival metrics,
and exports ``decoded_rollouts_simbench.pt`` for direct ``SimulatorBench`` Grad-Shafranov auditing.

Example 4-GPU training (Exp B matched 299M backbone on node2/node3):
    torchrun --nproc_per_node=4 scripts/mast/v4_train_mse_baseline.py \\
        --mode train_and_eval --preset d1024_L16 --optimizer muon --lr_schedule wsd \\
        --lr 3e-4 --weight_decay 0.1 --dropout 0.1 --window_frames 64 \\
        --batch_size 4 --accum_steps 4 --grad_ckpt 0 --preload_ram 1 --compile 1 --ema 1 \\
        --steps 6000 --val_every 1000 --ckpt_every 2000 \\
        --out_dir /models/intermediate/mast/v4_5ms/runs/expB_v4_290m_mse
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import importlib.util
import json
import math
import os
import random
import sys
import time
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
from torch import Tensor
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

with warnings.catch_warnings():
    warnings.filterwarnings(
        "ignore",
        message=r".*torch\.jit\.script.*is deprecated.*",
        category=FutureWarning,
    )
    from tokamak_foundation_model.ignite.mast.v2 import spectral_metrics
from tokamak_foundation_model.ignite.mast.v3 import (
    eval_v3,
    fixed_codecs as fc_v3,
    mse_critique_metrics,
    timebase as tb_v3,
)
from tokamak_foundation_model.ignite.mast.v4 import (
    codecs_v4,
    dynamics_v4 as dv4,
    timebase_v4,
)
from tokamak_foundation_model.ignite.mast.v4.muon import build_v4_optimizer

FSQ_LEVELS_V4: tuple[int, ...] = (8, 5, 5, 5)
FSQ_DIM_V4: int = len(FSQ_LEVELS_V4)  # 4
DEFAULT_V4_SEALED_TEST_LOG: Path = timebase_v4.DEFAULT_V4_ROOT / "eval" / "SEALED_TEST_DONE.json"


# ---------------------------------------------------------------------------
# FSQ & Ordered-256 Continuous Target Representation (Zero Test Leakage)
# ---------------------------------------------------------------------------


def build_fsq_centered_table(levels: Sequence[int] = FSQ_LEVELS_V4) -> Tensor:
    """Exact little-endian FSQ code-index -> centered continuous coordinates ``(N, D)`` in ``[-1, 1]``.

    Matches ``vector_quantize_pytorch.FSQ.indices_to_level_indices`` where ``levels=(8, 5, 5, 5)``
    uses ``basis=(1, 8, 40, 200)`` so ``l_d = (idx // basis_d) % levels_d``.
    """
    lv = [int(x) for x in levels]
    n_codes = 1
    bases: list[int] = []
    for x in lv:
        bases.append(n_codes)
        n_codes *= x
    idx = torch.arange(n_codes, dtype=torch.long)
    cols: list[Tensor] = []
    for x, b in zip(lv, bases):
        li = ((idx // b) % x).float()
        c01 = li / float(max(x - 1, 1))
        cols.append(2.0 * c01 - 1.0)
    return torch.stack(cols, dim=-1)  # (1000, 4) float32 in [-1, 1]


def fsq_centered_to_coords01(z_centered: Tensor) -> Tensor:
    """Convert centered FSQ predictions in ``[-1, 1]`` to ``[0, 1]`` grid coordinates for ``decode_flat``."""
    return (z_centered.float().clamp(-1.0, 1.0) + 1.0) * 0.5


def load_ordered_grids_v4(
    *,
    v3_codecs_dir: Path | str | None = timebase_v4.DEFAULT_V3_CODECS_DIR,
    v4_codecs_dir: Path | str | None = timebase_v4.DEFAULT_V4_CODECS_DIR,
    camera_fit_dir: Path | str | None = None,
) -> dict[str, fc_v3.GridSet]:
    """Load frozen Ordered-256 ``GridSet`` objects for all 12 soft v4 modalities when available."""
    grids: dict[str, fc_v3.GridSet] = {}

    if v3_codecs_dir is not None:
        k3 = Path(v3_codecs_dir)
        for cand in (k3 / "fixed_codecs", k3):
            if (cand / "fixed_codecs_v3.json").is_file() and (cand / "fixed_codecs_v3.npz").is_file():
                try:
                    fb = fc_v3.FixedCodecBundleV3.load(cand)
                    for name, codec in fb.codecs.items():
                        grids[name] = codec.grids
                    break
                except Exception:
                    pass

    if v4_codecs_dir is not None:
        k4 = Path(v4_codecs_dir)
        for cand in (k4 / "tier1_fixed_codecs", k4):
            if (cand / "tier1_fixed_codecs_v4.npz").is_file():
                try:
                    t1 = codecs_v4.Tier1FixedCodecsV4.load(cand)
                    for name, g in t1.grids.items():
                        grids[name] = g
                    break
                except Exception:
                    pass

    cam_dir: Path | None = None
    if camera_fit_dir is not None and Path(camera_fit_dir).is_dir():
        cam_dir = Path(camera_fit_dir)
    else:
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message=r".*torch\.jit\.script.*is deprecated.*",
                    category=FutureWarning,
                )
                from tokamak_foundation_model.ignite.mast.v2 import camera_align

            if Path(camera_align.CAMERA_FIT_DIR_DEFAULT).is_dir():
                cam_dir = Path(camera_align.CAMERA_FIT_DIR_DEFAULT)
        except Exception:
            pass
    if cam_dir is not None:
        try:
            from tokamak_foundation_model.ignite.mast.port import camera as port_camera

            cfit = port_camera.load_camera_fit(cam_dir)
            cstats = fc_v3.CameraStatsCodecV3.from_camera_fit(cfit)
            grids["camera_rgb_stats"] = cstats.grids
        except Exception:
            pass

    return grids


def _synthetic_uniform_centers(n_tok: int, n_bins: int = dv4.ORDERED_N_BINS) -> Tensor:
    row = torch.linspace(-1.0, 1.0, int(n_bins), dtype=torch.float32)
    return row.unsqueeze(0).expand(int(n_tok), -1).contiguous()


class ContinuousTargetCodecV4(nn.Module):
    """Frozen, zero-sync mapping between cached v4 codes/soft-weights and continuous targets.

    - FSQ modalities (7): exact 4-D centered FSQ coordinates in ``[-1, 1]^4``.
    - Ordered-256 soft modalities (12): exact 1-D physical/PCA continuous value
      ``v_raw = (1 - w_hi) * c[lo] + w_hi * c[lo + 1]``, standardized via each frozen bin grid's
      central 5%–95% range ``(mid, scale)`` so every channel is ``O(1)`` and outlier-proof.
    """

    def __init__(
        self,
        modalities: Sequence[dv4.ModalitySpecV4],
        ordered_grids: Mapping[str, fc_v3.GridSet] | None = None,
        *,
        fsq_levels: Sequence[int] = FSQ_LEVELS_V4,
    ) -> None:
        super().__init__()
        self.modalities: tuple[dv4.ModalitySpecV4, ...] = tuple(modalities)
        self.fsq_levels: tuple[int, ...] = tuple(int(x) for x in fsq_levels)
        self.fsq_dim: int = len(self.fsq_levels)

        fsq_tbl = build_fsq_centered_table(self.fsq_levels)  # (1000, 4)
        self.register_buffer("fsq_table", fsq_tbl, persistent=True)

        self.mod_dims: dict[str, int] = {}
        self.grid_sources: dict[str, str] = {}
        self._ordered_names: frozenset[str] = frozenset(m.name for m in self.modalities if m.ordered_soft)
        og = ordered_grids or {}

        for m in self.modalities:
            if m.ordered_soft:
                self.mod_dims[m.name] = 1
                g = og.get(m.name)
                if g is not None and int(g.n_tok) == int(m.n_tok):
                    c_np = fc_v3.ordered_centres(g).astype(np.float32)  # (n_tok, 256)
                    # Replace any unfitted NaN rows with clean [-1, 1]
                    bad = ~np.isfinite(c_np).all(axis=-1)
                    if bad.any():
                        c_np[bad] = np.linspace(-1.0, 1.0, c_np.shape[-1], dtype=np.float32)
                    c_t = torch.from_numpy(c_np)
                    self.grid_sources[m.name] = "frozen_codec"
                else:
                    c_t = _synthetic_uniform_centers(m.n_tok, dv4.ORDERED_N_BINS)
                    self.grid_sources[m.name] = "uniform_fallback"

                # Robust standardization strictly from frozen bin centers (zero data/test scan!)
                n_b = int(c_t.shape[-1])
                i_lo = max(0, int(round(0.05 * (n_b - 1))))
                i_hi = min(n_b - 1, int(round(0.95 * (n_b - 1))))
                mid = 0.5 * (c_t[:, n_b // 2 - 1] + c_t[:, n_b // 2])
                span = (c_t[:, i_hi] - c_t[:, i_lo]).abs() / 3.2897
                full_span = (c_t[:, -1] - c_t[:, 0]).abs() / 6.0
                scale = torch.where(span > 1e-6, span, torch.where(full_span > 1e-6, full_span, torch.ones_like(span)))
                self.register_buffer(f"centres_{m.name}", c_t, persistent=True)
                self.register_buffer(f"mid_{m.name}", mid, persistent=True)
                self.register_buffer(f"scale_{m.name}", scale, persistent=True)
            else:
                self.mod_dims[m.name] = self.fsq_dim
                self.grid_sources[m.name] = "fsq_8555"

    def dim_of(self, mod_name: str) -> int:
        return int(self.mod_dims[mod_name])

    def centres_of(self, mod_name: str) -> Tensor:
        return getattr(self, f"centres_{mod_name}")

    def mid_of(self, mod_name: str) -> Tensor:
        return getattr(self, f"mid_{mod_name}")

    def scale_of(self, mod_name: str) -> Tensor:
        return getattr(self, f"scale_{mod_name}")

    def clamp_standardized(self, mod_name: str, vals: Tensor) -> Tensor:
        """Clamp continuous predictions to exact frozen physical domain (FSQ [-1,1], Ordered-256 [c_0, c_255])."""
        if mod_name not in self._ordered_names:
            return vals.clamp(-1.0, 1.0)
        c = self.centres_of(mod_name)
        mid = self.mid_of(mod_name)
        sc = self.scale_of(mod_name)
        b0 = (c[:, 0] - mid) / sc
        b1 = (c[:, -1] - mid) / sc
        lo = torch.minimum(b0, b1).to(device=vals.device, dtype=vals.dtype)
        hi = torch.maximum(b0, b1).to(device=vals.device, dtype=vals.dtype)
        # Support shapes (B, F, n_tok, 1) or (F, n_tok, 1) or (B, n_tok, 1)
        shape = [1] * (vals.ndim - 2) + [-1, 1]
        return vals.clamp(min=lo.view(*shape), max=hi.view(*shape))

    def std_to_raw(self, mod_name: str, v_std: Tensor) -> Tensor:
        """Inverse-standardize predicted continuous scalar ``(..., n_tok[, 1])`` -> raw bin-center space."""
        squeeze = v_std.ndim >= 2 and v_std.shape[-1] == 1
        x = v_std[..., 0] if squeeze else v_std
        mid = self.mid_of(mod_name).to(device=x.device, dtype=x.dtype)
        sc = self.scale_of(mod_name).to(device=x.device, dtype=x.dtype)
        raw = x * sc + mid
        return raw.unsqueeze(-1) if squeeze else raw

    def raw_to_std(self, mod_name: str, v_raw: Tensor) -> Tensor:
        """Standardize raw continuous value ``(..., n_tok[, 1])`` using frozen bin-center scale."""
        squeeze = v_raw.ndim >= 2 and v_raw.shape[-1] == 1
        x = v_raw[..., 0] if squeeze else v_raw
        mid = self.mid_of(mod_name).to(device=x.device, dtype=x.dtype)
        sc = self.scale_of(mod_name).to(device=x.device, dtype=x.dtype)
        std = (x - mid) / sc
        return std.unsqueeze(-1) if squeeze else std

    def codes_to_continuous(
        self,
        codes: Mapping[str, Tensor],
        soft_hi_weight: Mapping[str, Tensor] | None = None,
        *,
        present: Tensor | None = None,
    ) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
        """Convert batched discrete codes + soft weights to continuous tensors + validity masks.

        Parameters
        ----------
        codes : mapping ``mod -> LongTensor (B, F, n_tok)``
        soft_hi_weight : optional mapping ``mod -> FloatTensor (B, F, n_tok)``
        present : optional ``FloatTensor/BoolTensor (B, n_modalities)``

        Returns
        -------
        vals : ``dict[mod -> FloatTensor (B, F, n_tok, dim_m)]`` (0.0 at missing positions)
        valid : ``dict[mod -> BoolTensor (B, F, n_tok)]`` (True where finite & present)
        """
        vals: dict[str, Tensor] = {}
        valid: dict[str, Tensor] = {}
        sw_map = soft_hi_weight or {}
        fsq_tbl = self.fsq_table  # (1000, 4)
        n_fsq = int(fsq_tbl.shape[0])

        for m_idx, m in enumerate(self.modalities):
            c = codes[m.name].long()  # (B, F, n_tok)
            if m.ordered_soft:
                n_bins = int(self.centres_of(m.name).shape[-1])
                miss = m.missing_code if m.missing_code is not None else n_bins
                ok = (c >= 0) & (c < miss) & (c < n_bins)
                lo = c.clamp(0, n_bins - 2)
                hi = (lo + 1).clamp(max=n_bins - 1)
                # Direct gather from (n_tok, n_bins)
                centres = self.centres_of(m.name).to(device=c.device)  # (n_tok, n_bins)
                tok_idx = torch.arange(m.n_tok, device=c.device).view(1, 1, m.n_tok)
                c_lo = centres[tok_idx, lo]
                c_hi = centres[tok_idx, hi]
                if m.name in sw_map and sw_map[m.name] is not None:
                    w = sw_map[m.name].to(device=c.device, dtype=torch.float32).clamp(0.0, 1.0)
                    # Note: if cache stored exact upper edge (lo == 255), clamp lo to 254, w=1.0
                    at_top = (c == (n_bins - 1)) & ok
                    w = torch.where(at_top, torch.ones_like(w), w)
                    raw = (1.0 - w) * c_lo + w * c_hi
                else:
                    raw = centres[tok_idx, c.clamp(0, n_bins - 1)]
                std = self.raw_to_std(m.name, raw)
                if present is not None:
                    p_m = (present[:, m_idx] > 0.5).to(device=c.device).view(-1, 1, 1)
                    ok = ok & p_m
                std = torch.where(ok, std, torch.zeros_like(std))
                vals[m.name] = std.unsqueeze(-1)  # (B, F, n_tok, 1)
                valid[m.name] = ok
            else:
                if m.missing_code is not None:
                    ok = (c >= 0) & (c < m.missing_code) & (c < n_fsq)
                else:
                    ok = (c >= 0) & (c < n_fsq)
                if present is not None:
                    p_m = (present[:, m_idx] > 0.5).to(device=c.device).view(-1, 1, 1)
                    ok = ok & p_m
                c_safe = c.clamp(0, n_fsq - 1)
                z = fsq_tbl.to(device=c.device)[c_safe]  # (B, F, n_tok, 4)
                z = torch.where(ok.unsqueeze(-1), z, torch.zeros_like(z))
                vals[m.name] = z
                valid[m.name] = ok

        return vals, valid


# ---------------------------------------------------------------------------
# Matched-Capacity Continuous MSE Transformer (Exact FactorizedSTBlockV4 Trunk)
# ---------------------------------------------------------------------------


class ContinuousFrameTokenizerV4(nn.Module):
    """Per-modality continuous input projections + spatial positional/modality embeddings + MSE heads."""

    def __init__(self, cfg: dv4.IGNITEv4Config, target_codec: ContinuousTargetCodecV4) -> None:
        super().__init__()
        self.cfg = cfg
        self.modalities = cfg.modalities
        self.n_tokens = cfg.tokens_per_frame
        self.slices: dict[str, slice] = {}

        in_projs: dict[str, nn.Linear] = {}
        pos_embeds: dict[str, nn.Embedding] = {}
        out_heads: dict[str, nn.Linear] = {}
        offset = 0
        for m in self.modalities:
            dim_m = target_codec.dim_of(m.name)
            # Input takes [continuous_value (dim_m), observed_flag (1)] -> d_model
            in_projs[m.name] = nn.Linear(dim_m + 1, cfg.d_model)
            pos_embeds[m.name] = nn.Embedding(m.n_tok, cfg.d_model)
            out_heads[m.name] = nn.Linear(cfg.d_model, dim_m)
            self.slices[m.name] = slice(offset, offset + m.n_tok)
            offset += m.n_tok

        self.in_proj = nn.ModuleDict(in_projs)
        self.pos_embed = nn.ModuleDict(pos_embeds)
        self.out_heads = nn.ModuleDict(out_heads)
        self.modality_embed = nn.Embedding(len(self.modalities), cfg.d_model)

    def embed(
        self,
        cont_vals: Mapping[str, Tensor],
        obs_valid: Mapping[str, Tensor],
    ) -> Tensor:
        """Embed continuous frame values ``(B, F, n_tok, dim_m)`` -> ``(B, F, S=596, d_model)``."""
        parts: list[Tensor] = []
        for idx, m in enumerate(self.modalities):
            v = cont_vals[m.name]  # (B, F, n_tok, dim_m)
            ok = obs_valid[m.name].to(device=v.device, dtype=v.dtype).unsqueeze(-1)  # (B, F, n_tok, 1)
            inp = torch.cat([v * ok, ok], dim=-1)
            e = self.in_proj[m.name](inp)
            pos_ids = torch.arange(m.n_tok, device=v.device)
            e = e + self.pos_embed[m.name](pos_ids).view(1, 1, m.n_tok, -1)
            e = e + self.modality_embed.weight[idx].view(1, 1, 1, -1)
            parts.append(e)
        return torch.cat(parts, dim=2)

    def decode_heads(self, h_diag: Tensor) -> dict[str, Tensor]:
        """Project hidden diagnostic tokens ``(B, F, S, d_model)`` -> continuous predictions per modality."""
        return {m.name: self.out_heads[m.name](h_diag[:, :, self.slices[m.name], :]) for m in self.modalities}


class IGNITEv4ContinuousMSEModel(nn.Module):
    """Matched-capacity FAIR-MAST v4 continuous autoregressive MSE world model.

    Shares the EXACT same ``FactorizedSTBlockV4`` stack, ``DualClockTemporalRoPE``,
    ``ActuatorCrossAttentionV4``, ``device_embed``, ``act_embed``, ``RMSNorm``, and
    ``TerminationHeadV4`` as ``IGNITEv4Model`` — replacing only discrete tokenization/CE with
    continuous MSE regression.
    """

    def __init__(
        self,
        cfg: dv4.IGNITEv4Config,
        target_codec: ContinuousTargetCodecV4,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.target_codec = target_codec
        self.tok = ContinuousFrameTokenizerV4(cfg, target_codec)
        self.device_embed = nn.Embedding(cfg.n_devices, cfg.d_model)
        self.act_embed = nn.Linear(cfg.actuator_dim, cfg.d_model)
        self.act_cross = dv4.ActuatorCrossAttentionV4(cfg) if cfg.act_cross_attn else None
        self.rope = dv4.DualClockTemporalRoPE(
            head_dim=cfg.d_model // cfg.n_heads,
            n_heads=cfg.n_heads,
            base=cfg.rope_base,
            dt_s=cfg.dt_s,
            t_ref_s=cfg.rope_t_ref_s,
            tau_char_s=cfg.tau_char_s,
        )
        self.blocks = nn.ModuleList([dv4.FactorizedSTBlockV4(cfg) for _ in range(cfg.depth)])
        self.out_norm = nn.RMSNorm(cfg.d_model)
        self.term_head = (
            dv4.TerminationHeadV4(
                cfg.d_model,
                n_phases=cfg.n_phases,
                n_hazard_classes=cfg.n_hazard_classes,
                n_ttd_horizons=cfg.n_ttd_horizons,
            )
            if cfg.use_termination_head
            else None
        )
        self._init_weights()

    def _init_weights(self) -> None:
        """Exact ``N(0, 0.02)`` + ``1/sqrt(3L)`` residual out-proj scaling matching ``IGNITEv4Model``."""
        std = 0.02
        res_std = std / math.sqrt(3.0 * max(1, int(self.cfg.depth)))
        for mod in self.modules():
            if isinstance(mod, nn.Linear):
                nn.init.normal_(mod.weight, mean=0.0, std=std)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)
            elif isinstance(mod, nn.Embedding):
                nn.init.normal_(mod.weight, mean=0.0, std=std)
            elif isinstance(mod, nn.RMSNorm):
                if mod.weight is not None:
                    nn.init.ones_(mod.weight)
        for blk in self.blocks:
            nn.init.normal_(blk.spatial.proj.weight, mean=0.0, std=res_std)
            nn.init.normal_(blk.temporal.proj.weight, mean=0.0, std=res_std)
            nn.init.normal_(blk.ffn.w2.weight, mean=0.0, std=res_std)
        if self.act_cross is not None:
            nn.init.zeros_(self.act_cross.o.weight)
            nn.init.normal_(self.act_cross.chan_id, mean=0.0, std=std)

    def param_summary(self) -> dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trunk_mods: list[nn.Module] = [self.blocks, self.out_norm, self.device_embed, self.act_embed]
        if self.act_cross is not None:
            trunk_mods.append(self.act_cross)
        if self.term_head is not None:
            trunk_mods.append(self.term_head)
        trunk = sum(p.numel() for m in trunk_mods for p in m.parameters())
        return {"total_params": int(total), "trunk_params": int(trunk), "io_params": int(total - trunk)}

    def _resolve_device_ids(self, device_id: int | str | Tensor | None, batch_size: int, device: torch.device) -> Tensor:
        if device_id is None:
            return torch.full((batch_size,), int(self.cfg.default_device_id), dtype=torch.long, device=device)
        if isinstance(device_id, str):
            did = dv4.DEVICE_ID_MAP[device_id.strip().lower()]
            return torch.full((batch_size,), int(did), dtype=torch.long, device=device)
        if isinstance(device_id, int):
            return torch.full((batch_size,), int(device_id), dtype=torch.long, device=device)
        t = device_id.to(device=device, dtype=torch.long).reshape(-1)
        if t.numel() == 1:
            return t.expand(batch_size)
        return t

    def _embed_with_actuators_and_device(
        self,
        cont_vals: Mapping[str, Tensor],
        obs_valid: Mapping[str, Tensor],
        actuators: Tensor,
        *,
        act_null: Tensor | None = None,
        device_id: int | str | Tensor | None = None,
    ) -> Tensor:
        x_diag = self.tok.embed(cont_vals, obs_valid)  # (B, F, S, d_model)
        b_sz, n_f, _, _ = x_diag.shape
        if actuators.shape != (b_sz, n_f, self.cfg.actuator_dim):
            raise ValueError(
                f"actuators expected {(b_sz, n_f, self.cfg.actuator_dim)}; got {tuple(actuators.shape)}"
            )
        act_in = actuators.to(device=x_diag.device, dtype=x_diag.dtype)
        conditioning = self.act_embed(act_in).unsqueeze(2)  # (B, F, 1, d_model)
        if self.act_cross is not None:
            conditioning = conditioning + self.act_cross(x_diag, act_in)
        if act_null is not None:
            keep = (~act_null.to(device=x_diag.device, dtype=torch.bool)).to(x_diag.dtype).view(b_sz, 1, 1, 1)
            conditioning = conditioning * keep
        x_diag = x_diag + conditioning

        dids = self._resolve_device_ids(device_id, b_sz, x_diag.device)
        dev_tok = self.device_embed(dids).to(dtype=x_diag.dtype).view(b_sz, 1, 1, -1).expand(b_sz, n_f, 1, -1)
        return torch.cat([dev_tok, x_diag], dim=2)  # (B, F, 1 + S, d_model)

    def _run_block(
        self,
        idx: int,
        block: dv4.FactorizedSTBlockV4,
        x: Tensor,
        rope_cos_sin: tuple[Tensor, Tensor],
        *,
        temporal_causal: bool = True,
    ) -> Tensor:
        mode = str(self.cfg.grad_ckpt_mode).strip().lower()
        use_ckpt = self.training and (
            mode == "full" or (mode == "selective" and (idx % 2 == 1))
        )
        if use_ckpt:
            return torch.utils.checkpoint.checkpoint(
                lambda inp: block(inp, rope_cos_sin=rope_cos_sin, temporal_causal=temporal_causal),
                x,
                use_reentrant=False,
            )
        return block(x, rope_cos_sin=rope_cos_sin, temporal_causal=temporal_causal)

    def encode_continuous(
        self,
        cont_vals: Mapping[str, Tensor],
        obs_valid: Mapping[str, Tensor],
        actuators: Tensor,
        *,
        act_null: Tensor | None = None,
        device_id: int | str | Tensor | None = None,
        frame_offset: int = 0,
        dt_s: float | None = None,
        tau_char_s: float | Tensor | None = None,
        temporal_causal: bool = True,
    ) -> Tensor:
        x = self._embed_with_actuators_and_device(
            cont_vals, obs_valid, actuators, act_null=act_null, device_id=device_id
        )
        n_frames = int(x.shape[1])
        rope_cos_sin = self.rope.precompute_cos_sin(
            n_frames,
            device=x.device,
            frame_offset=frame_offset,
            dt_s=dt_s,
            tau_char_s=tau_char_s,
        )
        for idx, block in enumerate(self.blocks):
            x = self._run_block(idx, block, x, rope_cos_sin, temporal_causal=temporal_causal)
        return self.out_norm(x)

    def forward(
        self,
        cont_vals: Mapping[str, Tensor],
        obs_valid: Mapping[str, Tensor],
        actuators: Tensor,
        *,
        act_null: Tensor | None = None,
        device_id: int | str | Tensor | None = None,
        return_termination: bool = False,
    ) -> dict[str, Tensor] | tuple[dict[str, Tensor], dict[str, Tensor] | None]:
        """Causal forward pass predicting next-frame continuous values for every frame ``t``."""
        h = self.encode_continuous(
            cont_vals, obs_valid, actuators, act_null=act_null, device_id=device_id, temporal_causal=True
        )
        h_diag = h[:, :, 1:, :]
        preds = self.tok.decode_heads(h_diag)
        if return_termination:
            term = self.term_head(h_diag) if self.term_head is not None else None
            return preds, term
        return preds

    def training_loss(
        self,
        batch: Mapping[str, Any],
        *,
        mod_weights: Mapping[str, float] | None = None,
        term_loss_weight: float = 0.1,
        act_drop_p: float = 0.0,
        ss_mse_prob: float = 0.0,
        ss_frac: float | Tensor = 0.0,
        do_ss: bool | None = None,
    ) -> tuple[Tensor, dict[str, float]]:
        """Causal shift-1 next-frame continuous MSE loss (branchless, zero GPU syncs).

        Frame ``t`` receives observed continuous state ``x_t`` and next-frame actuator ``u_{t+1}``
        and predicts continuous next-frame state ``x_{t+1}`` across all 19 modalities.
        """
        device = next(self.parameters()).device
        codes = {m.name: batch["codes"][m.name].to(device, non_blocking=True) for m in self.cfg.modalities}
        soft_w = {
            m.name: batch["soft_hi_weight"][m.name].to(device, non_blocking=True)
            for m in self.cfg.modalities
            if m.ordered_soft and m.name in batch.get("soft_hi_weight", {})
        }
        acts = batch["actuators"].to(device, non_blocking=True)  # (B, F, D_act)
        live = batch["live"].to(device, non_blocking=True)  # (B, F) bool
        present = batch.get("present")
        if present is not None:
            present = present.to(device, non_blocking=True)

        cont_all, valid_all = self.target_codec.codes_to_continuous(codes, soft_w, present=present)
        b_sz, n_f = live.shape
        if n_f < 2:
            raise ValueError(f"Expected window_frames >= 2 for causal next-frame MSE, got {n_f}")

        # Causal shift-1: input state x[:, :-1] + next actuator u[:, 1:] -> predict x[:, 1:]
        in_vals = {m.name: cont_all[m.name][:, :-1] for m in self.cfg.modalities}
        in_obs = {m.name: valid_all[m.name][:, :-1] & live[:, :-1].unsqueeze(-1) for m in self.cfg.modalities}
        tgt_vals = {m.name: cont_all[m.name][:, 1:] for m in self.cfg.modalities}
        tgt_valid = {m.name: valid_all[m.name][:, 1:] & live[:, 1:].unsqueeze(-1) for m in self.cfg.modalities}
        acts_next = acts[:, 1:]  # (B, F-1, D_act)

        act_null: Tensor | None = None
        if self.training and float(act_drop_p) > 0.0:
            act_null = torch.rand((b_sz,), device=device) < float(act_drop_p)

        # Optional continuous scheduled sampling: hoist coin-flip via ``do_ss`` + 0-D tensor ``ss_frac``
        # so torch.compile traces strictly 2 static, graph-break-free graphs (zero DDP rank divergence!).
        if do_ss is not None:
            run_ss = bool(do_ss)
        else:
            has_ss_frac = isinstance(ss_frac, Tensor) or float(ss_frac) > 0.0
            run_ss = bool(
                float(ss_mse_prob) > 0.0
                and has_ss_frac
                and float(torch.rand((), device="cpu").item()) < float(ss_mse_prob)
            )
        if self.training and run_ss:
            with torch.no_grad():
                draft_preds = self.forward(in_vals, in_obs, acts_next, act_null=act_null)
            # Mix draft predictions at frames 1..F-2 into input frames 1..F-2 (never leak future!)
            f_in = n_f - 1
            if f_in > 1:
                ss_thresh = ss_frac if isinstance(ss_frac, Tensor) else float(ss_frac)
                rep = (torch.rand((b_sz, f_in - 1), device=device) < ss_thresh).unsqueeze(-1)
                for m in self.cfg.modalities:
                    p_prev = draft_preds[m.name][:, :-1].detach().to(dtype=in_vals[m.name].dtype)
                    p_prev = self.target_codec.clamp_standardized(m.name, p_prev)
                    mixed = torch.where(rep.unsqueeze(-1), p_prev, in_vals[m.name][:, 1:])
                    in_vals[m.name] = torch.cat([in_vals[m.name][:, :1], mixed], dim=1)

        preds, term_preds = self.forward(
            in_vals, in_obs, acts_next, act_null=act_null, return_termination=True
        )

        weights = mod_weights if mod_weights is not None else dv4.DEFAULT_V4_MOD_WEIGHTS
        total_mse = torch.zeros((), device=device, dtype=torch.float32)
        w_sum = torch.zeros((), device=device, dtype=torch.float32)
        per_mod_val: dict[str, Tensor] = {}

        for m in self.cfg.modalities:
            p = preds[m.name].float()  # (B, F-1, n_tok, dim_m)
            t = tgt_vals[m.name].float()
            mask = tgt_valid[m.name].float().unsqueeze(-1)  # (B, F-1, n_tok, 1)
            sq = (p - t) ** 2
            denom = (mask.sum() * float(p.shape[-1])).clamp_min(1.0)
            has_any = (mask.sum() > 0).float()
            mse_m = ((sq * mask).sum() / denom) * has_any
            per_mod_val[m.name] = mse_m
            wm = float(weights.get(m.name, 1.0 / len(self.cfg.modalities)))
            total_mse = total_mse + wm * mse_m
            w_sum = w_sum + wm * has_any
            # Keep every head connected to graph even if absent in a batch (DDP static_graph safe)
            total_mse = total_mse + 0.0 * p.sum()

        mse_loss = total_mse / w_sum.clamp_min(1e-6)

        term_loss = torch.zeros((), device=device, dtype=torch.float32)
        if self.term_head is not None and term_preds is not None and float(term_loss_weight) > 0.0:
            pid = batch.get("phase_id")
            hz = batch.get("hazard_target")
            hm = batch.get("hazard_mask")
            ttd = batch.get("ttd_targets")
            term_loss = self.term_head.compute_loss(
                term_preds,
                phase_id=None if pid is None else pid[:, 1:].to(device, non_blocking=True),
                hazard_target=None if hz is None else hz[:, 1:].to(device, non_blocking=True),
                hazard_mask=None if hm is None else hm[:, 1:].to(device, non_blocking=True),
                ttd_targets=None if ttd is None else ttd[:, 1:].to(device, non_blocking=True),
                live=live[:, 1:],
            )

        loss = mse_loss + float(term_loss_weight) * term_loss
        metrics: dict[str, float] = {
            "loss": float(loss.detach().cpu()),
            "mse_loss": float(mse_loss.detach().cpu()),
            "term_loss": float(term_loss.detach().cpu()),
        }
        # Compact family summaries for clean telemetry
        fam_groups = {
            "mse_mirnov": ("mirnov_omv", "mirnov_cc"),
            "mse_fastts": ("dalpha", "sxr_upper", "sxr_lower", "sxr_tangential"),
            "mse_camera": ("camera_rgb", "camera_rgb_stats"),
            "mse_slow": ("efit_scalars", "efit_shape_psi", "thomson_te", "thomson_ne", "magnetics_slow", "actuators_out"),
            "mse_tier1": ("sxr_level_stats", "bolometer", "summary_extra", "eq_profiles", "cxrs"),
        }
        for fk, mods in fam_groups.items():
            vals_f = [float(per_mod_val[mn].detach().cpu()) for mn in mods if mn in per_mod_val]
            metrics[fk] = float(np.mean(vals_f)) if vals_f else 0.0
        return loss, metrics

    # -- KV-Cached Continuous Autoregressive Rollout (Bit-for-Bit Exact) --

    @torch.no_grad()
    def _start_cache_continuous(
        self,
        cont_vals: Mapping[str, Tensor],
        obs_valid: Mapping[str, Tensor],
        actuators: Tensor,
        *,
        max_len: int,
        device_id: int | str | Tensor | None = None,
        dt_s: float | None = None,
        tau_char_s: float | None = None,
    ) -> dv4.HistoryCacheV4:
        step_dt = self.cfg.dt_s if dt_s is None else float(dt_s)
        step_tau = self.cfg.tau_char_s if tau_char_s is None else float(tau_char_s)
        dev_id_val: int | Tensor = (
            dv4.DEVICE_ID_MAP[device_id.strip().lower()]
            if isinstance(device_id, str)
            else (self.cfg.default_device_id if device_id is None else device_id)
        )
        ref = cont_vals[self.cfg.modalities[0].name]
        p_frames = int(ref.shape[1])
        if p_frames == 0:
            return dv4.HistoryCacheV4([], [], 0, dt_s=step_dt, tau_char_s=step_tau, device_id=dev_id_val)

        x = self._embed_with_actuators_and_device(
            cont_vals, obs_valid, actuators, device_id=dev_id_val
        )
        rope_cos_sin = self.rope.precompute_cos_sin(
            p_frames, device=x.device, frame_offset=0, dt_s=step_dt, tau_char_s=step_tau
        )
        cap = max(p_frames, int(max_len))
        keys: list[Tensor] = []
        values: list[Tensor] = []
        for block in self.blocks:
            x, k_rot, v = block.forward_keep_temporal_kv(x, rope_cos_sin=rope_cos_sin)
            sk = k_rot.new_empty(k_rot.shape[0], k_rot.shape[1], cap, k_rot.shape[3])
            sv = v.new_empty(v.shape[0], v.shape[1], cap, v.shape[3])
            sk[:, :, :p_frames] = k_rot
            sv[:, :, :p_frames] = v
            keys.append(sk)
            values.append(sv)
        return dv4.HistoryCacheV4(keys, values, p_frames, dt_s=step_dt, tau_char_s=step_tau, device_id=dev_id_val)

    @torch.no_grad()
    def _step_cache_continuous(
        self,
        cache: dv4.HistoryCacheV4,
        frame_vals: Mapping[str, Tensor],
        frame_obs: Mapping[str, Tensor],
        frame_actuators: Tensor,
    ) -> tuple[dict[str, Tensor], dict[str, Tensor] | None]:
        """Run one causal step on ``cache``, commit its KV, and return continuous next-frame prediction."""
        x = self._embed_with_actuators_and_device(
            frame_vals, frame_obs, frame_actuators, device_id=cache.device_id
        )
        n = cache.length
        if cache.keys:
            cache.ensure_capacity(n + 1)
        rope_cos_sin = self.rope.precompute_cos_sin(
            1, device=x.device, frame_offset=n, dt_s=cache.dt_s, tau_char_s=cache.tau_char_s
        )
        new_keys: list[Tensor] = []
        new_vals: list[Tensor] = []
        for idx, block in enumerate(self.blocks):
            if cache.keys:
                x, k_rot, v = block.forward_next_frame(
                    x, None, None, frame_offset=n, rope_cos_sin=rope_cos_sin,
                    cache_k_buf=cache.keys[idx], cache_v_buf=cache.values[idx],
                )
            else:
                x, k_rot, v = block.forward_next_frame(
                    x, None, None, frame_offset=n, rope_cos_sin=rope_cos_sin
                )
                new_keys.append(k_rot)
                new_vals.append(v)
        if not cache.keys:
            cap = max(16, self.cfg.eval_rollout_frames)
            for k_rot, v in zip(new_keys, new_vals):
                sk = k_rot.new_empty(k_rot.shape[0], k_rot.shape[1], cap, k_rot.shape[3])
                sv = v.new_empty(v.shape[0], v.shape[1], cap, v.shape[3])
                sk[:, :, 0:1] = k_rot
                sv[:, :, 0:1] = v
                cache.keys.append(sk)
                cache.values.append(sv)
        cache.length += 1
        h = self.out_norm(x)
        h_diag = h[:, :, 1:, :]
        preds = self.tok.decode_heads(h_diag)
        term = self.term_head(h_diag) if self.term_head is not None else None
        return preds, term

    @torch.no_grad()
    def rollout_continuous(
        self,
        gt_vals: Mapping[str, Tensor],
        gt_obs: Mapping[str, Tensor],
        actuators: Tensor,
        *,
        k0: int,
        n_frames: int,
        present: Mapping[str, bool] | None = None,
        amp_bf16: bool = True,
    ) -> tuple[dict[str, Tensor], dict[str, Tensor] | None]:
        """Deterministic KV-cached continuous autoregressive rollout from seed ``0..k0-1`` through ``n_frames-1``.

        Parameters
        ----------
        gt_vals : ``mod -> FloatTensor (B, n_frames, n_tok, dim_m)``
        gt_obs : ``mod -> BoolTensor (B, n_frames, n_tok)``
        actuators : ``FloatTensor (B, n_frames, D_act)``

        Returns
        -------
        pred_vals : ``mod -> FloatTensor (B, n_frames, n_tok, dim_m)`` (frames ``0..k0-1`` copied from seed;
                    frames ``k0..n_frames-1`` deterministically predicted in continuous space)
        pred_term : optional dict of ``phase_logits (B, n_frames, 7)``, ``hazard_logits (B, n_frames, 3)``,
                    ``ttd_logits (B, n_frames, 3)``
        """
        device = next(self.parameters()).device
        k0 = max(1, min(int(k0), int(n_frames)))
        b_sz = int(actuators.shape[0])
        amp_ctx = (
            torch.amp.autocast("cuda", dtype=torch.bfloat16)
            if (amp_bf16 and device.type == "cuda")
            else contextlib.nullcontext()
        )

        # Initialize output buffers with seed frames 0..k0-1
        out_vals: dict[str, Tensor] = {
            m.name: gt_vals[m.name][:, :n_frames].to(device=device, dtype=torch.float32).clone()
            for m in self.cfg.modalities
        }
        acts_dev = actuators[:, :n_frames].to(device=device, dtype=torch.float32)

        # Modality presence flags (if a modality is absent for this shot, keep obs=False during rollout)
        mod_present_obs: dict[str, Tensor] = {}
        for m in self.cfg.modalities:
            p_flag = True if present is None else bool(present.get(m.name, True))
            mod_present_obs[m.name] = torch.full(
                (b_sz, 1, m.n_tok), p_flag, dtype=torch.bool, device=device
            )

        term_phase: list[Tensor] = []
        term_haz: list[Tensor] = []
        term_ttd: list[Tensor] = []

        with amp_ctx:
            # Prefill KV-cache on seed frames 0 .. k0-2 (each paired with next-frame actuator 1 .. k0-1)
            if k0 > 1:
                seed_in = {m.name: out_vals[m.name][:, : k0 - 1] for m in self.cfg.modalities}
                seed_obs = {m.name: gt_obs[m.name][:, : k0 - 1].to(device=device) for m in self.cfg.modalities}
                cache = self._start_cache_continuous(
                    seed_in, seed_obs, acts_dev[:, 1:k0], max_len=n_frames
                )
            else:
                cache = dv4.HistoryCacheV4(
                    [], [], 0, dt_s=self.cfg.dt_s, tau_char_s=self.cfg.tau_char_s,
                    device_id=self.cfg.default_device_id,
                )

            # Frame-by-frame autoregressive loop: step t-1 (with u_t) predicts frame t for t = k0 .. n_frames-1
            cur_vals = {m.name: out_vals[m.name][:, k0 - 1 : k0] for m in self.cfg.modalities}
            cur_obs = {m.name: gt_obs[m.name][:, k0 - 1 : k0].to(device=device) for m in self.cfg.modalities}

            for t in range(k0, n_frames):
                next_preds, next_term = self._step_cache_continuous(
                    cache, cur_vals, cur_obs, acts_dev[:, t : t + 1]
                )
                for m in self.cfg.modalities:
                    p_t = next_preds[m.name].float()
                    p_t = self.target_codec.clamp_standardized(m.name, p_t)
                    out_vals[m.name][:, t : t + 1] = p_t
                if next_term is not None:
                    term_phase.append(next_term["phase_logits"].float())
                    term_haz.append(next_term["hazard_logits"].float())
                    term_ttd.append(next_term["ttd_logits"].float())
                # Feed continuous predicted state back into step t -> t+1
                cur_vals = {m.name: out_vals[m.name][:, t : t + 1] for m in self.cfg.modalities}
                cur_obs = mod_present_obs

        pred_term: dict[str, Tensor] | None = None
        if term_phase:
            pad_p = torch.zeros((b_sz, k0, self.cfg.n_phases), device=device, dtype=torch.float32)
            pad_h = torch.zeros((b_sz, k0, self.cfg.n_hazard_classes), device=device, dtype=torch.float32)
            pad_h[:, :, 0] = 5.0  # seed frames alive
            pad_t = torch.full((b_sz, k0, self.cfg.n_ttd_horizons), -5.0, device=device, dtype=torch.float32)
            pred_term = {
                "phase_logits": torch.cat([pad_p, *term_phase], dim=1).cpu(),
                "hazard_logits": torch.cat([pad_h, *term_haz], dim=1).cpu(),
                "ttd_logits": torch.cat([pad_t, *term_ttd], dim=1).cpu(),
            }
        return {k: v.cpu() for k, v in out_vals.items()}, pred_term


# ---------------------------------------------------------------------------
# Checkpoint Save / Load
# ---------------------------------------------------------------------------


def save_mse_checkpoint(
    path: Path | str,
    *,
    model: IGNITEv4ContinuousMSEModel,
    ema: dv4.ModelEMAV4 | None,
    opt: Any | None,
    step: int,
    val_mse: float,
    extra: Mapping[str, Any] | None = None,
) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    raw_model = model.module if isinstance(model, DDP) else model
    raw_model = getattr(raw_model, "_orig_mod", raw_model)
    doc: dict[str, Any] = {
        "model_type": "ignite_v4_continuous_mse",
        "step": int(step),
        "val_mse": float(val_mse),
        "cfg": raw_model.cfg.to_dict(),
        "fsq_levels": list(raw_model.target_codec.fsq_levels),
        "grid_sources": dict(raw_model.target_codec.grid_sources),
        "param_summary": raw_model.param_summary(),
        "model": {k: v.detach().cpu() for k, v in raw_model.state_dict().items()},
    }
    if ema is not None:
        doc["ema"] = ema.state_dict()
    if opt is not None:
        doc["optimizer"] = opt.state_dict()
    if extra:
        doc.update(dict(extra))
    tmp = p.with_name(f"{p.name}.{os.getpid()}.tmp")
    try:
        torch.save(doc, tmp)
        os.replace(tmp, p)
    finally:
        tmp.unlink(missing_ok=True)
    return p


def load_mse_checkpoint(
    path: Path | str,
    *,
    device: str | torch.device = "cpu",
    use_ema: bool = True,
    dropout: float = 0.0,
    grad_ckpt_mode: str = "none",
) -> tuple[IGNITEv4ContinuousMSEModel, dv4.IGNITEv4Config, dict[str, Any]]:
    doc = torch.load(Path(path), map_location="cpu", weights_only=False)
    cfg = dv4.IGNITEv4Config.from_dict(doc["cfg"])
    cfg.dropout = float(dropout)
    cfg.grad_ckpt_mode = str(grad_ckpt_mode)
    # Buffers (centres/mid/scale/fsq_table) are persisted in state_dict, so synthetic init is overwritten cleanly!
    target_codec = ContinuousTargetCodecV4(
        cfg.modalities, ordered_grids=None, fsq_levels=doc.get("fsq_levels", FSQ_LEVELS_V4)
    )
    model = IGNITEv4ContinuousMSEModel(cfg, target_codec)
    sd = doc["model"]
    if use_ema and isinstance(doc.get("ema"), Mapping):
        raw_ema = doc["ema"]
        ema_shadow = raw_ema["shadow"] if isinstance(raw_ema.get("shadow"), Mapping) else raw_ema
        # Overlay EMA parameter weights onto full state_dict (preserve exact FP32 target_codec buffers!)
        merged = dict(sd)
        for k, v in ema_shadow.items():
            if k in merged and not str(k).startswith("target_codec."):
                merged[k] = v.to(dtype=merged[k].dtype) if isinstance(v, Tensor) else v
        sd = merged
    model.load_state_dict(sd, strict=True)
    if isinstance(doc.get("grid_sources"), Mapping):
        model.target_codec.grid_sources = {str(k): str(v) for k, v in doc["grid_sources"].items()}
    model = model.to(torch.device(device)).eval()
    return model, cfg, doc


# ---------------------------------------------------------------------------
# Continuous Decoding -> Exact eval_v3 & SimulatorBench Physical Dicts
# ---------------------------------------------------------------------------


def _load_v4_eval_rollout_module():
    """Import sibling ``scripts/mast/v4_eval_rollout.py`` cleanly without mutating sys.path."""
    script_path = Path(__file__).resolve().with_name("v4_eval_rollout.py")
    spec = importlib.util.spec_from_file_location("_v4_eval_rollout_helper", script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load {script_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def decode_continuous_rollout_to_physical(
    *,
    shot_id: int,
    k0: int,
    n_frames: int,
    t0_s: float,
    present: Mapping[str, bool],
    gt_codes: Mapping[str, Tensor],
    gt_soft: Mapping[str, Tensor],
    pred_cont: Mapping[str, Tensor],
    target_codec: ContinuousTargetCodecV4,
    bundle: Any,
    load_camera: bool = True,
) -> dict[str, Any]:
    """Decode continuous MSE rollout predictions (ZERO discrete snapping) into ``eval_v3`` physical format."""
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r".*torch\.jit\.script.*is deprecated.*",
            category=FutureWarning,
        )
        from tokamak_foundation_model.ignite import eval_dynamics as ev

    gt_c = {m: c[:n_frames] for m, c in gt_codes.items()}
    pers_c = {
        m: torch.cat([c[:k0], c[k0 - 1 : k0].expand(n_frames - k0, -1)], dim=0)
        for m, c in gt_c.items()
    }

    def _ensure_coord_map_no_nvrtc(codec: Any, dev: torch.device) -> None:
        # Pre-populate ev._COORD_MAPS on CPU to avoid CUDA int64 .prod() NVRTC arch bug on sm_120/Vera Rubin.
        key = id(codec)
        if key not in ev._COORD_MAPS:
            fsq = codec.quantizer.fsq
            levels_cpu = fsq._levels.detach().cpu()
            n_codes = 1
            for lv in levels_cpu.tolist():
                n_codes *= int(lv)
            index = torch.arange(n_codes, device=fsq._levels.device)
            level_index = fsq.indices_to_level_indices(index).float().cpu()
            target = fsq.indices_to_codes(index).float().cpu()
            design = torch.cat([level_index, torch.ones_like(level_index[:, :1])], dim=1)
            weight = torch.linalg.lstsq(design.double(), target.double()).solution.float()
            ev._COORD_MAPS[key] = (levels_cpu.to(dev), weight.to(dev))

    def _decode_fsq_continuous(codec: Any, z_centered: Tensor, chunk: int = 24) -> np.ndarray:
        _ensure_coord_map_no_nvrtc(codec, bundle.device)
        coords01 = fsq_centered_to_coords01(z_centered[:n_frames])  # (F, n_tok, 4) in [0, 1]
        return ev.decode_flat_chunked(codec, coords01, bundle.device, chunk=chunk)

    def _decode_fsq_codes(codec: Any, c_f: Tensor, chunk: int = 24) -> np.ndarray:
        return ev.decode_flat_chunked(codec, c_f[:n_frames].long(), bundle.device, chunk=chunk)

    def _cont_to_soft_pair(mod_name: str, grids: fc_v3.GridSet) -> tuple[np.ndarray, np.ndarray]:
        v_raw = target_codec.std_to_raw(mod_name, pred_cont[mod_name][:n_frames]).squeeze(-1).cpu().numpy()
        return fc_v3.encode_soft_values(grids, v_raw)

    # 1. Mirnov OMV & CC (continuous FSQ coords -> 2D log10 spectrograms)
    mirnov_out: dict[str, dict[str, Any]] = {}
    for mod in tb_v3.MIRNOV_MODALITIES:
        if mod in bundle.spectro_codecs and mod in gt_c and bool(present.get(mod, True)):
            codec_entry = bundle.spectro_codecs[mod]
            codec = codec_entry[0] if isinstance(codec_entry, tuple) else codec_entry
            cfg_m = codec_entry[1] if isinstance(codec_entry, tuple) and len(codec_entry) > 1 else None
            ceil_raw = _decode_fsq_codes(codec, gt_c[mod])
            roll_raw = _decode_fsq_continuous(codec, pred_cont[mod])
            pers_raw = _decode_fsq_codes(codec, pers_c[mod])
            if cfg_m is not None:
                from tokamak_foundation_model.ignite.mast.v2 import phase_a_codecs as v2_pa

                ceil_lp = v2_pa.destandardize_mirnov_to_log10(ceil_raw, cfg_m)
                roll_lp = v2_pa.destandardize_mirnov_to_log10(roll_raw, cfg_m)
                pers_lp = v2_pa.destandardize_mirnov_to_log10(pers_raw, cfg_m)
            else:
                ceil_lp, roll_lp, pers_lp = ceil_raw, roll_raw, pers_raw
            audit_info = (bundle.tokeye_audit or {}).get(mod, {}).get(int(shot_id))
            probe_ok = np.asarray(
                audit_info.get("probe_ok", [True] * ceil_lp.shape[1]) if audit_info else [True] * ceil_lp.shape[1],
                dtype=bool,
            )[: ceil_lp.shape[1]]
            mirnov_out[mod] = {
                "truth": ceil_lp,
                "ceiling": ceil_lp,
                "rollout": roll_lp,
                "persistence": pers_lp,
                "probe_ok": probe_ok,
            }

    # 2. FastTS 50 kHz D-alpha, SXR-Upper, SXR-Lower (continuous FSQ coords -> 50 kHz physical waveforms)
    fastts_out: dict[str, dict[str, Any]] = {}
    for mod in tb_v3.FASTTS_MODALITIES:
        if mod in bundle.fastts_codecs and mod in gt_c and bool(present.get(mod, True)):
            codec_entry = bundle.fastts_codecs[mod]
            codec = codec_entry[0] if isinstance(codec_entry, tuple) else codec_entry
            ceil_std = _decode_fsq_codes(codec, gt_c[mod])
            roll_std = _decode_fsq_continuous(codec, pred_cont[mod])
            pers_std = _decode_fsq_codes(codec, pers_c[mod])
            try:
                from tokamak_foundation_model.ignite.mast import transform
                from tokamak_foundation_model.ignite.mast.v3 import fastts_data_v3

                sig_name, _ = fastts_data_v3.FASTTS_SIGNALS[mod]
                st = bundle.v1_stats.get(sig_name)

                def _to_phys_3d(arr: np.ndarray) -> np.ndarray:
                    if st is None:
                        return arr
                    nf_a, nc_a, nt_a = arr.shape
                    flat = arr.transpose(1, 0, 2).reshape(nc_a, nf_a * nt_a)
                    return transform.to_physical(flat, st).reshape(nc_a, nf_a, nt_a).transpose(1, 0, 2)

                ceil_w = _to_phys_3d(ceil_std)
                roll_w = _to_phys_3d(roll_std)
                pers_w = _to_phys_3d(pers_std)
                live_ch = fastts_data_v3.compute_shot_channel_liveness(ceil_w, None, mod)
                h_idx = np.flatnonzero(live_ch)
                if h_idx.size == 0:
                    h_idx = np.arange(ceil_w.shape[1], dtype=np.int64)
            except Exception:
                ceil_w, roll_w, pers_w = ceil_std, roll_std, pers_std
                h_idx = np.arange(ceil_w.shape[1], dtype=np.int64)
            fastts_out[mod] = {
                "truth": ceil_w,
                "ceiling": ceil_w,
                "rollout": roll_w,
                "persistence": pers_w,
                "healthy_idx": h_idx,
            }

    # 3. Slow 29 signals + actuators_out (continuous physical/PCA values -> SI via exact soft two-bin decode)
    slow_groups = ("efit_scalars", "efit_shape_psi", "thomson_te", "thomson_ne", "magnetics_slow")
    slow_block: dict[str, Any] = {"truth": {}, "ceiling": {}, "rollout": {}, "persistence": {}, "frame_idx": {}}
    act_out_block: dict[str, Any] | None = None
    if bundle.fixed_bundle is not None:
        slow_gt_mods = {g: gt_c[g] for g in slow_groups if g in gt_c}
        slow_gt_soft = {g: gt_soft[g][:n_frames] for g in slow_groups if g in gt_soft}
        slow_pers_mods = {g: pers_c[g] for g in slow_groups if g in pers_c}
        slow_pr_lo: dict[str, np.ndarray] = {}
        slow_pr_w: dict[str, np.ndarray] = {}
        for g in slow_gt_mods:
            lo_g, w_g = _cont_to_soft_pair(g, bundle.fixed_bundle.codecs[g].grids)
            slow_pr_lo[g] = lo_g
            slow_pr_w[g] = w_g

        if len(slow_gt_soft) == len(slow_gt_mods):
            gt_s = bundle.fixed_bundle.decode_soft_to_signals(slow_gt_mods, slow_gt_soft, n_frames=n_frames)
        else:
            gt_s = bundle.fixed_bundle.decode_to_signals(slow_gt_mods, n_frames=n_frames)
        pr_s = bundle.fixed_bundle.decode_soft_to_signals(slow_pr_lo, slow_pr_w, n_frames=n_frames)
        pe_s = bundle.fixed_bundle.decode_to_signals(slow_pers_mods, n_frames=n_frames)
        slow_block["truth"] = gt_s
        slow_block["ceiling"] = gt_s
        slow_block["rollout"] = pr_s
        slow_block["persistence"] = pe_s
        slow_block["frame_idx"] = {
            sig: np.repeat(np.arange(n_frames, dtype=np.int64), max(1, arr.shape[-1] // max(n_frames, 1)))[
                : arr.shape[-1]
            ]
            for sig, arr in gt_s.items()
        }

        if "actuators_out" in gt_c and "actuators_out" in bundle.fixed_bundle.codecs:
            ao_codec = bundle.fixed_bundle.codecs["actuators_out"]
            gt_a = (
                ao_codec.decode_soft_pair(gt_c["actuators_out"], gt_soft["actuators_out"][:n_frames], n_frames=n_frames)
                if "actuators_out" in gt_soft
                else ao_codec.decode_codes(gt_c["actuators_out"], n_frames=n_frames)
            )
            lo_a, w_a = _cont_to_soft_pair("actuators_out", ao_codec.grids)
            pr_a = ao_codec.decode_soft_pair(lo_a, w_a, n_frames=n_frames)
            pe_a = ao_codec.decode_codes(pers_c["actuators_out"], n_frames=n_frames)
            act_fi = {
                sig: np.repeat(np.arange(n_frames, dtype=np.int64), max(1, arr.shape[-1] // max(n_frames, 1)))[
                    : arr.shape[-1]
                ]
                for sig, arr in gt_a.items()
            }
            act_out_block = {"truth": gt_a, "ceiling": gt_a, "rollout": pr_a, "persistence": pe_a, "frame_idx": act_fi}

    # 4. Camera RGB (continuous FSQ coords + continuous stats -> 120x160 frames)
    cam_out: dict[str, Any] | None = None
    if (
        load_camera
        and bundle.camera_codec is not None
        and bundle.camera_fit is not None
        and bool(present.get("camera_rgb", False))
        and "camera_rgb" in gt_c
        and "camera_rgb_stats" in gt_c
    ):
        cam_stats_codec = fc_v3.CameraStatsCodecV3.from_camera_fit(bundle.camera_fit)
        h_cam = int(bundle.camera_codec.cfg.height)
        w_cam = int(bundle.camera_codec.cfg.width)

        # Ground truth camera frames
        m_gt, s_gt = (
            cam_stats_codec.decode_soft_pair(gt_c["camera_rgb_stats"], gt_soft["camera_rgb_stats"][:n_frames])
            if "camera_rgb_stats" in gt_soft
            else cam_stats_codec.decode_codes(gt_c["camera_rgb_stats"])
        )
        c_t = gt_c["camera_rgb"].detach().cpu().long()
        cb_cam = int(bundle.camera_codec.codebook_size)
        valid_gt = ((c_t >= 0) & (c_t < cb_cam)).all(dim=1).numpy() & np.isfinite(m_gt) & np.isfinite(s_gt)
        u_gt = np.full((n_frames, h_cam, w_cam), np.nan, dtype=np.float32)
        c_gt = np.full((n_frames, h_cam, w_cam), np.nan, dtype=np.float32)
        v_idx = np.flatnonzero(valid_gt)
        if v_idx.size > 0:
            z_rec = ev.decode_flat_chunked(bundle.camera_codec, c_t[torch.from_numpy(v_idx)], bundle.device)
            sc = np.maximum(s_gt[v_idx], float(bundle.camera_fit.s_floor)).astype(np.float32)
            u_v = z_rec[:, 0, 0] * sc[:, None, None] + m_gt[v_idx].astype(np.float32)[:, None, None]
            u_gt[v_idx] = u_v
            c_gt[v_idx] = np.expm1(np.clip(u_v, -20.0, 20.0))

        # Continuous MSE predicted camera frames
        lo_cs, w_cs = _cont_to_soft_pair("camera_rgb_stats", cam_stats_codec.grids)
        m_pr, s_pr = cam_stats_codec.decode_soft_pair(lo_cs, w_cs)
        u_pr = np.full((n_frames, h_cam, w_cam), np.nan, dtype=np.float32)
        c_pr = np.full((n_frames, h_cam, w_cam), np.nan, dtype=np.float32)
        if v_idx.size > 0:
            coords_pr = fsq_centered_to_coords01(pred_cont["camera_rgb"][torch.from_numpy(v_idx)])
            _ensure_coord_map_no_nvrtc(bundle.camera_codec, bundle.device)
            z_pr = ev.decode_flat_chunked(bundle.camera_codec, coords_pr, bundle.device)
            sc_p = np.maximum(np.nan_to_num(s_pr[v_idx], nan=float(bundle.camera_fit.s_floor)), float(bundle.camera_fit.s_floor)).astype(np.float32)
            m_p = np.nan_to_num(m_pr[v_idx], nan=0.0).astype(np.float32)
            u_pv = z_pr[:, 0, 0] * sc_p[:, None, None] + m_p[:, None, None]
            u_pr[v_idx] = u_pv
            c_pr[v_idx] = np.expm1(np.clip(u_pv, -20.0, 20.0))

        cam_out = {
            "present": True,
            "truth": c_gt,
            "rollout": c_pr,
            "truth_u": u_gt,
            "rollout_u": u_pr,
            "frame_valid": valid_gt,
            "times_s": t0_s + (np.arange(n_frames, dtype=np.float64) + 0.5) * tb_v3.DT_FRAME_S,
        }

    # 5. v4 Tier-1 continuous decoding (sxr_tangential, bolometer, summary_extra, eq_profiles, cxrs, sxr_level_stats)
    v4_tier1: dict[str, Any] = {}
    if bundle.sxr_tangential_codec is not None and "sxr_tangential" in gt_c and bool(present.get("sxr_tangential", False)):
        st_codec = bundle.sxr_tangential_codec[0] if isinstance(bundle.sxr_tangential_codec, tuple) else bundle.sxr_tangential_codec
        gt_st = _decode_fsq_codes(st_codec, gt_c["sxr_tangential"])
        ro_st = _decode_fsq_continuous(st_codec, pred_cont["sxr_tangential"])
        pe_st = _decode_fsq_codes(st_codec, pers_c["sxr_tangential"])
        if bundle.sxr_tangential_stats is not None:
            def _denorm_st(arr: np.ndarray) -> np.ndarray:
                nf_a, nc_a, nt_a = arr.shape
                flat = arr.transpose(1, 0, 2).reshape(nc_a, nf_a * nt_a)
                return bundle.sxr_tangential_stats.denormalize(flat).reshape(nc_a, nf_a, nt_a).transpose(1, 0, 2)

            gt_st = _denorm_st(gt_st)
            ro_st = _denorm_st(ro_st)
            pe_st = _denorm_st(pe_st)
        try:
            ch_live = codecs_v4.compute_sxr_tangential_liveness(gt_st, None)
            h_idx_st = np.flatnonzero(ch_live)
            if h_idx_st.size == 0:
                h_idx_st = np.arange(gt_st.shape[1], dtype=np.int64)
        except Exception:
            h_idx_st = np.arange(gt_st.shape[1], dtype=np.int64)
        v4_tier1["sxr_tangential"] = {
            "truth": gt_st,
            "rollout": ro_st,
            "persistence": pe_st,
            "healthy_idx": h_idx_st,
        }

    t1 = bundle.tier1_codecs
    if t1 is not None:
        zeros_w = lambda c: torch.zeros(c.shape, dtype=torch.float32)  # noqa: E731
        _gt_w = lambda mod: gt_soft[mod][:n_frames] if mod in gt_soft else zeros_w(gt_c[mod])  # noqa: E731

        if "bolometer" in gt_c and bool(present.get("bolometer", False)):
            bp_gt, bt_gt = t1.decode_bolometer_soft(gt_c["bolometer"], _gt_w("bolometer"))
            lo_b, w_b = _cont_to_soft_pair("bolometer", t1.grids["bolometer"])
            bp_ro, bt_ro = t1.decode_bolometer_soft(lo_b, w_b)
            bp_pe, bt_pe = t1.decode_bolometer_soft(pers_c["bolometer"], zeros_w(pers_c["bolometer"]))
            v4_tier1["bolometer"] = {
                "truth_power": bp_gt, "rollout_power": bp_ro, "persistence_power": bp_pe,
                "truth_total": bt_gt, "rollout_total": bt_ro, "persistence_total": bt_pe,
            }
        if "summary_extra" in gt_c and bool(present.get("summary_extra", False)):
            lo_se, w_se = _cont_to_soft_pair("summary_extra", t1.grids["summary_extra"])
            v4_tier1["summary_extra"] = {
                "truth": t1.decode_summary_extra_soft(gt_c["summary_extra"], _gt_w("summary_extra")),
                "rollout": t1.decode_summary_extra_soft(lo_se, w_se),
                "persistence": t1.decode_summary_extra_soft(pers_c["summary_extra"], zeros_w(pers_c["summary_extra"])),
            }
        if "eq_profiles" in gt_c and bool(present.get("eq_profiles", False)):
            lo_eq, w_eq = _cont_to_soft_pair("eq_profiles", t1.grids["eq_profiles"])
            v4_tier1["eq_profiles"] = {
                "truth": t1.decode_eq_profiles_soft(gt_c["eq_profiles"], _gt_w("eq_profiles")),
                "rollout": t1.decode_eq_profiles_soft(lo_eq, w_eq),
                "persistence": t1.decode_eq_profiles_soft(pers_c["eq_profiles"], zeros_w(pers_c["eq_profiles"])),
            }
        if "cxrs" in gt_c and bool(present.get("cxrs", False)):
            ti_gt, vi_gt = t1.decode_cxrs_soft(gt_c["cxrs"], _gt_w("cxrs"))
            lo_cx, w_cx = _cont_to_soft_pair("cxrs", t1.grids["cxrs"])
            ti_ro, vi_ro = t1.decode_cxrs_soft(lo_cx, w_cx)
            ti_pe, vi_pe = t1.decode_cxrs_soft(pers_c["cxrs"], zeros_w(pers_c["cxrs"]))
            v4_tier1["cxrs"] = {
                "truth_ti": ti_gt, "rollout_ti": ti_ro, "persistence_ti": ti_pe,
                "truth_vi": vi_gt, "rollout_vi": vi_ro, "persistence_vi": vi_pe,
            }
        if "sxr_level_stats" in gt_c and bool(present.get("sxr_level_stats", False)):
            g_sls = t1.grids["sxr_level_stats"]
            lo_sl, w_sl = _cont_to_soft_pair("sxr_level_stats", g_sls)
            v4_tier1["sxr_level_stats"] = {
                "truth": fc_v3.decode_soft_pair_values(g_sls, gt_c["sxr_level_stats"], _gt_w("sxr_level_stats")),
                "rollout": fc_v3.decode_soft_pair_values(g_sls, lo_sl, w_sl),
                "persistence": fc_v3.decode_soft_pair_values(g_sls, pers_c["sxr_level_stats"], zeros_w(pers_c["sxr_level_stats"])),
            }

    return {
        "shot": int(shot_id),
        "k0": int(k0),
        "n_frames": int(n_frames),
        "t0_s": float(t0_s),
        "present": dict(present),
        "mirnov": mirnov_out,
        "fastts": fastts_out,
        "slow": slow_block,
        "actuators_out": act_out_block,
        "camera": cam_out,
        "v4_tier1": v4_tier1,
    }


def compute_fastts_50khz_bandwidth_summary(
    shot_records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compute Subich ICML 2025 50 kHz spectral coherence & effective bandwidth ``f_eff`` across FastTS."""
    metric_keys = (
        "f_eff_hz",
        "f_eff_fraction",
        "subich_law_mae",
        "high_freq_amp_ratio_mean",
        "spec_div",
        "spec_res",
    )
    per_mod: dict[str, dict[str, list[float]]] = {
        m: {k: [] for k in metric_keys}
        for m in tb_v3.FASTTS_MODALITIES
    }
    for rec in shot_records:
        k0 = int(rec["k0"])
        dec = rec["decoded_seeds"][0]
        for mod in tb_v3.FASTTS_MODALITIES:
            block = dec.get("fastts", {}).get(mod)
            if not block:
                continue
            truth = np.asarray(block["truth"][k0:], dtype=np.float64)  # (H, C, 250)
            roll = np.asarray(block["rollout"][k0:], dtype=np.float64)
            h_idx = np.asarray(block.get("healthy_idx", np.arange(truth.shape[1])), dtype=np.int64)
            if truth.shape[0] < 2 or h_idx.size == 0:
                continue
            # Concatenate rollout frames along time per healthy channel -> (C_live, H * 250)
            t_1d = truth[:, h_idx, :].transpose(1, 0, 2).reshape(h_idx.size, -1)
            r_1d = roll[:, h_idx, :].transpose(1, 0, 2).reshape(h_idx.size, -1)
            for ci in range(min(4, h_idx.size)):
                if not (np.isfinite(t_1d[ci]).all() and np.isfinite(r_1d[ci]).all()):
                    continue
                if np.std(t_1d[ci]) <= 1e-12:
                    continue
                res = mse_critique_metrics.compute_subich_spectral_coherence(
                    r_1d[ci], t_1d[ci], mode="1d", fs=50_000.0
                )
                for key in metric_keys:
                    src_key = "f_eff" if key == "f_eff_hz" else key
                    val = res.get(src_key)
                    if val is not None and math.isfinite(float(val)):
                        per_mod[mod][key].append(float(val))
    summary: dict[str, Any] = {}
    for mod, d in per_mod.items():
        summary[mod] = {
            k: (float(np.median(v)) if v else float("nan"))
            for k, v in d.items()
        }
        summary[mod]["n_series"] = int(len(d["f_eff_hz"]))
    return summary


def evaluate_mse_rollout_cohort(
    ckpt_path: Path | str,
    *,
    shots: Sequence[int] | None = None,
    split: str = "val",
    cache_dir: Path | str = timebase_v4.DEFAULT_V4_CACHE_DIR,
    v4_codecs_dir: Path | str = timebase_v4.DEFAULT_V4_CODECS_DIR,
    v3_codecs_dir: Path | str = timebase_v4.DEFAULT_V3_CODECS_DIR,
    k0: int = timebase_v4.K0_SEED_DEFAULT,
    horizon: int = timebase_v4.EVAL_ROLLOUT_FRAMES,
    n_shots: int = 24,
    use_ema: bool = True,
    load_camera: bool = True,
    load_tokeye: bool = True,
    include_sanity: bool = True,
    allow_sealed_test: bool = False,
    sealed_log_path: Path | str = DEFAULT_V4_SEALED_TEST_LOG,
    device: str | torch.device = "auto",
    out_eval: Path | str | None = None,
    out_plots: Path | str | None = None,
    max_plot_shots: int = 3,
    save_simbench_cache: bool = True,
    model_override: IGNITEv4ContinuousMSEModel | None = None,
    bundle_override: Any | None = None,
) -> dict[str, Any]:
    """Evaluate continuous MSE model rollouts directly through ``eval_v3.evaluate_decoded_cohort_v3``."""
    ckpt_p = Path(ckpt_path)
    eval_v3.check_sealed_test_guard(
        split,
        allow_sealed_test=allow_sealed_test,
        eval_key="rollout_v4_mse",
        ckpt_tag=ckpt_p.stem,
        sealed_log_path=sealed_log_path,
    )

    dev = (
        torch.device(device)
        if isinstance(device, torch.device)
        else (
            torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
            if str(device).strip().lower() == "auto"
            else torch.device(device)
        )
    )
    if model_override is not None:
        mse_model = model_override.to(dev).eval()
        step = 0
    else:
        mse_model, _, doc = load_mse_checkpoint(ckpt_p, device=dev, use_ema=use_ema)
        step = int(doc.get("step", 0))

    v4_ev = _load_v4_eval_rollout_module()
    if bundle_override is not None:
        bundle = bundle_override
    else:
        # Load all 13 v3 + 6 v4 codecs using v4_eval_rollout's verified loader (dummy model_override!)
        bundle = v4_ev.load_v4_model_and_codecs(
            ckpt_p,
            cache_dir=cache_dir,
            v4_codecs_dir=v4_codecs_dir,
            v3_codecs_dir=v3_codecs_dir,
            device=dev,
            load_tokeye=load_tokeye,
            load_camera=load_camera,
            model_override=mse_model,  # type: ignore[arg-type]
            step_override=step,
        )

    cdir = Path(cache_dir)
    if shots is None:
        if str(split).strip().lower() == "test":
            eval_shots = [int(s) for s in bundle.splits["test"] if (cdir / f"{s}.pt").is_file()][: int(n_shots)]
        else:
            eval_shots = v4_ev.curate_eval_val_cohort_v4(cdir, n_shots=int(n_shots))
    else:
        eval_shots = [int(s) for s in shots]

    shot_records: list[dict[str, Any]] = []
    simbench_payload: dict[int, dict[str, Any]] = {}

    for sh in eval_shots:
        sp = cdir / f"{int(sh)}.pt"
        if not sp.is_file():
            continue
        entry = torch.load(sp, map_location="cpu", weights_only=False)
        n_total = int(entry.get("n_frames", entry["actuators"].shape[0]))
        n_f = min(n_total, int(k0) + int(horizon))
        if n_f <= int(k0):
            continue
        present = {m.name: bool((entry.get("present") or {}).get(m.name, True)) for m in mse_model.cfg.modalities}
        gt_codes = {m.name: torch.as_tensor(entry["codes"][m.name][:n_f], dtype=torch.long) for m in mse_model.cfg.modalities}
        raw_sw = entry.get("soft_hi_weight") or {}
        gt_soft = {
            m.name: torch.as_tensor(raw_sw[m.name][:n_f], dtype=torch.float32)
            for m in mse_model.cfg.modalities
            if m.ordered_soft and m.name in raw_sw
        }
        acts = torch.as_tensor(entry["actuators"][:n_f], dtype=torch.float32).unsqueeze(0)  # (1, F, D_act)
        pres_vec = torch.tensor(
            [[1.0 if present[m.name] else 0.0 for m in mse_model.cfg.modalities]], dtype=torch.float32
        )
        gt_codes_b = {k: v.unsqueeze(0) for k, v in gt_codes.items()}
        gt_soft_b = {k: v.unsqueeze(0) for k, v in gt_soft.items()}
        gt_vals_b, gt_obs_b = mse_model.target_codec.codes_to_continuous(
            gt_codes_b, gt_soft_b, present=pres_vec
        )

        pred_vals_b, pred_term = mse_model.rollout_continuous(
            gt_vals_b, gt_obs_b, acts, k0=int(k0), n_frames=n_f, present=present
        )
        pred_cont = {k: v[0] for k, v in pred_vals_b.items()}  # (F, n_tok, dim_m)
        t0_s = float(entry.get("t0_s", 0.0))
        live_mask = (
            np.asarray(entry["live"][:n_f], dtype=bool)
            if entry.get("live") is not None
            else np.ones(n_f, dtype=bool)
        )

        dec = decode_continuous_rollout_to_physical(
            shot_id=int(sh),
            k0=int(k0),
            n_frames=n_f,
            t0_s=t0_s,
            present=present,
            gt_codes=gt_codes,
            gt_soft=gt_soft,
            pred_cont=pred_cont,
            target_codec=mse_model.target_codec,
            bundle=bundle,
            load_camera=load_camera,
        )
        gt_term: dict[str, Any] = {
            "phase_id": entry["phase_id"][:n_f].long().cpu().numpy() if entry.get("phase_id") is not None else None,
            "hazard_target": entry["hazard_target"][:n_f].long().cpu().numpy() if entry.get("hazard_target") is not None else None,
            "hazard_mask": entry["hazard_mask"][:n_f].bool().cpu().numpy() if entry.get("hazard_mask") is not None else None,
            "ttd_targets": entry["ttd_targets"][:n_f].float().cpu().numpy() if entry.get("ttd_targets") is not None else None,
            "termination": dict(entry.get("termination") or {}),
        }
        n_live = int(entry.get("n_live", int(live_mask.sum())))
        rec = {
            "shot": int(sh),
            "k0": int(k0),
            "n_frames": int(n_f),
            "n_live": n_live,
            "horizon": int(n_f - int(k0)),
            "t0_s": t0_s,
            "dt_s": float(entry.get("dt_s", timebase_v4.DT_FRAME_S)),
            "live_mask": live_mask,
            "present": present,
            "gt_codes": gt_codes,
            "gt_soft": gt_soft,
            "actuators_edited": acts[0].cpu(),
            "gt_termination": gt_term,
            "pred_termination": pred_term,
            "step": int(step),
            "decoded_seeds": [dec],
        }
        shot_records.append(rec)
        if save_simbench_cache:
            simbench_payload[int(sh)] = {
                "shot": int(sh),
                "k0": int(k0),
                "n_frames": int(n_f),
                "t0_s": t0_s,
                "dt_s": float(entry.get("dt_s", timebase_v4.DT_FRAME_S)),
                "slow": dec["slow"],
                "actuators_out": dec["actuators_out"],
            }

    if not shot_records:
        raise RuntimeError(f"No valid cached shots found for evaluation in {cdir}")

    # Exact apples-to-apples v3 S_phys scorecard (direct pass into eval_v3.evaluate_decoded_cohort_v3!)
    # Run JTFS / TokEye scoring on CPU to avoid sm_100/sm_120 NVRTC complex.abs() JIT crash.
    score_dev = torch.device("cpu")
    tokeye_for_score = bundle.tokeye_model.to(score_dev) if bundle.tokeye_model is not None else None
    scorecard = eval_v3.evaluate_decoded_cohort_v3(
        shot_records,
        ckpt_path=ckpt_p,
        step=step,
        split=split,
        seeds=[0],
        inference_meta={
            "model_type": "ignite_v4_continuous_mse",
            "k0": int(k0),
            "horizon": int(horizon),
            "n_seeds": 1,
            "deterministic_continuous_mse": True,
            "use_ema": bool(use_ema),
            "history_cache": True,
        },
        tokeye_model=tokeye_for_score,
        device=score_dev,
        signal_stds=bundle.signal_stds,
        run_sanity=include_sanity,
        dt_frame_s=timebase_v4.DT_FRAME_S,
    )
    scorecard["version"] = "v4_5ms_continuous_mse"
    scorecard["model_type"] = "ignite_v4_continuous_mse"
    scorecard["n_modalities"] = int(mse_model.cfg.n_modalities)
    scorecard["tokens_per_frame"] = int(mse_model.cfg.tokens_per_frame)
    ps = mse_model.param_summary()
    scorecard["n_params_m"] = float(ps["total_params"] / 1e6)
    scorecard["n_trunk_params_m"] = float(ps["trunk_params"] / 1e6)
    scorecard["fastts_50khz_bandwidth"] = compute_fastts_50khz_bandwidth_summary(shot_records)
    scorecard["v4_tier1"] = v4_ev.score_v4_tier1_cohort(shot_records)
    scorecard["termination"] = v4_ev.score_termination_cohort_v4(shot_records)
    scorecard = spectral_metrics.sanitize_json(scorecard)

    if str(split).strip().lower() == "test":
        eval_v3.record_sealed_test_done(
            "rollout_v4_mse",
            ckpt_path=ckpt_p,
            ckpt_tag=ckpt_p.stem,
            shots=[int(r["shot"]) for r in shot_records],
            metadata={"physical_score": scorecard.get("physical_score")},
            sealed_log_path=sealed_log_path,
        )

    if out_eval is not None:
        od = Path(out_eval)
        od.mkdir(parents=True, exist_ok=True)
        (od / "scorecard.json").write_text(
            json.dumps(scorecard, indent=2, default=str) + "\n", encoding="utf-8"
        )
        if save_simbench_cache:
            torch.save(
                {
                    "model_label": f"v4_continuous_mse_step{step}",
                    "ckpt": str(ckpt_p),
                    "shots": simbench_payload,
                },
                od / "decoded_rollouts_simbench.pt",
            )

    if out_plots is not None:
        pdir = Path(out_plots)
        pdir.mkdir(parents=True, exist_ok=True)
        try:
            v4_ev._plot_v4_dashboard(scorecard, pdir, stem="v4_mse_rollout_dashboard")
            for rec in shot_records[: max(0, int(max_plot_shots))]:
                sh = int(rec["shot"])
                v4_ev._plot_v4_shot_2d_mirnov(rec, bundle, pdir / f"rollout_2d_{sh}.png")
                v4_ev._plot_v4_shot_camera(rec, bundle, pdir / f"rollout_camera_{sh}.png")
                v4_ev._plot_v4_shot_1d(rec, bundle, pdir / f"rollout_1d_{sh}.png")
        except Exception as exc:
            warnings.warn(f"Plot rendering skipped due to: {exc}", RuntimeWarning, stacklevel=2)

    return scorecard


# ---------------------------------------------------------------------------
# Distributed Training Loop (Exact Parity with v4_train_dynamics.py)
# ---------------------------------------------------------------------------


class _MSETrainingLossWrapper(nn.Module):
    """DDP + ``torch.compile`` wrapper routing ``forward(...)`` through ``training_loss(...)``."""

    def __init__(self, model: IGNITEv4ContinuousMSEModel) -> None:
        super().__init__()
        self.model = model

    def forward(
        self,
        batch: Mapping[str, Any],
        *,
        mod_weights: Mapping[str, float] | None = None,
        term_loss_weight: float = 0.1,
        act_drop_p: float = 0.0,
        ss_mse_prob: float = 0.0,
        ss_frac: float | Tensor = 0.0,
        do_ss: bool | None = None,
    ) -> tuple[Tensor, dict[str, float]]:
        return self.model.training_loss(
            batch,
            mod_weights=mod_weights,
            term_loss_weight=term_loss_weight,
            act_drop_p=act_drop_p,
            ss_mse_prob=ss_mse_prob,
            ss_frac=ss_frac,
            do_ss=do_ss,
        )


def _collate_mse_batch(samples: list[dict[str, Any]]) -> dict[str, Any]:
    """Minimal zero-sync CPU collator for continuous MSE training."""
    out: dict[str, Any] = {
        "shot": torch.tensor([int(s["shot"]) for s in samples], dtype=torch.long),
        "live": torch.stack([s["live"] for s in samples], dim=0),
        "actuators": torch.stack([s["actuators"] for s in samples], dim=0),
        "present": torch.stack([s["present"] for s in samples], dim=0),
        "codes": {
            m: torch.stack([s["codes"][m] for s in samples], dim=0) for m in samples[0]["codes"]
        },
        "soft_hi_weight": {
            m: torch.stack([s["soft_hi_weight"][m] for s in samples], dim=0)
            for m in samples[0].get("soft_hi_weight", {})
        },
    }
    for k in ("phase_id", "hazard_target", "hazard_mask", "ttd_targets"):
        if k in samples[0]:
            out[k] = torch.stack([s[k] for s in samples], dim=0)
    return out


def _setup_distributed(backend: str, force_cpu: bool) -> tuple[int, int, int, torch.device]:
    if force_cpu or not torch.cuda.is_available():
        return 0, 1, 0, torch.device("cpu")
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    if world_size > 1 and not dist.is_initialized():
        be = "nccl" if backend == "auto" else backend
        dist.init_process_group(backend=be)
    return rank, world_size, local_rank, device


@torch.no_grad()
def _evaluate_val_mse(
    model: IGNITEv4ContinuousMSEModel,
    val_loader: DataLoader,
    *,
    max_batches: int,
    mod_weights: Mapping[str, float],
    term_loss_weight: float,
    amp_bf16: bool,
    device: torch.device,
    world_size: int,
) -> dict[str, float]:
    was_training = model.training
    model.eval()
    sums: dict[str, float] = {}
    n_b = 0
    amp_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if (amp_bf16 and device.type == "cuda")
        else contextlib.nullcontext()
    )
    for bi, batch in enumerate(val_loader):
        if max_batches > 0 and bi >= max_batches:
            break
        with amp_ctx:
            _, m = model.training_loss(
                batch,
                mod_weights=mod_weights,
                term_loss_weight=term_loss_weight,
                act_drop_p=0.0,
                ss_mse_prob=0.0,
            )
        for k, v in m.items():
            sums[k] = sums.get(k, 0.0) + float(v)
        n_b += 1

    if world_size > 1 and dist.is_initialized():
        keys = sorted(sums.keys())
        vec = torch.tensor([sums[k] for k in keys] + [float(n_b)], device=device, dtype=torch.float64)
        dist.all_reduce(vec, op=dist.ReduceOp.SUM)
        tot_n = max(float(vec[-1].item()), 1.0)
        out = {k: float(vec[i].item()) / tot_n for i, k in enumerate(keys)}
    else:
        denom = max(n_b, 1)
        out = {k: v / denom for k, v in sums.items()}
    if was_training:
        model.train()
    return out


def _parse_int_list(raw: str | None) -> list[int] | None:
    if not raw:
        return None
    return [int(x.strip()) for x in str(raw).split(",") if x.strip()]


def subsample_shots_deterministic(
    shots: Sequence[int],
    cap: int,
    *,
    seed: int = 42,
) -> list[int]:
    """Deterministically subsample ``cap`` shots across all campaigns (never chronological prefix)."""
    ordered = sorted(int(s) for s in shots)
    c = int(cap)
    if c <= 0 or c >= len(ordered):
        return ordered
    return sorted(random.Random(int(seed)).sample(ordered, c))


def permute_shots_deterministic(
    shots: Sequence[int],
    *,
    seed: int = 777,
) -> list[int]:
    """Deterministically permute shot IDs so fixed-batch validation spans all MAST campaigns."""
    ordered = [int(s) for s in shots]
    if len(ordered) <= 1:
        return ordered
    perm = np.random.default_rng(int(seed)).permutation(len(ordered))
    return [ordered[int(i)] for i in perm]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Exp B: Matched-capacity FAIR-MAST v4 Continuous MSE Baseline (train & eval)",
        add_help=True,
    )
    p.add_argument("--mode", default="train", choices=("train", "eval", "train_and_eval"))
    p.add_argument("--cache_dir", default=str(dv4.DEFAULT_CACHE_DIR))
    p.add_argument("--v3_codecs_dir", default=str(timebase_v4.DEFAULT_V3_CODECS_DIR))
    p.add_argument("--v4_codecs_dir", default=str(timebase_v4.DEFAULT_V4_CODECS_DIR))
    p.add_argument("--camera_fit_dir", default="", help="Optional path to camera_fit_v1 (auto-detected if empty)")
    p.add_argument(
        "--allow_uniform_fallback",
        type=int,
        default=0,
        help="Allow synthetic [-1,1] fallback if frozen Ordered-256 codec grids are missing (1 for synthetic unit tests ONLY!)",
    )
    p.add_argument("--out_dir", required=True)
    p.add_argument("--ckpt", default="", help="Checkpoint path for --mode eval")
    p.add_argument("--resume_ckpt", default="", help="Optional checkpoint to resume --mode train from")
    p.add_argument("--ddp_backend", default="auto", choices=("auto", "nccl", "gloo"))
    p.add_argument("--force_cpu", type=int, default=0)

    # Architecture (matched presets with v4_train_dynamics.py)
    p.add_argument(
        "--preset",
        default="d1024_L16",
        choices=("custom", "smoke_d512", "d1024_L16", "d1024_L24", "v4_1b"),
    )
    p.add_argument("--d_model", type=int, default=1024)
    p.add_argument("--depth", type=int, default=16)
    p.add_argument("--n_heads", type=int, default=16)
    p.add_argument("--ffn_mult", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--grad_ckpt", default="0", choices=("0", "1", "none", "full", "selective"))
    p.add_argument("--act_cross_attn", type=int, default=1)
    p.add_argument("--actuator_dim", type=int, default=0)
    p.add_argument("--window_frames", type=int, default=64)
    p.add_argument("--use_termination_head", type=int, default=1)
    p.add_argument("--term_loss_weight", type=float, default=0.1)

    # Optimization & speed
    p.add_argument("--optimizer", default="muon", choices=("muon", "adamw"))
    p.add_argument("--lr_schedule", default="wsd", choices=("wsd", "cosine"))
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--accum_steps", type=int, default=4)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--min_lr_ratio", type=float, default=0.0)
    p.add_argument("--warmup_steps", type=int, default=300)
    p.add_argument("--decay_steps", type=int, default=-1, help="-1 = 20%% of total steps")
    p.add_argument("--decay_shape", default="sqrt", choices=("sqrt", "linear", "cosine"))
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--adamw_weight_decay", type=float, default=0.05)
    p.add_argument("--muon_momentum", type=float, default=0.95)
    p.add_argument("--muon_ns_steps", type=int, default=5)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--ema", type=int, default=1)
    p.add_argument("--ema_decay", type=float, default=0.999)
    p.add_argument("--ema_every", type=int, default=4)
    p.add_argument("--compile", type=int, default=0)
    p.add_argument("--amp_bf16", type=int, default=1)
    p.add_argument("--preload_ram", type=int, default=1)
    p.add_argument("--act_drop_p", type=float, default=0.0)
    p.add_argument("--ss_mse_prob", "--ss_prob", dest="ss_mse_prob", type=float, default=0.0)
    p.add_argument("--ss_final_frac", type=float, default=0.0)
    p.add_argument("--ss_ramp_steps", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)

    # Logging, checkpointing & data caps
    p.add_argument("--train_cap", type=int, default=0)
    p.add_argument("--val_cap", type=int, default=0)
    p.add_argument("--val_every", type=int, default=1000)
    p.add_argument("--val_batches", type=int, default=32)
    p.add_argument("--ckpt_every", type=int, default=2000)
    p.add_argument("--log_every", type=int, default=25)

    # Eval arguments (--mode eval / train_and_eval)
    p.add_argument("--eval_split", default="val", choices=("val", "test"))
    p.add_argument("--eval_shots", default="", help="Optional comma-separated shot IDs")
    p.add_argument("--eval_n_shots", type=int, default=24)
    p.add_argument("--k0", type=int, default=timebase_v4.K0_SEED_DEFAULT)
    p.add_argument("--horizon", type=int, default=timebase_v4.EVAL_ROLLOUT_FRAMES)
    p.add_argument("--use_ema", type=int, default=1)
    p.add_argument("--max_plot_shots", type=int, default=3)
    p.add_argument("--allow_sealed_test", action="store_true")
    return p


def _build_cfg_from_args(args: argparse.Namespace, actuator_dim: int) -> dv4.IGNITEv4Config:
    ckpt_map = {"0": "none", "1": "full", "none": "none", "full": "full", "selective": "selective"}
    gckpt = ckpt_map[str(args.grad_ckpt)]
    if args.preset != "custom":
        cfg = dv4.IGNITEv4Config.from_preset(
            args.preset,
            dropout=float(args.dropout),
            grad_ckpt_mode=gckpt,
            act_cross_attn=bool(args.act_cross_attn),
            actuator_dim=int(actuator_dim),
            train_frames=int(args.window_frames),
            use_termination_head=bool(args.use_termination_head),
        )
    else:
        cfg = dv4.IGNITEv4Config(
            d_model=int(args.d_model),
            depth=int(args.depth),
            n_heads=int(args.n_heads),
            ffn_mult=int(args.ffn_mult),
            dropout=float(args.dropout),
            grad_ckpt_mode=gckpt,
            act_cross_attn=bool(args.act_cross_attn),
            actuator_dim=int(actuator_dim),
            train_frames=int(args.window_frames),
            use_termination_head=bool(args.use_termination_head),
        )
    return cfg


def train_mse_baseline(args: argparse.Namespace) -> Path:
    rank, world_size, local_rank, device = _setup_distributed(args.ddp_backend, bool(args.force_cpu))
    is_main = rank == 0
    torch.manual_seed(int(args.seed) + rank)
    np.random.seed(int(args.seed) + rank)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    cdir = Path(args.cache_dir)
    out_dir = Path(args.out_dir)
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)

    splits = json.loads((cdir / "splits.json").read_text(encoding="utf-8"))
    train_shots = [int(s) for s in splits["train"] if (cdir / f"{int(s)}.pt").is_file()]
    val_shots = [int(s) for s in splits["val"] if (cdir / f"{int(s)}.pt").is_file()]
    if int(args.train_cap) > 0:
        train_shots = subsample_shots_deterministic(train_shots, int(args.train_cap), seed=42)
    if int(args.val_cap) > 0:
        val_shots = subsample_shots_deterministic(val_shots, int(args.val_cap), seed=42)
    # Deterministically permute val_shots so fixed val_batches spans early/mid/late campaigns (AUDIT-012)
    val_shots = permute_shots_deterministic(val_shots, seed=int(args.seed) + 777)
    if not train_shots or not val_shots:
        raise RuntimeError(f"Empty train ({len(train_shots)}) or val ({len(val_shots)}) shots in {cdir}")

    # Auto-detect actuator_dim cleanly from first cached shot
    if int(args.actuator_dim) > 0:
        act_dim = int(args.actuator_dim)
    else:
        first_entry = torch.load(cdir / f"{train_shots[0]}.pt", map_location="cpu", weights_only=False)
        act_dim = int(first_entry["actuators"].shape[-1])

    cfg = _build_cfg_from_args(args, actuator_dim=act_dim)
    ordered_grids = load_ordered_grids_v4(
        v3_codecs_dir=args.v3_codecs_dir,
        v4_codecs_dir=args.v4_codecs_dir,
        camera_fit_dir=(args.camera_fit_dir or None),
    )
    target_codec = ContinuousTargetCodecV4(cfg.modalities, ordered_grids=ordered_grids)
    fallback_mods = sorted(k for k, v in target_codec.grid_sources.items() if v == "uniform_fallback")
    if fallback_mods and not bool(args.allow_uniform_fallback):
        raise RuntimeError(
            f"[AUDIT-017] Missing frozen Ordered-256 codec grids for {fallback_mods}! "
            f"Verify --v3_codecs_dir={args.v3_codecs_dir}, --v4_codecs_dir={args.v4_codecs_dir}, "
            f"and camera_fit_v1 ({args.camera_fit_dir or 'CAMERA_FIT_DIR_DEFAULT'}) exist on this node "
            "(pass --allow_uniform_fallback 1 ONLY for synthetic unit tests)."
        )
    model = IGNITEv4ContinuousMSEModel(cfg, target_codec).to(device)
    ps = model.param_summary()

    if is_main:
        print(
            f"[v4_mse] preset={args.preset} total={ps['total_params']/1e6:.2f}M "
            f"(trunk={ps['trunk_params']/1e6:.2f}M, io={ps['io_params']/1e6:.2f}M) "
            f"world={world_size} bs={args.batch_size}x{args.accum_steps}x{world_size}="
            f"{args.batch_size*args.accum_steps*world_size} F={cfg.train_frames} opt={args.optimizer}",
            flush=True,
        )
        (out_dir / "config.json").write_text(
            json.dumps(
                {
                    "args": vars(args),
                    "cfg": cfg.to_dict(),
                    "param_summary": ps,
                    "grid_sources": target_codec.grid_sources,
                    "n_train_shots": len(train_shots),
                    "n_val_shots": len(val_shots),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    opt = build_v4_optimizer(
        model,
        optimizer_type=str(args.optimizer),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
        adamw_weight_decay=float(args.adamw_weight_decay),
        muon_momentum=float(args.muon_momentum),
        muon_ns_steps=int(args.muon_ns_steps),
    )

    # AUDIT-016: ALWAYS store ModelEMAV4 shadow in FP32 so decay=0.999 updates never round to 0 in BF16!
    ema = (
        dv4.ModelEMAV4(
            model,
            decay=float(args.ema_decay),
            update_every=int(args.ema_every),
            dtype=torch.float32,
        )
        if bool(args.ema)
        else None
    )
    start_step = 0
    if getattr(args, "resume_ckpt", ""):
        res_doc = torch.load(Path(args.resume_ckpt), map_location="cpu", weights_only=False)
        model.load_state_dict(res_doc["model"], strict=True)
        if ema is not None and isinstance(res_doc.get("ema"), Mapping):
            ema.load_state_dict(res_doc["ema"])
        if isinstance(res_doc.get("optimizer"), Mapping):
            opt.load_state_dict(res_doc["optimizer"])
        start_step = int(res_doc.get("step", 0))
        if is_main:
            print(f"[v4_mse] resumed from {args.resume_ckpt} at step={start_step}", flush=True)

    train_model: nn.Module = _MSETrainingLossWrapper(model)
    if bool(args.compile) and device.type == "cuda":
        train_model = torch.compile(train_model, fullgraph=False)  # type: ignore[assignment]
    if world_size > 1:
        ddp_kwargs: dict[str, Any] = {
            "gradient_as_bucket_view": True,
            "static_graph": int(args.accum_steps) == 1,
        }
        if device.type == "cuda":
            ddp_kwargs["device_ids"] = [local_rank]
            ddp_kwargs["output_device"] = local_rank
        train_model = DDP(train_model, **ddp_kwargs)

    train_ds = dv4.V4FrameCodeDataset(
        cdir,
        train_shots,
        modalities=cfg.modalities,
        window_frames=int(args.window_frames),
        window_sample="live",
        preload_ram=bool(args.preload_ram),
    )
    val_ds = dv4.V4FrameCodeDataset(
        cdir,
        val_shots,
        modalities=cfg.modalities,
        window_frames=int(args.window_frames),
        window_sample="first",
        preload_ram=bool(args.preload_ram),
    )
    train_sampler = (
        DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True, seed=int(args.seed))
        if world_size > 1
        else None
    )
    val_sampler = (
        DistributedSampler(val_ds, num_replicas=world_size, rank=rank, shuffle=False)
        if world_size > 1
        else None
    )
    nw = int(args.num_workers)
    train_loader = DataLoader(
        train_ds,
        batch_size=int(args.batch_size),
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=nw,
        collate_fn=_collate_mse_batch,
        drop_last=len(train_ds) >= int(args.batch_size) * world_size,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(nw > 0),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=int(args.batch_size),
        shuffle=False,
        sampler=val_sampler,
        num_workers=min(2, nw),
        collate_fn=_collate_mse_batch,
        drop_last=False,
        pin_memory=(device.type == "cuda"),
    )

    total_steps = int(args.steps)
    decay_steps = int(args.decay_steps) if int(args.decay_steps) >= 0 else max(1, int(round(0.20 * total_steps)))
    mod_weights = dv4.DEFAULT_V4_MOD_WEIGHTS
    amp_bf16 = bool(args.amp_bf16) and (device.type == "cuda")

    csv_path = out_dir / "train_log.csv"
    jsonl_path = out_dir / "loss_history.jsonl"
    if is_main and not csv_path.is_file():
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(
                ["step", "loss", "mse_loss", "term_loss", "mse_mirnov", "mse_fastts", "mse_camera", "mse_slow", "mse_tier1", "lr", "gnorm", "sec_per_step"]
            )

    epoch = 0
    train_ds.set_epoch(epoch)
    if train_sampler is not None:
        train_sampler.set_epoch(epoch)
    it = iter(train_loader)
    best_val = float("inf")
    best_step = start_step
    best_ckpt = out_dir / "dynamics_best_val.pt"
    latest_ckpt = out_dir / "dynamics_latest.pt"

    # Rank-synced deterministic CPU RNG for hoisted scheduled-sampling coin-flip (zero torch.compile break & zero DDP divergence!)
    ss_rng = random.Random(int(args.seed) * 100003 + 7)
    accum_init = max(1, int(args.accum_steps))
    for _ in range(start_step * accum_init):
        ss_rng.random()
    ss_frac_buf = torch.zeros((), device=device, dtype=torch.float32)

    train_model.train()
    for step in range(start_step + 1, total_steps + 1):
        t0 = time.perf_counter()
        if str(args.lr_schedule) == "wsd":
            lr_now = dv4.wsd_lr(
                step - 1,
                total_steps=total_steps,
                base_lr=float(args.lr),
                warmup_steps=int(args.warmup_steps),
                decay_steps=decay_steps,
                min_lr_ratio=float(args.min_lr_ratio),
                decay_shape=str(args.decay_shape),
            )
        else:
            if step <= int(args.warmup_steps):
                lr_now = float(args.lr) * float(step) / max(1, int(args.warmup_steps))
            else:
                prog = (step - int(args.warmup_steps)) / max(1, total_steps - int(args.warmup_steps))
                lr_now = float(args.lr) * (
                    float(args.min_lr_ratio) + 0.5 * (1.0 - float(args.min_lr_ratio)) * (1.0 + math.cos(math.pi * prog))
                )
        for pg in opt.param_groups:
            pg["lr"] = lr_now * float(pg.get("lr_scale", 1.0))

        opt.zero_grad(set_to_none=True)
        acc_metrics: dict[str, float] = {}
        accum = max(1, int(args.accum_steps))
        ss_ramp = float(args.ss_ramp_steps) if int(args.ss_ramp_steps) > 0 else max(1.0, 0.25 * total_steps)
        ss_now = min(float(args.ss_final_frac), float(args.ss_final_frac) * float(step) / max(1.0, ss_ramp))
        ss_frac_buf.fill_(ss_now)

        for micro in range(accum):
            try:
                batch = next(it)
            except StopIteration:
                epoch += 1
                train_ds.set_epoch(epoch)
                if train_sampler is not None:
                    train_sampler.set_epoch(epoch)
                it = iter(train_loader)
                batch = next(it)

            # Hoisted rank-synced SS decision (identical Python bool across all DDP ranks!)
            do_ss_now = bool(
                float(args.ss_mse_prob) > 0.0
                and ss_now > 0.0
                and (ss_rng.random() < float(args.ss_mse_prob))
            )

            sync_ctx = (
                train_model.no_sync()
                if (world_size > 1 and isinstance(train_model, DDP) and micro < accum - 1)
                else contextlib.nullcontext()
            )
            amp_ctx = (
                torch.amp.autocast("cuda", dtype=torch.bfloat16)
                if amp_bf16
                else contextlib.nullcontext()
            )
            with sync_ctx, amp_ctx:
                loss, m = train_model(
                    batch,
                    mod_weights=mod_weights,
                    term_loss_weight=float(args.term_loss_weight),
                    act_drop_p=float(args.act_drop_p),
                    ss_mse_prob=0.0,
                    ss_frac=ss_frac_buf,
                    do_ss=do_ss_now,
                )
                (loss / float(accum)).backward()
            for k, v in m.items():
                acc_metrics[k] = acc_metrics.get(k, 0.0) + float(v) / float(accum)

        gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), float(args.grad_clip)).item())
        opt.step()
        if ema is not None:
            ema.update(model, step)
        dt = time.perf_counter() - t0

        if is_main and (step == 1 or step % max(1, int(args.log_every)) == 0 or step == total_steps):
            print(
                f"step {step:6d}/{total_steps} | loss={acc_metrics['loss']:.4f} "
                f"(mse={acc_metrics['mse_loss']:.4f} mir={acc_metrics['mse_mirnov']:.4f} "
                f"fts={acc_metrics['mse_fastts']:.4f} slow={acc_metrics['mse_slow']:.4f} "
                f"term={acc_metrics['term_loss']:.4f}) | lr={lr_now:.2e} gnorm={gnorm:.2f} {dt:.3f}s",
                flush=True,
            )
            with open(csv_path, "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(
                    [
                        step,
                        acc_metrics["loss"],
                        acc_metrics["mse_loss"],
                        acc_metrics["term_loss"],
                        acc_metrics["mse_mirnov"],
                        acc_metrics["mse_fastts"],
                        acc_metrics["mse_camera"],
                        acc_metrics["mse_slow"],
                        acc_metrics["mse_tier1"],
                        lr_now,
                        gnorm,
                        dt,
                    ]
                )

        if (step % max(1, int(args.val_every)) == 0) or (step == total_steps):
            vm = _evaluate_val_mse(
                model,
                val_loader,
                max_batches=int(args.val_batches),
                mod_weights=mod_weights,
                term_loss_weight=float(args.term_loss_weight),
                amp_bf16=amp_bf16,
                device=device,
                world_size=world_size,
            )
            if is_main:
                print(
                    f"[val step {step:6d}] val_loss={vm['loss']:.4f} val_mse={vm['mse_loss']:.4f} "
                    f"(mir={vm['mse_mirnov']:.4f} fts={vm['mse_fastts']:.4f} cam={vm['mse_camera']:.4f} "
                    f"slow={vm['mse_slow']:.4f} t1={vm['mse_tier1']:.4f} term={vm['term_loss']:.4f})",
                    flush=True,
                )
                with open(jsonl_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"step": step, "train": acc_metrics, "val": vm, "lr": lr_now}) + "\n")
                if vm["mse_loss"] < best_val:
                    best_val = float(vm["mse_loss"])
                    best_step = int(step)
                    save_mse_checkpoint(best_ckpt, model=model, ema=ema, opt=None, step=step, val_mse=best_val)

        if is_main and ((step % max(1, int(args.ckpt_every)) == 0) or (step == total_steps)):
            save_mse_checkpoint(
                out_dir / f"dynamics_step{step:05d}.pt",
                model=model,
                ema=ema,
                opt=None,
                step=step,
                val_mse=best_val,
            )
            save_mse_checkpoint(latest_ckpt, model=model, ema=ema, opt=opt, step=step, val_mse=best_val)

    if is_main:
        (out_dir / "val_metrics.json").write_text(
            json.dumps({"best_val_mse": best_val, "best_step": best_step, "steps": total_steps}, indent=2) + "\n",
            encoding="utf-8",
        )
    if world_size > 1 and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()
    return best_ckpt if best_ckpt.is_file() else latest_ckpt


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.mode in ("train", "train_and_eval"):
        ckpt = train_mse_baseline(args)
        if args.mode == "train":
            return
        eval_ckpt = ckpt
    else:
        eval_ckpt = Path(args.ckpt) if args.ckpt else (Path(args.out_dir) / "dynamics_best_val.pt")

    if int(os.environ.get("RANK", "0")) == 0:
        out_eval = Path(args.out_dir) / f"eval_{args.eval_split}"
        out_plots = out_eval / "plots"
        dev = "cpu" if bool(args.force_cpu) else "auto"
        sc = evaluate_mse_rollout_cohort(
            eval_ckpt,
            shots=_parse_int_list(args.eval_shots),
            split=str(args.eval_split),
            cache_dir=args.cache_dir,
            v4_codecs_dir=args.v4_codecs_dir,
            v3_codecs_dir=args.v3_codecs_dir,
            k0=int(args.k0),
            horizon=int(args.horizon),
            n_shots=int(args.eval_n_shots),
            use_ema=bool(args.use_ema),
            allow_sealed_test=bool(args.allow_sealed_test),
            device=dev,
            out_eval=out_eval,
            out_plots=out_plots,
            max_plot_shots=int(args.max_plot_shots),
        )
        print(
            f"[v4_mse eval] S_phys={sc.get('physical_score')} slow_med={sc.get('slow', {}).get('median_nrmse')} "
            f"out={out_eval / 'scorecard.json'}",
            flush=True,
        )


if __name__ == "__main__":
    main()
