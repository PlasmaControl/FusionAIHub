"""TokaMark downstream benchmark finetuning & zero-shot rollout from IGNITE MAST v2."""

from __future__ import annotations

import copy
import csv
import dataclasses
import hashlib
import json
import math
import os
import queue
import threading
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.fft
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from ... import data as ignite_data
from ...dynamics import DynamicsBackbone
from ...dynamics_config import DynamicsConfig, ModalitySpec
from .. import baselines, cache, harness, paths, tasks, transform
from ..headroom import direct as headroom_direct
from ..headroom import table as headroom_table
from . import actuators, fastts_data, fixed_codecs, frame_cache, mirnov_data, phase_a_codecs, timebase

DEFAULT_CKPT_PATH: Path = Path(
    "/models/intermediate/mast/v2_25ms/runs/stage_b2_d1024/dynamics_step5000.pt"
)
DEFAULT_ACTUATOR_STATS_PATH: Path = Path(
    "/models/intermediate/mast/v2_25ms/codecs/actuator_stats_v2.npz"
)
DEFAULT_CODECS_DIR: Path = Path("/models/intermediate/mast/v2_25ms/codecs")
DEFAULT_RUNS_ROOT: Path = Path(
    "/models/intermediate/mast/v2_25ms/runs/tokamark_ft_b2s5000"
)
DEFAULT_EVAL_DIR: Path = Path("/models/intermediate/mast/v2_25ms/eval")
DEFAULT_HEADROOM_CSV: Path = Path("/models/intermediate/mast/stage0/headroom_table_all.csv")

# Canonical 13-modality layout of stage_b2_d1024/dynamics_step5000.pt (1,140 tokens/frame).
STAGE_B2_MODALITIES: tuple[ModalitySpec, ...] = (
    ModalitySpec("actuators_out", "slowts", 32, 65),
    ModalitySpec("camera_rgb", "video", 48, 1001),
    ModalitySpec("camera_rgb_stats", "slowts", 2, 65),
    ModalitySpec("dalpha", "fastts", 50, 1000),
    ModalitySpec("efit_scalars", "slowts", 34, 65),
    ModalitySpec("efit_shape_psi", "slowts", 96, 65),
    ModalitySpec("magnetics_slow", "slowts", 202, 65),
    ModalitySpec("mirnov_cc", "spectro", 192, 1000),
    ModalitySpec("mirnov_omv", "spectro", 192, 1000),
    ModalitySpec("sxr_lower", "fastts", 50, 1000),
    ModalitySpec("sxr_upper", "fastts", 50, 1000),
    ModalitySpec("thomson_ne", "slowts", 96, 65),
    ModalitySpec("thomson_te", "slowts", 96, 65),
)

# Signal -> v2 modality mapping (strictly diagnostic signals; actuators handled separately).
SIGNAL_TO_MODALITY: dict[str, str] = {
    **{s: "efit_scalars" for s in fixed_codecs.EFIT_SCALAR_SIGNALS},
    **{s: "efit_shape_psi" for s in fixed_codecs.EFIT_SHAPE_SIGNALS},
    fixed_codecs.THOMSON_TE_SIGNAL: "thomson_te",
    fixed_codecs.THOMSON_NE_SIGNAL: "thomson_ne",
    **{s: "magnetics_slow" for s in fixed_codecs.MAGNETICS_SLOW_SIGNALS},
    fastts_data.FASTTS_SIGNALS["dalpha"][0]: "dalpha",
    fastts_data.FASTTS_SIGNALS["sxr_upper"][0]: "sxr_upper",
    fastts_data.FASTTS_SIGNALS["sxr_lower"][0]: "sxr_lower",
    "magnetics-b_field_tor_probe_cc_field": "mirnov_cc",
    "magnetics-b_field_pol_probe_omv_voltage": "mirnov_omv",
}

# Token slices within fixed grouped modalities (exact match to fixed_codecs.py).
EFIT_SCALAR_SLICES: dict[str, tuple[int, int, int, int]] = {}
_off = 0
for _s in fixed_codecs.EFIT_SCALAR_SIGNALS:
    _ch = 2 if _s in ("equilibrium-x_point_r", "equilibrium-x_point_z") else 1
    _kt = fixed_codecs.EFIT_SCALARS_KT
    EFIT_SCALAR_SLICES[_s] = (_off, _off + _ch * _kt, _ch, _kt)
    _off += _ch * _kt

EFIT_SHAPE_SLICES: dict[str, tuple[int, int]] = {
    "equilibrium-lcfs_r": (0, 32),
    "equilibrium-lcfs_z": (32, 64),
    "equilibrium-psi": (64, 96),
}

_MAG_SHAPES: dict[str, int] = {
    "interferometer-n_e_line": 1,
    "magnetics-b_field_pol_probe_ccbv_field": 40,
    "magnetics-b_field_pol_probe_obr_field": 18,
    "magnetics-b_field_pol_probe_obv_field": 18,
    "magnetics-b_field_tor_probe_saddle_voltage": 12,
    "magnetics-flux_loop_flux": 15,
    "pf_active-coil_current": 10,
    "pf_active-solenoid_current": 1,
    "summary-ip": 1,
}
MAGNETICS_SLOW_SLICES: dict[str, tuple[int, int, int, int]] = {}
_off = 0
for _s in fixed_codecs.MAGNETICS_SLOW_SIGNALS:
    _ch = _MAG_SHAPES[_s]
    _kt = fixed_codecs.MAGNETICS_SLOW_KT[_s]
    MAGNETICS_SLOW_SLICES[_s] = (_off, _off + _ch * _kt, _ch, _kt)
    _off += _ch * _kt

# Exact Actuators v2 channel indices (within 0..53) for the 5 TokaMark actuator signals.
# CRITICAL: pf_active-coil_voltage (4,) maps strictly to 41..44 (P1, P2, P4, P5), NEVER 45 (XPC_FA DRIVE).
TOKAMARK_ACTUATOR_SLOTS: dict[str, tuple[int, ...]] = {
    "summary-power_nbi": (3,),
    "gas_injection-total_injected": (7,),
    "pf_active-coil_voltage": (41, 42, 43, 44),
    "pulse_schedule-i_plasma": (46,),
    "pulse_schedule-n_e_line": (47,),
}
ALLOWED_ACTUATOR_VALUE_INDICES: tuple[int, ...] = (3, 7, 41, 42, 43, 44, 46, 47)
ALLOWED_ACTUATOR_VALID_INDICES: tuple[int, ...] = tuple(
    i + actuators.D_ACT for i in ALLOWED_ACTUATOR_VALUE_INDICES
)  # (57, 61, 95, 96, 97, 98, 100, 101)
_ACT_SLOT_TO_COMPACT: dict[int, int] = {
    slot: idx for idx, slot in enumerate(ALLOWED_ACTUATOR_VALUE_INDICES)
}
_N_TOKAMARK_ACT_CHANNELS = len(ALLOWED_ACTUATOR_VALUE_INDICES)  # 8
_SUBFRAME_BINS_PER_FRAME = 5  # 25 ms / 5 ms = 5 sub-frames

LOG_COLUMNS = ["step", "train_loss", "val_nrmse", "seconds", "windows_per_s", "shots_per_batch"]
POOL_FACTOR: int = 8
POOL_RAM_BUDGET_BYTES: int = 512 * 1024 * 1024  # 512 MiB host-RAM ceiling per worker process


def validate_split_hygiene(
    split: str, *, role: str = "eval", allow_test: bool = False
) -> None:
    """Enforce strict split hygiene: train only on 'train', select on 'val_select', eval on 'val_report'."""
    if role == "train":
        if split != "train":
            raise ValueError(
                f"Split hygiene violation: training is restricted to 'train', got {split!r}"
            )
    elif role == "select":
        if split not in ("val_select", "val"):
            raise ValueError(
                f"Split hygiene violation: checkpoint selection requires 'val_select', got {split!r}"
            )
    elif role == "eval":
        if split not in harness.TEST_SPLITS:
            raise ValueError(f"Unknown eval split {split!r}; expected one of {harness.TEST_SPLITS}")
        if split == "test" and not allow_test:
            raise ValueError(
                "Split hygiene violation: 'test' split is strictly held out and sealed; "
                "use 'val_report' for interim evaluation (or pass allow_test=True only when authorized)."
            )
    else:
        raise ValueError(f"Unknown split hygiene role {role!r}")


@dataclass(frozen=True)
class TaskFrameGeometry:
    """Mapping between a TokaMark TaskSpec and the 25 ms world-model frame grid."""

    task_name: str
    f_in: int
    f_out: int
    f_out_start: int
    f_out_end: int
    f_total: int
    in_frame: bool


def compute_task_frame_geometry(
    task: tasks.TaskSpec,
    history_s: float | None = None,
) -> TaskFrameGeometry:
    """Compute exact 25 ms frame layout ``(F_in, F_out, F_total)`` for a TokaMark task."""
    dt_f = timebase.DT_FRAME_S
    eff_in_s = (
        float(history_s)
        if (not task.markovian and history_s is not None)
        else float(task.input_length)
    )
    f_in = max(1, math.ceil((eff_in_s - 1e-9) / dt_f))
    if float(task.delta) < 0.0:
        # Group 1: in-frame inference inside frame 0
        return TaskFrameGeometry(
            task_name=task.name,
            f_in=f_in,
            f_out=1,
            f_out_start=0,
            f_out_end=1,
            f_total=f_in,
            in_frame=True,
        )
    f_out = max(1, math.ceil((float(task.output_length) - 1e-9) / dt_f))
    f_total = f_in + f_out
    if f_total > timebase.MAX_FRAMES:
        raise ValueError(
            f"Task {task.name} requires f_total={f_total} > MAX_FRAMES={timebase.MAX_FRAMES}"
        )
    return TaskFrameGeometry(
        task_name=task.name,
        f_in=f_in,
        f_out=f_out,
        f_out_start=f_in,
        f_out_end=f_total,
        f_total=f_total,
        in_frame=False,
    )


def task_active_modalities(
    task: tasks.TaskSpec,
    canonical_order: Sequence[str] | None = None,
) -> tuple[str, ...]:
    """Return active v2 modality names for ``task`` in canonical checkpoint order."""
    used: set[str] = set()
    for s in (*task.inputs, *task.outputs):
        if s.name not in SIGNAL_TO_MODALITY:
            raise KeyError(f"Task {task.name}: signal {s.name!r} has no v2 modality mapping")
        used.add(SIGNAL_TO_MODALITY[s.name])
    order = (
        tuple(str(m) for m in canonical_order)
        if canonical_order is not None
        else tuple(m.name for m in STAGE_B2_MODALITIES)
    )
    return tuple(m for m in order if m in used)


def load_sliced_backbone(
    active_modality_names: Sequence[str],
    *,
    init: str = "pretrained",
    ckpt_path: Path | str | None = DEFAULT_CKPT_PATH,
    dropout: float = 0.1,
    grad_checkpointing: bool = False,
) -> tuple[DynamicsBackbone, DynamicsConfig, dict[str, Any]]:
    """Build a modality-sliced ``DynamicsBackbone`` and load pretrained weights with ``strict=True``."""
    if init not in ("pretrained", "scratch"):
        raise ValueError(f"init must be 'pretrained' or 'scratch', got {init!r}")

    ckpt: dict[str, Any] | None = None
    if ckpt_path is not None and (init == "pretrained" or Path(ckpt_path).is_file()):
        ckpt = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
        full_mods = tuple(ModalitySpec(*spec) for spec in ckpt["modalities"])
        d_model = int(ckpt.get("cfg_d_model", 1024))
        depth = int(ckpt.get("cfg_depth", 16))
        n_heads = int(ckpt.get("cfg_n_heads", 16))
        k0_seed = int(ckpt.get("cfg_k0", timebase.K0_SEED))
        n_predict = int(ckpt.get("cfg_n_predict", timebase.N_PREDICT))
        act_cross_attn = bool(ckpt.get("cfg_act_cross_attn", True))
        fsq_levels = tuple(int(x) for x in ckpt.get("cfg_fsq_levels", (8, 5, 5, 5)))
        latent_head = bool(ckpt.get("cfg_latent_head", False))
        src_sd = ckpt["model"]
        act_w = src_sd.get("backbone.act_embed.weight")
        actuator_dim = int(act_w.shape[1]) if act_w is not None else 2 * actuators.D_ACT
        ckpt_step = int(ckpt.get("step", 0))
    else:
        if init == "pretrained":
            raise FileNotFoundError(f"Pretrained checkpoint not found: {ckpt_path}")
        full_mods = STAGE_B2_MODALITIES
        d_model = 1024
        depth = 16
        n_heads = 16
        k0_seed = timebase.K0_SEED
        n_predict = timebase.N_PREDICT
        act_cross_attn = True
        fsq_levels = (8, 5, 5, 5)
        latent_head = False
        actuator_dim = 2 * actuators.D_ACT
        ckpt_step = 0

    active_set = set(active_modality_names)
    known_names = {m.name for m in full_mods}
    unknown = active_set - known_names
    if unknown:
        raise ValueError(f"Unknown modalities requested for slicing: {sorted(unknown)}")
    if not active_set:
        raise ValueError("active_modality_names cannot be empty")

    orig_indices = [i for i, m in enumerate(full_mods) if m.name in active_set]
    sub_mods = tuple(full_mods[i] for i in orig_indices)

    sub_cfg = DynamicsConfig(
        modalities=sub_mods,
        d_model=d_model,
        depth=depth,
        n_heads=n_heads,
        dropout=float(dropout),
        grad_checkpointing=bool(grad_checkpointing),
        k0_seed=k0_seed,
        n_predict=n_predict,
        act_cross_attn=act_cross_attn,
        actuator_dim=actuator_dim,
        latent_head=latent_head,
        fsq_levels=fsq_levels,
    )
    backbone = DynamicsBackbone(sub_cfg)

    missing_keys: list[str] = []
    unexpected_keys: list[str] = []
    if init == "pretrained":
        assert ckpt is not None
        src_sd = ckpt["model"]
        sliced_sd: dict[str, Tensor] = {}
        active_mod_names = {m.name for m in sub_mods}

        for k, v in src_sd.items():
            if not k.startswith("backbone."):
                continue
            sub_k = k[len("backbone.") :]
            if sub_k == "tok.modality_embed.weight":
                sliced_sd[sub_k] = v[orig_indices].clone()
            elif sub_k.startswith("tok.code_embed.") or sub_k.startswith("tok.pos_embed.") or sub_k.startswith("tok.heads."):
                parts = sub_k.split(".")
                if len(parts) >= 3 and parts[2] in active_mod_names:
                    sliced_sd[sub_k] = v.clone()
            else:
                sliced_sd[sub_k] = v.clone()

        incomp = backbone.load_state_dict(sliced_sd, strict=True)
        missing_keys = list(incomp.missing_keys)
        unexpected_keys = list(incomp.unexpected_keys)
        if missing_keys or unexpected_keys:
            raise RuntimeError(
                f"Strict sliced backbone load failed: missing={missing_keys}, unexpected={unexpected_keys}"
            )

    meta = {
        "init": init,
        "ckpt_path": str(ckpt_path) if ckpt_path is not None else None,
        "ckpt_step": ckpt_step,
        "orig_indices": orig_indices,
        "full_modalities": tuple(m.name for m in full_mods),
        "active_modalities": tuple(m.name for m in sub_mods),
        "tokens_per_frame": sub_cfg.tokens_per_frame,
        "missing_keys": missing_keys,
        "unexpected_keys": unexpected_keys,
    }
    return backbone, sub_cfg, meta


def load_actuator_mu_sd(
    stats_path: Path | str | None = DEFAULT_ACTUATOR_STATS_PATH,
) -> tuple[np.ndarray, np.ndarray]:
    """Load ``(mu_54, sd_54)`` float64 arrays from ``actuator_stats_v2.npz``."""
    if stats_path is not None and Path(stats_path).is_file():
        st = actuators.ActuatorStatsV2.load(stats_path)
        return np.asarray(st.mu, dtype=np.float64), np.asarray(st.sd, dtype=np.float64)
    return np.zeros(actuators.D_ACT, dtype=np.float64), np.ones(actuators.D_ACT, dtype=np.float64)


def _zero_linear(linear: nn.Linear) -> nn.Linear:
    nn.init.zeros_(linear.weight)
    if linear.bias is not None:
        nn.init.zeros_(linear.bias)
    return linear


def build_tokamark_actuator_tensor(
    actuators_dict: Mapping[str, Tensor],
    task: tasks.TaskSpec,
    *,
    f_in: int,
    f_total: int,
    mu_54: Tensor,
    sd_54: Tensor,
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    return_subframe: bool = False,
    history_s: float | None = None,
) -> tuple[Tensor, Tensor | None]:
    """Map ONLY ``task.actuators`` onto ``(B, F_total, 108)`` with zero leakage to unused slots.

    Returns ``(acts_108, subframe_80_or_None)``.
    """
    acts_108 = torch.zeros((batch_size, f_total, 2 * actuators.D_ACT), device=device, dtype=dtype)
    subframe_feat: Tensor | None = (
        torch.zeros(
            (batch_size, f_total, _SUBFRAME_BINS_PER_FRAME * 2 * _N_TOKAMARK_ACT_CHANNELS),
            device=device,
            dtype=dtype,
        )
        if return_subframe
        else None
    )
    if not task.actuators:
        return acts_108, subframe_feat

    eff_in_s = (
        float(history_s)
        if (not task.markovian and history_s is not None)
        else float(task.input_length)
    )
    for s in task.actuators:
        slots = TOKAMARK_ACTUATOR_SLOTS.get(s.name)
        if slots is None:
            raise KeyError(f"TokaMark actuator signal {s.name!r} has no Actuators v2 slot mapping")
        x = actuators_dict[s.name]  # (B, C, T_act) physical
        spf = max(1, round(timebase.DT_FRAME_S / float(s.dt)))  # 100 @ 4 kHz
        n_hist = round(eff_in_s / float(s.dt))
        start_samp = f_in * spf - n_hist
        t_act = int(x.shape[-1])
        total_buf = f_total * spf
        if start_samp < 0 or start_samp + t_act > total_buf:
            raise ValueError(
                f"Actuator {s.name}: start_samp={start_samp}, T_act={t_act} does not fit in "
                f"F_total*spf={total_buf}"
            )

        n_ch = int(s.values_shape[0])
        if len(slots) != n_ch:
            raise ValueError(f"Actuator {s.name}: expected {len(slots)} channels, got {n_ch}")

        buf = torch.full(
            (batch_size, n_ch, total_buf), float("nan"), device=device, dtype=torch.float32
        )
        buf[:, :, start_samp : start_samp + t_act] = x.to(device=device, dtype=torch.float32)
        buf_f = buf.reshape(batch_size, n_ch, f_total, spf)  # (B, C, F_total, spf)

        fin = torch.isfinite(buf_f)
        cnt = fin.sum(dim=-1)  # (B, C, F_total)
        has = cnt > 0
        vals_safe = torch.where(fin, buf_f, torch.zeros_like(buf_f))
        frame_mean = vals_safe.sum(dim=-1) / cnt.clamp_min(1).to(torch.float32)

        slot_idx = torch.tensor(slots, device=device, dtype=torch.long)
        mu_s = mu_54[slot_idx].view(1, n_ch, 1).to(device=device, dtype=torch.float32)
        sd_s = sd_54[slot_idx].clamp_min(1e-12).view(1, n_ch, 1).to(device=device, dtype=torch.float32)
        normed = torch.where(has, (frame_mean - mu_s) / sd_s, torch.zeros_like(frame_mean))
        valid_f = has.to(dtype)

        for c_i, sl in enumerate(slots):
            acts_108[:, :, sl] = normed[:, c_i, :].to(dtype)
            acts_108[:, :, actuators.D_ACT + sl] = valid_f[:, c_i, :]

        if subframe_feat is not None:
            sub_len = spf // _SUBFRAME_BINS_PER_FRAME
            buf_sub = buf_f[:, :, :, : _SUBFRAME_BINS_PER_FRAME * sub_len].reshape(
                batch_size, n_ch, f_total, _SUBFRAME_BINS_PER_FRAME, sub_len
            )
            fin_sub = torch.isfinite(buf_sub)
            cnt_sub = fin_sub.sum(dim=-1)
            has_sub = cnt_sub > 0
            mean_sub = torch.where(fin_sub, buf_sub, torch.zeros_like(buf_sub)).sum(dim=-1) / cnt_sub.clamp_min(1).to(torch.float32)
            norm_sub = torch.where(
                has_sub,
                (mean_sub - mu_s.unsqueeze(-1)) / sd_s.unsqueeze(-1),
                torch.zeros_like(mean_sub),
            )
            val_sub = has_sub.to(dtype)
            # Layout: per compact actuator channel c_comp, [norm(5), valid(5)]
            for c_i, sl in enumerate(slots):
                comp = _ACT_SLOT_TO_COMPACT[sl]
                base = comp * 2 * _SUBFRAME_BINS_PER_FRAME
                subframe_feat[:, :, base : base + _SUBFRAME_BINS_PER_FRAME] = norm_sub[:, c_i, :, :].to(dtype)
                subframe_feat[:, :, base + _SUBFRAME_BINS_PER_FRAME : base + 2 * _SUBFRAME_BINS_PER_FRAME] = val_sub[:, c_i, :, :]

    return acts_108, subframe_feat


class _FastTSInputAdapter(nn.Module):
    """Zero-init adapter mapping 50 kHz `(B, C, T_in)` into `(B, F_in, 50, d_model)`."""

    def __init__(self, sig_spec: tasks.SignalSpec, f_in: int, d_model: int):
        super().__init__()
        self.sig_name = sig_spec.name
        self.n_ch = int(sig_spec.values_shape[0])
        self.f_in = int(f_in)
        self.spf = fastts_data.FASTTS_SAMPLES_PER_FRAME  # 1250
        self.n_tok = 50
        self.samp_per_tok = self.spf // self.n_tok  # 25
        in_dim = 2 * self.n_ch * self.samp_per_tok
        self.proj = _zero_linear(nn.Linear(in_dim, d_model))

    def forward(self, x_std: Tensor) -> Tensor:
        b = x_std.shape[0]
        t_in = int(x_std.shape[-1])
        total = self.f_in * self.spf
        if t_in > total:
            x_std = x_std[..., -total:]
            t_in = total
        buf = torch.full((b, self.n_ch, total), float("nan"), device=x_std.device, dtype=torch.float32)
        buf[..., total - t_in :] = x_std.float()
        valid = torch.isfinite(buf)
        vals = torch.where(valid, buf, torch.zeros_like(buf))
        # (B, C, F_in, 50, 25) -> (B, F_in, 50, C, 25)
        v_tok = vals.reshape(b, self.n_ch, self.f_in, self.n_tok, self.samp_per_tok).permute(0, 2, 3, 1, 4)
        m_tok = valid.to(torch.float32).reshape(b, self.n_ch, self.f_in, self.n_tok, self.samp_per_tok).permute(0, 2, 3, 1, 4)
        feats = torch.cat(
            [v_tok.reshape(b, self.f_in, self.n_tok, -1), m_tok.reshape(b, self.f_in, self.n_tok, -1)],
            dim=-1,
        )
        return self.proj(feats.to(self.proj.weight.dtype))


class _MirnovInputAdapter(nn.Module):
    """Zero-init adapter mapping `(B, 3, 256, T_in)` linear power into `(B, F_in, 192, d_model)`."""

    def __init__(self, sig_spec: tasks.SignalSpec, f_in: int, d_model: int, t_in_expected: int = 146):
        super().__init__()
        self.sig_name = sig_spec.name
        self.f_in = int(f_in)
        self.n_freq_patch = 64
        self.n_time_patch = 3
        self.patch_f = 4
        self.n_ch = 3
        self.n_patches_t = self.f_in * self.n_time_patch  # 18 for F_in=6
        # Precompute time-bin assignment matrix (T_in, F_in * 3) for clean aligned pooling
        w_t = self._build_time_pool_weights(t_in_expected, self.n_patches_t)
        self.register_buffer("time_pool_w", w_t, persistent=False)
        # Features per (64, 3) token: mean(3*4=12) + max(3*4=12) + valid_frac(3*4=12) = 36
        self.proj = _zero_linear(nn.Linear(3 * self.n_ch * self.patch_f, d_model))

    @staticmethod
    def _build_time_pool_weights(t_in: int, n_patches: int) -> Tensor:
        w = torch.zeros(t_in, n_patches, dtype=torch.float32)
        for t in range(t_in):
            p = min(n_patches - 1, int(math.floor(t * n_patches / max(1, t_in))))
            w[t, p] = 1.0
        return w

    def forward(self, x_phys: Tensor) -> Tensor:
        b, c, f_bins, t_in = x_phys.shape
        valid = torch.isfinite(x_phys)
        x_safe = torch.where(valid, x_phys.float().clamp_min(0.0), torch.zeros_like(x_phys, dtype=torch.float32))
        logp = torch.log10(x_safe + 1e-12)
        feat = torch.where(valid, (logp + 8.0) / 4.0, torch.zeros_like(logp))
        val_f = valid.to(torch.float32)

        if t_in == self.time_pool_w.shape[0]:
            w_t = self.time_pool_w
        else:
            w_t = self._build_time_pool_weights(t_in, self.n_patches_t).to(device=x_phys.device)

        # Reshape freq to (64, 4) -> (B, 3, 64, 4, T_in)
        feat_p = feat.reshape(b, c, self.n_freq_patch, self.patch_f, t_in)
        val_p = val_f.reshape(b, c, self.n_freq_patch, self.patch_f, t_in)

        # Mean over valid samples per time patch
        sum_val = torch.einsum("bcfpt,tk->bcfpk", feat_p, w_t)
        cnt_val = torch.einsum("bcfpt,tk->bcfpk", val_p, w_t)
        cnt_tot = w_t.sum(dim=0).view(1, 1, 1, 1, -1).clamp_min(1.0)
        mean_p = sum_val / cnt_val.clamp_min(1.0)
        frac_p = cnt_val / cnt_tot

        # Max over valid samples per time patch (for sharp spectral mode lines)
        mask_p = (w_t > 0.5).t()  # (K, T_in)
        max_chunks = []
        neg_fill = torch.full_like(feat_p, -1e4)
        feat_masked = torch.where(val_p > 0.5, feat_p, neg_fill)
        for k in range(self.n_patches_t):
            cols = mask_p[k]
            if bool(cols.any()):
                m_k = feat_masked[..., cols].max(dim=-1).values
                has_k = (val_p[..., cols].sum(dim=-1) > 0.5)
                m_k = torch.where(has_k, m_k, torch.zeros_like(m_k))
            else:
                m_k = torch.zeros(b, c, self.n_freq_patch, self.patch_f, device=x_phys.device)
            max_chunks.append(m_k)
        max_p = torch.stack(max_chunks, dim=-1)  # (B, 3, 64, 4, K)

        # Reorder to (B, F_in, 64, 3, 3*4) matching SpectroCodec (freq_patch, time_patch) token layout
        def _to_tokens(z: Tensor) -> Tensor:
            # z: (B, 3, 64, 4, F_in*3) -> (B, F_in, 64, 3, 3*4)
            z = z.reshape(b, c, self.n_freq_patch, self.patch_f, self.f_in, self.n_time_patch)
            z = z.permute(0, 4, 2, 5, 1, 3)  # (B, F_in, 64, 3, 3, 4)
            return z.reshape(b, self.f_in, self.n_freq_patch * self.n_time_patch, c * self.patch_f)

        tok_feats = torch.cat([_to_tokens(mean_p), _to_tokens(max_p), _to_tokens(frac_p)], dim=-1)
        return self.proj(tok_feats.to(self.proj.weight.dtype))


class _MagneticsSlowInputAdapter(nn.Module):
    """Zero-init adapter mapping allowed ``magnetics_slow`` inputs into ``(B, F_in, 202, d_model)``."""

    def __init__(self, input_specs: Sequence[tasks.SignalSpec], f_in: int, d_model: int):
        super().__init__()
        self.f_in = int(f_in)
        self.n_tok = 202
        self.d_model = int(d_model)
        self.specs = tuple(input_specs)
        self.projs = nn.ModuleDict()
        for s in self.specs:
            lo, hi, n_ch, k_t = MAGNETICS_SLOW_SLICES[s.name]
            spf = max(1, round(timebase.DT_FRAME_S / float(s.dt)))
            self.projs[s.name] = _zero_linear(nn.Linear(2 * spf, k_t * d_model))

    def forward(self, inputs_std: Mapping[str, Tensor], batch_size: int, device: torch.device, dtype: torch.dtype) -> Tensor:
        out = torch.zeros((batch_size, self.f_in, self.n_tok, self.d_model), device=device, dtype=dtype)
        for s in self.specs:
            lo, hi, n_ch, k_t = MAGNETICS_SLOW_SLICES[s.name]
            spf = max(1, round(timebase.DT_FRAME_S / float(s.dt)))
            x = inputs_std[s.name]  # (B, C, T_in)
            t_in = int(x.shape[-1])
            total = self.f_in * spf
            if t_in > total:
                x = x[..., -total:]
                t_in = total
            buf = torch.full((batch_size, n_ch, total), float("nan"), device=device, dtype=torch.float32)
            buf[..., total - t_in :] = x.float()
            buf_f = buf.reshape(batch_size, n_ch, self.f_in, spf).permute(0, 2, 1, 3)  # (B, F_in, C, spf)
            valid = torch.isfinite(buf_f)
            vals = torch.where(valid, buf_f, torch.zeros_like(buf_f))
            feats = torch.cat([vals, valid.to(torch.float32)], dim=-1)  # (B, F_in, C, 2*spf)
            proj = self.projs[s.name]
            y = proj(feats.to(proj.weight.dtype))  # (B, F_in, C, k_t * d_model)
            out[:, :, lo:hi, :] = y.reshape(batch_size, self.f_in, n_ch * k_t, self.d_model).to(dtype)
        return out


class _ThomsonInputAdapter(nn.Module):
    """Factorized zero-init adapter mapping 120-ch Thomson `(B, 120, T_in)` into `(B, F_in, 96, d_model)`."""

    def __init__(self, sig_spec: tasks.SignalSpec, f_in: int, d_model: int):
        super().__init__()
        self.sig_name = sig_spec.name
        self.f_in = int(f_in)
        self.n_ch = int(sig_spec.values_shape[0])  # 120
        self.spf = max(1, round(timebase.DT_FRAME_S / float(sig_spec.dt)))  # 5
        self.n_comp = fixed_codecs.THOMSON_N_COMP  # 32
        self.k_t = fixed_codecs.THOMSON_KT  # 3
        self.comp_hidden = 32
        self.spatial = nn.Linear(2 * self.n_ch, self.n_comp * self.comp_hidden)
        self.temporal = _zero_linear(
            nn.Linear(self.spf * self.comp_hidden, self.k_t * d_model)
        )

    def forward(self, x_std: Tensor) -> Tensor:
        b = x_std.shape[0]
        t_in = int(x_std.shape[-1])
        total = self.f_in * self.spf
        if t_in > total:
            x_std = x_std[..., -total:]
            t_in = total
        buf = torch.full((b, self.n_ch, total), float("nan"), device=x_std.device, dtype=torch.float32)
        buf[..., total - t_in :] = x_std.float()
        # (B, 120, F_in, spf) -> (B, F_in, spf, 120)
        buf_f = buf.reshape(b, self.n_ch, self.f_in, self.spf).permute(0, 2, 3, 1)
        valid = torch.isfinite(buf_f)
        vals = torch.where(valid, buf_f, torch.zeros_like(buf_f))
        feats = torch.cat([vals, valid.to(torch.float32)], dim=-1)  # (B, F_in, spf, 240)
        h = self.spatial(feats.to(self.spatial.weight.dtype))  # (B, F_in, spf, 32*H)
        h = h.reshape(b, self.f_in, self.spf, self.n_comp, self.comp_hidden).permute(0, 1, 3, 2, 4)
        h = h.reshape(b, self.f_in, self.n_comp, self.spf * self.comp_hidden)
        out = self.temporal(h)  # (B, F_in, 32, 3*d_model)
        return out.reshape(b, self.f_in, self.n_comp * self.k_t, -1)


class _SignalReadoutHead(nn.Module):
    """Lightweight LayerNorm + Linear readout head decoding target tokens to ``(*values_shape, T_out)``."""

    def __init__(
        self,
        spec: tasks.SignalSpec,
        modality: str,
        d_model: int,
        geom: TaskFrameGeometry,
        t_out: int,
    ):
        super().__init__()
        self.spec = spec
        self.modality = modality
        self.d_model = int(d_model)
        self.geom = geom
        self.t_out = int(t_out)
        self.f_out = int(geom.f_out)
        self.t_per_frame = self.t_out // self.f_out if self.t_out % self.f_out == 0 else None

        if modality == "efit_scalars":
            lo, hi, n_ch, k_t = EFIT_SCALAR_SLICES[spec.name]
            self.tok_lo, self.tok_hi, self.n_ch, self.k_t = lo, hi, n_ch, k_t
            self.kind = "channel_tokens"
            assert self.t_per_frame is not None
            self.norm = nn.LayerNorm(k_t * d_model)
            self.proj = nn.Linear(k_t * d_model, self.t_per_frame)
        elif modality == "magnetics_slow":
            lo, hi, n_ch, k_t = MAGNETICS_SLOW_SLICES[spec.name]
            self.tok_lo, self.tok_hi, self.n_ch, self.k_t = lo, hi, n_ch, k_t
            self.kind = "channel_tokens"
            assert self.t_per_frame is not None
            self.norm = nn.LayerNorm(k_t * d_model)
            self.proj = nn.Linear(k_t * d_model, self.t_per_frame)
        elif modality == "efit_shape_psi":
            lo, hi = EFIT_SHAPE_SLICES[spec.name]
            self.tok_lo, self.tok_hi = lo, hi
            self.n_tok_slice = hi - lo  # 32
            self.out_flat = int(np.prod(spec.values_shape))
            assert self.t_per_frame is not None
            self.kind = "slice_bottleneck"
            self.norm = nn.LayerNorm(d_model)
            self.tok_proj = nn.Linear(d_model, 64)
            self.out_proj = nn.Linear(self.n_tok_slice * 64, self.out_flat * self.t_per_frame)
        elif modality in ("thomson_te", "thomson_ne"):
            self.tok_lo, self.tok_hi = 0, 96
            self.n_tok_slice = 96
            self.out_flat = int(np.prod(spec.values_shape))  # 120
            assert self.t_per_frame is not None
            self.kind = "slice_bottleneck"
            self.norm = nn.LayerNorm(d_model)
            self.tok_proj = nn.Linear(d_model, 64)
            self.out_proj = nn.Linear(self.n_tok_slice * 64, self.out_flat * self.t_per_frame)
        elif modality in ("dalpha", "sxr_lower", "sxr_upper"):
            self.n_ch = int(spec.values_shape[0])
            self.n_tok_slice = 50
            self.samp_per_tok = 25
            self.kind = "fastts_tokens"
            self.norm = nn.LayerNorm(d_model)
            self.proj = nn.Linear(d_model, self.n_ch * self.samp_per_tok)
        elif modality in ("mirnov_cc", "mirnov_omv"):
            self.n_ch = 3
            self.n_freq_patch = 64
            self.n_time_patch = 3
            self.patch_f = 4
            self.cols_per_patch = 9  # 4 * 3 * 9 = 108 >= 98
            self.kind = "mirnov_tokens"
            self.norm = nn.LayerNorm(d_model)
            self.proj = nn.Linear(d_model, self.n_ch * self.patch_f * self.cols_per_patch)
        else:
            raise ValueError(f"Unsupported output modality {modality!r}")

    def forward(self, h_mod: Tensor) -> Tensor:
        """Decode ``h_mod (B, F_out, m.n_tok, d_model)`` -> ``(B, *values_shape, T_out)`` in float32."""
        b = h_mod.shape[0]
        if self.kind == "channel_tokens":
            h_s = h_mod[:, :, self.tok_lo : self.tok_hi, :]  # (B, F_out, C*k_t, d)
            h_s = h_s.reshape(b, self.f_out, self.n_ch, self.k_t * self.d_model)
            y = self.proj(self.norm(h_s)).float()  # (B, F_out, C, T_per_frame)
            y = y.permute(0, 2, 1, 3).reshape(b, self.n_ch, self.f_out * self.t_per_frame)
            return y[..., : self.t_out].reshape(b, *self.spec.values_shape, self.t_out)

        if self.kind == "slice_bottleneck":
            h_s = h_mod[:, :, self.tok_lo : self.tok_hi, :]  # (B, F_out, n_tok_slice, d)
            z = self.tok_proj(self.norm(h_s)).reshape(b, self.f_out, -1)
            y = self.out_proj(z).float()  # (B, F_out, out_flat * T_per_frame)
            y = y.reshape(b, self.f_out, self.out_flat, self.t_per_frame)
            y = y.permute(0, 2, 1, 3).reshape(b, self.out_flat, self.f_out * self.t_per_frame)
            return y[..., : self.t_out].reshape(b, *self.spec.values_shape, self.t_out)

        if self.kind == "fastts_tokens":
            # (B, F_out, 50, d) -> (B, F_out, 50, C, 25) -> (B, C, F_out * 1250)
            y = self.proj(self.norm(h_mod)).float()
            y = y.reshape(b, self.f_out, self.n_tok_slice, self.n_ch, self.samp_per_tok)
            y = y.permute(0, 3, 1, 2, 4).reshape(b, self.n_ch, self.f_out * 1250)
            return y[..., : self.t_out]

        if self.kind == "mirnov_tokens":
            # h_mod: (B, F_out=4, 192, d) -> (B, F_out, 64, 3, d)
            y = self.proj(self.norm(h_mod)).float()
            y = y.reshape(
                b,
                self.f_out,
                self.n_freq_patch,
                self.n_time_patch,
                self.n_ch,
                self.patch_f,
                self.cols_per_patch,
            )
            # -> (B, 3, 64, 4, F_out, 3, 9) -> (B, 3, 256, F_out*27)
            y = y.permute(0, 4, 2, 5, 1, 3, 6).reshape(
                b,
                self.n_ch,
                self.n_freq_patch * self.patch_f,
                self.f_out * self.n_time_patch * self.cols_per_patch,
            )
            # Resample 108 cols cleanly to exact T_out=98 so all 12 time patches contribute uniformly
            if y.shape[-1] != self.t_out:
                y = F.interpolate(
                    y.reshape(b * self.n_ch, 256, -1),
                    size=self.t_out,
                    mode="linear",
                    align_corners=False,
                ).reshape(b, self.n_ch, 256, self.t_out)
            return y

        raise RuntimeError(f"Unhandled readout kind {self.kind!r}")


class LoRALinear(nn.Module):
    """Low-rank adapter around a frozen ``nn.Linear`` (``lora_B`` zero-initialized for exact step-0 equivalence)."""

    def __init__(
        self,
        base: nn.Linear,
        rank: int = 32,
        alpha: float = 64.0,
        dropout: float = 0.05,
    ):
        super().__init__()
        if rank <= 0:
            raise ValueError(f"LoRA rank must be > 0, got {rank}")
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = float(alpha) / float(self.rank)
        self.drop = nn.Dropout(float(dropout)) if float(dropout) > 0.0 else nn.Identity()
        self.lora_A = nn.Parameter(
            torch.empty(
                self.rank,
                base.in_features,
                dtype=base.weight.dtype,
                device=base.weight.device,
            )
        )
        self.lora_B = nn.Parameter(
            torch.zeros(
                base.out_features,
                self.rank,
                dtype=base.weight.dtype,
                device=base.weight.device,
            )
        )
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    @property
    def weight(self) -> Tensor:
        return self.base.weight

    @property
    def bias(self) -> Tensor | None:
        return self.base.bias

    def forward(self, x: Tensor) -> Tensor:
        out = self.base(x)
        lora = F.linear(F.linear(self.drop(x), self.lora_A), self.lora_B) * self.scaling
        return out + lora


def apply_lora_to_backbone(
    backbone: DynamicsBackbone,
    *,
    rank: int = 32,
    alpha: float = 64.0,
    dropout: float = 0.05,
) -> None:
    """Freeze ``backbone`` base weights, wrap attention/FFN linears with LoRA, keep ``out_norm`` trainable."""
    for p in backbone.parameters():
        p.requires_grad_(False)

    for blk in backbone.blocks:
        blk.spatial.qkv = LoRALinear(blk.spatial.qkv, rank=rank, alpha=alpha, dropout=dropout)  # type: ignore[assignment]
        blk.spatial.proj = LoRALinear(blk.spatial.proj, rank=rank, alpha=alpha, dropout=dropout)  # type: ignore[assignment]
        blk.temporal.qkv = LoRALinear(blk.temporal.qkv, rank=rank, alpha=alpha, dropout=dropout)  # type: ignore[assignment]
        blk.temporal.proj = LoRALinear(blk.temporal.proj, rank=rank, alpha=alpha, dropout=dropout)  # type: ignore[assignment]
        blk.ffn.net[0] = LoRALinear(blk.ffn.net[0], rank=rank, alpha=alpha, dropout=dropout)  # type: ignore[arg-type]
        blk.ffn.net[3] = LoRALinear(blk.ffn.net[3], rank=rank, alpha=alpha, dropout=dropout)  # type: ignore[arg-type]

    if backbone.act_cross is not None:
        backbone.act_cross.q = LoRALinear(backbone.act_cross.q, rank=rank, alpha=alpha, dropout=dropout)  # type: ignore[assignment]
        backbone.act_cross.kv = LoRALinear(backbone.act_cross.kv, rank=rank, alpha=alpha, dropout=dropout)  # type: ignore[assignment]
        backbone.act_cross.o = LoRALinear(backbone.act_cross.o, rank=rank, alpha=alpha, dropout=dropout)  # type: ignore[assignment]

    for p in backbone.out_norm.parameters():
        p.requires_grad_(True)


def _interp_partial_nan_torch(x: Tensor) -> Tensor:
    """Vectorized edge-held linear interpolation for partial-NaN rows along axis ``-1``.

    All-NaN rows remain all-NaN; all-finite rows are returned unchanged.
    """
    length = int(x.shape[-1])
    if length <= 1:
        return x
    fin = torch.isfinite(x)
    cnt = fin.sum(dim=-1, keepdim=True)
    part = (cnt > 0) & (cnt < length)
    if not bool(part.any()):
        return x

    idx = torch.arange(length, device=x.device, dtype=torch.long).expand_as(x)
    x_safe = torch.where(fin, x, torch.zeros_like(x))

    left_idx = torch.cummax(torch.where(fin, idx, torch.full_like(idx, -1)), dim=-1).values
    right_rev = torch.cummax(
        torch.where(fin.flip(-1), idx, torch.full_like(idx, -1)), dim=-1
    ).values
    right_idx = (length - 1) - right_rev.flip(-1)

    l_c = torch.where(left_idx >= 0, left_idx, right_idx).clamp(0, length - 1)
    r_c = torch.where(right_idx < length, right_idx, left_idx).clamp(0, length - 1)

    v_l = torch.gather(x_safe, -1, l_c)
    v_r = torch.gather(x_safe, -1, r_c)
    denom = (r_c - l_c).to(x.dtype)
    alpha = torch.where(denom > 0, (idx.to(x.dtype) - l_c.to(x.dtype)) / denom.clamp_min(1.0), torch.zeros_like(x))
    interp = v_l + alpha * (v_r - v_l)
    return torch.where(part, torch.where(fin, x, interp), x)


class _FixedGroupCodecEncoder(nn.Module):
    """Pure-PyTorch vectorized GPU encoder loading frozen ``fixed_codecs.{npz,json}`` buffers."""

    def __init__(
        self,
        group: str,
        input_specs: Sequence[tasks.SignalSpec],
        fixed_dir: Path,
    ):
        super().__init__()
        self.group = str(group)
        self.input_specs = tuple(input_specs)
        meta = json.loads((fixed_dir / "fixed_codecs.json").read_text(encoding="utf-8"))
        gm = meta["groups"][self.group]
        self.kind = str(gm["kind"])
        self.n_tok = int(gm["n_tok"])
        self.n_bins = int(meta.get("n_bins", fixed_codecs.FIXED_N_BINS))
        self.missing_code = int(meta.get("n_bins", fixed_codecs.FIXED_MISSING_CODE))

        with np.load(fixed_dir / "fixed_codecs.npz", allow_pickle=False) as z:
            lo = np.asarray(z[f"{self.group}::grid_lo"], dtype=np.float64)
            hi = np.asarray(z[f"{self.group}::grid_hi"], dtype=np.float64)
            w = np.asarray(z[f"{self.group}::grid_width"], dtype=np.float64)
            a = np.arcsinh(lo / w)
            b = np.arcsinh(hi / w)
            t = np.linspace(0.0, 1.0, self.n_bins, dtype=np.float64)
            centres = w[..., None] * np.sinh(a[..., None] + (b - a)[..., None] * t)
            centres[..., 0] = lo
            centres[..., -1] = hi
            centres_2d = centres[:, 0, :]  # (n_tok, n_bins)
            self.register_buffer("centres", torch.from_numpy(centres_2d).to(torch.float64), persistent=True)
            self.register_buffer(
                "centres_finite",
                torch.isfinite(self.centres[:, 0]),
                persistent=True,
            )

            self._sig_meta: dict[str, dict[str, Any]] = {}
            self._dct_keys: set[tuple[int, int]] = set()

            if self.kind == "frame_dct":
                slices = (
                    EFIT_SCALAR_SLICES
                    if self.group == "efit_scalars"
                    else MAGNETICS_SLOW_SLICES
                )
                for s in self.input_specs:
                    sn = s.name
                    tok_lo, tok_hi, n_ch, k_t = slices[sn]
                    spf = max(1, round(timebase.DT_FRAME_S / float(s.dt)))
                    self._dct_keys.add((spf, k_t))
                    comp = str(z[f"{self.group}::st::{sn}::compress"])
                    self._sig_meta[sn] = {
                        "lo": tok_lo,
                        "hi": tok_hi,
                        "n_ch": n_ch,
                        "k_t": k_t,
                        "spf": spf,
                        "domain": str(gm["domains"][sn]),
                        "compress": comp,
                        "spec_mean": float(s.mean),
                        "spec_std": float(s.std),
                        "safe_key": sn.replace("-", "__"),
                    }
                    sk = self._sig_meta[sn]["safe_key"]
                    self.register_buffer(
                        f"st_scale_{sk}",
                        torch.from_numpy(np.asarray(z[f"{self.group}::st::{sn}::scale"], dtype=np.float64)),
                        persistent=True,
                    )
                    self.register_buffer(
                        f"st_mean_{sk}",
                        torch.from_numpy(np.asarray(z[f"{self.group}::st::{sn}::mean"], dtype=np.float64)),
                        persistent=True,
                    )
                    self.register_buffer(
                        f"st_std_{sk}",
                        torch.from_numpy(np.asarray(z[f"{self.group}::st::{sn}::std"], dtype=np.float64)),
                        persistent=True,
                    )
            elif self.kind == "pca_dct":
                blocks_by_sig = {str(bm["signal"]): bm for bm in gm["blocks"]}
                off = 0
                sig_offsets: dict[str, tuple[int, int]] = {}
                for bm in gm["blocks"]:
                    sn_b = str(bm["signal"])
                    n_t = int(bm["n_comp"]) * int(bm["k_t"])
                    sig_offsets[sn_b] = (off, off + n_t)
                    off += n_t

                for s in self.input_specs:
                    sn = s.name
                    bm = blocks_by_sig[sn]
                    tok_lo, tok_hi = sig_offsets[sn]
                    n_comp = int(bm["n_comp"])
                    k_t = int(bm["k_t"])
                    spf = max(1, round(timebase.DT_FRAME_S / float(s.dt)))
                    self._dct_keys.add((spf, k_t))
                    comp = str(z[f"{self.group}::st::{sn}::compress"])
                    n_points = int(np.prod(s.values_shape))
                    min_valid = max(1, min(n_points, max(n_comp, n_points // 2)))
                    sk = sn.replace("-", "__")
                    self._sig_meta[sn] = {
                        "lo": tok_lo,
                        "hi": tok_hi,
                        "n_comp": n_comp,
                        "k_t": k_t,
                        "spf": spf,
                        "n_points": n_points,
                        "min_valid": min_valid,
                        "domain": str(bm["domain"]),
                        "ridge": float(bm.get("ridge", 0.0)),
                        "compress": comp,
                        "spec_mean": float(s.mean),
                        "spec_std": float(s.std),
                        "safe_key": sk,
                    }
                    self.register_buffer(
                        f"st_scale_{sk}",
                        torch.from_numpy(np.asarray(z[f"{self.group}::st::{sn}::scale"], dtype=np.float64)),
                        persistent=True,
                    )
                    self.register_buffer(
                        f"st_mean_{sk}",
                        torch.from_numpy(np.asarray(z[f"{self.group}::st::{sn}::mean"], dtype=np.float64)),
                        persistent=True,
                    )
                    self.register_buffer(
                        f"st_std_{sk}",
                        torch.from_numpy(np.asarray(z[f"{self.group}::st::{sn}::std"], dtype=np.float64)),
                        persistent=True,
                    )
                    prof_mean = np.asarray(z[f"{self.group}::pca::{sn}::profile_mean"], dtype=np.float64)
                    basis = np.asarray(z[f"{self.group}::pca::{sn}::basis"], dtype=np.float64)[:n_comp]
                    eig = np.asarray(z[f"{self.group}::pca::{sn}::eigenvalues"], dtype=np.float64)[:n_comp]
                    self.register_buffer(f"pca_mean_{sk}", torch.from_numpy(prof_mean), persistent=True)
                    self.register_buffer(f"pca_basis_{sk}", torch.from_numpy(basis), persistent=True)
                    self.register_buffer(f"pca_eig_{sk}", torch.from_numpy(eig), persistent=True)
            else:
                raise ValueError(f"Unsupported fixed_codecs kind {self.kind!r}")

            for spf, k_t in sorted(self._dct_keys):
                mat = scipy.fft.dct(np.eye(spf, dtype=np.float64), type=2, norm="ortho", axis=1)[
                    :, :k_t
                ] / math.sqrt(float(spf))
                self.register_buffer(f"dct_{spf}_{k_t}", torch.from_numpy(mat), persistent=True)

    @staticmethod
    def _to_frame_segments(u: Tensor, f_in: int, spf: int) -> Tensor:
        """Align ``(B, C, T_in)`` onto ``(B, f_in, C, spf)`` (edge-hold/repeat 5ms -> 25ms when f_in==1)."""
        b, c, t_in = u.shape
        if f_in == 1 and t_in < spf:
            rep = math.ceil(spf / max(1, t_in))
            u_rep = u.repeat_interleave(rep, dim=-1)[..., :spf]
            return u_rep.unsqueeze(1)  # (B, 1, C, spf)
        total = f_in * spf
        if t_in > total:
            u = u[..., -total:]
        elif t_in < total:
            pad = torch.full((b, c, total - t_in), float("nan"), device=u.device, dtype=u.dtype)
            u = torch.cat([pad, u], dim=-1)
        return u.reshape(b, c, f_in, spf).permute(0, 2, 1, 3)

    def _dct_segments(self, u_seg: Tensor, spf: int, k_t: int) -> Tensor:
        """Apply exact ``dct_values`` to ``(B, f_in, C, spf)`` -> ``(B, f_in, C, k_t)``."""
        fin = torch.isfinite(u_seg)
        cnt = fin.sum(dim=-1, keepdim=True)
        interp = _interp_partial_nan_torch(u_seg)
        interp_fin = torch.isfinite(interp)
        clean = torch.where(interp_fin, interp, torch.zeros_like(interp))
        dct_mat = getattr(self, f"dct_{spf}_{k_t}")
        coeffs = clean @ dct_mat  # (B, f_in, C, k_t)
        all_nan = cnt == 0
        return torch.where(all_nan, torch.full_like(coeffs, float("nan")), coeffs)

    @torch.no_grad()
    def forward(self, inputs_phys: Mapping[str, Tensor], batch_size: int, f_in: int) -> Tensor:
        device = self.centres.device
        vals = torch.full(
            (batch_size, f_in, self.n_tok), float("nan"), device=device, dtype=torch.float64
        )
        for s in self.input_specs:
            sm = self._sig_meta[s.name]
            sk = sm["safe_key"]
            x = inputs_phys[s.name].to(device=device, dtype=torch.float64)
            fin_x = torch.isfinite(x)
            x_safe = torch.where(fin_x, x, torch.zeros_like(x))

            st_scale = getattr(self, f"st_scale_{sk}").view(1, *s.values_shape, 1)
            st_mean = getattr(self, f"st_mean_{sk}").view(1, *s.values_shape, 1)
            st_std = getattr(self, f"st_std_{sk}").view(1, *s.values_shape, 1)
            domain = sm["domain"]
            comp = sm["compress"]
            if domain == "compressed":
                y = torch.asinh(x_safe / st_scale) if comp == "asinh" else x_safe
                u = (y - st_mean) / st_std
            elif domain == "linear":
                u = (x_safe / st_scale) if comp == "asinh" else ((x_safe - st_mean) / st_std)
            elif domain == "signal":
                u = (x_safe - sm["spec_mean"]) / sm["spec_std"]
            else:
                raise ValueError(f"Unsupported domain {domain!r}")
            u = torch.where(fin_x, u, torch.full_like(u, float("nan")))

            spf = sm["spf"]
            k_t = sm["k_t"]
            if self.kind == "frame_dct":
                u_flat = u.reshape(batch_size, sm["n_ch"], -1)
                u_seg = self._to_frame_segments(u_flat, f_in, spf)
                dct_f = self._dct_segments(u_seg, spf, k_t)
                vals[:, :, sm["lo"] : sm["hi"]] = dct_f.reshape(
                    batch_size, f_in, sm["n_ch"] * k_t
                )
            else:
                n_comp = sm["n_comp"]
                n_pts = sm["n_points"]
                t_in = int(u.shape[-1])
                prof_mean = getattr(self, f"pca_mean_{sk}")  # (D,)
                basis = getattr(self, f"pca_basis_{sk}")  # (n_comp, D)
                eig = getattr(self, f"pca_eig_{sk}")  # (n_comp,)
                r = u.reshape(batch_size, n_pts, t_in).permute(0, 2, 1) - prof_mean.view(1, 1, n_pts)
                r_flat = r.reshape(batch_size * t_in, n_pts)
                ok = torch.isfinite(r_flat)
                has = ok.sum(dim=-1) >= sm["min_valid"]
                scores_flat = torch.full(
                    (batch_size * t_in, n_comp), float("nan"), device=device, dtype=torch.float64
                )
                active = eig > 0
                if bool(active.any()) and bool(has.any()):
                    e_act = eig[active]
                    b_act = basis[active]  # (m, D)
                    lam = max(float(sm["ridge"]), 1e-10 * float(eig[0].item()))
                    pen = lam / e_act  # (m,)
                    ok_h = ok[has]
                    r_h = torch.where(ok_h, r_flat[has], torch.zeros_like(r_flat[has]))
                    bv = b_act.unsqueeze(0) * ok_h.to(torch.float64).unsqueeze(1)  # (N, m, D)
                    gram = torch.bmm(bv, bv.transpose(1, 2))
                    unobs = (1.0 - (bv * bv).sum(dim=-1)).clamp_min(0.0)
                    extra_pen = 0.2 * (unobs * unobs) / e_act.clamp_min(1e-6).unsqueeze(0)
                    mat = gram + torch.diag_embed(pen.unsqueeze(0) + extra_pen)
                    rhs = torch.bmm(bv, r_h.unsqueeze(-1))
                    sol = torch.linalg.solve(mat, rhs).squeeze(-1)
                    sc_h = torch.zeros((int(has.sum().item()), n_comp), device=device, dtype=torch.float64)
                    sc_h[:, active] = sol
                    scores_flat[has] = sc_h

                scores = scores_flat.reshape(batch_size, t_in, n_comp).permute(0, 2, 1)  # (B, n_comp, t_in)
                sc_seg = self._to_frame_segments(scores, f_in, spf)
                dct_f = self._dct_segments(sc_seg, spf, k_t)
                vals[:, :, sm["lo"] : sm["hi"]] = dct_f.reshape(batch_size, f_in, n_comp * k_t)

        # Quantize via GridSet centres
        valid = torch.isfinite(vals) & self.centres_finite.view(1, 1, self.n_tok)
        v_safe = torch.where(valid, vals, torch.zeros_like(vals))
        c = self.centres.view(1, 1, self.n_tok, self.n_bins).expand(batch_size, f_in, -1, -1)
        lower = ((c <= v_safe.unsqueeze(-1)).sum(dim=-1) - 1).clamp(0, self.n_bins - 2)
        c_lo = torch.gather(c, -1, lower.unsqueeze(-1)).squeeze(-1)
        c_hi = torch.gather(c, -1, (lower + 1).unsqueeze(-1)).squeeze(-1)
        frac = ((v_safe - c_lo) / (c_hi - c_lo).clamp_min(1e-30)).clamp(0.0, 1.0)
        nearest = lower + (frac > 0.5).to(torch.long)
        return torch.where(valid, nearest, torch.full_like(nearest, self.missing_code))


class _FastTSCodecEncoder(nn.Module):
    """Frozen Phase-A ``FastTSCodec`` + ``v1_stats`` encoder returning ``(B, F_in, 50)`` scalar IDs."""

    def __init__(self, modality: str, ckpt_path: Path, v1_stats_path: Path):
        super().__init__()
        self.modality = str(modality)
        sig_name, n_ch = fastts_data.FASTTS_SIGNALS[self.modality]
        self.sig_name = sig_name
        self.n_ch = n_ch
        self.spf = fastts_data.FASTTS_SAMPLES_PER_FRAME

        codec, cfg, _ = phase_a_codecs.load_fastts_checkpoint(ckpt_path, device="cpu")
        codec.eval().requires_grad_(False)
        self.codec = codec
        self.codec_cfg = cfg
        self.n_tok = int(cfg.n_tok)
        self.mask_id = int(cfg.codebook_size)

        st = transform.load_stats(v1_stats_path)[sig_name]
        self.st_compress = str(st.compress)
        self.register_buffer("st_scale", torch.from_numpy(np.asarray(st.scale, dtype=np.float32)), persistent=True)
        self.register_buffer("st_mean", torch.from_numpy(np.asarray(st.mean, dtype=np.float32)), persistent=True)
        self.register_buffer("st_std", torch.from_numpy(np.asarray(st.std, dtype=np.float32)), persistent=True)
        self.register_buffer(
            "healthy_idx",
            torch.from_numpy(fastts_data.fastts_healthy_channel_indices(self.modality)).to(torch.long),
            persistent=True,
        )
        dead = fastts_data.FASTTS_DEAD_CHANNELS.get(self.modality, ())
        ch_mask = torch.ones((1, n_ch, 1), dtype=torch.float32)
        if dead:
            ch_mask[:, list(dead), :] = 0.0
        self.register_buffer("channel_mask", ch_mask, persistent=True)

    def train(self, mode: bool = True):
        super().train(False)
        self.codec.eval()
        return self

    @torch.no_grad()
    def forward(self, x_phys: Tensor, f_in: int) -> Tensor:
        b, c, t_in = x_phys.shape
        device = self.st_scale.device
        total = f_in * self.spf
        x = x_phys.to(device=device, dtype=torch.float32)
        if t_in > total:
            x = x[..., -total:]
        elif t_in < total:
            pad = torch.full((b, c, total - t_in), float("nan"), device=device, dtype=torch.float32)
            x = torch.cat([pad, x], dim=-1)

        fin = torch.isfinite(x) & (x.abs() < 1e20)
        x_safe = torch.where(fin, x, torch.zeros_like(x))
        y = torch.asinh(x_safe / self.st_scale.view(1, c, 1)) if self.st_compress == "asinh" else x_safe
        z = (y - self.st_mean.view(1, c, 1)) / self.st_std.view(1, c, 1)
        z = torch.where(fin, z, torch.zeros_like(z)) * self.channel_mask

        z_f = z.reshape(b, c, f_in, self.spf).permute(0, 2, 1, 3).reshape(b * f_in, c, self.spf)
        fin_f = fin.reshape(b, c, f_in, self.spf).permute(0, 2, 1, 3).reshape(b * f_in, c, self.spf)
        frame_valid = fin_f[:, self.healthy_idx, :].any(dim=(1, 2))

        codes_flat = torch.full((b * f_in, self.n_tok), self.mask_id, dtype=torch.long, device=device)
        if bool(frame_valid.any()):
            x_in = ignite_data.fastts_raw_window(z_f[frame_valid], self.codec_cfg)
            feats = self.codec.encode(x_in)
            codes_flat[frame_valid] = self.codec.quantizer.fsq(feats)[1].long()
        return codes_flat.reshape(b, f_in, self.n_tok)


class _SpectroCodecEncoder(nn.Module):
    """Frozen Phase-A ``SpectroCodec`` + ``mirnov_norm_stats`` encoder returning ``(B, F_in, 192)`` IDs."""

    def __init__(self, modality: str, ckpt_path: Path, norm_stats_dir: Path):
        super().__init__()
        self.modality = str(modality)
        codec, cfg, _ = phase_a_codecs.load_spectro_checkpoint(ckpt_path, device="cpu")
        codec.eval().requires_grad_(False)
        self.codec = codec
        self.codec_cfg = cfg
        self.n_tok = int(cfg.n_tok)
        self.mask_id = int(cfg.codebook_size)

        st = mirnov_data.load_mirnov_norm_stats(norm_stats_dir)[self.modality]
        self.register_buffer(
            "raw_std",
            torch.tensor(st["raw_std"], dtype=torch.float32).clamp_min(1e-12),
            persistent=True,
        )
        self.register_buffer(
            "lpm",
            torch.tensor(st["logpow_freq_mean"], dtype=torch.float32),
            persistent=True,
        )
        self.register_buffer(
            "lps",
            torch.tensor(st["logpow_freq_std"], dtype=torch.float32).clamp_min(
                float(st.get("logpow_std_floor", 0.25))
            ),
            persistent=True,
        )
        self.campaign_gain = (
            float(st.get("campaign_gain", 1.0)) if self.modality == "mirnov_cc" else 1.0
        )
        self.campaign_shot_lt = int(
            st.get("campaign_gain_shot_lt", mirnov_data.MIRNOV_CC_CAMPAIGN_SHOT_LT)
        )

    def train(self, mode: bool = True):
        super().train(False)
        self.codec.eval()
        return self

    @torch.no_grad()
    def forward(
        self, x_phys: Tensor, f_in: int, shot_ids: Tensor | None = None
    ) -> Tensor:
        b, c, f_bins, t_in = x_phys.shape
        device = self.raw_std.device
        x = x_phys.to(device=device, dtype=torch.float32)
        fin = torch.isfinite(x) & (x >= 0.0) & (x < 1e20)

        if self.modality == "mirnov_cc" and shot_ids is not None and self.campaign_gain != 1.0:
            gain_b = torch.where(
                shot_ids.to(device=device) < self.campaign_shot_lt,
                float(self.campaign_gain),
                1.0,
            ).view(b, 1, 1, 1)
            gain_sq = gain_b * gain_b
        else:
            gain_sq = 1.0

        p_scaled = torch.where(
            fin,
            x.clamp_min(0.0) * gain_sq / (self.raw_std.view(1, c, 1, 1) ** 2),
            torch.zeros_like(x),
        )
        lp = torch.log10(p_scaled + 1e-10).clamp(-10.0, 20.0)
        z = (lp - self.lpm.view(1, c, f_bins, 1)) / self.lps.view(1, c, f_bins, 1)
        z = torch.where(fin, z, torch.zeros_like(z))

        # Mirror mirnov_cc healthy-probe fill when 1-2 probe channels are completely absent
        if self.modality == "mirnov_cc":
            ch_has = fin.any(dim=(2, 3))  # (B, 3)
            partial = ch_has.any(dim=1) & ~ch_has.all(dim=1)
            if bool(partial.any()):
                z = z.clone()
                fin = fin.clone()
                for bi in torch.nonzero(partial, as_tuple=False).flatten().tolist():
                    src_ch = int(torch.nonzero(ch_has[bi], as_tuple=False)[0].item())
                    for ch in range(c):
                        if not bool(ch_has[bi, ch].item()):
                            z[bi, ch] = z[bi, src_ch]
                            fin[bi, ch] = fin[bi, src_ch]

        target_t = f_in * mirnov_data.MIRNOV_TIME_FRAMES  # f_in * 96
        z_up = F.interpolate(
            z.reshape(b * c, f_bins, t_in), size=target_t, mode="nearest"
        ).reshape(b, c, f_bins, f_in, mirnov_data.MIRNOV_TIME_FRAMES)
        fin_up = F.interpolate(
            fin.to(torch.float32).reshape(b * c, f_bins, t_in), size=target_t, mode="nearest"
        ).reshape(b, c, f_bins, f_in, mirnov_data.MIRNOV_TIME_FRAMES)

        sp_frames = z_up.permute(0, 3, 1, 2, 4).reshape(
            b * f_in, c, f_bins, mirnov_data.MIRNOV_TIME_FRAMES
        )
        frame_valid = (fin_up > 0.5).any(dim=(1, 2, 4)).reshape(b * f_in)

        codes_flat = torch.full((b * f_in, self.n_tok), self.mask_id, dtype=torch.long, device=device)
        if bool(frame_valid.any()):
            feats = self.codec.encode(sp_frames[frame_valid])
            codes_flat[frame_valid] = self.codec.quantizer.fsq(feats)[1].long()
        return codes_flat.reshape(b, f_in, self.n_tok)


@dataclass
class TokaMarkFinetuneConfig:
    """Hyperparameters for TokaMark downstream finetuning."""

    init: str = "pretrained"
    ckpt_path: str = str(DEFAULT_CKPT_PATH)
    actuator_stats_path: str = str(DEFAULT_ACTUATOR_STATS_PATH)
    codecs_dir: str = str(DEFAULT_CODECS_DIR)
    v1_stats_path: str = str(timebase.CACHE_V1_DEFAULT / "stats.npz")
    use_v2_codec_tokens: bool = True
    ft_mode: str = "full"
    lora_rank: int = 32
    lora_alpha: float = 64.0
    lora_dropout: float = 0.05
    batch_size: int = 32
    accum_steps: int = 1
    max_steps: int = 8_000
    stride_s: float = 0.005
    backbone_lr: float = 1e-4
    head_lr: float = 5e-4
    weight_decay: float = 0.05
    beta1: float = 0.9
    beta2: float = 0.95
    warmup_steps: int = 500
    min_lr_ratio: float = 0.0
    grad_clip: float = 1.0
    ema_decay: float = 0.995
    dropout: float = 0.1
    grad_checkpointing: bool = False
    use_act_residual: bool = True
    use_last_valid_skip: bool = True
    val_every: int = 1_000
    val_shots: int = 200
    seed: int = 0
    history_s: float | None = None


def default_ft_config(task: tasks.TaskSpec, **overrides: Any) -> TokaMarkFinetuneConfig:
    """Default TokaMark FT v2 config scaled cleanly for Groups 1–3 vs Group 4."""
    init = str(overrides.get("init") or "pretrained")
    if task.markovian:
        cfg = TokaMarkFinetuneConfig(
            init=init,
            ft_mode="full",
            batch_size=256,
            accum_steps=1,
            max_steps=16_000,
            backbone_lr=1e-4,
            head_lr=5e-4,
            ema_decay=0.995,
            val_every=1_000,
            val_shots=200,
            history_s=None,
        )
    else:
        ft_mode = "lora" if init == "pretrained" else "full"
        cfg = TokaMarkFinetuneConfig(
            init=init,
            ft_mode=ft_mode,
            lora_rank=32,
            lora_alpha=64.0,
            lora_dropout=0.05,
            batch_size=32,
            accum_steps=4,
            max_steps=8_000,
            backbone_lr=3e-4 if ft_mode == "lora" else 1e-4,
            head_lr=5e-4,
            ema_decay=0.995,
            val_every=1_000,
            val_shots=200,
            history_s=0.10,
        )
    for k, v in overrides.items():
        if v is not None:
            setattr(cfg, k, v)
    if (
        overrides.get("ft_mode") is not None
        and overrides.get("backbone_lr") is None
        and not task.markovian
    ):
        cfg.backbone_lr = 3e-4 if cfg.ft_mode == "lora" else 1e-4
    return cfg


class TokaMarkFinetuneModel(nn.Module):
    """Modality-sliced IGNITE v2 ``DynamicsBackbone`` + frozen v2 codecs + zero-init continuous adapters."""

    def __init__(
        self,
        task: tasks.TaskSpec,
        cfg: TokaMarkFinetuneConfig,
    ):
        super().__init__()
        if cfg.ft_mode not in ("full", "lora"):
            raise ValueError(f"ft_mode must be 'full' or 'lora', got {cfg.ft_mode!r}")
        self.task = task
        self.cfg = cfg
        self.geom = compute_task_frame_geometry(task, history_s=cfg.history_s)
        active_mods = task_active_modalities(task)

        self.backbone, self.sub_cfg, self.load_meta = load_sliced_backbone(
            active_mods,
            init=cfg.init,
            ckpt_path=cfg.ckpt_path if cfg.ckpt_path else None,
            dropout=cfg.dropout,
            grad_checkpointing=cfg.grad_checkpointing,
        )
        if cfg.ft_mode == "lora":
            apply_lora_to_backbone(
                self.backbone,
                rank=cfg.lora_rank,
                alpha=cfg.lora_alpha,
                dropout=cfg.lora_dropout,
            )
        d_model = self.sub_cfg.d_model

        mu_np, sd_np = load_actuator_mu_sd(cfg.actuator_stats_path)
        self.register_buffer("act_mu", torch.from_numpy(mu_np).to(torch.float32), persistent=True)
        self.register_buffer("act_sd", torch.from_numpy(sd_np).to(torch.float32), persistent=True)

        # Build input adapters ONLY for modalities present in task.inputs
        self._input_specs_by_mod: dict[str, list[tasks.SignalSpec]] = {}
        for s in task.inputs:
            m_name = SIGNAL_TO_MODALITY[s.name]
            self._input_specs_by_mod.setdefault(m_name, []).append(s)

        self.input_adapters = nn.ModuleDict()
        for m_name, specs in self._input_specs_by_mod.items():
            if m_name == "magnetics_slow":
                self.input_adapters[m_name] = _MagneticsSlowInputAdapter(
                    specs, self.geom.f_in, d_model
                )
            elif m_name in ("dalpha", "sxr_lower", "sxr_upper"):
                assert len(specs) == 1
                self.input_adapters[m_name] = _FastTSInputAdapter(
                    specs[0], self.geom.f_in, d_model
                )
            elif m_name in ("mirnov_cc", "mirnov_omv"):
                assert len(specs) == 1
                self.input_adapters[m_name] = _MirnovInputAdapter(
                    specs[0],
                    self.geom.f_in,
                    d_model,
                    t_in_expected=task.n_in(specs[0], cfg.history_s),
                )
            elif m_name in ("thomson_te", "thomson_ne"):
                assert len(specs) == 1
                self.input_adapters[m_name] = _ThomsonInputAdapter(
                    specs[0], self.geom.f_in, d_model
                )
            else:
                raise ValueError(f"Unsupported input modality {m_name!r} for task {task.name}")

        # Frozen v2 codec encoders for input frames 0..f_in-1
        self.v2_fixed_encoders = nn.ModuleDict()
        self.v2_fastts_encoders = nn.ModuleDict()
        self.v2_spectro_encoders = nn.ModuleDict()
        if cfg.use_v2_codec_tokens:
            cdir = Path(cfg.codecs_dir)
            fixed_dir = cdir / "fixed_codecs"
            v1_stats_p = Path(cfg.v1_stats_path)
            for m_name, specs in self._input_specs_by_mod.items():
                if m_name in fixed_codecs.GROUP_NAMES:
                    if (fixed_dir / "fixed_codecs.npz").is_file() and (
                        fixed_dir / "fixed_codecs.json"
                    ).is_file():
                        self.v2_fixed_encoders[m_name] = _FixedGroupCodecEncoder(
                            m_name, specs, fixed_dir
                        )
                elif m_name in frame_cache.FASTTS_MODALITIES:
                    mod_dir = cdir / m_name
                    if mod_dir.is_dir() and v1_stats_p.is_file():
                        ckpt_p = frame_cache._resolve_best_ckpt(mod_dir)
                        self.v2_fastts_encoders[m_name] = _FastTSCodecEncoder(
                            m_name, ckpt_p, v1_stats_p
                        )
                elif m_name in frame_cache.MIRNOV_MODALITIES:
                    mod_dir = cdir / m_name
                    if mod_dir.is_dir() and (cdir / "mirnov_norm_stats.npz").is_file():
                        ckpt_p = frame_cache._resolve_best_ckpt(mod_dir)
                        self.v2_spectro_encoders[m_name] = _SpectroCodecEncoder(
                            m_name, ckpt_p, cdir
                        )

        # Optional zero-init 5ms sub-frame continuous actuator residual
        self.act_res_proj: nn.Linear | None = None
        if cfg.use_act_residual and len(task.actuators) > 0:
            self.act_res_proj = _zero_linear(
                nn.Linear(_SUBFRAME_BINS_PER_FRAME * 2 * _N_TOKAMARK_ACT_CHANNELS, d_model)
            )

        # Build output readout heads ONLY for signals in task.outputs
        self.output_heads = nn.ModuleDict()
        self._output_mod_map: dict[str, str] = {}
        self.last_valid_skip = nn.ParameterDict()
        in_names = {s.name for s in task.inputs}
        for s in task.outputs:
            m_name = SIGNAL_TO_MODALITY[s.name]
            self._output_mod_map[s.name] = m_name
            self.output_heads[s.name] = _SignalReadoutHead(
                s, m_name, d_model, self.geom, task.n_out(s)
            )
            if cfg.use_last_valid_skip and s.name in in_names:
                self.last_valid_skip[s.name] = nn.Parameter(
                    torch.ones((*s.values_shape, 1), dtype=torch.float32)
                )

    def train(self, mode: bool = True):
        super().train(mode)
        for enc in self.v2_fastts_encoders.values():
            enc.eval()
        for enc in self.v2_spectro_encoders.values():
            enc.eval()
        return self

    def _encode_input_tokens(
        self,
        m_name: str,
        inputs_phys: Mapping[str, Tensor],
        batch_size: int,
        f_in: int,
        *,
        shot_ids: Tensor | None = None,
    ) -> Tensor | None:
        if not self.cfg.use_v2_codec_tokens:
            return None
        if m_name in self.v2_fixed_encoders:
            return self.v2_fixed_encoders[m_name](inputs_phys, batch_size, f_in)
        if m_name in self.v2_fastts_encoders:
            sig_name = self._input_specs_by_mod[m_name][0].name
            return self.v2_fastts_encoders[m_name](inputs_phys[sig_name], f_in)
        if m_name in self.v2_spectro_encoders:
            sig_name = self._input_specs_by_mod[m_name][0].name
            return self.v2_spectro_encoders[m_name](
                inputs_phys[sig_name], f_in, shot_ids=shot_ids
            )
        return None

    def _build_code_part_and_acts(
        self,
        inputs_phys: Mapping[str, Tensor],
        inputs_std: Mapping[str, Tensor],
        actuators_phys: Mapping[str, Tensor],
        *,
        shot_ids: Tensor | None = None,
    ) -> tuple[dict[str, Tensor], Tensor]:
        # Determine batch size and device
        if self.task.inputs:
            ref = inputs_std[self.task.inputs[0].name]
        else:
            ref = actuators_phys[self.task.actuators[0].name]
        b = int(ref.shape[0])
        device = ref.device
        emb_dtype = self.backbone.tok.modality_embed.weight.dtype

        acts_108, subframe_feat = build_tokamark_actuator_tensor(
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
            history_s=self.cfg.history_s,
        )

        act_res: Tensor | None = None
        if self.act_res_proj is not None and subframe_feat is not None:
            act_res = self.act_res_proj(subframe_feat.to(self.act_res_proj.weight.dtype)).unsqueeze(2)
            act_res = act_res.to(emb_dtype)  # (B, F_total, 1, d_model)

        code_part: dict[str, Tensor] = {}
        f_in = self.geom.f_in
        f_tot = self.geom.f_total

        for m in self.sub_cfg.modalities:
            token_ids = torch.full(
                (b, f_tot, m.n_tok), m.codebook_size, dtype=torch.long, device=device
            )
            if self.cfg.use_v2_codec_tokens and m.name in self.input_adapters:
                in_ids = self._encode_input_tokens(
                    m.name, inputs_phys, b, f_in, shot_ids=shot_ids
                )
                if in_ids is not None:
                    token_ids[:, :f_in, :] = in_ids.to(device=device, dtype=torch.long)
            base = self.backbone.tok.code_vectors(m.name, token_ids)  # (B, F_tot, n_tok, d)

            if m.name in self.input_adapters:
                adapter = self.input_adapters[m.name]
                if m.name == "magnetics_slow":
                    res_in = adapter(inputs_std, b, device, emb_dtype)
                elif m.name in ("mirnov_cc", "mirnov_omv"):
                    sig_name = self._input_specs_by_mod[m.name][0].name
                    res_in = adapter(inputs_phys[sig_name])
                else:
                    sig_name = self._input_specs_by_mod[m.name][0].name
                    res_in = adapter(inputs_std[sig_name])

                if f_in == f_tot:
                    base = base + res_in.to(base.dtype)
                else:
                    pad_tail = base.new_zeros((b, f_tot - f_in, m.n_tok, self.sub_cfg.d_model))
                    base = base + torch.cat([res_in.to(base.dtype), pad_tail], dim=1)

            if act_res is not None:
                base = base + act_res
            code_part[m.name] = base

        return code_part, acts_108

    def encode_hidden(
        self,
        inputs_phys: Mapping[str, Tensor],
        inputs_std: Mapping[str, Tensor],
        actuators_phys: Mapping[str, Tensor],
        *,
        shot_ids: Tensor | None = None,
    ) -> Tensor:
        """Encode TokaMark inputs & actuators into ``(B, F_total, N_sub, d_model)`` hidden states."""
        code_part, acts_108 = self._build_code_part_and_acts(
            inputs_phys, inputs_std, actuators_phys, shot_ids=shot_ids
        )
        return self.backbone.encode(code_part, acts_108)

    def forward(
        self,
        inputs_phys: Mapping[str, Tensor],
        inputs_std: Mapping[str, Tensor],
        actuators_phys: Mapping[str, Tensor],
        last_valid_std: Mapping[str, Tensor] | None = None,
        *,
        shot_ids: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Forward pass returning TokaMark-standardized predictions ``(B, *values_shape, T_out)``."""
        h = self.encode_hidden(inputs_phys, inputs_std, actuators_phys, shot_ids=shot_ids)
        h_out = h[:, self.geom.f_out_start : self.geom.f_out_end, :, :]  # (B, F_out, N_sub, d)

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
            h_mod = h_out[:, :, lo:hi, :]
            y = self.output_heads[s.name](h_mod)  # float32 (B, *values_shape, T_out)
            if last_valid_std is not None and s.name in self.last_valid_skip:
                lv = last_valid_std[s.name].float()
                lv_clean = torch.where(torch.isfinite(lv), lv, torch.zeros_like(lv))
                y = y + self.last_valid_skip[s.name].float().unsqueeze(0) * lv_clean.unsqueeze(-1)
            preds[s.name] = y
        return preds


def _batch_to_tensors(
    batch: harness.WindowBatch,
    task: tasks.TaskSpec,
    device: torch.device | str,
    *,
    include_targets: bool = True,
) -> tuple[dict[str, Tensor], dict[str, Tensor], dict[str, Tensor], dict[str, Tensor], dict[str, Tensor]]:
    """Convert ONLY ``task.{inputs,actuators,outputs}`` from ``WindowBatch`` to device tensors."""
    dev = torch.device(device)
    inputs_phys: dict[str, Tensor] = {}
    inputs_std: dict[str, Tensor] = {}
    last_valid_std: dict[str, Tensor] = {}
    out_names = {s.name for s in task.outputs}

    for s in task.inputs:
        t = torch.from_numpy(np.ascontiguousarray(batch.inputs[s.name])).to(dev, dtype=torch.float32)
        inputs_phys[s.name] = t
        inputs_std[s.name] = s.standardize(t)
        if s.name in out_names and batch.last_valid and s.name in batch.last_valid:
            lv = torch.from_numpy(np.ascontiguousarray(batch.last_valid[s.name])).to(dev, dtype=torch.float32)
            last_valid_std[s.name] = s.standardize(lv)

    acts_phys = {
        s.name: torch.from_numpy(np.ascontiguousarray(batch.actuators[s.name])).to(dev, dtype=torch.float32)
        for s in task.actuators
    }
    targets_std: dict[str, Tensor] = {}
    if include_targets:
        targets_std = {
            s.name: s.standardize(
                torch.from_numpy(np.ascontiguousarray(batch.targets[s.name])).to(dev, dtype=torch.float32)
            )
            for s in task.outputs
        }
    return inputs_phys, inputs_std, acts_phys, last_valid_std, targets_std


def _autocast_ctx(device: torch.device | str):
    dev_str = str(device)
    return torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=dev_str.startswith("cuda"))


def make_predict_fn(
    model: TokaMarkFinetuneModel,
    task: tasks.TaskSpec,
    device: torch.device | str,
    *,
    history_s: float | None = None,
) -> harness.PredictFn:
    """Wrap ``TokaMarkFinetuneModel`` into a TokaMark physical-unit ``PredictFn``."""
    dev = torch.device(device)
    is_spectro = task.name == "task_4-5" or any(
        s.name in tasks.SPECTROGRAM_SIGNALS for s in task.outputs
    )

    def predict(batch: harness.WindowBatch) -> dict[str, np.ndarray]:
        in_phys, in_std, act_phys, lv_std, _ = _batch_to_tensors(
            batch, task, dev, include_targets=False
        )
        sids = torch.from_numpy(np.ascontiguousarray(batch.shot_ids)).to(dev, dtype=torch.long)
        model.eval()
        with torch.no_grad(), _autocast_ctx(dev):
            out_std = model(in_phys, in_std, act_phys, lv_std, shot_ids=sids)
        out_phys: dict[str, np.ndarray] = {}
        for s in task.outputs:
            phys = s.unstandardize(out_std[s.name].float()).cpu().numpy().astype(np.float32)
            if is_spectro or s.name in tasks.SPECTROGRAM_SIGNALS:
                phys = np.maximum(phys, np.float32(0.0))
            phys = np.where(np.isfinite(phys), phys, np.float32(s.mean)).astype(np.float32)
            out_phys[s.name] = phys
        return out_phys

    predict.history_s = history_s  # type: ignore[attr-defined]
    return predict


def _blind_to_targets(predict: harness.PredictFn) -> harness.PredictFn:
    """Wrap ``predict`` so ``batch.targets`` is replaced with NaNs of identical shapes/dtypes."""

    def blind(batch: harness.WindowBatch) -> dict[str, np.ndarray]:
        nan_t = {
            name: np.full(a.shape, np.nan, dtype=a.dtype if a.dtype.kind == "f" else np.float32)
            for name, a in batch.targets.items()
        }
        return predict(dataclasses.replace(batch, targets=nan_t))

    blind.__dict__.update(getattr(predict, "__dict__", {}))
    return blind


def _build_optimizer(
    model: TokaMarkFinetuneModel, cfg: TokaMarkFinetuneConfig
) -> torch.optim.AdamW:
    """Build differential-LR AdamW (backbone_lr vs head_lr, weight_decay on >=2D params)."""
    bb_decay: list[nn.Parameter] = []
    bb_no_decay: list[nn.Parameter] = []
    head_decay: list[nn.Parameter] = []
    head_no_decay: list[nn.Parameter] = []

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_bb = name.startswith("backbone.")
        use_wd = p.ndim >= 2
        if is_bb:
            (bb_decay if use_wd else bb_no_decay).append(p)
        else:
            (head_decay if use_wd else head_no_decay).append(p)

    groups = []
    if bb_decay:
        groups.append({"params": bb_decay, "lr": cfg.backbone_lr, "weight_decay": cfg.weight_decay, "base_lr": cfg.backbone_lr})
    if bb_no_decay:
        groups.append({"params": bb_no_decay, "lr": cfg.backbone_lr, "weight_decay": 0.0, "base_lr": cfg.backbone_lr})
    if head_decay:
        groups.append({"params": head_decay, "lr": cfg.head_lr, "weight_decay": cfg.weight_decay, "base_lr": cfg.head_lr})
    if head_no_decay:
        groups.append({"params": head_no_decay, "lr": cfg.head_lr, "weight_decay": 0.0, "base_lr": cfg.head_lr})

    return torch.optim.AdamW(groups, betas=(cfg.beta1, cfg.beta2))


def _lr_multiplier(step: int, cfg: TokaMarkFinetuneConfig) -> float:
    if cfg.warmup_steps > 0 and step < cfg.warmup_steps:
        return float(step + 1) / float(cfg.warmup_steps)
    progress = float(step - cfg.warmup_steps) / float(max(1, cfg.max_steps - cfg.warmup_steps))
    cos_val = 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, progress))))
    return float(cfg.min_lr_ratio) + (1.0 - float(cfg.min_lr_ratio)) * cos_val


def train_step(
    model: TokaMarkFinetuneModel,
    optimizer: torch.optim.Optimizer,
    batch: harness.WindowBatch,
    task: tasks.TaskSpec,
    device: torch.device | str,
    *,
    grad_clip: float = 1.0,
) -> tuple[float, float]:
    """Run a single gradient step on ``batch`` and return ``(loss_value, grad_norm)``."""
    dev = torch.device(device)
    in_phys, in_std, act_phys, lv_std, tgt_std = _batch_to_tensors(
        batch, task, dev, include_targets=True
    )
    sids = torch.from_numpy(np.ascontiguousarray(batch.shot_ids)).to(dev, dtype=torch.long)
    model.train()
    with _autocast_ctx(dev):
        pred_std = model(in_phys, in_std, act_phys, lv_std, shot_ids=sids)
    loss = headroom_direct.masked_mse(pred_std, tgt_std)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    params = [p for p in model.parameters() if p.requires_grad]
    grad_norm = float(torch.nn.utils.clip_grad_norm_(params, grad_clip))
    loss_val = float(loss.detach())
    if math.isfinite(loss_val) and math.isfinite(grad_norm):
        optimizer.step()
    return loss_val, grad_norm


@torch.no_grad()
def _update_ema(ema: nn.Module, model: nn.Module, decay: float) -> None:
    e = [ep for ep, mp in zip(ema.parameters(), model.parameters()) if mp.requires_grad]
    m = [mp.detach() for mp in model.parameters() if mp.requires_grad]
    if e:
        torch._foreach_lerp_(e, m, 1.0 - decay)


def _batch_bytes_per_window(b: harness.WindowBatch) -> int:
    n = max(1, len(b.shot_ids))
    total = 0
    for role in ("inputs", "actuators", "targets", "last_valid"):
        d = getattr(b, role, None)
        if isinstance(d, Mapping):
            for arr in d.values():
                total += int(np.asarray(arr).nbytes)
    total += int(np.asarray(b.shot_ids).nbytes) + int(np.asarray(b.window_indices).nbytes)
    return max(1, total // n)


def _compute_pool_size(
    batch_size: int,
    first_batch: harness.WindowBatch,
    *,
    pool_factor: int = POOL_FACTOR,
    ram_budget_bytes: int = POOL_RAM_BUDGET_BYTES,
) -> int:
    target = int(pool_factor) * int(batch_size)
    bytes_per_win = _batch_bytes_per_window(first_batch)
    max_by_ram = int(ram_budget_bytes) // max(1, bytes_per_win)
    floor = min(target, 2 * int(batch_size))
    return max(int(batch_size), min(target, max(floor, max_by_ram)))


class _TrainBatches:
    """Shuffle pool over ``harness.train_windows`` strictly on ``train`` split."""

    def __init__(
        self,
        task: tasks.TaskSpec,
        cfg: TokaMarkFinetuneConfig,
        num_workers: int,
        loader_batch: int,
        depth: int = 3,
    ):
        self._cfg = cfg
        self._stop = threading.Event()
        self._queue: queue.Queue = queue.Queue(maxsize=depth)
        self._stream = self._endless(task, cfg, num_workers, loader_batch)
        self._thread = threading.Thread(target=self._run, name="tokamark-ft-batches", daemon=True)
        self._thread.start()

    @staticmethod
    def _endless(task: tasks.TaskSpec, cfg: TokaMarkFinetuneConfig, num_workers: int, loader_batch: int):
        validate_split_hygiene("train", role="train")
        train_shots = list(tasks.split_shots("train"))
        rng = np.random.default_rng(cfg.seed)
        while True:
            shuffled_shots = rng.permutation(train_shots).tolist()
            n = 0
            for b in harness.train_windows(
                task,
                shots=shuffled_shots,
                stride_s=cfg.stride_s,
                shuffle=True,
                history_s=cfg.history_s,
                batch_size=loader_batch,
                num_workers=num_workers,
            ):
                n += 1
                yield b
            if n == 0:
                raise RuntimeError("training loader delivered no windows")

    def _put(self, item: Any) -> None:
        while not self._stop.is_set():
            try:
                self._queue.put(item, timeout=0.5)
                return
            except queue.Full:
                pass

    def _run(self) -> None:
        cfg = self._cfg
        try:
            first_b = next(self._stream)
            size = _compute_pool_size(cfg.batch_size, first_b)
            pool = _ShufflePool(size)
            rng = np.random.default_rng(cfg.seed)
            free = np.arange(size)
            spare: harness.WindowBatch | None = first_b
            while not self._stop.is_set():
                while len(free) and not self._stop.is_set():
                    b = spare if spare is not None else next(self._stream)
                    k = min(len(b.shot_ids), len(free))
                    pool.write(free[:k], _slice_batch(b, slice(0, k)))
                    spare = _slice_batch(b, slice(k, None)) if k < len(b.shot_ids) else None
                    free = free[k:]
                if self._stop.is_set():
                    break
                idx = rng.choice(size, cfg.batch_size, replace=False)
                self._put(pool.take(idx))
                free = idx
        except BaseException as exc:
            self._put(exc)
        finally:
            self._stream.close()

    def get(self) -> harness.WindowBatch:
        while True:
            try:
                item = self._queue.get(timeout=1.0)
            except queue.Empty:
                if not self._thread.is_alive():
                    raise RuntimeError("training batch thread ended unexpectedly")
                continue
            if isinstance(item, BaseException):
                raise item
            return item

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=120)


def _slice_batch(b: harness.WindowBatch, sl: slice) -> harness.WindowBatch:
    return harness.WindowBatch(
        b.shot_ids[sl],
        b.window_indices[sl],
        {k: v[sl] for k, v in b.inputs.items()},
        {k: v[sl] for k, v in b.actuators.items()},
        {k: v[sl] for k, v in b.targets.items()},
        {k: v[sl] for k, v in b.last_valid.items()},
    )


class _ShufflePool:
    def __init__(self, size: int):
        self.size = size
        self.arrays: dict[str, Any] | None = None

    def write(self, slots: np.ndarray, b: harness.WindowBatch) -> None:
        if self.arrays is None:
            def _alloc(a: np.ndarray) -> np.ndarray:
                return np.full((self.size, *a.shape[1:]), np.nan, dtype=np.float32)

            self.arrays = {
                "inputs": {k: _alloc(v) for k, v in b.inputs.items()},
                "actuators": {k: _alloc(v) for k, v in b.actuators.items()},
                "targets": {k: _alloc(v) for k, v in b.targets.items()},
                "last_valid": {k: _alloc(v) for k, v in b.last_valid.items()},
                "shot_ids": np.zeros(self.size, dtype=np.int64),
                "window_indices": np.zeros(self.size, dtype=np.int64),
            }
        for role in ("inputs", "actuators", "targets", "last_valid"):
            for k, v in getattr(b, role).items():
                self.arrays[role][k][slots] = v
        self.arrays["shot_ids"][slots] = b.shot_ids
        self.arrays["window_indices"][slots] = b.window_indices

    def take(self, idx: np.ndarray) -> harness.WindowBatch:
        assert self.arrays is not None
        a = self.arrays
        return harness.WindowBatch(
            a["shot_ids"][idx],
            a["window_indices"][idx],
            {k: v[idx] for k, v in a["inputs"].items()},
            {k: v[idx] for k, v in a["actuators"].items()},
            {k: v[idx] for k, v in a["targets"].items()},
            {k: v[idx] for k, v in a["last_valid"].items()},
        )


def _save_ft_checkpoint(
    path: Path,
    model: TokaMarkFinetuneModel,
    cfg: TokaMarkFinetuneConfig,
    task: tasks.TaskSpec,
    *,
    step: int,
    val_nrmse: float | None,
) -> None:
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    path = Path(path)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    torch.save(
        {
            "state": state,
            "cfg": asdict(cfg),
            "task": task.name,
            "step": int(step),
            "val_nrmse": val_nrmse,
        },
        tmp,
    )
    os.replace(tmp, path)


def load_ft_model(
    task: tasks.TaskSpec,
    ckpt_path: Path | str,
    device: torch.device | str,
) -> tuple[TokaMarkFinetuneModel, TokaMarkFinetuneConfig, dict[str, Any]]:
    """Rebuild ``TokaMarkFinetuneModel`` from saved ``best.pt``/``last.pt``."""
    p = Path(ckpt_path)
    saved = torch.load(p, map_location="cpu", weights_only=False)
    if saved.get("task") != task.name:
        raise ValueError(f"{p} belongs to {saved.get('task')!r}, expected {task.name!r}")
    cfg = TokaMarkFinetuneConfig(**saved["cfg"])
    # Do not require reloading original stage_b2 checkpoint weights when loading a saved FT state
    build_cfg = dataclasses.replace(cfg, init="scratch")
    model = TokaMarkFinetuneModel(task, build_cfg)
    model.load_state_dict(saved["state"], strict=True)
    return model.to(device).eval(), cfg, saved


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f"{p.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, p)
    return p


def train_tokamark_ft(
    task: tasks.TaskSpec,
    cfg: TokaMarkFinetuneConfig,
    out_dir: Path | str,
    device: torch.device | str,
    *,
    num_workers: int = 24,
    force: bool = False,
) -> Path:
    """Train ``TokaMarkFinetuneModel`` strictly on ``train``, select ``best.pt`` on ``val_select``."""
    out_path = Path(out_dir)
    best_path = out_path / "best.pt"
    last_path = out_path / "last.pt"
    if best_path.exists() and not force:
        raise FileExistsError(f"{best_path} exists; pass force=True to overwrite")
    out_path = paths.prepare_write_root(out_path)
    if force:
        best_path.unlink(missing_ok=True)
        last_path.unlink(missing_ok=True)

    _write_json_atomic(
        out_path / "config.json",
        {
            "task": task.name,
            "cfg": asdict(cfg),
            "git_revision": baselines._GIT_REVISION,
        },
    )
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    dev = torch.device(device)
    model = TokaMarkFinetuneModel(task, cfg).to(dev)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = _build_optimizer(model, cfg)
    params = [p for p in model.parameters() if p.requires_grad]

    accum_steps = max(1, int(cfg.accum_steps))
    n_total = sum(p.numel() for p in params)
    n_bb = sum(p.numel() for n, p in model.named_parameters() if p.requires_grad and n.startswith("backbone."))
    mode_desc = f"{cfg.ft_mode}(r={cfg.lora_rank})" if cfg.ft_mode == "lora" else cfg.ft_mode
    print(
        f"[tokamark_ft] {task.name} ({cfg.init}, {mode_desc}, v2_tok={cfg.use_v2_codec_tokens}): "
        f"{n_total / 1e6:.2f}M trainable params "
        f"(backbone {n_bb / 1e6:.2f}M, adapters/heads {(n_total - n_bb) / 1e6:.2f}M), "
        f"S={model.sub_cfg.tokens_per_frame} tok/f, F={model.geom.f_in}->{model.geom.f_out} "
        f"(F_tot={model.geom.f_total}), batch={cfg.batch_size}x{accum_steps}={cfg.batch_size * accum_steps}, "
        f"steps={cfg.max_steps}, dev={dev}",
        flush=True,
    )

    log_path = out_path / "train_log.csv"
    with log_path.open("w", newline="") as f:
        csv.writer(f).writerow(LOG_COLUMNS)

    def validate(step_idx: int) -> float:
        validate_split_hygiene("val_select", role="select")
        val_shots = headroom_direct.validation_shots(cfg.val_shots)
        pred = _blind_to_targets(make_predict_fn(ema, task, dev, history_s=cfg.history_s))
        res = harness.score(
            task,
            pred,
            out_path / "val" / f"step_{step_idx:06d}",
            split="val_select",
            shots=val_shots,
            history_s=cfg.history_s,
            num_workers=num_workers,
            batch_size=max(128, cfg.batch_size),
        )
        return float(res.task_nrmse)

    loader_batch = min(headroom_direct.LOADER_BATCH, cfg.batch_size)
    batches = _TrainBatches(task, cfg, num_workers=num_workers, loader_batch=loader_batch)
    started = time.monotonic()
    best_nrmse = math.inf
    step = skipped = 0
    win_loss, win_n = 0.0, 0
    seg_sec, seg_win, seg_shots, seg_batches = 0.0, 0, 0, 0
    line_t0, line_steps = time.monotonic(), 0

    try:
        while step < cfg.max_steps:
            t0 = time.monotonic()
            mult = _lr_multiplier(step, cfg)
            for g in opt.param_groups:
                g["lr"] = g["base_lr"] * mult

            opt.zero_grad(set_to_none=True)
            step_loss_sum = 0.0
            step_finite = True
            step_win = 0
            step_shots = 0
            for _ in range(accum_steps):
                batch = batches.get()
                in_phys, in_std, act_phys, lv_std, tgt_std = _batch_to_tensors(
                    batch, task, dev, include_targets=True
                )
                sids = torch.from_numpy(np.ascontiguousarray(batch.shot_ids)).to(dev, dtype=torch.long)
                model.train()
                with _autocast_ctx(dev):
                    pred_std = model(in_phys, in_std, act_phys, lv_std, shot_ids=sids)
                loss = headroom_direct.masked_mse(pred_std, tgt_std)
                loss_val = float(loss.detach())
                if not math.isfinite(loss_val):
                    step_finite = False
                else:
                    (loss / float(accum_steps)).backward()
                    step_loss_sum += loss_val / float(accum_steps)
                step_win += len(batch.shot_ids)
                step_shots += len(np.unique(batch.shot_ids))

            if step_finite:
                grad_norm = float(torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip))
            else:
                grad_norm = float("nan")

            if step_finite and math.isfinite(grad_norm):
                opt.step()
                win_loss += step_loss_sum
                win_n += 1
            else:
                opt.zero_grad(set_to_none=True)
                skipped += 1
                if skipped > headroom_direct.MAX_SKIPPED_STEPS:
                    raise RuntimeError(
                        f"step {step}: non-finite loss/grad ({skipped} skipped); aborting"
                    )
            step += 1
            _update_ema(ema, model, min(cfg.ema_decay, (1 + step) / (10 + step)))

            seg_sec += time.monotonic() - t0
            seg_win += step_win
            seg_shots += step_shots
            seg_batches += accum_steps
            line_steps += 1

            if step % headroom_direct.LOG_EVERY == 0:
                now = time.monotonic()
                peak = torch.cuda.max_memory_allocated(dev) / 2**30 if dev.type == "cuda" else 0.0
                print(
                    f"[tokamark_ft] {task.name} ({cfg.init}) step {step}/{cfg.max_steps} "
                    f"loss={win_loss / max(win_n, 1):.4f} "
                    f"{line_steps / max(now - line_t0, 1e-6):.2f} steps/s, "
                    f"{seg_win / max(seg_sec, 1e-9):.0f} win/s, "
                    f"{seg_shots / max(seg_batches, 1):.1f} shots/b, "
                    f"peak={peak:.1f}GiB, skipped={skipped}",
                    flush=True,
                )
                line_t0, line_steps = now, 0

            if (cfg.val_every > 0 and step % cfg.val_every == 0) or step == cfg.max_steps:
                val_nrmse = validate(step)
                row = [
                    step,
                    win_loss / max(win_n, 1),
                    val_nrmse,
                    f"{time.monotonic() - started:.1f}",
                    f"{seg_win / max(seg_sec, 1e-9):.1f}",
                    f"{seg_shots / max(seg_batches, 1):.2f}",
                ]
                with log_path.open("a", newline="") as f:
                    csv.writer(f).writerow(row)
                _save_ft_checkpoint(last_path, ema, cfg, task, step=step, val_nrmse=val_nrmse)
                improved = math.isfinite(val_nrmse) and val_nrmse < best_nrmse
                if improved:
                    best_nrmse = val_nrmse
                    _save_ft_checkpoint(best_path, ema, cfg, task, step=step, val_nrmse=val_nrmse)
                print(
                    f"[tokamark_ft] val_select step {step}: NRMSE={val_nrmse:.4f}"
                    f"{' (best)' if improved else ''}",
                    flush=True,
                )
                win_loss, win_n = 0.0, 0
                seg_sec, seg_win, seg_shots, seg_batches = 0.0, 0, 0, 0
                line_t0, line_steps = time.monotonic(), 0
    finally:
        batches.close()

    if not best_path.exists():
        raise RuntimeError("No finite val_select score observed; best.pt not created")
    return best_path


def _evenly_spaced_shots(shots: Sequence[int], max_shots: int) -> list[int]:
    sorted_s = sorted(int(s) for s in shots)
    if max_shots <= 0 or max_shots >= len(sorted_s):
        return sorted_s
    idx = np.linspace(0, len(sorted_s) - 1, num=int(max_shots)).round().astype(int)
    return [sorted_s[int(i)] for i in idx]


def eval_tokamark_ft(
    task: tasks.TaskSpec,
    ckpt_path: Path | str,
    out_dir: Path | str,
    device: torch.device | str,
    *,
    split: str = "val_report",
    allow_test: bool = False,
    num_workers: int = 24,
    batch_size: int = 64,
    max_shots: int = 0,
) -> dict[str, Any]:
    """Evaluate saved ``best.pt`` via ``harness.score`` and write ``score.json`` with 95% shot-bootstrap CI."""
    validate_split_hygiene(split, role="eval", allow_test=allow_test)
    out_path = paths.prepare_write_root(Path(out_dir))
    dev = torch.device(device)
    model, cfg, saved = load_ft_model(task, ckpt_path, dev)

    shots = _evenly_spaced_shots(tasks.split_shots(split), max_shots) if max_shots > 0 else None
    pred_fn = _blind_to_targets(make_predict_fn(model, task, dev, history_s=cfg.history_s))
    eval_sub = out_path / f"eval_{split}"
    res = harness.score(
        task,
        pred_fn,
        eval_sub,
        split=split,
        shots=shots,
        history_s=cfg.history_s,
        num_workers=num_workers,
        batch_size=batch_size,
    )
    per_shot_vals = res.per_shot["NRMSE"].dropna().to_numpy(dtype=np.float64)
    ci_lo, ci_hi = headroom_table.bootstrap_ci(per_shot_vals)

    trained_steps = int(saved.get("step", 0))
    last_p = Path(ckpt_path).parent / "last.pt"
    if last_p.is_file():
        try:
            trained_steps = int(torch.load(last_p, map_location="cpu", weights_only=False).get("step", trained_steps))
        except Exception:
            pass

    record: dict[str, Any] = {
        "task": task.name,
        "init": cfg.init,
        "predictor": f"ignite_v2_ft_{cfg.init}",
        "split": split,
        "n_shots_requested": int(max_shots) if max_shots > 0 else int(len(tasks.split_shots(split))),
        "nrmse": float(res.task_nrmse),
        "ci_lo": float(ci_lo),
        "ci_hi": float(ci_hi),
        "n_shots": int(len(res.per_shot)),
        "n_windows": int(res.n_windows),
        "checkpoint_path": str(Path(ckpt_path).resolve()),
        "checkpoint_sha256": hashlib.sha256(Path(ckpt_path).read_bytes()).hexdigest(),
        "best_step": int(saved.get("step", 0)),
        "best_val_select_nrmse": saved.get("val_nrmse"),
        "trained_steps": trained_steps,
        "max_steps": int(cfg.max_steps),
        "ft_mode": cfg.ft_mode,
        "lora_rank": int(cfg.lora_rank) if cfg.ft_mode == "lora" else None,
        "use_v2_codec_tokens": bool(cfg.use_v2_codec_tokens),
        "batch_size": int(cfg.batch_size),
        "accum_steps": int(cfg.accum_steps),
        "history_s": cfg.history_s,
        "ckpt_source": cfg.ckpt_path,
        "scored_blind": True,
        "per_signal": [
            {"feature_name": str(r.feature_name), "nrmse": float(r.NRMSE)}
            for r in res.per_signal.itertuples(index=False)
        ],
        "git_revision": baselines._GIT_REVISION,
        "code_sha256": baselines.scoring_code_sha256(),
        "date": datetime.now(timezone.utc).isoformat(),
    }
    _write_json_atomic(out_path / "score.json", record)
    print(
        f"[tokamark_ft] {task.name} ({cfg.init}) {split}: NRMSE={res.task_nrmse:.4f} "
        f"[{ci_lo:.4f}, {ci_hi:.4f}] ({len(res.per_shot)} shots, {res.n_windows} windows)",
        flush=True,
    )
    return record


def eval_zeroshot_task_4_4(
    out_dir: Path | str,
    *,
    ckpt_path: Path | str = DEFAULT_CKPT_PATH,
    cache_dir: Path | str | None = None,
    codecs_dir: Path | str = DEFAULT_CODECS_DIR,
    cache_v1_dir: Path | str = timebase.CACHE_V1_DEFAULT,
    actuator_stats_path: Path | str = DEFAULT_ACTUATOR_STATS_PATH,
    split: str = "val_report",
    allow_test: bool = False,
    max_shots: int = 100,
    temperature: float = 1.0,
    gumbel: float = 3.0,
    seed: int = 0,
    batch_size: int = 128,
    num_workers: int = 8,
    device: str | torch.device = "auto",
) -> dict[str, Any]:
    """Run zero-shot MaskGIT rollout on ``task_4-4`` (``summary-ip``, 150 ms -> 100 ms) with zero leakage."""
    validate_split_hygiene(split, role="eval", allow_test=allow_test)
    out_path = paths.prepare_write_root(Path(out_dir))

    from . import eval_v2

    bundle = eval_v2.load_v2_model_and_codecs(
        ckpt_path,
        cache_dir=cache_dir,
        codecs_dir=codecs_dir,
        cache_v1_dir=cache_v1_dir,
        device=device,
        load_tokeye=False,
        load_camera=False,
    )
    dev = bundle.device
    task = tasks.load_task("task_4-4")
    mu_np, sd_np = load_actuator_mu_sd(actuator_stats_path)
    mu_54 = torch.from_numpy(mu_np).to(dev, dtype=torch.float32)
    sd_54 = torch.from_numpy(sd_np).to(dev, dtype=torch.float32)

    mag_codec = bundle.fixed_bundle.codecs["magnetics_slow"]
    ip_spec = next(s for s in task.outputs if s.name == "summary-ip")
    gen = torch.Generator(device=dev).manual_seed(int(seed))

    # Only magnetics_slow + dalpha + sxr_lower + sxr_upper are encoded from task_4-4 inputs;
    # all other modalities (efit_*, thomson_*, camera_*, actuators_out, mirnov_*) are masked as blind.
    encoded_mods = {"magnetics_slow", "dalpha", "sxr_lower", "sxr_upper"}
    blind_mods = [m.name for m in bundle.cfg.modalities if m.name not in encoded_mods]
    forbid_map = {
        "magnetics_slow": torch.full(
            (mag_codec.n_tok,), fixed_codecs.FIXED_MISSING_CODE, dtype=torch.long, device=dev
        )
    }

    zs_state = {"batches": 0, "windows": 0, "t0": time.monotonic()}

    def predict_zeroshot(batch: harness.WindowBatch) -> dict[str, np.ndarray]:
        b = len(batch.shot_ids)
        # 1. Encode magnetics_slow (6 history frames) via FixedCodecBundle
        mag_codes_list = []
        for bi in range(b):
            shot_data: dict[str, cache.CachedSignal | None] = {}
            for spec in mag_codec.signals:
                phys = batch.inputs[spec.name][bi]  # (*values_shape, T_in)
                st = bundle.v1_stats.get(spec.name)
                vals_m = transform.to_model(phys, st) if st is not None else phys
                shot_data[spec.name] = cache.CachedSignal(
                    values=vals_m.astype(np.float32),
                    t0=0.0,
                    dt=float(spec.dt),
                )
            c_m, _ = mag_codec.encode_codes(
                shot_data, window_t0=0.0, n_live_frames=6, padded_frames=6
            )
            mag_codes_list.append(c_m)
        seed_codes: dict[str, Tensor] = {
            "magnetics_slow": torch.stack(mag_codes_list, dim=0).to(dev, dtype=torch.long)
        }

        # 2. Encode FastTS (dalpha, sxr_lower, sxr_upper) via trained FastTSCodecs
        for mod in ("dalpha", "sxr_lower", "sxr_upper"):
            sig_name, n_ch = fastts_data.FASTTS_SIGNALS[mod]
            phys = batch.inputs[sig_name]  # (B, C, 7500)
            st = bundle.v1_stats.get(sig_name)
            if st is not None:
                flat_p = phys.transpose(1, 0, 2).reshape(n_ch, b * 7500)
                flat_z = transform.to_model(flat_p, st)
                z = flat_z.reshape(n_ch, b, 7500).transpose(1, 0, 2)
            else:
                z = phys
            z = np.where(np.isfinite(z), z, 0.0).astype(np.float32)
            frames_nct = z.reshape(b, n_ch, 6, 1250).transpose(0, 2, 1, 3).reshape(b * 6, n_ch, 1250)
            f_codec, f_cfg = bundle.fastts_codecs[mod][:2]
            c_f = fastts_data.encode_fastts_frames_25ms(
                f_codec, f_cfg, frames_nct, mod, device=dev, batch_size=max(32, b * 6)
            )
            flat_f = frame_cache.flatten_fsq_codes(c_f, f_codec)
            seed_codes[mod] = flat_f.reshape(b, 6, -1).to(dev, dtype=torch.long)

        # 3. Mask all unprovided/excluded modalities
        for m in bundle.cfg.modalities:
            if m.name not in seed_codes:
                seed_codes[m.name] = torch.full(
                    (b, 6, m.n_tok), m.codebook_size, dtype=torch.long, device=dev
                )

        # 4. Actuators (B, 10, 108) strictly from task_4-4's 4 actuators
        acts_phys = {
            s.name: torch.from_numpy(np.ascontiguousarray(batch.actuators[s.name])).to(dev, dtype=torch.float32)
            for s in task.actuators
        }
        acts_108, _ = build_tokamark_actuator_tensor(
            acts_phys,
            task,
            f_in=6,
            f_total=10,
            mu_54=mu_54,
            sd_54=sd_54,
            batch_size=b,
            device=dev,
            dtype=torch.float32,
            return_subframe=False,
        )

        with torch.inference_mode(), _autocast_ctx(dev):
            traj = bundle.model.rollout(
                seed_codes,
                acts_108,
                n_predict=4,
                temperature=float(temperature),
                gumbel=float(gumbel),
                gate=0.0,
                consensus_n=1,
                return_mean=False,
                blind=blind_mods,
                forbid=forbid_map,
                history_cache=True,
                generator=gen,
            )

        zs_state["batches"] += 1
        zs_state["windows"] += b
        if zs_state["batches"] % 10 == 0:
            elapsed = max(time.monotonic() - zs_state["t0"], 1e-6)
            print(
                f"[tokamark_zeroshot] batches={zs_state['batches']} windows={zs_state['windows']} "
                f"({zs_state['windows'] / elapsed:.2f} win/s, elapsed={elapsed:.1f}s)",
                flush=True,
            )

        mag_pred = traj["magnetics_slow"][:, 6:10].cpu()  # (B, 4, 202)
        preds = np.empty((b, 1, 400), dtype=np.float32)
        for bi in range(b):
            dec = mag_codec.decode_to_signals(mag_pred[bi], n_frames=4)["summary-ip"]
            dec = np.where(np.isfinite(dec), dec, np.float32(ip_spec.mean)).astype(np.float32)
            preds[bi] = dec.reshape(1, 400)
        return {"summary-ip": preds}

    all_split_shots = tasks.split_shots(split)
    shots = _evenly_spaced_shots(all_split_shots, max_shots) if max_shots > 0 else all_split_shots
    res = harness.score(
        task,
        _blind_to_targets(predict_zeroshot),
        out_path / f"eval_{split}",
        split=split,
        shots=shots,
        num_workers=min(int(num_workers), len(shots)),
        batch_size=batch_size,
    )
    per_shot_vals = res.per_shot["NRMSE"].dropna().to_numpy(dtype=np.float64)
    ci_lo, ci_hi = headroom_table.bootstrap_ci(per_shot_vals)

    record = {
        "task": "task_4-4",
        "mode": "zeroshot_rollout",
        "predictor": "ignite_v2_zeroshot_rollout",
        "split": split,
        "subset_description": (
            f"{len(shots)}/{len(all_split_shots)} evenly spaced {split} shots"
            if len(shots) < len(all_split_shots)
            else f"full {split} ({len(all_split_shots)} shots)"
        ),
        "temperature": float(temperature),
        "gumbel": float(gumbel),
        "seed": int(seed),
        "nrmse": float(res.task_nrmse),
        "ci_lo": float(ci_lo),
        "ci_hi": float(ci_hi),
        "n_shots": int(len(res.per_shot)),
        "n_windows": int(res.n_windows),
        "ckpt_source": str(ckpt_path),
        "ckpt_step": int(bundle.step),
        "scored_blind": True,
        "git_revision": baselines._GIT_REVISION,
        "date": datetime.now(timezone.utc).isoformat(),
    }
    _write_json_atomic(out_path / "score.json", record)
    print(
        f"[tokamark_zeroshot] task_4-4 {split} ({record['subset_description']}, "
        f"T={temperature}, g={gumbel}): NRMSE={res.task_nrmse:.4f} [{ci_lo:.4f}, {ci_hi:.4f}]",
        flush=True,
    )
    return record


def _read_json_safe(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
        return doc if isinstance(doc, dict) else None
    except Exception:
        return None


def _fmt_val(v: float | None, digits: int = 4) -> str:
    if v is None or not math.isfinite(float(v)):
        return "—"
    return f"{float(v):.{digits}f}"


def _fmt_ci(doc: Mapping[str, Any] | None) -> str:
    if not doc or doc.get("nrmse") is None:
        return "—"
    v = float(doc["nrmse"])
    lo, hi = doc.get("ci_lo"), doc.get("ci_hi")
    if lo is not None and hi is not None and math.isfinite(float(lo)) and math.isfinite(float(hi)):
        return f"{v:.4f} [{float(lo):.4f}, {float(hi):.4f}]"
    return f"{v:.4f}"


def aggregate_tokamark_results(
    *,
    runs_root: Path | str = DEFAULT_RUNS_ROOT,
    eval_dir: Path | str = DEFAULT_EVAL_DIR,
    headroom_csv: Path | str = DEFAULT_HEADROOM_CSV,
    task_names: Sequence[str] = tasks.STAGE0_TASKS,
    output_stem: str = "tokamark_ft_b2s5000",
) -> dict[str, Any]:
    """Aggregate TokaMark downstream finetuning, scratch controls, and zero-shot scores into JSON + MD."""
    r_root = Path(runs_root)
    e_dir = paths.prepare_write_root(Path(eval_dir))
    hr_path = Path(headroom_csv)

    # Split hygiene audit: ensure no 'test' split evaluation exists under runs_root
    test_leaks: list[str] = []
    if r_root.is_dir():
        for p in r_root.rglob("score.json"):
            doc = _read_json_safe(p)
            if doc and doc.get("split") == "test":
                test_leaks.append(str(p))
        for p in r_root.rglob("eval_test"):
            test_leaks.append(str(p))
    if test_leaks:
        raise RuntimeError(f"Split hygiene violation: found test split artifacts under {r_root}: {test_leaks}")

    hr_df: pd.DataFrame | None = None
    if hr_path.is_file():
        hr_df = pd.read_csv(hr_path).set_index("task")

    zeroshot_doc = _read_json_safe(r_root / "zeroshot_task_4-4" / "score.json")

    rows: list[dict[str, Any]] = []
    for tname in task_names:
        pub = tasks.PUBLISHED.get(tname, {})
        hr_row = hr_df.loc[tname].to_dict() if (hr_df is not None and tname in hr_df.index) else {}

        ft_pre = _read_json_safe(r_root / tname / "pretrained" / "score.json")
        ft_scr = _read_json_safe(r_root / tname / "scratch" / "score.json")

        def _hr_float(col: str) -> float | None:
            v = hr_row.get(col)
            if v is None or (isinstance(v, float) and not math.isfinite(v)):
                return None
            try:
                f = float(v)
                return f if math.isfinite(f) else None
            except Exception:
                return None

        best_pub = tasks.best_published(tname) if tname in tasks.PUBLISHED else None
        ft_val = float(ft_pre["nrmse"]) if (ft_pre and ft_pre.get("nrmse") is not None) else None
        scr_val = float(ft_scr["nrmse"]) if (ft_scr and ft_scr.get("nrmse") is not None) else None

        pretrain_gain_pct = None
        if ft_val is not None and scr_val is not None and scr_val > 0:
            pretrain_gain_pct = 100.0 * (scr_val - ft_val) / scr_val

        zs_doc = zeroshot_doc if tname == "task_4-4" else None

        rows.append(
            {
                "task": tname,
                "mean_val_report": _hr_float("mean_val"),
                "mean_test": pub.get("mean"),
                "persistence_val_report": _hr_float("persistence_val"),
                "persistence_test": pub.get("persistence"),
                "direct_stage0_val_report": _hr_float("direct_val"),
                "direct_stage0_lo": _hr_float("direct_lo"),
                "direct_stage0_hi": _hr_float("direct_hi"),
                "tokamind_paper_test": pub.get("tokamind_paper"),
                "tokamind_rerun_test": pub.get("tokamind_rerun"),
                "gentoka_test": pub.get("gentoka"),
                "best_published_test": best_pub,
                "ignite_v2_ft_val_report": ft_pre,
                "ignite_v2_scratch_val_report": ft_scr,
                "pretrain_gain_pct": pretrain_gain_pct,
                "ignite_v2_zeroshot_val_report": zs_doc,
            }
        )

    payload = {
        "benchmark": "TokaMark Downstream Benchmark — IGNITE MAST v2 (d1024x16, step 5000)",
        "runs_root": str(r_root),
        "split_hygiene": {
            "train_split": "train",
            "selection_split": "val_select",
            "report_split": "val_report",
            "test_split_untouched": True,
            "test_artifacts_found": 0,
        },
        "tasks": rows,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }

    json_out = e_dir / f"{output_stem}.json"
    md_out = e_dir / f"{output_stem}.md"
    _write_json_atomic(json_out, payload)

    # Render clean Markdown table with explicit val_report vs test labels
    lines = [
        "# TokaMark Downstream Finetuning Benchmark (`stage_b2_d1024` step 5000)",
        "",
        "- **Split hygiene verified:** Trained strictly on `train`, selected on `val_select`, evaluated on unseen `val_report` (`test` split completely untouched: 0 artifacts).",
        "- **Note on splits:** `Mean`, `Direct Stage-0`, `IGNITE v2 FT`, `IGNITE v2 Scratch`, and `IGNITE v2 Zero-Shot` are scored on **`val_report`** (557 shots). Published `TokaMind paper/rerun` and `GenToka` numbers are from **`test`** (1,110 shots); `Mean (test)` & `Persistence (test)` are shown alongside `val_report` baselines.",
        "",
        "| Task | Mean (`val_report` / `test`) | Persist (`val_report` / `test`) | Direct Stage-0 (`val_report`) | TokaMind Paper (`test`) | TokaMind Rerun (`test`) | GenToka (`test`) | IGNITE v2 d1024 FT (`val_report`) [95% CI] | IGNITE v2 Scratch (`val_report`) [95% CI] | Pretrain Gain | Zero-Shot (`val_report`) |",
        "|---|---:|---:|---:|---:|---:|---:|---|---|---:|---|",
    ]
    for r in rows:
        t_lbl = r["task"].removeprefix("task_")
        mean_str = f"{_fmt_val(r['mean_val_report'])} / {_fmt_val(r['mean_test'], 3)}"
        pers_str = f"{_fmt_val(r['persistence_val_report'])} / {_fmt_val(r['persistence_test'], 3)}"
        if r["direct_stage0_val_report"] is not None and r["direct_stage0_lo"] is not None:
            dir_str = f"{r['direct_stage0_val_report']:.4f} [{r['direct_stage0_lo']:.4f}, {r['direct_stage0_hi']:.4f}]"
        else:
            dir_str = _fmt_val(r["direct_stage0_val_report"])
        gain_str = f"{r['pretrain_gain_pct']:+.1f}%" if r["pretrain_gain_pct"] is not None else "—"
        zs_doc = r["ignite_v2_zeroshot_val_report"]
        zs_str = f"{_fmt_ci(zs_doc)} ({zs_doc['subset_description']})" if zs_doc else "—"
        lines.append(
            "| "
            + " | ".join(
                [
                    t_lbl,
                    mean_str,
                    pers_str,
                    dir_str,
                    _fmt_val(r["tokamind_paper_test"], 3),
                    _fmt_val(r["tokamind_rerun_test"]),
                    _fmt_val(r["gentoka_test"]),
                    _fmt_ci(r["ignite_v2_ft_val_report"]),
                    _fmt_ci(r["ignite_v2_scratch_val_report"]),
                    gain_str,
                    zs_str,
                ]
            )
            + " |"
        )
    lines.append("")
    md_out.write_text("\n".join(lines), encoding="utf-8")
    return payload
