"""IGNITE FAIR-MAST v4 (5 ms, 1B-scale & Multi-Device Ready) dynamics backbone, termination head, and zero-sync data pipeline.

Key upgrades over MAST v3:
- **1B-Scale Presets:** ``smoke_d512`` (~60M), ``d1024_L16`` (~290M), ``d1024_L24`` (~430M,
  DIII-D backbone match), and ``v4_1b`` (``d_model=1536, depth=24, n_heads=24, ffn_mult=4``,
  ~1B params).
- **Hoisted Dual-Clock Physical-Time RoPE:** Computed once per forward/step and passed to all
  transformer blocks. Half of the attention heads rotate by wall-clock elapsed time
  (``t_sec / t_ref_s``) and half rotate by confinement-normalized time (``t_sec / tau_char_s``)
  for MAST <-> DIII-D cross-reactor cadence invariance.
- **1B Stability Architecture:** Native ``nn.RMSNorm``, bias-free ``SwiGLU`` FFN, per-head
  pre-RoPE ``QK-Norm``, ``N(0, 0.02)`` embedding/linear init, ``1 / sqrt(3 * depth)`` residual
  output-projection scaling, FP32 logit z-loss (``1e-4``), and per-modality label smoothing
  (``0.05`` on Mirnov FSQ).
- **Multi-Device Conditioning:** Prepended ``device_id`` token (``MAST`` / ``DIII-D`` / extensible)
  attended by all diagnostic tokens in spatial self-attention.
- **Integrated ``TerminationHeadV4``:** 1-query attention-pooled 7-class plasma phase classifier,
  right-censored 3-class competing-risk ``<EOS>`` survival hazard head, and 3-horizon (25/50/100 ms)
  disruption warning head with dual-gate hysteresis stopping rule.
- **Zero-Sync Training & RAM-Resident Cache:** CPU collator runs ``sample_v4_training_masks`` in
  DataLoader workers with zero GPU ``.item()`` / ``nonzero()`` syncs during ``training_loss``, and
  ``V4FrameCodeDataset(preload_ram=True)`` caches the entire ~3-5 GB v4 dataset in RAM.
"""

from __future__ import annotations

import contextlib
import csv
import dataclasses
import json
import math
import os
import warnings
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
from torch import Tensor

from .fsq_factorized import FactorizedFSQEmbed, FactorizedFSQHead
from torch.utils.data import Dataset

from ... import attention as _attn

# ---------------------------------------------------------------------------
# Shared v4 contract constants (aligned with v4-data-codecs)
# ---------------------------------------------------------------------------

DT_FRAME_S: float = 0.005
TRAIN_FRAMES: int = 80
EVAL_ROLLOUT_FRAMES: int = 100
MAX_EVAL_FRAMES: int = 240

DEFAULT_V4_ROOT: Path = Path("/models/intermediate/mast/v4_5ms")
DEFAULT_CACHE_DIR: Path = DEFAULT_V4_ROOT / "cache"
DEFAULT_CODECS_DIR: Path = DEFAULT_V4_ROOT / "codecs"
DEFAULT_RUNS_DIR: Path = DEFAULT_V4_ROOT / "runs"
DEFAULT_EVAL_DIR: Path = DEFAULT_V4_ROOT / "eval"

D_ACT_V4: int = 64
ACTUATOR_DIM_V4: int = 2 * D_ACT_V4  # 128 (64 channels + 64 validity flags; 0..53 == v3)

ORDERED_N_BINS: int = 256
ORDERED_MISSING_CODE: int = 256
ORDERED_VOCAB_SIZE: int = 257
ORDERED_MASK_ID: int = 257

CAMERA_MISSING_CODE: int = 1000
CAMERA_VOCAB_SIZE: int = 1001
CAMERA_MASK_ID: int = 1001

NUM_PHASES_V4: int = 7
NUM_HAZARD_CLASSES_V4: int = 3
TTD_HORIZONS_FRAMES_V4: tuple[int, ...] = (5, 10, 20)  # 25 ms, 50 ms, 100 ms at 5 ms

PHASE_NAMES_V4: tuple[str, ...] = (
    "PRE_BREAKDOWN",
    "RAMPUP",
    "FLATTOP",
    "RAMPDOWN",
    "QUENCH",
    "POST_SHOT_BUFFER",
    "EOS",
)

# Multi-device registry (MAST <-> DIII-D + extensible reactors)
DEVICE_ID_MAP: dict[str, int] = {
    "mast": 0,
    "diiid": 1,
    "jet": 2,
    "sparc": 3,
    "iter": 4,
}
DEFAULT_TAU_CHAR_BY_DEVICE: dict[str, float] = {
    "mast": 0.050,   # ~50 ms nominal confinement/discharge timescale
    "diiid": 0.250,  # ~250 ms nominal confinement/discharge timescale
    "jet": 0.400,
    "sparc": 0.500,
    "iter": 2.000,
}

ORDERED_SOFT_MODALITIES_V4: tuple[str, ...] = (
    "camera_rgb_stats",
    "efit_scalars",
    "efit_shape_psi",
    "thomson_te",
    "thomson_ne",
    "magnetics_slow",
    "actuators_out",
    "sxr_level_stats",
    "bolometer",
    "summary_extra",
    "eq_profiles",
    "cxrs",
)
ORDERED_SOFT_SET_V4: frozenset[str] = frozenset(ORDERED_SOFT_MODALITIES_V4)

MISSING_CODE_BY_MODALITY_V4: dict[str, int] = {
    "camera_rgb": CAMERA_MISSING_CODE,
    **{m: ORDERED_MISSING_CODE for m in ORDERED_SOFT_MODALITIES_V4},
}

FA4_MAX_BATCH: int = 65535
_SAMPLE_CHUNK: int = 4096

# Exact Actuators v3/v4 channel indices (0..53 identical to v3; 54..63 v4 extras).
TOKAMARK_ACTUATOR_INDICES: dict[str, tuple[int, ...]] = {
    "G1": (),
    "G2": (3, 41, 42, 43, 44),
    "G3_G4": (3, 7, 46, 47),
}
GROUP5_PF_INDICES: tuple[int, ...] = (41, 42, 43, 44)
GROUP5_VALVE_INDICES: tuple[int, ...] = (10, 14, 15, 16, 12, 13)
GROUP5_GAS_LEAK_INDICES: tuple[int, ...] = (
    (5, 6, 7) + tuple(range(8, 41)) + (55,) + tuple(range(64, 74))
)


@dataclass(frozen=True)
class ModalitySpecV4:
    """One frozen codec's token layout in the FAIR-MAST v4 5 ms frame."""

    name: str
    family: str
    n_tok: int
    codebook_size: int = 1000
    missing_code: int | None = None
    ordered_soft: bool = False

    @property
    def mask_id(self) -> int:
        return int(self.codebook_size)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "family": self.family,
            "n_tok": int(self.n_tok),
            "codebook_size": int(self.codebook_size),
            "missing_code": None if self.missing_code is None else int(self.missing_code),
            "ordered_soft": bool(self.ordered_soft),
        }

    @classmethod
    def from_dict(cls, doc: Mapping[str, Any]) -> ModalitySpecV4:
        name = str(doc["name"])
        mc = doc.get("missing_code", MISSING_CODE_BY_MODALITY_V4.get(name))
        ordered = bool(doc.get("ordered_soft", name in ORDERED_SOFT_SET_V4))
        return cls(
            name=name,
            family=str(doc["family"]),
            n_tok=int(doc["n_tok"]),
            codebook_size=int(doc["codebook_size"]),
            missing_code=None if mc is None else int(mc),
            ordered_soft=ordered,
        )


# Exact canonical 19 FAIR-MAST v4 modalities: 596 tokens/frame (527 v3 + 69 Tier-1 v4)
CANONICAL_MODALITIES_V4: tuple[ModalitySpecV4, ...] = (
    # 13 v3 modalities (exact order & shapes = 527 tok/f)
    ModalitySpecV4("mirnov_omv", "spectro", 64, 1000, None, False),
    ModalitySpecV4("mirnov_cc", "spectro", 64, 1000, None, False),
    ModalitySpecV4("dalpha", "fastts", 10, 1000, None, False),
    ModalitySpecV4("sxr_upper", "fastts", 10, 1000, None, False),
    ModalitySpecV4("sxr_lower", "fastts", 10, 1000, None, False),
    ModalitySpecV4("camera_rgb", "video", 48, 1001, CAMERA_MISSING_CODE, False),
    ModalitySpecV4("camera_rgb_stats", "slowts", 2, 257, ORDERED_MISSING_CODE, True),
    ModalitySpecV4("efit_scalars", "slowts", 17, 257, ORDERED_MISSING_CODE, True),
    ModalitySpecV4("efit_shape_psi", "slowts", 80, 257, ORDERED_MISSING_CODE, True),
    ModalitySpecV4("thomson_te", "slowts", 32, 257, ORDERED_MISSING_CODE, True),
    ModalitySpecV4("thomson_ne", "slowts", 32, 257, ORDERED_MISSING_CODE, True),
    ModalitySpecV4("magnetics_slow", "slowts", 140, 257, ORDERED_MISSING_CODE, True),
    ModalitySpecV4("actuators_out", "slowts", 18, 257, ORDERED_MISSING_CODE, True),
    # 6 Tier-1 FAIR-MAST v4 modalities (+69 tok/f -> 596 total)
    ModalitySpecV4("sxr_tangential", "fastts", 10, 1000, None, False),
    ModalitySpecV4("sxr_level_stats", "slowts", 4, 257, ORDERED_MISSING_CODE, True),
    ModalitySpecV4("bolometer", "slowts", 9, 257, ORDERED_MISSING_CODE, True),
    ModalitySpecV4("summary_extra", "slowts", 10, 257, ORDERED_MISSING_CODE, True),
    ModalitySpecV4("eq_profiles", "slowts", 20, 257, ORDERED_MISSING_CODE, True),
    ModalitySpecV4("cxrs", "slowts", 16, 257, ORDERED_MISSING_CODE, True),
)

TOKENS_PER_FRAME_V4: int = sum(m.n_tok for m in CANONICAL_MODALITIES_V4)  # 596

# Balanced default modality loss weights (Mirnov 34%, FastTS 18%, Camera 5%, Core Slow 31%, Tier-1 12%)
DEFAULT_V4_MOD_WEIGHTS: dict[str, float] = {
    "mirnov_omv": 0.17,
    "mirnov_cc": 0.17,
    "dalpha": 0.06,
    "sxr_upper": 0.04,
    "sxr_lower": 0.04,
    "sxr_tangential": 0.04,
    "camera_rgb": 0.045,
    "camera_rgb_stats": 0.005,
    "efit_scalars": 0.05,
    "efit_shape_psi": 0.06,
    "thomson_te": 0.04,
    "thomson_ne": 0.04,
    "magnetics_slow": 0.07,
    "actuators_out": 0.05,
    "sxr_level_stats": 0.02,
    "bolometer": 0.025,
    "summary_extra": 0.025,
    "eq_profiles": 0.025,
    "cxrs": 0.025,
}

# Tier-B rebalanced modality weights for v4_fpp_1b (boosted core/EFIT/TS/actuators, trimmed Mirnov + FPP mods)
FPP_BALANCED_MOD_WEIGHTS_V4: dict[str, float] = {
    "mirnov_omv": 0.11,
    "mirnov_cc": 0.11,
    "dalpha": 0.04,
    "sxr_upper": 0.03,
    "sxr_lower": 0.03,
    "sxr_tangential": 0.03,
    "camera_rgb": 0.035,
    "camera_rgb_stats": 0.005,
    "efit_scalars": 0.12,
    "efit_shape_psi": 0.08,
    "thomson_te": 0.06,
    "thomson_ne": 0.06,
    "magnetics_slow": 0.08,
    "actuators_out": 0.08,
    "sxr_level_stats": 0.015,
    "bolometer": 0.02,
    "summary_extra": 0.02,
    "eq_profiles": 0.02,
    "cxrs": 0.02,
    # Additive v4_fpp modalities
    "rbb": 0.03,
    "hxr_disruption": 0.025,
    "divertor_ir": 0.02,
    "pf_passive": 0.02,
}

MOD_WEIGHT_PRESETS_V4: dict[str, dict[str, float]] = {
    "default": DEFAULT_V4_MOD_WEIGHTS,
    "fpp_balanced": FPP_BALANCED_MOD_WEIGHTS_V4,
}

# Per-modality label smoothing (0.05 on high-entropy Mirnov FSQ, 0.0 elsewhere)
DEFAULT_V4_LABEL_SMOOTHING: dict[str, float] = {
    "mirnov_omv": 0.05,
    "mirnov_cc": 0.05,
}

DEFAULT_PER_MODALITY_GUMBEL_V4: dict[str, float] = {
    "mirnov_omv": 3.0,
    "mirnov_cc": 3.0,
    "dalpha": 3.0,
    "sxr_upper": 3.0,
    "sxr_lower": 3.0,
    "sxr_tangential": 3.0,
    "camera_rgb": 3.0,
    "camera_rgb_stats": 1.0,
    "efit_scalars": 1.0,
    "efit_shape_psi": 1.0,
    "thomson_te": 1.0,
    "thomson_ne": 1.0,
    "magnetics_slow": 1.0,
    "actuators_out": 1.0,
    "sxr_level_stats": 1.0,
    "bolometer": 1.0,
    "summary_extra": 1.0,
    "eq_profiles": 1.0,
    "cxrs": 1.0,
}

TOKAMARK_INPUT_SUBSETS: tuple[tuple[str, ...], ...] = (
    ("magnetics_slow",),
    ("thomson_te", "thomson_ne"),
    ("thomson_te", "thomson_ne", "dalpha", "sxr_lower", "sxr_upper"),
    ("magnetics_slow", "dalpha", "sxr_lower", "sxr_upper", "mirnov_cc", "mirnov_omv"),
    (
        "magnetics_slow",
        "dalpha",
        "sxr_lower",
        "sxr_upper",
        "mirnov_cc",
        "mirnov_omv",
        "thomson_te",
        "thomson_ne",
    ),
)


# ---------------------------------------------------------------------------
# SafeAttentionDispatch (compile-friendly SDPA + FA4 guard)
# ---------------------------------------------------------------------------


class SafeAttentionDispatch:
    """Safe attention dispatcher guarding FlashAttention-4 against 16-bit CUDA grid limits.

    When running under ``torch.compile`` (``torch.compiler.is_compiling()``), routes directly to
    ``F.scaled_dot_product_attention`` (cuDNN SDPA on SM100+ is within 2.8% of FA4 with zero
    graph breaks). Otherwise routes ``B <= 65535`` to FA4 when available.
    """

    MAX_FA4_BATCH: int = FA4_MAX_BATCH

    @classmethod
    def should_use_fa4(cls, q: Tensor) -> bool:
        if torch.compiler.is_compiling():
            return False
        if int(q.shape[0]) > cls.MAX_FA4_BATCH:
            return False
        return bool(_attn.use_fa4(q))

    @classmethod
    def attention(cls, q: Tensor, k: Tensor, v: Tensor, causal: bool = False) -> Tensor:
        if causal and q.shape[-2] != k.shape[-2]:
            raise ValueError(
                f"causal attention needs Lq == Lk, got {q.shape[-2]} and {k.shape[-2]}"
            )
        if cls.should_use_fa4(q):
            return _attn.attention(q, k, v, causal=causal)
        return F.scaled_dot_product_attention(q, k, v, is_causal=causal)


# ---------------------------------------------------------------------------
# Hoisted Dual-Clock Physical-Time RoPE
# ---------------------------------------------------------------------------


def _rotate_half(x: Tensor) -> Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


class DualClockTemporalRoPE(nn.Module):
    """Dual-Clock 1D Physical-Time RoPE computed once per forward and shared across all blocks.

    Splits the ``n_heads`` temporal attention heads into two halves:
    - **Wall-clock heads** (first ``n_heads // 2`` heads): rotate by ``t_sec / t_ref_s``
      (absolute physical time; captures hardware latencies, MHD frequencies, ELM bursts).
    - **Plasma-timescale heads** (remaining ``n_heads - n_heads // 2`` heads): rotate by
      ``t_sec / tau_char_s`` (confinement-normalized dimensionless time; aligns 5 ms MAST and
      50 ms DIII-D trajectories onto a shared dimensionless clock).
    """

    def __init__(
        self,
        head_dim: int,
        n_heads: int,
        *,
        base: float = 10000.0,
        dt_s: float = DT_FRAME_S,
        t_ref_s: float = DT_FRAME_S,
        tau_char_s: float = 0.050,
    ) -> None:
        super().__init__()
        if head_dim <= 0 or head_dim % 2 != 0:
            raise ValueError(f"DualClockTemporalRoPE requires positive even head_dim, got {head_dim}")
        if n_heads <= 0:
            raise ValueError(f"DualClockTemporalRoPE requires positive n_heads, got {n_heads}")
        if t_ref_s <= 0.0 or tau_char_s <= 0.0:
            raise ValueError(f"t_ref_s and tau_char_s must be positive, got {t_ref_s}, {tau_char_s}")
        self.head_dim = int(head_dim)
        self.n_heads = int(n_heads)
        self.n_wall_heads = int(n_heads // 2)
        self.n_plasma_heads = int(n_heads - self.n_wall_heads)
        self.base = float(base)
        self.dt_s = float(dt_s)
        self.t_ref_s = float(t_ref_s)
        self.tau_char_s = float(tau_char_s)

        inv_freq = 1.0 / (
            self.base ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def precompute_cos_sin(
        self,
        seq_len: int,
        *,
        device: torch.device,
        frame_offset: int = 0,
        dt_s: float | None = None,
        tau_char_s: float | Tensor | None = None,
        t_sec: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Precompute hoisted ``(cos, sin)`` of shape ``(1 or B, H, L, head_dim)`` in fp32."""
        inv_f = self.inv_freq.to(device=device, dtype=torch.float32)
        if t_sec is None:
            step = self.dt_s if dt_s is None else float(dt_s)
            idx = torch.arange(
                int(frame_offset),
                int(frame_offset) + int(seq_len),
                device=device,
                dtype=torch.float32,
            )
            t_vals = (idx * step).unsqueeze(0)  # (1, L)
        else:
            t_f = t_sec.to(device=device, dtype=torch.float32)
            if t_f.ndim == 1:
                if int(t_f.shape[0]) != int(seq_len):
                    raise ValueError(f"t_sec length {t_f.shape[0]} != seq_len {seq_len}")
                t_vals = t_f.unsqueeze(0)  # (1, L)
            elif t_f.ndim == 2:
                if int(t_f.shape[1]) != int(seq_len):
                    raise ValueError(f"t_sec seq dim {t_f.shape[1]} != seq_len {seq_len}")
                t_vals = t_f  # (B, L)
            else:
                raise ValueError(f"t_sec must be 1D or 2D, got shape {tuple(t_sec.shape)}")

        if tau_char_s is None:
            tau_t = torch.tensor(self.tau_char_s, device=device, dtype=torch.float32).view(1, 1)
        elif isinstance(tau_char_s, Tensor):
            tau_t = tau_char_s.to(device=device, dtype=torch.float32).clamp_min(1e-6)
            if tau_t.ndim == 0:
                tau_t = tau_t.view(1, 1)
            elif tau_t.ndim == 1:
                tau_t = tau_t.unsqueeze(1)  # (B, 1)
            else:
                raise ValueError(f"tau_char_s tensor must be 0D or 1D, got {tuple(tau_t.shape)}")
        else:
            tau_t = torch.tensor(max(float(tau_char_s), 1e-6), device=device, dtype=torch.float32).view(1, 1)

        pos_wall = t_vals / self.t_ref_s  # (1 or B, L)
        pos_plasma = t_vals / tau_t       # (1 or B, L)

        # Broadcast batch dim if one is B and the other is 1
        bsz = max(int(pos_wall.shape[0]), int(pos_plasma.shape[0]))
        if pos_wall.shape[0] != bsz:
            pos_wall = pos_wall.expand(bsz, -1)
        if pos_plasma.shape[0] != bsz:
            pos_plasma = pos_plasma.expand(bsz, -1)

        # Build per-head phases: (B, H, L, head_dim)
        parts_cos: list[Tensor] = []
        parts_sin: list[Tensor] = []
        if self.n_wall_heads > 0:
            fw = pos_wall.unsqueeze(-1) * inv_f.view(1, 1, -1)  # (B, L, D/2)
            ew = torch.cat([fw, fw], dim=-1).unsqueeze(1)       # (B, 1, L, D)
            parts_cos.append(ew.cos().expand(-1, self.n_wall_heads, -1, -1))
            parts_sin.append(ew.sin().expand(-1, self.n_wall_heads, -1, -1))
        if self.n_plasma_heads > 0:
            fp = pos_plasma.unsqueeze(-1) * inv_f.view(1, 1, -1)
            ep = torch.cat([fp, fp], dim=-1).unsqueeze(1)
            parts_cos.append(ep.cos().expand(-1, self.n_plasma_heads, -1, -1))
            parts_sin.append(ep.sin().expand(-1, self.n_plasma_heads, -1, -1))

        cos = torch.cat(parts_cos, dim=1)  # (1 or B, H, L, D)
        sin = torch.cat(parts_sin, dim=1)
        return cos, sin

    @staticmethod
    def apply_precomputed(
        q: Tensor,
        k: Tensor,
        cos: Tensor,
        sin: Tensor,
        *,
        n_tok_repeat: int = 1,
    ) -> tuple[Tensor, Tensor]:
        """Apply hoisted ``(cos, sin)`` to ``q, k`` of shape ``(B*N, H, L, head_dim)``."""
        if cos.shape[0] > 1 and n_tok_repeat > 1:
            cos_eff = cos.repeat_interleave(n_tok_repeat, dim=0)
            sin_eff = sin.repeat_interleave(n_tok_repeat, dim=0)
        else:
            cos_eff = cos
            sin_eff = sin
        qf, kf = q.float(), k.float()
        q_rot = (qf * cos_eff + _rotate_half(qf) * sin_eff).to(dtype=q.dtype)
        k_rot = (kf * cos_eff + _rotate_half(kf) * sin_eff).to(dtype=k.dtype)
        return q_rot, k_rot


# ---------------------------------------------------------------------------
# Soft two-bin CE + Logit Z-Loss (zero-sync, FP32)
# ---------------------------------------------------------------------------


def soft_two_bin_cross_entropy(
    logits: Tensor,
    lo: Tensor,
    w_hi: Tensor,
    *,
    missing_code: int = ORDERED_MISSING_CODE,
    label_smoothing: float = 0.0,
    return_lse: bool = False,
) -> tuple[Tensor, Tensor] | tuple[Tensor, Tensor, Tensor]:
    """Exact per-token soft two-bin cross-entropy in fp32 without dense one-hot allocation.

    Supports arbitrary leading batch/sequence dimensions ``(..., V)``.
    """
    n_bins = int(missing_code)
    lo_l = lo.long()
    valid = (lo_l >= 0) & (lo_l < n_bins)
    lo_safe = lo_l.clamp(0, n_bins - 1)
    hi_safe = (lo_safe + 1).clamp_max(n_bins - 1)
    w = w_hi.float().clamp(0.0, 1.0)
    w = torch.where(lo_safe < (n_bins - 1), w, torch.zeros_like(w))

    lf = logits.float()
    lse = torch.logsumexp(lf, dim=-1)
    log_p = lf - lse.unsqueeze(-1)
    lp_lo = log_p.gather(-1, lo_safe.unsqueeze(-1)).squeeze(-1)
    lp_hi = log_p.gather(-1, hi_safe.unsqueeze(-1)).squeeze(-1)
    ce = -((1.0 - w) * lp_lo + w * lp_hi)
    if label_smoothing > 0.0:
        eps = float(label_smoothing)
        smooth_nll = -log_p[..., :n_bins].mean(dim=-1)
        ce = (1.0 - eps) * ce + eps * smooth_nll
    ce = torch.where(valid, ce, torch.zeros_like(ce))
    if return_lse:
        return ce, valid, lse
    return ce, valid


def discrete_cross_entropy_with_lse(
    logits: Tensor,
    targets: Tensor,
    *,
    missing_code: int | None = None,
    label_smoothing: float = 0.0,
) -> tuple[Tensor, Tensor, Tensor]:
    """Compute per-token discrete CE, valid mask, and logsumexp in fp32 (zero-sync)."""
    tgt = targets.long()
    if missing_code is not None:
        valid = (tgt >= 0) & (tgt != int(missing_code)) & (tgt < logits.shape[-1])
        safe_tgt = torch.where(valid, tgt, torch.zeros_like(tgt))
    else:
        valid = (tgt >= 0) & (tgt < logits.shape[-1])
        safe_tgt = torch.where(valid, tgt, torch.zeros_like(tgt))

    lf = logits.float()
    lse = torch.logsumexp(lf, dim=-1)
    log_p = lf - lse.unsqueeze(-1)
    nll = -log_p.gather(-1, safe_tgt.unsqueeze(-1)).squeeze(-1)
    if label_smoothing > 0.0:
        eps = float(label_smoothing)
        if missing_code is not None and int(missing_code) < logits.shape[-1]:
            smooth_nll = -log_p[..., : int(missing_code)].mean(dim=-1)
        else:
            smooth_nll = -log_p.mean(dim=-1)
        nll = (1.0 - eps) * nll + eps * smooth_nll
    nll = torch.where(valid, nll, torch.zeros_like(nll))
    return nll, valid, lse


# ---------------------------------------------------------------------------
# Configuration & Presets
# ---------------------------------------------------------------------------


def _swiglu_hidden_dim(d_model: int, ffn_mult: int) -> int:
    """Compute 128-aligned SwiGLU hidden dim matching standard ``ffn_mult * d`` FLOPs/params."""
    raw = (2 * int(ffn_mult) * int(d_model)) // 3
    return max(128, ((raw + 127) // 128) * 128)


DERIVED_MODALITIES_V4: tuple[str, ...] = (
    "efit_scalars",
    "efit_shape_psi",
    "eq_profiles",
    "summary_extra",
)


def parse_exclude_modalities(spec: str | Sequence[str] | None) -> tuple[str, ...]:
    """Parse comma-separated string or sequence of excluded modality names (deduped)."""
    if spec is None:
        return ()
    if isinstance(spec, str):
        raw = [part.strip() for part in spec.split(",") if part.strip()]
    else:
        raw = [str(part).strip() for part in spec if str(part).strip()]
    seen: set[str] = set()
    out: list[str] = []
    for name in raw:
        if name not in seen:
            seen.add(name)
            out.append(name)
    return tuple(out)


def filter_modality_specs(
    modalities: Sequence[ModalitySpecV4],
    exclude: str | Sequence[str] | None = None,
) -> tuple[ModalitySpecV4, ...]:
    """Return ``modalities`` with any excluded names removed.

    Raises :class:`ValueError` if an unknown modality name is requested or if
    filtering would remove all modalities.
    """
    excl = parse_exclude_modalities(exclude)
    if not excl:
        return tuple(modalities)
    known = {m.name for m in modalities}
    unknown = [name for name in excl if name not in known]
    if unknown:
        raise ValueError(
            f"filter_modality_specs: unknown modality name(s) {unknown}; available={sorted(known)}"
        )
    excl_set = set(excl)
    kept = tuple(m for m in modalities if m.name not in excl_set)
    if not kept:
        raise ValueError("filter_modality_specs: cannot exclude all modalities")
    return kept


@dataclass
class IGNITEv4Config:
    """Configuration for :class:`IGNITEv4Model` (1B-scale + Multi-Device Ready)."""

    modalities: tuple[ModalitySpecV4, ...] = CANONICAL_MODALITIES_V4
    excluded_modalities: tuple[str, ...] = ()
    d_model: int = 1536
    depth: int = 24
    n_heads: int = 24
    ffn_mult: int = 4
    d_ff: int | None = None
    dropout: float = 0.0
    grad_ckpt_mode: str = "none"  # "none" | "full" | "selective"
    dt_s: float = DT_FRAME_S
    rope_base: float = 10000.0
    rope_t_ref_s: float = DT_FRAME_S
    tau_char_s: float = 0.050
    actuator_dim: int = ACTUATOR_DIM_V4
    act_cross_attn: bool = True
    n_devices: int = len(DEVICE_ID_MAP)
    default_device_id: int = 0  # 0 = MAST, 1 = DIII-D
    use_mode_embed: bool = False  # True -> 2-entry mode_embed (0=CAUSAL_ROLLOUT, 1=BIDIR_INFILL_INVERSE)
    n_reg_tokens: int = 0  # Learnable register tokens per frame (Darcet et al., ICLR 2024)
    fsq_io_mode: str = "flat"  # "flat" | "factorized" | "factorized_no_cam"
    use_termination_head: bool = True
    n_phases: int = NUM_PHASES_V4
    n_hazard_classes: int = NUM_HAZARD_CLASSES_V4
    n_ttd_horizons: int = len(TTD_HORIZONS_FRAMES_V4)
    z_loss_weight: float = 1e-4
    maskgit_decode_steps: int = 10
    ss_ramp_final_frac: float = 0.75
    ss_ramp_steps: int = 2000
    train_frames: int = TRAIN_FRAMES
    eval_rollout_frames: int = EVAL_ROLLOUT_FRAMES
    max_eval_frames: int = MAX_EVAL_FRAMES
    fsq_levels: tuple[int, ...] = (8, 5, 5, 5)

    def __post_init__(self) -> None:
        if self.grad_ckpt_mode not in ("none", "full", "selective"):
            raise ValueError(
                f"grad_ckpt_mode must be 'none', 'full', or 'selective'; got {self.grad_ckpt_mode!r}"
            )
        if int(self.n_reg_tokens) < 0:
            raise ValueError(f"n_reg_tokens must be >= 0; got {self.n_reg_tokens!r}")
        if self.fsq_io_mode not in ("flat", "factorized", "factorized_no_cam"):
            raise ValueError(
                f"fsq_io_mode must be 'flat', 'factorized', or 'factorized_no_cam'; got {self.fsq_io_mode!r}"
            )

    def uses_factorized_fsq(self, m: ModalitySpecV4) -> bool:
        """Return True if modality ``m`` uses FactorizedFSQEmbed / FactorizedFSQHead."""
        if self.fsq_io_mode == "flat":
            return False
        if m.ordered_soft:
            return False
        n_fsq = 1
        for L in self.fsq_levels:
            n_fsq *= int(L)
        if int(m.codebook_size) < n_fsq:
            return False
        if self.fsq_io_mode == "factorized_no_cam" and m.family == "video":
            return False
        return True

    @classmethod
    def smoke_d512(cls, **overrides: Any) -> IGNITEv4Config:
        """Compact ~60M preset (``d=512, L=12, H=8``)."""
        cfg = cls(d_model=512, depth=12, n_heads=8, ffn_mult=4)
        return dataclasses.replace(cfg, **overrides) if overrides else cfg

    @classmethod
    def d1024_L16(cls, **overrides: Any) -> IGNITEv4Config:
        """~290M preset (``d=1024, L=16, H=16``)."""
        cfg = cls(d_model=1024, depth=16, n_heads=16, ffn_mult=4)
        return dataclasses.replace(cfg, **overrides) if overrides else cfg

    @classmethod
    def d1024_L24(cls, **overrides: Any) -> IGNITEv4Config:
        """~430M preset (``d=1024, L=24, H=16``, DIII-D backbone match)."""
        cfg = cls(d_model=1024, depth=24, n_heads=16, ffn_mult=4)
        return dataclasses.replace(cfg, **overrides) if overrides else cfg

    @classmethod
    def v4_1b(cls, **overrides: Any) -> IGNITEv4Config:
        """Flagship ~1B preset (``d=1536, L=24, H=24, ffn_mult=4``)."""
        cfg = cls(d_model=1536, depth=24, n_heads=24, ffn_mult=4)
        return dataclasses.replace(cfg, **overrides) if overrides else cfg

    @classmethod
    def from_preset(cls, preset: str, **overrides: Any) -> IGNITEv4Config:
        name = str(preset).strip()
        presets = {
            "smoke_d512": cls.smoke_d512,
            "d1024_L16": cls.d1024_L16,
            "d1024_L24": cls.d1024_L24,
            "v4_1b": cls.v4_1b,
        }
        if name not in presets:
            raise ValueError(f"Unknown preset {preset!r}; expected one of {sorted(presets)}")
        return presets[name](**overrides)

    @property
    def resolved_d_ff(self) -> int:
        if self.d_ff is not None:
            return int(self.d_ff)
        return _swiglu_hidden_dim(self.d_model, self.ffn_mult)

    @property
    def n_modalities(self) -> int:
        return len(self.modalities)

    @property
    def tokens_per_frame(self) -> int:
        return sum(m.n_tok for m in self.modalities)

    @property
    def n_prefix_tokens(self) -> int:
        return 1  # device_id conditioning token

    def modality_token_slices(self) -> list[tuple[int, int]]:
        out: list[tuple[int, int]] = []
        off = 0
        for m in self.modalities:
            out.append((off, off + m.n_tok))
            off += m.n_tok
        return out

    def modality_map(self) -> dict[str, ModalitySpecV4]:
        return {m.name: m for m in self.modalities}

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["modalities"] = [m.to_dict() for m in self.modalities]
        d["excluded_modalities"] = list(self.excluded_modalities)
        d["fsq_levels"] = list(self.fsq_levels)
        return d

    @classmethod
    def from_dict(cls, doc: Mapping[str, Any]) -> IGNITEv4Config:
        raw = dict(doc)
        mods = tuple(
            m if isinstance(m, ModalitySpecV4) else ModalitySpecV4.from_dict(m)
            for m in raw["modalities"]
        )
        raw["modalities"] = mods
        if "excluded_modalities" in raw and raw["excluded_modalities"] is not None:
            raw["excluded_modalities"] = parse_exclude_modalities(raw["excluded_modalities"])
        if "fsq_levels" in raw:
            raw["fsq_levels"] = tuple(int(x) for x in raw["fsq_levels"])
        known = {f.name for f in dataclasses.fields(cls)}
        filtered = {k: v for k, v in raw.items() if k in known}
        return cls(**filtered)


# ---------------------------------------------------------------------------
# Tokenizer, QK-Norm Attention, SwiGLU FFN, ST-Block, TerminationHeadV4
# ---------------------------------------------------------------------------


class FrameTokenizerV4(nn.Module):
    """Per-modality embeddings (with ordered-256 soft interpolation) and output classifier heads."""

    def __init__(self, cfg: IGNITEv4Config) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.code_embed = nn.ModuleDict(
            {
                m.name: (
                    FactorizedFSQEmbed(d, levels=cfg.fsq_levels, n_special=2)
                    if cfg.uses_factorized_fsq(m)
                    else nn.Embedding(m.codebook_size + 1, d)
                )
                for m in cfg.modalities
            }
        )
        self.pos_embed = nn.ModuleDict(
            {m.name: nn.Embedding(m.n_tok, d) for m in cfg.modalities}
        )
        self.modality_embed = nn.Embedding(cfg.n_modalities, d)
        self.heads = nn.ModuleDict(
            {
                m.name: (
                    FactorizedFSQHead(d, levels=cfg.fsq_levels)
                    if cfg.uses_factorized_fsq(m)
                    else nn.Linear(d, m.codebook_size)
                )
                for m in cfg.modalities
            }
        )
        self.mask_ids: dict[str, int] = {m.name: m.mask_id for m in cfg.modalities}
        self._mod_index: dict[str, int] = {m.name: i for i, m in enumerate(cfg.modalities)}
        self._ordered_names: frozenset[str] = frozenset(
            m.name for m in cfg.modalities if m.ordered_soft
        )

    def code_vectors(
        self,
        name: str,
        codes: Tensor,
        soft_hi_weight: Tensor | None = None,
    ) -> Tensor:
        if codes.is_floating_point():
            return codes
        c = codes.long()
        emb_table = self.code_embed[name]
        base = emb_table(c)
        if soft_hi_weight is None or name not in self._ordered_names:
            return base
        n_bins = ORDERED_N_BINS
        is_valid = (c >= 0) & (c < n_bins)
        lo_safe = torch.where(is_valid, c, torch.zeros_like(c))
        hi_safe = (lo_safe + 1).clamp_max(n_bins - 1)
        w = soft_hi_weight.to(device=base.device, dtype=base.dtype).clamp(0.0, 1.0)
        w_eff = torch.where(is_valid & (c < (n_bins - 1)), w, torch.zeros_like(w))
        e_hi = emb_table(hi_safe)
        mixed = (1.0 - w_eff).unsqueeze(-1) * base + w_eff.unsqueeze(-1) * e_hi
        return torch.where(is_valid.unsqueeze(-1), mixed, base)

    def embed_codes(
        self,
        codes: Mapping[str, Tensor],
        soft_hi_weight: Mapping[str, Tensor] | None = None,
    ) -> Tensor:
        missing = {m.name for m in self.cfg.modalities} - set(codes)
        if missing:
            raise ValueError(f"FrameTokenizerV4.embed_codes: missing modalities {sorted(missing)}")
        ref = codes[self.cfg.modalities[0].name]
        b, n_frames = int(ref.shape[0]), int(ref.shape[1])
        device = ref.device
        out_parts: list[Tensor] = []
        for m in self.cfg.modalities:
            mod_codes = codes[m.name]
            if mod_codes.shape[:2] != (b, n_frames) or mod_codes.shape[2] != m.n_tok:
                raise ValueError(
                    f"{m.name}: expected (B={b}, F={n_frames}, {m.n_tok}); got {tuple(mod_codes.shape)}"
                )
            w_hi = None if soft_hi_weight is None else soft_hi_weight.get(m.name)
            code_part = self.code_vectors(m.name, mod_codes, w_hi)
            positions = torch.arange(m.n_tok, device=device)
            emb = (
                code_part
                + self.modality_embed.weight[self._mod_index[m.name]].view(1, 1, 1, -1)
                + self.pos_embed[m.name](positions).view(1, 1, m.n_tok, -1)
            )
            out_parts.append(emb)
        return torch.cat(out_parts, dim=2)

    def _strip_prefix(self, h: Tensor) -> Tensor:
        n_diag = self.cfg.tokens_per_frame
        n_pre = self.cfg.n_prefix_tokens
        n_reg = int(self.cfg.n_reg_tokens)
        if h.shape[2] == n_diag:
            return h
        if h.shape[2] == n_diag + n_pre:
            return h[:, :, n_pre:, :]
        if n_reg > 0 and h.shape[2] == n_diag + n_pre + n_reg:
            return h[:, :, n_pre : n_pre + n_diag, :]
        raise ValueError(
            f"Expected {n_diag}, {n_diag + n_pre}, or {n_diag + n_pre + n_reg} tokens, got {h.shape[2]}"
        )

    def _head_logits(self, name: str, h_slice: Tensor) -> Tensor:
        head = self.heads[name]
        if isinstance(head, FactorizedFSQHead):
            return head.all_log_probs(h_slice)
        return head(h_slice)

    def logits(self, h: Tensor) -> dict[str, Tensor]:
        hd = self._strip_prefix(h)
        return {
            m.name: self._head_logits(m.name, hd[:, :, s:e, :])
            for (s, e), m in zip(self.cfg.modality_token_slices(), self.cfg.modalities)
        }

    def masked_logits(self, h: Tensor, mask: Mapping[str, Tensor]) -> dict[str, Tensor]:
        hd = self._strip_prefix(h)
        return {
            m.name: self._head_logits(m.name, hd[:, :, s:e, :][mask[m.name]])
            for (s, e), m in zip(self.cfg.modality_token_slices(), self.cfg.modalities)
        }

    def logits_last(self, h: Tensor) -> dict[str, Tensor]:
        hd = self._strip_prefix(h)
        last = hd[:, -1]
        return {
            m.name: self._head_logits(m.name, last[:, s:e, :])
            for (s, e), m in zip(self.cfg.modality_token_slices(), self.cfg.modalities)
        }


class _QKNormMHA(nn.Module):
    """Multi-head self-attention with per-head RMSNorm QK-Norm and hoisted Dual-Clock RoPE."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        *,
        causal: bool,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if d_model % n_heads:
            raise ValueError(f"d_model {d_model} not divisible by n_heads {n_heads}")
        self.n_heads = int(n_heads)
        self.head_dim = d_model // n_heads
        self.causal = bool(causal)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim)
        self.k_norm = nn.RMSNorm(self.head_dim)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.attn_drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def _project_qkv(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        b, length, _d = x.shape
        qkv = self.qkv(x).reshape(b, length, 3, self.n_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q = self.q_norm(qkv[0])
        k = self.k_norm(qkv[1])
        v = qkv[2]
        return q, k, v

    def _output(self, attended: Tensor, shape: torch.Size) -> Tensor:
        return self.attn_drop(self.proj(attended.transpose(1, 2).reshape(shape)))

    def forward(
        self,
        x: Tensor,
        *,
        rope_cos_sin: tuple[Tensor, Tensor] | None = None,
        n_tok_repeat: int = 1,
        causal_override: bool | None = None,
    ) -> Tensor:
        if x.shape[1] == 1 and not torch.is_grad_enabled():
            d = self.qkv.in_features
            v = F.linear(x, self.qkv.weight[2 * d : 3 * d])
            return self.attn_drop(self.proj(v))
        q, k, v = self._project_qkv(x)
        if rope_cos_sin is not None:
            cos, sin = rope_cos_sin
            q, k = DualClockTemporalRoPE.apply_precomputed(q, k, cos, sin, n_tok_repeat=n_tok_repeat)
        use_causal = self.causal if causal_override is None else bool(causal_override)
        attended = SafeAttentionDispatch.attention(q, k, v, causal=use_causal)
        return self._output(attended, x.shape)


class SwiGLUFFN(nn.Module):
    """Bias-free SwiGLU feed-forward network: ``w2(silu(w1(x)) * w3(x))``."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w3 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        return self.w2(self.drop(F.silu(self.w1(x)) * self.w3(x)))


class ActuatorCrossAttentionV4(nn.Module):
    """Per-token cross-attention from diagnostic tokens to actuator channels with RMSNorm & QK-Norm."""

    def __init__(self, cfg: IGNITEv4Config) -> None:
        super().__init__()
        d = cfg.d_model
        self.n_act = int(cfg.actuator_dim)
        self.n_head = max(1, cfg.n_heads // 2)
        if d % self.n_head != 0:
            self.n_head = cfg.n_heads
        self.head_dim = d // self.n_head
        self.chan_val = nn.Linear(1, d)
        self.chan_id = nn.Parameter(torch.randn(self.n_act, d) * 0.02)
        self.q = nn.Linear(d, d, bias=False)
        self.kv = nn.Linear(d, 2 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.qn = nn.RMSNorm(d)
        self.kn = nn.RMSNorm(d)
        self.q_head_norm = nn.RMSNorm(self.head_dim)
        self.k_head_norm = nn.RMSNorm(self.head_dim)

    def forward(self, x: Tensor, actuators: Tensor) -> Tensor:
        b, n_frames, n_tok, d = x.shape
        channels = self.chan_val(actuators.unsqueeze(-1)) + self.chan_id.view(1, 1, self.n_act, d)
        channels = self.kn(channels)
        k, v = self.kv(channels).chunk(2, dim=-1)
        q = self.q(self.qn(x))
        nh = self.n_head
        hd = self.head_dim
        q = self.q_head_norm(q.reshape(b * n_frames, n_tok, nh, hd).transpose(1, 2))
        k = self.k_head_norm(k.reshape(b * n_frames, self.n_act, nh, hd).transpose(1, 2))
        v = v.reshape(b * n_frames, self.n_act, nh, hd).transpose(1, 2)
        attended = SafeAttentionDispatch.attention(q, k, v, causal=False)
        return self.o(attended.transpose(1, 2).reshape(b, n_frames, n_tok, d))


class FactorizedSTBlockV4(nn.Module):
    """RMSNorm -> Spatial QK-Norm Attn -> Causal Dual-Clock RoPE Temporal Attn -> SwiGLU FFN."""

    def __init__(self, cfg: IGNITEv4Config) -> None:
        super().__init__()
        d, h = cfg.d_model, cfg.n_heads
        self.sn = nn.RMSNorm(d)
        self.spatial = _QKNormMHA(d, h, causal=False, dropout=cfg.dropout)
        self.tn = nn.RMSNorm(d)
        self.temporal = _QKNormMHA(d, h, causal=True, dropout=cfg.dropout)
        self.fn = nn.RMSNorm(d)
        self.ffn = SwiGLUFFN(d, cfg.resolved_d_ff, dropout=cfg.dropout)

    def forward(
        self,
        x: Tensor,
        *,
        rope_cos_sin: tuple[Tensor, Tensor],
        temporal_causal: bool = True,
    ) -> Tensor:
        b, n_frames, n_tok, d = x.shape
        per_frame = x.reshape(b * n_frames, n_tok, d)
        per_frame = per_frame + self.spatial(self.sn(per_frame))
        x = per_frame.reshape(b, n_frames, n_tok, d)

        per_token = x.permute(0, 2, 1, 3).reshape(b * n_tok, n_frames, d)
        per_token = per_token + self.temporal(
            self.tn(per_token),
            rope_cos_sin=rope_cos_sin,
            n_tok_repeat=n_tok,
            causal_override=temporal_causal,
        )
        x = per_token.reshape(b, n_tok, n_frames, d).permute(0, 2, 1, 3)

        flat = x.reshape(b * n_frames * n_tok, d)
        flat = flat + self.ffn(self.fn(flat))
        return flat.reshape(b, n_frames, n_tok, d)

    def forward_keep_temporal_kv(
        self,
        x: Tensor,
        *,
        rope_cos_sin: tuple[Tensor, Tensor],
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Run block and return QK-normed, RoPE-rotated temporal keys and raw values for caching."""
        b, n_frames, n_tok, d = x.shape
        per_frame = x.reshape(b * n_frames, n_tok, d)
        per_frame = per_frame + self.spatial(self.sn(per_frame))
        x = per_frame.reshape(b, n_frames, n_tok, d)

        per_token = x.permute(0, 2, 1, 3).reshape(b * n_tok, n_frames, d)
        q, k, v = self.temporal._project_qkv(self.tn(per_token))
        cos, sin = rope_cos_sin
        q_rot, k_rot = DualClockTemporalRoPE.apply_precomputed(q, k, cos, sin, n_tok_repeat=n_tok)
        attended = SafeAttentionDispatch.attention(q_rot, k_rot, v, causal=True)
        per_token = per_token + self.temporal._output(attended, per_token.shape)
        x = per_token.reshape(b, n_tok, n_frames, d).permute(0, 2, 1, 3)

        flat = x.reshape(b * n_frames * n_tok, d)
        flat = flat + self.ffn(self.fn(flat))
        return flat.reshape(b, n_frames, n_tok, d), k_rot, v

    def forward_next_frame(
        self,
        x: Tensor,
        past_k: Tensor | None,
        past_v: Tensor | None,
        *,
        frame_offset: int,
        rope_cos_sin: tuple[Tensor, Tensor],
        cache_k_buf: Tensor | None = None,
        cache_v_buf: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Run one new frame ``(B, 1, N_total, d)`` attending to cached temporal KV and self."""
        b, _fr, n_tok, d = x.shape
        per_frame = x.reshape(b, n_tok, d)
        per_frame = per_frame + self.spatial(self.sn(per_frame))
        per_token = per_frame.reshape(b * n_tok, 1, d)

        q, k, v = self.temporal._project_qkv(self.tn(per_token))
        cos, sin = rope_cos_sin
        q_rot, k_rot = DualClockTemporalRoPE.apply_precomputed(q, k, cos, sin, n_tok_repeat=n_tok)

        if cache_k_buf is not None and cache_v_buf is not None:
            pos = int(frame_offset)
            cache_k_buf[:, :, pos : pos + 1] = k_rot
            cache_v_buf[:, :, pos : pos + 1] = v
            all_k = cache_k_buf[:, :, : pos + 1]
            all_v = cache_v_buf[:, :, : pos + 1]
        elif past_k is not None and past_v is not None and past_k.shape[-2] > 0:
            all_k = torch.cat([past_k, k_rot], dim=-2)
            all_v = torch.cat([past_v, v], dim=-2)
        else:
            all_k, all_v = k_rot, v

        if all_k.shape[-2] == 1 and not torch.is_grad_enabled():
            attended = all_v
        elif (
            not torch.is_grad_enabled()
            and int(q_rot.shape[0]) > SafeAttentionDispatch.MAX_FA4_BATCH
            and _attn.use_fa4(q_rot)
        ):
            bn = int(q_rot.shape[0])
            step_bn = SafeAttentionDispatch.MAX_FA4_BATCH
            parts = [
                _attn.attention(
                    q_rot[s : s + step_bn], all_k[s : s + step_bn], all_v[s : s + step_bn], causal=False
                )
                for s in range(0, bn, step_bn)
            ]
            attended = torch.cat(parts, dim=0)
        else:
            attended = SafeAttentionDispatch.attention(q_rot, all_k, all_v, causal=False)
        per_token = per_token + self.temporal._output(attended, per_token.shape)

        flat = per_token.reshape(b * n_tok, d)
        flat = flat + self.ffn(self.fn(flat))
        return flat.reshape(b, 1, n_tok, d), k_rot, v


class HistoryCacheV4:
    """Dynamically growing per-block temporal KV cache storing QK-normed, RoPE-rotated KV."""

    def __init__(
        self,
        keys: list[Tensor],
        values: list[Tensor],
        length: int,
        *,
        dt_s: float = DT_FRAME_S,
        tau_char_s: float = 0.050,
        device_id: int | Tensor = 0,
        act_null: Tensor | None = None,
    ) -> None:
        self.keys = keys
        self.values = values
        self.length = int(length)
        self.dt_s = float(dt_s)
        self.tau_char_s = float(tau_char_s)
        self.device_id = device_id
        self.act_null = act_null

    @property
    def capacity(self) -> int:
        if not self.keys:
            return 0
        return int(self.keys[0].shape[2])

    def ensure_capacity(self, needed: int) -> None:
        if not self.keys or needed <= self.capacity:
            return
        new_cap = max(int(needed), max(16, self.capacity * 2))
        n = self.length
        for idx in range(len(self.keys)):
            old_k = self.keys[idx]
            old_v = self.values[idx]
            new_k = old_k.new_empty(old_k.shape[0], old_k.shape[1], new_cap, old_k.shape[3])
            new_v = old_v.new_empty(old_v.shape[0], old_v.shape[1], new_cap, old_v.shape[3])
            if n > 0:
                new_k[:, :, :n] = old_k[:, :, :n]
                new_v[:, :, :n] = old_v[:, :, :n]
            self.keys[idx] = new_k
            self.values[idx] = new_v


class TerminationHeadV4(nn.Module):
    """1-query attention-pooled 7-class phase + competing-risk ``<EOS>`` survival hazard + TTD head.

    Reads ``out_norm(h_t)`` of shape ``(B, F, N_tok, d_model)`` and predicts per frame:
    - ``phase_logits``: ``(B, F, 7)`` (``PRE_BREAKDOWN .. EOS``)
    - ``hazard_logits``: ``(B, F, 3)`` (``0=alive, 1=normal_eos, 2=disrupt_eos``)
    - ``ttd_logits``: ``(B, F, 3)`` (binary disruption warning within 25/50/100 ms)
    """

    def __init__(
        self,
        d_model: int,
        *,
        hidden_dim: int = 256,
        n_phases: int = NUM_PHASES_V4,
        n_hazard_classes: int = NUM_HAZARD_CLASSES_V4,
        n_ttd_horizons: int = len(TTD_HORIZONS_FRAMES_V4),
    ) -> None:
        super().__init__()
        self.n_phases = int(n_phases)
        self.n_hazard_classes = int(n_hazard_classes)
        self.n_ttd_horizons = int(n_ttd_horizons)
        self.pool_q = nn.Linear(d_model, 1, bias=False)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, int(hidden_dim)),
            nn.SiLU(),
        )
        self.phase_head = nn.Linear(int(hidden_dim), self.n_phases)
        self.hazard_head = nn.Linear(int(hidden_dim), self.n_hazard_classes)
        self.ttd_head = nn.Linear(int(hidden_dim), self.n_ttd_horizons)

    def forward(self, h_diag: Tensor) -> dict[str, Tensor]:
        """Pool ``h_diag`` ``(B, F, N_tok, d)`` -> dict of ``phase_logits, hazard_logits, ttd_logits``."""
        scores = self.pool_q(h_diag)  # (B, F, N_tok, 1)
        weights = F.softmax(scores.float(), dim=2).to(dtype=h_diag.dtype)
        pooled = (weights * h_diag).sum(dim=2)  # (B, F, d)
        feat = self.mlp(pooled)
        return {
            "phase_logits": self.phase_head(feat),
            "hazard_logits": self.hazard_head(feat),
            "ttd_logits": self.ttd_head(feat),
        }

    def compute_loss(
        self,
        preds: Mapping[str, Tensor],
        *,
        phase_id: Tensor | None = None,
        hazard_target: Tensor | None = None,
        hazard_mask: Tensor | None = None,
        ttd_targets: Tensor | None = None,
        live: Tensor | None = None,
        eos_class_weight: float = 4.0,
        lambda_phase: float = 1.0,
        lambda_hazard: float = 1.0,
        lambda_ttd: float = 0.5,
    ) -> Tensor:
        """Branchless, zero-sync right-censored competing-risk termination loss."""
        phase_lg = preds["phase_logits"].float()
        haz_lg = preds["hazard_logits"].float()
        ttd_lg = preds["ttd_logits"].float()

        # Touch all heads with 0.0 so DDP static_graph never flags unused parameters
        total = 0.0 * (phase_lg.sum() + haz_lg.sum() + ttd_lg.sum())
        live_f = (
            torch.ones(phase_lg.shape[:2], device=phase_lg.device, dtype=torch.float32)
            if live is None
            else live.to(device=phase_lg.device, dtype=torch.float32)
        )

        if phase_id is not None:
            pid = phase_id.to(device=phase_lg.device, dtype=torch.long)
            p_valid = (pid >= 0) & (pid < self.n_phases)
            p_safe = torch.where(p_valid, pid, torch.zeros_like(pid))
            p_w = live_f * p_valid.float()
            p_ce = F.cross_entropy(
                phase_lg.reshape(-1, self.n_phases), p_safe.reshape(-1), reduction="none"
            ).reshape(pid.shape)
            p_denom = p_w.sum()
            p_loss = (p_ce * p_w).sum() / p_denom.clamp_min(1.0)
            total = total + float(lambda_phase) * (p_denom > 0).float() * p_loss

        if hazard_target is not None:
            ht = hazard_target.to(device=haz_lg.device, dtype=torch.long)
            h_valid = (ht >= 0) & (ht < self.n_hazard_classes)
            h_safe = torch.where(h_valid, ht, torch.zeros_like(ht))
            h_w = live_f * h_valid.float()
            if hazard_mask is not None:
                h_w = h_w * hazard_mask.to(device=haz_lg.device, dtype=torch.float32)
            cls_w = torch.tensor(
                [1.0] + [float(eos_class_weight)] * (self.n_hazard_classes - 1),
                device=haz_lg.device,
                dtype=torch.float32,
            )
            h_ce = F.cross_entropy(
                haz_lg.reshape(-1, self.n_hazard_classes),
                h_safe.reshape(-1),
                weight=cls_w,
                reduction="none",
            ).reshape(ht.shape)
            h_denom = h_w.sum()
            h_loss = (h_ce * h_w).sum() / h_denom.clamp_min(1.0)
            total = total + float(lambda_hazard) * (h_denom > 0).float() * h_loss

        if ttd_targets is not None:
            tt = ttd_targets.to(device=ttd_lg.device, dtype=torch.float32)
            t_valid = (tt >= 0.0) & (tt <= 1.0)
            t_safe = torch.where(t_valid, tt, torch.zeros_like(tt))
            t_w = live_f.unsqueeze(-1) * t_valid.float()
            t_bce = F.binary_cross_entropy_with_logits(ttd_lg, t_safe, reduction="none")
            t_denom = t_w.sum()
            t_loss = (t_bce * t_w).sum() / t_denom.clamp_min(1.0)
            total = total + float(lambda_ttd) * (t_denom > 0).float() * t_loss

        return total

    @staticmethod
    def should_stop_eos(
        hazard_probs_hist: Tensor,
        *,
        tau_eos: float = 0.50,
        hysteresis_frames: int = 2,
        ip_abs_hist: Tensor | None = None,
        phase_probs_hist: Tensor | None = None,
        ip_zero_threshold: float = 20e3,
        buf_frames: int = 6,
    ) -> Tensor:
        """Dual-gate hysteresis stopping check for autonomous rollout.

        Parameters
        ----------
        hazard_probs_hist : FloatTensor ``(B, T, 3)``
            Softmax probabilities ``[p_alive, p_normal_eos, p_disrupt_eos]`` over generated frames.
        Returns
        -------
        stop : BoolTensor ``(B,)``
            True for trajectories that should halt at the latest frame.
        """
        p_eos = 1.0 - hazard_probs_hist[:, :, 0]  # (B, T)
        t_len = int(p_eos.shape[1])
        hyst = max(1, int(hysteresis_frames))
        if t_len >= hyst:
            primary = (p_eos[:, -hyst:] >= float(tau_eos)).all(dim=1)
        else:
            primary = torch.zeros(p_eos.shape[0], dtype=torch.bool, device=p_eos.device)

        if ip_abs_hist is not None and phase_probs_hist is not None and t_len >= int(buf_frames):
            low_ip = (ip_abs_hist[:, -int(buf_frames) :] < float(ip_zero_threshold)).all(dim=1)
            post_or_eos = phase_probs_hist[:, -1, 5:].sum(dim=-1) >= 0.50
            backstop = low_ip & post_or_eos
            return primary | backstop
        return primary


# ---------------------------------------------------------------------------
# Zero-Sync CPU Masking (V4MaskConfig, V4MaskedBatch, sample_v4_training_masks)
# ---------------------------------------------------------------------------


@dataclass
class V4MaskConfig:
    """Probabilities and per-modality label smoothing for FAIR-MAST v4 training."""

    p_k0_zero: float = 0.15
    p_k0_one: float = 0.25
    k0_hist_min: int = 4
    k0_hist_max: int = 60
    p_mod_subset_drop: float = 0.30
    p_act_subset_mask: float = 0.30
    act_drop_p: float = 0.10
    p_group5_inverse: float = 0.10
    p_full_target_mask: float = 0.0
    dirichlet_alpha: float = 0.0
    p_consec_block_mask: float = 0.0
    consec_block_horizons: tuple[int, ...] = (1, 5, 10, 20)
    label_smoothing: float = 0.0
    per_mod_label_smoothing: dict[str, float] = field(
        default_factory=lambda: dict(DEFAULT_V4_LABEL_SMOOTHING)
    )

    def smoothing_for(self, mod_name: str) -> float:
        if mod_name in self.per_mod_label_smoothing:
            return float(self.per_mod_label_smoothing[mod_name])
        return float(self.label_smoothing)


@dataclass
class V4MaskedBatch:
    """Outputs of CPU-side :func:`sample_v4_training_masks`."""

    masked_codes: dict[str, Tensor]
    masked_soft_hi_weight: dict[str, Tensor]
    target_mask: dict[str, Tensor]
    actuators: Tensor
    act_null: Tensor
    k0_per_sample: Tensor
    regime: list[str]


def sample_v4_training_masks(
    codes: Mapping[str, Tensor],
    actuators: Tensor,
    cfg: IGNITEv4Config,
    *,
    soft_hi_weight: Mapping[str, Tensor] | None = None,
    mask_cfg: V4MaskConfig | None = None,
    generator: torch.Generator | None = None,
    ratio_override: float | None = None,
    history_frames_override: int | None = None,
) -> V4MaskedBatch:
    """Sample benchmark-matched training masks purely on CPU (or input device) with zero CUDA stalls.

    Designed to be called inside :class:`V4TrainingCollator` on CPU worker processes so the GPU
    training loop never executes ``.item()`` or ``bool(tensor.any())`` on CUDA tensors.
    """
    mcfg = mask_cfg or V4MaskConfig()
    ref = codes[cfg.modalities[0].name]
    b, n_frames = int(ref.shape[0]), int(ref.shape[1])
    device = ref.device
    mod_names = [m.name for m in cfg.modalities]
    mod_set = set(mod_names)

    acts_out = actuators.clone()
    act_null = torch.zeros(b, dtype=torch.bool, device=device)
    k0_vec = torch.zeros(b, dtype=torch.long, device=device)
    regime: list[str] = ["fixed"] * b

    if ratio_override is not None:
        h_fr = int(max(0, min(int(history_frames_override or 0), n_frames)))
        k0_vec.fill_(h_fr)
        r = float(min(1.0, max(1e-3, ratio_override)))
        masked_codes: dict[str, Tensor] = {}
        masked_soft: dict[str, Tensor] = {}
        target_mask: dict[str, Tensor] = {}
        frame_idx = torch.arange(n_frames, device=device).view(1, n_frames, 1)
        in_hist = frame_idx < h_fr
        for m in cfg.modalities:
            c = codes[m.name].long()
            if r >= 1.0:
                mm = ~in_hist.expand_as(c)
            else:
                draw = torch.rand(c.shape, generator=generator, device=device)
                mm = (draw < r) & (~in_hist)
            no_tgt = (~mm.any(dim=-1, keepdim=True)) & (~in_hist)
            mm = torch.cat([mm[:, :, :1] | no_tgt, mm[:, :, 1:]], dim=-1) if m.n_tok > 1 else (mm | no_tgt)
            masked_codes[m.name] = torch.where(mm, torch.full_like(c, m.mask_id), c)
            target_mask[m.name] = mm
            if m.ordered_soft and soft_hi_weight is not None and m.name in soft_hi_weight:
                w = soft_hi_weight[m.name]
                masked_soft[m.name] = torch.where(mm, torch.zeros_like(w), w)
        return V4MaskedBatch(
            masked_codes=masked_codes,
            masked_soft_hi_weight=masked_soft,
            target_mask=target_mask,
            actuators=acts_out,
            act_null=act_null,
            k0_per_sample=k0_vec,
            regime=regime,
        )

    d_act = acts_out.shape[-1] // 2

    # Always sample scalar control draws on CPU so there is NEVER a CUDA sync
    cpu_gen = generator if (generator is not None and generator.device.type == "cpu") else None
    u_regime = torch.rand(b, generator=cpu_gen).tolist()
    u_g5 = torch.rand(b, generator=cpu_gen).tolist()
    u_mod_drop = torch.rand(b, generator=cpu_gen).tolist()
    u_act_sub = torch.rand(b, generator=cpu_gen).tolist()
    u_act_null = torch.rand(b, generator=cpu_gen)
    act_null = (u_act_null < float(mcfg.act_drop_p)).to(device=device)
    act_null_list = (u_act_null < float(mcfg.act_drop_p)).tolist()

    u_cos = torch.rand((b, n_frames), generator=generator, device=device)
    cos_ratio = torch.cos(0.5 * math.pi * (1.0 - u_cos)).clamp(1e-3, 1.0)
    u_full = torch.rand((b, n_frames), generator=generator, device=device)
    frame_ratio = torch.where(u_full < 0.20, torch.ones_like(cos_ratio), cos_ratio)
    u_full_tgt = torch.rand(b, generator=cpu_gen).tolist()
    u_consec = torch.rand(b, generator=cpu_gen).tolist()

    input_hide: dict[str, Tensor] = {
        m.name: torch.zeros((b, n_frames, m.n_tok), dtype=torch.bool, device=device)
        for m in cfg.modalities
    }
    target_mask = {
        m.name: torch.zeros((b, n_frames, m.n_tok), dtype=torch.bool, device=device)
        for m in cfg.modalities
    }

    hist_lo = min(int(mcfg.k0_hist_min), max(1, n_frames - 1))
    hist_hi = min(int(mcfg.k0_hist_max), max(hist_lo, n_frames - 1))

    def _rand_int(low: int, high_excl: int) -> int:
        if high_excl <= low:
            return low
        return int(torch.randint(low, high_excl, (1,), generator=cpu_gen).item())

    def _mask_act_channels(sample_i: int, keep_channels: Iterable[int], f_start: int = 0) -> None:
        keep_set = {int(c) for c in keep_channels if 0 <= int(c) < d_act}
        if not keep_set:
            acts_out[sample_i, f_start:, :] = 0.0
            return
        drop_idx = [c for c in range(d_act) if c not in keep_set]
        if drop_idx:
            idx_t = torch.tensor(drop_idx, device=device, dtype=torch.long)
            acts_out[sample_i, f_start:, idx_t] = 0.0
            acts_out[sample_i, f_start:, idx_t + d_act] = 0.0

    def _zero_act_channels(sample_i: int, zero_channels: Iterable[int], f_start: int = 0) -> None:
        z_list = sorted({int(c) for c in zero_channels if 0 <= int(c) < d_act})
        if z_list:
            idx_t = torch.tensor(z_list, device=device, dtype=torch.long)
            acts_out[sample_i, f_start:, idx_t] = 0.0
            acts_out[sample_i, f_start:, idx_t + d_act] = 0.0

    def _ensure_one_masked(mm: Tensor) -> Tensor:
        no_t = ~mm.any(dim=-1, keepdim=True)
        if mm.shape[-1] == 1:
            return mm | no_t
        return torch.cat([mm[:, :1] | no_t, mm[:, 1:]], dim=-1)

    for bi in range(b):
        is_g5 = (
            u_g5[bi] < float(mcfg.p_group5_inverse)
            and n_frames >= 2
            and "actuators_out" in mod_set
        )
        if is_g5:
            regime[bi] = "group5_inv"
            variant = _rand_int(0, 3)
            if variant == 0:
                k0 = 1
                obs_future = [m for m in ("magnetics_slow", "efit_shape_psi") if m in mod_set] or [mod_names[0]]
                _zero_act_channels(bi, GROUP5_PF_INDICES, f_start=k0)
            elif variant == 1:
                k0 = min(max(1, _rand_int(min(10, n_frames - 1), min(31, n_frames))), n_frames - 1)
                obs_future = [m for m in ("thomson_ne",) if m in mod_set] or [mod_names[0]]
                _zero_act_channels(bi, set(GROUP5_GAS_LEAK_INDICES) | set(GROUP5_VALVE_INDICES), f_start=k0)
            else:
                k0 = 1
                obs_future = [m for m in ("dalpha",) if m in mod_set] or [mod_names[0]]
                _zero_act_channels(bi, set(GROUP5_GAS_LEAK_INDICES) | set(GROUP5_VALVE_INDICES), f_start=k0)
            k0_vec[bi] = k0
            obs_set = set(obs_future)
            p_ftm = float(mcfg.p_full_target_mask)
            for m in cfg.modalities:
                if m.name == "actuators_out":
                    if p_ftm > 0.0:
                        if u_full_tgt[bi] < p_ftm:
                            mm = torch.ones((n_frames - k0, m.n_tok), dtype=torch.bool, device=device)
                        else:
                            # Shared token mask across all future frames -> zero temporal copying leakage!
                            draw_shared = torch.rand((1, m.n_tok), generator=generator, device=device)
                            r_shared = frame_ratio[bi, k0 : k0 + 1].unsqueeze(-1)
                            mm_one = _ensure_one_masked(draw_shared < r_shared)
                            mm = mm_one.expand(n_frames - k0, m.n_tok)
                    else:
                        draw = torch.rand((n_frames - k0, m.n_tok), generator=generator, device=device)
                        mm = _ensure_one_masked(draw < frame_ratio[bi, k0:].unsqueeze(-1))
                    input_hide[m.name][bi, k0:] = mm
                    target_mask[m.name][bi, k0:] = mm
                elif m.name in obs_set:
                    pass
                else:
                    input_hide[m.name][bi, k0:] = True
            continue

        rv = u_regime[bi]
        if rv < float(mcfg.p_k0_zero) or n_frames == 1:
            k0 = 0
            regime[bi] = "k0_0"
        elif rv < float(mcfg.p_k0_zero) + float(mcfg.p_k0_one):
            k0 = 1
            regime[bi] = "k0_1"
        else:
            k0 = _rand_int(hist_lo, hist_hi + 1)
            regime[bi] = "k0_hist"
        k0_vec[bi] = k0

        if u_act_sub[bi] < float(mcfg.p_act_subset_mask) and not act_null_list[bi]:
            if k0 == 0:
                _mask_act_channels(bi, TOKAMARK_ACTUATOR_INDICES["G1"])
            else:
                pick = _rand_int(0, 3)
                key = ("G1", "G2", "G3_G4")[pick]
                _mask_act_channels(bi, TOKAMARK_ACTUATOR_INDICES[key])

        if k0 == 0:
            dir_alpha = float(mcfg.dirichlet_alpha)
            if dir_alpha > 0.0 and len(mod_names) > 1:
                # 4M-style sparse Dirichlet modality subset selection (CPU-only, zero CUDA sync)
                if "magnetics_slow" in mod_set and _rand_int(0, 4) == 0:
                    visible_mods = {"magnetics_slow"}
                else:
                    # Sample Gamma(alpha, 1) weights on CPU to form Dirichlet(alpha)
                    u_dir = torch.rand(len(mod_names), generator=cpu_gen).clamp_(1e-6, 1.0)
                    # Sparse power-law draw matching Dir(alpha) sparsity without CUDA sync
                    w_dir = u_dir.pow(1.0 / max(dir_alpha, 1e-3))
                    w_dir = w_dir / w_dir.sum().clamp_min(1e-12)
                    order = torch.argsort(w_dir, descending=True).tolist()
                    # Keep modalities covering 80% of Dirichlet mass (strictly 1 <= n_vis < M)
                    cum = 0.0
                    vis_list: list[str] = []
                    for idx_m in order:
                        vis_list.append(mod_names[idx_m])
                        cum += float(w_dir[idx_m].item())
                        if cum >= 0.80 or len(vis_list) >= len(mod_names) - 1:
                            break
                    visible_mods = set(vis_list)
            elif "magnetics_slow" in mod_set and _rand_int(0, 2) == 0:
                visible_mods = {"magnetics_slow"}
            else:
                n_vis = _rand_int(1, max(2, len(mod_names)))
                perm = torch.randperm(len(mod_names), generator=cpu_gen).tolist()
                visible_mods = {mod_names[idx] for idx in perm[:n_vis]}

            p_ftm = float(mcfg.p_full_target_mask)
            for m in cfg.modalities:
                if m.name in visible_mods:
                    continue
                if p_ftm > 0.0:
                    if u_full_tgt[bi] < p_ftm:
                        mm = torch.ones((n_frames, m.n_tok), dtype=torch.bool, device=device)
                    else:
                        # Shared token mask across all frames -> zero temporal copying leakage!
                        draw_shared = torch.rand((1, m.n_tok), generator=generator, device=device)
                        r_shared = frame_ratio[bi, :1].unsqueeze(-1)
                        mm_one = _ensure_one_masked(draw_shared < r_shared)
                        mm = mm_one.expand(n_frames, m.n_tok)
                else:
                    draw = torch.rand((n_frames, m.n_tok), generator=generator, device=device)
                    mm = _ensure_one_masked(draw < frame_ratio[bi].unsqueeze(-1))
                input_hide[m.name][bi] = mm
                target_mask[m.name][bi] = mm
            continue

        # Consecutive-block full masking for multi-step forecasting alignment (H in {1, 5, 10, 20})
        if float(mcfg.p_consec_block_mask) > 0.0 and k0 < n_frames and u_consec[bi] < float(mcfg.p_consec_block_mask):
            horizons = mcfg.consec_block_horizons or (1, 5, 10, 20)
            h_blk = int(horizons[_rand_int(0, len(horizons))])
            h_end = min(n_frames, k0 + max(1, h_blk))
            frame_ratio[bi, k0:h_end] = 1.0

        dropped_seed_mods: set[str] = set()
        if u_mod_drop[bi] < float(mcfg.p_mod_subset_drop):
            valid_subsets = [
                tuple(x for x in sub if x in mod_set)
                for sub in TOKAMARK_INPUT_SUBSETS
                if any(x in mod_set for x in sub)
            ]
            if valid_subsets and _rand_int(0, 4) < 3:
                keep_sub = set(valid_subsets[_rand_int(0, len(valid_subsets))])
            else:
                n_keep = _rand_int(1, max(2, len(mod_names)))
                perm = torch.randperm(len(mod_names), generator=cpu_gen).tolist()
                keep_sub = {mod_names[idx] for idx in perm[:n_keep]}
            dropped_seed_mods = mod_set - keep_sub

        for m in cfg.modalities:
            if m.name in dropped_seed_mods:
                input_hide[m.name][bi, :k0] = True
            if k0 < n_frames:
                draw = torch.rand((n_frames - k0, m.n_tok), generator=generator, device=device)
                mm = _ensure_one_masked(draw < frame_ratio[bi, k0:].unsqueeze(-1))
                input_hide[m.name][bi, k0:] = mm
                target_mask[m.name][bi, k0:] = mm

    masked_codes_out: dict[str, Tensor] = {}
    masked_soft_out: dict[str, Tensor] = {}
    for m in cfg.modalities:
        c = codes[m.name].long()
        hide = input_hide[m.name] | target_mask[m.name]
        masked_codes_out[m.name] = torch.where(hide, torch.full_like(c, m.mask_id), c)
        if m.ordered_soft and soft_hi_weight is not None and m.name in soft_hi_weight:
            w = soft_hi_weight[m.name]
            masked_soft_out[m.name] = torch.where(hide, torch.zeros_like(w), w)

    return V4MaskedBatch(
        masked_codes=masked_codes_out,
        masked_soft_hi_weight=masked_soft_out,
        target_mask=target_mask,
        actuators=acts_out,
        act_null=act_null,
        k0_per_sample=k0_vec,
        regime=regime,
    )


# ---------------------------------------------------------------------------
# IGNITEv4Model
# ---------------------------------------------------------------------------


class IGNITEv4Model(nn.Module):
    """IGNITE FAIR-MAST v4 1B-scale + Multi-Device Ready factorized ST-Transformer world model."""

    def __init__(self, cfg: IGNITEv4Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok = FrameTokenizerV4(cfg)
        self.device_embed = nn.Embedding(cfg.n_devices, cfg.d_model)
        self.mode_embed = nn.Embedding(2, cfg.d_model) if cfg.use_mode_embed else None
        self.reg_tokens = (
            nn.Parameter(torch.empty(1, 1, int(cfg.n_reg_tokens), cfg.d_model))
            if int(cfg.n_reg_tokens) > 0
            else None
        )
        self.act_embed = nn.Linear(cfg.actuator_dim, cfg.d_model)
        self.act_cross = ActuatorCrossAttentionV4(cfg) if cfg.act_cross_attn else None
        self.rope = DualClockTemporalRoPE(
            head_dim=cfg.d_model // cfg.n_heads,
            n_heads=cfg.n_heads,
            base=cfg.rope_base,
            dt_s=cfg.dt_s,
            t_ref_s=cfg.rope_t_ref_s,
            tau_char_s=cfg.tau_char_s,
        )
        self.blocks = nn.ModuleList([FactorizedSTBlockV4(cfg) for _ in range(cfg.depth)])
        self.out_norm = nn.RMSNorm(cfg.d_model)
        self.term_head = (
            TerminationHeadV4(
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
        """1B-stable initialization: N(0, 0.02) embeds/linears, 1/sqrt(3L) residual out-proj."""
        std = 0.02
        resid_std = std / math.sqrt(3.0 * max(1, int(self.cfg.depth)))

        for mod in self.modules():
            if isinstance(mod, nn.Embedding):
                nn.init.normal_(mod.weight, mean=0.0, std=std)
            elif isinstance(mod, nn.Linear):
                nn.init.normal_(mod.weight, mean=0.0, std=std)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)
            elif isinstance(mod, nn.RMSNorm):
                if mod.weight is not None:
                    nn.init.ones_(mod.weight)

        # Depth-scaled residual output projections (3 residual branches per block)
        for block in self.blocks:
            nn.init.normal_(block.spatial.proj.weight, mean=0.0, std=resid_std)
            nn.init.normal_(block.temporal.proj.weight, mean=0.0, std=resid_std)
            nn.init.normal_(block.ffn.w2.weight, mean=0.0, std=resid_std)

        # Actuator cross-attention output projection starts at exact zero (no-op at init)
        if self.act_cross is not None:
            nn.init.zeros_(self.act_cross.o.weight)
            nn.init.normal_(self.act_cross.chan_id, mean=0.0, std=std)
        if self.reg_tokens is not None:
            nn.init.normal_(self.reg_tokens, mean=0.0, std=std)

    def _resolve_device_ids(
        self, batch_size: int, device: torch.device, device_id: int | str | Tensor | None
    ) -> Tensor:
        if device_id is None:
            idx = int(self.cfg.default_device_id)
            return torch.full((batch_size,), idx, dtype=torch.long, device=device)
        if isinstance(device_id, str):
            key = device_id.strip().lower()
            if key not in DEVICE_ID_MAP:
                raise ValueError(f"Unknown device_id {device_id!r}; expected {sorted(DEVICE_ID_MAP)}")
            return torch.full((batch_size,), DEVICE_ID_MAP[key], dtype=torch.long, device=device)
        if isinstance(device_id, int):
            return torch.full((batch_size,), int(device_id), dtype=torch.long, device=device)
        t = device_id.to(device=device, dtype=torch.long)
        if t.ndim == 0:
            return t.expand(batch_size)
        return t

    def _resolve_mode_ids(
        self,
        batch_size: int,
        device: torch.device,
        mode_id: int | Tensor | None,
        *,
        temporal_causal: bool = True,
    ) -> Tensor:
        if mode_id is None:
            idx = 0 if temporal_causal else 1
            return torch.full((batch_size,), idx, dtype=torch.long, device=device)
        if isinstance(mode_id, int):
            return torch.full((batch_size,), int(mode_id), dtype=torch.long, device=device)
        t = mode_id.to(device=device, dtype=torch.long)
        if t.ndim == 0:
            return t.expand(batch_size)
        return t

    def _embed_with_actuators_and_device(
        self,
        codes: Mapping[str, Tensor],
        actuators: Tensor,
        *,
        act_null: Tensor | None = None,
        soft_hi_weight: Mapping[str, Tensor] | None = None,
        device_id: int | str | Tensor | None = None,
        mode_id: int | Tensor | None = None,
        temporal_causal: bool = True,
    ) -> Tensor:
        x_diag = self.tok.embed_codes(codes, soft_hi_weight=soft_hi_weight)
        b, n_frames, _n_tok, _d = x_diag.shape
        if actuators.shape != (b, n_frames, self.cfg.actuator_dim):
            raise ValueError(
                f"actuators expected {(b, n_frames, self.cfg.actuator_dim)}; got {tuple(actuators.shape)}"
            )
        act_in = actuators.to(device=x_diag.device, dtype=x_diag.dtype)
        conditioning = self.act_embed(act_in).unsqueeze(2)
        if self.act_cross is not None:
            conditioning = conditioning + self.act_cross(x_diag, act_in)
        if act_null is not None:
            keep = (~act_null.to(device=x_diag.device, dtype=torch.bool)).to(x_diag.dtype).view(b, 1, 1, 1)
            conditioning = conditioning * keep
        x_diag = x_diag + conditioning

        dev_ids = self._resolve_device_ids(b, x_diag.device, device_id)
        prefix_vec = self.device_embed(dev_ids).to(dtype=x_diag.dtype)
        if self.mode_embed is not None:
            m_ids = self._resolve_mode_ids(b, x_diag.device, mode_id, temporal_causal=temporal_causal)
            prefix_vec = prefix_vec + self.mode_embed(m_ids).to(dtype=x_diag.dtype)
        dev_tok = prefix_vec.view(b, 1, 1, -1).expand(b, n_frames, 1, -1)
        if self.reg_tokens is not None:
            reg_tok = self.reg_tokens.to(device=x_diag.device, dtype=x_diag.dtype).expand(b, n_frames, -1, -1)
            return torch.cat([dev_tok, x_diag, reg_tok], dim=2)  # (B, F, 1 + N_tok + K_reg, d)
        return torch.cat([dev_tok, x_diag], dim=2)  # (B, F, 1 + N_tok, d)

    def _run_block(
        self,
        block_idx: int,
        block: FactorizedSTBlockV4,
        x: Tensor,
        rope_cos_sin: tuple[Tensor, Tensor],
        *,
        temporal_causal: bool = True,
    ) -> Tensor:
        mode = self.cfg.grad_ckpt_mode
        recompute = (
            self.training
            and x.requires_grad
            and (mode == "full" or (mode == "selective" and (block_idx % 2 == 1)))
        )
        if not recompute:
            return block(x, rope_cos_sin=rope_cos_sin, temporal_causal=temporal_causal)

        cos, sin = rope_cos_sin

        def _fn(inp: Tensor) -> Tensor:
            return block(inp, rope_cos_sin=(cos, sin), temporal_causal=temporal_causal)

        return torch.utils.checkpoint.checkpoint(
            _fn,
            x,
            use_reentrant=False,
            determinism_check="none",
            preserve_rng_state=float(self.cfg.dropout) > 0.0,
        )

    def encode_embeddings(
        self,
        x_diag: Tensor,
        actuators: Tensor,
        *,
        act_null: Tensor | None = None,
        device_id: int | str | Tensor | None = None,
        frame_offset: int = 0,
        dt_s: float | None = None,
        tau_char_s: float | Tensor | None = None,
        t_sec: Tensor | None = None,
        temporal_causal: bool = True,
        mode_id: int | Tensor | None = None,
    ) -> Tensor:
        """Encode pre-assembled diagnostic embeddings ``(B, F, N_tok, d)`` + actuators -> ``(B, F, 1+N_tok, d)``."""
        b, n_frames = int(x_diag.shape[0]), int(x_diag.shape[1])
        act_in = actuators.to(device=x_diag.device, dtype=x_diag.dtype)
        conditioning = self.act_embed(act_in).unsqueeze(2)
        if self.act_cross is not None:
            conditioning = conditioning + self.act_cross(x_diag, act_in)
        if act_null is not None:
            keep = (~act_null.to(device=x_diag.device, dtype=torch.bool)).to(x_diag.dtype).view(b, 1, 1, 1)
            conditioning = conditioning * keep
        x_diag = x_diag + conditioning
        dev_ids = self._resolve_device_ids(b, x_diag.device, device_id)
        prefix_vec = self.device_embed(dev_ids).to(dtype=x_diag.dtype)
        if self.mode_embed is not None:
            m_ids = self._resolve_mode_ids(b, x_diag.device, mode_id, temporal_causal=temporal_causal)
            prefix_vec = prefix_vec + self.mode_embed(m_ids).to(dtype=x_diag.dtype)
        dev_tok = prefix_vec.view(b, 1, 1, -1).expand(b, n_frames, 1, -1)
        if self.reg_tokens is not None:
            reg_tok = self.reg_tokens.to(device=x_diag.device, dtype=x_diag.dtype).expand(b, n_frames, -1, -1)
            x = torch.cat([dev_tok, x_diag, reg_tok], dim=2)
        else:
            x = torch.cat([dev_tok, x_diag], dim=2)
        rope_cos_sin = self.rope.precompute_cos_sin(
            n_frames,
            device=x.device,
            frame_offset=frame_offset,
            dt_s=dt_s,
            tau_char_s=tau_char_s,
            t_sec=t_sec,
        )
        for idx, block in enumerate(self.blocks):
            x = self._run_block(idx, block, x, rope_cos_sin, temporal_causal=temporal_causal)
        return self.out_norm(x)

    def slice_modalities(self, active_modalities: Sequence[str]) -> IGNITEv4Model:
        """Return a weight-copied :class:`IGNITEv4Model` restricted to ``active_modalities``."""
        wanted = set(active_modalities)
        kept_specs = tuple(m for m in self.cfg.modalities if m.name in wanted)
        if not kept_specs:
            raise ValueError(f"slice_modalities: none of {list(active_modalities)} found in model")
        from dataclasses import replace as _dc_replace
        sub_cfg = _dc_replace(self.cfg, modalities=kept_specs)
        sub = IGNITEv4Model(sub_cfg).to(device=self.device_embed.weight.device, dtype=self.device_embed.weight.dtype)
        with torch.no_grad():
            sub.blocks.load_state_dict(self.blocks.state_dict())
            sub.act_embed.load_state_dict(self.act_embed.state_dict())
            if sub.act_cross is not None and self.act_cross is not None:
                sub.act_cross.load_state_dict(self.act_cross.state_dict())
            sub.out_norm.load_state_dict(self.out_norm.state_dict())
            sub.device_embed.load_state_dict(self.device_embed.state_dict())
            if sub.mode_embed is not None and self.mode_embed is not None:
                sub.mode_embed.load_state_dict(self.mode_embed.state_dict())
            if sub.reg_tokens is not None and self.reg_tokens is not None:
                sub.reg_tokens.copy_(self.reg_tokens)
            if sub.term_head is not None and self.term_head is not None:
                sub.term_head.load_state_dict(self.term_head.state_dict())
            old_idx = {m.name: i for i, m in enumerate(self.cfg.modalities)}
            for new_i, spec in enumerate(kept_specs):
                oi = old_idx[spec.name]
                sub.tok.modality_embed.weight[new_i].copy_(self.tok.modality_embed.weight[oi])
                sub.tok.code_embed[spec.name].load_state_dict(self.tok.code_embed[spec.name].state_dict())
                sub.tok.pos_embed[spec.name].load_state_dict(self.tok.pos_embed[spec.name].state_dict())
                sub.tok.heads[spec.name].load_state_dict(self.tok.heads[spec.name].state_dict())
        return sub

    def encode(
        self,
        codes: Mapping[str, Tensor],
        actuators: Tensor,
        *,
        act_null: Tensor | None = None,
        soft_hi_weight: Mapping[str, Tensor] | None = None,
        device_id: int | str | Tensor | None = None,
        frame_offset: int = 0,
        dt_s: float | None = None,
        tau_char_s: float | Tensor | None = None,
        t_sec: Tensor | None = None,
        temporal_causal: bool = True,
        mode_id: int | Tensor | None = None,
    ) -> Tensor:
        """Encode codes + actuators + device token into ``(B, F, 1 + N_tok, d_model)``."""
        x = self._embed_with_actuators_and_device(
            codes,
            actuators,
            act_null=act_null,
            soft_hi_weight=soft_hi_weight,
            device_id=device_id,
            mode_id=mode_id,
            temporal_causal=temporal_causal,
        )
        n_frames = int(x.shape[1])
        # Hoisted Dual-Clock RoPE: computed ONCE per forward!
        rope_cos_sin = self.rope.precompute_cos_sin(
            n_frames,
            device=x.device,
            frame_offset=frame_offset,
            dt_s=dt_s,
            tau_char_s=tau_char_s,
            t_sec=t_sec,
        )
        for idx, block in enumerate(self.blocks):
            x = self._run_block(idx, block, x, rope_cos_sin, temporal_causal=temporal_causal)
        return self.out_norm(x)

    def predict_termination(self, hidden: Tensor) -> dict[str, Tensor] | None:
        """Run :class:`TerminationHeadV4` on diagnostic hidden states ``h[:, :, 1:, :]``."""
        if self.term_head is None:
            return None
        h_diag = self.tok._strip_prefix(hidden)
        return self.term_head(h_diag)

    def forward(
        self,
        codes: Mapping[str, Tensor],
        actuators: Tensor,
        *,
        act_null: Tensor | None = None,
        soft_hi_weight: Mapping[str, Tensor] | None = None,
        device_id: int | str | Tensor | None = None,
        frame_offset: int = 0,
        dt_s: float | None = None,
        tau_char_s: float | Tensor | None = None,
        t_sec: Tensor | None = None,
        temporal_causal: bool = True,
        mode_id: int | Tensor | None = None,
        return_termination: bool = False,
    ) -> dict[str, Tensor] | tuple[dict[str, Tensor], dict[str, Tensor] | None]:
        h = self.encode(
            codes,
            actuators,
            act_null=act_null,
            soft_hi_weight=soft_hi_weight,
            device_id=device_id,
            frame_offset=frame_offset,
            dt_s=dt_s,
            tau_char_s=tau_char_s,
            t_sec=t_sec,
            temporal_causal=temporal_causal,
            mode_id=mode_id,
        )
        logits = self.tok.logits(h)
        if return_termination:
            return logits, self.predict_termination(h)
        return logits

    # ------------------------------------------------------------------
    # Incremental HistoryCacheV4 inference API
    # ------------------------------------------------------------------

    @torch.no_grad()
    def start_history_cache(
        self,
        codes: Mapping[str, Tensor],
        actuators: Tensor,
        *,
        act_null: Tensor | None = None,
        soft_hi_weight: Mapping[str, Tensor] | None = None,
        device_id: int | str | Tensor | None = None,
        max_len: int | None = None,
        dt_s: float | None = None,
        tau_char_s: float | None = None,
    ) -> HistoryCacheV4:
        step_dt = self.cfg.dt_s if dt_s is None else float(dt_s)
        step_tau = self.cfg.tau_char_s if tau_char_s is None else float(tau_char_s)
        dev_id_val: int | Tensor = (
            DEVICE_ID_MAP[device_id.strip().lower()]
            if isinstance(device_id, str)
            else (self.cfg.default_device_id if device_id is None else device_id)
        )
        ref = codes[self.cfg.modalities[0].name]
        p_frames = int(ref.shape[1])
        if p_frames == 0:
            return HistoryCacheV4(
                [], [], 0, dt_s=step_dt, tau_char_s=step_tau, device_id=dev_id_val, act_null=act_null
            )

        x = self._embed_with_actuators_and_device(
            codes,
            actuators,
            act_null=act_null,
            soft_hi_weight=soft_hi_weight,
            device_id=dev_id_val,
        )
        rope_cos_sin = self.rope.precompute_cos_sin(
            p_frames, device=x.device, frame_offset=0, dt_s=step_dt, tau_char_s=step_tau
        )
        cap = max(
            p_frames,
            int(max_len) if max_len is not None else max(p_frames + 16, self.cfg.eval_rollout_frames),
        )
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
        return HistoryCacheV4(
            keys,
            values,
            p_frames,
            dt_s=step_dt,
            tau_char_s=step_tau,
            device_id=dev_id_val,
            act_null=act_null,
        )

    def _run_cached_frame(
        self,
        cache: HistoryCacheV4,
        frame_codes: Mapping[str, Tensor],
        frame_actuators: Tensor,
        *,
        keep: bool,
        act_null: Tensor | None = None,
        frame_soft_hi_weight: Mapping[str, Tensor] | None = None,
    ) -> Tensor:
        eff_null = cache.act_null if act_null is None else act_null
        x = self._embed_with_actuators_and_device(
            frame_codes,
            frame_actuators,
            act_null=eff_null,
            soft_hi_weight=frame_soft_hi_weight,
            device_id=cache.device_id,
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
                    x,
                    None,
                    None,
                    frame_offset=n,
                    rope_cos_sin=rope_cos_sin,
                    cache_k_buf=cache.keys[idx],
                    cache_v_buf=cache.values[idx],
                )
            else:
                x, k_rot, v = block.forward_next_frame(
                    x, None, None, frame_offset=n, rope_cos_sin=rope_cos_sin
                )
                if keep:
                    new_keys.append(k_rot)
                    new_vals.append(v)

        if keep and not cache.keys:
            cap = max(16, self.cfg.eval_rollout_frames)
            for k_rot, v in zip(new_keys, new_vals):
                sk = k_rot.new_empty(k_rot.shape[0], k_rot.shape[1], cap, k_rot.shape[3])
                sv = v.new_empty(v.shape[0], v.shape[1], cap, v.shape[3])
                sk[:, :, 0:1] = k_rot
                sv[:, :, 0:1] = v
                cache.keys.append(sk)
                cache.values.append(sv)
        return self.out_norm(x)

    @torch.no_grad()
    def next_frame_logits(
        self,
        cache: HistoryCacheV4,
        frame_codes: Mapping[str, Tensor],
        frame_actuators: Tensor,
        *,
        act_null: Tensor | None = None,
        frame_soft_hi_weight: Mapping[str, Tensor] | None = None,
        return_termination: bool = False,
    ) -> dict[str, Tensor] | tuple[dict[str, Tensor], dict[str, Tensor] | None]:
        h = self._run_cached_frame(
            cache,
            frame_codes,
            frame_actuators,
            keep=False,
            act_null=act_null,
            frame_soft_hi_weight=frame_soft_hi_weight,
        )
        logits = self.tok.logits(h)
        if return_termination:
            return logits, self.predict_termination(h)
        return logits

    @torch.no_grad()
    def extend_history_cache(
        self,
        cache: HistoryCacheV4,
        frame_codes: Mapping[str, Tensor],
        frame_actuators: Tensor,
        *,
        act_null: Tensor | None = None,
        frame_soft_hi_weight: Mapping[str, Tensor] | None = None,
    ) -> dict[str, Tensor] | None:
        """Append one committed frame to ``cache`` and return its termination predictions (if enabled)."""
        h = self._run_cached_frame(
            cache,
            frame_codes,
            frame_actuators,
            keep=True,
            act_null=act_null,
            frame_soft_hi_weight=frame_soft_hi_weight,
        )
        cache.length += 1
        return self.predict_termination(h)

    # ------------------------------------------------------------------
    # Zero-Sync Training Loss (with z-loss, per-mod label smoothing, TerminationHeadV4)
    # ------------------------------------------------------------------

    def ss_fraction(self, step: int) -> float:
        return min(1.0, float(step) / max(1.0, float(self.cfg.ss_ramp_steps))) * float(
            self.cfg.ss_ramp_final_frac
        )

    @torch.no_grad()
    def _scheduled_sample_context(
        self,
        codes: Mapping[str, Tensor],
        soft_hi_weight: Mapping[str, Tensor] | None,
        actuators: Tensor,
        ss_frac: float,
        generator: torch.Generator | None,
        device_id: int | str | Tensor | None = None,
    ) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
        """Replace a fraction ``ss_frac`` of frames with the model's own sampled tokens (zero-sync)."""
        out_c = {m.name: codes[m.name].long() for m in self.cfg.modalities}
        out_w = {k: v for k, v in soft_hi_weight.items()} if soft_hi_weight is not None else {}
        if ss_frac <= 0.0:
            return out_c, out_w
        ref = out_c[self.cfg.modalities[0].name]
        b, n_frames = int(ref.shape[0]), int(ref.shape[1])
        replaced = torch.rand((b, n_frames), generator=generator, device=ref.device) < float(ss_frac)

        with torch.autocast(
            device_type=ref.device.type,
            dtype=torch.bfloat16,
            enabled=torch.is_autocast_enabled(),
            cache_enabled=False,
        ):
            hidden = self.encode(out_c, actuators, soft_hi_weight=out_w, device_id=device_id)
            all_logits = self.tok.logits(hidden)

        new_c: dict[str, Tensor] = {}
        new_w: dict[str, Tensor] = dict(out_w)
        rep_mask = replaced.unsqueeze(-1)
        for m in self.cfg.modalities:
            lg = all_logits[m.name].float()
            if m.missing_code is not None and m.missing_code < lg.shape[-1]:
                lg = lg.clone()
                lg[..., m.missing_code] = float("-inf")
            probs = lg.softmax(dim=-1)
            sampled = torch.multinomial(
                probs.reshape(-1, lg.shape[-1]), 1, generator=generator
            ).reshape(b, n_frames, m.n_tok)
            new_c[m.name] = torch.where(rep_mask, sampled.to(out_c[m.name].dtype), out_c[m.name])
            if m.ordered_soft and m.name in new_w:
                new_w[m.name] = torch.where(rep_mask, torch.zeros_like(new_w[m.name]), new_w[m.name])
        return new_c, new_w

    def training_loss(
        self,
        codes: Mapping[str, Tensor],
        actuators: Tensor,
        *,
        soft_hi_weight: Mapping[str, Tensor] | None = None,
        present: Tensor | None = None,
        live: Tensor | None = None,
        mod_weights: Mapping[str, float] | None = None,
        ss_frac: float = 0.0,
        mask_cfg: V4MaskConfig | None = None,
        premasked: V4MaskedBatch | Mapping[str, Any] | None = None,
        generator: torch.Generator | None = None,
        per_modality: dict[str, float] | None = None,
        ratio_override: float | None = None,
        history_frames_override: int | None = None,
        device_id: int | str | Tensor | None = None,
        tau_char_s: float | Tensor | None = None,
        phase_id: Tensor | None = None,
        hazard_target: Tensor | None = None,
        hazard_mask: Tensor | None = None,
        ttd_targets: Tensor | None = None,
        term_loss_weight: float = 0.1,
        z_loss_weight: float | None = None,
        metrics_out: dict[str, Tensor] | None = None,
        temporal_causal: bool = True,
        mode_id: int | Tensor | None = None,
    ) -> Tensor:
        """Zero-sync masked-token training loss with soft two-bin CE, logit z-loss, and TerminationHeadV4.

        Accepts ``premasked`` (produced on CPU by :class:`V4TrainingCollator`) to eliminate all
        per-step GPU masking overhead and CPU-GPU pipeline stalls.
        """
        mcfg = mask_cfg or V4MaskConfig()
        z_w = self.cfg.z_loss_weight if z_loss_weight is None else float(z_loss_weight)

        if premasked is not None and ss_frac <= 0.0:
            if isinstance(premasked, V4MaskedBatch):
                m_codes = premasked.masked_codes
                m_soft = premasked.masked_soft_hi_weight
                t_mask = premasked.target_mask
                m_acts = premasked.actuators
                act_null = premasked.act_null
            else:
                m_codes = premasked["masked_codes"]
                m_soft = premasked["masked_soft_hi_weight"]
                t_mask = premasked["target_mask"]
                m_acts = premasked["actuators"]
                act_null = premasked["act_null"]
        else:
            ctx_codes, ctx_soft = self._scheduled_sample_context(
                codes, soft_hi_weight, actuators, ss_frac, generator, device_id=device_id
            )
            if premasked is not None:
                # Re-apply CPU-sampled masks onto scheduled-sampled context (zero CPU-GPU sync!)
                t_mask = premasked.target_mask if isinstance(premasked, V4MaskedBatch) else premasked["target_mask"]
                m_acts = premasked.actuators if isinstance(premasked, V4MaskedBatch) else premasked["actuators"]
                act_null = premasked.act_null if isinstance(premasked, V4MaskedBatch) else premasked["act_null"]
                prev_m_codes = (
                    premasked.masked_codes if isinstance(premasked, V4MaskedBatch) else premasked["masked_codes"]
                )
                m_codes = {}
                m_soft = {}
                for m in self.cfg.modalities:
                    hide = prev_m_codes[m.name] == m.mask_id
                    c = ctx_codes[m.name].long()
                    m_codes[m.name] = torch.where(hide, torch.full_like(c, m.mask_id), c)
                    if m.ordered_soft and m.name in ctx_soft:
                        w = ctx_soft[m.name]
                        m_soft[m.name] = torch.where(hide, torch.zeros_like(w), w)
            else:
                mb = sample_v4_training_masks(
                    ctx_codes,
                    actuators,
                    self.cfg,
                    soft_hi_weight=ctx_soft,
                    mask_cfg=mcfg,
                    generator=generator,
                    ratio_override=ratio_override,
                    history_frames_override=history_frames_override,
                )
                m_codes = mb.masked_codes
                m_soft = mb.masked_soft_hi_weight
                t_mask = mb.target_mask
                m_acts = mb.actuators
                act_null = mb.act_null

        hidden = self.encode(
            m_codes,
            m_acts,
            act_null=act_null,
            soft_hi_weight=m_soft,
            device_id=device_id,
            tau_char_s=tau_char_s,
            temporal_causal=temporal_causal,
            mode_id=mode_id,
        )
        h_diag = self.tok._strip_prefix(hidden)

        ref = codes[self.cfg.modalities[0].name]
        total = ref.new_zeros((), dtype=torch.float32)
        total_weight = ref.new_zeros((), dtype=torch.float32)
        z_loss_acc = ref.new_zeros((), dtype=torch.float32)
        z_loss_cnt = ref.new_zeros((), dtype=torch.float32)

        slices = self.cfg.modality_token_slices()
        for idx, ((s, e), m) in enumerate(zip(slices, self.cfg.modalities)):
            mm = t_mask[m.name]  # (B, F, n_tok) bool
            h_mod = h_diag[:, :, s:e, :]
            head_mod = self.tok.heads[m.name]
            target_lo = codes[m.name].long()

            w_tok = mm.float()
            if present is not None:
                w_tok = w_tok * present[:, idx].view(-1, 1, 1).float()
            if live is not None:
                w_tok = w_tok * live.unsqueeze(-1).float()

            ls_m = mcfg.smoothing_for(m.name)
            if isinstance(head_mod, FactorizedFSQHead):
                per_tok_loss, valid_bin, lse = head_mod.nll_with_lse(
                    h_mod,
                    target_lo,
                    missing_code=m.missing_code,
                    label_smoothing=ls_m,
                )
                touch_zero = 0.0 * sum(p.sum() for p in head_mod.parameters())
            elif m.ordered_soft:
                logits = head_mod(h_mod)  # (B, F, n_tok, V) — static shape, zero sync!
                if soft_hi_weight is not None and m.name in soft_hi_weight:
                    t_w_hi = soft_hi_weight[m.name]
                else:
                    t_w_hi = torch.zeros_like(w_tok)
                per_tok_loss, valid_bin, lse = soft_two_bin_cross_entropy(
                    logits,
                    target_lo,
                    t_w_hi,
                    missing_code=m.missing_code if m.missing_code is not None else ORDERED_MISSING_CODE,
                    label_smoothing=ls_m,
                    return_lse=True,
                )
                touch_zero = 0.0 * logits.sum()
            else:
                logits = head_mod(h_mod)  # (B, F, n_tok, V) — static shape, zero sync!
                per_tok_loss, valid_bin, lse = discrete_cross_entropy_with_lse(
                    logits,
                    target_lo,
                    missing_code=m.missing_code,
                    label_smoothing=ls_m,
                )
                touch_zero = 0.0 * logits.sum()

            w_tok = w_tok * valid_bin.float()
            w_sum = w_tok.sum()
            has_valid = (w_sum > 0.0).float()
            term = (per_tok_loss * w_tok).sum() / w_sum.clamp_min(1.0)
            weight = 1.0 if mod_weights is None else float(mod_weights.get(m.name, 1.0))

            # Touch logits/head with 0.0 when has_valid == 0 so DDP static_graph never flags unused params
            total = total + weight * has_valid * term + touch_zero
            total_weight = total_weight + weight * has_valid

            if z_w > 0.0:
                z_term = (lse.pow(2) * w_tok).sum() / w_sum.clamp_min(1.0)
                z_loss_acc = z_loss_acc + has_valid * z_term
                z_loss_cnt = z_loss_cnt + has_valid

            if per_modality is not None:
                # Only called during validation (never in hot train loop)
                if float(has_valid.detach()) > 0.0:
                    per_modality[m.name] = float(term.detach())

        ce_loss = total / total_weight.clamp_min(1e-8)
        z_loss = (z_loss_acc / z_loss_cnt.clamp_min(1.0)) * float(z_w) if z_w > 0.0 else ref.new_zeros(())
        loss = ce_loss + z_loss

        term_loss = ref.new_zeros((), dtype=torch.float32)
        if self.term_head is not None:
            term_preds = self.term_head(h_diag)
            term_loss = self.term_head.compute_loss(
                term_preds,
                phase_id=phase_id,
                hazard_target=hazard_target,
                hazard_mask=hazard_mask,
                ttd_targets=ttd_targets,
                live=live,
            )
            loss = loss + float(term_loss_weight) * term_loss

        if metrics_out is not None:
            metrics_out["ce_loss"] = ce_loss.detach()
            metrics_out["z_loss"] = z_loss.detach()
            metrics_out["term_loss"] = term_loss.detach()
        return loss


# ---------------------------------------------------------------------------
# WSD LR Schedule & ModelEMAV4
# ---------------------------------------------------------------------------


def wsd_lr(
    step: int,
    total_steps: int,
    base_lr: float,
    *,
    warmup_steps: int = 600,
    decay_steps: int | None = None,
    min_lr_ratio: float = 0.0,
    decay_shape: str = "sqrt",
) -> float:
    """Warmup-Stable-Decay (WSD) learning rate schedule (MiniCPM / DeepSeek-V3 / OLMo 2).

    - Warmup (``0 .. warmup_steps - 1``): linear ``0 -> base_lr``
    - Stable (``warmup_steps .. total_steps - decay_steps - 1``): constant ``base_lr``
    - Decay (last ``decay_steps``, default 20% of ``total_steps``): ``1 - sqrt(p)`` or linear
      down to ``min_lr_ratio * base_lr``.
    """
    t_total = max(1, int(total_steps))
    w_steps = max(0, int(warmup_steps))
    d_steps = max(1, int(round(0.20 * t_total))) if decay_steps is None else max(0, int(decay_steps))
    d_steps = min(d_steps, max(0, t_total - w_steps))

    if w_steps > 0 and step < w_steps:
        return float(base_lr) * float(step + 1) / float(w_steps)

    decay_start = t_total - d_steps
    if d_steps <= 0 or step < decay_start:
        return float(base_lr)

    progress = min(1.0, max(0.0, float(step - decay_start + 1) / float(d_steps)))
    if decay_shape == "linear":
        mult = 1.0 - progress
    elif decay_shape == "cosine":
        mult = 0.5 * (1.0 + math.cos(math.pi * progress))
    else:
        mult = 1.0 - math.sqrt(progress)
    eff = float(min_lr_ratio) + (1.0 - float(min_lr_ratio)) * mult
    return float(base_lr) * eff


class ModelEMAV4:
    """Exponential Moving Average of model weights (always FP32 by default to avoid BF16 ULP freeze)."""

    def __init__(
        self,
        model: nn.Module,
        *,
        decay: float = 0.999,
        update_every: int = 4,
        dtype: torch.dtype | None = None,
    ) -> None:
        self.decay = float(decay)
        self.update_every = max(1, int(update_every))
        self.num_updates = 0
        raw = _unwrap_model(model)
        # Always default to float32 (AUDIT-016): BF16 half-ULP (~0.0039) freezes EMA updates at decay=0.999!
        self.dtype = torch.float32 if dtype is None else dtype
        self.shadow: dict[str, Tensor] = {
            k: (
                v.detach().to(dtype=self.dtype).clone()
                if v.is_floating_point()
                else v.detach().clone()
            )
            for k, v in raw.state_dict().items()
        }

    @torch.no_grad()
    def update(self, model: nn.Module, step: int) -> None:
        if step % self.update_every != 0:
            return
        self.num_updates += 1
        d_eff = min(self.decay, float(1 + self.num_updates) / float(10 + self.num_updates))
        raw = _unwrap_model(model)
        sd = raw.state_dict()
        shadow_tensors: list[Tensor] = []
        src_tensors: list[Tensor] = []
        for k, sh in self.shadow.items():
            if k not in sd:
                continue
            src = sd[k].detach()
            if sh.is_floating_point():
                shadow_tensors.append(sh)
                src_tensors.append(src.to(device=sh.device, dtype=sh.dtype))
            else:
                sh.copy_(src.to(device=sh.device))
        if shadow_tensors:
            torch._foreach_lerp_(shadow_tensors, src_tensors, 1.0 - d_eff)

    @contextlib.contextmanager
    def apply_to(self, model: nn.Module) -> Iterator[None]:
        """Temporarily load EMA shadow weights into ``model`` and restore originals on exit."""
        raw = _unwrap_model(model)
        backup = {k: v.detach().clone() for k, v in raw.state_dict().items()}
        try:
            cast_sd = {
                k: self.shadow[k].to(device=v.device, dtype=v.dtype) if k in self.shadow else v
                for k, v in backup.items()
            }
            raw.load_state_dict(cast_sd, strict=True)
            yield
        finally:
            raw.load_state_dict(backup, strict=True)

    def state_dict(self) -> dict[str, Any]:
        return {
            "decay": self.decay,
            "update_every": self.update_every,
            "num_updates": self.num_updates,
            "shadow": {k: v.detach().cpu() for k, v in self.shadow.items()},
        }

    def load_state_dict(self, doc: Mapping[str, Any]) -> None:
        self.decay = float(doc.get("decay", self.decay))
        self.update_every = int(doc.get("update_every", self.update_every))
        self.num_updates = int(doc.get("num_updates", 0))
        loaded_shadow = doc.get("shadow") or {}
        for k, v in self.shadow.items():
            if k in loaded_shadow:
                v.copy_(loaded_shadow[k].to(device=v.device, dtype=v.dtype))


def _unwrap_model(model: nn.Module) -> nn.Module:
    m = model
    while hasattr(m, "module") or hasattr(m, "_orig_mod"):
        if hasattr(m, "module"):
            m = m.module  # type: ignore[assignment]
        elif hasattr(m, "_orig_mod"):
            m = m._orig_mod  # type: ignore[assignment]
    return m


# ---------------------------------------------------------------------------
# RAM-Resident Dataset & Zero-Sync CPU Collator
# ---------------------------------------------------------------------------


def _compact_shot_entry(
    entry: Mapping[str, Any],
    modalities: Sequence[ModalitySpecV4],
) -> dict[str, Any]:
    """Store a cached shot compactly in RAM (int16 codes, fp16 soft/acts, int8 phase/hazard)."""
    raw_codes = entry["codes"]
    raw_soft = entry.get("soft_hi_weight") or {}
    codes_c: dict[str, Tensor] = {}
    soft_c: dict[str, Tensor] = {}
    for m in modalities:
        codes_c[m.name] = torch.as_tensor(raw_codes[m.name], dtype=torch.int16).contiguous()
        if m.ordered_soft and m.name in raw_soft:
            soft_c[m.name] = torch.as_tensor(raw_soft[m.name], dtype=torch.float16).contiguous()

    out: dict[str, Any] = {
        "shot": int(entry.get("shot", 0)),
        "n_frames": int(entry.get("n_frames", entry["actuators"].shape[0])),
        "n_live": int(entry.get("n_live", entry["actuators"].shape[0])),
        "actuators": torch.as_tensor(entry["actuators"], dtype=torch.float16).contiguous(),
        "present": dict(entry.get("present") or {}),
        "codes": codes_c,
        "soft_hi_weight": soft_c,
    }
    if entry.get("live") is not None:
        out["live"] = torch.as_tensor(entry["live"], dtype=torch.bool).contiguous()
    if entry.get("phase_id") is not None:
        out["phase_id"] = torch.as_tensor(entry["phase_id"], dtype=torch.int8).contiguous()
    if entry.get("hazard_target") is not None:
        out["hazard_target"] = torch.as_tensor(entry["hazard_target"], dtype=torch.int8).contiguous()
    if entry.get("hazard_mask") is not None:
        out["hazard_mask"] = torch.as_tensor(entry["hazard_mask"], dtype=torch.bool).contiguous()
    if entry.get("ttd_targets") is not None:
        out["ttd_targets"] = torch.as_tensor(entry["ttd_targets"], dtype=torch.int8).contiguous()
    return out


class V4FrameCodeDataset(Dataset):
    """Windowed 5 ms FAIR-MAST v4 dataset with optional ``preload_ram=True`` RAM cache."""

    def __init__(
        self,
        cache_dir: Path | str,
        shots: Sequence[str | int],
        modalities: Sequence[ModalitySpecV4] = CANONICAL_MODALITIES_V4,
        *,
        window_frames: int = TRAIN_FRAMES,
        use_live: bool = True,
        mask_absent: bool = True,
        window_sample: str = "live",
        oversample_weights: Mapping[str, int] | None = None,
        preload_ram: bool = False,
        device_id: int = 0,
        seed: int = 0,
    ) -> None:
        super().__init__()
        if not use_live:
            raise ValueError("MAST v4 requires use_live=True so padded tail frames are excluded")
        if not mask_absent:
            raise ValueError("MAST v4 requires mask_absent=True so absent diagnostics are excluded")
        self.cache_dir = Path(cache_dir)
        self.modalities = tuple(modalities)
        self.window_frames = int(window_frames)
        self.use_live = bool(use_live)
        self.mask_absent = bool(mask_absent)
        self.window_sample = str(window_sample)
        self.preload_ram = bool(preload_ram)
        self.device_id = int(device_id)
        self.seed = int(seed)
        # Shared-memory scalar so DataLoader(persistent_workers=True) workers observe set_epoch() updates!
        self._epoch_shared = torch.zeros((), dtype=torch.int64).share_memory_()

        expanded: list[str] = []
        unique_shots: list[str] = []
        seen_s: set[str] = set()
        for s in shots:
            ss = str(int(s))
            if ss not in seen_s:
                seen_s.add(ss)
                unique_shots.append(ss)
            mult = max(1, int(oversample_weights.get(ss, 1))) if oversample_weights else 1
            expanded.extend([ss] * mult)
        if not expanded:
            raise ValueError("V4FrameCodeDataset received empty shot list")
        self.shots = expanded

        self._ram_cache: dict[str, dict[str, Any]] | None = None
        if self.preload_ram:
            ram: dict[str, dict[str, Any]] = {}
            for ss in unique_shots:
                raw = torch.load(self.cache_dir / f"{ss}.pt", map_location="cpu", weights_only=False)
                ram[ss] = _compact_shot_entry(raw, self.modalities)
            self._ram_cache = ram

    @property
    def _epoch(self) -> int:
        return int(self._epoch_shared.item())

    def set_epoch(self, epoch: int) -> None:
        self._epoch_shared.fill_(int(epoch))

    def __len__(self) -> int:
        return len(self.shots)

    def _choose_start(self, n_frames: int, n_live: int, idx: int) -> int:
        w = self.window_frames
        span = max(1, min(n_frames, n_live)) if self.use_live else n_frames
        if span <= w or self.window_sample == "first":
            return 0
        ep = int(self._epoch_shared.item())
        rng = np.random.default_rng(self.seed + ep * 1_000_003 + idx * 97 + 17)
        max_start = max(0, span - w)
        return int(rng.integers(0, max_start + 1))

    def _load_entry(self, shot: str) -> Mapping[str, Any]:
        if self._ram_cache is not None:
            return self._ram_cache[shot]
        return torch.load(self.cache_dir / f"{shot}.pt", map_location="cpu", weights_only=False)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        shot = self.shots[idx]
        entry = self._load_entry(shot)
        n_frames = int(entry.get("n_frames", entry["actuators"].shape[0]))
        n_live = int(entry.get("n_live", n_frames))
        start = self._choose_start(n_frames, n_live, idx)
        w = self.window_frames
        end = min(n_frames, start + w)
        take = end - start
        pad = w - take

        raw_live = entry.get("live")
        live_slice = (
            torch.as_tensor(raw_live[start:end], dtype=torch.bool)
            if raw_live is not None
            else (torch.arange(start, end) < n_live)
        )
        live_win = (
            torch.cat([live_slice, torch.zeros(pad, dtype=torch.bool)], dim=0) if pad > 0 else live_slice
        )

        raw_acts = torch.as_tensor(entry["actuators"][start:end], dtype=torch.float32)
        acts_win = (
            torch.cat([raw_acts, torch.zeros((pad, raw_acts.shape[-1]), dtype=torch.float32)], dim=0)
            if pad > 0
            else raw_acts
        )

        raw_present = entry.get("present") or {}
        present_vec = torch.tensor(
            [1.0 if bool(raw_present.get(m.name, True)) else 0.0 for m in self.modalities],
            dtype=torch.float32,
        )

        codes_win: dict[str, Tensor] = {}
        soft_win: dict[str, Tensor] = {}
        raw_codes = entry["codes"]
        raw_soft = entry.get("soft_hi_weight") or {}
        for m in self.modalities:
            c_arr = torch.as_tensor(raw_codes[m.name][start:end], dtype=torch.long)
            if pad > 0:
                fill_val = m.missing_code if m.missing_code is not None else 0
                c_arr = torch.cat([c_arr, torch.full((pad, m.n_tok), fill_val, dtype=torch.long)], dim=0)
            codes_win[m.name] = c_arr
            if m.ordered_soft:
                w_arr = (
                    torch.as_tensor(raw_soft[m.name][start:end], dtype=torch.float32)
                    if m.name in raw_soft
                    else torch.zeros((take, m.n_tok), dtype=torch.float32)
                )
                if pad > 0:
                    w_arr = torch.cat([w_arr, torch.zeros((pad, m.n_tok), dtype=torch.float32)], dim=0)
                soft_win[m.name] = w_arr

        # Termination / phase / TTD targets (gracefully filled with -1 / False if absent)
        if entry.get("phase_id") is not None:
            p_arr = torch.as_tensor(entry["phase_id"][start:end], dtype=torch.long)
            phase_win = torch.cat([p_arr, torch.full((pad,), -1, dtype=torch.long)], dim=0) if pad > 0 else p_arr
        else:
            phase_win = torch.full((w,), -1, dtype=torch.long)

        if entry.get("hazard_target") is not None:
            h_arr = torch.as_tensor(entry["hazard_target"][start:end], dtype=torch.long)
            haz_win = torch.cat([h_arr, torch.full((pad,), -1, dtype=torch.long)], dim=0) if pad > 0 else h_arr
        else:
            haz_win = torch.full((w,), -1, dtype=torch.long)

        if entry.get("hazard_mask") is not None:
            hm_arr = torch.as_tensor(entry["hazard_mask"][start:end], dtype=torch.bool)
            hmask_win = torch.cat([hm_arr, torch.zeros(pad, dtype=torch.bool)], dim=0) if pad > 0 else hm_arr
        else:
            hmask_win = torch.zeros(w, dtype=torch.bool)

        if entry.get("ttd_targets") is not None:
            tt_arr = torch.as_tensor(entry["ttd_targets"][start:end], dtype=torch.float32)
            ttd_win = (
                torch.cat([tt_arr, torch.full((pad, tt_arr.shape[-1]), -1.0, dtype=torch.float32)], dim=0)
                if pad > 0
                else tt_arr
            )
        else:
            ttd_win = torch.full((w, len(TTD_HORIZONS_FRAMES_V4)), -1.0, dtype=torch.float32)

        return {
            "shot": int(entry.get("shot", int(shot))),
            "device_id": self.device_id,
            "codes": codes_win,
            "soft_hi_weight": soft_win,
            "actuators": acts_win,
            "live": live_win,
            "present": present_vec,
            "phase_id": phase_win,
            "hazard_target": haz_win,
            "hazard_mask": hmask_win,
            "ttd_targets": ttd_win,
        }


class V4TrainingCollator:
    """Zero-sync CPU collator that stacks batch tensors AND optionally samples v4 masks on CPU workers."""

    def __init__(
        self,
        cfg: IGNITEv4Config,
        *,
        mask_cfg: V4MaskConfig | None = None,
        sample_masks: bool = True,
        seed: int = 0,
    ) -> None:
        self.cfg = cfg
        self.modalities = cfg.modalities
        self.mask_cfg = mask_cfg or V4MaskConfig()
        self.sample_masks = bool(sample_masks)
        self.seed = int(seed)
        self._call_count = 0

    def __call__(self, items: list[dict[str, Any]]) -> dict[str, Any]:
        codes = {
            m.name: torch.stack([it["codes"][m.name] for it in items], dim=0)
            for m in self.modalities
        }
        soft_hi_weight = {
            m.name: torch.stack([it["soft_hi_weight"][m.name] for it in items], dim=0)
            for m in self.modalities
            if m.ordered_soft and m.name in items[0]["soft_hi_weight"]
        }
        actuators = torch.stack([it["actuators"] for it in items], dim=0)
        out: dict[str, Any] = {
            "shots": torch.tensor([it["shot"] for it in items], dtype=torch.long),
            "device_id": torch.tensor([it.get("device_id", 0) for it in items], dtype=torch.long),
            "codes": codes,
            "soft_hi_weight": soft_hi_weight,
            "actuators": actuators,
            "live": torch.stack([it["live"] for it in items], dim=0),
            "present": torch.stack([it["present"] for it in items], dim=0),
            "phase_id": torch.stack([it["phase_id"] for it in items], dim=0),
            "hazard_target": torch.stack([it["hazard_target"] for it in items], dim=0),
            "hazard_mask": torch.stack([it["hazard_mask"] for it in items], dim=0),
            "ttd_targets": torch.stack([it["ttd_targets"] for it in items], dim=0),
        }
        if self.sample_masks:
            worker_info = torch.utils.data.get_worker_info()
            wid = 0 if worker_info is None else int(worker_info.id)
            self._call_count += 1
            gen = torch.Generator(device="cpu").manual_seed(
                self.seed + wid * 100_003 + self._call_count * 7919
            )
            mb = sample_v4_training_masks(
                codes,
                actuators,
                self.cfg,
                soft_hi_weight=soft_hi_weight,
                mask_cfg=self.mask_cfg,
                generator=gen,
            )
            out["premasked"] = {
                "masked_codes": mb.masked_codes,
                "masked_soft_hi_weight": mb.masked_soft_hi_weight,
                "target_mask": mb.target_mask,
                "actuators": mb.actuators,
                "act_null": mb.act_null,
                "k0_per_sample": mb.k0_per_sample,
            }
        return out


# ---------------------------------------------------------------------------
# Manifest, Split Hygiene, DDP Context, Checkpointing & Logs
# ---------------------------------------------------------------------------


def save_json_atomic(payload: Mapping[str, Any], path: Path | str, *, indent: int = 2) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f"{p.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(json.dumps(payload, indent=indent, sort_keys=False) + "\n", encoding="utf-8")
        os.replace(tmp, p)
    finally:
        tmp.unlink(missing_ok=True)
    return p


def modality_specs_from_v4_manifest(cache_dir: Path | str) -> tuple[ModalitySpecV4, ...]:
    path = Path(cache_dir) / "_codec_manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"MAST v4 codec manifest not found: {path}")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    entries = manifest["modalities"]
    specs: list[ModalitySpecV4] = []
    for name, entry in entries.items():
        d = dict(entry)
        d["name"] = str(name)
        specs.append(ModalitySpecV4.from_dict(d))
    return tuple(specs)


def resolve_v4_split(
    cache_dir: Path | str,
    *,
    out_dir: Path | str | None = None,
    train_cap: int = 0,
    seed: int = 42,
    write: bool = True,
    log: Any = print,
) -> tuple[list[str], list[str], list[str]]:
    """Load frozen ``splits.json`` filtered to cached ``<shot>.pt`` files; ``test`` strictly held out.

    When ``train_cap > 0`` and smaller than the full training split, deterministically subsamples
    across all campaigns via ``random.Random(seed)`` rather than taking a chronological prefix.
    """
    import random as _random

    cdir = Path(cache_dir)
    splits_path = cdir / "splits.json"
    if not splits_path.is_file():
        raise FileNotFoundError(f"MAST v4 splits.json not found: {splits_path}")
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    cached = {p.stem for p in cdir.glob("*.pt") if p.stem.isdigit()}

    train = [str(int(s)) for s in splits["train"] if str(int(s)) in cached]
    val = [str(int(s)) for s in splits["val"] if str(int(s)) in cached]
    test = [str(int(s)) for s in splits["test"] if str(int(s)) in cached]

    if set(test) & (set(train) | set(val)):
        raise ValueError("splits.json overlaps test with train or val")

    n_train_full = len(train)
    if int(train_cap) > 0 and int(train_cap) < len(train):
        rng = _random.Random(int(seed))
        train = sorted(
            rng.sample(sorted(train, key=int), int(train_cap)),
            key=int,
        )

    if write and out_dir is not None:
        record = {
            "source": str(splits_path.resolve()),
            "cache_dir": str(cdir.resolve()),
            "train": train,
            "train_full_count": n_train_full,
            "train_cap": int(train_cap),
            "train_cap_seed": int(seed),
            "val": val,
            "test": test,
            "test_held_out": True,
        }
        save_json_atomic(record, Path(out_dir) / "split_shots.json", indent=1)
    if log is not None:
        cap_note = f" [capped from {n_train_full}, seed={int(seed)}]" if int(train_cap) > 0 and len(train) < n_train_full else ""
        log(
            f"[dynamics_v4] split loaded from {splits_path} "
            f"(train {len(train)}{cap_note} / val {len(val)} / test {len(test)} HELD OUT)"
        )
    return train, val, test


def resolve_mod_weights_v4(
    spec: str | Mapping[str, float] | None,
    modality_names: Sequence[str],
    *,
    preset: str = "default",
) -> dict[str, float]:
    names = [str(n) for n in modality_names]
    preset_key = str(preset).strip().lower()
    if preset_key not in MOD_WEIGHT_PRESETS_V4:
        raise ValueError(
            f"Unknown mod_weights preset {preset!r}; expected one of {sorted(MOD_WEIGHT_PRESETS_V4)}"
        )
    base_weights = MOD_WEIGHT_PRESETS_V4[preset_key]
    if spec is None or (isinstance(spec, str) and not spec.strip()):
        return {n: float(base_weights.get(n, 0.03)) for n in names}
    if isinstance(spec, Mapping):
        raw = {str(k): float(v) for k, v in spec.items()}
    else:
        s = str(spec).strip()
        p = Path(s)
        raw_obj = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else json.loads(s)
        raw = {str(k): float(v) for k, v in raw_obj.items()}
    unknown = set(raw) - set(names)
    if unknown:
        raise ValueError(f"Unknown modalities in mod_weights: {sorted(unknown)}")
    out = {n: float(raw.get(n, base_weights.get(n, 0.03))) for n in names}
    if sum(out.values()) <= 0.0:
        raise ValueError("mod_weights must sum to a positive value")
    return out


def load_oversample_weights(parquet_path: Path | str | None) -> dict[str, int] | None:
    if parquet_path is None or not str(parquet_path).strip():
        return None
    p = Path(parquet_path)
    if not p.is_file():
        return None
    import pandas as pd

    df = pd.read_parquet(p)
    if "shot" not in df.columns:
        return None
    for col in ("weight", "repeat", "mult"):
        if col in df.columns:
            return {
                str(int(s)): max(1, int(round(float(w))))
                for s, w in zip(df["shot"].astype(int).tolist(), df[col].tolist())
            }
    counts = df["shot"].astype(int).value_counts()
    return {str(int(k)): max(1, int(v)) for k, v in counts.items()}


@dataclass
class DDPContextV4:
    world_size: int
    rank: int
    local_rank: int
    backend: str
    device: torch.device

    @property
    def is_main(self) -> bool:
        return self.rank == 0


def init_ddp_v4(backend: str = "auto", *, force_cpu: bool = False) -> DDPContextV4:
    """Initialize single-node or multi-node ``torchrun`` distributed context."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", os.environ.get("SLURM_PROCID", "0")))
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))

    use_cuda = (not force_cpu) and torch.cuda.is_available()
    if use_cuda:
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cpu")

    if world_size <= 1:
        return DDPContextV4(1, 0, 0, "none", device)

    req = os.environ.get("IGNITE_DDP_BACKEND", "").strip().lower() or str(backend).strip().lower()
    if req not in ("auto", "nccl", "gloo"):
        raise ValueError(f"Unsupported ddp_backend {req!r}; expected auto, nccl, or gloo")

    if not dist.is_initialized():
        if req in ("gloo", "nccl"):
            use_backend = "gloo" if (req == "nccl" and not use_cuda) else req
            dist.init_process_group(backend=use_backend)
            active = use_backend
        else:
            if not use_cuda:
                dist.init_process_group(backend="gloo")
                active = "gloo"
            else:
                try:
                    dist.init_process_group(backend="nccl")
                    active = "nccl"
                except RuntimeError as exc:
                    if dist.is_initialized():
                        try:
                            dist.destroy_process_group()
                        except Exception:
                            pass
                    if rank == 0:
                        warnings.warn(
                            f"[dynamics_v4] NCCL init failed ({str(exc).splitlines()[0]}); "
                            "falling back to gloo.",
                            RuntimeWarning,
                            stacklevel=2,
                        )
                    dist.init_process_group(backend="gloo")
                    active = "gloo"
    else:
        active = dist.get_backend()

    return DDPContextV4(world_size, rank, local_rank, active, device)


def save_v4_checkpoint(
    path: Path | str,
    model: nn.Module,
    *,
    optimizer: Any = None,
    ema: ModelEMAV4 | None = None,
    step: int = 0,
    extra: Mapping[str, Any] | None = None,
) -> Path:
    """Atomically save a v4 dynamics checkpoint (unwrapping DDP / torch.compile)."""
    raw = _unwrap_model(model)
    assert isinstance(raw, IGNITEv4Model)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "format": "ignite_mast_v4",
        "step": int(step),
        "cfg": raw.cfg.to_dict(),
        "model": {k: v.detach().cpu() for k, v in raw.state_dict().items()},
    }
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    if ema is not None:
        payload["ema"] = ema.state_dict()
    if extra:
        payload["extra"] = dict(extra)
    tmp = p.with_name(f"{p.name}.{os.getpid()}.tmp")
    try:
        torch.save(payload, tmp)
        os.replace(tmp, p)
    finally:
        tmp.unlink(missing_ok=True)
    return p


def load_v4_checkpoint(
    path: Path | str,
    *,
    device: str | torch.device = "cpu",
    dropout: float | None = None,
    grad_ckpt_mode: str | None = None,
    use_ema: bool = False,
) -> tuple[IGNITEv4Model, IGNITEv4Config, dict[str, Any]]:
    """Load an ``IGNITEv4Model`` checkpoint saved by :func:`save_v4_checkpoint`."""
    ckpt = torch.load(Path(path), map_location="cpu", weights_only=False)
    cfg = IGNITEv4Config.from_dict(ckpt["cfg"])
    if dropout is not None:
        cfg = dataclasses.replace(cfg, dropout=float(dropout))
    if grad_ckpt_mode is not None:
        cfg = dataclasses.replace(cfg, grad_ckpt_mode=str(grad_ckpt_mode))
    model = IGNITEv4Model(cfg)
    if use_ema and isinstance(ckpt.get("ema"), Mapping) and ckpt["ema"].get("shadow"):
        sd = {k: v.to(dtype=model.state_dict()[k].dtype) for k, v in ckpt["ema"]["shadow"].items()}
        model.load_state_dict(sd, strict=True)
    else:
        model.load_state_dict(ckpt["model"], strict=True)
    return model.to(device), cfg, ckpt


def export_train_logs_and_metrics_v4(
    out_dir: Path | str,
    *,
    best_metric: str = "physical_rollout_composite",
) -> tuple[Path, Path]:
    """Synthesize ``train_log.csv`` and ``val_metrics.json`` atomically from ``loss_history.jsonl``."""
    run_dir = Path(out_dir)
    hist_path = run_dir / "loss_history.jsonl"
    csv_path = run_dir / "train_log.csv"
    metrics_path = run_dir / "val_metrics.json"
    if not hist_path.is_file():
        raise FileNotFoundError(f"Missing loss_history.jsonl in {run_dir}")

    records = [
        json.loads(line)
        for line in hist_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    by_step: dict[int, dict[str, Any]] = {}
    mod_set: set[str] = set()
    min_val_loss = float("inf")
    min_val_step: int | None = None
    latest_val: dict[str, Any] | None = None

    for rec in records:
        step = int(rec.get("step", 0))
        row = by_step.setdefault(step, {"step": step})
        for k in ("loss", "ce_loss", "z_loss", "term_loss", "lr", "ss", "grad_norm", "sec_per_step"):
            if k in rec and rec[k] is not None:
                row[k] = rec[k]
        if "val_loss" in rec and rec["val_loss"] is not None:
            row["val_loss"] = rec["val_loss"]
            row["gen_loss"] = rec.get("gen_loss")
            for m, v in (rec.get("val_permod") or {}).items():
                mod_set.add(str(m))
                row[f"masked_ce/{m}"] = v
            for m, v in (rec.get("gen_permod") or {}).items():
                mod_set.add(str(m))
                row[f"gen_ce/{m}"] = v
            vl = float(rec["val_loss"])
            if vl < min_val_loss:
                min_val_loss = vl
                min_val_step = step
            latest_val = rec

    mods = sorted(mod_set)
    columns = [
        "step",
        "loss",
        "ce_loss",
        "z_loss",
        "term_loss",
        "lr",
        "ss",
        "grad_norm",
        "sec_per_step",
        "val_loss",
        "gen_loss",
    ]
    columns.extend(f"masked_ce/{m}" for m in mods)
    columns.extend(f"gen_ce/{m}" for m in mods)

    tmp_csv = csv_path.with_name(f"{csv_path.name}.{os.getpid()}.tmp")
    try:
        with open(tmp_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=columns)
            writer.writeheader()
            for step in sorted(by_step):
                r = by_step[step]
                writer.writerow({c: r.get(c, "") for c in columns})
        os.replace(tmp_csv, csv_path)
    finally:
        tmp_csv.unlink(missing_ok=True)

    val_doc: dict[str, Any] = {
        "best_metric": str(best_metric),
        "min_val_loss": min_val_loss if min_val_step is not None else None,
        "min_val_loss_step": min_val_step,
    }
    if latest_val is not None:
        val_doc["step"] = int(latest_val.get("step", 0))
        val_doc["val_loss"] = float(latest_val["val_loss"])
        if latest_val.get("gen_loss") is not None:
            val_doc["gen_loss"] = float(latest_val["gen_loss"])
        masked_ce = {str(k): float(v) for k, v in (latest_val.get("val_permod") or {}).items()}
        gen_ce = {str(k): float(v) for k, v in (latest_val.get("gen_permod") or {}).items()}
        val_doc["masked_ce"] = masked_ce
        val_doc["gen_ce"] = gen_ce
        for m, v in masked_ce.items():
            val_doc[f"masked_ce/{m}"] = v
        for m, v in gen_ce.items():
            val_doc[f"gen_ce/{m}"] = v

    save_json_atomic(val_doc, metrics_path, indent=2)
    return csv_path, metrics_path
