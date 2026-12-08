"""IGNITE MAST v3 (5 ms) Phase-B dynamics backbone, soft two-bin loss, MaskGIT sampler, and training collator.

Key upgrades over MAST v2 (25 ms):
- Native 5 ms cadence (``DT_FRAME_S = 0.005``), 13 modalities (``527`` tokens/frame).
- ``SafeAttentionDispatch``: routes ``B <= 65535`` to FlashAttention-4 (when available) and
  ``B > 65535`` to ``F.scaled_dot_product_attention`` (eliminating v2's ``task_1-2`` CuTe 16-bit
  CUDA grid crash).
- ``TemporalRoPE``: 1D rotary position embedding parameterized by physical frame time
  ``t_sec = frame_idx * dt_s``, removing v2's learned ``frame_embed`` horizon cap.
- ``HistoryCacheV3``: dynamically growing KV cache storing RoPE-rotated temporal keys and values
  per block (supporting both standard and classifier-free-guided rollouts).
- Ordered-256 soft two-bin embeddings and exact log-softmax soft two-bin cross-entropy loss
  (zero dense ``(N, 257)`` one-hot allocation), plus deterministic expected-value rollout and
  K-seed independent generative rollout.
- Benchmark-matched training masker covering in-frame (``k0=0``), Markovian (``k0=1``),
  long-history (``k0 in [4, 60]``), structured modality-subset dropout, TokaMark-legal
  actuator-subset masking, CFG actuator dropout, and Group-5 inverse-control masking.
"""

from __future__ import annotations

import csv
import dataclasses
import json
import math
import os
import warnings
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
from torch import Tensor
from torch.utils.data import Dataset

from ... import attention as _attn

# ---------------------------------------------------------------------------
# Shared v3 contract constants (matches v3-data-codecs and v3-eval-metrics)
# ---------------------------------------------------------------------------

DT_FRAME_S: float = 0.005
TRAIN_FRAMES: int = 80
EVAL_ROLLOUT_FRAMES: int = 100
MAX_EVAL_FRAMES: int = 240

DEFAULT_V3_ROOT: Path = Path("/models/intermediate/mast/v3_5ms")
DEFAULT_CACHE_DIR: Path = DEFAULT_V3_ROOT / "cache"
DEFAULT_CODECS_DIR: Path = DEFAULT_V3_ROOT / "codecs"
DEFAULT_RUNS_DIR: Path = DEFAULT_V3_ROOT / "runs"
DEFAULT_EVAL_DIR: Path = DEFAULT_V3_ROOT / "eval"

D_ACT: int = 54
ACTUATOR_DIM: int = 2 * D_ACT  # 108 (54 standardized channels + 54 binary validity flags)

ORDERED_N_BINS: int = 256
ORDERED_MISSING_CODE: int = 256
ORDERED_VOCAB_SIZE: int = 257
ORDERED_MASK_ID: int = 257

CAMERA_MISSING_CODE: int = 1000
CAMERA_VOCAB_SIZE: int = 1001
CAMERA_MASK_ID: int = 1001

ORDERED_SOFT_MODALITIES: tuple[str, ...] = (
    "camera_rgb_stats",
    "efit_scalars",
    "efit_shape_psi",
    "thomson_te",
    "thomson_ne",
    "magnetics_slow",
    "actuators_out",
)
ORDERED_SOFT_SET: frozenset[str] = frozenset(ORDERED_SOFT_MODALITIES)

MISSING_CODE_BY_MODALITY: dict[str, int] = {
    "camera_rgb": CAMERA_MISSING_CODE,
    **{m: ORDERED_MISSING_CODE for m in ORDERED_SOFT_MODALITIES},
}

FA4_MAX_BATCH: int = 65535
_SAMPLE_CHUNK: int = 4096

# Exact Actuators v2/v3 channel indices (within 0..53; validity flags at index + 54).
# pf_active/coil_voltage: 41..44 = P1, P2, P4, P5 (45 = XPC_FA DRIVE, excluded from TokaMark).
# gas_injection/valve_voltage (starts at 8 in sorted 33-valve list):
#   BC11(8), BC5(9), G1(10), G10(11), G11(12), G12(13), G2(14), G3(15), G4(16), ...
TOKAMARK_ACTUATOR_INDICES: dict[str, tuple[int, ...]] = {
    "G1": (),
    "G2": (3, 41, 42, 43, 44),
    "G3_G4": (3, 7, 46, 47),
}
GROUP5_PF_INDICES: tuple[int, ...] = (41, 42, 43, 44)
GROUP5_VALVE_INDICES: tuple[int, ...] = (10, 14, 15, 16, 12, 13)  # G1, G2, G3, G4, G11, G12
# All gas-related actuator indices zeroed during Group-5 gas-valve inversion so future gas cannot leak
GROUP5_GAS_LEAK_INDICES: tuple[int, ...] = (5, 6, 7) + tuple(range(8, 41))


@dataclass(frozen=True)
class ModalitySpecV3:
    """One frozen codec's token layout in the MAST v3 5 ms frame."""

    name: str
    family: str
    n_tok: int
    codebook_size: int = 1000
    missing_code: int | None = None
    ordered_soft: bool = False

    @property
    def mask_id(self) -> int:
        """MaskGIT ``[MASK]`` token id (always ``codebook_size``)."""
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
    def from_dict(cls, doc: Mapping[str, Any]) -> ModalitySpecV3:
        name = str(doc["name"])
        mc = doc.get("missing_code", MISSING_CODE_BY_MODALITY.get(name))
        ordered = bool(doc.get("ordered_soft", name in ORDERED_SOFT_SET))
        return cls(
            name=name,
            family=str(doc["family"]),
            n_tok=int(doc["n_tok"]),
            codebook_size=int(doc["codebook_size"]),
            missing_code=None if mc is None else int(mc),
            ordered_soft=ordered,
        )


# Exact canonical 13 modalities: 527 tokens/frame
CANONICAL_MODALITIES_V3: tuple[ModalitySpecV3, ...] = (
    ModalitySpecV3("mirnov_omv", "spectro", 64, 1000, None, False),
    ModalitySpecV3("mirnov_cc", "spectro", 64, 1000, None, False),
    ModalitySpecV3("dalpha", "fastts", 10, 1000, None, False),
    ModalitySpecV3("sxr_upper", "fastts", 10, 1000, None, False),
    ModalitySpecV3("sxr_lower", "fastts", 10, 1000, None, False),
    ModalitySpecV3("camera_rgb", "video", 48, 1001, CAMERA_MISSING_CODE, False),
    ModalitySpecV3("camera_rgb_stats", "slowts", 2, 257, ORDERED_MISSING_CODE, True),
    ModalitySpecV3("efit_scalars", "slowts", 17, 257, ORDERED_MISSING_CODE, True),
    ModalitySpecV3("efit_shape_psi", "slowts", 80, 257, ORDERED_MISSING_CODE, True),
    ModalitySpecV3("thomson_te", "slowts", 32, 257, ORDERED_MISSING_CODE, True),
    ModalitySpecV3("thomson_ne", "slowts", 32, 257, ORDERED_MISSING_CODE, True),
    ModalitySpecV3("magnetics_slow", "slowts", 140, 257, ORDERED_MISSING_CODE, True),
    ModalitySpecV3("actuators_out", "slowts", 18, 257, ORDERED_MISSING_CODE, True),
)

TOKENS_PER_FRAME_V3: int = sum(m.n_tok for m in CANONICAL_MODALITIES_V3)  # 527

# Balanced default modality loss weights:
# Mirnov = 40%, FastTS = 18%, Slow + ActOut = 37%, Camera = 5% (total = 1.00).
DEFAULT_V3_MOD_WEIGHTS: dict[str, float] = {
    "mirnov_omv": 0.20,
    "mirnov_cc": 0.20,
    "dalpha": 0.06,
    "sxr_upper": 0.06,
    "sxr_lower": 0.06,
    "camera_rgb": 0.045,
    "camera_rgb_stats": 0.005,
    "efit_scalars": 0.06,
    "efit_shape_psi": 0.07,
    "thomson_te": 0.05,
    "thomson_ne": 0.05,
    "magnetics_slow": 0.08,
    "actuators_out": 0.06,
}

DEFAULT_PER_MODALITY_GUMBEL_V3: dict[str, float] = {
    "mirnov_omv": 3.0,
    "mirnov_cc": 3.0,
    "dalpha": 3.0,
    "sxr_upper": 3.0,
    "sxr_lower": 3.0,
    "camera_rgb": 3.0,
    "camera_rgb_stats": 1.0,
    "efit_scalars": 1.0,
    "efit_shape_psi": 1.0,
    "thomson_te": 1.0,
    "thomson_ne": 1.0,
    "magnetics_slow": 1.0,
    "actuators_out": 1.0,
}

# Structured TokaMark modality input subsets for benchmark-matched training dropout
TOKAMARK_INPUT_SUBSETS: tuple[tuple[str, ...], ...] = (
    ("magnetics_slow",),  # G1, G2, 3-3
    ("thomson_te", "thomson_ne"),  # 3-1
    ("thomson_te", "thomson_ne", "dalpha", "sxr_lower", "sxr_upper"),  # 3-2
    ("magnetics_slow", "dalpha", "sxr_lower", "sxr_upper", "mirnov_cc", "mirnov_omv"),  # 4-1, 4-3, 4-4, 4-5
    (
        "magnetics_slow",
        "dalpha",
        "sxr_lower",
        "sxr_upper",
        "mirnov_cc",
        "mirnov_omv",
        "thomson_te",
        "thomson_ne",
    ),  # 4-2
)


def _try_get_v3_actuator_indices() -> tuple[dict[str, tuple[int, ...]], tuple[int, ...]]:
    """Use ``v3.actuators`` index tables when available, else canonical fallbacks."""
    try:
        from . import actuators as v3_act

        tm = dict(getattr(v3_act, "TOKAMARK_ACTUATOR_INDICES", TOKAMARK_ACTUATOR_INDICES))
        g5 = tuple(getattr(v3_act, "GROUP5_VALVE_INDICES", GROUP5_VALVE_INDICES))
        return tm, g5
    except Exception:
        return TOKAMARK_ACTUATOR_INDICES, GROUP5_VALVE_INDICES


# ---------------------------------------------------------------------------
# SafeAttentionDispatch (fixes v2 task_1-2 CuTe 16-bit CUDA grid limit crash)
# ---------------------------------------------------------------------------


class SafeAttentionDispatch:
    """Safe attention dispatcher guarding FlashAttention-4 against 16-bit CUDA grid limits.

    Routes ``q`` with ``q.shape[0] <= FA4_MAX_BATCH`` (65535) to
    :func:`tokamak_foundation_model.ignite.attention.attention` when ``use_fa4(q)`` is True,
    and automatically falls back to :func:`torch.nn.functional.scaled_dot_product_attention`
    whenever ``q.shape[0] > 65535`` (or FA4 is unavailable/disabled).
    """

    MAX_FA4_BATCH: int = FA4_MAX_BATCH

    @classmethod
    def should_use_fa4(cls, q: Tensor) -> bool:
        """Return True iff FA4 is enabled, supported for ``q``, and ``q.shape[0] <= 65535``."""
        if int(q.shape[0]) > cls.MAX_FA4_BATCH:
            return False
        return bool(_attn.use_fa4(q))

    @classmethod
    def attention(cls, q: Tensor, k: Tensor, v: Tensor, causal: bool = False) -> Tensor:
        """Compute ``softmax(q k^T / sqrt(d)) v`` safely across arbitrary batch sizes."""
        if causal and q.shape[-2] != k.shape[-2]:
            raise ValueError(
                f"causal attention needs Lq == Lk, got {q.shape[-2]} and {k.shape[-2]}"
            )
        if cls.should_use_fa4(q):
            return _attn.attention(q, k, v, causal=causal)
        return F.scaled_dot_product_attention(q, k, v, is_causal=causal)

    def __call__(self, q: Tensor, k: Tensor, v: Tensor, causal: bool = False) -> Tensor:
        return self.attention(q, k, v, causal=causal)


def safe_attention(q: Tensor, k: Tensor, v: Tensor, causal: bool = False) -> Tensor:
    """Functional alias for :meth:`SafeAttentionDispatch.attention`."""
    return SafeAttentionDispatch.attention(q, k, v, causal=causal)


# ---------------------------------------------------------------------------
# TemporalRoPE (physical-time 1D Rotary Position Embedding)
# ---------------------------------------------------------------------------


def _rotate_half(x: Tensor) -> Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


class TemporalRoPE(nn.Module):
    """1D Rotary Position Embedding parameterized by physical frame time ``t_sec = frame_idx * dt_s``.

    Supports arbitrary sequence lengths ``F`` (no learned ``frame_embed`` cap) and exact
    ``frame_offset`` alignment for incremental :class:`HistoryCacheV3` rollouts.

    Parameters
    ----------
    head_dim : int
        Attention head dimension (must be even).
    base : float, default=10000.0
        RoPE geometric frequency base.
    dt_s : float, default=0.005
        Default physical frame step in seconds.
    t_ref_s : float, default=0.005
        Reference time unit in seconds so dimensionless phase position is ``t_sec / t_ref_s``.
    """

    def __init__(
        self,
        head_dim: int,
        base: float = 10000.0,
        dt_s: float = DT_FRAME_S,
        t_ref_s: float = DT_FRAME_S,
    ) -> None:
        super().__init__()
        if head_dim <= 0 or head_dim % 2 != 0:
            raise ValueError(f"TemporalRoPE requires positive even head_dim, got {head_dim}")
        if t_ref_s <= 0.0:
            raise ValueError(f"t_ref_s must be positive, got {t_ref_s}")
        self.head_dim = int(head_dim)
        self.base = float(base)
        self.dt_s = float(dt_s)
        self.t_ref_s = float(t_ref_s)
        inv_freq = 1.0 / (
            self.base ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _cos_sin(
        self,
        seq_len: int,
        *,
        device: torch.device,
        frame_offset: int = 0,
        dt_s: float | None = None,
        t_sec: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        if t_sec is None:
            step = self.dt_s if dt_s is None else float(dt_s)
            idx = torch.arange(
                int(frame_offset),
                int(frame_offset) + int(seq_len),
                device=device,
                dtype=torch.float32,
            )
            t_vals = idx * step
            pos = t_vals / self.t_ref_s  # (L,)
            freqs = torch.outer(pos, self.inv_freq.to(device=device, dtype=torch.float32))  # (L, D/2)
            emb = torch.cat([freqs, freqs], dim=-1)  # (L, D)
            return emb.cos().view(1, 1, seq_len, self.head_dim), emb.sin().view(
                1, 1, seq_len, self.head_dim
            )

        t_f = t_sec.to(device=device, dtype=torch.float32)
        pos = t_f / self.t_ref_s
        inv_f = self.inv_freq.to(device=device, dtype=torch.float32)
        if pos.ndim == 1:
            if pos.shape[0] != seq_len:
                raise ValueError(f"t_sec length {pos.shape[0]} != seq_len {seq_len}")
            freqs = torch.outer(pos, inv_f)
            emb = torch.cat([freqs, freqs], dim=-1)
            return emb.cos().view(1, 1, seq_len, self.head_dim), emb.sin().view(
                1, 1, seq_len, self.head_dim
            )
        if pos.ndim == 2:
            # (B, L) -> (B, 1, L, D)
            freqs = pos.unsqueeze(-1) * inv_f.view(1, 1, -1)
            emb = torch.cat([freqs, freqs], dim=-1)
            return emb.cos().unsqueeze(1), emb.sin().unsqueeze(1)
        raise ValueError(f"t_sec must be 1D or 2D, got shape {tuple(t_sec.shape)}")

    def apply_single(
        self,
        x: Tensor,
        *,
        frame_offset: int = 0,
        dt_s: float | None = None,
        t_sec: Tensor | None = None,
    ) -> Tensor:
        """Rotate ``x`` of shape ``(B, H, L, head_dim)`` in fp32 and cast back to ``x.dtype``."""
        seq_len = int(x.shape[-2])
        cos, sin = self._cos_sin(
            seq_len, device=x.device, frame_offset=frame_offset, dt_s=dt_s, t_sec=t_sec
        )
        xf = x.float()
        out = xf * cos + _rotate_half(xf) * sin
        return out.to(dtype=x.dtype)

    def apply(
        self,
        q: Tensor,
        k: Tensor,
        *,
        frame_offset: int = 0,
        dt_s: float | None = None,
        t_sec: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Rotate ``q`` and ``k`` of shape ``(B, H, L, head_dim)`` using identical frame times."""
        if q.shape[-2] == k.shape[-2]:
            cos, sin = self._cos_sin(
                int(q.shape[-2]),
                device=q.device,
                frame_offset=frame_offset,
                dt_s=dt_s,
                t_sec=t_sec,
            )
            qf, kf = q.float(), k.float()
            q_rot = (qf * cos + _rotate_half(qf) * sin).to(dtype=q.dtype)
            k_rot = (kf * cos + _rotate_half(kf) * sin).to(dtype=k.dtype)
            return q_rot, k_rot
        return (
            self.apply_single(q, frame_offset=frame_offset, dt_s=dt_s, t_sec=t_sec),
            self.apply_single(k, frame_offset=0, dt_s=dt_s, t_sec=None),
        )


# ---------------------------------------------------------------------------
# Soft two-bin cross-entropy loss (exact without allocating dense (N, 257))
# ---------------------------------------------------------------------------


def soft_two_bin_cross_entropy(
    logits: Tensor,
    lo: Tensor,
    w_hi: Tensor,
    *,
    missing_code: int = ORDERED_MISSING_CODE,
    label_smoothing: float = 0.0,
) -> tuple[Tensor, Tensor]:
    """Compute exact per-token soft two-bin cross-entropy in fp32 without dense one-hot allocation.

    At valid positions (``0 <= lo < missing_code``), target places mass ``(1 - w_hi)`` on ``lo``
    and ``w_hi`` on ``min(lo + 1, missing_code - 1)``. At missing positions (``lo == missing_code``),
    loss is zero and ``valid_mask`` is False so callers exclude missing targets from the denominator.

    Parameters
    ----------
    logits : Tensor of shape ``(N, V)`` (e.g. ``V = 257``)
    lo : LongTensor/IntTensor of shape ``(N,)``
    w_hi : Tensor of shape ``(N,)`` in ``[0, 1]``
    missing_code : int, default=256
    label_smoothing : float, default=0.0

    Returns
    -------
    loss_per_tok : FloatTensor of shape ``(N,)``
        Zero at missing positions.
    valid_mask : BoolTensor of shape ``(N,)``
        True where ``0 <= lo < missing_code``.
    """
    n_bins = int(missing_code)
    lo_l = lo.long()
    valid = (lo_l >= 0) & (lo_l < n_bins)
    lo_safe = lo_l.clamp(0, n_bins - 1)
    hi_safe = (lo_safe + 1).clamp_max(n_bins - 1)
    w = w_hi.float().clamp(0.0, 1.0)
    w = torch.where(lo_safe < (n_bins - 1), w, torch.zeros_like(w))

    log_p = F.log_softmax(logits.float(), dim=-1)
    lp_lo = log_p.gather(-1, lo_safe.unsqueeze(-1)).squeeze(-1)
    lp_hi = log_p.gather(-1, hi_safe.unsqueeze(-1)).squeeze(-1)
    ce = -((1.0 - w) * lp_lo + w * lp_hi)
    if label_smoothing > 0.0:
        eps = float(label_smoothing)
        smooth_nll = -log_p[:, :n_bins].mean(dim=-1)
        ce = (1.0 - eps) * ce + eps * smooth_nll
    ce = torch.where(valid, ce, torch.zeros_like(ce))
    return ce, valid


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class IGNITEv3Config:
    """Configuration for :class:`IGNITEv3Model` (5 ms native multi-modal dynamics backbone)."""

    modalities: tuple[ModalitySpecV3, ...] = CANONICAL_MODALITIES_V3
    d_model: int = 1024
    depth: int = 16
    n_heads: int = 16
    ffn_mult: int = 4
    dropout: float = 0.0
    grad_checkpointing: bool = True
    dt_s: float = DT_FRAME_S
    rope_base: float = 10000.0
    rope_t_ref_s: float = DT_FRAME_S
    actuator_dim: int = ACTUATOR_DIM
    act_cross_attn: bool = True
    maskgit_decode_steps: int = 10
    ss_ramp_final_frac: float = 0.75
    ss_ramp_steps: int = 2000
    train_frames: int = TRAIN_FRAMES
    eval_rollout_frames: int = EVAL_ROLLOUT_FRAMES
    max_eval_frames: int = MAX_EVAL_FRAMES
    fsq_levels: tuple[int, ...] = (8, 5, 5, 5)

    @classmethod
    def default_d1024(cls, **overrides: Any) -> IGNITEv3Config:
        """Production ~290M configuration (``d1024 x 16L x 16H``)."""
        cfg = cls(d_model=1024, depth=16, n_heads=16)
        return dataclasses.replace(cfg, **overrides) if overrides else cfg

    @classmethod
    def smoke_d512(cls, **overrides: Any) -> IGNITEv3Config:
        """Compact ~58M configuration (``d512 x 12L x 8H``) for smoke runs and ablations."""
        cfg = cls(d_model=512, depth=12, n_heads=8)
        return dataclasses.replace(cfg, **overrides) if overrides else cfg

    @property
    def n_modalities(self) -> int:
        return len(self.modalities)

    @property
    def tokens_per_frame(self) -> int:
        return sum(m.n_tok for m in self.modalities)

    def modality_token_slices(self) -> list[tuple[int, int]]:
        out: list[tuple[int, int]] = []
        off = 0
        for m in self.modalities:
            out.append((off, off + m.n_tok))
            off += m.n_tok
        return out

    def modality_map(self) -> dict[str, ModalitySpecV3]:
        return {m.name: m for m in self.modalities}

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["modalities"] = [m.to_dict() for m in self.modalities]
        d["fsq_levels"] = list(self.fsq_levels)
        return d

    @classmethod
    def from_dict(cls, doc: Mapping[str, Any]) -> IGNITEv3Config:
        raw = dict(doc)
        mods = tuple(
            m if isinstance(m, ModalitySpecV3) else ModalitySpecV3.from_dict(m)
            for m in raw["modalities"]
        )
        raw["modalities"] = mods
        if "fsq_levels" in raw:
            raw["fsq_levels"] = tuple(int(x) for x in raw["fsq_levels"])
        known_fields = {f.name for f in dataclasses.fields(cls)}
        filtered = {k: v for k, v in raw.items() if k in known_fields}
        return cls(**filtered)


# ---------------------------------------------------------------------------
# Tokenizer, Attention, Transformer Blocks & Dynamic HistoryCacheV3
# ---------------------------------------------------------------------------


class FrameTokenizerV3(nn.Module):
    """Per-modality embeddings (with ordered-256 soft interpolation) and output classifier heads.

    Unlike v2's ``FrameTokenizer``, there is NO learned ``frame_embed``; temporal position is
    carried entirely by :class:`TemporalRoPE` so arbitrary rollout horizons work seamlessly.
    """

    def __init__(self, cfg: IGNITEv3Config) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.code_embed = nn.ModuleDict(
            {m.name: nn.Embedding(m.codebook_size + 1, d) for m in cfg.modalities}
        )
        self.pos_embed = nn.ModuleDict(
            {m.name: nn.Embedding(m.n_tok, d) for m in cfg.modalities}
        )
        self.modality_embed = nn.Embedding(cfg.n_modalities, d)
        self.heads = nn.ModuleDict(
            {m.name: nn.Linear(d, m.codebook_size) for m in cfg.modalities}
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
        """Embed one modality's codes, applying soft two-bin interpolation when provided."""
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
        """Embed all canonical modalities to ``(B, F, tokens_per_frame, d_model)``."""
        missing = {m.name for m in self.cfg.modalities} - set(codes)
        if missing:
            raise ValueError(f"FrameTokenizerV3.embed_codes: missing modalities {sorted(missing)}")
        ref = codes[self.cfg.modalities[0].name]
        b, n_frames = int(ref.shape[0]), int(ref.shape[1])
        device = ref.device
        out_parts: list[Tensor] = []
        for m in self.cfg.modalities:
            mod_codes = codes[m.name]
            if mod_codes.shape[:2] != (b, n_frames) or mod_codes.shape[2] != m.n_tok:
                raise ValueError(
                    f"{m.name}: expected (B={b}, F={n_frames}, {m.n_tok}); "
                    f"got {tuple(mod_codes.shape)}"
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

    def _check_tokens(self, h: Tensor, where: str) -> None:
        if h.shape[2] != self.cfg.tokens_per_frame:
            raise ValueError(
                f"{where}: expected {self.cfg.tokens_per_frame} tokens, got {h.shape[2]}"
            )

    def logits(self, h: Tensor) -> dict[str, Tensor]:
        self._check_tokens(h, "logits")
        return {
            m.name: self.heads[m.name](h[:, :, s:e, :])
            for (s, e), m in zip(self.cfg.modality_token_slices(), self.cfg.modalities)
        }

    def masked_logits(self, h: Tensor, mask: Mapping[str, Tensor]) -> dict[str, Tensor]:
        self._check_tokens(h, "masked_logits")
        return {
            m.name: self.heads[m.name](h[:, :, s:e, :][mask[m.name]])
            for (s, e), m in zip(self.cfg.modality_token_slices(), self.cfg.modalities)
        }

    def logits_last(self, h: Tensor) -> dict[str, Tensor]:
        self._check_tokens(h, "logits_last")
        last = h[:, -1]
        return {
            m.name: self.heads[m.name](last[:, s:e, :])
            for (s, e), m in zip(self.cfg.modality_token_slices(), self.cfg.modalities)
        }


class _SafeMHA(nn.Module):
    """Multi-head self-attention with :class:`SafeAttentionDispatch` and optional :class:`TemporalRoPE`."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        *,
        causal: bool,
        dropout: float = 0.0,
        rope: TemporalRoPE | None = None,
    ) -> None:
        super().__init__()
        if d_model % n_heads:
            raise ValueError(f"d_model {d_model} not divisible by n_heads {n_heads}")
        self.n_heads = int(n_heads)
        self.head_dim = d_model // n_heads
        self.causal = bool(causal)
        self.dropout = float(dropout)
        self.rope = rope
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.attn_drop = nn.Dropout(dropout)

    def _project(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        b, length, _d = x.shape
        qkv = self.qkv(x).reshape(b, length, 3, self.n_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        return qkv[0], qkv[1], qkv[2]

    def _output(self, attended: Tensor, shape: torch.Size) -> Tensor:
        return self.attn_drop(self.proj(attended.transpose(1, 2).reshape(shape)))

    def forward(
        self,
        x: Tensor,
        *,
        frame_offset: int = 0,
        dt_s: float | None = None,
        t_sec: Tensor | None = None,
        causal_override: bool | None = None,
    ) -> Tensor:
        if x.shape[1] == 1 and not torch.is_grad_enabled():
            # Exact mathematical identity for L_q = L_kv = 1 self-attention: softmax(q k^T / sqrt(d)) == 1 -> out = proj(v)
            if isinstance(self.qkv, nn.Linear) and self.qkv.bias is None:
                d = self.qkv.in_features
                v = F.linear(x, self.qkv.weight[2 * d : 3 * d])
            else:
                v = self.qkv(x).chunk(3, dim=-1)[2]
            return self.attn_drop(self.proj(v))
        q, k, v = self._project(x)
        if self.rope is not None:
            q, k = self.rope.apply(q, k, frame_offset=frame_offset, dt_s=dt_s, t_sec=t_sec)
        use_causal = self.causal if causal_override is None else bool(causal_override)
        attended = SafeAttentionDispatch.attention(q, k, v, causal=use_causal)
        return self._output(attended, x.shape)


class _FFN(nn.Module):
    def __init__(self, d_model: int, mult: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, mult * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mult * d_model, d_model),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class ActuatorCrossAttentionV3(nn.Module):
    """Per-token cross-attention from frame tokens to individual actuator channels (SafeAttentionDispatch)."""

    def __init__(self, cfg: IGNITEv3Config) -> None:
        super().__init__()
        d = cfg.d_model
        self.n_act = int(cfg.actuator_dim)
        self.n_head = max(1, cfg.n_heads // 2)
        if d % self.n_head != 0:
            self.n_head = cfg.n_heads
        self.chan_val = nn.Linear(1, d)
        self.chan_id = nn.Parameter(torch.randn(self.n_act, d) * 0.02)
        self.q = nn.Linear(d, d, bias=False)
        self.kv = nn.Linear(d, 2 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        nn.init.zeros_(self.o.weight)
        self.qn = nn.LayerNorm(d)
        self.kn = nn.LayerNorm(d)

    def forward(self, x: Tensor, actuators: Tensor) -> Tensor:
        b, n_frames, n_tok, d = x.shape
        channels = self.chan_val(actuators.unsqueeze(-1)) + self.chan_id.view(
            1, 1, self.n_act, d
        )
        channels = self.kn(channels)
        k, v = self.kv(channels).chunk(2, dim=-1)
        q = self.q(self.qn(x))
        nh = self.n_head
        hd = d // nh
        q = q.reshape(b * n_frames, n_tok, nh, hd).transpose(1, 2)
        k = k.reshape(b * n_frames, self.n_act, nh, hd).transpose(1, 2)
        v = v.reshape(b * n_frames, self.n_act, nh, hd).transpose(1, 2)
        attended = SafeAttentionDispatch.attention(q, k, v, causal=False)
        return self.o(attended.transpose(1, 2).reshape(b, n_frames, n_tok, d))


class FactorizedSTBlockV3(nn.Module):
    """Spatial self-attention, causal RoPE temporal self-attention, then pre-norm FFN."""

    def __init__(self, cfg: IGNITEv3Config, rope: TemporalRoPE) -> None:
        super().__init__()
        d, h = cfg.d_model, cfg.n_heads
        self.sn = nn.LayerNorm(d)
        self.spatial = _SafeMHA(d, h, causal=False, dropout=cfg.dropout, rope=None)
        self.tn = nn.LayerNorm(d)
        self.temporal = _SafeMHA(d, h, causal=True, dropout=cfg.dropout, rope=rope)
        self.fn = nn.LayerNorm(d)
        self.ffn = _FFN(d, cfg.ffn_mult, cfg.dropout)

    def forward(
        self,
        x: Tensor,
        *,
        frame_offset: int = 0,
        dt_s: float | None = None,
        t_sec: Tensor | None = None,
        temporal_causal: bool | None = None,
    ) -> Tensor:
        b, n_frames, n_tok, d = x.shape
        per_frame = x.reshape(b * n_frames, n_tok, d)
        per_frame = per_frame + self.spatial(self.sn(per_frame))
        x = per_frame.reshape(b, n_frames, n_tok, d)

        per_token = x.permute(0, 2, 1, 3).reshape(b * n_tok, n_frames, d)
        t_exp = t_sec
        if t_sec is not None and t_sec.ndim == 2:
            t_exp = t_sec.repeat_interleave(n_tok, dim=0)
        per_token = per_token + self.temporal(
            self.tn(per_token),
            frame_offset=frame_offset,
            dt_s=dt_s,
            t_sec=t_exp,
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
        frame_offset: int = 0,
        dt_s: float | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Run the block and return RoPE-rotated temporal keys and raw values for caching."""
        b, n_frames, n_tok, d = x.shape
        per_frame = x.reshape(b * n_frames, n_tok, d)
        per_frame = per_frame + self.spatial(self.sn(per_frame))
        x = per_frame.reshape(b, n_frames, n_tok, d)

        per_token = x.permute(0, 2, 1, 3).reshape(b * n_tok, n_frames, d)
        q, k, v = self.temporal._project(self.tn(per_token))
        assert self.temporal.rope is not None
        q_rot, k_rot = self.temporal.rope.apply(q, k, frame_offset=frame_offset, dt_s=dt_s)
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
        dt_s: float | None = None,
        cache_k_buf: Tensor | None = None,
        cache_v_buf: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Run one new frame ``(B, 1, N, d)`` attending to RoPE-rotated ``past_k, past_v`` and self.

        When ``cache_k_buf`` and ``cache_v_buf`` (preallocated ``(B*N, H, cap, D)`` buffers with
        ``cap > frame_offset``) are supplied, ``(k_rot, v)`` is written directly into slot
        ``frame_offset`` in place and attended via zero-copy slices ``[:, :, :frame_offset + 1]``,
        avoiding an ``O(L)`` ``torch.cat`` HBM copy at every block and MaskGIT step.
        """
        b, _fr, n_tok, d = x.shape
        per_frame = x.reshape(b, n_tok, d)
        per_frame = per_frame + self.spatial(self.sn(per_frame))
        per_token = per_frame.reshape(b * n_tok, 1, d)

        q, k, v = self.temporal._project(self.tn(per_token))
        assert self.temporal.rope is not None
        q_rot, k_rot = self.temporal.rope.apply(q, k, frame_offset=frame_offset, dt_s=dt_s)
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
            # Chunk along batch dim to keep FA4 active when B*N > 65535 (avoids 14x slower SDPA)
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


class HistoryCacheV3:
    """Dynamically growing per-block temporal KV cache storing RoPE-rotated keys and values."""

    def __init__(
        self,
        keys: list[Tensor],
        values: list[Tensor],
        length: int,
        *,
        dt_s: float = DT_FRAME_S,
        act_null: Tensor | None = None,
    ) -> None:
        self.keys = keys
        self.values = values
        self.length = int(length)
        self.dt_s = float(dt_s)
        self.act_null = act_null

    @property
    def capacity(self) -> int:
        if not self.keys:
            return 0
        return int(self.keys[0].shape[2])

    def ensure_capacity(self, needed: int) -> None:
        """Grow preallocated buffers dynamically if ``needed > capacity``."""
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

    def past(self, block: int) -> tuple[Tensor | None, Tensor | None]:
        """Return ``(past_k, past_v)`` for ``block`` over committed frames ``0..length-1``."""
        if not self.keys or self.length == 0:
            return None, None
        n = self.length
        return self.keys[block][:, :, :n], self.values[block][:, :, :n]


# ---------------------------------------------------------------------------
# Rollout result containers & helpers
# ---------------------------------------------------------------------------


@dataclass
class RolloutSamplesResult:
    """Container for K independent sampled code trajectories + optional ordered-256 probabilities."""

    codes: dict[str, Tensor]  # mod -> (K, B, K0 + n_predict, n_tok) LongTensor
    ordered_probs: dict[str, Tensor] | None = None  # mod -> (K, B, K0 + n_predict, n_tok, 256)


@dataclass
class ExpectedValueRolloutResult:
    """Container for deterministic expected-value rollout outputs."""

    codes: dict[str, Tensor]  # mod -> (B, K0 + n_predict, n_tok) LongTensor
    soft_hi_weight: dict[str, Tensor]  # ordered mod -> (B, K0 + n_predict, n_tok) FloatTensor
    ordered_probs: dict[str, Tensor]  # ordered mod -> (B, K0 + n_predict, n_tok, 256) FloatTensor


def _cosine_keep_fractions(n_steps: int) -> list[float]:
    steps = max(1, int(n_steps))
    return [math.cos(math.pi / 2.0 * (i + 1) / steps) for i in range(steps)]


def _sample_categorical(
    logits: Tensor, temperature: float, generator: torch.Generator | None
) -> tuple[Tensor, Tensor]:
    """Sample ``(B, n_tok)`` discrete codes and their probabilities in fp32."""
    lf = logits.float()
    if temperature <= 0.0:
        probs = lf.softmax(dim=-1)
        codes = lf.argmax(dim=-1)
        conf = probs.gather(-1, codes.unsqueeze(-1)).squeeze(-1)
        return codes, conf
    probs = (lf / max(float(temperature), 1e-6)).softmax(dim=-1)
    # Guard against numerical edge cases where all entries were -inf without GPU->CPU sync
    probs = torch.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0)
    row_sum = probs.sum(dim=-1, keepdim=True)
    probs = torch.where(
        row_sum > 0.0,
        probs / row_sum.clamp_min(1e-12),
        torch.full_like(probs, 1.0 / probs.shape[-1]),
    )
    flat_p = probs.reshape(-1, probs.shape[-1])
    codes = torch.multinomial(flat_p, 1, generator=generator).reshape(probs.shape[:-1])
    conf = probs.gather(-1, codes.unsqueeze(-1)).squeeze(-1)
    return codes, conf


def _sample_categorical_flat(logits: Tensor, generator: torch.Generator | None) -> Tensor:
    """Chunked temperature-1 categorical sampling for ``(N, vocab)`` logits."""
    n = int(logits.shape[0])
    out = torch.empty(n, dtype=torch.long, device=logits.device)
    for s in range(0, n, _SAMPLE_CHUNK):
        e = s + _SAMPLE_CHUNK
        probs = logits[s:e].float().softmax(dim=-1)
        out[s:e] = torch.multinomial(probs, 1, generator=generator).squeeze(-1)
    return out


def _ordered_probs_from_soft_pair(lo: Tensor, w_hi: Tensor) -> Tensor:
    """Convert ``(lo, w_hi)`` on seed frames to exact 256-bin distribution ``(..., 256)``."""
    shape = lo.shape
    probs = torch.zeros((*shape, ORDERED_N_BINS), device=lo.device, dtype=torch.float32)
    lo_l = lo.long()
    valid = (lo_l >= 0) & (lo_l < ORDERED_N_BINS)
    lo_safe = lo_l.clamp(0, ORDERED_N_BINS - 1)
    hi_safe = (lo_safe + 1).clamp_max(ORDERED_N_BINS - 1)
    w = w_hi.float().clamp(0.0, 1.0)
    w = torch.where(lo_safe < (ORDERED_N_BINS - 1), w, torch.zeros_like(w))
    w_lo = torch.where(valid, 1.0 - w, torch.zeros_like(w))
    w_hi_v = torch.where(valid, w, torch.zeros_like(w))
    probs.scatter_add_(-1, lo_safe.unsqueeze(-1), w_lo.unsqueeze(-1))
    probs.scatter_add_(-1, hi_safe.unsqueeze(-1), w_hi_v.unsqueeze(-1))
    return probs


# ---------------------------------------------------------------------------
# Benchmark-Matched Training Masker
# ---------------------------------------------------------------------------


@dataclass
class V3MaskConfig:
    """Probabilities for benchmark-matched training masking in MAST v3."""

    p_k0_zero: float = 0.15  # in-frame cross-modal reconstruction (Group 1)
    p_k0_one: float = 0.25  # 5 ms Markovian seed (Groups 2, 3-1, 3-2, 5-1, 5-3)
    # Remaining (0.60): k0 ~ Uniform[k0_hist_min, min(k0_hist_max, F-1)]
    k0_hist_min: int = 4
    k0_hist_max: int = 60
    p_mod_subset_drop: float = 0.30  # structured modality-subset dropout
    p_act_subset_mask: float = 0.30  # TokaMark-legal actuator-subset masking
    act_drop_p: float = 0.10  # full actuator dropout for CFG
    p_group5_inverse: float = 0.10  # Group-5 inverse-control masking
    label_smoothing: float = 0.0


@dataclass
class V3MaskedBatch:
    """Outputs of :func:`sample_v3_training_masks`."""

    masked_codes: dict[str, Tensor]
    masked_soft_hi_weight: dict[str, Tensor]
    target_mask: dict[str, Tensor]  # BoolTensor (B, F, n_tok) scored positions
    actuators: Tensor  # (B, F, 108) with legal subset masking applied
    act_null: Tensor  # BoolTensor (B,) CFG unconditional flag
    k0_per_sample: Tensor  # LongTensor (B,)
    regime: list[str]  # per-sample tag: "k0_0", "k0_1", "k0_hist", "group5_inv"


def sample_v3_training_masks(
    codes: Mapping[str, Tensor],
    actuators: Tensor,
    cfg: IGNITEv3Config,
    *,
    soft_hi_weight: Mapping[str, Tensor] | None = None,
    mask_cfg: V3MaskConfig | None = None,
    generator: torch.Generator | None = None,
    ratio_override: float | None = None,
    history_frames_override: int | None = None,
) -> V3MaskedBatch:
    """Construct benchmark-matched masks, modality/actuator dropouts, and Group-5 inverse masks.

    Parameters
    ----------
    codes : dict[str, Tensor]
        Real codes ``(B, F, n_tok)`` for every modality in ``cfg.modalities``.
    actuators : Tensor
        Real actuators ``(B, F, actuator_dim)``.
    cfg : IGNITEv3Config
        Model configuration.
    soft_hi_weight : dict[str, Tensor], optional
        Soft two-bin weights ``(B, F, n_tok)`` for ordered modalities.
    mask_cfg : V3MaskConfig, optional
        Masking probabilities; defaults to :class:`V3MaskConfig`.
    generator : torch.Generator, optional
        Deterministic RNG.
    ratio_override : float, optional
        If provided, disables random regime/dropout augmentations and applies a fixed mask ratio
        (for deterministic validation protocols).
    history_frames_override : int, optional
        If provided (with ``ratio_override``), keeps leading ``history_frames_override`` frames
        unmasked and unscored.
    """
    mcfg = mask_cfg or V3MaskConfig()
    ref = codes[cfg.modalities[0].name]
    b, n_frames = int(ref.shape[0]), int(ref.shape[1])
    device = ref.device
    mod_names = [m.name for m in cfg.modalities]
    mod_set = set(mod_names)

    acts_out = actuators.clone()
    act_null = torch.zeros(b, dtype=torch.bool, device=device)
    k0_vec = torch.zeros(b, dtype=torch.long, device=device)
    regime: list[str] = ["fixed"] * b

    # Simple deterministic validation path when ratio_override is specified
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
            # Ensure at least 1 masked token per non-history frame
            no_tgt = (~mm.any(dim=-1, keepdim=True)) & (~in_hist)
            if bool(no_tgt.any()):
                mm = mm.clone()
                mm[:, :, :1] = mm[:, :, :1] | no_tgt
            masked_codes[m.name] = torch.where(mm, torch.full_like(c, m.mask_id), c)
            target_mask[m.name] = mm
            if m.ordered_soft and soft_hi_weight is not None and m.name in soft_hi_weight:
                w = soft_hi_weight[m.name]
                masked_soft[m.name] = torch.where(mm, torch.zeros_like(w), w)
        return V3MaskedBatch(
            masked_codes=masked_codes,
            masked_soft_hi_weight=masked_soft,
            target_mask=target_mask,
            actuators=acts_out,
            act_null=act_null,
            k0_per_sample=k0_vec,
            regime=regime,
        )

    tm_act_indices, g5_valve_indices = _try_get_v3_actuator_indices()
    d_act = acts_out.shape[-1] // 2

    # Per-sample draws on CPU or device for clean deterministic indexing
    u_regime = torch.rand(b, generator=generator, device=device)
    u_g5 = torch.rand(b, generator=generator, device=device)
    u_mod_drop = torch.rand(b, generator=generator, device=device)
    u_act_sub = torch.rand(b, generator=generator, device=device)
    u_act_null = torch.rand(b, generator=generator, device=device)
    act_null = u_act_null < float(mcfg.act_drop_p)

    # Cosine mask ratio per (B, F) for target frames
    u_cos = torch.rand((b, n_frames), generator=generator, device=device)
    cos_ratio = torch.cos(0.5 * math.pi * (1.0 - u_cos)).clamp(1e-3, 1.0)
    # Bias rollout-style target frames slightly toward high mask ratio (full-frame unmasking)
    u_full = torch.rand((b, n_frames), generator=generator, device=device)
    frame_ratio = torch.where(u_full < 0.20, torch.ones_like(cos_ratio), cos_ratio)

    # Pre-allocate per-modality boolean masks:
    # - input_hide[m]: True -> replaced by [MASK] in input
    # - target_mask[m]: True -> scored in loss (and also replaced by [MASK] in input)
    input_hide: dict[str, Tensor] = {
        m.name: torch.zeros((b, n_frames, m.n_tok), dtype=torch.bool, device=device)
        for m in cfg.modalities
    }
    target_mask: dict[str, Tensor] = {
        m.name: torch.zeros((b, n_frames, m.n_tok), dtype=torch.bool, device=device)
        for m in cfg.modalities
    }

    hist_lo = min(int(mcfg.k0_hist_min), max(1, n_frames - 1))
    hist_hi = min(int(mcfg.k0_hist_max), max(hist_lo, n_frames - 1))

    # Draw integer helpers deterministically
    def _rand_int(low: int, high_excl: int) -> int:
        if high_excl <= low:
            return low
        return int(torch.randint(low, high_excl, (1,), generator=generator, device=device).item())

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

    for bi in range(b):
        is_g5 = (
            float(u_g5[bi].item()) < float(mcfg.p_group5_inverse)
            and n_frames >= 2
            and "actuators_out" in mod_set
        )
        if is_g5:
            regime[bi] = "group5_inv"
            # Pick among G5-1 (5ms hist -> PF voltage), G5-2 (long hist -> gas valves via Thomson ne),
            # and G5-3 (5ms hist -> gas valves via D-alpha)
            variant = _rand_int(0, 3)
            if variant == 0:
                k0 = 1
                obs_future = [m for m in ("magnetics_slow", "efit_shape_psi") if m in mod_set]
                if not obs_future:
                    obs_future = [mod_names[0]]
                # Keep history PF voltages legal, strictly zero future PF voltages so they cannot leak
                _zero_act_channels(bi, GROUP5_PF_INDICES, f_start=k0)
            elif variant == 1:
                k0 = min(max(1, _rand_int(min(10, n_frames - 1), min(31, n_frames))), n_frames - 1)
                obs_future = [m for m in ("thomson_ne",) if m in mod_set] or [mod_names[0]]
                _zero_act_channels(bi, set(GROUP5_GAS_LEAK_INDICES) | set(g5_valve_indices), f_start=k0)
            else:
                k0 = 1
                obs_future = [m for m in ("dalpha",) if m in mod_set] or [mod_names[0]]
                _zero_act_channels(bi, set(GROUP5_GAS_LEAK_INDICES) | set(g5_valve_indices), f_start=k0)
            k0_vec[bi] = k0

            # Future frames k0..F-1: observed diagnostics stay VISIBLE; actuators_out is MASKED target;
            # other unobserved modalities are hidden (blind) in future frames.
            obs_set = set(obs_future)
            for m in cfg.modalities:
                if m.name == "actuators_out":
                    # Cosine or full mask on future actuators_out tokens
                    draw = torch.rand((n_frames - k0, m.n_tok), generator=generator, device=device)
                    r_f = frame_ratio[bi, k0:].unsqueeze(-1)
                    mm = draw < r_f
                    # Ensure at least half/one token per frame is targeted
                    no_t = ~mm.any(dim=-1, keepdim=True)
                    if bool(no_t.any()):
                        mm[:, :1] = mm[:, :1] | no_t
                    input_hide[m.name][bi, k0:] = mm
                    target_mask[m.name][bi, k0:] = mm
                elif m.name in obs_set:
                    # Keep future observed diagnostic visible so model inverts control from it
                    pass
                else:
                    # Hide unrelated future modalities (and optionally mask them in seed too)
                    input_hide[m.name][bi, k0:] = True
            continue

        # Standard k0 regime selection: 15% k0=0, 25% k0=1, 60% Uniform[4, 60]
        rv = float(u_regime[bi].item())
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

        # Apply TokaMark-legal actuator-subset masking (30%)
        if float(u_act_sub[bi].item()) < float(mcfg.p_act_subset_mask) and not bool(act_null[bi]):
            if k0 == 0:
                _mask_act_channels(bi, tm_act_indices.get("G1", ()))
            else:
                pick = _rand_int(0, 3)
                if pick == 0:
                    _mask_act_channels(bi, tm_act_indices.get("G1", ()))
                elif pick == 1:
                    _mask_act_channels(bi, tm_act_indices.get("G2", (3, 41, 42, 43, 44)))
                else:
                    _mask_act_channels(bi, tm_act_indices.get("G3_G4", (3, 7, 46, 47)))

        if k0 == 0:
            # In-frame cross-modal reconstruction (Group 1 & random cross-modal subsets):
            # Keep a non-empty subset of source modalities visible across frames; mask targets!
            if "magnetics_slow" in mod_set and _rand_int(0, 2) == 0:
                visible_mods = {"magnetics_slow"}
            else:
                # Choose random non-empty subset (1 .. len-1)
                n_vis = _rand_int(1, max(2, len(mod_names)))
                perm = torch.randperm(len(mod_names), generator=generator, device=device).tolist()
                visible_mods = {mod_names[idx] for idx in perm[:n_vis]}

            for m in cfg.modalities:
                if m.name in visible_mods:
                    # Keep source modality visible so cross-modal inference is well-posed
                    continue
                draw = torch.rand((n_frames, m.n_tok), generator=generator, device=device)
                r_f = frame_ratio[bi].unsqueeze(-1)
                mm = draw < r_f
                no_t = ~mm.any(dim=-1, keepdim=True)
                if bool(no_t.any()):
                    mm[:, :1] = mm[:, :1] | no_t
                input_hide[m.name][bi] = mm
                target_mask[m.name][bi] = mm
            continue

        # k0 >= 1: seed frames 0..k0-1, prediction frames k0..F-1
        # Structured modality-subset dropout (30%) on seed frames
        dropped_seed_mods: set[str] = set()
        if float(u_mod_drop[bi].item()) < float(mcfg.p_mod_subset_drop):
            valid_subsets = [
                tuple(x for x in sub if x in mod_set)
                for sub in TOKAMARK_INPUT_SUBSETS
                if any(x in mod_set for x in sub)
            ]
            if valid_subsets and _rand_int(0, 4) < 3:
                keep_sub = set(valid_subsets[_rand_int(0, len(valid_subsets))])
            else:
                n_keep = _rand_int(1, max(2, len(mod_names)))
                perm = torch.randperm(len(mod_names), generator=generator, device=device).tolist()
                keep_sub = {mod_names[idx] for idx in perm[:n_keep]}
            dropped_seed_mods = mod_set - keep_sub

        for m in cfg.modalities:
            if m.name in dropped_seed_mods:
                input_hide[m.name][bi, :k0] = True
            # Target frames k0..F-1: cosine / rollout-ladder masking
            if k0 < n_frames:
                draw = torch.rand((n_frames - k0, m.n_tok), generator=generator, device=device)
                r_f = frame_ratio[bi, k0:].unsqueeze(-1)
                mm = draw < r_f
                no_t = ~mm.any(dim=-1, keepdim=True)
                if bool(no_t.any()):
                    mm[:, :1] = mm[:, :1] | no_t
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

    return V3MaskedBatch(
        masked_codes=masked_codes_out,
        masked_soft_hi_weight=masked_soft_out,
        target_mask=target_mask,
        actuators=acts_out,
        act_null=act_null,
        k0_per_sample=k0_vec,
        regime=regime,
    )


# ---------------------------------------------------------------------------
# IGNITEv3Model
# ---------------------------------------------------------------------------


class IGNITEv3Model(nn.Module):
    """IGNITE MAST v3 5 ms factorized ST-Transformer world model with RoPE, soft two-bin I/O, and MaskGIT."""

    def __init__(self, cfg: IGNITEv3Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok = FrameTokenizerV3(cfg)
        self.act_embed = nn.Linear(cfg.actuator_dim, cfg.d_model)
        self.act_cross = ActuatorCrossAttentionV3(cfg) if cfg.act_cross_attn else None
        self.rope = TemporalRoPE(
            head_dim=cfg.d_model // cfg.n_heads,
            base=cfg.rope_base,
            dt_s=cfg.dt_s,
            t_ref_s=cfg.rope_t_ref_s,
        )
        self.blocks = nn.ModuleList([FactorizedSTBlockV3(cfg, self.rope) for _ in range(cfg.depth)])
        self.out_norm = nn.LayerNorm(cfg.d_model)

    def embed_codes(
        self,
        codes: Mapping[str, Tensor],
        soft_hi_weight: Mapping[str, Tensor] | None = None,
    ) -> Tensor:
        """Embed discrete or soft two-bin codes into ``(B, F, tokens_per_frame, d_model)``."""
        return self.tok.embed_codes(codes, soft_hi_weight=soft_hi_weight)

    def _embed_with_actuators(
        self,
        codes: Mapping[str, Tensor],
        actuators: Tensor,
        act_null: Tensor | None = None,
        soft_hi_weight: Mapping[str, Tensor] | None = None,
    ) -> Tensor:
        x = self.embed_codes(codes, soft_hi_weight=soft_hi_weight)
        b, n_frames, _n_tok, _d = x.shape
        if actuators.shape != (b, n_frames, self.cfg.actuator_dim):
            raise ValueError(
                f"actuators expected {(b, n_frames, self.cfg.actuator_dim)}; "
                f"got {tuple(actuators.shape)}"
            )
        act_in = actuators.to(device=x.device, dtype=x.dtype)
        conditioning = self.act_embed(act_in).unsqueeze(2)
        if self.act_cross is not None:
            conditioning = conditioning + self.act_cross(x, act_in)
        if act_null is not None:
            keep = (~act_null.to(device=x.device, dtype=torch.bool)).to(x.dtype).view(b, 1, 1, 1)
            conditioning = conditioning * keep
        return x + conditioning

    def _checkpointed(
        self,
        block: FactorizedSTBlockV3,
        recompute: bool,
        x: Tensor,
        frame_offset: int,
        dt_s: float | None,
        t_sec: Tensor | None,
        temporal_causal: bool = True,
    ) -> Tensor:
        if not recompute:
            return block(
                x,
                frame_offset=frame_offset,
                dt_s=dt_s,
                t_sec=t_sec,
                temporal_causal=temporal_causal,
            )

        def _fn(inp: Tensor) -> Tensor:
            return block(
                inp,
                frame_offset=frame_offset,
                dt_s=dt_s,
                t_sec=t_sec,
                temporal_causal=temporal_causal,
            )

        return torch.utils.checkpoint.checkpoint(
            _fn,
            x,
            use_reentrant=False,
            determinism_check="none",
            preserve_rng_state=float(self.cfg.dropout) > 0.0,
        )

    def encode(
        self,
        codes: Mapping[str, Tensor],
        actuators: Tensor,
        act_null: Tensor | None = None,
        soft_hi_weight: Mapping[str, Tensor] | None = None,
        *,
        frame_offset: int = 0,
        dt_s: float | None = None,
        t_sec: Tensor | None = None,
        temporal_causal: bool = True,
    ) -> Tensor:
        """Encode codes + actuators into hidden states ``(B, F, tokens_per_frame, d_model)``."""
        x = self._embed_with_actuators(
            codes, actuators, act_null=act_null, soft_hi_weight=soft_hi_weight
        )
        recompute = self.training and self.cfg.grad_checkpointing and x.requires_grad
        for block in self.blocks:
            x = self._checkpointed(
                block,
                recompute,
                x,
                frame_offset,
                dt_s,
                t_sec,
                temporal_causal=temporal_causal,
            )
        return self.out_norm(x)

    def forward(
        self,
        codes: Mapping[str, Tensor],
        actuators: Tensor,
        act_null: Tensor | None = None,
        soft_hi_weight: Mapping[str, Tensor] | None = None,
        *,
        frame_offset: int = 0,
        dt_s: float | None = None,
        t_sec: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Forward pass returning per-modality logits ``(B, F, n_tok, codebook_size)``."""
        h = self.encode(
            codes,
            actuators,
            act_null=act_null,
            soft_hi_weight=soft_hi_weight,
            frame_offset=frame_offset,
            dt_s=dt_s,
            t_sec=t_sec,
        )
        return self.tok.logits(h)

    def slice_modalities(
        self,
        active_modality_names: Sequence[str],
        *,
        dropout: float | None = None,
        grad_checkpointing: bool | None = None,
    ) -> IGNITEv3Model:
        """Return a new :class:`IGNITEv3Model` containing only ``active_modality_names`` with copied weights."""
        active_set = set(active_modality_names)
        if not active_set:
            raise ValueError("active_modality_names cannot be empty")
        known = {m.name for m in self.cfg.modalities}
        unknown = active_set - known
        if unknown:
            raise ValueError(f"Unknown modalities for slicing: {sorted(unknown)}")
        orig_indices = [i for i, m in enumerate(self.cfg.modalities) if m.name in active_set]
        sub_mods = tuple(self.cfg.modalities[i] for i in orig_indices)
        sub_cfg = dataclasses.replace(
            self.cfg,
            modalities=sub_mods,
            dropout=self.cfg.dropout if dropout is None else float(dropout),
            grad_checkpointing=(
                self.cfg.grad_checkpointing
                if grad_checkpointing is None
                else bool(grad_checkpointing)
            ),
        )
        sub = IGNITEv3Model(sub_cfg)
        src_sd = self.state_dict()
        dst_sd: dict[str, Tensor] = {}
        for k, v in src_sd.items():
            if k == "tok.modality_embed.weight":
                dst_sd[k] = v[orig_indices].clone()
            elif (
                k.startswith("tok.code_embed.")
                or k.startswith("tok.pos_embed.")
                or k.startswith("tok.heads.")
            ):
                mod_name = k.split(".")[2]
                if mod_name in active_set:
                    dst_sd[k] = v.clone()
            else:
                dst_sd[k] = v.clone()
        sub.load_state_dict(dst_sd, strict=True)
        return sub

    # ------------------------------------------------------------------
    # Incremental HistoryCacheV3 inference API
    # ------------------------------------------------------------------

    @torch.no_grad()
    def start_history_cache(
        self,
        codes: Mapping[str, Tensor],
        actuators: Tensor,
        *,
        act_null: Tensor | None = None,
        soft_hi_weight: Mapping[str, Tensor] | None = None,
        max_len: int | None = None,
        dt_s: float | None = None,
    ) -> HistoryCacheV3:
        """Prefill per-block RoPE-rotated KV cache over committed prefix frames ``0..P-1``."""
        step_dt = self.cfg.dt_s if dt_s is None else float(dt_s)
        ref = codes[self.cfg.modalities[0].name]
        b, p_frames = int(ref.shape[0]), int(ref.shape[1])
        if p_frames == 0:
            # Empty cache: allocate lazily on first extend_history_cache call
            return HistoryCacheV3([], [], 0, dt_s=step_dt, act_null=act_null)

        x = self._embed_with_actuators(
            codes, actuators, act_null=act_null, soft_hi_weight=soft_hi_weight
        )
        cap = max(p_frames, int(max_len) if max_len is not None else max(p_frames + 16, self.cfg.eval_rollout_frames))
        keys: list[Tensor] = []
        values: list[Tensor] = []
        for block in self.blocks:
            x, k_rot, v = block.forward_keep_temporal_kv(x, frame_offset=0, dt_s=step_dt)
            sk = k_rot.new_empty(k_rot.shape[0], k_rot.shape[1], cap, k_rot.shape[3])
            sv = v.new_empty(v.shape[0], v.shape[1], cap, v.shape[3])
            sk[:, :, :p_frames] = k_rot
            sv[:, :, :p_frames] = v
            keys.append(sk)
            values.append(sv)
        return HistoryCacheV3(keys, values, p_frames, dt_s=step_dt, act_null=act_null)

    def _run_cached_frame(
        self,
        cache: HistoryCacheV3,
        frame_codes: Mapping[str, Tensor],
        frame_actuators: Tensor,
        *,
        keep: bool,
        act_null: Tensor | None = None,
        frame_soft_hi_weight: Mapping[str, Tensor] | None = None,
    ) -> Tensor:
        eff_null = cache.act_null if act_null is None else act_null
        x = self._embed_with_actuators(
            frame_codes,
            frame_actuators,
            act_null=eff_null,
            soft_hi_weight=frame_soft_hi_weight,
        )
        n = cache.length
        if cache.keys:
            cache.ensure_capacity(n + 1)

        new_keys: list[Tensor] = []
        new_vals: list[Tensor] = []
        for idx, block in enumerate(self.blocks):
            if cache.keys:
                x, k_rot, v = block.forward_next_frame(
                    x,
                    None,
                    None,
                    frame_offset=n,
                    dt_s=cache.dt_s,
                    cache_k_buf=cache.keys[idx],
                    cache_v_buf=cache.values[idx],
                )
            else:
                x, k_rot, v = block.forward_next_frame(
                    x, None, None, frame_offset=n, dt_s=cache.dt_s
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
        return x

    @torch.no_grad()
    def next_frame_logits(
        self,
        cache: HistoryCacheV3,
        frame_codes: Mapping[str, Tensor],
        frame_actuators: Tensor,
        *,
        act_null: Tensor | None = None,
        frame_soft_hi_weight: Mapping[str, Tensor] | None = None,
    ) -> dict[str, Tensor]:
        """Compute logits ``(B, 1, n_tok, vocab)`` for one candidate frame after ``cache``."""
        x = self._run_cached_frame(
            cache,
            frame_codes,
            frame_actuators,
            keep=False,
            act_null=act_null,
            frame_soft_hi_weight=frame_soft_hi_weight,
        )
        return self.tok.logits(self.out_norm(x))

    @torch.no_grad()
    def extend_history_cache(
        self,
        cache: HistoryCacheV3,
        frame_codes: Mapping[str, Tensor],
        frame_actuators: Tensor,
        *,
        act_null: Tensor | None = None,
        frame_soft_hi_weight: Mapping[str, Tensor] | None = None,
    ) -> None:
        """Append one committed frame ``(B, 1, n_tok)`` to ``cache`` (growing dynamically if needed)."""
        self._run_cached_frame(
            cache,
            frame_codes,
            frame_actuators,
            keep=True,
            act_null=act_null,
            frame_soft_hi_weight=frame_soft_hi_weight,
        )
        cache.length += 1

    # ------------------------------------------------------------------
    # MaskGIT iterative unmasking & Rollouts
    # ------------------------------------------------------------------

    def _apply_forbid(
        self,
        logits: dict[str, Tensor],
        *,
        forbid_missing: bool,
        extra_forbid: Mapping[str, Tensor] | None = None,
    ) -> dict[str, Tensor]:
        out: dict[str, Tensor] = {}
        for m in self.cfg.modalities:
            lg = logits[m.name]
            modified = False
            if forbid_missing and m.missing_code is not None and m.missing_code < lg.shape[-1]:
                lg = lg.clone()
                lg[..., m.missing_code] = float("-inf")
                modified = True
            if extra_forbid is not None and m.name in extra_forbid:
                if not modified:
                    lg = lg.clone()
                f_codes = extra_forbid[m.name].to(device=lg.device, dtype=torch.long)
                # f_codes shape (n_tok,) -> scatter -inf into last axis
                idx = f_codes.view(*([1] * (lg.ndim - 2)), m.n_tok, 1).expand(
                    *lg.shape[:-1], 1
                )
                lg.scatter_(-1, idx, float("-inf"))
            out[m.name] = lg
        return out

    @torch.no_grad()
    def sample_frame_maskgit(
        self,
        past_codes: Mapping[str, Tensor],
        actuators: Tensor,
        *,
        past_soft_hi_weight: Mapping[str, Tensor] | None = None,
        known: Mapping[str, Tensor] | None = None,
        known_soft_hi_weight: Mapping[str, Tensor] | None = None,
        known_mask: Mapping[str, Tensor] | None = None,
        temperature: float = 1.0,
        gumbel: float | Mapping[str, float] = 3.0,
        cfg_scale: float = 1.0,
        decode_steps: int | None = None,
        forbid_missing: bool = True,
        extra_forbid: Mapping[str, Tensor] | None = None,
        cache: HistoryCacheV3 | None = None,
        generator: torch.Generator | None = None,
        return_ordered_probs: bool = False,
        dt_s: float | None = None,
    ) -> dict[str, Tensor] | tuple[dict[str, Tensor], dict[str, Tensor]]:
        """Generate one frame by cosine-scheduled MaskGIT iterative unmasking.

        Supports:
        - ``P == 0`` (``past_codes[m].shape[1] == 0``): single-frame in-frame cross-modal unmasking
          (e.g., TokaMark Group 1 ``1-1 / 1-2 / 1-3``).
        - ``known`` + ``known_soft_hi_weight``: observed modalities fixed during unmasking
          (both Group 1 source diagnostics and Group 5 future diagnostic observations for
          inverse-control unmasking of ``actuators_out``).
        - Per-modality or scalar Gumbel reveal noise.
        - Classifier-free guidance (``cfg_scale != 1.0``) with or without ``HistoryCacheV3``.
        - ``forbid_missing=True`` guaranteeing codes ``256`` (ordered) and ``1000`` (camera)
          are never emitted.
        """
        cfg = self.cfg
        ref = past_codes[cfg.modalities[0].name]
        b, p_frames = int(ref.shape[0]), int(ref.shape[1])
        device = ref.device
        steps = int(cfg.maskgit_decode_steps if decode_steps is None else decode_steps)

        if actuators.shape[1] < p_frames + 1:
            raise ValueError(
                f"actuators has {actuators.shape[1]} frames; need P+1={p_frames + 1}"
            )
        acts_window = actuators[:, : p_frames + 1]

        frame: dict[str, Tensor] = {
            m.name: torch.full((b, m.n_tok), m.mask_id, dtype=torch.long, device=device)
            for m in cfg.modalities
        }
        frame_soft: dict[str, Tensor] = {}
        revealed: dict[str, Tensor] = {
            m.name: torch.zeros((b, m.n_tok), dtype=torch.bool, device=device)
            for m in cfg.modalities
        }
        for m in cfg.modalities:
            if m.ordered_soft:
                frame_soft[m.name] = torch.zeros((b, m.n_tok), dtype=torch.float32, device=device)

        if known:
            for name, k_codes in known.items():
                if name not in frame:
                    continue
                kc = k_codes.to(device=device, dtype=torch.long)
                m_spec = self.cfg.modality_map()[name]
                if known_mask is not None and name in known_mask:
                    km = known_mask[name].to(device=device, dtype=torch.bool)
                else:
                    km = kc != m_spec.mask_id
                frame[name] = torch.where(km, kc, frame[name])
                revealed[name] = revealed[name] | km
                if m_spec.ordered_soft and known_soft_hi_weight and name in known_soft_hi_weight:
                    kw = known_soft_hi_weight[name].to(device=device, dtype=torch.float32)
                    frame_soft[name] = torch.where(km, kw, frame_soft[name])

        guided = abs(float(cfg_scale) - 1.0) > 1e-8
        if guided:
            both_acts = torch.cat([acts_window, acts_window], dim=0)
            act_null_both = torch.arange(2 * b, device=device) >= b

        def _gumbel_for(mod_name: str) -> float:
            if isinstance(gumbel, Mapping):
                return float(gumbel.get(mod_name, 0.0))
            return float(gumbel)

        def _eval_last_logits() -> dict[str, Tensor]:
            if cache is not None:
                f_in = {name: c.unsqueeze(1) for name, c in frame.items()}
                fs_in = {name: w.unsqueeze(1) for name, w in frame_soft.items()}
                if not guided:
                    raw = self.next_frame_logits(
                        cache,
                        f_in,
                        acts_window[:, -1:],
                        frame_soft_hi_weight=fs_in,
                    )
                    return self._apply_forbid(
                        {k: v[:, -1] for k, v in raw.items()},
                        forbid_missing=forbid_missing,
                        extra_forbid=extra_forbid,
                    )
                f_dbl = {name: torch.cat([c, c], dim=0) for name, c in f_in.items()}
                fs_dbl = {name: torch.cat([w, w], dim=0) for name, w in fs_in.items()}
                raw = self.next_frame_logits(
                    cache,
                    f_dbl,
                    both_acts[:, -1:],
                    act_null=act_null_both,
                    frame_soft_hi_weight=fs_dbl,
                )
                combined = {
                    name: lg[b:, -1].float() + float(cfg_scale) * (lg[:b, -1].float() - lg[b:, -1].float())
                    for name, lg in raw.items()
                }
                return self._apply_forbid(
                    combined, forbid_missing=forbid_missing, extra_forbid=extra_forbid
                )

            if p_frames > 0:
                seq = {
                    name: torch.cat([past_codes[name].to(device=device, dtype=torch.long), frame[name].unsqueeze(1)], dim=1)
                    for name in frame
                }
                seq_soft: dict[str, Tensor] = {}
                for name, fw in frame_soft.items():
                    if past_soft_hi_weight is not None and name in past_soft_hi_weight:
                        pw = past_soft_hi_weight[name].to(device=device, dtype=torch.float32)
                    else:
                        pw = torch.zeros((b, p_frames, fw.shape[-1]), device=device, dtype=torch.float32)
                    seq_soft[name] = torch.cat([pw, fw.unsqueeze(1)], dim=1)
            else:
                seq = {name: c.unsqueeze(1) for name, c in frame.items()}
                seq_soft = {name: w.unsqueeze(1) for name, w in frame_soft.items()}

            if not guided:
                h = self.encode(seq, acts_window, soft_hi_weight=seq_soft, dt_s=dt_s)
                raw_last = self.tok.logits_last(h)
                return self._apply_forbid(
                    raw_last, forbid_missing=forbid_missing, extra_forbid=extra_forbid
                )

            seq_dbl = {name: torch.cat([c, c], dim=0) for name, c in seq.items()}
            soft_dbl = {name: torch.cat([w, w], dim=0) for name, w in seq_soft.items()}
            h = self.encode(
                seq_dbl, both_acts, act_null=act_null_both, soft_hi_weight=soft_dbl, dt_s=dt_s
            )
            raw_last = self.tok.logits_last(h)
            combined = {
                name: lg[b:].float() + float(cfg_scale) * (lg[:b].float() - lg[b:].float())
                for name, lg in raw_last.items()
            }
            return self._apply_forbid(
                combined, forbid_missing=forbid_missing, extra_forbid=extra_forbid
            )

        ordered_probs: dict[str, Tensor] = {}
        keep_masked = _cosine_keep_fractions(steps)

        # Track fully-revealed modalities in Python (avoids ~260 GPU->CPU syncs per frame!)
        fully_revealed: set[str] = set()
        any_known_mods: set[str] = set()
        if known:
            for name in known:
                if name in revealed:
                    any_known_mods.add(name)
                    if bool(revealed[name].all()):
                        fully_revealed.add(name)

        # If every single token across all modalities is already known, skip forward passes
        if len(fully_revealed) == len(cfg.modalities):
            if return_ordered_probs:
                for m in cfg.modalities:
                    if m.ordered_soft:
                        ordered_probs[m.name] = _ordered_probs_from_soft_pair(
                            frame[m.name], frame_soft[m.name]
                        )
                return frame, ordered_probs
            return frame

        for step_idx, masked_frac in enumerate(keep_masked):
            step_logits = _eval_last_logits()
            if return_ordered_probs and step_idx == 0:
                for m in cfg.modalities:
                    if m.ordered_soft:
                        # Exact 256-bin conditional posterior (excluding missing code 256)
                        p256 = step_logits[m.name][..., :ORDERED_N_BINS].float().softmax(dim=-1)
                        if m.name in any_known_mods:
                            known_p = _ordered_probs_from_soft_pair(
                                frame[m.name], frame_soft[m.name]
                            )
                            p256 = torch.where(revealed[m.name].unsqueeze(-1), known_p, p256)
                        ordered_probs[m.name] = p256

            for m in cfg.modalities:
                if m.name in fully_revealed:
                    continue
                n_unrevealed_target = int(round(masked_frac * m.n_tok))
                n_reveal = max(0, m.n_tok - n_unrevealed_target)
                if n_reveal == 0:
                    continue
                samples, conf = _sample_categorical(
                    step_logits[m.name], temperature=temperature, generator=generator
                )
                if n_reveal >= m.n_tok:
                    take = ~revealed[m.name]
                    frame[m.name] = torch.where(take, samples, frame[m.name])
                    if m.ordered_soft:
                        frame_soft[m.name] = torch.where(
                            take, torch.zeros_like(frame_soft[m.name]), frame_soft[m.name]
                        )
                    revealed[m.name].fill_(True)
                    fully_revealed.add(m.name)
                    continue

                g_scale = _gumbel_for(m.name)
                if g_scale > 0.0:
                    u = torch.rand(conf.shape, generator=generator, device=device).clamp_(
                        1e-9, 1.0 - 1e-9
                    )
                    anneal = g_scale * (1.0 - step_idx / max(1, len(keep_masked)))
                    g_noise = -torch.log(-torch.log(u))
                    score = conf.clamp_min(1e-12).log() + anneal * g_noise
                else:
                    score = conf.clamp_min(1e-12).log()

                # Already revealed tokens stay revealed
                score = score.masked_fill(revealed[m.name], float("inf"))
                reveal_idx = score.argsort(dim=-1, descending=True)[:, :n_reveal]
                newly = torch.zeros_like(revealed[m.name])
                newly.scatter_(1, reveal_idx, True)
                take = newly & (~revealed[m.name])
                frame[m.name] = torch.where(take, samples, frame[m.name])
                if m.ordered_soft:
                    frame_soft[m.name] = torch.where(
                        take, torch.zeros_like(frame_soft[m.name]), frame_soft[m.name]
                    )
                revealed[m.name] = revealed[m.name] | newly

        # Fill any remaining unrevealed tokens (rounding edge cases) with greedy mode
        if len(fully_revealed) < len(cfg.modalities) and any(
            not bool(revealed[m.name].all()) for m in cfg.modalities if m.name not in fully_revealed
        ):
            final_logits = _eval_last_logits()
            for m in cfg.modalities:
                still = ~revealed[m.name]
                if bool(still.any()):
                    fill = final_logits[m.name].argmax(dim=-1)
                    frame[m.name] = torch.where(still, fill, frame[m.name])
                    if m.ordered_soft:
                        frame_soft[m.name] = torch.where(
                            still, torch.zeros_like(frame_soft[m.name]), frame_soft[m.name]
                        )

        if return_ordered_probs:
            return frame, ordered_probs
        return frame

    @torch.no_grad()
    def rollout(
        self,
        seed_codes: Mapping[str, Tensor],
        actuators: Tensor,
        n_predict: int,
        *,
        seed_soft_hi_weight: Mapping[str, Tensor] | None = None,
        known_codes: Mapping[str, Tensor] | None = None,
        known_soft_hi_weight: Mapping[str, Tensor] | None = None,
        known_masks: Mapping[str, Tensor] | None = None,
        blind: Sequence[str] | None = None,
        temperature: float = 1.0,
        gumbel: float | Mapping[str, float] = 3.0,
        cfg_scale: float = 1.0,
        decode_steps: int | None = None,
        forbid_missing: bool = True,
        extra_forbid: Mapping[str, Tensor] | None = None,
        history_cache: bool = True,
        generator: torch.Generator | None = None,
        return_ordered_probs: bool = False,
        dt_s: float | None = None,
    ) -> dict[str, Tensor] | tuple[dict[str, Tensor], dict[str, Tensor]]:
        """Autoregressive (or ``K0=0`` in-frame) rollout for ``n_predict`` frames.

        Supports arbitrary ``K0 >= 0``, arbitrary ``n_predict >= 1``, soft two-bin seed/known
        inputs, ``blind`` modalities, ``known_codes`` (Group 1 & Group 5 inverse control),
        classifier-free guidance (``cfg_scale != 1.0``), ``forbid_missing=True``, and
        dynamically growing :class:`HistoryCacheV3`.
        """
        cfg = self.cfg
        ref = seed_codes[cfg.modalities[0].name]
        b, n_seed = int(ref.shape[0]), int(ref.shape[1])
        device = ref.device
        n_pred = int(n_predict)
        if n_pred < 0:
            raise ValueError(f"n_predict must be >= 0, got {n_pred}")
        if actuators.shape[1] < n_seed + n_pred:
            raise ValueError(
                f"actuators has {actuators.shape[1]} frames; need K0+n_predict={n_seed + n_pred}"
            )

        blind_set = set(blind or ())
        unknown_blind = blind_set - set(seed_codes)
        if unknown_blind:
            raise ValueError(f"blind: unknown modalities {sorted(unknown_blind)}")

        traj: dict[str, Tensor] = {
            m.name: seed_codes[m.name].to(device=device, dtype=torch.long).clone()
            for m in cfg.modalities
        }
        traj_soft: dict[str, Tensor] = {}
        for m in cfg.modalities:
            if m.ordered_soft:
                if seed_soft_hi_weight is not None and m.name in seed_soft_hi_weight:
                    traj_soft[m.name] = (
                        seed_soft_hi_weight[m.name].to(device=device, dtype=torch.float32).clone()
                    )
                else:
                    traj_soft[m.name] = torch.zeros(
                        (b, n_seed, m.n_tok), device=device, dtype=torch.float32
                    )

        probs_acc: dict[str, list[Tensor]] = {}
        if return_ordered_probs:
            for m in cfg.modalities:
                if m.ordered_soft:
                    if n_seed > 0:
                        probs_acc[m.name] = [
                            _ordered_probs_from_soft_pair(traj[m.name], traj_soft[m.name])
                        ]
                    else:
                        probs_acc[m.name] = []

        if n_pred == 0:
            if return_ordered_probs:
                return traj, {
                    k: (
                        torch.cat(v, dim=1)
                        if v
                        else torch.empty(
                            (b, 0, cfg.modality_map()[k].n_tok, ORDERED_N_BINS),
                            device=device,
                            dtype=torch.float32,
                        )
                    )
                    for k, v in probs_acc.items()
                }
            return traj

        def _as_seen_codes(c_dict: Mapping[str, Tensor]) -> dict[str, Tensor]:
            out = {}
            for m in cfg.modalities:
                if m.name in blind_set:
                    out[m.name] = torch.full_like(c_dict[m.name], m.mask_id)
                else:
                    out[m.name] = c_dict[m.name]
            return out

        def _as_seen_soft(w_dict: Mapping[str, Tensor]) -> dict[str, Tensor]:
            out = {}
            for name, w in w_dict.items():
                out[name] = torch.zeros_like(w) if name in blind_set else w
            return out

        guided = abs(float(cfg_scale) - 1.0) > 1e-8
        cache: HistoryCacheV3 | None = None
        if history_cache:
            total_len = n_seed + n_pred
            if not guided:
                cache = self.start_history_cache(
                    _as_seen_codes(traj),
                    actuators[:, :n_seed],
                    soft_hi_weight=_as_seen_soft(traj_soft),
                    max_len=total_len,
                    dt_s=dt_s,
                )
            else:
                seen_c = _as_seen_codes(traj)
                seen_w = _as_seen_soft(traj_soft)
                dbl_c = {k: torch.cat([v, v], dim=0) for k, v in seen_c.items()}
                dbl_w = {k: torch.cat([v, v], dim=0) for k, v in seen_w.items()}
                dbl_a = torch.cat([actuators[:, :n_seed], actuators[:, :n_seed]], dim=0)
                act_null_dbl = torch.arange(2 * b, device=device) >= b
                cache = self.start_history_cache(
                    dbl_c,
                    dbl_a,
                    act_null=act_null_dbl,
                    soft_hi_weight=dbl_w,
                    max_len=total_len,
                    dt_s=dt_s,
                )

        for t in range(n_pred):
            f_idx = n_seed + t
            step_known = (
                {k: v[:, f_idx] for k, v in known_codes.items()} if known_codes else None
            )
            step_known_soft = (
                {k: v[:, f_idx] for k, v in known_soft_hi_weight.items()}
                if known_soft_hi_weight
                else None
            )
            step_known_mask = (
                {k: v[:, f_idx] for k, v in known_masks.items()} if known_masks else None
            )

            step_out = self.sample_frame_maskgit(
                _as_seen_codes(traj),
                actuators[:, : f_idx + 1],
                past_soft_hi_weight=_as_seen_soft(traj_soft),
                known=step_known,
                known_soft_hi_weight=step_known_soft,
                known_mask=step_known_mask,
                temperature=temperature,
                gumbel=gumbel,
                cfg_scale=cfg_scale,
                decode_steps=decode_steps,
                forbid_missing=forbid_missing,
                extra_forbid=extra_forbid,
                cache=cache,
                generator=generator,
                return_ordered_probs=return_ordered_probs,
                dt_s=dt_s,
            )
            if return_ordered_probs:
                next_frame, next_probs = step_out  # type: ignore[misc]
                for name, p in next_probs.items():
                    probs_acc[name].append(p.unsqueeze(1))
            else:
                next_frame = step_out  # type: ignore[assignment]

            # Build soft weights for the committed frame (preserve known_soft_hi_weight where known!)
            next_soft: dict[str, Tensor] = {}
            for m in cfg.modalities:
                if m.ordered_soft:
                    ws = torch.zeros((b, m.n_tok), device=device, dtype=torch.float32)
                    if step_known is not None and m.name in step_known and step_known_soft and m.name in step_known_soft:
                        km = (
                            step_known_mask[m.name].to(device=device, dtype=torch.bool)
                            if (step_known_mask is not None and m.name in step_known_mask)
                            else (step_known[m.name].to(device=device) != m.mask_id)
                        )
                        ws = torch.where(
                            km, step_known_soft[m.name].to(device=device, dtype=torch.float32), ws
                        )
                    next_soft[m.name] = ws

            for m in cfg.modalities:
                traj[m.name] = torch.cat([traj[m.name], next_frame[m.name].unsqueeze(1)], dim=1)
                if m.ordered_soft:
                    traj_soft[m.name] = torch.cat(
                        [traj_soft[m.name], next_soft[m.name].unsqueeze(1)], dim=1
                    )

            if cache is not None and t + 1 < n_pred:
                commit_c = {k: v.unsqueeze(1) for k, v in next_frame.items()}
                commit_w = {k: v.unsqueeze(1) for k, v in next_soft.items()}
                seen_cc = _as_seen_codes(commit_c)
                seen_cw = _as_seen_soft(commit_w)
                if not guided:
                    self.extend_history_cache(
                        cache,
                        seen_cc,
                        actuators[:, f_idx : f_idx + 1],
                        frame_soft_hi_weight=seen_cw,
                    )
                else:
                    dbl_cc = {k: torch.cat([v, v], dim=0) for k, v in seen_cc.items()}
                    dbl_cw = {k: torch.cat([v, v], dim=0) for k, v in seen_cw.items()}
                    dbl_fa = torch.cat(
                        [actuators[:, f_idx : f_idx + 1], actuators[:, f_idx : f_idx + 1]], dim=0
                    )
                    self.extend_history_cache(
                        cache, dbl_cc, dbl_fa, frame_soft_hi_weight=dbl_cw
                    )

        if return_ordered_probs:
            return traj, {k: torch.cat(v, dim=1) for k, v in probs_acc.items()}
        return traj

    @torch.no_grad()
    def rollout_samples(
        self,
        seed_codes: Mapping[str, Tensor],
        actuators: Tensor,
        n_predict: int,
        *,
        n_seeds: int = 16,
        seed_base: int = 0,
        seed_chunk_size: int | None = None,
        temperature: float = 1.0,
        gumbel: float | Mapping[str, float] = 3.0,
        cfg_scale: float = 1.0,
        decode_steps: int | None = None,
        forbid_missing: bool = True,
        history_cache: bool = True,
        return_ordered_probs: bool = False,
        seed_soft_hi_weight: Mapping[str, Tensor] | None = None,
        known_codes: Mapping[str, Tensor] | None = None,
        known_soft_hi_weight: Mapping[str, Tensor] | None = None,
        known_masks: Mapping[str, Tensor] | None = None,
        blind: Sequence[str] | None = None,
        dt_s: float | None = None,
    ) -> RolloutSamplesResult:
        """Draw ``n_seeds`` independent sampled code trajectories (default ``T=1.0, gumbel=3.0``).

        Returns :class:`RolloutSamplesResult` with ``codes[m]`` of shape
        ``(K, B, K0 + n_predict, n_tok)`` and optional ``ordered_probs[m]`` of shape
        ``(K, B, K0 + n_predict, n_tok, 256)``.
        """
        k_total = int(n_seeds)
        if k_total < 1:
            raise ValueError(f"n_seeds must be >= 1, got {k_total}")
        ref = seed_codes[self.cfg.modalities[0].name]
        b = int(ref.shape[0])
        device = ref.device
        chunk = k_total if seed_chunk_size is None else max(1, int(seed_chunk_size))

        # Run each seed independently (or batched across chunks with independent RNG states)
        # Note: per-seed loop when chunk == 1 guarantees identical results regardless of K!
        # Even when chunk > 1, we batch seeds in chunks of size `chunk` along batch dim for speed
        # when seed_chunk_size > 1, or default to batching cleanly.
        codes_by_seed: dict[str, list[Tensor]] = {m.name: [] for m in self.cfg.modalities}
        probs_by_seed: dict[str, list[Tensor]] = {
            m.name: [] for m in self.cfg.modalities if m.ordered_soft
        }

        if chunk == 1:
            for k in range(k_total):
                gen = torch.Generator(device=device).manual_seed(int(seed_base) + k)
                res = self.rollout(
                    seed_codes,
                    actuators,
                    n_predict=n_predict,
                    seed_soft_hi_weight=seed_soft_hi_weight,
                    known_codes=known_codes,
                    known_soft_hi_weight=known_soft_hi_weight,
                    known_masks=known_masks,
                    blind=blind,
                    temperature=temperature,
                    gumbel=gumbel,
                    cfg_scale=cfg_scale,
                    decode_steps=decode_steps,
                    forbid_missing=forbid_missing,
                    history_cache=history_cache,
                    generator=gen,
                    return_ordered_probs=return_ordered_probs,
                    dt_s=dt_s,
                )
                if return_ordered_probs:
                    traj, oprobs = res  # type: ignore[misc]
                    for name, p in oprobs.items():
                        probs_by_seed[name].append(p)
                else:
                    traj = res  # type: ignore[assignment]
                for m in self.cfg.modalities:
                    codes_by_seed[m.name].append(traj[m.name])
            return RolloutSamplesResult(
                codes={m.name: torch.stack(codes_by_seed[m.name], dim=0) for m in self.cfg.modalities},
                ordered_probs=(
                    {k: torch.stack(v, dim=0) for k, v in probs_by_seed.items()}
                    if return_ordered_probs
                    else None
                ),
            )

        # Batched multi-seed rollout (replicates along dim 0 in chunks of `chunk` seeds)
        def _rep_map(d: Mapping[str, Tensor] | None, rep: int) -> dict[str, Tensor] | None:
            if d is None:
                return None
            return {k: v.repeat(rep, *([1] * (v.ndim - 1))) for k, v in d.items()}

        for start_k in range(0, k_total, chunk):
            cur_k = min(chunk, k_total - start_k)
            gen = torch.Generator(device=device).manual_seed(int(seed_base) + start_k)
            res = self.rollout(
                _rep_map(seed_codes, cur_k) or {},
                actuators.repeat(cur_k, 1, 1),
                n_predict=n_predict,
                seed_soft_hi_weight=_rep_map(seed_soft_hi_weight, cur_k),
                known_codes=_rep_map(known_codes, cur_k),
                known_soft_hi_weight=_rep_map(known_soft_hi_weight, cur_k),
                known_masks=_rep_map(known_masks, cur_k),
                blind=blind,
                temperature=temperature,
                gumbel=gumbel,
                cfg_scale=cfg_scale,
                decode_steps=decode_steps,
                forbid_missing=forbid_missing,
                history_cache=history_cache,
                generator=gen,
                return_ordered_probs=return_ordered_probs,
                dt_s=dt_s,
            )
            if return_ordered_probs:
                traj, oprobs = res  # type: ignore[misc]
                for name, p in oprobs.items():
                    probs_by_seed[name].append(p.reshape(cur_k, b, *p.shape[1:]))
            else:
                traj = res  # type: ignore[assignment]
            for m in self.cfg.modalities:
                t_c = traj[m.name]
                codes_by_seed[m.name].append(t_c.reshape(cur_k, b, *t_c.shape[1:]))

        return RolloutSamplesResult(
            codes={m.name: torch.cat(codes_by_seed[m.name], dim=0) for m in self.cfg.modalities},
            ordered_probs=(
                {k: torch.cat(v, dim=0) for k, v in probs_by_seed.items()}
                if return_ordered_probs
                else None
            ),
        )

    @torch.no_grad()
    def expected_value_rollout(
        self,
        seed_codes: Mapping[str, Tensor],
        actuators: Tensor,
        n_predict: int,
        *,
        seed_soft_hi_weight: Mapping[str, Tensor] | None = None,
        known_codes: Mapping[str, Tensor] | None = None,
        known_soft_hi_weight: Mapping[str, Tensor] | None = None,
        known_masks: Mapping[str, Tensor] | None = None,
        blind: Sequence[str] | None = None,
        cfg_scale: float = 1.0,
        forbid_missing: bool = True,
        history_cache: bool = True,
        dt_s: float | None = None,
    ) -> ExpectedValueRolloutResult:
        """Fast 1-pass-per-frame deterministic expected-value rollout with soft two-bin feedback.

        For ordered-256 modalities, computes the exact 256-bin posterior ``probs``, extracts
        its continuous expected bin index ``e_idx = sum_b b * p_b`` decomposed into ``(lo, w_hi)``,
        and feeds that exact soft two-bin embedding into the next autoregressive step!
        For non-ordered discrete modalities, commits the greedy mode (with ``forbid_missing``).
        """
        cfg = self.cfg
        ref = seed_codes[cfg.modalities[0].name]
        b, n_seed = int(ref.shape[0]), int(ref.shape[1])
        device = ref.device
        n_pred = int(n_predict)
        if actuators.shape[1] < n_seed + n_pred:
            raise ValueError(
                f"actuators has {actuators.shape[1]} frames; need K0+n_predict={n_seed + n_pred}"
            )

        blind_set = set(blind or ())
        traj: dict[str, Tensor] = {
            m.name: seed_codes[m.name].to(device=device, dtype=torch.long).clone()
            for m in cfg.modalities
        }
        traj_soft: dict[str, Tensor] = {}
        probs_acc: dict[str, list[Tensor]] = {}
        for m in cfg.modalities:
            if m.ordered_soft:
                if seed_soft_hi_weight is not None and m.name in seed_soft_hi_weight:
                    traj_soft[m.name] = (
                        seed_soft_hi_weight[m.name].to(device=device, dtype=torch.float32).clone()
                    )
                else:
                    traj_soft[m.name] = torch.zeros(
                        (b, n_seed, m.n_tok), device=device, dtype=torch.float32
                    )
                probs_acc[m.name] = (
                    [_ordered_probs_from_soft_pair(traj[m.name], traj_soft[m.name])]
                    if n_seed > 0
                    else []
                )

        if n_pred == 0:
            return ExpectedValueRolloutResult(
                codes=traj,
                soft_hi_weight=traj_soft,
                ordered_probs={
                    k: (
                        torch.cat(v, dim=1)
                        if v
                        else torch.empty(
                            (b, 0, cfg.modality_map()[k].n_tok, ORDERED_N_BINS),
                            device=device,
                            dtype=torch.float32,
                        )
                    )
                    for k, v in probs_acc.items()
                },
            )

        def _as_seen_codes(c_dict: Mapping[str, Tensor]) -> dict[str, Tensor]:
            return {
                m.name: (
                    torch.full_like(c_dict[m.name], m.mask_id)
                    if m.name in blind_set
                    else c_dict[m.name]
                )
                for m in cfg.modalities
            }

        def _as_seen_soft(w_dict: Mapping[str, Tensor]) -> dict[str, Tensor]:
            return {
                k: (torch.zeros_like(v) if k in blind_set else v) for k, v in w_dict.items()
            }

        guided = abs(float(cfg_scale) - 1.0) > 1e-8
        act_null_dbl = torch.arange(2 * b, device=device) >= b if guided else None
        cache: HistoryCacheV3 | None = None
        if history_cache:
            if not guided:
                cache = self.start_history_cache(
                    _as_seen_codes(traj),
                    actuators[:, :n_seed],
                    soft_hi_weight=_as_seen_soft(traj_soft),
                    max_len=n_seed + n_pred,
                    dt_s=dt_s,
                )
            else:
                seen_c = _as_seen_codes(traj)
                seen_w = _as_seen_soft(traj_soft)
                cache = self.start_history_cache(
                    {k: torch.cat([v, v], dim=0) for k, v in seen_c.items()},
                    torch.cat([actuators[:, :n_seed], actuators[:, :n_seed]], dim=0),
                    act_null=act_null_dbl,
                    soft_hi_weight={k: torch.cat([v, v], dim=0) for k, v in seen_w.items()},
                    max_len=n_seed + n_pred,
                    dt_s=dt_s,
                )

        bin_grid = torch.arange(ORDERED_N_BINS, device=device, dtype=torch.float32)

        for t in range(n_pred):
            f_idx = n_seed + t
            query_c: dict[str, Tensor] = {
                m.name: torch.full((b, 1, m.n_tok), m.mask_id, dtype=torch.long, device=device)
                for m in cfg.modalities
            }
            query_w: dict[str, Tensor] = {
                m.name: torch.zeros((b, 1, m.n_tok), dtype=torch.float32, device=device)
                for m in cfg.modalities
                if m.ordered_soft
            }
            step_km: dict[str, Tensor] = {}
            if known_codes:
                for name, kc_all in known_codes.items():
                    if name not in query_c:
                        continue
                    m_spec = cfg.modality_map()[name]
                    kc = kc_all[:, f_idx : f_idx + 1].to(device=device, dtype=torch.long)
                    if known_masks is not None and name in known_masks:
                        km = known_masks[name][:, f_idx : f_idx + 1].to(
                            device=device, dtype=torch.bool
                        )
                    else:
                        km = kc != m_spec.mask_id
                    query_c[name] = torch.where(km, kc, query_c[name])
                    step_km[name] = km[:, 0]
                    if m_spec.ordered_soft and known_soft_hi_weight and name in known_soft_hi_weight:
                        kw = known_soft_hi_weight[name][:, f_idx : f_idx + 1].to(
                            device=device, dtype=torch.float32
                        )
                        query_w[name] = torch.where(km, kw, query_w[name])

            if cache is not None:
                if not guided:
                    raw = self.next_frame_logits(
                        cache,
                        query_c,
                        actuators[:, f_idx : f_idx + 1],
                        frame_soft_hi_weight=query_w,
                    )
                    step_logits = {k: v[:, -1] for k, v in raw.items()}
                else:
                    raw = self.next_frame_logits(
                        cache,
                        {k: torch.cat([v, v], dim=0) for k, v in query_c.items()},
                        torch.cat(
                            [actuators[:, f_idx : f_idx + 1], actuators[:, f_idx : f_idx + 1]],
                            dim=0,
                        ),
                        act_null=act_null_dbl,
                        frame_soft_hi_weight={
                            k: torch.cat([v, v], dim=0) for k, v in query_w.items()
                        },
                    )
                    step_logits = {
                        k: v[b:, -1].float()
                        + float(cfg_scale) * (v[:b, -1].float() - v[b:, -1].float())
                        for k, v in raw.items()
                    }
            else:
                seen_c = _as_seen_codes(traj)
                seen_w = _as_seen_soft(traj_soft)
                seq_c = {k: torch.cat([seen_c[k], query_c[k]], dim=1) for k in query_c}
                seq_w = {k: torch.cat([seen_w[k], query_w[k]], dim=1) for k in query_w}
                acts_w = actuators[:, : f_idx + 1]
                if not guided:
                    h = self.encode(seq_c, acts_w, soft_hi_weight=seq_w, dt_s=dt_s)
                    step_logits = self.tok.logits_last(h)
                else:
                    h = self.encode(
                        {k: torch.cat([v, v], dim=0) for k, v in seq_c.items()},
                        torch.cat([acts_w, acts_w], dim=0),
                        act_null=act_null_dbl,
                        soft_hi_weight={k: torch.cat([v, v], dim=0) for k, v in seq_w.items()},
                        dt_s=dt_s,
                    )
                    raw_l = self.tok.logits_last(h)
                    step_logits = {
                        k: v[b:].float() + float(cfg_scale) * (v[:b].float() - v[b:].float())
                        for k, v in raw_l.items()
                    }

            step_logits = self._apply_forbid(step_logits, forbid_missing=forbid_missing)

            commit_c: dict[str, Tensor] = {}
            commit_w: dict[str, Tensor] = {}
            for m in cfg.modalities:
                if m.ordered_soft:
                    p256 = step_logits[m.name][..., :ORDERED_N_BINS].float().softmax(dim=-1)
                    e_idx = (p256 * bin_grid).sum(dim=-1).clamp(0.0, float(ORDERED_N_BINS - 1))
                    lo = torch.floor(e_idx).long().clamp(0, ORDERED_N_BINS - 2)
                    w_hi = (e_idx - lo.float()).clamp(0.0, 1.0)
                    if m.name in step_km:
                        km = step_km[m.name]
                        kc = query_c[m.name][:, 0]
                        kw = query_w[m.name][:, 0]
                        lo = torch.where(km, kc, lo)
                        w_hi = torch.where(km, kw, w_hi)
                        kp = _ordered_probs_from_soft_pair(kc, kw)
                        p256 = torch.where(km.unsqueeze(-1), kp, p256)
                    commit_c[m.name] = lo
                    commit_w[m.name] = w_hi
                    probs_acc[m.name].append(p256.unsqueeze(1))
                else:
                    pred_c = step_logits[m.name].argmax(dim=-1)
                    if m.name in step_km:
                        pred_c = torch.where(step_km[m.name], query_c[m.name][:, 0], pred_c)
                    commit_c[m.name] = pred_c

            for m in cfg.modalities:
                traj[m.name] = torch.cat([traj[m.name], commit_c[m.name].unsqueeze(1)], dim=1)
                if m.ordered_soft:
                    traj_soft[m.name] = torch.cat(
                        [traj_soft[m.name], commit_w[m.name].unsqueeze(1)], dim=1
                    )

            if cache is not None and t + 1 < n_pred:
                seen_cc = _as_seen_codes({k: v.unsqueeze(1) for k, v in commit_c.items()})
                seen_cw = _as_seen_soft({k: v.unsqueeze(1) for k, v in commit_w.items()})
                if not guided:
                    self.extend_history_cache(
                        cache,
                        seen_cc,
                        actuators[:, f_idx : f_idx + 1],
                        frame_soft_hi_weight=seen_cw,
                    )
                else:
                    self.extend_history_cache(
                        cache,
                        {k: torch.cat([v, v], dim=0) for k, v in seen_cc.items()},
                        torch.cat(
                            [actuators[:, f_idx : f_idx + 1], actuators[:, f_idx : f_idx + 1]],
                            dim=0,
                        ),
                        frame_soft_hi_weight={
                            k: torch.cat([v, v], dim=0) for k, v in seen_cw.items()
                        },
                    )

        return ExpectedValueRolloutResult(
            codes=traj,
            soft_hi_weight=traj_soft,
            ordered_probs={k: torch.cat(v, dim=1) for k, v in probs_acc.items()},
        )

    # ------------------------------------------------------------------
    # Training loss with soft two-bin CE & scheduled sampling
    # ------------------------------------------------------------------

    def ss_fraction(self, step: int) -> float:
        """Linear scheduled-sampling ramp ``0 -> ss_ramp_final_frac`` over ``ss_ramp_steps``."""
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
    ) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
        """Replace a random fraction ``ss_frac`` of context frames with the model's own samples."""
        out_c = {m.name: codes[m.name].long() for m in self.cfg.modalities}
        out_w = (
            {k: v for k, v in soft_hi_weight.items()} if soft_hi_weight is not None else {}
        )
        if ss_frac <= 0.0:
            return out_c, out_w
        ref = out_c[self.cfg.modalities[0].name]
        b, n_frames = int(ref.shape[0]), int(ref.shape[1])
        replaced = torch.rand((b, n_frames), generator=generator, device=ref.device) < float(
            ss_frac
        )
        if not bool(replaced.any()):
            return out_c, out_w
        selection = {
            m.name: replaced.unsqueeze(-1).expand_as(out_c[m.name]).contiguous()
            for m in self.cfg.modalities
        }
        # cache_enabled=False prevents autocast from caching detached bf16 weight copies
        with torch.autocast(
            device_type=ref.device.type,
            dtype=torch.bfloat16,
            enabled=torch.is_autocast_enabled(),
            cache_enabled=False,
        ):
            hidden = self.encode(out_c, actuators, soft_hi_weight=out_w)
            sel_logits = self.tok.masked_logits(hidden, selection)

        new_c: dict[str, Tensor] = {}
        new_w: dict[str, Tensor] = dict(out_w)
        for m in self.cfg.modalities:
            lg = sel_logits[m.name]
            if lg.numel() == 0:
                new_c[m.name] = out_c[m.name]
                continue
            if m.missing_code is not None and m.missing_code < lg.shape[-1]:
                lg = lg.clone()
                lg[:, m.missing_code] = float("-inf")
            sampled = _sample_categorical_flat(lg, generator)
            ctx = out_c[m.name].clone()
            ctx[selection[m.name]] = sampled.to(ctx.dtype)
            new_c[m.name] = ctx
            if m.ordered_soft and m.name in new_w:
                w_ctx = new_w[m.name].clone()
                w_ctx[selection[m.name]] = 0.0
                new_w[m.name] = w_ctx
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
        mask_cfg: V3MaskConfig | None = None,
        generator: torch.Generator | None = None,
        per_modality: dict[str, float] | None = None,
        ratio_override: float | None = None,
        history_frames_override: int | None = None,
        label_smoothing: float = 0.0,
    ) -> Tensor:
        """Compute weighted masked-token training loss with soft two-bin CE on ordered modalities."""
        ctx_codes, ctx_soft = self._scheduled_sample_context(
            codes, soft_hi_weight, actuators, ss_frac, generator
        )
        masked_batch = sample_v3_training_masks(
            ctx_codes,
            actuators,
            self.cfg,
            soft_hi_weight=ctx_soft,
            mask_cfg=mask_cfg,
            generator=generator,
            ratio_override=ratio_override,
            history_frames_override=history_frames_override,
        )
        hidden = self.encode(
            masked_batch.masked_codes,
            masked_batch.actuators,
            act_null=masked_batch.act_null,
            soft_hi_weight=masked_batch.masked_soft_hi_weight,
        )
        masked_logits = self.tok.masked_logits(hidden, masked_batch.target_mask)

        ref = codes[self.cfg.modalities[0].name]
        total = ref.new_zeros((), dtype=torch.float32)
        total_weight = 0.0

        for idx, m in enumerate(self.cfg.modalities):
            mm = masked_batch.target_mask[m.name]
            if not bool(mm.any()):
                # Touch head weight with 0 so DDP never reports unused parameters
                total = total + 0.0 * self.tok.heads[m.name].weight.sum()
                continue

            logits = masked_logits[m.name]  # (N_masked, V)
            target_lo = codes[m.name].long()[mm]

            # Build per-token validity/presence/live weight
            w_tok = torch.ones(target_lo.shape[0], device=logits.device, dtype=torch.float32)
            if present is not None:
                p_exp = present[:, idx].view(-1, 1, 1).expand_as(mm)[mm].float()
                w_tok = w_tok * p_exp
            if live is not None:
                l_exp = live.view(live.shape[0], live.shape[1], 1).expand_as(mm)[mm].float()
                w_tok = w_tok * l_exp

            if m.ordered_soft:
                if soft_hi_weight is not None and m.name in soft_hi_weight:
                    t_w_hi = soft_hi_weight[m.name][mm]
                else:
                    t_w_hi = torch.zeros(target_lo.shape[0], device=logits.device, dtype=torch.float32)
                per_tok_loss, valid_bin = soft_two_bin_cross_entropy(
                    logits,
                    target_lo,
                    t_w_hi,
                    missing_code=m.missing_code if m.missing_code is not None else ORDERED_MISSING_CODE,
                    label_smoothing=label_smoothing,
                )
                w_tok = w_tok * valid_bin.float()
            else:
                if m.missing_code is not None:
                    valid_bin = (target_lo >= 0) & (target_lo != m.missing_code)
                    safe_tgt = torch.where(valid_bin, target_lo, torch.zeros_like(target_lo))
                    per_tok_loss = F.cross_entropy(
                        logits.float(),
                        safe_tgt,
                        reduction="none",
                        label_smoothing=float(label_smoothing),
                    )
                    w_tok = w_tok * valid_bin.float()
                else:
                    per_tok_loss = F.cross_entropy(
                        logits.float(),
                        target_lo,
                        reduction="none",
                        label_smoothing=float(label_smoothing),
                    )

            w_sum = w_tok.sum()
            if not bool(w_sum > 0):
                total = total + 0.0 * logits.sum()
                continue
            term = (per_tok_loss * w_tok).sum() / w_sum
            weight = 1.0 if mod_weights is None else float(mod_weights.get(m.name, 1.0))
            total = total + weight * term
            total_weight += weight
            if per_modality is not None:
                per_modality[m.name] = float(term.detach())

        return total / max(total_weight, 1e-8)


# ---------------------------------------------------------------------------
# Dataset, Collator, Split Hygiene, Logging, DDP & Checkpoints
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


def load_v3_manifest(cache_dir: Path | str) -> dict[str, Any]:
    path = Path(cache_dir) / "_codec_manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"MAST v3 codec manifest not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def modality_specs_from_v3_manifest(cache_dir: Path | str) -> tuple[ModalitySpecV3, ...]:
    manifest = load_v3_manifest(cache_dir)
    entries = manifest["modalities"]
    specs: list[ModalitySpecV3] = []
    for name, entry in entries.items():
        d = dict(entry)
        d["name"] = str(name)
        specs.append(ModalitySpecV3.from_dict(d))
    return tuple(specs)


def resolve_v3_split(
    cache_dir: Path | str,
    *,
    out_dir: Path | str | None = None,
    train_cap: int = 0,
    write: bool = True,
    log: Any = print,
) -> tuple[list[str], list[str], list[str]]:
    """Load frozen ``splits.json`` filtered to cached ``<shot>.pt`` files; ``test`` strictly held out."""
    cdir = Path(cache_dir)
    splits_path = cdir / "splits.json"
    if not splits_path.is_file():
        raise FileNotFoundError(f"MAST v3 splits.json not found: {splits_path}")
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    cached = {p.stem for p in cdir.glob("*.pt") if p.stem.isdigit()}

    train = [str(int(s)) for s in splits["train"] if str(int(s)) in cached]
    val = [str(int(s)) for s in splits["val"] if str(int(s)) in cached]
    test = [str(int(s)) for s in splits["test"] if str(int(s)) in cached]

    if set(test) & (set(train) | set(val)):
        raise ValueError("splits.json overlaps test with train or val")

    if write and out_dir is not None:
        record = {
            "source": str(splits_path.resolve()),
            "cache_dir": str(cdir.resolve()),
            "train": train,
            "val": val,
            "test": test,
            "test_held_out": True,
        }
        save_json_atomic(record, Path(out_dir) / "split_shots.json", indent=1)
    if log is not None:
        log(
            f"[dynamics_v3] split loaded from {splits_path} "
            f"(train {len(train)} / val {len(val)} / test {len(test)} HELD OUT)"
        )
    if train_cap > 0:
        train = train[: int(train_cap)]
    return train, val, test


def resolve_mod_weights_v3(
    spec: str | Mapping[str, float] | None,
    modality_names: Sequence[str],
) -> dict[str, float]:
    """Parse modality loss weights from JSON string/path or dict, defaulting to ``DEFAULT_V3_MOD_WEIGHTS``."""
    names = [str(n) for n in modality_names]
    if spec is None or (isinstance(spec, str) and not spec.strip()):
        return {n: float(DEFAULT_V3_MOD_WEIGHTS.get(n, 1.0)) for n in names}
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
    out = {n: float(raw.get(n, DEFAULT_V3_MOD_WEIGHTS.get(n, 1.0))) for n in names}
    if sum(out.values()) <= 0.0:
        raise ValueError("mod_weights must sum to a positive value")
    return out


class V3FrameCodeDataset(Dataset):
    """Windowed 5 ms frame-code dataset reading ``/models/intermediate/mast/v3_5ms/cache/<shot>.pt``.

    Strictly operates on ``train`` or ``val`` shot lists (never ``test``). Supports
    ``use_live=True``, ``mask_absent=True``, random/first window sampling, and optional
    weighted oversampling parquet.
    """

    def __init__(
        self,
        cache_dir: Path | str,
        shots: Sequence[str | int],
        modalities: Sequence[ModalitySpecV3] = CANONICAL_MODALITIES_V3,
        *,
        window_frames: int = TRAIN_FRAMES,
        use_live: bool = True,
        mask_absent: bool = True,
        window_sample: str = "live",
        oversample_weights: Mapping[str, int] | None = None,
        seed: int = 0,
    ) -> None:
        super().__init__()
        if not use_live:
            raise ValueError("MAST v3 requires use_live=True so padded tail frames are excluded")
        if not mask_absent:
            raise ValueError("MAST v3 requires mask_absent=True so absent diagnostics are excluded")
        self.cache_dir = Path(cache_dir)
        self.modalities = tuple(modalities)
        self.window_frames = int(window_frames)
        self.use_live = bool(use_live)
        self.mask_absent = bool(mask_absent)
        self.window_sample = str(window_sample)
        self.seed = int(seed)
        self._epoch = 0

        expanded: list[str] = []
        for s in shots:
            ss = str(int(s))
            mult = max(1, int(oversample_weights.get(ss, 1))) if oversample_weights else 1
            expanded.extend([ss] * mult)
        if not expanded:
            raise ValueError("V3FrameCodeDataset received empty shot list")
        self.shots = expanded

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.shots)

    def _choose_start(self, n_frames: int, n_live: int, idx: int) -> int:
        w = self.window_frames
        span = max(1, min(n_frames, n_live)) if self.use_live else n_frames
        if span <= w or self.window_sample == "first":
            return 0
        rng = np.random.default_rng(self.seed + self._epoch * 1_000_003 + idx * 97 + 17)
        max_start = max(0, span - w)
        return int(rng.integers(0, max_start + 1))

    def __getitem__(self, idx: int) -> dict[str, Any]:
        shot = self.shots[idx]
        entry = torch.load(self.cache_dir / f"{shot}.pt", map_location="cpu", weights_only=False)
        n_frames = int(entry.get("n_frames", entry["actuators"].shape[0]))
        n_live = int(entry.get("n_live", n_frames))
        start = self._choose_start(n_frames, n_live, idx)
        w = self.window_frames
        end = min(n_frames, start + w)
        take = end - start
        pad = w - take

        raw_live = entry.get("live")
        if raw_live is not None:
            live_slice = torch.as_tensor(raw_live[start:end], dtype=torch.bool)
        else:
            live_slice = torch.arange(start, end) < n_live
        if pad > 0:
            live_win = torch.cat([live_slice, torch.zeros(pad, dtype=torch.bool)], dim=0)
        else:
            live_win = live_slice

        raw_acts = torch.as_tensor(entry["actuators"][start:end], dtype=torch.float32)
        if pad > 0:
            acts_win = torch.cat(
                [raw_acts, torch.zeros((pad, raw_acts.shape[-1]), dtype=torch.float32)], dim=0
            )
        else:
            acts_win = raw_acts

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
                c_pad = torch.full((pad, m.n_tok), fill_val, dtype=torch.long)
                c_arr = torch.cat([c_arr, c_pad], dim=0)
            codes_win[m.name] = c_arr
            if m.ordered_soft:
                if m.name in raw_soft:
                    w_arr = torch.as_tensor(raw_soft[m.name][start:end], dtype=torch.float32)
                else:
                    w_arr = torch.zeros((take, m.n_tok), dtype=torch.float32)
                if pad > 0:
                    w_arr = torch.cat(
                        [w_arr, torch.zeros((pad, m.n_tok), dtype=torch.float32)], dim=0
                    )
                soft_win[m.name] = w_arr

        return {
            "shot": int(entry.get("shot", int(shot))),
            "codes": codes_win,
            "soft_hi_weight": soft_win,
            "actuators": acts_win,
            "live": live_win,
            "present": present_vec,
        }


class V3TrainingCollator:
    """Collate list of :class:`V3FrameCodeDataset` items into stacked batch tensors."""

    def __init__(self, modalities: Sequence[ModalitySpecV3] = CANONICAL_MODALITIES_V3) -> None:
        self.modalities = tuple(modalities)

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
        return {
            "shots": torch.tensor([it["shot"] for it in items], dtype=torch.long),
            "codes": codes,
            "soft_hi_weight": soft_hi_weight,
            "actuators": torch.stack([it["actuators"] for it in items], dim=0),
            "live": torch.stack([it["live"] for it in items], dim=0),
            "present": torch.stack([it["present"] for it in items], dim=0),
        }


def load_oversample_weights(parquet_path: Path | str | None) -> dict[str, int] | None:
    """Load optional per-shot integer multiplicity weights from an oversampling parquet."""
    if parquet_path is None or not str(parquet_path).strip():
        return None
    p = Path(parquet_path)
    if not p.is_file():
        return None
    import pandas as pd

    df = pd.read_parquet(p)
    if "shot" not in df.columns:
        return None
    if "weight" in df.columns:
        col = "weight"
    elif "repeat" in df.columns:
        col = "repeat"
    elif "mult" in df.columns:
        col = "mult"
    else:
        # Count occurrences of each shot row
        counts = df["shot"].astype(int).value_counts()
        return {str(int(k)): max(1, int(v)) for k, v in counts.items()}
    out: dict[str, int] = {}
    for s, w in zip(df["shot"].astype(int).tolist(), df[col].tolist()):
        out[str(int(s))] = max(1, int(round(float(w))))
    return out


def export_train_logs_and_metrics_v3(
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
        for k in ("loss", "lr", "ss", "grad_norm", "sec_per_step"):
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
    columns = ["step", "loss", "lr", "ss", "grad_norm", "sec_per_step", "val_loss", "gen_loss"]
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


# ---------------------------------------------------------------------------
# Distributed helpers (4-GPU torchrun: auto nccl -> coalesced bf16 gloo)
# ---------------------------------------------------------------------------


@dataclass
class DDPContextV3:
    world_size: int
    rank: int
    local_rank: int
    backend: str
    device: torch.device

    @property
    def is_main(self) -> bool:
        return self.rank == 0


def init_ddp_v3(backend: str = "auto") -> DDPContextV3:
    """Initialize torchrun distributed context with ``auto`` (nccl -> gloo fallback)."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", os.environ.get("SLURM_PROCID", "0")))
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))

    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cpu")

    if world_size <= 1:
        return DDPContextV3(1, 0, 0, "none", device)

    req = os.environ.get("IGNITE_DDP_BACKEND", "").strip().lower() or str(backend).strip().lower()
    if req not in ("auto", "nccl", "gloo"):
        raise ValueError(f"Unsupported ddp_backend {req!r}; expected auto, nccl, or gloo")

    if not dist.is_initialized():
        if req in ("gloo", "nccl"):
            use_backend = "gloo" if (req == "nccl" and not torch.cuda.is_available()) else req
            dist.init_process_group(backend=use_backend)
            active = use_backend
        else:
            if not torch.cuda.is_available():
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
                            f"[dynamics_v3] NCCL init failed ({str(exc).splitlines()[0]}); "
                            "falling back to gloo with coalesced bf16 gradient sync.",
                            RuntimeWarning,
                            stacklevel=2,
                        )
                    dist.init_process_group(backend="gloo")
                    active = "gloo"
    else:
        active = dist.get_backend()

    return DDPContextV3(world_size, rank, local_rank, active, device)


def all_reduce_gradients_v3(model: nn.Module, ddp: DDPContextV3) -> None:
    """Synchronize gradients across ranks using coalesced bf16 all-reduce under gloo or direct nccl."""
    if ddp.world_size <= 1 or not dist.is_initialized():
        return
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    if not grads:
        return
    by_dtype: dict[torch.dtype, list[Tensor]] = {}
    for g in grads:
        by_dtype.setdefault(g.dtype, []).append(g)

    for dtype, group in by_dtype.items():
        flat = torch._utils._flatten_dense_tensors(group)
        if ddp.backend == "gloo" and dtype in (torch.float32, torch.float64):
            # Coalesced bf16 all-reduce halves communication bandwidth under gloo
            comm = flat.to(torch.bfloat16)
            dist.all_reduce(comm, op=dist.ReduceOp.SUM)
            flat = comm.to(dtype=dtype)
        else:
            dist.all_reduce(flat, op=dist.ReduceOp.SUM)
        flat.div_(float(ddp.world_size))
        unflat = torch._utils._unflatten_dense_tensors(flat, group)
        for orig_g, synced_g in zip(group, unflat):
            orig_g.copy_(synced_g)


# ---------------------------------------------------------------------------
# Checkpoint save / load
# ---------------------------------------------------------------------------


def save_v3_checkpoint(
    path: Path | str,
    model: IGNITEv3Model,
    *,
    optimizer: torch.optim.Optimizer | None = None,
    step: int = 0,
    extra: Mapping[str, Any] | None = None,
) -> Path:
    """Atomically save a v3 dynamics checkpoint."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "format": "ignite_mast_v3",
        "step": int(step),
        "cfg": model.cfg.to_dict(),
        "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
    }
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    if extra:
        payload["extra"] = dict(extra)
    tmp = p.with_name(f"{p.name}.{os.getpid()}.tmp")
    try:
        torch.save(payload, tmp)
        os.replace(tmp, p)
    finally:
        tmp.unlink(missing_ok=True)
    return p


def load_v3_checkpoint(
    path: Path | str,
    *,
    device: str | torch.device = "cpu",
    dropout: float | None = None,
    grad_checkpointing: bool | None = None,
) -> tuple[IGNITEv3Model, IGNITEv3Config, dict[str, Any]]:
    """Load an ``IGNITEv3Model`` checkpoint saved by :func:`save_v3_checkpoint`."""
    ckpt = torch.load(Path(path), map_location="cpu", weights_only=False)
    cfg = IGNITEv3Config.from_dict(ckpt["cfg"])
    if dropout is not None:
        cfg = dataclasses.replace(cfg, dropout=float(dropout))
    if grad_checkpointing is not None:
        cfg = dataclasses.replace(cfg, grad_checkpointing=bool(grad_checkpointing))
    model = IGNITEv3Model(cfg)
    model.load_state_dict(ckpt["model"], strict=True)
    return model.to(device), cfg, ckpt
