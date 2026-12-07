"""Ordered-256 soft two-bin 5 ms fixed codecs for all 35 slow/actuator signals + camera stats."""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .. import cache, registry, tasks, transform
from ..tokenizers import codecs as tok_codecs
from ..tokenizers import frames as tok_frames
from ..tokenizers.grid import GridSet, fit_ranges
from . import actuators, group5_tasks, timebase

ORDERED_N_BINS: int = timebase.ORDERED_N_BINS          # 256
ORDERED_MISSING_CODE: int = timebase.ORDERED_MISSING_CODE  # 256
ORDERED_VOCAB_SIZE: int = timebase.ORDERED_VOCAB_SIZE  # 257
PLACEHOLDER_CODE: int = timebase.PLACEHOLDER_CODE      # 0

ORDERED_SOFT_MODALITIES: tuple[str, ...] = timebase.ORDERED_SOFT_MODALITIES

GROUP_NAMES: tuple[str, ...] = (
    "efit_scalars",
    "efit_shape_psi",
    "thomson_te",
    "thomson_ne",
    "magnetics_slow",
    "actuators_out",
)

# 1. efit_scalars: 15 signals (17 ch) x K_t=1 = 17 tokens/frame (exact 5 ms!)
EFIT_SCALAR_SIGNALS: tuple[str, ...] = (
    "equilibrium-beta_normal",
    "equilibrium-beta_pol",
    "equilibrium-beta_tor",
    "equilibrium-bphi_rmag",
    "equilibrium-bvac_rmag",
    "equilibrium-elongation",
    "equilibrium-elongation_axis",
    "equilibrium-magnetic_axis_r",
    "equilibrium-magnetic_axis_z",
    "equilibrium-minor_radius",
    "equilibrium-q95",
    "equilibrium-triangularity_lower",
    "equilibrium-triangularity_upper",
    "equilibrium-x_point_r",
    "equilibrium-x_point_z",
)
EFIT_SCALARS_KT: int = 1

# 2. efit_shape_psi: 24 PC lcfs_r + 24 PC lcfs_z + 32 PC psi, K_t=1 = 80 tokens/frame
EFIT_SHAPE_SIGNALS: tuple[str, ...] = (
    "equilibrium-lcfs_r",
    "equilibrium-lcfs_z",
    "equilibrium-psi",
)
EFIT_SHAPE_N_COMP: dict[str, int] = {
    "equilibrium-lcfs_r": 24,
    "equilibrium-lcfs_z": 24,
    "equilibrium-psi": 32,
}
EFIT_SHAPE_KT: int = 1

# 3 & 4. thomson_te / thomson_ne: 32 ridge-PCA, K_t=1 = 32 tokens/frame each
THOMSON_TE_SIGNAL: str = "thomson_scattering-t_e"
THOMSON_NE_SIGNAL: str = "thomson_scattering-n_e"
THOMSON_N_COMP: int = 32
THOMSON_KT: int = 1

# 5. magnetics_slow: 92 (K_t=1) + 48 (K_t=2) = 140 tokens/frame
MAGNETICS_SLOW_SIGNALS: tuple[str, ...] = (
    "interferometer-n_e_line",
    "magnetics-b_field_pol_probe_ccbv_field",
    "magnetics-b_field_pol_probe_obr_field",
    "magnetics-b_field_pol_probe_obv_field",
    "magnetics-b_field_tor_probe_saddle_voltage",
    "magnetics-flux_loop_flux",
    "pf_active-coil_current",
    "pf_active-solenoid_current",
    "summary-ip",
)
MAGNETICS_SLOW_KT: dict[str, int] = {
    "magnetics-flux_loop_flux": 1,                     # 15 x 1 = 15
    "magnetics-b_field_pol_probe_ccbv_field": 1,       # 40 x 1 = 40
    "magnetics-b_field_pol_probe_obr_field": 1,        # 18 x 1 = 18
    "magnetics-b_field_pol_probe_obv_field": 1,        # 18 x 1 = 18
    "interferometer-n_e_line": 1,                      # 1  x 1 = 1   (subtotal = 92)
    "magnetics-b_field_tor_probe_saddle_voltage": 2,   # 12 x 2 = 24
    "pf_active-coil_current": 2,                       # 10 x 2 = 20
    "pf_active-solenoid_current": 2,                   # 1  x 2 = 2
    "summary-ip": 2,                                   # 1  x 2 = 2   (subtotal = 48; total = 140)
}

# 6. actuators_out: 4 PF voltages x K_t=2 (8) + 4 TokaMark actuators x K_t=1 (4) + 6 G5 gas valves x K_t=1 (6) = 18 tokens/frame
ACTUATORS_OUT_SIGNALS: tuple[str, ...] = (
    "pf_active-coil_voltage",
    "pulse_schedule-i_plasma",
    "pulse_schedule-n_e_line",
    "summary-power_nbi",
    "gas_injection-total_injected",
    group5_tasks.GAS_VALVE_G5_SIGNAL,
)
ACTUATORS_OUT_KT: dict[str, int] = {
    "pf_active-coil_voltage": 2,            # 4 x 2 = 8
    "pulse_schedule-i_plasma": 1,           # 1 x 1 = 1
    "pulse_schedule-n_e_line": 1,           # 1 x 1 = 1
    "summary-power_nbi": 1,                 # 1 x 1 = 1
    "gas_injection-total_injected": 1,      # 1 x 1 = 1
    group5_tasks.GAS_VALVE_G5_SIGNAL: 1,    # 6 x 1 = 6  (total = 18)
}

ALL_FIXED_DIAGNOSTIC_SIGNALS: tuple[str, ...] = (
    EFIT_SCALAR_SIGNALS
    + EFIT_SHAPE_SIGNALS
    + (THOMSON_TE_SIGNAL, THOMSON_NE_SIGNAL)
    + MAGNETICS_SLOW_SIGNALS
)
ALL_FIXED_V3_SIGNALS: tuple[str, ...] = ALL_FIXED_DIAGNOSTIC_SIGNALS + ACTUATORS_OUT_SIGNALS

_FALLBACK_SPECS_RAW: tuple[tuple[str, float, tuple[int, ...], float, float], ...] = (
    ("equilibrium-beta_normal", 0.005, (1,), 1.1225365006126509, 1.2273914554661285),
    ("equilibrium-beta_pol", 0.005, (1,), 0.23416291208616563, 0.2753377324758544),
    ("equilibrium-beta_tor", 0.005, (1,), 2.6908362846091736, 2.922725505433634),
    ("equilibrium-bphi_rmag", 0.005, (1,), -0.5367815626953263, 0.06575441873444009),
    ("equilibrium-bvac_rmag", 0.005, (1,), -0.4656853177466463, 0.06001337577023752),
    ("equilibrium-elongation", 0.005, (1,), 1.7445631841560596, 0.20231447092772267),
    ("equilibrium-elongation_axis", 0.005, (1,), 1.4378105964465715, 0.1946876593275688),
    ("equilibrium-lcfs_r", 0.005, (170,), 0.7490694612557987, 0.37880471201068383),
    ("equilibrium-lcfs_z", 0.005, (170,), -0.037044871025667676, 0.6554326402614647),
    ("equilibrium-magnetic_axis_r", 0.005, (1,), 0.8601123351294031, 0.08711880735937749),
    ("equilibrium-magnetic_axis_z", 0.005, (1,), -0.026865801729862235, 0.07615593352021491),
    ("equilibrium-minor_radius", 0.005, (1,), 0.5486557254201455, 0.05632782467780236),
    ("equilibrium-psi", 0.005, (65, 65), -0.026102678542290144, 0.054930705723548384),
    ("equilibrium-q95", 0.005, (1,), 7.51210131950448, 3.1487588878365953),
    ("equilibrium-triangularity_lower", 0.005, (1,), 0.3555538938726178, 0.09318516887892757),
    ("equilibrium-triangularity_upper", 0.005, (1,), 0.32950793379717097, 0.09897728098661833),
    ("equilibrium-x_point_r", 0.005, (2,), 0.5593496238210366, 0.07402709748530875),
    ("equilibrium-x_point_z", 0.005, (2,), -0.046512048157822436, 1.110593960870127),
    ("interferometer-n_e_line", 0.00025, (1,), 8.075512093147854e19, 4.479140283881537e20),
    ("magnetics-b_field_pol_probe_ccbv_field", 0.0002, (40,), 0.09063469567951761, 0.14267598561382674),
    ("magnetics-b_field_pol_probe_obr_field", 0.0002, (18,), -0.0055773414818552774, 0.07969049588690322),
    ("magnetics-b_field_pol_probe_obv_field", 0.0002, (18,), -0.027246179136424412, 0.03328656934178139),
    ("magnetics-b_field_tor_probe_saddle_voltage", 2e-05, (12,), 0.14424475293912084, 0.8362443766794024),
    ("magnetics-flux_loop_flux", 0.0002, (15,), -0.25546626077270007, 0.382853499608823),
    ("pf_active-coil_current", 0.00025, (10,), 602.582031490932, 5045.139271058076),
    ("pf_active-solenoid_current", 0.00025, (1,), -3099.1614727758138, 12522.061134526977),
    ("summary-ip", 0.00025, (1,), 352977.58724943904, 301642.02514258376),
    ("thomson_scattering-n_e", 0.005, (120,), 2.1920294896929776e19, 1.2774294747300338e19),
    ("thomson_scattering-t_e", 0.005, (120,), 423.92839565803274, 311.2860515210259),
    ("gas_injection-total_injected", 0.00025, (1,), 2.5557462531166133e21, 2.4589860072127123e21),
    ("pf_active-coil_voltage", 0.00025, (4,), -6.899173983623492, 3117.527841332377),
    ("pulse_schedule-i_plasma", 0.00025, (1,), 449782.83710457315, 278745.78066207125),
    ("pulse_schedule-n_e_line", 0.00025, (1,), 5.323589359075329e19, 5.5043363108862304e19),
    ("summary-power_nbi", 0.00025, (1,), 742919.45701256, 1122127.9659464937),
    (group5_tasks.GAS_VALVE_G5_SIGNAL, group5_tasks.GROUP5_TARGET_DT, (6,), 0.0, 25.0),
)


def _signal_specs_map() -> dict[str, tasks.SignalSpec]:
    specs: dict[str, tasks.SignalSpec] = {}
    try:
        specs = {s.name: s for s in registry.all_signals()}
    except ImportError:
        pass
    for name, dt, shape, mean, std in _FALLBACK_SPECS_RAW:
        if name not in specs:
            specs[name] = tasks.SignalSpec(name, dt, shape, mean, std)
    return specs


def _identity_channel_stats(shape: tuple[int, ...]) -> transform.ChannelStats:
    return transform.ChannelStats(
        "none",
        np.ones(shape, dtype=np.float64),
        np.zeros(shape, dtype=np.float64),
        np.ones(shape, dtype=np.float64),
    )


# ---------------------------------------------------------------------------
# Ordered-256 Soft Two-Bin Encoding / Decoding Primitives
# ---------------------------------------------------------------------------


def ordered_centres(grids: GridSet) -> np.ndarray:
    """Return ``(n_tok, n_bins)`` strictly increasing bin centres float64 from a ``(n_tok, 1)`` GridSet."""
    if grids.n_val != 1:
        raise ValueError(f"Expected GridSet with n_val=1, got n_val={grids.n_val}")
    return grids.centres()[:, 0, :]  # (n_tok, n_bins)


def encode_soft_values(
    grids: GridSet,
    vals: np.ndarray,
    *,
    weight_dtype: Any = np.float16,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode continuous ``vals (..., n_tok)`` into Ordered-256 soft two-bin representation.

    Returns ``(lo_idx, w_hi)`` with identical shape to ``vals``:
      - ``lo_idx``: ``int16`` in ``[0, n_bins - 2]`` (``[0, 254]``) for valid finite values,
        or ``missing_code = n_bins`` (``256``) for NaN/missing/unfitted positions.
      - ``w_hi``: ``weight_dtype`` (default ``float16``) in ``[0.0, 1.0]`` s.t.
        ``(1 - w_hi) * c[lo_idx] + w_hi * c[lo_idx + 1] == clip(x, c[0], c[-1])``;
        ``0.0`` at missing positions.
      - For ``x >= c[n_bins - 1]``: ``lo_idx = n_bins - 2`` (``254``), ``w_hi = 1.0``,
        so ``lo_idx + 1 <= 255`` is ALWAYS valid whenever ``lo_idx < missing_code``.
    """
    arr = np.asarray(vals, dtype=np.float64)
    if arr.ndim < 1 or arr.shape[-1] != grids.n_tok:
        raise ValueError(f"Expected vals (..., {grids.n_tok}), got {arr.shape}")
    n_bins = int(grids.n_bins)
    missing_code = n_bins
    c = ordered_centres(grids)  # (n_tok, n_bins)

    grid_valid = np.isfinite(c).all(axis=-1)  # (n_tok,)
    valid = np.isfinite(arr) & grid_valid

    lo_out = np.full(arr.shape, missing_code, dtype=np.int16)
    w_out = np.zeros(arr.shape, dtype=np.float64)
    if not valid.any():
        return lo_out, w_out.astype(weight_dtype)

    c_lo_bound = c[:, 0]
    c_hi_bound = c[:, -1]
    x_safe = np.where(valid, arr, 0.0)
    x_clamped = np.clip(x_safe, c_lo_bound, c_hi_bound)

    # Number of centres <= x_clamped, minus 1, clipped to [0, n_bins - 2]
    b_shape = arr.shape + (n_bins,)
    c_b = np.broadcast_to(c, b_shape)
    lo_idx = np.clip((c_b <= x_clamped[..., None]).sum(axis=-1) - 1, 0, n_bins - 2)
    c_lo = np.take_along_axis(c_b, lo_idx[..., None], axis=-1)[..., 0]
    c_hi = np.take_along_axis(c_b, (lo_idx + 1)[..., None], axis=-1)[..., 0]
    span = np.where(valid, c_hi - c_lo, 1.0)
    span_safe = np.where(span > 0.0, span, 1.0)
    w_hi = np.where(valid, np.clip((x_clamped - c_lo) / span_safe, 0.0, 1.0), 0.0)

    lo_out[valid] = lo_idx[valid].astype(np.int16)
    w_out[valid] = w_hi[valid]
    return lo_out, w_out.astype(weight_dtype)


def decode_codes_values(
    grids: GridSet,
    idx: torch.Tensor | np.ndarray,
) -> np.ndarray:
    """Decode discrete bin indices ``(..., n_tok)`` -> ``(..., n_tok)`` float64 values (NaN on missing)."""
    arr = (
        idx.detach().cpu().numpy()
        if isinstance(idx, torch.Tensor)
        else np.asarray(idx)
    )
    if arr.ndim < 1 or arr.shape[-1] != grids.n_tok:
        raise ValueError(f"Expected idx (..., {grids.n_tok}), got {arr.shape}")
    c = ordered_centres(grids)  # (n_tok, n_bins)
    n_bins = int(grids.n_bins)
    arr_i = arr.astype(np.int64)
    valid = (arr_i >= 0) & (arr_i < n_bins)
    safe = np.where(valid, arr_i, 0)
    c_b = np.broadcast_to(c, arr_i.shape + (n_bins,))
    picked = np.take_along_axis(c_b, safe[..., None], axis=-1)[..., 0]
    return np.where(valid, picked, np.nan)


def decode_soft_pair_values(
    grids: GridSet,
    lo_idx: torch.Tensor | np.ndarray,
    w_hi: torch.Tensor | np.ndarray,
) -> np.ndarray:
    """Decode soft two-bin pairs ``(lo_idx, w_hi)`` -> ``(..., n_tok)`` float64 values.

    For ``0 <= lo_idx <= n_bins - 2``: ``(1 - w_hi) * c[lo_idx] + w_hi * c[lo_idx + 1]``.
    For ``lo_idx == n_bins - 1``: ``c[n_bins - 1]`` (defensive edge handling).
    For ``lo_idx >= n_bins`` or ``< 0``: ``NaN``.
    """
    lo = (
        lo_idx.detach().cpu().numpy()
        if isinstance(lo_idx, torch.Tensor)
        else np.asarray(lo_idx)
    ).astype(np.int64)
    w = (
        w_hi.detach().cpu().numpy()
        if isinstance(w_hi, torch.Tensor)
        else np.asarray(w_hi)
    ).astype(np.float64)
    if lo.shape != w.shape or lo.ndim < 1 or lo.shape[-1] != grids.n_tok:
        raise ValueError(
            f"Expected lo_idx and w_hi with shape (..., {grids.n_tok}), got {lo.shape} and {w.shape}"
        )
    c = ordered_centres(grids)  # (n_tok, n_bins)
    n_bins = int(grids.n_bins)
    valid = (lo >= 0) & (lo < n_bins) & np.isfinite(w)
    safe_lo = np.where(valid, np.minimum(lo, n_bins - 1), 0)
    safe_hi = np.where(valid, np.minimum(lo + 1, n_bins - 1), 0)
    c_b = np.broadcast_to(c, lo.shape + (n_bins,))
    c_lo = np.take_along_axis(c_b, safe_lo[..., None], axis=-1)[..., 0]
    c_hi = np.take_along_axis(c_b, safe_hi[..., None], axis=-1)[..., 0]
    w_clip = np.clip(np.where(valid, w, 0.0), 0.0, 1.0)
    interp = (1.0 - w_clip) * c_lo + w_clip * c_hi
    return np.where(valid, interp, np.nan)


def decode_expected_values(
    grids: GridSet,
    probs: torch.Tensor | np.ndarray,
    *,
    eps: float = 1e-12,
) -> np.ndarray:
    """Decode bin probability distribution ``(..., n_tok, 256|257)`` -> ``(..., n_tok)`` expected values.

    If the last dimension is ``n_bins + 1`` (``257``), the missing bin ``256`` is dropped and the
    remaining ``256`` probabilities are renormalized before computing ``sum_{b=0..255} p_b * c_b``.
    Positions with zero valid mass (``<= eps``) return ``NaN``.
    """
    p = (
        probs.detach().cpu().numpy()
        if isinstance(probs, torch.Tensor)
        else np.asarray(probs)
    ).astype(np.float64)
    n_bins = int(grids.n_bins)
    if p.ndim < 2 or p.shape[-2] != grids.n_tok or p.shape[-1] not in (n_bins, n_bins + 1):
        raise ValueError(
            f"Expected probs (..., {grids.n_tok}, {n_bins} or {n_bins + 1}), got {p.shape}"
        )
    p_valid = p[..., :n_bins]
    mass = np.sum(p_valid, axis=-1, keepdims=True)
    ok = np.isfinite(p_valid).all(axis=-1) & (mass[..., 0] > float(eps))
    safe_mass = np.where(mass > float(eps), mass, 1.0)
    p_norm = np.where(ok[..., None], p_valid / safe_mass, 0.0)
    c = ordered_centres(grids)  # (n_tok, n_bins)
    expected = np.sum(p_norm * c, axis=-1)
    return np.where(ok, expected, np.nan)


# ---------------------------------------------------------------------------
# 5 ms Temporal DCT & Domain Helpers
# ---------------------------------------------------------------------------


def _interp_partial_nan_rows(seg: np.ndarray) -> np.ndarray:
    arr = np.asarray(seg, dtype=np.float64)
    _, length = arr.shape
    if length <= 1:
        return arr
    fin = np.isfinite(arr)
    cnt = fin.sum(axis=1)
    part = (cnt > 0) & (cnt < length)
    if not part.any():
        return arr
    out = arr.copy()
    x_idx = np.arange(length, dtype=np.float64)
    for row_idx in np.flatnonzero(part):
        m = fin[row_idx]
        out[row_idx] = np.interp(x_idx, x_idx[m], arr[row_idx, m])
    return out


def _dct_frame(
    u: np.ndarray,
    fi: np.ndarray,
    n_frames: int,
    k_t: int,
) -> np.ndarray:
    """Encode ``u (C, T)`` onto ``(n_frames, C, k_t)`` via edge-held interp + ``dct_values``."""
    c, _ = u.shape
    out = np.full((n_frames, c, k_t), np.nan, dtype=np.float64)
    keep = (fi >= 0) & (fi < n_frames)
    if not keep.any():
        return out
    idx = np.flatnonzero(keep)
    fi_k = fi[idx]
    u_k = u[:, idx]
    for f in np.unique(fi_k):
        cols = u_k[:, fi_k == f]
        if cols.shape[1] == 0:
            continue
        interp = _interp_partial_nan_rows(cols)
        out[int(f)] = tok_codecs.dct_values(interp, k_t)
    return out


def _idct_frame(
    vals: np.ndarray,
    fi: np.ndarray,
    n_frames: int,
) -> np.ndarray:
    """Decode ``vals (n_frames, C, k_t)`` onto ``(C, len(fi))`` using frame indices ``fi``."""
    _, c, _ = vals.shape
    n_samp = len(fi)
    out = np.full((c, n_samp), np.nan, dtype=np.float64)
    if n_samp == 0:
        return out

    dc_ok = np.isfinite(vals[..., 0])
    safe = vals.copy()
    if safe.shape[-1] > 1:
        ac_mask = dc_ok[..., None] & ~np.isfinite(safe[..., 1:])
        safe[..., 1:][ac_mask] = 0.0

    for f in np.unique(fi):
        if f < 0 or f >= n_frames:
            continue
        pos = np.flatnonzero(fi == f)
        out[:, pos] = tok_codecs.dct_decode(safe[int(f)], int(pos.size))
    return out


def _domain_from_model(
    z: np.ndarray,
    st: transform.ChannelStats,
    spec: tasks.SignalSpec,
    domain: str,
) -> np.ndarray:
    z64 = np.asarray(z, dtype=np.float64)
    if domain == "compressed":
        return z64
    if domain == "linear":
        return tok_frames.linear_from_model(z64, st)
    if domain == "signal":
        phys = transform.to_physical(z64, st)
        return (phys - float(spec.mean)) / float(spec.std)
    raise ValueError(f"unsupported domain {domain!r}")


def _physical_from_domain(
    u: np.ndarray,
    st: transform.ChannelStats,
    spec: tasks.SignalSpec,
    domain: str,
) -> np.ndarray:
    u64 = np.asarray(u, dtype=np.float64)
    if domain == "compressed":
        return transform.to_physical(u64, st)
    if domain == "linear":
        return tok_frames.from_linear(u64, st)
    if domain == "signal":
        return u64 * float(spec.std) + float(spec.mean)
    raise ValueError(f"unsupported domain {domain!r}")


def _resolve_signal_domain(st: transform.ChannelStats, asinh_domain: str) -> str:
    if st.compress == "asinh":
        return asinh_domain
    return "linear"


# ---------------------------------------------------------------------------
# CameraStatsCodecV3 (Ordered-256 upgrade of camera_fit.stats_codec)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CameraStatsCodecV3:
    """Ordered-256 soft two-bin codec for per-frame camera ``(m, log10(max(s, s_floor)))``."""

    grids: GridSet
    s_floor: float

    def __post_init__(self) -> None:
        if self.grids.n_tok != 2 or self.grids.n_val != 1:
            raise ValueError(
                f"CameraStatsCodecV3 expects (2, 1) GridSet, got {(self.grids.n_tok, self.grids.n_val)}"
            )
        if self.grids.n_bins != ORDERED_N_BINS:
            raise ValueError(
                f"CameraStatsCodecV3 requires n_bins={ORDERED_N_BINS}, got {self.grids.n_bins}"
            )

    @classmethod
    def from_camera_fit(cls, camera_fit: Any) -> CameraStatsCodecV3:
        """Upgrade a v1/v2 ``CameraFit`` (64-bin ``lo, hi, width``) to Ordered-256 without refitting."""
        g_old = camera_fit.stats_codec.grids
        g_256 = GridSet(
            np.asarray(g_old.lo, dtype=np.float64),
            np.asarray(g_old.hi, dtype=np.float64),
            np.asarray(g_old.width, dtype=np.float64),
            n_bins=ORDERED_N_BINS,
        )
        return cls(grids=g_256, s_floor=float(camera_fit.s_floor))

    @property
    def n_tok(self) -> int:
        return 2

    @property
    def codebook_size(self) -> int:
        return ORDERED_VOCAB_SIZE

    @property
    def missing_code(self) -> int:
        return ORDERED_MISSING_CODE

    def encode_soft(
        self,
        m: np.ndarray,
        s: np.ndarray,
        *,
        weight_dtype: Any = np.float16,
    ) -> tuple[np.ndarray, np.ndarray]:
        m_arr = np.asarray(m, dtype=np.float64).reshape(-1)
        s_arr = np.asarray(s, dtype=np.float64).reshape(-1)
        if m_arr.shape != s_arr.shape:
            raise ValueError(f"m and s shapes differ: {m_arr.shape} vs {s_arr.shape}")
        ok_s = np.isfinite(s_arr)
        log10_s = np.full_like(s_arr, np.nan)
        log10_s[ok_s] = np.log10(np.maximum(s_arr[ok_s], float(self.s_floor)))
        vals = np.stack([m_arr, log10_s], axis=-1)  # (F, 2)
        return encode_soft_values(self.grids, vals, weight_dtype=weight_dtype)

    def _from_vals(self, vals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        m_dec = vals[..., 0]
        log10_s = vals[..., 1]
        s_dec = np.where(np.isfinite(log10_s), np.power(10.0, log10_s), np.nan)
        return m_dec, s_dec

    def decode_codes(self, codes: torch.Tensor | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self._from_vals(decode_codes_values(self.grids, codes))

    def decode_soft_pair(
        self,
        lo_idx: torch.Tensor | np.ndarray,
        w_hi: torch.Tensor | np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        return self._from_vals(decode_soft_pair_values(self.grids, lo_idx, w_hi))

    def decode_expected(self, probs: torch.Tensor | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self._from_vals(decode_expected_values(self.grids, probs))


# ---------------------------------------------------------------------------
# Grouped 5 ms Ordered-256 Codecs (Frame-DCT & Spatial-PCA + DCT)
# ---------------------------------------------------------------------------


@dataclass
class GroupedFrameDCTCodecV3:
    """Grouped 5 ms temporal-DCT codec with Ordered-256 soft two-bin representation."""

    name: str
    signals: tuple[tasks.SignalSpec, ...]
    stats: dict[str, transform.ChannelStats]
    k_per_signal: dict[str, int]
    domains: dict[str, str]
    grids: GridSet

    def __post_init__(self) -> None:
        self._slices: dict[str, tuple[int, int, int, int]] = {}
        tok_off = 0
        for spec in self.signals:
            n_ch = int(np.prod(spec.values_shape))
            k = int(self.k_per_signal[spec.name])
            n_tok_sig = n_ch * k
            self._slices[spec.name] = (tok_off, tok_off + n_tok_sig, n_ch, k)
            tok_off += n_tok_sig
        self.n_tok = tok_off
        if self.grids.n_tok != self.n_tok or self.grids.n_val != 1:
            raise ValueError(
                f"{self.name}: grids shape {(self.grids.n_tok, self.grids.n_val)} != ({self.n_tok}, 1)"
            )

    @property
    def codebook_size(self) -> int:
        return int(self.grids.n_bins) + 1

    @property
    def missing_code(self) -> int:
        return int(self.grids.n_bins)

    def encode_values(
        self,
        shot_data: Mapping[str, cache.CachedSignal | None],
        window_t0: float,
        n_live_frames: int,
        *,
        dt_frame: float = timebase.DT_FRAME_S,
    ) -> tuple[np.ndarray, bool]:
        out = np.full((n_live_frames, self.n_tok), np.nan, dtype=np.float64)
        any_present = False
        for spec in self.signals:
            cs = shot_data.get(spec.name)
            if cs is None or cs.values.shape[-1] == 0:
                continue
            lo, hi, n_ch, k = self._slices[spec.name]
            vals = np.asarray(cs.values, dtype=np.float64)
            u = _domain_from_model(
                vals, self.stats[spec.name], spec, self.domains[spec.name]
            ).reshape(n_ch, vals.shape[-1])
            fi = timebase.sample_frame_index(
                u.shape[1], cs.t0, cs.dt, window_t0, dt_frame=dt_frame
            )
            dct_f = _dct_frame(u, fi, n_live_frames, k)  # (F, n_ch, k)
            flat = dct_f.reshape(n_live_frames, n_ch * k)
            if np.isfinite(flat).any():
                any_present = True
                out[:, lo:hi] = flat
        return out, any_present

    def encode_soft(
        self,
        shot_data: Mapping[str, cache.CachedSignal | None],
        window_t0: float,
        n_live_frames: int,
        *,
        padded_frames: int = timebase.MIN_PADDED_FRAMES,
        dt_frame: float = timebase.DT_FRAME_S,
        weight_dtype: Any = np.float16,
    ) -> tuple[torch.Tensor, torch.Tensor, bool]:
        """Encode shot -> ``(lo_idx: int16 (F_pad, n_tok), w_hi: float16 (F_pad, n_tok), present)``."""
        vals, present = self.encode_values(
            shot_data, window_t0, n_live_frames, dt_frame=dt_frame
        )
        f_pad = max(int(padded_frames), int(n_live_frames))
        codes = torch.full((f_pad, self.n_tok), PLACEHOLDER_CODE, dtype=torch.int16)
        t_wdtype = torch.float16 if weight_dtype == np.float16 else torch.float32
        w_hi = torch.zeros((f_pad, self.n_tok), dtype=t_wdtype)
        if not present:
            codes[:n_live_frames] = self.missing_code
            return codes, w_hi, False
        lo_np, w_np = encode_soft_values(self.grids, vals, weight_dtype=weight_dtype)
        codes[:n_live_frames] = torch.from_numpy(lo_np)
        w_hi[:n_live_frames] = torch.from_numpy(w_np).to(dtype=t_wdtype)
        return codes, w_hi, True

    def _vals_to_signals(
        self,
        vals: np.ndarray,
        *,
        sample_frames_by_signal: Mapping[str, np.ndarray] | None = None,
        n_frames: int | None = None,
        dt_frame: float = timebase.DT_FRAME_S,
    ) -> dict[str, np.ndarray]:
        n_f = int(n_frames) if n_frames is not None else int(vals.shape[0])
        vals = vals[:n_f]
        out: dict[str, np.ndarray] = {}
        for spec in self.signals:
            lo, hi, n_ch, k = self._slices[spec.name]
            if sample_frames_by_signal is not None and spec.name in sample_frames_by_signal:
                fi = np.asarray(sample_frames_by_signal[spec.name], dtype=np.int64)
            else:
                spf = max(1, int(round(float(dt_frame) / float(spec.dt))))
                fi = np.repeat(np.arange(n_f, dtype=np.int64), spf)
            sig_vals = vals[:, lo:hi].reshape(n_f, n_ch, k)
            u_dec = _idct_frame(sig_vals, fi, n_f).reshape(*spec.values_shape, len(fi))
            out[spec.name] = _physical_from_domain(
                u_dec, self.stats[spec.name], spec, self.domains[spec.name]
            )
        return out

    def decode_codes(
        self,
        codes: torch.Tensor | np.ndarray,
        *,
        sample_frames_by_signal: Mapping[str, np.ndarray] | None = None,
        n_frames: int | None = None,
        dt_frame: float = timebase.DT_FRAME_S,
    ) -> dict[str, np.ndarray]:
        vals = decode_codes_values(self.grids, codes)
        return self._vals_to_signals(
            vals,
            sample_frames_by_signal=sample_frames_by_signal,
            n_frames=n_frames,
            dt_frame=dt_frame,
        )

    def decode_soft_pair(
        self,
        lo_idx: torch.Tensor | np.ndarray,
        w_hi: torch.Tensor | np.ndarray,
        *,
        sample_frames_by_signal: Mapping[str, np.ndarray] | None = None,
        n_frames: int | None = None,
        dt_frame: float = timebase.DT_FRAME_S,
    ) -> dict[str, np.ndarray]:
        vals = decode_soft_pair_values(self.grids, lo_idx, w_hi)
        return self._vals_to_signals(
            vals,
            sample_frames_by_signal=sample_frames_by_signal,
            n_frames=n_frames,
            dt_frame=dt_frame,
        )

    def decode_expected(
        self,
        probs: torch.Tensor | np.ndarray,
        *,
        sample_frames_by_signal: Mapping[str, np.ndarray] | None = None,
        n_frames: int | None = None,
        dt_frame: float = timebase.DT_FRAME_S,
    ) -> dict[str, np.ndarray]:
        vals = decode_expected_values(self.grids, probs)
        return self._vals_to_signals(
            vals,
            sample_frames_by_signal=sample_frames_by_signal,
            n_frames=n_frames,
            dt_frame=dt_frame,
        )

    decode_to_signals = decode_codes


@dataclass
class PCABlockV3:
    """Spatial ridge-PCA sub-block inside :class:`GroupedPCADCTCodecV3`."""

    spec: tasks.SignalSpec
    stats: transform.ChannelStats
    profile_mean: np.ndarray  # (D,)
    basis: np.ndarray         # (n_comp, D)
    eigenvalues: np.ndarray   # (n_comp,)
    n_comp: int
    k_t: int = 1
    domain: str = "signal"
    ridge: float = 0.0

    @property
    def n_points(self) -> int:
        return int(np.prod(self.spec.values_shape))

    @property
    def n_tok(self) -> int:
        return int(self.n_comp) * int(self.k_t)

    def min_valid_points(self) -> int:
        return max(1, min(self.n_points, max(int(self.n_comp), self.n_points // 2)))

    def project_samples(self, u: np.ndarray) -> np.ndarray:
        t_len = u.shape[-1]
        r = u.reshape(self.n_points, t_len).T - self.profile_mean  # (T, D)
        a = np.full((t_len, self.n_comp), np.nan, dtype=np.float64)
        e = self.eigenvalues[: self.n_comp]
        active = np.flatnonzero(e > 0)
        ok = np.isfinite(r)
        min_valid = self.min_valid_points()
        has = ok.sum(axis=1) >= min_valid
        a[has] = 0.0
        if len(active) and has.any():
            lam = max(float(self.ridge), 1e-10 * float(e[0]))
            b = self.basis[: self.n_comp][active]  # (m, D)
            pen = lam / e[active]
            packed = np.packbits(ok, axis=1)
            _, first, inverse = np.unique(
                packed, axis=0, return_index=True, return_inverse=True
            )
            inverse = inverse.reshape(-1)
            for g in range(len(first)):
                rows = np.flatnonzero((inverse == g) & has)
                if not len(rows):
                    continue
                v = ok[first[g]]
                bv = b[:, v]
                unobs = np.maximum(0.0, 1.0 - (bv * bv).sum(axis=1))
                extra_pen = 0.2 * (unobs * unobs) / np.maximum(e[active], 1e-6)
                sol = np.linalg.solve(
                    bv @ bv.T + np.diag(pen + extra_pen),
                    bv @ r[np.ix_(rows, np.flatnonzero(v))].T,
                )
                a[np.ix_(rows, active)] = sol.T
        return a.T  # (n_comp, T)

    def reconstruct_samples(self, a: np.ndarray) -> np.ndarray:
        dom = self.profile_mean + a.T @ self.basis[: self.n_comp]
        return dom.T.reshape(*self.spec.values_shape, a.shape[1])


@dataclass
class GroupedPCADCTCodecV3:
    """Grouped 5 ms spatial ridge-PCA + temporal-DCT codec with Ordered-256 soft two-bin."""

    name: str
    blocks: tuple[PCABlockV3, ...]
    grids: GridSet

    def __post_init__(self) -> None:
        self._slices: dict[str, tuple[int, int]] = {}
        off = 0
        for blk in self.blocks:
            n_t = blk.n_tok
            self._slices[blk.spec.name] = (off, off + n_t)
            off += n_t
        self.n_tok = off
        if self.grids.n_tok != self.n_tok or self.grids.n_val != 1:
            raise ValueError(
                f"{self.name}: grids shape {(self.grids.n_tok, self.grids.n_val)} != ({self.n_tok}, 1)"
            )

    @property
    def signals(self) -> tuple[tasks.SignalSpec, ...]:
        return tuple(blk.spec for blk in self.blocks)

    @property
    def codebook_size(self) -> int:
        return int(self.grids.n_bins) + 1

    @property
    def missing_code(self) -> int:
        return int(self.grids.n_bins)

    def encode_values(
        self,
        shot_data: Mapping[str, cache.CachedSignal | None],
        window_t0: float,
        n_live_frames: int,
        *,
        dt_frame: float = timebase.DT_FRAME_S,
    ) -> tuple[np.ndarray, bool]:
        out = np.full((n_live_frames, self.n_tok), np.nan, dtype=np.float64)
        any_present = False
        for blk in self.blocks:
            cs = shot_data.get(blk.spec.name)
            if cs is None or cs.values.shape[-1] == 0:
                continue
            lo, hi = self._slices[blk.spec.name]
            u = _domain_from_model(cs.values, blk.stats, blk.spec, blk.domain)
            scores = blk.project_samples(u)
            fi = timebase.sample_frame_index(
                scores.shape[1], cs.t0, cs.dt, window_t0, dt_frame=dt_frame
            )
            dct_f = _dct_frame(scores, fi, n_live_frames, blk.k_t)
            flat = dct_f.reshape(n_live_frames, blk.n_tok)
            if np.isfinite(flat).any():
                any_present = True
                out[:, lo:hi] = flat
        return out, any_present

    def encode_soft(
        self,
        shot_data: Mapping[str, cache.CachedSignal | None],
        window_t0: float,
        n_live_frames: int,
        *,
        padded_frames: int = timebase.MIN_PADDED_FRAMES,
        dt_frame: float = timebase.DT_FRAME_S,
        weight_dtype: Any = np.float16,
    ) -> tuple[torch.Tensor, torch.Tensor, bool]:
        vals, present = self.encode_values(
            shot_data, window_t0, n_live_frames, dt_frame=dt_frame
        )
        f_pad = max(int(padded_frames), int(n_live_frames))
        codes = torch.full((f_pad, self.n_tok), PLACEHOLDER_CODE, dtype=torch.int16)
        t_wdtype = torch.float16 if weight_dtype == np.float16 else torch.float32
        w_hi = torch.zeros((f_pad, self.n_tok), dtype=t_wdtype)
        if not present:
            codes[:n_live_frames] = self.missing_code
            return codes, w_hi, False
        lo_np, w_np = encode_soft_values(self.grids, vals, weight_dtype=weight_dtype)
        codes[:n_live_frames] = torch.from_numpy(lo_np)
        w_hi[:n_live_frames] = torch.from_numpy(w_np).to(dtype=t_wdtype)
        return codes, w_hi, True

    def _vals_to_signals(
        self,
        vals: np.ndarray,
        *,
        sample_frames_by_signal: Mapping[str, np.ndarray] | None = None,
        n_frames: int | None = None,
        dt_frame: float = timebase.DT_FRAME_S,
    ) -> dict[str, np.ndarray]:
        n_f = int(n_frames) if n_frames is not None else int(vals.shape[0])
        vals = vals[:n_f]
        out: dict[str, np.ndarray] = {}
        for blk in self.blocks:
            lo, hi = self._slices[blk.spec.name]
            if (
                sample_frames_by_signal is not None
                and blk.spec.name in sample_frames_by_signal
            ):
                fi = np.asarray(sample_frames_by_signal[blk.spec.name], dtype=np.int64)
            else:
                spf = max(1, int(round(float(dt_frame) / float(blk.spec.dt))))
                fi = np.repeat(np.arange(n_f, dtype=np.int64), spf)
            sig_vals = vals[:, lo:hi].reshape(n_f, blk.n_comp, blk.k_t)
            a_dec = _idct_frame(sig_vals, fi, n_f)
            dom_dec = blk.reconstruct_samples(a_dec)
            phys = _physical_from_domain(dom_dec, blk.stats, blk.spec, blk.domain)
            if blk.spec.name in (THOMSON_TE_SIGNAL, THOMSON_NE_SIGNAL):
                phys = np.maximum(phys, 0.0)
            out[blk.spec.name] = phys
        return out

    def decode_codes(
        self,
        codes: torch.Tensor | np.ndarray,
        *,
        sample_frames_by_signal: Mapping[str, np.ndarray] | None = None,
        n_frames: int | None = None,
        dt_frame: float = timebase.DT_FRAME_S,
    ) -> dict[str, np.ndarray]:
        vals = decode_codes_values(self.grids, codes)
        return self._vals_to_signals(
            vals,
            sample_frames_by_signal=sample_frames_by_signal,
            n_frames=n_frames,
            dt_frame=dt_frame,
        )

    def decode_soft_pair(
        self,
        lo_idx: torch.Tensor | np.ndarray,
        w_hi: torch.Tensor | np.ndarray,
        *,
        sample_frames_by_signal: Mapping[str, np.ndarray] | None = None,
        n_frames: int | None = None,
        dt_frame: float = timebase.DT_FRAME_S,
    ) -> dict[str, np.ndarray]:
        vals = decode_soft_pair_values(self.grids, lo_idx, w_hi)
        return self._vals_to_signals(
            vals,
            sample_frames_by_signal=sample_frames_by_signal,
            n_frames=n_frames,
            dt_frame=dt_frame,
        )

    def decode_expected(
        self,
        probs: torch.Tensor | np.ndarray,
        *,
        sample_frames_by_signal: Mapping[str, np.ndarray] | None = None,
        n_frames: int | None = None,
        dt_frame: float = timebase.DT_FRAME_S,
    ) -> dict[str, np.ndarray]:
        vals = decode_expected_values(self.grids, probs)
        return self._vals_to_signals(
            vals,
            sample_frames_by_signal=sample_frames_by_signal,
            n_frames=n_frames,
            dt_frame=dt_frame,
        )

    decode_to_signals = decode_codes


# ---------------------------------------------------------------------------
# FixedCodecBundleV3: all 6 Ordered-256 signal groups (319 tokens/frame)
# ---------------------------------------------------------------------------


@dataclass
class FixedCodecBundleV3:
    """Container of all 6 grouped 5 ms Ordered-256 soft codecs (319 tokens/frame, vocab 257)."""

    codecs: dict[str, GroupedFrameDCTCodecV3 | GroupedPCADCTCodecV3]

    def __post_init__(self) -> None:
        missing = set(GROUP_NAMES) - set(self.codecs)
        if missing:
            raise ValueError(f"FixedCodecBundleV3 missing groups: {sorted(missing)}")
        seen_sigs: list[str] = []
        for g in GROUP_NAMES:
            for s in self.codecs[g].signals:
                seen_sigs.append(s.name)
        if set(seen_sigs) != set(ALL_FIXED_V3_SIGNALS):
            raise ValueError(
                f"signal coverage mismatch: {set(seen_sigs) ^ set(ALL_FIXED_V3_SIGNALS)}"
            )

    @property
    def signal_names(self) -> tuple[str, ...]:
        return ALL_FIXED_V3_SIGNALS

    def n_tokens(self) -> dict[str, int]:
        return {g: int(self.codecs[g].n_tok) for g in GROUP_NAMES}

    def encode_frame_soft(
        self,
        shot_data: Mapping[str, cache.CachedSignal | None],
        window_t0: float,
        n_live_frames: int,
        *,
        padded_frames: int = timebase.MIN_PADDED_FRAMES,
        dt_frame: float = timebase.DT_FRAME_S,
        weight_dtype: Any = np.float16,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, bool]]:
        """Encode all 6 groups -> ``(codes_i16, soft_hi_w_f16, present)``."""
        codes: dict[str, torch.Tensor] = {}
        soft_w: dict[str, torch.Tensor] = {}
        present: dict[str, bool] = {}
        for g in GROUP_NAMES:
            c, w, p = self.codecs[g].encode_soft(
                shot_data,
                window_t0,
                n_live_frames,
                padded_frames=padded_frames,
                dt_frame=dt_frame,
                weight_dtype=weight_dtype,
            )
            codes[g] = c
            soft_w[g] = w
            present[g] = p
        return codes, soft_w, present

    def decode_codes_to_signals(
        self,
        codes_dict: Mapping[str, torch.Tensor | np.ndarray],
        *,
        sample_frames_by_signal: Mapping[str, np.ndarray] | None = None,
        n_frames: int | None = None,
        dt_frame: float = timebase.DT_FRAME_S,
    ) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for g in GROUP_NAMES:
            if g not in codes_dict:
                continue
            out.update(
                self.codecs[g].decode_codes(
                    codes_dict[g],
                    sample_frames_by_signal=sample_frames_by_signal,
                    n_frames=n_frames,
                    dt_frame=dt_frame,
                )
            )
        return out

    def decode_soft_to_signals(
        self,
        codes_dict: Mapping[str, torch.Tensor | np.ndarray],
        soft_w_dict: Mapping[str, torch.Tensor | np.ndarray],
        *,
        sample_frames_by_signal: Mapping[str, np.ndarray] | None = None,
        n_frames: int | None = None,
        dt_frame: float = timebase.DT_FRAME_S,
    ) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for g in GROUP_NAMES:
            if g not in codes_dict:
                continue
            out.update(
                self.codecs[g].decode_soft_pair(
                    codes_dict[g],
                    soft_w_dict[g],
                    sample_frames_by_signal=sample_frames_by_signal,
                    n_frames=n_frames,
                    dt_frame=dt_frame,
                )
            )
        return out

    def decode_expected_to_signals(
        self,
        probs_dict: Mapping[str, torch.Tensor | np.ndarray],
        *,
        sample_frames_by_signal: Mapping[str, np.ndarray] | None = None,
        n_frames: int | None = None,
        dt_frame: float = timebase.DT_FRAME_S,
    ) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for g in GROUP_NAMES:
            if g not in probs_dict:
                continue
            out.update(
                self.codecs[g].decode_expected(
                    probs_dict[g],
                    sample_frames_by_signal=sample_frames_by_signal,
                    n_frames=n_frames,
                    dt_frame=dt_frame,
                )
            )
        return out

    decode_to_signals = decode_codes_to_signals

    def save(self, out_dir: Path | str) -> tuple[Path, Path]:
        """Save ``fixed_codecs_v3.npz`` and ``fixed_codecs_v3.json`` atomically."""
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        npz_path = out_path / "fixed_codecs_v3.npz"
        json_path = out_path / "fixed_codecs_v3.json"

        arrays: dict[str, np.ndarray] = {}
        meta: dict[str, Any] = {
            "schema_version": "mast_v3_ordered256_v1",
            "dt_frame": timebase.DT_FRAME_S,
            "vocab_size": ORDERED_VOCAB_SIZE,
            "n_bins": ORDERED_N_BINS,
            "missing_code": ORDERED_MISSING_CODE,
            "groups": {},
        }

        for g in GROUP_NAMES:
            codec = self.codecs[g]
            arrays[f"{g}::grid_lo"] = np.asarray(codec.grids.lo, dtype=np.float64)
            arrays[f"{g}::grid_hi"] = np.asarray(codec.grids.hi, dtype=np.float64)
            arrays[f"{g}::grid_width"] = np.asarray(codec.grids.width, dtype=np.float64)

            if isinstance(codec, GroupedFrameDCTCodecV3):
                meta["groups"][g] = {
                    "kind": "frame_dct",
                    "n_tok": int(codec.n_tok),
                    "signals": [s.name for s in codec.signals],
                    "k_per_signal": {str(k): int(v) for k, v in codec.k_per_signal.items()},
                    "domains": dict(codec.domains),
                }
                for s in codec.signals:
                    st = codec.stats[s.name]
                    arrays[f"{g}::st::{s.name}::compress"] = np.array(st.compress)
                    arrays[f"{g}::st::{s.name}::scale"] = np.asarray(st.scale, dtype=np.float64)
                    arrays[f"{g}::st::{s.name}::mean"] = np.asarray(st.mean, dtype=np.float64)
                    arrays[f"{g}::st::{s.name}::std"] = np.asarray(st.std, dtype=np.float64)
            elif isinstance(codec, GroupedPCADCTCodecV3):
                blocks_meta = []
                for blk in codec.blocks:
                    sn = blk.spec.name
                    blocks_meta.append(
                        {
                            "signal": sn,
                            "n_comp": int(blk.n_comp),
                            "k_t": int(blk.k_t),
                            "domain": blk.domain,
                            "ridge": float(blk.ridge),
                        }
                    )
                    arrays[f"{g}::pca::{sn}::profile_mean"] = blk.profile_mean
                    arrays[f"{g}::pca::{sn}::basis"] = blk.basis
                    arrays[f"{g}::pca::{sn}::eigenvalues"] = blk.eigenvalues
                    arrays[f"{g}::st::{sn}::compress"] = np.array(blk.stats.compress)
                    arrays[f"{g}::st::{sn}::scale"] = np.asarray(blk.stats.scale, dtype=np.float64)
                    arrays[f"{g}::st::{sn}::mean"] = np.asarray(blk.stats.mean, dtype=np.float64)
                    arrays[f"{g}::st::{sn}::std"] = np.asarray(blk.stats.std, dtype=np.float64)
                meta["groups"][g] = {
                    "kind": "pca_dct",
                    "n_tok": int(codec.n_tok),
                    "blocks": blocks_meta,
                }

        tmp_npz = npz_path.with_name(f"{npz_path.name}.{os.getpid()}.tmp.npz")
        tmp_json = json_path.with_name(f"{json_path.name}.{os.getpid()}.tmp")
        try:
            np.savez(tmp_npz, **arrays)
            os.replace(tmp_npz, npz_path)
            tmp_json.write_text(
                json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            os.replace(tmp_json, json_path)
        finally:
            tmp_npz.unlink(missing_ok=True)
            tmp_json.unlink(missing_ok=True)
        return npz_path, json_path

    @classmethod
    def load(cls, path_or_dir: Path | str) -> FixedCodecBundleV3:
        """Load saved :class:`FixedCodecBundleV3` from ``fixed_codecs_v3.{npz,json}``."""
        p = Path(path_or_dir)
        out_dir = p if p.is_dir() else p.parent
        meta = json.loads((out_dir / "fixed_codecs_v3.json").read_text(encoding="utf-8"))
        n_bins = int(meta.get("n_bins", ORDERED_N_BINS))
        specs = _signal_specs_map()

        codecs: dict[str, GroupedFrameDCTCodecV3 | GroupedPCADCTCodecV3] = {}
        with np.load(out_dir / "fixed_codecs_v3.npz", allow_pickle=False) as z:
            for g in GROUP_NAMES:
                gm = meta["groups"][g]
                grids = GridSet(
                    np.asarray(z[f"{g}::grid_lo"], dtype=np.float64),
                    np.asarray(z[f"{g}::grid_hi"], dtype=np.float64),
                    np.asarray(z[f"{g}::grid_width"], dtype=np.float64),
                    n_bins=n_bins,
                )
                if gm["kind"] == "frame_dct":
                    sigs = tuple(specs[sn] for sn in gm["signals"])
                    stats_map = {
                        sn: transform.ChannelStats(
                            str(z[f"{g}::st::{sn}::compress"]),
                            np.asarray(z[f"{g}::st::{sn}::scale"], dtype=np.float64),
                            np.asarray(z[f"{g}::st::{sn}::mean"], dtype=np.float64),
                            np.asarray(z[f"{g}::st::{sn}::std"], dtype=np.float64),
                        )
                        for sn in gm["signals"]
                    }
                    codecs[g] = GroupedFrameDCTCodecV3(
                        name=g,
                        signals=sigs,
                        stats=stats_map,
                        k_per_signal={str(k): int(v) for k, v in gm["k_per_signal"].items()},
                        domains=dict(gm["domains"]),
                        grids=grids,
                    )
                elif gm["kind"] == "pca_dct":
                    blocks = []
                    for bm in gm["blocks"]:
                        sn = str(bm["signal"])
                        st = transform.ChannelStats(
                            str(z[f"{g}::st::{sn}::compress"]),
                            np.asarray(z[f"{g}::st::{sn}::scale"], dtype=np.float64),
                            np.asarray(z[f"{g}::st::{sn}::mean"], dtype=np.float64),
                            np.asarray(z[f"{g}::st::{sn}::std"], dtype=np.float64),
                        )
                        blocks.append(
                            PCABlockV3(
                                spec=specs[sn],
                                stats=st,
                                profile_mean=np.asarray(
                                    z[f"{g}::pca::{sn}::profile_mean"], dtype=np.float64
                                ),
                                basis=np.asarray(z[f"{g}::pca::{sn}::basis"], dtype=np.float64),
                                eigenvalues=np.asarray(
                                    z[f"{g}::pca::{sn}::eigenvalues"], dtype=np.float64
                                ),
                                n_comp=int(bm["n_comp"]),
                                k_t=int(bm["k_t"]),
                                domain=str(bm["domain"]),
                                ridge=float(bm.get("ridge", 0.0)),
                            )
                        )
                    codecs[g] = GroupedPCADCTCodecV3(name=g, blocks=tuple(blocks), grids=grids)
                else:
                    raise ValueError(f"unknown codec kind {gm['kind']!r} for {g}")
        return cls(codecs=codecs)


def fit_fixed_codec_bundle_v3(
    train_shots: Sequence[int | str],
    *,
    val_shots: Sequence[int | str] = (),
    test_shots: Sequence[int | str] = (),
    cache_v1_dir: Path | str = timebase.CACHE_V1_DEFAULT,
    zarr_root: Path | str = group5_tasks.TOKAMARK_ZARR_DEFAULT,
    level2_dir: Path | str = actuators.LEVEL2_DEFAULT,
    max_shots: int = 2000,
    seed: int = 0,
    n_bins: int = ORDERED_N_BINS,
    margin: float = 0.05,
    efit_asinh_domain: str = "compressed",
    magnetics_asinh_domain: str = "compressed",
    actuators_asinh_domain: str = "compressed",
    dt_frame: float = timebase.DT_FRAME_S,
) -> FixedCodecBundleV3:
    """Fit all 6 grouped 5 ms Ordered-256 soft codecs strictly on ``train_shots``."""
    train_sorted = sorted({int(s) for s in train_shots})
    if not train_sorted:
        raise ValueError("fit_fixed_codec_bundle_v3: train_shots cannot be empty")
    forbidden = {int(s) for s in val_shots} | {int(s) for s in test_shots}
    overlap = set(train_sorted) & forbidden
    if overlap:
        raise ValueError(
            f"fit_fixed_codec_bundle_v3: train_shots overlaps val/test on {len(overlap)} shots"
        )

    v1_root = Path(cache_v1_dir)
    all_stats = transform.load_stats(v1_root / "stats.npz")
    specs = _signal_specs_map()
    ip_stats = all_stats[timebase.PLASMA_IP_SIGNAL]

    # Identity stats for physical-Volt Group 5 gas valves
    g5_stats = _identity_channel_stats((6,))
    all_stats_ext = dict(all_stats)
    all_stats_ext[group5_tasks.GAS_VALVE_G5_SIGNAL] = g5_stats

    if max_shots > 0 and len(train_sorted) > int(max_shots):
        rng = np.random.default_rng(int(seed))
        shots_sel = sorted(
            int(s) for s in rng.choice(train_sorted, size=int(max_shots), replace=False)
        )
    else:
        shots_sel = train_sorted

    efit_scalars_specs = tuple(specs[s] for s in EFIT_SCALAR_SIGNALS)
    efit_scalars_k = {s: EFIT_SCALARS_KT for s in EFIT_SCALAR_SIGNALS}
    efit_scalars_domains = {
        s: _resolve_signal_domain(all_stats_ext[s], efit_asinh_domain)
        for s in EFIT_SCALAR_SIGNALS
    }

    mag_specs = tuple(specs[s] for s in MAGNETICS_SLOW_SIGNALS)
    mag_k = dict(MAGNETICS_SLOW_KT)
    mag_domains = {
        s: _resolve_signal_domain(all_stats_ext[s], magnetics_asinh_domain)
        for s in MAGNETICS_SLOW_SIGNALS
    }

    act_out_specs = tuple(specs[s] for s in ACTUATORS_OUT_SIGNALS)
    act_out_k = dict(ACTUATORS_OUT_KT)
    act_out_domains = {
        s: _resolve_signal_domain(all_stats_ext[s], actuators_asinh_domain)
        for s in ACTUATORS_OUT_SIGNALS
    }

    pca_specs = {
        s: specs[s]
        for s in (*EFIT_SHAPE_SIGNALS, THOMSON_TE_SIGNAL, THOMSON_NE_SIGNAL)
    }
    pca_sample_rows: dict[str, list[np.ndarray]] = {s: [] for s in pca_specs}

    efit_dct_samples: list[np.ndarray] = []
    mag_dct_samples: list[np.ndarray] = []
    act_dct_samples: list[np.ndarray] = []
    shot_windows: list[tuple[int, float, int]] = []

    h5_read_names = sorted(
        {
            s
            for s in (*ALL_FIXED_V3_SIGNALS, timebase.PLASMA_IP_SIGNAL)
            if s != group5_tasks.GAS_VALVE_G5_SIGNAL
        }
    )

    def _collect_frame_dct(
        sd_map: Mapping[str, cache.CachedSignal | None],
        sig_specs: tuple[tasks.SignalSpec, ...],
        k_map: Mapping[str, int],
        dom_map: Mapping[str, str],
        w_t0: float,
        n_live: int,
    ) -> np.ndarray:
        n_tok = sum(int(np.prod(sp.values_shape)) * int(k_map[sp.name]) for sp in sig_specs)
        mat = np.full((n_live, n_tok), np.nan, dtype=np.float64)
        off = 0
        for sp in sig_specs:
            n_ch = int(np.prod(sp.values_shape))
            k = int(k_map[sp.name])
            n_t = n_ch * k
            cs = sd_map.get(sp.name)
            if cs is not None and cs.values.shape[-1] > 0:
                u = _domain_from_model(
                    cs.values, all_stats_ext[sp.name], sp, dom_map[sp.name]
                ).reshape(n_ch, -1)
                fi = timebase.sample_frame_index(
                    u.shape[1], cs.t0, cs.dt, w_t0, dt_frame=dt_frame
                )
                mat[:, off : off + n_t] = _dct_frame(u, fi, n_live, k).reshape(n_live, n_t)
            off += n_t
        return mat

    for shot in shots_sel:
        h5_path = v1_root / "shots" / f"{shot}.h5"
        if not h5_path.is_file():
            continue
        sd = cache.read_shot(h5_path, h5_read_names)
        grid, _ = timebase.shot_window_span(sd, ip_stats, dt_frame=dt_frame)
        if grid is None:
            continue
        w_t0 = float(grid["window_t0"])
        n_live = int(grid["n_live_frames"])
        shot_windows.append((shot, w_t0, n_live))

        # Attach G5 gas valves if present on disk (may be None on post-25k campaigns)
        sd_full = dict(sd)
        sd_full[group5_tasks.GAS_VALVE_G5_SIGNAL] = group5_tasks.load_g5_gas_valves_cached_signal(
            shot, zarr_root=zarr_root, level2_dir=level2_dir
        )

        # PCA rows (signal domain)
        for sn, spec in pca_specs.items():
            cs = sd_full.get(sn)
            if cs is None or cs.values.shape[-1] == 0:
                continue
            fi = timebase.sample_frame_index(
                cs.values.shape[-1], cs.t0, cs.dt, w_t0, dt_frame=dt_frame
            )
            in_win = (fi >= 0) & (fi < n_live)
            if not in_win.any():
                continue
            u = _domain_from_model(cs.values[..., in_win], all_stats_ext[sn], spec, "signal")
            d = int(np.prod(spec.values_shape))
            rows = u.reshape(d, -1).T
            n_comp_s = EFIT_SHAPE_N_COMP[sn] if sn in EFIT_SHAPE_N_COMP else THOMSON_N_COMP
            min_v = max(1, min(d, max(int(n_comp_s), d // 2)))
            valid_rows = np.isfinite(rows).sum(axis=1) >= min_v
            if valid_rows.any():
                pca_sample_rows[sn].append(rows[valid_rows].astype(np.float32))

        efit_mat = _collect_frame_dct(
            sd_full, efit_scalars_specs, efit_scalars_k, efit_scalars_domains, w_t0, n_live
        )
        if np.isfinite(efit_mat).any():
            efit_dct_samples.append(efit_mat)

        mag_mat = _collect_frame_dct(
            sd_full, mag_specs, mag_k, mag_domains, w_t0, n_live
        )
        if np.isfinite(mag_mat).any():
            mag_dct_samples.append(mag_mat)

        act_mat = _collect_frame_dct(
            sd_full, act_out_specs, act_out_k, act_out_domains, w_t0, n_live
        )
        if np.isfinite(act_mat).any():
            act_dct_samples.append(act_mat)

    if not shot_windows:
        raise RuntimeError("fit_fixed_codec_bundle_v3: no valid training shots loaded")

    def _fit_grid_from_rows(
        rows_list: list[np.ndarray], fallback_bounds: tuple[float, float, float] | None = None
    ) -> GridSet:
        stacked = np.concatenate(rows_list, axis=0)  # (N_frames, n_tok)
        lo, hi, width = fit_ranges(stacked[:, :, None], margin=float(margin))
        if fallback_bounds is not None:
            fb_lo, fb_hi, fb_w = fallback_bounds
            missing_col = ~np.isfinite(lo)
            if missing_col.any():
                lo = np.where(missing_col, fb_lo, lo)
                hi = np.where(missing_col, fb_hi, hi)
                width = np.where(missing_col, fb_w, width)
        return GridSet(lo, hi, width, n_bins=int(n_bins))

    efit_scalars_codec = GroupedFrameDCTCodecV3(
        name="efit_scalars",
        signals=efit_scalars_specs,
        stats={s: all_stats_ext[s] for s in EFIT_SCALAR_SIGNALS},
        k_per_signal=efit_scalars_k,
        domains=efit_scalars_domains,
        grids=_fit_grid_from_rows(efit_dct_samples),
    )

    mag_slow_codec = GroupedFrameDCTCodecV3(
        name="magnetics_slow",
        signals=mag_specs,
        stats={s: all_stats_ext[s] for s in MAGNETICS_SLOW_SIGNALS},
        k_per_signal=mag_k,
        domains=mag_domains,
        grids=_fit_grid_from_rows(mag_dct_samples),
    )

    # Fallback physical-Volt range [-70, 130, 15] only if a synthetic train set has no G5 valves
    act_out_codec = GroupedFrameDCTCodecV3(
        name="actuators_out",
        signals=act_out_specs,
        stats={s: all_stats_ext[s] for s in ACTUATORS_OUT_SIGNALS},
        k_per_signal=act_out_k,
        domains=act_out_domains,
        grids=_fit_grid_from_rows(act_dct_samples, fallback_bounds=(-70.0, 130.0, 15.0)),
    )

    # Fit spatial ridge-PCA bases
    pca_blocks: dict[str, PCABlockV3] = {}
    n_comp_map = {
        **EFIT_SHAPE_N_COMP,
        THOMSON_TE_SIGNAL: THOMSON_N_COMP,
        THOMSON_NE_SIGNAL: THOMSON_N_COMP,
    }
    k_t_map = {
        **{s: EFIT_SHAPE_KT for s in EFIT_SHAPE_SIGNALS},
        THOMSON_TE_SIGNAL: THOMSON_KT,
        THOMSON_NE_SIGNAL: THOMSON_KT,
    }
    for sn, rows_list in pca_sample_rows.items():
        if not rows_list:
            raise RuntimeError(f"fit_fixed_codec_bundle_v3: no training samples for PCA signal {sn}")
        mat = np.concatenate(rows_list, axis=0)
        n_comp = n_comp_map[sn]
        p_mean, basis, eig, total_var = tok_codecs.fit_pca(mat, n_comp)
        d_pts = int(np.prod(pca_specs[sn].values_shape))
        partly_valid = not bool(np.isfinite(mat).all())
        ridge_val = (
            max(0.0, float(total_var - float(np.asarray(eig)[:n_comp].sum())) / max(1, d_pts))
            if partly_valid
            else 0.0
        )
        pca_blocks[sn] = PCABlockV3(
            spec=pca_specs[sn],
            stats=all_stats_ext[sn],
            profile_mean=p_mean,
            basis=basis,
            eigenvalues=eig,
            n_comp=n_comp,
            k_t=k_t_map[sn],
            domain="signal",
            ridge=ridge_val,
        )

    # Second pass: fit GridSets for the 3 PCA+DCT groups
    pca_groups: dict[str, tuple[PCABlockV3, ...]] = {
        "efit_shape_psi": tuple(pca_blocks[s] for s in EFIT_SHAPE_SIGNALS),
        "thomson_te": (pca_blocks[THOMSON_TE_SIGNAL],),
        "thomson_ne": (pca_blocks[THOMSON_NE_SIGNAL],),
    }
    pca_dct_samples: dict[str, list[np.ndarray]] = {g: [] for g in pca_groups}
    pca_sig_names = list(pca_specs.keys())

    for shot, w_t0, n_live in shot_windows:
        sd = cache.read_shot(v1_root / "shots" / f"{shot}.h5", pca_sig_names)
        for g, blks in pca_groups.items():
            n_tok_g = sum(b.n_tok for b in blks)
            mat = np.full((n_live, n_tok_g), np.nan, dtype=np.float64)
            off = 0
            any_ok = False
            for blk in blks:
                cs = sd.get(blk.spec.name)
                if cs is not None and cs.values.shape[-1] > 0:
                    u = _domain_from_model(cs.values, blk.stats, blk.spec, blk.domain)
                    scores = blk.project_samples(u)
                    fi = timebase.sample_frame_index(
                        scores.shape[1], cs.t0, cs.dt, w_t0, dt_frame=dt_frame
                    )
                    dct_f = _dct_frame(scores, fi, n_live, blk.k_t).reshape(n_live, blk.n_tok)
                    if np.isfinite(dct_f).any():
                        mat[:, off : off + blk.n_tok] = dct_f
                        any_ok = True
                off += blk.n_tok
            if any_ok:
                pca_dct_samples[g].append(mat)

    codecs_dict: dict[str, GroupedFrameDCTCodecV3 | GroupedPCADCTCodecV3] = {
        "efit_scalars": efit_scalars_codec,
        "efit_shape_psi": GroupedPCADCTCodecV3(
            name="efit_shape_psi",
            blocks=pca_groups["efit_shape_psi"],
            grids=_fit_grid_from_rows(pca_dct_samples["efit_shape_psi"]),
        ),
        "thomson_te": GroupedPCADCTCodecV3(
            name="thomson_te",
            blocks=pca_groups["thomson_te"],
            grids=_fit_grid_from_rows(pca_dct_samples["thomson_te"]),
        ),
        "thomson_ne": GroupedPCADCTCodecV3(
            name="thomson_ne",
            blocks=pca_groups["thomson_ne"],
            grids=_fit_grid_from_rows(pca_dct_samples["thomson_ne"]),
        ),
        "magnetics_slow": mag_slow_codec,
        "actuators_out": act_out_codec,
    }
    return FixedCodecBundleV3(codecs=codecs_dict)
