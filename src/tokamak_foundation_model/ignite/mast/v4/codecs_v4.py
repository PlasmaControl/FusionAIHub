"""Tier-1 FAIR-MAST v4 codecs: Ordered-256 soft two-bin fixed codecs + 50 kHz boxcar sxr_tangential."""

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

from ...config import FastTSCodecConfig, fastts_raw_config
from .. import cache, transform
from ..tokenizers.grid import GridSet, fit_ranges
from ..v3 import fastts_data_v3, fixed_codecs
from . import actuators_v4, timebase_v4

ORDERED_N_BINS: int = timebase_v4.ORDERED_N_BINS
ORDERED_MISSING_CODE: int = timebase_v4.ORDERED_MISSING_CODE
ORDERED_VOCAB_SIZE: int = timebase_v4.ORDERED_VOCAB_SIZE
PLACEHOLDER_CODE: int = timebase_v4.PLACEHOLDER_CODE

# ---------------------------------------------------------------------------
# Tier-1 FAIR-MAST v4 Fixed Codec Specifications
# ---------------------------------------------------------------------------

BOLO_POWER_CH: int = 32
BOLO_POWER_N_COMP: int = 8
BOLO_N_TOK: int = BOLO_POWER_N_COMP + 1  # 9 (8-PC 32-ch power + 1 power_radiated_total)
BOLO_POWER_CLIP: tuple[float, float] = (-5.0e5, 2.0e6)
BOLO_POWER_ASINH_SCALE: float = 1.0e4
BOLO_TOTAL_CLIP: tuple[float, float] = (-5.0e5, 5.0e6)
BOLO_TOTAL_ASINH_SCALE: float = 1.0e5

SUMMARY_EXTRA_SPECS: tuple[tuple[str, str, str, str, float, float, float], ...] = (
    # (name, l2_group, l2_var, xform, clip_lo, clip_hi, scale)
    ("summary/power_radiated", "summary", "power_radiated", "asinh", -5.0e5, 5.0e6, 1.0e5),
    ("summary/power_ohm", "summary", "power_ohm", "asinh", -2.0e6, 5.0e6, 5.0e5),
    ("summary/neutron_rates_total", "summary", "neutron_rates_total", "log10", 1.0e8, 1.0e17, 1.0),
    ("equilibrium/wmhd", "equilibrium", "wmhd", "asinh", 0.0, 5.0e5, 5.0e4),
    ("equilibrium/volume", "equilibrium", "volume", "linear", 0.0, 15.0, 1.0),
    ("equilibrium/area", "equilibrium", "area", "linear", 0.0, 3.5, 1.0),
    ("equilibrium/li", "equilibrium", "li", "linear", 0.0, 10.0, 1.0),
    ("equilibrium/q_axis", "equilibrium", "q_axis", "linear", 0.0, 15.0, 1.0),
    ("equilibrium/vloop_dynamic", "equilibrium", "vloop_dynamic", "linear", -5.0, 15.0, 1.0),
    ("equilibrium/vloop_static", "equilibrium", "vloop_static", "linear", -5.0, 15.0, 1.0),
)
SUMMARY_EXTRA_N_TOK: int = len(SUMMARY_EXTRA_SPECS)  # 10

EQ_PROFILE_N_PTS: int = 65
EQ_PROFILE_N_COMP: int = 4
EQ_PROFILE_SPECS: tuple[tuple[str, str, str, float, float, float], ...] = (
    # (l2_var, xform, clip_lo, clip_hi, scale) — all under level2/equilibrium
    ("q", "linear", 0.0, 25.0, 1.0),
    ("pressure", "asinh", -5.0e4, 1.0e5, 5.0e3),
    ("f", "linear", -2.0, 2.0, 1.0),
    ("dpressure_dpsi", "asinh", -1.0e6, 1.0e6, 5.0e4),
    ("f_df_dpsi", "linear", -10.0, 10.0, 1.0),
)
EQ_PROFILES_N_TOK: int = len(EQ_PROFILE_SPECS) * EQ_PROFILE_N_COMP  # 5 * 4 = 20

CXRS_N_CH: int = 161
CXRS_TI_N_COMP: int = 8
CXRS_VI_N_COMP: int = 8
CXRS_N_TOK: int = CXRS_TI_N_COMP + CXRS_VI_N_COMP  # 16
CXRS_TI_MIN_EV: float = 0.0
CXRS_TI_MAX_EV: float = 5.0e3        # strict physical clip: t_i in [0, 5e3 eV]
CXRS_VI_MAX_ABS_M_S: float = 3.0e5   # strict physical clip: |v_i| <= 3e5 m/s (drops 3e8 outliers!)

SXR_LEVEL_STATS_N_TOK: int = 4       # [upper_mean, upper_log1p_std, lower_mean, lower_log1p_std]

SXR_TANGENTIAL_N_CH: int = 18
SXR_TANGENTIAL_NATIVE_FS: float = 500_000.0
SXR_TANGENTIAL_TARGET_FS: float = fastts_data_v3.MAST_FASTTS_FS  # 50_000.0 Hz
SXR_TANGENTIAL_DECIM: int = 10       # 500 kHz -> 50 kHz exact 10x boxcar
SXR_TANGENTIAL_N_TOK: int = fastts_data_v3.FASTTS_N_TOK_5MS      # 10

RIDGE_LAMBDA_DEFAULT: float = 1e-2


# ---------------------------------------------------------------------------
# Transform & Inverse Transform Primitives
# ---------------------------------------------------------------------------


def apply_signal_transform(
    x: np.ndarray,
    xform: str,
    clip_lo: float,
    clip_hi: float,
    scale: float = 1.0,
) -> np.ndarray:
    """Apply robust physical clip + monotonic transform (``linear``, ``asinh``, ``log10``)."""
    arr = np.asarray(x, dtype=np.float64)
    out = np.full_like(arr, np.nan, dtype=np.float64)
    fin = np.isfinite(arr)
    if not fin.any():
        return out
    xc = np.clip(arr[fin], float(clip_lo), float(clip_hi))
    if xform == "linear":
        out[fin] = xc
    elif xform == "asinh":
        out[fin] = np.arcsinh(xc / float(scale))
    elif xform == "log10":
        out[fin] = np.log10(np.maximum(xc, float(clip_lo)))
    else:
        raise ValueError(f"Unknown transform {xform!r}")
    return out


def invert_signal_transform(
    u: np.ndarray,
    xform: str,
    scale: float = 1.0,
) -> np.ndarray:
    """Invert :func:`apply_signal_transform` back to physical units."""
    arr = np.asarray(u, dtype=np.float64)
    out = np.full_like(arr, np.nan, dtype=np.float64)
    fin = np.isfinite(arr)
    if not fin.any():
        return out
    if xform == "linear":
        out[fin] = arr[fin]
    elif xform == "asinh":
        out[fin] = np.sinh(arr[fin]) * float(scale)
    elif xform == "log10":
        out[fin] = np.power(10.0, arr[fin])
    else:
        raise ValueError(f"Unknown transform {xform!r}")
    return out


def mask_cxrs_physical(
    t_i: np.ndarray | None,
    v_i: np.ndarray | None,
    *,
    ti_min: float = CXRS_TI_MIN_EV,
    ti_max: float = CXRS_TI_MAX_EV,
    vi_max_abs: float = CXRS_VI_MAX_ABS_M_S,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Strictly mask non-physical CXRS outliers to NaN BEFORE any PCA/statistics.

    Enforces ``t_i in [0, 5e3 eV]`` and ``|v_i| <= 3e5 m/s`` (rejecting raw ``3e8`` outliers).
    """
    ti_out: np.ndarray | None = None
    vi_out: np.ndarray | None = None
    if t_i is not None:
        arr = np.asarray(t_i, dtype=np.float64)
        ok = np.isfinite(arr) & (arr >= float(ti_min)) & (arr <= float(ti_max))
        ti_out = np.where(ok, arr, np.nan)
    if v_i is not None:
        arr = np.asarray(v_i, dtype=np.float64)
        ok = np.isfinite(arr) & (np.abs(arr) <= float(vi_max_abs))
        vi_out = np.where(ok, arr, np.nan)
    return ti_out, vi_out


# ---------------------------------------------------------------------------
# Lightweight Ridge-PCA Model (NaN-safe for masked profiles like CXRS / Bolometer)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RidgePCAModel:
    """Truncated PCA with ridge-regularized projection for partially missing 1D profiles."""

    mean: np.ndarray        # (D,) float64
    scale: np.ndarray       # (D,) float64 (>= 1e-8)
    basis: np.ndarray       # (K, D) float64 orthonormal rows
    ridge_lambda: float = RIDGE_LAMBDA_DEFAULT
    min_valid_frac: float = 0.05

    @property
    def n_comp(self) -> int:
        return int(self.basis.shape[0])

    @property
    def n_features(self) -> int:
        return int(self.mean.shape[0])

    def project(self, x_nd: np.ndarray) -> np.ndarray:
        """Project ``(N, D)`` (may contain NaNs) -> ``(N, K)`` float64 coefficients."""
        x = np.asarray(x_nd, dtype=np.float64)
        if x.ndim == 1:
            x = x[None, :]
        n, d = x.shape
        k = self.n_comp
        if d != self.n_features:
            raise ValueError(f"Expected feature dim {self.n_features}, got {d}")
        out = np.full((n, k), np.nan, dtype=np.float64)
        z = (x - self.mean[None, :]) / self.scale[None, :]
        fin = np.isfinite(z)
        eye = float(self.ridge_lambda) * np.eye(k, dtype=np.float64)
        min_pts = max(1, int(math.ceil(self.min_valid_frac * d)))

        # Fast path for fully finite rows
        all_fin = fin.all(axis=1)
        if all_fin.any():
            out[all_fin] = z[all_fin] @ self.basis.T

        # Ridge solve for partially finite rows
        part_idx = np.flatnonzero(~all_fin & (fin.sum(axis=1) >= min_pts))
        for i in part_idx:
            m = fin[i]
            bm = self.basis[:, m]  # (K, m_cnt)
            lhs = bm @ bm.T + eye
            rhs = bm @ z[i, m]
            try:
                out[i] = np.linalg.solve(lhs, rhs)
            except np.linalg.LinAlgError:
                out[i] = np.linalg.lstsq(lhs, rhs, rcond=None)[0]
        return out

    def reconstruct(self, coeffs_nk: np.ndarray) -> np.ndarray:
        """Reconstruct ``(N, K)`` -> ``(N, D)`` float64 profiles (NaN where any coeff is NaN)."""
        c = np.asarray(coeffs_nk, dtype=np.float64)
        if c.ndim == 1:
            c = c[None, :]
        ok = np.isfinite(c).all(axis=-1)
        out = np.full((c.shape[0], self.n_features), np.nan, dtype=np.float64)
        if ok.any():
            out[ok] = (c[ok] @ self.basis) * self.scale[None, :] + self.mean[None, :]
        return out

    def to_npz_dict(self, prefix: str) -> dict[str, np.ndarray]:
        return {
            f"{prefix}__mean": self.mean.astype(np.float64),
            f"{prefix}__scale": self.scale.astype(np.float64),
            f"{prefix}__basis": self.basis.astype(np.float64),
            f"{prefix}__ridge_lambda": np.asarray([self.ridge_lambda], dtype=np.float64),
            f"{prefix}__min_valid_frac": np.asarray([self.min_valid_frac], dtype=np.float64),
        }

    @classmethod
    def from_npz(cls, z: Mapping[str, np.ndarray], prefix: str) -> RidgePCAModel:
        return cls(
            mean=np.asarray(z[f"{prefix}__mean"], dtype=np.float64),
            scale=np.asarray(z[f"{prefix}__scale"], dtype=np.float64),
            basis=np.asarray(z[f"{prefix}__basis"], dtype=np.float64),
            ridge_lambda=float(np.asarray(z[f"{prefix}__ridge_lambda"]).reshape(())),
            min_valid_frac=float(np.asarray(z[f"{prefix}__min_valid_frac"]).reshape(())),
        )


def fit_ridge_pca(
    samples_nd: np.ndarray,
    n_comp: int,
    *,
    ridge_lambda: float = RIDGE_LAMBDA_DEFAULT,
    min_valid_frac: float = 0.05,
) -> RidgePCAModel:
    """Fit a NaN-tolerant standardized PCA basis on ``samples_nd (N, D)``."""
    x = np.asarray(samples_nd, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError(f"Expected 2D samples (N, D), got {x.shape}")
    n, d = x.shape
    k = int(n_comp)
    if k <= 0 or k > d:
        raise ValueError(f"n_comp={k} out of range for D={d}")

    fin = np.isfinite(x)
    col_cnt = fin.sum(axis=0)
    mean = np.zeros(d, dtype=np.float64)
    scale = np.ones(d, dtype=np.float64)
    for j in range(d):
        if col_cnt[j] > 0:
            vals = x[fin[:, j], j]
            mean[j] = float(vals.mean())
            sd = float(vals.std())
            scale[j] = sd if (math.isfinite(sd) and sd > 1e-8) else 1.0

    if n == 0 or not fin.any():
        basis = np.eye(k, d, dtype=np.float64)
        return RidgePCAModel(mean=mean, scale=scale, basis=basis, ridge_lambda=ridge_lambda, min_valid_frac=min_valid_frac)

    # Zero-fill missing entries in standardized space for SVD
    z = np.where(fin, (x - mean[None, :]) / scale[None, :], 0.0)
    # Use covariance SVD (D x D) which is O(N D^2 + D^3) and tiny for D <= 161
    cov = (z.T @ z) / max(1, n)
    evals, evecs = np.linalg.eigh(cov)
    order = np.argsort(evals)[::-1]
    basis = evecs[:, order[:k]].T.copy()  # (K, D)
    return RidgePCAModel(
        mean=mean,
        scale=scale,
        basis=basis,
        ridge_lambda=float(ridge_lambda),
        min_valid_frac=float(min_valid_frac),
    )


def _fit_ordered256_grid(
    values_nk: np.ndarray,
    *,
    n_bins: int = ORDERED_N_BINS,
    q_lo: float = 0.001,
    q_hi: float = 0.999,
) -> GridSet:
    """Fit a ``(n_tok, 1)`` Ordered-256 :class:`GridSet` from ``(N, n_tok)`` finite samples."""
    arr = np.asarray(values_nk, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D (N, n_tok), got {arr.shape}")
    _, n_tok = arr.shape
    lo = np.full((n_tok, 1), -1.0, dtype=np.float64)
    hi = np.full((n_tok, 1), 1.0, dtype=np.float64)
    width = np.full((n_tok, 1), 1.0, dtype=np.float64)
    for j in range(n_tok):
        col = arr[:, j]
        fin = np.isfinite(col)
        if not fin.any():
            continue
        vals = col[fin]
        ql = float(np.quantile(vals, q_lo))
        qh = float(np.quantile(vals, q_hi))
        med = float(np.median(vals))
        if not (math.isfinite(ql) and math.isfinite(qh)) or qh <= ql + 1e-12:
            c0 = med if math.isfinite(med) else 0.0
            ql, qh = c0 - 1.0, c0 + 1.0
        span = max(qh - ql, 1e-6)
        mad = float(np.median(np.abs(vals - med))) * 1.4826
        w = max(mad, 1e-3 * span) if math.isfinite(mad) and mad > 0.0 else span
        lo[j, 0] = ql
        hi[j, 0] = qh
        width[j, 0] = w
    return GridSet(lo=lo, hi=hi, width=width, n_bins=int(n_bins))


# ---------------------------------------------------------------------------
# Raw Level-2 Frame Extractors for Tier-1 v4 Modalities
# ---------------------------------------------------------------------------


def _bin_2d_to_frames(
    ts: np.ndarray,
    vals_ct: np.ndarray,
    window_t0: float,
    n_frames: int,
    dt_frame: float = timebase_v4.DT_FRAME_S,
) -> np.ndarray:
    """Average finite samples in ``vals_ct (C, T)`` at ``ts (T,)`` onto ``(n_frames, C)``."""
    means, _ = actuators_v4._bin_or_interp_frames(
        ts, vals_ct, window_t0, n_frames, dt_frame=dt_frame
    )
    return means


def load_bolometer_frames(
    shot_id: int | str,
    window_t0: float,
    n_frames: int,
    *,
    level2_dir: Path | str = timebase_v4.LEVEL2_DEFAULT,
    dt_frame: float = timebase_v4.DT_FRAME_S,
) -> tuple[np.ndarray, np.ndarray]:
    """Load transformed 5 ms bolometer frames: ``(power_xform (F, 32), total_xform (F, 1))``."""
    n_f = int(n_frames)
    pwr_out = np.full((n_f, BOLO_POWER_CH), np.nan, dtype=np.float64)
    tot_out = np.full((n_f, 1), np.nan, dtype=np.float64)
    if n_f <= 0:
        return pwr_out, tot_out

    grp = actuators_v4._open_zarr_group_safe(
        Path(level2_dir) / f"{int(shot_id)}.zarr" / "bolometer"
    )
    if grp is None:
        return pwr_out, tot_out

    t_pwr = actuators_v4._resolve_time_array_for_var(grp, "power", ("time",))
    raw_pwr = actuators_v4._read_array_f64(grp, "power")
    if (
        t_pwr is not None
        and raw_pwr is not None
        and raw_pwr.ndim == 2
        and raw_pwr.shape[0] == BOLO_POWER_CH
        and raw_pwr.shape[1] == t_pwr.size
    ):
        x_pwr = apply_signal_transform(
            raw_pwr, "asinh", BOLO_POWER_CLIP[0], BOLO_POWER_CLIP[1], BOLO_POWER_ASINH_SCALE
        )
        pwr_out = _bin_2d_to_frames(t_pwr, x_pwr, window_t0, n_f, dt_frame=dt_frame)

    t_tot = actuators_v4._resolve_time_array_for_var(grp, "power_radiated_total", ("time",))
    raw_tot = actuators_v4._read_array_f64(grp, "power_radiated_total")
    if t_tot is not None and raw_tot is not None and raw_tot.ndim == 1 and raw_tot.size == t_tot.size:
        x_tot = apply_signal_transform(
            raw_tot, "asinh", BOLO_TOTAL_CLIP[0], BOLO_TOTAL_CLIP[1], BOLO_TOTAL_ASINH_SCALE
        )
        tot_out = _bin_2d_to_frames(t_tot, x_tot[None, :], window_t0, n_f, dt_frame=dt_frame)
    return pwr_out, tot_out


def load_summary_extra_frames(
    shot_id: int | str,
    window_t0: float,
    n_frames: int,
    *,
    level2_dir: Path | str = timebase_v4.LEVEL2_DEFAULT,
    dt_frame: float = timebase_v4.DT_FRAME_S,
) -> np.ndarray:
    """Load transformed 5 ms ``summary_extra`` scalars -> ``(n_frames, 10)`` float64."""
    n_f = int(n_frames)
    out = np.full((n_f, SUMMARY_EXTRA_N_TOK), np.nan, dtype=np.float64)
    if n_f <= 0:
        return out

    l2_root = Path(level2_dir) / f"{int(shot_id)}.zarr"
    l2_grp = actuators_v4._open_zarr_group_safe(l2_root)
    if l2_grp is None:
        return out

    sub_cache: dict[str, Any] = {}
    for idx, (_, l2_sub, l2_var, xform, clo, chi, scale) in enumerate(SUMMARY_EXTRA_SPECS):
        if l2_sub not in sub_cache:
            sub_cache[l2_sub] = l2_grp[l2_sub] if l2_sub in l2_grp else None
        grp = sub_cache[l2_sub]
        if grp is None:
            continue
        t_arr = actuators_v4._resolve_time_array_for_var(grp, l2_var, ("time",))
        raw = actuators_v4._read_array_f64(grp, l2_var)
        if t_arr is not None and raw is not None and raw.ndim == 1 and raw.size == t_arr.size:
            x = apply_signal_transform(raw, xform, clo, chi, scale)
            out[:, idx] = _bin_2d_to_frames(t_arr, x[None, :], window_t0, n_f, dt_frame=dt_frame)[:, 0]
    return out


def load_eq_profiles_frames(
    shot_id: int | str,
    window_t0: float,
    n_frames: int,
    *,
    level2_dir: Path | str = timebase_v4.LEVEL2_DEFAULT,
    dt_frame: float = timebase_v4.DT_FRAME_S,
) -> dict[str, np.ndarray]:
    """Load transformed 5 ms 65-pt equilibrium profiles -> ``{var: (n_frames, 65)}``."""
    n_f = int(n_frames)
    out = {
        var: np.full((n_f, EQ_PROFILE_N_PTS), np.nan, dtype=np.float64)
        for var, *_ in EQ_PROFILE_SPECS
    }
    if n_f <= 0:
        return out

    grp = actuators_v4._open_zarr_group_safe(
        Path(level2_dir) / f"{int(shot_id)}.zarr" / "equilibrium"
    )
    if grp is None:
        return out

    for var, xform, clo, chi, scale in EQ_PROFILE_SPECS:
        t_arr = actuators_v4._resolve_time_array_for_var(grp, var, ("time",))
        raw = actuators_v4._read_array_f64(grp, var)
        if (
            t_arr is not None
            and raw is not None
            and raw.ndim == 2
            and raw.shape[0] == EQ_PROFILE_N_PTS
            and raw.shape[1] == t_arr.size
        ):
            x = apply_signal_transform(raw, xform, clo, chi, scale)
            out[var] = _bin_2d_to_frames(t_arr, x, window_t0, n_f, dt_frame=dt_frame)
    return out


def load_cxrs_frames(
    shot_id: int | str,
    window_t0: float,
    n_frames: int,
    *,
    level2_dir: Path | str = timebase_v4.LEVEL2_DEFAULT,
    dt_frame: float = timebase_v4.DT_FRAME_S,
) -> tuple[np.ndarray, np.ndarray]:
    """Load physically clipped 5 ms CXRS frames -> ``(t_i (F, 161), v_i (F, 161))``."""
    n_f = int(n_frames)
    ti_out = np.full((n_f, CXRS_N_CH), np.nan, dtype=np.float64)
    vi_out = np.full((n_f, CXRS_N_CH), np.nan, dtype=np.float64)
    if n_f <= 0:
        return ti_out, vi_out

    grp = actuators_v4._open_zarr_group_safe(
        Path(level2_dir) / f"{int(shot_id)}.zarr" / "charge_exchange"
    )
    if grp is None:
        return ti_out, vi_out

    t_ti = actuators_v4._resolve_time_array_for_var(grp, "t_i", ("time",))
    raw_ti = actuators_v4._read_array_f64(grp, "t_i")
    t_vi = actuators_v4._resolve_time_array_for_var(grp, "v_i", ("time",))
    raw_vi = actuators_v4._read_array_f64(grp, "v_i")

    ti_clean, vi_clean = mask_cxrs_physical(raw_ti, raw_vi)

    if (
        t_ti is not None
        and ti_clean is not None
        and ti_clean.ndim == 2
        and ti_clean.shape[0] == CXRS_N_CH
        and ti_clean.shape[1] == t_ti.size
    ):
        ti_out = _bin_2d_to_frames(t_ti, ti_clean, window_t0, n_f, dt_frame=dt_frame)

    if (
        t_vi is not None
        and vi_clean is not None
        and vi_clean.ndim == 2
        and vi_clean.shape[0] == CXRS_N_CH
        and vi_clean.shape[1] == t_vi.size
    ):
        vi_out = _bin_2d_to_frames(t_vi, vi_clean, window_t0, n_f, dt_frame=dt_frame)
    return ti_out, vi_out


def compute_sxr_level_stats_frames(
    sxr_upper_frames: np.ndarray | None,
    sxr_upper_vmask: np.ndarray | None,
    sxr_upper_ch_live: np.ndarray | None,
    sxr_lower_frames: np.ndarray | None,
    sxr_lower_vmask: np.ndarray | None,
    sxr_lower_ch_live: np.ndarray | None,
    n_frames: int,
) -> np.ndarray:
    """Compute factorized frame-level amplitude stats ``(n_frames, 4)`` for ``sxr_upper/lower``.

    Columns: ``[upper_mean, upper_log1p_std, lower_mean, lower_log1p_std]``.
    """
    n_f = int(n_frames)
    out = np.full((n_f, SXR_LEVEL_STATS_N_TOK), np.nan, dtype=np.float64)
    pairs = (
        (0, sxr_upper_frames, sxr_upper_vmask, sxr_upper_ch_live),
        (2, sxr_lower_frames, sxr_lower_vmask, sxr_lower_ch_live),
    )
    for col_off, frames, vmask, ch_live in pairs:
        if frames is None or vmask is None or ch_live is None or not bool(np.any(ch_live)):
            continue
        live_idx = np.flatnonzero(np.asarray(ch_live, dtype=bool))
        fr = np.asarray(frames, dtype=np.float64)[:n_f, live_idx, :]
        vm = np.asarray(vmask, dtype=bool)[:n_f, live_idx, :] & np.isfinite(fr)
        for f in range(min(n_f, fr.shape[0])):
            m = vm[f]
            if not m.any():
                continue
            vals = fr[f][m]
            out[f, col_off] = float(vals.mean())
            out[f, col_off + 1] = float(np.log1p(max(0.0, float(vals.std()))))
    return out


# ---------------------------------------------------------------------------
# Tier1FixedCodecsV4 Bundle (5 new Ordered-256 Soft Two-Bin Modalities = 59 tok/f)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Tier1FixedCodecsV4:
    """Bundle of the 5 new Tier-1 FAIR-MAST v4 Ordered-256 soft two-bin codecs (59 tok/f)."""

    bolo_pca: RidgePCAModel
    eq_pcas: dict[str, RidgePCAModel]
    cxrs_ti_pca: RidgePCAModel
    cxrs_vi_pca: RidgePCAModel
    grids: dict[str, GridSet]  # keys: bolometer, summary_extra, eq_profiles, cxrs, sxr_level_stats
    n_train_shots: int

    def encode_shot_soft(
        self,
        shot_id: int | str,
        window_t0: float,
        n_live: int,
        *,
        padded_frames: int = timebase_v4.MIN_PADDED_FRAMES,
        level2_dir: Path | str = timebase_v4.LEVEL2_DEFAULT,
        sxr_level_stats_raw: np.ndarray | None = None,
        dt_frame: float = timebase_v4.DT_FRAME_S,
        weight_dtype: Any = np.float16,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, bool]]:
        """Encode all 5 Tier-1 v4 fixed modalities onto ``(F_pad, n_tok)`` soft two-bin tensors."""
        n_l = int(n_live)
        f_pad = max(int(padded_frames), n_l)
        codes_out: dict[str, torch.Tensor] = {}
        weights_out: dict[str, torch.Tensor] = {}
        present_out: dict[str, bool] = {}

        def _pack(mod: str, raw_vals: np.ndarray) -> None:
            g = self.grids[mod]
            lo, w = fixed_codecs.encode_soft_values(g, raw_vals, weight_dtype=weight_dtype)
            pres = bool((lo < ORDERED_MISSING_CODE).any())
            c_full = np.full((f_pad, g.n_tok), PLACEHOLDER_CODE, dtype=np.int16)
            w_full = np.zeros((f_pad, g.n_tok), dtype=weight_dtype)
            if pres:
                c_full[:n_l] = lo
                w_full[:n_l] = w
            codes_out[mod] = torch.from_numpy(c_full)
            weights_out[mod] = torch.from_numpy(w_full)
            present_out[mod] = pres

        # 1. bolometer (9 tok/f)
        bp, bt = load_bolometer_frames(
            shot_id, window_t0, n_l, level2_dir=level2_dir, dt_frame=dt_frame
        )
        bp_pc = self.bolo_pca.project(bp)
        _pack("bolometer", np.concatenate([bp_pc, bt], axis=1))

        # 2. summary_extra (10 tok/f)
        se = load_summary_extra_frames(
            shot_id, window_t0, n_l, level2_dir=level2_dir, dt_frame=dt_frame
        )
        _pack("summary_extra", se)

        # 3. eq_profiles (20 tok/f)
        eq_map = load_eq_profiles_frames(
            shot_id, window_t0, n_l, level2_dir=level2_dir, dt_frame=dt_frame
        )
        eq_pcs = [self.eq_pcas[var].project(eq_map[var]) for var, *_ in EQ_PROFILE_SPECS]
        _pack("eq_profiles", np.concatenate(eq_pcs, axis=1))

        # 4. cxrs (16 tok/f)
        ti, vi = load_cxrs_frames(
            shot_id, window_t0, n_l, level2_dir=level2_dir, dt_frame=dt_frame
        )
        cx_feats = np.concatenate(
            [self.cxrs_ti_pca.project(ti), self.cxrs_vi_pca.project(vi)], axis=1
        )
        _pack("cxrs", cx_feats)

        # 5. sxr_level_stats (4 tok/f)
        if sxr_level_stats_raw is None:
            sls = np.full((n_l, SXR_LEVEL_STATS_N_TOK), np.nan, dtype=np.float64)
        else:
            sls = np.asarray(sxr_level_stats_raw, dtype=np.float64)[:n_l]
        _pack("sxr_level_stats", sls)

        return codes_out, weights_out, present_out

    def decode_bolometer_soft(
        self, lo_idx: torch.Tensor | np.ndarray, w_hi: torch.Tensor | np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Decode ``bolometer`` soft pair -> physical ``(power (F, 32), power_radiated_total (F,))``."""
        vals = fixed_codecs.decode_soft_pair_values(self.grids["bolometer"], lo_idx, w_hi)
        pwr_x = self.bolo_pca.reconstruct(vals[..., :BOLO_POWER_N_COMP])
        pwr_phys = invert_signal_transform(pwr_x, "asinh", BOLO_POWER_ASINH_SCALE)
        tot_phys = invert_signal_transform(vals[..., BOLO_POWER_N_COMP], "asinh", BOLO_TOTAL_ASINH_SCALE)
        return pwr_phys, tot_phys

    def decode_summary_extra_soft(
        self, lo_idx: torch.Tensor | np.ndarray, w_hi: torch.Tensor | np.ndarray
    ) -> dict[str, np.ndarray]:
        """Decode ``summary_extra`` soft pair -> ``{name: physical (F,)}``."""
        vals = fixed_codecs.decode_soft_pair_values(self.grids["summary_extra"], lo_idx, w_hi)
        out: dict[str, np.ndarray] = {}
        for idx, (name, _, _, xform, _, _, scale) in enumerate(SUMMARY_EXTRA_SPECS):
            out[name] = invert_signal_transform(vals[..., idx], xform, scale)
        return out

    def decode_eq_profiles_soft(
        self, lo_idx: torch.Tensor | np.ndarray, w_hi: torch.Tensor | np.ndarray
    ) -> dict[str, np.ndarray]:
        """Decode ``eq_profiles`` soft pair -> ``{var: physical (F, 65)}``."""
        vals = fixed_codecs.decode_soft_pair_values(self.grids["eq_profiles"], lo_idx, w_hi)
        out: dict[str, np.ndarray] = {}
        off = 0
        for var, xform, _, _, scale in EQ_PROFILE_SPECS:
            rec_x = self.eq_pcas[var].reconstruct(vals[..., off : off + EQ_PROFILE_N_COMP])
            out[var] = invert_signal_transform(rec_x, xform, scale)
            off += EQ_PROFILE_N_COMP
        return out

    def decode_cxrs_soft(
        self, lo_idx: torch.Tensor | np.ndarray, w_hi: torch.Tensor | np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Decode ``cxrs`` soft pair -> physical ``(t_i (F, 161), v_i (F, 161))``."""
        vals = fixed_codecs.decode_soft_pair_values(self.grids["cxrs"], lo_idx, w_hi)
        ti = self.cxrs_ti_pca.reconstruct(vals[..., :CXRS_TI_N_COMP])
        vi = self.cxrs_vi_pca.reconstruct(vals[..., CXRS_TI_N_COMP:])
        return ti, vi

    def save(self, out_dir: Path | str) -> Path:
        root = Path(out_dir)
        root.mkdir(parents=True, exist_ok=True)
        npz_payload: dict[str, np.ndarray] = {}
        npz_payload.update(self.bolo_pca.to_npz_dict("bolo_pca"))
        for var, pca in self.eq_pcas.items():
            npz_payload.update(pca.to_npz_dict(f"eq_pca_{var}"))
        npz_payload.update(self.cxrs_ti_pca.to_npz_dict("cxrs_ti_pca"))
        npz_payload.update(self.cxrs_vi_pca.to_npz_dict("cxrs_vi_pca"))
        for mod, g in self.grids.items():
            npz_payload[f"grid_{mod}__lo"] = g.lo.astype(np.float64)
            npz_payload[f"grid_{mod}__hi"] = g.hi.astype(np.float64)
            npz_payload[f"grid_{mod}__width"] = g.width.astype(np.float64)
            npz_payload[f"grid_{mod}__n_bins"] = np.asarray([g.n_bins], dtype=np.int64)

        npz_path = root / "tier1_fixed_codecs_v4.npz"
        tmp_npz = npz_path.with_name(f"{npz_path.name}.{os.getpid()}.tmp.npz")
        try:
            np.savez(tmp_npz, **npz_payload)
            os.replace(tmp_npz, npz_path)
        finally:
            tmp_npz.unlink(missing_ok=True)

        meta = {
            "n_train_shots": int(self.n_train_shots),
            "modalities": {m: int(self.grids[m].n_tok) for m in timebase_v4.V4_TIER1_FIXED_MODALITIES},
            "ordered_n_bins": ORDERED_N_BINS,
            "missing_code": ORDERED_MISSING_CODE,
            "cxrs_ti_bounds_ev": [CXRS_TI_MIN_EV, CXRS_TI_MAX_EV],
            "cxrs_vi_max_abs_m_s": CXRS_VI_MAX_ABS_M_S,
        }
        meta_path = root / "tier1_fixed_codecs_v4.json"
        tmp_meta = meta_path.with_name(f"{meta_path.name}.{os.getpid()}.tmp")
        try:
            tmp_meta.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            os.replace(tmp_meta, meta_path)
        finally:
            tmp_meta.unlink(missing_ok=True)
        return root

    @classmethod
    def load(cls, path_or_dir: Path | str) -> Tier1FixedCodecsV4:
        p = Path(path_or_dir)
        root = p if p.is_dir() else p.parent
        npz_path = root / "tier1_fixed_codecs_v4.npz"
        meta_path = root / "tier1_fixed_codecs_v4.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
        with np.load(npz_path, allow_pickle=False) as z:
            zmap = {k: z[k] for k in z.files}
        bolo_pca = RidgePCAModel.from_npz(zmap, "bolo_pca")
        eq_pcas = {var: RidgePCAModel.from_npz(zmap, f"eq_pca_{var}") for var, *_ in EQ_PROFILE_SPECS}
        cxrs_ti_pca = RidgePCAModel.from_npz(zmap, "cxrs_ti_pca")
        cxrs_vi_pca = RidgePCAModel.from_npz(zmap, "cxrs_vi_pca")
        grids = {
            mod: GridSet(
                lo=np.asarray(zmap[f"grid_{mod}__lo"], dtype=np.float64),
                hi=np.asarray(zmap[f"grid_{mod}__hi"], dtype=np.float64),
                width=np.asarray(zmap[f"grid_{mod}__width"], dtype=np.float64),
                n_bins=int(np.asarray(zmap[f"grid_{mod}__n_bins"]).reshape(())),
            )
            for mod in timebase_v4.V4_TIER1_FIXED_MODALITIES
        }
        return cls(
            bolo_pca=bolo_pca,
            eq_pcas=eq_pcas,
            cxrs_ti_pca=cxrs_ti_pca,
            cxrs_vi_pca=cxrs_vi_pca,
            grids=grids,
            n_train_shots=int(meta.get("n_train_shots", 0)),
        )


def fit_tier1_fixed_codecs_v4(
    train_shots: Sequence[int | str],
    *,
    val_shots: Sequence[int | str] = (),
    test_shots: Sequence[int | str] = (),
    plasma_ranges: Mapping[int, tuple[float, int]] | None = None,
    level2_dir: Path | str = timebase_v4.LEVEL2_DEFAULT,
    cache_v1_dir: Path | str = timebase_v4.CACHE_V1_DEFAULT,
    zarr_root: Path | str = timebase_v4.TOKAMARK_ZARR_DEFAULT,
    max_shots: int = 2000,
    seed: int = 0,
    dt_frame: float = timebase_v4.DT_FRAME_S,
) -> Tier1FixedCodecsV4:
    """Fit all 5 Tier-1 FAIR-MAST v4 Ordered-256 soft two-bin codecs strictly on ``train_shots``."""
    train_sorted = sorted({int(x) for x in train_shots})
    if not train_sorted:
        raise ValueError("fit_tier1_fixed_codecs_v4: train_shots cannot be empty")
    forbidden = {int(x) for x in val_shots} | {int(x) for x in test_shots}
    overlap = set(train_sorted) & forbidden
    if overlap:
        raise ValueError(
            f"fit_tier1_fixed_codecs_v4: train_shots overlaps val/test on {len(overlap)} shots"
        )

    if max_shots > 0 and len(train_sorted) > max_shots:
        rng = np.random.default_rng(seed)
        selected = sorted(int(s) for s in rng.choice(train_sorted, size=max_shots, replace=False))
    else:
        selected = train_sorted

    all_stats = None
    stats_npz = Path(cache_v1_dir) / "stats.npz"
    if stats_npz.is_file():
        all_stats = transform.load_stats(stats_npz)

    bolo_pwr_rows: list[np.ndarray] = []
    bolo_tot_rows: list[np.ndarray] = []
    sum_extra_rows: list[np.ndarray] = []
    eq_rows: dict[str, list[np.ndarray]] = {var: [] for var, *_ in EQ_PROFILE_SPECS}
    ti_rows: list[np.ndarray] = []
    vi_rows: list[np.ndarray] = []
    sxr_stat_rows: list[np.ndarray] = []
    n_used = 0

    for shot in selected:
        pr = plasma_ranges.get(shot) if plasma_ranges is not None else None
        if pr is None:
            w_t0, n_live = _resolve_shot_window_t0_nlive(
                shot,
                cache_v1_dir=cache_v1_dir,
                level2_dir=level2_dir,
                all_stats=all_stats,
                dt_frame=dt_frame,
            )
            if w_t0 is None or n_live is None:
                continue
        else:
            w_t0, n_live = float(pr[0]), int(pr[1])

        n_used += 1
        bp, bt = load_bolometer_frames(shot, w_t0, n_live, level2_dir=level2_dir, dt_frame=dt_frame)
        if np.isfinite(bp).any():
            bolo_pwr_rows.append(bp[np.isfinite(bp).any(axis=1)])
        if np.isfinite(bt).any():
            bolo_tot_rows.append(bt[np.isfinite(bt[:, 0])])

        se = load_summary_extra_frames(shot, w_t0, n_live, level2_dir=level2_dir, dt_frame=dt_frame)
        if np.isfinite(se).any():
            sum_extra_rows.append(se[np.isfinite(se).any(axis=1)])

        eq_m = load_eq_profiles_frames(shot, w_t0, n_live, level2_dir=level2_dir, dt_frame=dt_frame)
        for var, *_ in EQ_PROFILE_SPECS:
            arr = eq_m[var]
            if np.isfinite(arr).any():
                eq_rows[var].append(arr[np.isfinite(arr).any(axis=1)])

        ti, vi = load_cxrs_frames(shot, w_t0, n_live, level2_dir=level2_dir, dt_frame=dt_frame)
        if np.isfinite(ti).any():
            ti_rows.append(ti[np.isfinite(ti).any(axis=1)])
        if np.isfinite(vi).any():
            vi_rows.append(vi[np.isfinite(vi).any(axis=1)])

        # sxr_level_stats from v3 SXR upper/lower
        sls = _extract_sxr_level_stats_for_shot(
            shot,
            w_t0,
            n_live,
            cache_v1_dir=cache_v1_dir,
            zarr_root=zarr_root,
            level2_dir=level2_dir,
            all_stats=all_stats,
            dt_frame=dt_frame,
        )
        if np.isfinite(sls).any():
            sxr_stat_rows.append(sls[np.isfinite(sls).any(axis=1)])

    if n_used == 0:
        raise RuntimeError("fit_tier1_fixed_codecs_v4: no valid training shots loaded")

    def _vstack(rows: list[np.ndarray], dim: int) -> np.ndarray:
        return np.vstack(rows) if rows else np.empty((0, dim), dtype=np.float64)

    bp_all = _vstack(bolo_pwr_rows, BOLO_POWER_CH)
    bt_all = _vstack(bolo_tot_rows, 1)
    bolo_pca = fit_ridge_pca(bp_all, BOLO_POWER_N_COMP)
    bp_pcs = bolo_pca.project(bp_all) if bp_all.shape[0] > 0 else np.empty((0, BOLO_POWER_N_COMP))
    # Build bolometer grid: first 8 PCs + 1 total
    g_bp = _fit_ordered256_grid(bp_pcs)
    g_bt = _fit_ordered256_grid(bt_all)
    bolo_grid = GridSet(
        lo=np.vstack([g_bp.lo, g_bt.lo]),
        hi=np.vstack([g_bp.hi, g_bt.hi]),
        width=np.vstack([g_bp.width, g_bt.width]),
        n_bins=ORDERED_N_BINS,
    )

    se_all = _vstack(sum_extra_rows, SUMMARY_EXTRA_N_TOK)
    summary_extra_grid = _fit_ordered256_grid(se_all)

    eq_pcas: dict[str, RidgePCAModel] = {}
    eq_lo_parts: list[np.ndarray] = []
    eq_hi_parts: list[np.ndarray] = []
    eq_w_parts: list[np.ndarray] = []
    for var, *_ in EQ_PROFILE_SPECS:
        arr = _vstack(eq_rows[var], EQ_PROFILE_N_PTS)
        pca = fit_ridge_pca(arr, EQ_PROFILE_N_COMP)
        eq_pcas[var] = pca
        pcs = pca.project(arr) if arr.shape[0] > 0 else np.empty((0, EQ_PROFILE_N_COMP))
        g_v = _fit_ordered256_grid(pcs)
        eq_lo_parts.append(g_v.lo)
        eq_hi_parts.append(g_v.hi)
        eq_w_parts.append(g_v.width)
    eq_grid = GridSet(
        lo=np.vstack(eq_lo_parts),
        hi=np.vstack(eq_hi_parts),
        width=np.vstack(eq_w_parts),
        n_bins=ORDERED_N_BINS,
    )

    ti_all = _vstack(ti_rows, CXRS_N_CH)
    vi_all = _vstack(vi_rows, CXRS_N_CH)
    cxrs_ti_pca = fit_ridge_pca(ti_all, CXRS_TI_N_COMP)
    cxrs_vi_pca = fit_ridge_pca(vi_all, CXRS_VI_N_COMP)
    g_ti = _fit_ordered256_grid(cxrs_ti_pca.project(ti_all) if ti_all.shape[0] > 0 else np.empty((0, CXRS_TI_N_COMP)))
    g_vi = _fit_ordered256_grid(cxrs_vi_pca.project(vi_all) if vi_all.shape[0] > 0 else np.empty((0, CXRS_VI_N_COMP)))
    cxrs_grid = GridSet(
        lo=np.vstack([g_ti.lo, g_vi.lo]),
        hi=np.vstack([g_ti.hi, g_vi.hi]),
        width=np.vstack([g_ti.width, g_vi.width]),
        n_bins=ORDERED_N_BINS,
    )

    sls_all = _vstack(sxr_stat_rows, SXR_LEVEL_STATS_N_TOK)
    sxr_level_grid = _fit_ordered256_grid(sls_all)

    return Tier1FixedCodecsV4(
        bolo_pca=bolo_pca,
        eq_pcas=eq_pcas,
        cxrs_ti_pca=cxrs_ti_pca,
        cxrs_vi_pca=cxrs_vi_pca,
        grids={
            "bolometer": bolo_grid,
            "summary_extra": summary_extra_grid,
            "eq_profiles": eq_grid,
            "cxrs": cxrs_grid,
            "sxr_level_stats": sxr_level_grid,
        },
        n_train_shots=n_used,
    )


# ---------------------------------------------------------------------------
# SXR Tangential (18 ch, 500 kHz -> 50 kHz Boxcar -> FastTS5msCodec)
# ---------------------------------------------------------------------------


def boxcar_decimate_to_50khz(
    values_ct: np.ndarray,
    times_s: np.ndarray,
    *,
    factor: int = SXR_TANGENTIAL_DECIM,
) -> tuple[np.ndarray, float, float]:
    """NaN-safe ``factor``-x boxcar decimation of ``(C, T)`` 500 kHz signal -> 50 kHz ``(values, t0, dt)``."""
    v = np.asarray(values_ct, dtype=np.float32)
    t = np.asarray(times_s, dtype=np.float64).reshape(-1)
    if v.ndim != 2 or v.shape[1] != t.size or t.size < 2:
        raise ValueError(f"Expected (C, T) and (T,) with T >= 2, got {v.shape} and {t.shape}")
    k = int(factor)
    dt_raw = float(np.median(np.diff(t)))
    if k <= 1 or dt_raw >= 1.5e-5:
        # Already at ~50 kHz (dt >= 15 us)
        return v, float(t[0] - 0.5 * dt_raw), dt_raw

    c, t_len = v.shape
    n_blk = t_len // k
    if n_blk <= 0:
        return v[:, :0], float(t[0]), dt_raw * k

    v_trim = v[:, : n_blk * k].reshape(c, n_blk, k)
    fin = np.isfinite(v_trim)
    cnt = fin.sum(axis=-1)
    sums = np.where(fin, v_trim, 0.0).sum(axis=-1)
    out = np.divide(
        sums, cnt, out=np.full((c, n_blk), np.nan, dtype=np.float32), where=cnt > 0
    ).astype(np.float32)
    dt_new = dt_raw * k
    # Block 0 covers samples 0..k-1 whose centre is t[0] + 0.5*(k-1)*dt_raw => edge t0 = centre - 0.5*dt_new = t[0] - 0.5*dt_raw
    t0_edge = float(t[0] - 0.5 * dt_raw)
    return out, t0_edge, float(dt_new)


@dataclass(frozen=True)
class SxrTangentialNormStats:
    """Train-only per-channel asinh + standardization stats for 50 kHz ``sxr_tangential``."""

    mean: np.ndarray        # (18,) float64 (in asinh space if scale is set, else linear)
    std: np.ndarray         # (18,) float64
    n_train_shots: int
    asinh_scale: np.ndarray | None = None  # (18,) float64; None -> legacy linear
    clip_z: float = 10.0

    def normalize(self, values_ct: np.ndarray) -> np.ndarray:
        v = np.asarray(values_ct, dtype=np.float32)
        if self.asinh_scale is not None:
            sc = np.maximum(self.asinh_scale[:, None].astype(np.float32), 1e-6)
            v = np.arcsinh(v / sc)
        mu = self.mean[:, None].astype(np.float32)
        sd = np.maximum(self.std[:, None].astype(np.float32), 1e-6)
        z = (v - mu) / sd
        if self.clip_z > 0.0:
            z = np.clip(z, -float(self.clip_z), float(self.clip_z))
        return z.astype(np.float32)

    def denormalize(self, values_ct: np.ndarray) -> np.ndarray:
        v = np.asarray(values_ct, dtype=np.float32)
        mu = self.mean[:, None].astype(np.float32)
        sd = np.maximum(self.std[:, None].astype(np.float32), 1e-6)
        u = v * sd + mu
        if self.asinh_scale is not None:
            sc = np.maximum(self.asinh_scale[:, None].astype(np.float32), 1e-6)
            u = np.sinh(np.clip(u, -12.0, 12.0)) * sc
        return u.astype(np.float32)

    def save(self, path_or_dir: Path | str) -> Path:
        p = Path(path_or_dir)
        out = p / "sxr_tangential_stats.json" if p.is_dir() else p
        out.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "mean": [float(x) for x in self.mean],
            "std": [float(x) for x in self.std],
            "n_train_shots": int(self.n_train_shots),
            "clip_z": float(self.clip_z),
        }
        if self.asinh_scale is not None:
            payload["asinh_scale"] = [float(x) for x in self.asinh_scale]
        tmp = out.with_name(f"{out.name}.{os.getpid()}.tmp")
        try:
            tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            os.replace(tmp, out)
        finally:
            tmp.unlink(missing_ok=True)
        return out

    @classmethod
    def load(cls, path_or_dir: Path | str) -> SxrTangentialNormStats:
        p = Path(path_or_dir)
        fp = p / "sxr_tangential_stats.json" if p.is_dir() else p
        doc = json.loads(fp.read_text(encoding="utf-8"))
        asc = (
            np.asarray(doc["asinh_scale"], dtype=np.float64)
            if "asinh_scale" in doc and doc["asinh_scale"] is not None
            else None
        )
        return cls(
            mean=np.asarray(doc["mean"], dtype=np.float64),
            std=np.asarray(doc["std"], dtype=np.float64),
            n_train_shots=int(doc.get("n_train_shots", 0)),
            asinh_scale=asc,
            clip_z=float(doc.get("clip_z", 10.0)),
        )


def load_sxr_tangential_50khz(
    shot_id: int | str,
    *,
    level2_dir: Path | str = timebase_v4.LEVEL2_DEFAULT,
    zarr_root: Path | str = timebase_v4.TOKAMARK_ZARR_DEFAULT,
    norm_stats: SxrTangentialNormStats | None = None,
) -> tuple[np.ndarray, float, float] | None:
    """Load 18-ch ``soft_x_rays/tangential_cam`` at 50 kHz (or 10x boxcar from 500 kHz L2)."""
    shot = int(shot_id)
    for root in (Path(zarr_root), Path(level2_dir)):
        grp = actuators_v4._open_zarr_group_safe(root / f"{shot}.zarr" / "soft_x_rays")
        if grp is None or "tangential_cam" not in grp:
            continue
        t_arr = actuators_v4._resolve_time_array_for_var(grp, "tangential_cam", ("time",))
        raw = actuators_v4._read_array_f64(grp, "tangential_cam")
        if (
            t_arr is None
            or raw is None
            or raw.ndim != 2
            or raw.shape[0] != SXR_TANGENTIAL_N_CH
            or raw.shape[1] != t_arr.size
            or t_arr.size < 2
        ):
            continue
        vals_50k, t0, dt = boxcar_decimate_to_50khz(raw, t_arr, factor=SXR_TANGENTIAL_DECIM)
        if vals_50k.shape[1] == 0:
            continue
        if norm_stats is not None:
            vals_50k = norm_stats.normalize(vals_50k)
        return vals_50k, t0, dt
    return None


def fit_sxr_tangential_norm_stats(
    train_shots: Sequence[int | str],
    *,
    val_shots: Sequence[int | str] = (),
    test_shots: Sequence[int | str] = (),
    level2_dir: Path | str = timebase_v4.LEVEL2_DEFAULT,
    zarr_root: Path | str = timebase_v4.TOKAMARK_ZARR_DEFAULT,
    max_shots: int = 500,
    seed: int = 0,
) -> SxrTangentialNormStats:
    """Fit train-only per-channel asinh scale + mean/std for 50 kHz ``sxr_tangential``."""
    train_sorted = sorted({int(x) for x in train_shots})
    forbidden = {int(x) for x in val_shots} | {int(x) for x in test_shots}
    if set(train_sorted) & forbidden:
        raise ValueError("fit_sxr_tangential_norm_stats: train_shots overlaps val/test")
    if max_shots > 0 and len(train_sorted) > max_shots:
        rng = np.random.default_rng(seed)
        selected = sorted(int(s) for s in rng.choice(train_sorted, size=max_shots, replace=False))
    else:
        selected = train_sorted

    # Pass 1: subsample per channel to compute robust MAD-based asinh scale (matching cache/v1 SXR)
    per_ch_samples: list[list[np.ndarray]] = [[] for _ in range(SXR_TANGENTIAL_N_CH)]
    loaded_shots: list[np.ndarray] = []
    for s in selected:
        loaded = load_sxr_tangential_50khz(s, level2_dir=level2_dir, zarr_root=zarr_root)
        if loaded is None:
            continue
        vals, _, _ = loaded
        if not np.isfinite(vals).any():
            continue
        loaded_shots.append(vals)
        sub = vals[:, :: max(1, vals.shape[1] // 256)]
        for ch in range(SXR_TANGENTIAL_N_CH):
            col = sub[ch]
            fin = np.isfinite(col)
            if fin.any():
                per_ch_samples[ch].append(col[fin].astype(np.float64))

    asinh_scale = np.full(SXR_TANGENTIAL_N_CH, 1e-3, dtype=np.float64)
    for ch in range(SXR_TANGENTIAL_N_CH):
        if per_ch_samples[ch]:
            cat = np.concatenate(per_ch_samples[ch])
            med = float(np.median(cat))
            mad = float(np.median(np.abs(cat - med))) * 1.4826
            iqr = float(np.quantile(cat, 0.75) - np.quantile(cat, 0.25)) / 1.349
            sc = max(mad, iqr, 1e-4)
            asinh_scale[ch] = sc if math.isfinite(sc) else 1e-3

    # Pass 2: exact mean/std in asinh(x / asinh_scale) space
    sums = np.zeros(SXR_TANGENTIAL_N_CH, dtype=np.float64)
    sq_sums = np.zeros(SXR_TANGENTIAL_N_CH, dtype=np.float64)
    counts = np.zeros(SXR_TANGENTIAL_N_CH, dtype=np.int64)
    sc_col = asinh_scale[:, None]
    for vals in loaded_shots:
        fin = np.isfinite(vals)
        v64 = np.where(fin, np.arcsinh(vals.astype(np.float64) / sc_col), 0.0)
        sums += v64.sum(axis=1)
        sq_sums += (v64 * v64).sum(axis=1)
        counts += fin.sum(axis=1)

    mean = np.divide(sums, counts, out=np.zeros(SXR_TANGENTIAL_N_CH), where=counts > 0)
    var = np.divide(sq_sums, counts, out=np.ones(SXR_TANGENTIAL_N_CH), where=counts > 0) - mean * mean
    std = np.sqrt(np.maximum(var, 0.0))
    std = np.where((counts > 0) & (std > 1e-6), std, 1.0)
    return SxrTangentialNormStats(
        mean=mean, std=std, n_train_shots=len(loaded_shots), asinh_scale=asinh_scale, clip_z=10.0
    )


def default_sxr_tangential_config_5ms(**overrides: Any) -> FastTSCodecConfig:
    """Return 5 ms Arm-B ``FastTSCodecConfig`` for 18-ch ``sxr_tangential`` (``10 tok/f``)."""
    params: dict[str, Any] = dict(
        channels=SXR_TANGENTIAL_N_CH,
        window=fastts_data_v3.FASTTS_SAMPLES_PER_5MS,  # 250 samples (5 ms at 50 kHz)
        patch_w=fastts_data_v3.FASTTS_PATCH_W,         # 25 samples -> 10 tok/f
        stem_channels=128,
        stem_kernel=7,
        stem_layers=2,
        d_model=256,
        enc_depth=6,
        dec_depth=6,
        heads=8,
        fsq_levels=[8, 5, 5, 5],
        recon_loss="nrmse",
        pixel_anchor_weight=1.5,
        ssim_win=fastts_data_v3.FASTTS_SSIM_WIN_50KHZ,
        ssim_weight=3.0,
        adversarial_weight=0.15,
        fm_weight=1.0,
        entropy_weight=1.0,
        joint_entropy_weight=1.5,
        adv_warmup_steps=1500,
        consistency_weight=0.0,
        gate_recon_floor=0.02,
    )
    params.update(overrides)
    return fastts_raw_config(**params)


def compute_sxr_tangential_liveness(
    frames_nct: np.ndarray,
    valid_mask_nct: np.ndarray | None,
    *,
    std_min: float = 1e-4,
    ac1_min: float = 0.15,
    finite_frac_min: float = 0.5,
) -> np.ndarray:
    """Dynamic per-shot boolean channel liveness mask ``(18,)`` for ``sxr_tangential``."""
    return fastts_data_v3.compute_shot_channel_liveness(
        frames_nct,
        valid_mask_nct,
        "sxr_upper",  # identical 18-ch SXR geometry & autocorrelation liveness rule
        std_min=std_min,
        ac1_min=ac1_min,
        finite_frac_min=finite_frac_min,
        permanent_dead=(),
    )


# ---------------------------------------------------------------------------
# Unified v3-Signal Loader (supports BOTH cache/v1 H5 AND extra L2 Zarr shots!)
# ---------------------------------------------------------------------------


def _resolve_shot_window_t0_nlive(
    shot_id: int,
    *,
    cache_v1_dir: Path | str,
    level2_dir: Path | str,
    all_stats: Mapping[str, transform.ChannelStats] | None,
    dt_frame: float = timebase_v4.DT_FRAME_S,
) -> tuple[float | None, int | None]:
    h5_path = Path(cache_v1_dir) / "shots" / f"{int(shot_id)}.h5"
    if h5_path.is_file() and all_stats is not None and timebase_v4.PLASMA_IP_SIGNAL in all_stats:
        sd = cache.read_shot(h5_path, [timebase_v4.PLASMA_IP_SIGNAL])
        grid, _ = timebase_v4.shot_window_span_v4(
            sd, all_stats[timebase_v4.PLASMA_IP_SIGNAL], dt_frame=dt_frame
        )
        if grid is not None:
            return float(grid["window_t0"]), int(grid["n_live_frames"])
    l2_sum = actuators_v4._open_zarr_group_safe(
        Path(level2_dir) / f"{int(shot_id)}.zarr" / "summary"
    )
    t_ip = actuators_v4._resolve_time_array_for_var(l2_sum, "ip", ("time",))
    v_ip = actuators_v4._read_array_f64(l2_sum, "ip")
    if t_ip is not None and v_ip is not None:
        grid, _ = timebase_v4.shot_window_span_from_ip_series(t_ip, v_ip, dt_frame=dt_frame)
        if grid is not None:
            return float(grid["window_t0"]), int(grid["n_live_frames"])
    return None, None


def load_v3_signals_for_shot(
    shot_id: int | str,
    signal_names: Sequence[str],
    *,
    cache_v1_dir: Path | str = timebase_v4.CACHE_V1_DEFAULT,
    zarr_root: Path | str = timebase_v4.TOKAMARK_ZARR_DEFAULT,
    level2_dir: Path | str = timebase_v4.LEVEL2_DEFAULT,
    all_stats: Mapping[str, transform.ChannelStats] | None = None,
) -> dict[str, cache.CachedSignal | None]:
    """Load v3 ``CachedSignal``s from ``cache/v1/shots/<shot>.h5`` OR fallback to ``tokamark/v1`` Zarr.

    Enables seamless encoding of all ``+385`` extra FAIR-MAST L2 shots (which have ``tokamark/v1``
    and ``fairmast/level2`` Zarrs but no ``cache/v1`` H5) through v3's frozen codecs!
    """
    shot = int(shot_id)
    h5_path = Path(cache_v1_dir) / "shots" / f"{shot}.h5"
    if h5_path.is_file():
        return cache.read_shot(h5_path, list(signal_names))

    stats_map = all_stats
    if stats_map is None:
        stats_npz = Path(cache_v1_dir) / "stats.npz"
        stats_map = transform.load_stats(stats_npz) if stats_npz.is_file() else {}

    out: dict[str, cache.CachedSignal | None] = {s: None for s in signal_names}
    tm_grp = actuators_v4._open_zarr_group_safe(Path(zarr_root) / f"{shot}.zarr")
    l2_grp = actuators_v4._open_zarr_group_safe(Path(level2_dir) / f"{shot}.zarr")

    for sig in signal_names:
        if "-" not in sig:
            continue
        grp_name, var_name = sig.split("-", 1)
        for root_grp in (tm_grp, l2_grp):
            if root_grp is None or grp_name not in root_grp:
                continue
            sub = root_grp[grp_name]
            if var_name not in sub:
                continue
            t_arr = actuators_v4._resolve_time_array_for_var(sub, var_name, ("time",))
            raw = actuators_v4._read_array_f64(sub, var_name)
            if t_arr is None or raw is None or t_arr.size < 2:
                continue
            if raw.ndim == 1:
                raw = raw[None, :]
            if raw.shape[-1] != t_arr.size:
                continue
            dt = float(np.median(np.diff(t_arr)))
            if not math.isfinite(dt) or dt <= 0.0:
                continue
            t0 = float(t_arr[0] - 0.5 * dt)
            st = stats_map.get(sig)
            if st is not None:
                exp_shape = st.mean.shape
                if raw.shape[:-1] != exp_shape:
                    # Pad variable-length 1D profiles (e.g. equilibrium/lcfs_{r,z} <= 170) with NaN
                    if len(exp_shape) == 1 and raw.ndim == 2 and raw.shape[0] < exp_shape[0]:
                        padded = np.full((exp_shape[0], raw.shape[1]), np.nan, dtype=np.float64)
                        padded[: raw.shape[0]] = raw
                        raw = padded
                    else:
                        continue
                vals_norm = transform.to_model(raw, st).astype(np.float32)
            else:
                vals_norm = raw.astype(np.float32)
            out[sig] = cache.CachedSignal(values=vals_norm, t0=t0, dt=dt)
            break
    return out


def _extract_sxr_level_stats_for_shot(
    shot_id: int,
    window_t0: float,
    n_live: int,
    *,
    cache_v1_dir: Path | str,
    zarr_root: Path | str,
    level2_dir: Path | str,
    all_stats: Mapping[str, transform.ChannelStats] | None,
    dt_frame: float = timebase_v4.DT_FRAME_S,
) -> np.ndarray:
    sd = load_v3_signals_for_shot(
        shot_id,
        [
            fastts_data_v3.FASTTS_SIGNALS["sxr_upper"][0],
            fastts_data_v3.FASTTS_SIGNALS["sxr_lower"][0],
        ],
        cache_v1_dir=cache_v1_dir,
        zarr_root=zarr_root,
        level2_dir=level2_dir,
        all_stats=all_stats,
    )
    res: dict[str, tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]] = {}
    for mod in ("sxr_upper", "sxr_lower"):
        sig_name, _ = fastts_data_v3.FASTTS_SIGNALS[mod]
        cs = sd.get(sig_name)
        if cs is None or cs.values.shape[-1] == 0:
            res[mod] = (None, None, None)
            continue
        fr, vm = fastts_data_v3.extract_fastts_frames_5ms(
            cs.values, float(cs.t0), float(cs.dt), float(window_t0), n_live, dt_frame=dt_frame
        )
        ch_live = fastts_data_v3.compute_shot_channel_liveness(fr, vm, mod)
        res[mod] = (fr, vm, ch_live)
    return compute_sxr_level_stats_frames(
        *res["sxr_upper"], *res["sxr_lower"], n_frames=n_live
    )
