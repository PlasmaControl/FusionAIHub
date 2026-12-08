"""Additive FPP-Relevant FAIR-MAST v4 extensions (`v4_fpp_1b`, 23 modalities / 634 tok/f, 76-ch actuators).

Strictly additive over FAIR-MAST v4 (zero mutations to core ``ignite/``, ``v2/``, ``v3/``, or
existing ``v4_5ms/cache``):
  1. **Per-Frame Physical-Volt RMS Level-Factorized SXR (`sxr_upper`, `sxr_lower` + `sxr_level_stats`):**
     Eliminates v3 ``asinh``/``sinh`` Jensen amplitude overshoot by factorizing every 5 ms frame
     linearly in physical Volts: ``x_phys[f] = x_shape[f] * max(rms_f, rms_floor) + mean_f``,
     where ``FastTS5msCodec`` encodes zero-mean unit-RMS shape ``x_shape`` and Ordered-256
     ``sxr_level_stats`` encodes physical ``[upper_mean_V, upper_log10_rms_V, lower_mean_V, lower_log10_rms_V]``.
  2. **Monochrome ELM/Filament Camera (`rbb_camera`, 16 tok/f):**
     Lightweight 5 ms ``64x64`` grayscale FSQ[8,5,5,5] codec for ``level1/<shot>.zarr/rbb``.
  3. **FPP Disruption / Divertor / Passive-Wall Ordered-256 Modalities (+22 tok/f):**
     - ``hxr_disruption`` (8 tok/f): ``ahx/{hxr_mezzw,hxr_s,hxr_w}`` (3) + ``amh`` halo P2L/P2U
       sum & toroidal peak (4) + ``asm/out_rating`` locked-mode indicator (1).
     - ``divertor_ir`` (6 tok/f): ``ait`` (with per-signal ``air`` fallback)
       ``{etot_osp, etot_osp_elm, etot_isp, etot_isp_elm, lampowpp_osp, minpow_dens_osp_elm}``.
     - ``pf_passive`` (8 tok/f): 78-channel invariant ``level2/pf_passive`` vessel eddy currents -> 8-PC RidgePCA.
  4. **FPP 76-Channel Actuators (152-D packed, strictly masked on TokaMark/G5):**
     Exact 64-ch ``ACTUATOR_GROUPS_V4`` (indices 0..63; 0..53 == v3) + 10 ``level1/aga`` gas-puff
     fueling channels (64..73) + 2 ``level1/amc`` EFCC/RMP perturbation coils (74..75).
"""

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

from ...config import FastTSCodecConfig
from .. import cache, transform
from ..tokenizers.grid import GridSet
from ..v3 import fastts_data_v3, fixed_codecs
from . import actuators_v4, codecs_v4, dynamics_v4, timebase_v4

# ---------------------------------------------------------------------------
# Paths & Core Schema Constants (23 Modalities, 634 tok/f <= 650)
# ---------------------------------------------------------------------------

DEFAULT_V4_FPP_ROOT: Path = Path("/models/intermediate/mast/v4_fpp_5ms")
DEFAULT_V4_FPP_CACHE_DIR: Path = DEFAULT_V4_FPP_ROOT / "cache"
DEFAULT_V4_FPP_CODECS_DIR: Path = DEFAULT_V4_FPP_ROOT / "codecs"
DEFAULT_V4_FPP_RUNS_DIR: Path = DEFAULT_V4_FPP_ROOT / "runs"

ORDERED_N_BINS: int = timebase_v4.ORDERED_N_BINS            # 256
ORDERED_MISSING_CODE: int = timebase_v4.ORDERED_MISSING_CODE  # 256
ORDERED_VOCAB_SIZE: int = timebase_v4.ORDERED_VOCAB_SIZE    # 257
CAMERA_MISSING_CODE: int = timebase_v4.CAMERA_MISSING_CODE  # 1000
PLACEHOLDER_CODE: int = timebase_v4.PLACEHOLDER_CODE        # 0

RBB_N_TOK: int = 16
HXR_DISRUPTION_N_TOK: int = 8
DIVERTOR_IR_N_TOK: int = 6
PF_PASSIVE_N_COMP: int = 8
PF_PASSIVE_N_TOK: int = PF_PASSIVE_N_COMP

FPP_NEW_ORDERED_MODALITIES: tuple[str, ...] = (
    "hxr_disruption",
    "divertor_ir",
    "pf_passive",
)
FPP_FIXED_MODALITIES: tuple[str, ...] = (
    "sxr_level_stats",
    *FPP_NEW_ORDERED_MODALITIES,
)
FPP_NEW_MODALITIES: tuple[str, ...] = (
    "rbb",
    *FPP_NEW_ORDERED_MODALITIES,
)

ORDERED_SOFT_MODALITIES_V4_FPP: tuple[str, ...] = (
    *timebase_v4.ORDERED_SOFT_MODALITIES_V4,
    *FPP_NEW_ORDERED_MODALITIES,
)

CANONICAL_MODALITIES_V4_FPP: tuple[dynamics_v4.ModalitySpecV4, ...] = (
    # --- 19 FAIR-MAST v4 modalities (596 tok/f, exact prefix parity) ---
    *dynamics_v4.CANONICAL_MODALITIES_V4,
    # --- 4 additive FPP modalities (+38 tok/f -> 634 tok/f <= 650) ---
    dynamics_v4.ModalitySpecV4(
        "rbb", "video", RBB_N_TOK, 1001, CAMERA_MISSING_CODE, False
    ),
    dynamics_v4.ModalitySpecV4(
        "hxr_disruption", "slowts", HXR_DISRUPTION_N_TOK, ORDERED_VOCAB_SIZE, ORDERED_MISSING_CODE, True
    ),
    dynamics_v4.ModalitySpecV4(
        "divertor_ir", "slowts", DIVERTOR_IR_N_TOK, ORDERED_VOCAB_SIZE, ORDERED_MISSING_CODE, True
    ),
    dynamics_v4.ModalitySpecV4(
        "pf_passive", "slowts", PF_PASSIVE_N_TOK, ORDERED_VOCAB_SIZE, ORDERED_MISSING_CODE, True
    ),
)

TOTAL_TOKENS_PER_FRAME_V4_FPP: int = sum(m.n_tok for m in CANONICAL_MODALITIES_V4_FPP)  # 634
MODALITY_SPEC_MAP_V4_FPP: dict[str, dynamics_v4.ModalitySpecV4] = {
    m.name: m for m in CANONICAL_MODALITIES_V4_FPP
}

# Balanced modality loss weights across all 23 FPP modalities (aligned with fpp_balanced, sums to 1.0)
_RAW_FPP_MOD_WEIGHTS: dict[str, float] = {
    **dynamics_v4.DEFAULT_V4_MOD_WEIGHTS,
    "mirnov_omv": 0.11,
    "mirnov_cc": 0.11,
    "efit_scalars": 0.12,
    "efit_shape_psi": 0.08,
    "thomson_te": 0.06,
    "thomson_ne": 0.06,
    "magnetics_slow": 0.08,
    "actuators_out": 0.08,
    "rbb": 0.04,
    "hxr_disruption": 0.03,
    "divertor_ir": 0.025,
    "pf_passive": 0.025,
}
_W_SUM = sum(_RAW_FPP_MOD_WEIGHTS[m.name] for m in CANONICAL_MODALITIES_V4_FPP)
DEFAULT_V4_FPP_MOD_WEIGHTS: dict[str, float] = {
    m.name: float(_RAW_FPP_MOD_WEIGHTS[m.name] / _W_SUM) for m in CANONICAL_MODALITIES_V4_FPP
}

# ---------------------------------------------------------------------------
# 1. Per-Frame Physical-Volt RMS Level-Factorized SXR (Zero Jensen Overshoot)
# ---------------------------------------------------------------------------

SXR_LEVEL_NORM_MODALITIES: tuple[str, ...] = ("sxr_upper", "sxr_lower")
SXR_N_CH: int = 18
SXR_RMS_FLOOR_V: float = 1.0e-4          # 0.1 mV floor for silent frames
SXR_LOG10_RMS_MIN: float = -5.0          # log10(1e-5 V)
SXR_LOG10_RMS_MAX: float = 1.5           # log10(~31.6 V)
SXR_MEAN_CLIP_V: tuple[float, float] = (-2.0, 20.0)
SXR_SHAPE_CLIP_Z: float = 8.0


def default_fpp_sxr_config_5ms(**overrides: Any) -> FastTSCodecConfig:
    """Arm-B 5 ms ``FastTSCodecConfig`` for level-normalized 18-ch ``sxr_upper``/``sxr_lower`` (10 tok/f)."""
    return codecs_v4.default_sxr_tangential_config_5ms(**overrides)


def load_sxr_physical_50khz_frames(
    shot_id: int | str,
    modality: str,
    window_t0: float,
    n_live: int,
    *,
    cache_v1_dir: Path | str = timebase_v4.CACHE_V1_DEFAULT,
    zarr_root: Path | str = timebase_v4.TOKAMARK_ZARR_DEFAULT,
    level2_dir: Path | str = timebase_v4.LEVEL2_DEFAULT,
    all_stats: Mapping[str, transform.ChannelStats] | None = None,
    dt_frame: float = timebase_v4.DT_FRAME_S,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Load physical-Volt 50 kHz 5 ms frames ``(F, 18, 250)``, ``vmask``, and ``ch_live`` for SXR.

    Reads directly in physical Volts (inverting ``cache/v1`` transform if loaded from H5, or
    reading raw Volts directly from ``tokamark/v1`` / ``level2`` Zarr) so ZERO ``asinh``/``sinh``
    nonlinearity enters the FSQ codec!
    """
    if modality not in SXR_LEVEL_NORM_MODALITIES:
        raise ValueError(f"Expected modality in {SXR_LEVEL_NORM_MODALITIES}, got {modality!r}")
    sig_name, n_ch = fastts_data_v3.FASTTS_SIGNALS[modality]
    shot = int(shot_id)
    n_l = int(n_live)
    if n_l <= 0:
        return None

    stats_map = all_stats
    if stats_map is None:
        stats_npz = Path(cache_v1_dir) / "stats.npz"
        stats_map = transform.load_stats(stats_npz) if stats_npz.is_file() else {}

    vals_phys: np.ndarray | None = None
    sig_t0: float = 0.0
    sig_dt: float = 0.0

    # Path 1: fast cache/v1 H5 + exact inverse transform -> physical Volts
    h5_path = Path(cache_v1_dir) / "shots" / f"{shot}.h5"
    if h5_path.is_file() and sig_name in stats_map:
        try:
            sd = cache.read_shot(h5_path, [sig_name])
            cs = sd.get(sig_name)
            if cs is not None and cs.values.shape[-1] > 0:
                vals_phys = transform.to_physical(cs.values, stats_map[sig_name]).astype(np.float32)
                sig_t0 = float(cs.t0)
                sig_dt = float(cs.dt)
        except Exception:
            vals_phys = None

    # Path 2: direct raw Volts from tokamark/v1 or fairmast/level2 Zarr (covers +385 extra L2 shots)
    if vals_phys is None:
        grp_name, var_name = sig_name.split("-", 1)
        for root in (Path(zarr_root), Path(level2_dir)):
            grp = actuators_v4._open_zarr_group_safe(root / f"{shot}.zarr" / grp_name)
            if grp is None or var_name not in grp:
                continue
            t_arr = actuators_v4._resolve_time_array_for_var(grp, var_name, ("time",))
            raw = actuators_v4._read_array_f64(grp, var_name)
            if (
                t_arr is None
                or raw is None
                or raw.ndim != 2
                or raw.shape[0] != n_ch
                or raw.shape[1] != t_arr.size
                or t_arr.size < 2
            ):
                continue
            dt = float(np.median(np.diff(t_arr)))
            if not math.isfinite(dt) or dt <= 0.0:
                continue
            if dt < 1.5e-5:
                vals_phys, sig_t0, sig_dt = codecs_v4.boxcar_decimate_to_50khz(raw, t_arr, factor=10)
            else:
                vals_phys = raw.astype(np.float32)
                sig_t0 = float(t_arr[0] - 0.5 * dt)
                sig_dt = dt
            break

    if vals_phys is None or vals_phys.shape[0] != n_ch or vals_phys.shape[1] == 0:
        return None

    frames, vmask = fastts_data_v3.extract_fastts_frames_5ms(
        vals_phys, sig_t0, sig_dt, float(window_t0), n_l, dt_frame=dt_frame
    )
    ch_live = fastts_data_v3.compute_shot_channel_liveness(frames, vmask, modality)
    return frames.astype(np.float32), vmask.astype(bool), ch_live.astype(bool)


def factorize_sxr_frames_rms(
    phys_frames: np.ndarray,
    vmask: np.ndarray | None,
    ch_live: np.ndarray | None,
    *,
    rms_floor_v: float = SXR_RMS_FLOOR_V,
    clip_z: float = SXR_SHAPE_CLIP_Z,
) -> tuple[np.ndarray, np.ndarray]:
    """Factorize physical-Volt 5 ms SXR frames ``(F, C, L)`` into unit-RMS shape + physical level stats.

    Returns
    -------
    shape_frames : ``float32 (F, C, L)`` clipped to ``[-clip_z, +clip_z]`` (zero-mean, unit-RMS
                   across live channels on each 5 ms frame).
    level_stats : ``float64 (F, 2)`` = ``[mean_V, log10(max(rms_V, 1e-5))]`` (NaN on empty frames).
    """
    arr = np.asarray(phys_frames, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D (F, C, L), got {arr.shape}")
    n_f, n_c, _ = arr.shape
    vm = np.isfinite(arr) if vmask is None else (np.asarray(vmask, dtype=bool) & np.isfinite(arr))
    if ch_live is not None and bool(np.any(ch_live)):
        live_idx = np.flatnonzero(np.asarray(ch_live, dtype=bool))
    else:
        live_idx = np.arange(n_c, dtype=np.int64)

    shape_out = np.zeros_like(arr, dtype=np.float32)
    stats_out = np.full((n_f, 2), np.nan, dtype=np.float64)
    floor_v = float(rms_floor_v)
    cz = float(clip_z)

    for f in range(n_f):
        sub_m = vm[f, live_idx, :]
        if not bool(sub_m.any()):
            continue
        vals = arr[f, live_idx, :][sub_m]
        mu = float(vals.mean())
        rms = float(vals.std())
        mu_c = float(np.clip(mu, SXR_MEAN_CLIP_V[0], SXR_MEAN_CLIP_V[1]))
        log10_rms = float(np.clip(math.log10(max(rms, 1.0e-5)), SXR_LOG10_RMS_MIN, SXR_LOG10_RMS_MAX))
        stats_out[f, 0] = mu_c
        stats_out[f, 1] = log10_rms

        scale = max(rms, floor_v)
        norm = np.where(vm[f], (arr[f] - mu_c) / scale, 0.0)
        if cz > 0.0:
            norm = np.clip(norm, -cz, cz)
        shape_out[f] = norm.astype(np.float32)

    return shape_out, stats_out


def reconstruct_sxr_frames_from_rms(
    shape_frames: np.ndarray,
    level_stats: np.ndarray,
    *,
    rms_floor_v: float = SXR_RMS_FLOOR_V,
) -> np.ndarray:
    """Linearly invert :func:`factorize_sxr_frames_rms` back to physical Volts (zero Jensen overshoot)."""
    sh = np.asarray(shape_frames, dtype=np.float64)
    st = np.asarray(level_stats, dtype=np.float64)
    if sh.ndim != 3 or st.ndim != 2 or st.shape[1] < 2:
        raise ValueError(f"Shape mismatch: shape_frames={sh.shape}, level_stats={st.shape}")
    n_f = min(sh.shape[0], st.shape[0])
    out = np.full(sh.shape, np.nan, dtype=np.float32)
    floor_v = float(rms_floor_v)
    for f in range(n_f):
        mu = float(st[f, 0])
        l10 = float(st[f, 1])
        if not (math.isfinite(mu) and math.isfinite(l10)):
            continue
        rms = max(10.0 ** float(np.clip(l10, SXR_LOG10_RMS_MIN, SXR_LOG10_RMS_MAX)), floor_v)
        out[f] = (sh[f] * rms + mu).astype(np.float32)
    return out


# ---------------------------------------------------------------------------
# 2. FPP Disruption / Divertor / Passive-Wall Signal Specifications & Loaders
# ---------------------------------------------------------------------------

# 8-token hxr_disruption: 3 ahx + 4 amh halo (P2L/P2U sum & peak) + 1 asm locked-mode rating
HXR_DISRUPTION_SPECS: tuple[tuple[str, str, float, float, float], ...] = (
    # (name, xform, clip_lo, clip_hi, scale)
    ("ahx/hxr_mezzw", "asinh", -5.0, 5.0, 0.01),
    ("ahx/hxr_s", "asinh", -5.0, 5.0, 0.01),
    ("ahx/hxr_w", "asinh", -5.0, 5.0, 0.01),
    ("amh/halo_sum_p2l", "asinh", -500.0, 500.0, 0.5),
    ("amh/halo_sum_p2u", "asinh", -500.0, 500.0, 0.5),
    ("amh/halo_peak_p2l", "asinh", 0.0, 500.0, 0.25),
    ("amh/halo_peak_p2u", "asinh", 0.0, 500.0, 0.25),
    ("asm/out_rating", "linear", 0.0, 1.0, 1.0),  # MAST saddle-coil locked-mode indicator [0, 1]
)

# 6-token divertor_ir: ait preferred with per-signal air fallback (identical schema & SI units!)
DIVERTOR_IR_SPECS: tuple[tuple[str, str, float, float, float], ...] = (
    # (var_name, xform, clip_lo, clip_hi, scale)
    ("etot_osp", "asinh", -5.0, 200.0, 0.05),             # kJ
    ("etot_osp_elm", "asinh", -5.0, 200.0, 0.05),         # kJ
    ("etot_isp", "asinh", -5.0, 200.0, 0.02),             # kJ
    ("etot_isp_elm", "asinh", -5.0, 200.0, 0.02),         # kJ
    ("lampowpp_osp", "linear", 0.0, 2.0, 1.0),            # m
    ("minpow_dens_osp_elm", "asinh", -200.0, 500.0, 0.5), # MW / m^2
)

# 78-channel campaign-invariant L2/pf_passive eddy-current vector -> 8-PC RidgePCA
PF_PASSIVE_FIXED_2D_GROUPS: tuple[tuple[str, int], ...] = (
    ("incon_current", 10),
    ("lhorw_current", 6),
    ("mid_current", 12),
    ("p2larm_current", 3),
    ("p2ldivpl_current", 2),
    ("p2uarm_current", 3),
    ("p2udivpl_current", 2),
    ("ring_current", 10),
    ("rodgr_current", 12),
    ("uhorw_current", 6),
    ("vertw_current", 8),
)  # 74 channels
PF_PASSIVE_SCALAR_1D_KEYS: tuple[str, ...] = (
    "endcrown_l_current",
    "endcrown_u_current",
)  # +2 channels -> 76
PF_PASSIVE_SUMMED_2D_KEYS: tuple[str, ...] = (
    "botcol_current",  # (1, T) in 90% shots, (6, T) in 10% -> total summed current invariant across campaigns!
    "topcol_current",
)  # +2 channels -> 78
PF_PASSIVE_N_CH: int = (
    sum(c for _, c in PF_PASSIVE_FIXED_2D_GROUPS)
    + len(PF_PASSIVE_SCALAR_1D_KEYS)
    + len(PF_PASSIVE_SUMMED_2D_KEYS)
)  # 78
PF_PASSIVE_CLIP_A: tuple[float, float] = (-2.0e6, 2.0e6)
PF_PASSIVE_ASINH_SCALE_A: float = 1.0e3


def _bin_1d_mean(
    t_arr: np.ndarray | None,
    vals: np.ndarray | None,
    window_t0: float,
    n_live: int,
    *,
    dt_frame: float = timebase_v4.DT_FRAME_S,
) -> np.ndarray:
    n_l = int(n_live)
    out = np.full(n_l, np.nan, dtype=np.float64)
    if n_l <= 0 or t_arr is None or vals is None or t_arr.size == 0 or vals.size == 0:
        return out
    t1 = np.asarray(t_arr, dtype=np.float64).reshape(-1)
    v1 = np.asarray(vals, dtype=np.float64).reshape(-1)
    if t1.size != v1.size:
        return out
    fi = timebase_v4.map_timestamps_to_frames(t1, float(window_t0), dt_frame=float(dt_frame))
    ok = np.isfinite(t1) & np.isfinite(v1) & (fi >= 0) & (fi < n_l)
    if not bool(ok.any()):
        return out
    sums = np.zeros(n_l, dtype=np.float64)
    cnts = np.zeros(n_l, dtype=np.int64)
    np.add.at(sums, fi[ok], v1[ok])
    np.add.at(cnts, fi[ok], 1)
    has = cnts > 0
    out[has] = sums[has] / cnts[has]
    return out


def _open_l1_group(
    shot_id: int,
    group_name: str,
    *,
    level1_dir: Path | str = timebase_v4.LEVEL1_DEFAULT,
    level1_act_dir: Path | str | None = timebase_v4.LEVEL1_ACT_DEFAULT,
) -> Any | None:
    roots = [Path(level1_dir)]
    if level1_act_dir is not None:
        p_act = Path(level1_act_dir)
        if p_act != roots[0]:
            roots.append(p_act)
    for root in roots:
        grp = actuators_v4._open_zarr_group_safe(root / f"{int(shot_id)}.zarr" / group_name)
        if grp is not None:
            return grp
    return None


def load_hxr_disruption_frames(
    shot_id: int | str,
    window_t0: float,
    n_live: int,
    *,
    level1_dir: Path | str = timebase_v4.LEVEL1_DEFAULT,
    level1_act_dir: Path | str | None = timebase_v4.LEVEL1_ACT_DEFAULT,
    dt_frame: float = timebase_v4.DT_FRAME_S,
) -> np.ndarray:
    """Load 8-channel ``hxr_disruption`` on 5 ms grid ``(F, 8)`` in transformed space."""
    shot = int(shot_id)
    n_l = int(n_live)
    raw = np.full((n_l, HXR_DISRUPTION_N_TOK), np.nan, dtype=np.float64)
    if n_l <= 0:
        return raw

    # [0..2] ahx: hxr_mezzw, hxr_s, hxr_w
    ahx = _open_l1_group(shot, "ahx", level1_dir=level1_dir, level1_act_dir=level1_act_dir)
    if ahx is not None:
        for idx, var in enumerate(("hxr_mezzw", "hxr_s", "hxr_w")):
            if var in ahx:
                t_arr = actuators_v4._resolve_time_array_for_var(ahx, var, ("time", "timesec"))
                v_arr = actuators_v4._read_array_f64(ahx, var)
                raw[:, idx] = _bin_1d_mean(t_arr, v_arr, window_t0, n_l, dt_frame=dt_frame)

    # [3..6] amh: halo_sum_p2l, halo_sum_p2u, halo_peak_p2l, halo_peak_p2u
    amh = _open_l1_group(shot, "amh", level1_dir=level1_dir, level1_act_dir=level1_act_dir)
    if amh is not None:
        for col_idx, var in ((3, "halo_sum_p2l"), (4, "halo_sum_p2u")):
            if var in amh:
                t_arr = actuators_v4._resolve_time_array_for_var(amh, var, ("time", "timesec"))
                v_arr = actuators_v4._read_array_f64(amh, var)
                raw[:, col_idx] = _bin_1d_mean(t_arr, v_arr, window_t0, n_l, dt_frame=dt_frame)

        for col_idx, prefix in ((5, "halo_p2l_"), (6, "halo_p2u_")):
            sector_cols: list[np.ndarray] = []
            for sec in range(1, 7):
                var = f"{prefix}{sec}"
                if var in amh:
                    t_arr = actuators_v4._resolve_time_array_for_var(amh, var, ("time", "timesec"))
                    v_arr = actuators_v4._read_array_f64(amh, var)
                    b = _bin_1d_mean(t_arr, v_arr, window_t0, n_l, dt_frame=dt_frame)
                    if np.isfinite(b).any():
                        sector_cols.append(np.abs(b))
            if sector_cols:
                stack = np.stack(sector_cols, axis=0)  # (S, F)
                has_any = np.isfinite(stack).any(axis=0)
                if has_any.any():
                    raw[has_any, col_idx] = np.nanmax(stack[:, has_any], axis=0)

    # [7] asm: out_rating (MAST saddle-coil locked-mode rating in [0, 1] on out_time)
    asm = _open_l1_group(shot, "asm", level1_dir=level1_dir, level1_act_dir=level1_act_dir)
    if asm is not None and "out_rating" in asm:
        t_arr = actuators_v4._resolve_time_array_for_var(asm, "out_rating", ("out_time", "time"))
        v_arr = actuators_v4._read_array_f64(asm, "out_rating")
        raw[:, 7] = _bin_1d_mean(t_arr, v_arr, window_t0, n_l, dt_frame=dt_frame)

    out = np.full_like(raw, np.nan, dtype=np.float64)
    for j, (_, xform, c_lo, c_hi, sc) in enumerate(HXR_DISRUPTION_SPECS):
        out[:, j] = codecs_v4.apply_signal_transform(raw[:, j], xform, c_lo, c_hi, sc)
    return out


def load_divertor_ir_frames(
    shot_id: int | str,
    window_t0: float,
    n_live: int,
    *,
    level1_dir: Path | str = timebase_v4.LEVEL1_DEFAULT,
    level1_act_dir: Path | str | None = timebase_v4.LEVEL1_ACT_DEFAULT,
    dt_frame: float = timebase_v4.DT_FRAME_S,
) -> np.ndarray:
    """Load 6-channel ``divertor_ir`` on 5 ms grid ``(F, 6)`` (``ait`` with per-signal ``air`` fallback)."""
    shot = int(shot_id)
    n_l = int(n_live)
    raw = np.full((n_l, DIVERTOR_IR_N_TOK), np.nan, dtype=np.float64)
    if n_l <= 0:
        return raw

    ait = _open_l1_group(shot, "ait", level1_dir=level1_dir, level1_act_dir=level1_act_dir)
    air = _open_l1_group(shot, "air", level1_dir=level1_dir, level1_act_dir=level1_act_dir)
    for j, (var, _, _, _, _) in enumerate(DIVERTOR_IR_SPECS):
        col = np.full(n_l, np.nan, dtype=np.float64)
        for grp in (ait, air):
            if grp is None or var not in grp:
                continue
            t_arr = actuators_v4._resolve_time_array_for_var(grp, var, ("time", "timesec"))
            v_arr = actuators_v4._read_array_f64(grp, var)
            cand = _bin_1d_mean(t_arr, v_arr, window_t0, n_l, dt_frame=dt_frame)
            fill = ~np.isfinite(col) & np.isfinite(cand)
            if fill.any():
                col[fill] = cand[fill]
        raw[:, j] = col

    out = np.full_like(raw, np.nan, dtype=np.float64)
    for j, (_, xform, c_lo, c_hi, sc) in enumerate(DIVERTOR_IR_SPECS):
        out[:, j] = codecs_v4.apply_signal_transform(raw[:, j], xform, c_lo, c_hi, sc)
    return out


def load_pf_passive_frames(
    shot_id: int | str,
    window_t0: float,
    n_live: int,
    *,
    level2_dir: Path | str = timebase_v4.LEVEL2_DEFAULT,
    dt_frame: float = timebase_v4.DT_FRAME_S,
) -> np.ndarray:
    """Load 78-ch invariant ``level2/pf_passive`` vessel eddy currents on 5 ms grid ``(F, 78)`` (asinh)."""
    shot = int(shot_id)
    n_l = int(n_live)
    out = np.full((n_l, PF_PASSIVE_N_CH), np.nan, dtype=np.float64)
    if n_l <= 0:
        return out

    grp = actuators_v4._open_zarr_group_safe(Path(level2_dir) / f"{shot}.zarr" / "pf_passive")
    if grp is None:
        return out
    t_arr = actuators_v4._resolve_time_array_for_var(grp, "incon_current", ("time",))
    if t_arr is None or t_arr.size == 0:
        return out

    col_off = 0
    # 1. Fixed-width 2D coil current arrays (74 ch)
    for key, n_ch in PF_PASSIVE_FIXED_2D_GROUPS:
        arr = actuators_v4._read_array_f64(grp, key)
        if arr is not None and arr.ndim == 2 and arr.shape == (n_ch, t_arr.size):
            for c in range(n_ch):
                out[:, col_off + c] = _bin_1d_mean(t_arr, arr[c], window_t0, n_l, dt_frame=dt_frame)
        col_off += n_ch

    # 2. 1D endcrown currents (2 ch)
    for key in PF_PASSIVE_SCALAR_1D_KEYS:
        arr = actuators_v4._read_array_f64(grp, key)
        if arr is not None and arr.ndim == 1 and arr.size == t_arr.size:
            out[:, col_off] = _bin_1d_mean(t_arr, arr, window_t0, n_l, dt_frame=dt_frame)
        elif arr is not None and arr.ndim == 2 and arr.shape[-1] == t_arr.size:
            out[:, col_off] = _bin_1d_mean(t_arr, np.nansum(arr, axis=0), window_t0, n_l, dt_frame=dt_frame)
        col_off += 1

    # 3. Campaign-variable botcol / topcol summed currents (2 ch)
    for key in PF_PASSIVE_SUMMED_2D_KEYS:
        arr = actuators_v4._read_array_f64(grp, key)
        if arr is not None and arr.ndim == 2 and arr.shape[-1] == t_arr.size:
            valid_t = np.isfinite(arr).any(axis=0)
            summed = np.where(valid_t, np.nansum(arr, axis=0), np.nan)
            out[:, col_off] = _bin_1d_mean(t_arr, summed, window_t0, n_l, dt_frame=dt_frame)
        elif arr is not None and arr.ndim == 1 and arr.size == t_arr.size:
            out[:, col_off] = _bin_1d_mean(t_arr, arr, window_t0, n_l, dt_frame=dt_frame)
        col_off += 1

    return codecs_v4.apply_signal_transform(
        out, "asinh", PF_PASSIVE_CLIP_A[0], PF_PASSIVE_CLIP_A[1], PF_PASSIVE_ASINH_SCALE_A
    )


# ---------------------------------------------------------------------------
# 3. FPPFixedCodecsV4 Bundle (sxr_level_stats_phys + hxr_disruption + divertor_ir + pf_passive)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FPPFixedCodecsV4:
    """Ordered-256 soft two-bin fixed codec bundle for FPP modalities (26 tok/f total)."""

    pf_passive_pca: codecs_v4.RidgePCAModel
    grids: dict[str, GridSet]  # keys: sxr_level_stats, hxr_disruption, divertor_ir, pf_passive
    n_train_shots: int
    sxr_rms_floor_v: float = SXR_RMS_FLOOR_V

    def encode_shot_soft(
        self,
        shot_id: int | str,
        window_t0: float,
        n_live: int,
        *,
        padded_frames: int = timebase_v4.MIN_PADDED_FRAMES,
        level1_dir: Path | str = timebase_v4.LEVEL1_DEFAULT,
        level1_act_dir: Path | str | None = timebase_v4.LEVEL1_ACT_DEFAULT,
        level2_dir: Path | str = timebase_v4.LEVEL2_DEFAULT,
        sxr_level_stats_phys: np.ndarray | None = None,
        dt_frame: float = timebase_v4.DT_FRAME_S,
        weight_dtype: Any = np.float16,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, bool]]:
        """Encode all 4 FPP Ordered-256 modalities onto ``(F_pad, n_tok)`` soft two-bin tensors."""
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

        # 1. Physical-Volt sxr_level_stats (4 tok/f)
        if sxr_level_stats_phys is not None:
            _pack("sxr_level_stats", np.asarray(sxr_level_stats_phys, dtype=np.float64)[:n_l])
        else:
            _pack("sxr_level_stats", np.full((n_l, 4), np.nan, dtype=np.float64))

        # 2. hxr_disruption (8 tok/f)
        hxr = load_hxr_disruption_frames(
            shot_id, window_t0, n_l, level1_dir=level1_dir, level1_act_dir=level1_act_dir, dt_frame=dt_frame
        )
        _pack("hxr_disruption", hxr)

        # 3. divertor_ir (6 tok/f)
        div_ir = load_divertor_ir_frames(
            shot_id, window_t0, n_l, level1_dir=level1_dir, level1_act_dir=level1_act_dir, dt_frame=dt_frame
        )
        _pack("divertor_ir", div_ir)

        # 4. pf_passive (8 tok/f)
        pfp = load_pf_passive_frames(shot_id, window_t0, n_l, level2_dir=level2_dir, dt_frame=dt_frame)
        pfp_pc = self.pf_passive_pca.project(pfp)
        _pack("pf_passive", pfp_pc)

        return codes_out, weights_out, present_out

    def decode_sxr_level_stats_soft(
        self, codes: np.ndarray | torch.Tensor, soft_w: np.ndarray | torch.Tensor
    ) -> np.ndarray:
        """Decode ``(F, 4)`` -> physical ``[u_mean_V, u_log10_rms_V, l_mean_V, l_log10_rms_V]``."""
        return fixed_codecs.decode_soft_pair_values(self.grids["sxr_level_stats"], codes, soft_w)

    def decode_hxr_disruption_soft(
        self, codes: np.ndarray | torch.Tensor, soft_w: np.ndarray | torch.Tensor
    ) -> dict[str, np.ndarray]:
        vals = fixed_codecs.decode_soft_pair_values(self.grids["hxr_disruption"], codes, soft_w)
        out: dict[str, np.ndarray] = {}
        for j, (name, xform, _, _, sc) in enumerate(HXR_DISRUPTION_SPECS):
            out[name] = codecs_v4.invert_signal_transform(vals[:, j], xform, sc)
        return out

    def decode_divertor_ir_soft(
        self, codes: np.ndarray | torch.Tensor, soft_w: np.ndarray | torch.Tensor
    ) -> dict[str, np.ndarray]:
        vals = fixed_codecs.decode_soft_pair_values(self.grids["divertor_ir"], codes, soft_w)
        out: dict[str, np.ndarray] = {}
        for j, (var, xform, _, _, sc) in enumerate(DIVERTOR_IR_SPECS):
            out[var] = codecs_v4.invert_signal_transform(vals[:, j], xform, sc)
        return out

    def decode_pf_passive_soft(
        self, codes: np.ndarray | torch.Tensor, soft_w: np.ndarray | torch.Tensor
    ) -> np.ndarray:
        """Decode ``(F, 8)`` -> reconstructed 78-ch physical eddy currents ``(F, 78)`` in Amperes."""
        pcs = fixed_codecs.decode_soft_pair_values(self.grids["pf_passive"], codes, soft_w)
        u = self.pf_passive_pca.reconstruct(pcs)
        return codecs_v4.invert_signal_transform(u, "asinh", PF_PASSIVE_ASINH_SCALE_A)

    def save(self, out_dir: Path | str) -> tuple[Path, Path]:
        od = Path(out_dir)
        od.mkdir(parents=True, exist_ok=True)
        npz_path = od / "fpp_fixed_codecs_v4.npz"
        json_path = od / "fpp_fixed_codecs_v4.json"

        arrays: dict[str, np.ndarray] = {}
        arrays.update(self.pf_passive_pca.to_npz_dict("pf_passive"))
        for mod, g in self.grids.items():
            arrays[f"grid__{mod}__lo"] = g.lo.astype(np.float64)
            arrays[f"grid__{mod}__hi"] = g.hi.astype(np.float64)
            arrays[f"grid__{mod}__width"] = g.width.astype(np.float64)
            arrays[f"grid__{mod}__n_bins"] = np.asarray([g.n_bins], dtype=np.int64)

        meta = {
            "schema_version": "ignite_mast_v4_fpp_fixed_codecs",
            "n_train_shots": int(self.n_train_shots),
            "sxr_rms_floor_v": float(self.sxr_rms_floor_v),
            "modalities": {mod: int(g.n_tok) for mod, g in self.grids.items()},
            "hxr_disruption_specs": [s[0] for s in HXR_DISRUPTION_SPECS],
            "divertor_ir_specs": [s[0] for s in DIVERTOR_IR_SPECS],
            "pf_passive_n_ch": PF_PASSIVE_N_CH,
            "pf_passive_n_comp": int(self.pf_passive_pca.n_comp),
        }
        tmp_npz = npz_path.with_name(f"{npz_path.name}.{os.getpid()}.tmp.npz")
        tmp_json = json_path.with_name(f"{json_path.name}.{os.getpid()}.tmp")
        try:
            np.savez(tmp_npz, **arrays)
            os.replace(tmp_npz, npz_path)
            tmp_json.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            os.replace(tmp_json, json_path)
        finally:
            tmp_npz.unlink(missing_ok=True)
            tmp_json.unlink(missing_ok=True)
        return npz_path, json_path

    @classmethod
    def load(cls, path_or_dir: Path | str) -> FPPFixedCodecsV4:
        p = Path(path_or_dir)
        od = p if p.is_dir() else p.parent
        npz_path = od / "fpp_fixed_codecs_v4.npz"
        json_path = od / "fpp_fixed_codecs_v4.json"
        meta = json.loads(json_path.read_text(encoding="utf-8"))
        with np.load(npz_path, allow_pickle=False) as z:
            pf_pca = codecs_v4.RidgePCAModel.from_npz(z, "pf_passive")
            grids: dict[str, GridSet] = {}
            for mod in FPP_FIXED_MODALITIES:
                grids[mod] = GridSet(
                    lo=np.asarray(z[f"grid__{mod}__lo"], dtype=np.float64),
                    hi=np.asarray(z[f"grid__{mod}__hi"], dtype=np.float64),
                    width=np.asarray(z[f"grid__{mod}__width"], dtype=np.float64),
                    n_bins=int(np.asarray(z[f"grid__{mod}__n_bins"]).reshape(())),
                )
        return cls(
            pf_passive_pca=pf_pca,
            grids=grids,
            n_train_shots=int(meta.get("n_train_shots", 0)),
            sxr_rms_floor_v=float(meta.get("sxr_rms_floor_v", SXR_RMS_FLOOR_V)),
        )


def fit_fpp_fixed_codecs_v4(
    train_shots: Sequence[int | str],
    *,
    val_shots: Sequence[int | str] = (),
    test_shots: Sequence[int | str] = (),
    v4_cache_dir: Path | str = timebase_v4.DEFAULT_V4_CACHE_DIR,
    cache_v1_dir: Path | str = timebase_v4.CACHE_V1_DEFAULT,
    zarr_root: Path | str = timebase_v4.TOKAMARK_ZARR_DEFAULT,
    level1_dir: Path | str = timebase_v4.LEVEL1_DEFAULT,
    level1_act_dir: Path | str | None = timebase_v4.LEVEL1_ACT_DEFAULT,
    level2_dir: Path | str = timebase_v4.LEVEL2_DEFAULT,
    max_shots: int = 800,
    stride_frames: int = 4,
    seed: int = 0,
) -> FPPFixedCodecsV4:
    """Fit FPP Ordered-256 grids & ``pf_passive`` Ridge-PCA strictly on ``train_shots`` (zero leakage)."""
    tr_sorted = sorted({int(s) for s in train_shots})
    forbidden = {int(s) for s in val_shots} | {int(s) for s in test_shots}
    if set(tr_sorted) & forbidden:
        raise ValueError("fit_fpp_fixed_codecs_v4: train_shots overlaps val/test!")

    if max_shots > 0 and len(tr_sorted) > max_shots:
        rng = np.random.default_rng(seed)
        selected = sorted(int(s) for s in rng.choice(tr_sorted, size=max_shots, replace=False))
    else:
        selected = tr_sorted

    stats_npz = Path(cache_v1_dir) / "stats.npz"
    all_stats = transform.load_stats(stats_npz) if stats_npz.is_file() else {}
    v4_cdir = Path(v4_cache_dir)
    step = max(1, int(stride_frames))

    sxr_samples: list[np.ndarray] = []
    hxr_samples: list[np.ndarray] = []
    div_samples: list[np.ndarray] = []
    pfp_samples: list[np.ndarray] = []
    used = 0

    for sh in selected:
        w_t0: float | None = None
        n_live: int | None = None
        cp = v4_cdir / f"{sh}.pt"
        if cp.is_file():
            try:
                entry = torch.load(cp, map_location="cpu", weights_only=False)
                w_t0 = float(entry["t0_s"])
                n_live = int(entry.get("n_live", entry["n_frames"]))
            except Exception:
                w_t0 = None
        if w_t0 is None or n_live is None:
            w_t0, n_live = codecs_v4._resolve_shot_window_t0_nlive(
                sh, cache_v1_dir=cache_v1_dir, level2_dir=level2_dir, all_stats=all_stats
            )
        if w_t0 is None or n_live is None or n_live <= 0:
            continue
        used += 1

        # Physical-Volt SXR level stats (4 col)
        sxr_row = np.full((n_live, 4), np.nan, dtype=np.float64)
        for off, mod in ((0, "sxr_upper"), (2, "sxr_lower")):
            loaded = load_sxr_physical_50khz_frames(
                sh, mod, w_t0, n_live,
                cache_v1_dir=cache_v1_dir, zarr_root=zarr_root, level2_dir=level2_dir, all_stats=all_stats,
            )
            if loaded is not None:
                _, st2 = factorize_sxr_frames_rms(*loaded)
                sxr_row[:, off : off + 2] = st2
        if np.isfinite(sxr_row).any():
            sxr_samples.append(sxr_row[::step])

        hxr = load_hxr_disruption_frames(sh, w_t0, n_live, level1_dir=level1_dir, level1_act_dir=level1_act_dir)
        if np.isfinite(hxr).any():
            hxr_samples.append(hxr[::step])

        div_ir = load_divertor_ir_frames(sh, w_t0, n_live, level1_dir=level1_dir, level1_act_dir=level1_act_dir)
        if np.isfinite(div_ir).any():
            div_samples.append(div_ir[::step])

        pfp = load_pf_passive_frames(sh, w_t0, n_live, level2_dir=level2_dir)
        if np.isfinite(pfp).any():
            pfp_samples.append(pfp[::step])

    pfp_cat = np.concatenate(pfp_samples, axis=0) if pfp_samples else np.zeros((0, PF_PASSIVE_N_CH), dtype=np.float64)
    pf_pca = codecs_v4.fit_ridge_pca(pfp_cat, PF_PASSIVE_N_COMP)
    pfp_pcs = pf_pca.project(pfp_cat) if pfp_cat.shape[0] > 0 else np.zeros((0, PF_PASSIVE_N_COMP), dtype=np.float64)

    sxr_cat = np.concatenate(sxr_samples, axis=0) if sxr_samples else np.zeros((0, 4), dtype=np.float64)
    hxr_cat = np.concatenate(hxr_samples, axis=0) if hxr_samples else np.zeros((0, HXR_DISRUPTION_N_TOK), dtype=np.float64)
    div_cat = np.concatenate(div_samples, axis=0) if div_samples else np.zeros((0, DIVERTOR_IR_N_TOK), dtype=np.float64)

    grids = {
        "sxr_level_stats": codecs_v4._fit_ordered256_grid(sxr_cat),
        "hxr_disruption": codecs_v4._fit_ordered256_grid(hxr_cat),
        "divertor_ir": codecs_v4._fit_ordered256_grid(div_cat),
        "pf_passive": codecs_v4._fit_ordered256_grid(pfp_pcs),
    }
    return FPPFixedCodecsV4(pf_passive_pca=pf_pca, grids=grids, n_train_shots=used)


# ---------------------------------------------------------------------------
# 4. FPP 76-Channel Actuators (152-D Packed; Strictly Masked on TokaMark/G5!)
# ---------------------------------------------------------------------------

AGA_ASINH_SCALE: float = 1.0e18  # electrons/s -> maps 0..3e22 smoothly into 0..11

FPP_EXTRA_ACTUATOR_GROUPS: tuple[tuple[str, str, str, int, str, tuple[str, ...]], ...] = (
    # --- 10 aga gas-puff fueling channels (indices 64..73) ---
    ("aga/inboard_lower", "level1", "aga/inboard_lower", 1, "asinh(e/s)", ("inboard_lower",)),
    ("aga/inboard_upper", "level1", "aga/inboard_upper", 1, "asinh(e/s)", ("inboard_upper",)),
    ("aga/inboard_total", "level1", "aga/inboard_total", 1, "asinh(e/s)", ("inboard_total",)),
    ("aga/outboard_total", "level1", "aga/outboard_total", 1, "asinh(e/s)", ("outboard_total",)),
    ("aga/group1", "level1", "aga/group1", 1, "asinh(e/s)", ("group1",)),
    ("aga/group2", "level1", "aga/group2", 1, "asinh(e/s)", ("group2",)),
    ("aga/group3", "level1", "aga/group3", 1, "asinh(e/s)", ("group3",)),
    ("aga/group4", "level1", "aga/group4", 1, "asinh(e/s)", ("group4",)),
    ("aga/group5", "level1", "aga/group5", 1, "asinh(e/s)", ("group5",)),
    ("aga/helios", "level1", "aga/helios", 1, "asinh(e/s)", ("helios",)),
    # --- 2 amc non-axisymmetric EFCC/RMP perturbation coils (indices 74..75) ---
    ("amc/error_field_02", "level1", "amc/error_field_02", 1, "kA*turn", ("error_field_02",)),
    ("amc/error_field_05", "level1", "amc/error_field_05", 1, "kA*turn", ("error_field_05",)),
)

ACTUATOR_GROUPS_V4_FPP: tuple[tuple[str, str, str, int, str, tuple[str, ...]], ...] = (
    *actuators_v4.ACTUATOR_GROUPS_V4,   # indices 0..63 (0..53 == v3)
    *FPP_EXTRA_ACTUATOR_GROUPS,         # indices 64..75 (+12 FPP ch)
)

D_ACT_V4_FPP: int = sum(g[3] for g in ACTUATOR_GROUPS_V4_FPP)        # 76
D_ACT_PACKED_V4_FPP: int = 2 * D_ACT_V4_FPP                          # 152
D_ACT_FPP_EXTRA: int = len(FPP_EXTRA_ACTUATOR_GROUPS)                # 12
ACTUATOR_NAMES_V4_FPP: tuple[str, ...] = tuple(g[0] for g in ACTUATOR_GROUPS_V4_FPP)
ACTUATOR_CHANNELS_V4_FPP: tuple[int, ...] = tuple(g[3] for g in ACTUATOR_GROUPS_V4_FPP)
ACTUATOR_FLAT_CHANNEL_NAMES_V4_FPP: tuple[str, ...] = tuple(
    f"{g[0]}:{ch}" for g in ACTUATOR_GROUPS_V4_FPP for ch in g[5]
)

# Strict TokaMark & Group 5 anti-leakage index maps:
# Indices 0..53 are 100% identical to v3/v4; indices 54..75 are ALWAYS zeroed on TokaMark G1-G4!
# Indices 64..73 (all 10 aga gas fueling channels) are additionally listed in GROUP5_GAS_LEAK_INDICES_FPP!
TOKAMARK_ACTUATOR_INDICES_FPP = actuators_v4.TOKAMARK_ACTUATOR_INDICES
GROUP5_VALVE_INDICES_FPP = actuators_v4.GROUP5_VALVE_INDICES
GROUP5_GAS_LEAK_INDICES_FPP: tuple[int, ...] = tuple(
    sorted(set(dynamics_v4.GROUP5_GAS_LEAK_INDICES) | set(range(64, 74)))
)


def mask_actuators_to_indices_v4_fpp(
    act_packed: torch.Tensor,
    allowed_indices: Sequence[int],
) -> torch.Tensor:
    """Zero out standardized values AND validity flags for channels not in ``allowed_indices`` on ``(..., 152)``."""
    if act_packed.shape[-1] != D_ACT_PACKED_V4_FPP:
        raise ValueError(
            f"Expected packed FPP actuator dim {D_ACT_PACKED_V4_FPP}, got {tuple(act_packed.shape)}"
        )
    keep = torch.zeros(D_ACT_V4_FPP, dtype=torch.bool, device=act_packed.device)
    if allowed_indices:
        idx = torch.as_tensor(list(allowed_indices), dtype=torch.long, device=act_packed.device)
        if bool((idx < 0).any()) or bool((idx >= D_ACT_V4_FPP).any()):
            raise ValueError(f"allowed_indices out of bounds [0, {D_ACT_V4_FPP}): {list(allowed_indices)}")
        keep[idx] = True
    mask_packed = torch.cat([keep, keep], dim=0).to(dtype=act_packed.dtype)
    return act_packed * mask_packed


def load_fpp_extra_actuators_for_shot(
    shot_id: int | str,
    window_t0: float,
    n_live: int,
    *,
    level1_dir: Path | str = timebase_v4.LEVEL1_DEFAULT,
    level1_act_dir: Path | str | None = timebase_v4.LEVEL1_ACT_DEFAULT,
    dt_frame: float = timebase_v4.DT_FRAME_S,
) -> tuple[np.ndarray, np.ndarray]:
    """Load the 12 new FPP actuator channels (10 ``aga`` + 2 ``amc``) on 5 ms grid.

    Returns ``(values (F, 12) float64, valid (F, 12) bool)`` with ``aga`` already ``asinh``-compressed.
    """
    shot = int(shot_id)
    n_l = int(n_live)
    vals = np.full((n_l, D_ACT_FPP_EXTRA), np.nan, dtype=np.float64)
    valid = np.zeros((n_l, D_ACT_FPP_EXTRA), dtype=bool)
    if n_l <= 0:
        return vals, valid

    aga = _open_l1_group(shot, "aga", level1_dir=level1_dir, level1_act_dir=level1_act_dir)
    amc = _open_l1_group(shot, "amc", level1_dir=level1_dir, level1_act_dir=level1_act_dir)

    for j, (name, _, _, _, _, _) in enumerate(FPP_EXTRA_ACTUATOR_GROUPS):
        grp_name, var = name.split("/", 1)
        grp = aga if grp_name == "aga" else amc
        if grp is None or var not in grp:
            continue
        t_arr = actuators_v4._resolve_time_array_for_var(grp, var, ("time", "timesec"))
        v_arr = actuators_v4._read_array_f64(grp, var)
        b = _bin_1d_mean(t_arr, v_arr, window_t0, n_l, dt_frame=dt_frame)
        fin = np.isfinite(b)
        if not fin.any():
            continue
        if grp_name == "aga":
            b_x = np.full_like(b, np.nan)
            b_x[fin] = np.arcsinh(np.clip(b[fin], -1.0e24, 1.0e24) / AGA_ASINH_SCALE)
            vals[:, j] = b_x
        else:
            vals[:, j] = np.where(fin, np.clip(b, -500.0, 500.0), np.nan)
        valid[:, j] = fin

    return vals, valid


@dataclass(frozen=True)
class ActuatorStatsV4FPP:
    """Global train-split standardization parameters for 76-ch FPP Actuators (152-D packed)."""

    names: tuple[str, ...]
    channels: tuple[int, ...]
    channel_names: tuple[str, ...]
    mu: np.ndarray              # (76,) float64
    sd: np.ndarray              # (76,) float64
    n_train_shots: int
    n_valid_frames: np.ndarray  # (76,) int64
    dt_frame: float = timebase_v4.DT_FRAME_S

    def __post_init__(self) -> None:
        if self.mu.shape != (D_ACT_V4_FPP,) or self.sd.shape != (D_ACT_V4_FPP,):
            raise ValueError(f"Expected mu/sd shape ({D_ACT_V4_FPP},), got {self.mu.shape} / {self.sd.shape}")

    @property
    def dim(self) -> int:
        return D_ACT_V4_FPP

    def to_dict(self) -> dict[str, Any]:
        return {
            "names": list(self.names),
            "channels": [int(c) for c in self.channels],
            "channel_names": list(self.channel_names),
            "mu": [float(v) for v in self.mu],
            "sd": [float(v) for v in self.sd],
            "n_train_shots": int(self.n_train_shots),
            "n_valid_frames": [int(v) for v in self.n_valid_frames],
            "dt_frame": float(self.dt_frame),
            "aga_asinh_scale": float(AGA_ASINH_SCALE),
        }

    @classmethod
    def from_dict(cls, doc: Mapping[str, Any]) -> ActuatorStatsV4FPP:
        return cls(
            names=tuple(str(n) for n in doc["names"]),
            channels=tuple(int(c) for c in doc["channels"]),
            channel_names=tuple(str(c) for c in doc["channel_names"]),
            mu=np.asarray(doc["mu"], dtype=np.float64),
            sd=np.asarray(doc["sd"], dtype=np.float64),
            n_train_shots=int(doc["n_train_shots"]),
            n_valid_frames=np.asarray(doc["n_valid_frames"], dtype=np.int64),
            dt_frame=float(doc.get("dt_frame", timebase_v4.DT_FRAME_S)),
        )

    def to_manifest_dict(self) -> dict[str, Any]:
        d = self.dim
        return {
            "names": list(self.names) + ["validity"],
            "channels": [int(c) for c in self.channels] + [d],
            "mu_phys": [float(v) for v in self.mu] + [0.0] * d,
            "sd_phys": [float(v) for v in self.sd] + [1.0] * d,
            "compress": [
                "log10_floor_1e15"
                if n == "gas_injection/pressure"
                else ("asinh_1e18" if n.startswith("aga/") else "none")
                for n in self.names
            ]
            + ["none"],
            "channel_names": list(self.channel_names) + [f"valid:{c}" for c in self.channel_names],
            "total_dim": 2 * d,
            "dt_frame": float(self.dt_frame),
            "tokamark_actuator_indices": {k: list(v) for k, v in TOKAMARK_ACTUATOR_INDICES_FPP.items()},
            "group5_valve_indices": list(GROUP5_VALVE_INDICES_FPP),
            "group5_gas_leak_indices": list(GROUP5_GAS_LEAK_INDICES_FPP),
        }

    def save(self, out_dir: Path | str, *, stem: str = "actuator_stats_v4_fpp") -> tuple[Path, Path]:
        od = Path(out_dir)
        od.mkdir(parents=True, exist_ok=True)
        npz_path = od / f"{stem}.npz"
        json_path = od / f"{stem}.json"
        tmp_npz = npz_path.with_name(f"{npz_path.name}.{os.getpid()}.tmp.npz")
        tmp_json = json_path.with_name(f"{json_path.name}.{os.getpid()}.tmp")
        try:
            np.savez(
                tmp_npz,
                mu=self.mu,
                sd=self.sd,
                n_valid_frames=self.n_valid_frames,
                n_train_shots=np.asarray([self.n_train_shots], dtype=np.int64),
                dt_frame=np.asarray([self.dt_frame], dtype=np.float64),
            )
            os.replace(tmp_npz, npz_path)
            tmp_json.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
            os.replace(tmp_json, json_path)
        finally:
            tmp_npz.unlink(missing_ok=True)
            tmp_json.unlink(missing_ok=True)
        return npz_path, json_path

    @classmethod
    def load(cls, path_or_dir: Path | str, *, stem: str = "actuator_stats_v4_fpp") -> ActuatorStatsV4FPP:
        p = Path(path_or_dir)
        json_path = (p / f"{stem}.json") if p.is_dir() else (p.with_suffix(".json") if p.suffix == ".npz" else p)
        return cls.from_dict(json.loads(json_path.read_text(encoding="utf-8")))


def fit_actuator_stats_v4_fpp_delta(
    base_v4_stats: actuators_v4.ActuatorStatsV4,
    train_shots: Sequence[int | str],
    *,
    val_shots: Sequence[int | str] = (),
    test_shots: Sequence[int | str] = (),
    v4_cache_dir: Path | str = timebase_v4.DEFAULT_V4_CACHE_DIR,
    level1_dir: Path | str = timebase_v4.LEVEL1_DEFAULT,
    level1_act_dir: Path | str | None = timebase_v4.LEVEL1_ACT_DEFAULT,
    level2_dir: Path | str = timebase_v4.LEVEL2_DEFAULT,
    max_shots: int = 1200,
    seed: int = 0,
) -> ActuatorStatsV4FPP:
    """Keep exact frozen 0..63 ``base_v4_stats`` and fit ONLY the 12 new FPP channels on ``train_shots``."""
    tr_sorted = sorted({int(s) for s in train_shots})
    forbidden = {int(s) for s in val_shots} | {int(s) for s in test_shots}
    if set(tr_sorted) & forbidden:
        raise ValueError("fit_actuator_stats_v4_fpp_delta: train_shots overlaps val/test!")

    if max_shots > 0 and len(tr_sorted) > max_shots:
        rng = np.random.default_rng(seed)
        selected = sorted(int(s) for s in rng.choice(tr_sorted, size=max_shots, replace=False))
    else:
        selected = tr_sorted

    sums = np.zeros(D_ACT_FPP_EXTRA, dtype=np.float64)
    sq_sums = np.zeros(D_ACT_FPP_EXTRA, dtype=np.float64)
    cnts = np.zeros(D_ACT_FPP_EXTRA, dtype=np.int64)
    v4_cdir = Path(v4_cache_dir)

    for sh in selected:
        cp = v4_cdir / f"{sh}.pt"
        if cp.is_file():
            try:
                entry = torch.load(cp, map_location="cpu", weights_only=False)
                w_t0 = float(entry["t0_s"])
                n_live = int(entry.get("n_live", entry["n_frames"]))
            except Exception:
                continue
        else:
            w_t0, n_live = codecs_v4._resolve_shot_window_t0_nlive(
                sh, cache_v1_dir=timebase_v4.CACHE_V1_DEFAULT, level2_dir=level2_dir, all_stats=None
            )
            if w_t0 is None or n_live is None:
                continue
        vals, valid = load_fpp_extra_actuators_for_shot(
            sh, w_t0, n_live, level1_dir=level1_dir, level1_act_dir=level1_act_dir
        )
        for j in range(D_ACT_FPP_EXTRA):
            m = valid[:, j] & np.isfinite(vals[:, j])
            if m.any():
                vj = vals[m, j]
                sums[j] += float(vj.sum())
                sq_sums[j] += float((vj * vj).sum())
                cnts[j] += int(vj.size)

    extra_mu = np.divide(sums, cnts, out=np.zeros(D_ACT_FPP_EXTRA), where=cnts > 0)
    extra_var = np.divide(sq_sums, cnts, out=np.ones(D_ACT_FPP_EXTRA), where=cnts > 0) - extra_mu * extra_mu
    extra_sd = np.sqrt(np.maximum(extra_var, 0.0))
    extra_sd = np.where((cnts > 0) & (extra_sd > 1e-6), extra_sd, 1.0)

    mu_full = np.concatenate([base_v4_stats.mu.astype(np.float64), extra_mu], axis=0)
    sd_full = np.concatenate([base_v4_stats.sd.astype(np.float64), extra_sd], axis=0)
    nv_full = np.concatenate([base_v4_stats.n_valid_frames.astype(np.int64), cnts], axis=0)
    return ActuatorStatsV4FPP(
        names=ACTUATOR_NAMES_V4_FPP,
        channels=ACTUATOR_CHANNELS_V4_FPP,
        channel_names=ACTUATOR_FLAT_CHANNEL_NAMES_V4_FPP,
        mu=mu_full,
        sd=sd_full,
        n_train_shots=int(base_v4_stats.n_train_shots),
        n_valid_frames=nv_full,
        dt_frame=float(base_v4_stats.dt_frame),
    )


def extend_shot_actuators_v4_to_fpp(
    act_v4_128: torch.Tensor,
    shot_id: int | str,
    window_t0: float,
    n_live: int,
    stats_fpp: ActuatorStatsV4FPP,
    *,
    level1_dir: Path | str = timebase_v4.LEVEL1_DEFAULT,
    level1_act_dir: Path | str | None = timebase_v4.LEVEL1_ACT_DEFAULT,
    dt_frame: float = timebase_v4.DT_FRAME_S,
    clip_z: float = 10.0,
) -> torch.Tensor:
    """Delta-extend cached ``(F_pad, 128)`` v4 actuators -> ``(F_pad, 152)`` float16 FPP actuators.

    Preserves channels ``0..63`` values AND validity bit-for-bit from ``act_v4_128``!
    """
    a_v4 = act_v4_128.detach().cpu().to(torch.float32)
    if a_v4.ndim != 2 or a_v4.shape[1] != actuators_v4.D_ACT_PACKED_V4:
        raise ValueError(f"Expected (F, 128) v4 actuators, got {tuple(a_v4.shape)}")
    f_pad = int(a_v4.shape[0])
    n_l = min(int(n_live), f_pad)

    base_vals = a_v4[:, : actuators_v4.D_ACT_V4]
    base_mask = a_v4[:, actuators_v4.D_ACT_V4 :]

    extra_vals_pad = torch.zeros((f_pad, D_ACT_FPP_EXTRA), dtype=torch.float32)
    extra_mask_pad = torch.zeros((f_pad, D_ACT_FPP_EXTRA), dtype=torch.float32)
    if n_l > 0:
        raw_e, valid_e = load_fpp_extra_actuators_for_shot(
            shot_id, window_t0, n_l, level1_dir=level1_dir, level1_act_dir=level1_act_dir, dt_frame=dt_frame
        )
        mu_e = stats_fpp.mu[actuators_v4.D_ACT_V4 :][None, :]
        sd_e = np.maximum(stats_fpp.sd[actuators_v4.D_ACT_V4 :][None, :], 1e-6)
        z_e = np.where(valid_e, (raw_e - mu_e) / sd_e, 0.0)
        z_e = np.clip(z_e, -float(clip_z), float(clip_z))
        extra_vals_pad[:n_l] = torch.from_numpy(z_e.astype(np.float32))
        extra_mask_pad[:n_l] = torch.from_numpy(valid_e.astype(np.float32))

    vals_76 = torch.cat([base_vals, extra_vals_pad], dim=1)
    mask_76 = torch.cat([base_mask, extra_mask_pad], dim=1)
    return torch.cat([vals_76, mask_76], dim=1).to(torch.float16)


# ---------------------------------------------------------------------------
# 5. Drop-in IGNITEv4Config Constructor for v4_fpp_1b (Zero Core Edits!)
# ---------------------------------------------------------------------------


def build_fpp_v4_config(preset: str = "v4_1b", **overrides: Any) -> dynamics_v4.IGNITEv4Config:
    """Build an ``IGNITEv4Config`` configured for all 23 FPP modalities (634 tok/f) and 152-D actuators."""
    kw: dict[str, Any] = {
        "modalities": CANONICAL_MODALITIES_V4_FPP,
        "actuator_dim": D_ACT_PACKED_V4_FPP,
    }
    kw.update(overrides)
    if preset == "custom":
        return dynamics_v4.IGNITEv4Config(**kw)
    return dynamics_v4.IGNITEv4Config.from_preset(preset, **kw)
