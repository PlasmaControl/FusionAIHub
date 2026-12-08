#!/usr/bin/env python3
"""SimulatorBench v2 — Kinetic Profiles, Disruption Invariants, 2D Tomography,
1.5D Core Transport (TORAX), and 3D Ray-Tracing / Integrated Analysis Gates.

CPU-ONLY evaluation harness for IGNITE FAIR-MAST rollouts. Strictly enforces
``CUDA_VISIBLE_DEVICES=""`` and ``JAX_PLATFORMS="cpu"`` before importing any
accelerator-capable framework.

Supported inputs (``--input``):
  1. A hero/rollout ``.pt`` bundle (e.g. ``/tmp/raw_final_3k_bundle.pt``) with
     compact 1D summary traces OR enriched multi-channel decoded arrays
     (``dec["slow"]``, ``dec["v4_tier1"]``, ``dec["fastts"]`` from
     ``v4_eval_rollout.decode_v4_seed_to_physical``).
  2. A ``v4_eval_rollout`` output directory (automatically locates a rollout
     ``.pt`` bundle inside the directory, or inspects ``scorecard.json``).

All physical units, coordinate conventions, and chord geometries are verified
against FAIR-MAST Level 2 zarr archives (``/models/level2/<shot>.zarr``):
  - Thomson scattering: ``t_e`` [eV], ``n_e`` [m^-3], ``major_radius`` [m],
    horizontal laser at ``Z = 0.015 m``.
  - Charge exchange (CXRS): ``t_i`` [eV], ``v_i`` [m/s], ``major_radius`` [m],
    filtered for raw sentinel/overflow values.
  - Equilibrium (EFIT): ``psi`` shape ``(z, R, time)`` in [Wb/rad], ``ip`` [A],
    ``bvac_val`` [T] at ``bvac_r`` [m], ``plasma_energy`` (W_MHD) [J],
    ``volume`` / ``volume_psi`` [m^3], ``lcfs_{r,z}`` [m].
  - Bolometer (ABM): 32 channels, ``channel_type == 0`` (16 poloidal fan
    chords), per-shot ``validity == 1``, exact 3D endpoints
    ``(first_point_{r,z,phi}, second_point_{r,z,phi})`` in [m, rad],
    ``power`` [W/m^2], ``power_radiated_total`` [W].
  - Soft X-rays (XSX): ``horizontal_cam_upper`` / ``horizontal_cam_lower``
    (18 channels each; 16 live chords ch 2..17 with exact ``origin_{r,z}``,
    ``endpoint_{r,z}``, ``phi`` [deg]; ch 1 & 18 are unwired (0,0) sentinels),
    signal in [V].
  - Wall: ``wall/limiter_{r,z}`` (37-vertex MAST vessel/limiter polygon [m]).

Decoded-rollout input contract (``entry["dec"]`` from ``decode_v4_seed_to_physical``):
  - ``dec["slow"]["truth"|"rollout"][sig]`` is channel-first ``(*values_shape, T)``
    with ``T = n_frames * samples_per_frame`` (``fixed_codecs.decode_to_signals``);
    Thomson is ``(120, n_f)``. Frames are averaged with ``slow_signal_to_frames``.
  - ``interferometer-n_e_line`` is LINE-INTEGRATED [m^-2]. Gate 2 divides it by the
    L2 chord length ``n_e_line / summary.line_average_n_e`` (measured 2026-12-07:
    5.2 m on 28308, 5.4 m on 29807) before forming a Greenwald fraction.
  - ``v4_tier1.bolometer.*_power`` is ``(F, 32)``, ``v4_tier1.cxrs.rollout_ti`` is
    ``(F, 161)``, ``fastts.sxr_{upper,lower}.rollout`` is ``(F, 18, n_t)``.
  A shape that does not match the L2 channel count raises ``ValueError``.

What each gate does and does not establish (review of 2026-12-07, shots 28308/29807):
  - Gate 1: GP profile fits of L2 Thomson are sound (W_th/W_MHD = 0.73 / 0.46). In
    0D-trace mode the rollout W_th and tau_E are recomputed from the core T_e/n_e/T_i
    traces with L2 volume and L2 heating power, so they are not independent of the
    trace errors (``derived_from_core_traces``). The pedestal indicator compares the
    edge |dT_e/drho| with the core one; the earlier a/L comparison was true for any
    profile falling to the edge (no-pedestal parabola: a/L 1.19 core vs 7.72 edge).
  - Gate 2: with I_p, a and P_NBI taken from L2 for both GT and rollout, f_GW and
    f_rad errors are rescaled density / P_rad errors (``adds_information_beyond_*``).
    A Greenwald-limit comparison (max, rate above 1) is only reported for a
    line-averaged density; Thomson core n_e gave f_GW max 0.71 / 1.13 against
    DisruptionPy's line-averaged 0.49 / 0.64.
  - Gate 3: the GT bolometer inversion reproduces the L2 total P_rad to 13-35% with
    13 chords from one poloidal fan, so its 2D shape is regularizer-dominated. SXR is
    inverted in uncalibrated volts and is relative only.
  - Gate 4: TORAX runs in the I_p flattop with uncalibrated Bohm-gyroBohm transport.
    Before the 2026-12-07 fix it started in ramp-up (51 ms) and gave T_e0 1875 eV vs
    793 eV measured and W_th/W_MHD = 1.93. A head-to-head IGNITE-vs-TORAX number is
    only reported when TORAX passes the sanity checks (``baseline_valid``).
  - Gate 5: raysect wall-hit chord check and an InDiCA LOS smoke test. CHERAB plasma
    emission models are not run, and neither check evaluates the rollout.
"""
from __future__ import annotations

import os

# Enforce strict CPU-only execution BEFORE importing torch / jax / torax.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["JAX_PLATFORM_NAME"] = "cpu"

import argparse
import contextlib
import importlib
import importlib.metadata
import io
import json
import logging
import math
import shutil
import time
import warnings
from pathlib import Path
from typing import Any, Mapping, Sequence

import contourpy
import numpy as np
import scipy.interpolate
import scipy.sparse as sparse
import torch
import zarr
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

E_CHARGE = 1.602176634e-19  # J / eV
MU_0 = 4.0e-7 * math.pi  # H / m
MAST_THOMSON_Z_M = 0.015  # MAST midplane Thomson laser elevation [m]
MAST_CENTER_COLUMN_RMIN_M = 0.19  # MAST center column radius [m]

DEFAULT_LEVEL2_DIR = Path("/models/level2")
DEFAULT_CACHE_DIR = Path("/models/intermediate/mast/v4_fpp_5ms/cache")

# Hero-bundle "Thomson Core" trace: 90th percentile over Thomson channels 35..84 per frame
# (scripts/mast/screen_and_render_hero_shots.py:539). Reused so 2D-derived traces match.
THOMSON_CORE_CHANNELS = slice(35, 85)
THOMSON_CORE_PERCENTILE = 90.0
# Nearest-sample tolerances when matching a frame time to a diagnostic sample [s].
THOMSON_TIME_TOL_S = 0.010
CXRS_TIME_TOL_S = 0.030
# Heating power below which f_rad and tau_E are not formed (ramp/termination phases) [W].
P_IN_MIN_W = 2.0e5
# I_p flattop = |I_p| >= this fraction of the pre-termination peak (excludes the CQ spike).
FLATTOP_IP_FRACTION = 0.85
# Edge-to-core |dT_e/drho| ratio above which a profile is called pedestal-like. Measured
# 2026-12-07 on GP fits of noisy synthetic profiles (3 noise seeds each): parabola
# T0 (1 - rho^2) 2.15-2.36, (1 - rho^2)^1.5 1.1-1.2, (1 - rho^2)^2 0.6-0.74, tanh pedestals
# (width 0.03-0.04) 10.8-29.5 (tests/test_simbench_v2_profiles_tomo.py).
PEDESTAL_GRADIENT_RATIO_MIN = 3.0
# MFR frame counted as trustworthy when both hold.
TOMO_MAX_REL_RESIDUAL = 0.10
TOMO_MAX_NEGATIVE_FRAC = 0.10
# TORAX baseline sanity: thermal energy may not exceed W_MHD (which includes fast ions)
# by more than EFIT's uncertainty, and core T_e must be within a factor 2 of measured.
TORAX_MAX_W_TH_OVER_W_MHD = 1.10
TORAX_MAX_TE0_FACTOR = 2.0
# L2 groups the gates read. Absent in a random sample of 200 cached shots (2026-12-07):
# charge_exchange 124, bolometer 40, interferometer 24, thomson_scattering 15, equilibrium 4.
L2_GROUPS_CHECKED = (
    "equilibrium", "thomson_scattering", "charge_exchange", "bolometer",
    "soft_x_rays", "summary", "interferometer", "wall",
)


# ---------------------------------------------------------------------------
# Basic numerical & metric helpers
# ---------------------------------------------------------------------------


def _safe_float(x: Any) -> float | None:
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except Exception:
        return None


def _pearson(a: np.ndarray, b: np.ndarray) -> float | None:
    aa = np.asarray(a, dtype=np.float64).ravel()
    bb = np.asarray(b, dtype=np.float64).ravel()
    m = np.isfinite(aa) & np.isfinite(bb)
    if int(m.sum()) < 4:
        return None
    aa, bb = aa[m], bb[m]
    aa = aa - aa.mean()
    bb = bb - bb.mean()
    den = float(np.sqrt(np.sum(aa * aa) * np.sum(bb * bb)))
    return float(np.sum(aa * bb) / den) if den > 1e-12 else 0.0


def _nrmse(pred: np.ndarray, gt: np.ndarray) -> float | None:
    p = np.asarray(pred, dtype=np.float64).ravel()
    g = np.asarray(gt, dtype=np.float64).ravel()
    m = np.isfinite(p) & np.isfinite(g)
    if int(m.sum()) < 4:
        return None
    p, g = p[m], g[m]
    std = float(np.std(g))
    rmse = float(np.sqrt(np.mean((p - g) ** 2)))
    return float(rmse / max(std, 1e-6))


def _mae(pred: np.ndarray, gt: np.ndarray) -> float | None:
    p = np.asarray(pred, dtype=np.float64).ravel()
    g = np.asarray(gt, dtype=np.float64).ravel()
    m = np.isfinite(p) & np.isfinite(g)
    if int(m.sum()) < 1:
        return None
    return float(np.mean(np.abs(p[m] - g[m])))


def _safe_nanmean_axis1(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    fin = np.isfinite(a)
    cnt = fin.sum(axis=1)
    tot = np.where(fin, a, 0.0).sum(axis=1)
    out = np.full(a.shape[0], np.nan, dtype=np.float64)
    ok = cnt > 0
    out[ok] = tot[ok] / cnt[ok]
    return out


def _interp_1d_safe(t_src: np.ndarray, y_src: np.ndarray, t_dst: np.ndarray) -> np.ndarray:
    ts = np.asarray(t_src, dtype=np.float64).ravel()
    ys = np.asarray(y_src, dtype=np.float64).ravel()
    td = np.asarray(t_dst, dtype=np.float64).ravel()
    m = np.isfinite(ts) & np.isfinite(ys)
    if int(m.sum()) < 2:
        return np.full(td.shape, np.nan, dtype=np.float64)
    ts, ys = ts[m], ys[m]
    order = np.argsort(ts)
    ts, ys = ts[order], ys[order]
    out = np.interp(td, ts, ys)
    out[(td < ts[0]) | (td > ts[-1])] = np.nan
    return out


def _l2_on(root: zarr.Group, path: str, t_dst: np.ndarray, *, time_path: str | None = None) -> np.ndarray:
    """L2 1D signal ``path`` interpolated onto ``t_dst``; all-NaN when the array or its
    timebase is absent (a present group can still lack single arrays, e.g. 4 of 12
    sampled shots lacked summary/power_radiated or summary/power_nbi, 2026-12-07)."""
    tp = time_path or (path.rsplit("/", 1)[0] + "/time")
    try:
        y = root[path][:]
        t = root[tp][:]
    except KeyError:
        return np.full(np.shape(t_dst), np.nan, dtype=np.float64)
    if np.shape(y) != np.shape(t):
        return np.full(np.shape(t_dst), np.nan, dtype=np.float64)
    return _interp_1d_safe(t, y, t_dst)


def _nanstat(fn: str, arr: Any) -> float | None:
    """``np.nan{max,min,mean,median}`` over finite entries; ``None`` when none (no warning)."""
    a = np.asarray(arr, dtype=np.float64).ravel()
    a = a[np.isfinite(a)]
    if a.size == 0:
        return None
    return _safe_float({"max": np.max, "min": np.min, "mean": np.mean, "median": np.median}[fn](a))


def _frac_true(cond: np.ndarray, valid: np.ndarray) -> float | None:
    """Fraction of ``valid`` entries where ``cond`` holds; ``None`` when nothing is valid."""
    v = np.asarray(valid, dtype=bool)
    if not v.any():
        return None
    return float(np.mean(np.asarray(cond, dtype=bool)[v]))


def _safe_nanmean_last(arr: np.ndarray) -> np.ndarray:
    """Mean over the last axis ignoring NaN; all-NaN rows give NaN without a warning."""
    a = np.asarray(arr, dtype=np.float64)
    lead = a.shape[:-1]
    return _safe_nanmean_axis1(a.reshape(-1, a.shape[-1])).reshape(lead)


def slow_signal_to_frames(
    arr: Any,
    n_frames: int,
    *,
    n_channels: int | None = None,
    frame_idx: Any = None,
    name: str = "",
) -> np.ndarray:
    """Convert a decoded slow signal to per-frame ``(n_frames, n_channels)``.

    The decoder (``fixed_codecs.decode_to_signals``) returns ``(*values_shape, T)``,
    channel-first with time last and ``T = n_frames_decoded * samples_per_frame``.
    Samples are grouped by ``frame_idx`` (``dec["slow"]["frame_idx"][sig]``) when it
    matches ``T``, else by equal blocks, which requires ``T`` divisible by the
    decoded frame count. Raises ``ValueError`` instead of guessing a layout.
    """
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim == 1:
        a = a[None, :]
    a = a.reshape(-1, a.shape[-1])
    n_ch, n_t = a.shape
    if n_channels is not None and n_ch != int(n_channels):
        raise ValueError(
            f"{name}: expected decoder layout (*values_shape, T) with {n_channels} channels "
            f"first; got shape {np.shape(arr)}"
        )
    fi = None if frame_idx is None else np.asarray(frame_idx, dtype=np.int64).ravel()
    if fi is not None and fi.size == n_t:
        out = np.full((n_frames, n_ch), np.nan, dtype=np.float64)
        for f in range(n_frames):
            cols = fi == f
            if cols.any():
                out[f] = _safe_nanmean_axis1(a[:, cols])
        return out
    if n_t < n_frames:
        raise ValueError(f"{name}: {n_t} time samples < {n_frames} frames (shape {np.shape(arr)})")
    # Equal blocks: the decoder repeats each frame index samples_per_frame times.
    spf = n_t // n_frames
    if n_t % n_frames != 0:
        raise ValueError(
            f"{name}: {n_t} samples not divisible into {n_frames} frames and no matching "
            f"frame_idx (shape {np.shape(arr)})"
        )
    return _safe_nanmean_last(a.reshape(n_ch, n_frames, spf)).T


def thomson_core_trace(arr_fc: np.ndarray) -> np.ndarray:
    """Per-frame Thomson "core" value as in the hero bundle: p90 over channels 35..84."""
    a = np.asarray(arr_fc, dtype=np.float64)[:, THOMSON_CORE_CHANNELS]
    out = np.full(a.shape[0], np.nan, dtype=np.float64)
    for f in range(a.shape[0]):
        row = a[f][np.isfinite(a[f])]
        if row.size:
            out[f] = float(np.percentile(row, THOMSON_CORE_PERCENTILE))
    return out


# ---------------------------------------------------------------------------
# Package & environment audit
# ---------------------------------------------------------------------------


def _import_disruption_py() -> tuple[Any, Any, Any, Any, Any]:
    """Import native DisruptionPy MAST classes, filtering pandas 3.x Pandas4Warning from upstream math.py."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r".*chained_assignment.*")
        from disruption_py.core.physics_method.params import PhysicsMethodParams
        from disruption_py.inout.xr import XarrayConnection
        from disruption_py.machine.mast.physics import MastPhysicsMethods
        from disruption_py.machine.tokamak import Tokamak
        from disruption_py.settings.log_settings import LogSettings
    return PhysicsMethodParams, XarrayConnection, MastPhysicsMethods, Tokamak, LogSettings


def _import_tomotok() -> tuple[Any, Any, Any, Any]:
    """Import Tomotok core symbols, filtering upstream scipy.ndimage.filters & SyntaxWarning."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=SyntaxWarning)
        warnings.filterwarnings("ignore", category=DeprecationWarning, message=r".*scipy\.ndimage\.filters.*")
        from tomotok.core.derivative import compute_iso_dmats
        from tomotok.core.geometry.generators import sparse_line
        from tomotok.core.geometry.grids import RegularGrid
        from tomotok.core.inversions.mfr import Mfr
    return compute_iso_dmats, sparse_line, RegularGrid, Mfr


def _import_torax() -> Any:
    """Import TORAX 2.0, filtering upstream jaxopt maintenance DeprecationWarning."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=DeprecationWarning, message=r".*JAXopt is no longer maintained.*")
        import torax
    return torax


def probe_install_matrix() -> dict[str, dict[str, Any]]:
    """Probe exact runtime installability & versions of all SimulatorBench v2 solvers."""
    matrix: dict[str, dict[str, Any]] = {}

    def _ver(dist: str) -> str | None:
        try:
            return importlib.metadata.version(dist)
        except importlib.metadata.PackageNotFoundError:
            return None

    # 1. profiletools (MIT PSFC vs unrelated PyPI)
    matrix["profiletools"] = {
        "status": "blocked_legacy_py2_scipy",
        "version": None,
        "notes": (
            "PyPI 'profiletools==0.2.0' is an unrelated CPU timing profiler. "
            "MIT PSFC github.com/markchil/profiletools lacks setup.py/pyproject.toml "
            "and relies on removed scipy.{sqrt,isinf,isnan,atleast_2d} aliases."
        ),
    }

    # 2. gptools + scikit-learn non-stationary GP fallback
    gp_v = _ver("gptools")
    sk_v = _ver("scikit-learn")
    matrix["gptools"] = {
        "status": "installed_runtime_blocked_py312_fallback_active",
        "version": gp_v,
        "fallback": f"scikit-learn=={sk_v} (non-stationary Chilenski Gibbs-warped Matern GP)",
        "notes": (
            "gptools==0.2.3 builds on aarch64, but fails at runtime on Python 3.12 / SciPy 1.18 "
            "(inspect.getargspec removed in Py3.11; >70 removed scipy.{sqrt,zeros,ones,sum,misc} calls)."
        ),
    }

    # 3. disruption-py
    dp_v = _ver("disruption-py")
    dp_ok = False
    try:
        _import_disruption_py()
        dp_ok = True
    except Exception:
        dp_ok = False
    matrix["disruption_py"] = {
        "status": "installed_and_verified" if dp_ok else "not_installed",
        "version": dp_v,
        "notes": (
            "Native Tokamak.MAST physics module (MastPhysicsMethods, XarrayConnection) verified "
            "live against FAIR-MAST Level 2 zarr archives on NumPy 2.x."
            if dp_ok else "Not importable."
        ),
    }

    # 4. tomotok
    tt_v = _ver("tomotok")
    tt_ok = False
    try:
        _import_tomotok()
        tt_ok = True
    except Exception:
        tt_ok = False
    matrix["tomotok"] = {
        "status": "installed_and_verified" if tt_ok else "not_installed",
        "version": tt_v,
        "notes": "MFR + RegularGrid + sparse_line verified live on real FAIR-MAST L2 bolometer & SXR chords.",
    }

    # 5. torax
    tx_v = _ver("torax")
    jx_v = _ver("jax")
    tx_ok = False
    try:
        _import_torax()
        tx_ok = True
    except Exception:
        tx_ok = False
    matrix["torax"] = {
        "status": "installed_and_verified" if tx_ok else "not_installed",
        "version": tx_v,
        "jax_version": jx_v,
        "notes": "JAX CPU-only 1.5D transport verified live with COCOS-11 MAST EFIT EQDSK.",
    }

    # 6. cherab + raysect
    ch_v = _ver("cherab")
    rs_v = _ver("raysect")
    ch_ok = False
    try:
        import cherab  # noqa: F401
        import raysect  # noqa: F401
        ch_ok = True
    except Exception:
        ch_ok = False
    matrix["cherab_raysect"] = {
        "status": "installed_and_verified_partial_external_data" if ch_ok else "not_installed",
        "version": f"cherab=={ch_v}, raysect=={rs_v}",
        "notes": (
            "Built from source on aarch64. Gate 5 uses raysect only (wall-hit distances of the bolometer "
            "chords on a revolved limiter mesh); no CHERAB plasma emission model runs. Visible-camera "
            "synthesis needs external MAST CAD (.rsm/.stl) and OPEN-ADAS (adf11/adf15) atomic data."
        ),
    }

    # 7. calcam
    cc_v = _ver("calcam")
    cc_ok = False
    try:
        import calcam  # noqa: F401
        cc_ok = True
    except Exception:
        cc_ok = False
    matrix["calcam"] = {
        "status": "installed_needs_mast_ccc_cad" if cc_ok else "not_installed",
        "version": cc_v,
        "notes": (
            "Headless import (opencv-python-headless + vtk, no PyQt5 GUI) verified. "
            "Requires institutional MAST camera calibration (.ccc) & 3D CAD files (not on disk)."
        ),
    }

    # 8. indica
    in_v = _ver("indica")
    in_ok = False
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            from indica.converters import LineOfSightTransform  # noqa: F401
        in_ok = True
    except Exception:
        in_ok = False
    matrix["indica"] = {
        "status": "installed_and_verified_partial_external_data" if in_ok else "not_installed",
        "version": in_v,
        "notes": (
            "LineOfSightTransform constructs on the real MAST bolometer chords (smoke test, no physics "
            "compared). Bayesian Diagnostic Analysis needs OPEN-ADAS files and a MAST reader config "
            "(only JET/ST40 bundled)."
        ),
    }

    # 9. aurorafusion
    au_v = _ver("aurorafusion")
    has_gfortran = shutil.which("gfortran") is not None
    matrix["aurorafusion"] = {
        "status": "installed_and_verified" if au_v else "blocked_on_aarch64_no_gfortran",
        "version": au_v,
        "notes": (
            "PyPI aurorafusion==3.0.6 is sdist-only (no aarch64 wheel), compiles 4 Fortran-90 modules "
            "(aurora/{grids,impden,main,math}.f90), fails with scikit-build-core>=0.8, and gfortran is "
            f"{'present' if has_gfortran else 'absent'} on host. Also requires OPEN-ADAS adf11 files."
        ),
    }

    # 10. ascot5
    has_h5cc = shutil.which("h5cc") is not None
    a5_v = _ver("a5py")
    matrix["ascot5"] = {
        "status": "installed_and_verified" if (a5_v and has_h5cc) else "blocked_on_aarch64_no_hdf5_dev",
        "version": a5_v,
        "notes": (
            "Not on PyPI; C solver libascot.so requires h5cc / libhdf5-dev (hdf5.h absent on node13). "
            "Fast-ion NBI slowing-down also requires 3D MAST wall & NBI injector geometry specs."
        ),
    }

    return matrix


# ---------------------------------------------------------------------------
# Gate 1: Non-Stationary Gibbs-Warped GP & Interpretive Power Balance
# ---------------------------------------------------------------------------


def gibbs_radial_warp(
    rho: np.ndarray,
    r_ped: float = 0.88,
    w_ped: float = 0.06,
    ratio: float = 4.0,
) -> np.ndarray:
    """Monotone Chilenski-style radial warping u(rho) in [0, 1].

    Compresses the core and stretches the pedestal region around ``r_ped`` by a
    factor of ``ratio`` so a stationary Matern kernel in ``u`` yields a
    non-stationary physical length scale (long in core, short in pedestal).
    """
    rho_arr = np.asarray(rho, dtype=np.float64)

    def _raw_u(r: np.ndarray | float) -> np.ndarray | float:
        arg = (r - r_ped) / w_ped
        abs_arg = np.abs(arg)
        log_cosh = abs_arg + np.log1p(np.exp(-2.0 * abs_arg)) - math.log(2.0)
        return r + 0.5 * (ratio - 1.0) * (r + w_ped * log_cosh)

    u0 = float(_raw_u(0.0))
    u1 = float(_raw_u(1.0))
    return (_raw_u(rho_arr) - u0) / max(u1 - u0, 1e-12)


def fit_nonstationary_radial_gp(
    rho_obs: np.ndarray,
    y_obs: np.ndarray,
    rho_eval: np.ndarray,
    *,
    reflect_core_max: float = 0.35,
    random_state: int = 0,
) -> dict[str, np.ndarray]:
    """Fit a 1D radial profile with a Gibbs-warped Matern-5/2 GP.

    Enforces exact zero-derivative symmetry at the magnetic axis
    (``dy/drho|_{rho=0} = 0``) by reflecting core points ``rho < reflect_core_max``
    across ``rho = 0`` in warped coordinates.
    """
    rho_o = np.asarray(rho_obs, dtype=np.float64).ravel()
    y_o = np.asarray(y_obs, dtype=np.float64).ravel()
    rho_e = np.asarray(rho_eval, dtype=np.float64).ravel()

    m = np.isfinite(rho_o) & np.isfinite(y_o) & (rho_o >= 0.0) & (rho_o <= 1.1)
    rho_o, y_o = rho_o[m], y_o[m]
    if rho_o.size < 5:
        nan_arr = np.full(rho_e.shape, np.nan, dtype=np.float64)
        return {"mean": nan_arr, "std": nan_arr, "dln_drho": nan_arr}

    scale = max(float(np.median(np.abs(y_o))), 1e-12)
    y_norm = y_o / scale

    u_o = gibbs_radial_warp(rho_o)
    core_mask = (rho_o > 1e-3) & (rho_o < reflect_core_max)
    u_sym = np.concatenate([-u_o[core_mask], u_o])
    y_sym = np.concatenate([y_norm[core_mask], y_norm])

    kernel = (
        ConstantKernel(1.0, (1e-2, 1e2))
        * Matern(length_scale=0.25, length_scale_bounds=(0.05, 2.0), nu=2.5)
        + WhiteKernel(noise_level=0.05, noise_level_bounds=(1e-4, 2.0))
    )
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=ConvergenceWarning)
        gp = GaussianProcessRegressor(
            kernel=kernel,
            normalize_y=True,
            n_restarts_optimizer=1,
            random_state=random_state,
        )
        gp.fit(u_sym[:, None], y_sym)

    u_e = gibbs_radial_warp(rho_e)
    mean_n, std_n = gp.predict(u_e[:, None], return_std=True)
    mean = mean_n * scale
    std = std_n * scale

    # Normalized inverse gradient scale length a / L_y = -d(ln y)/d(rho)
    floor = max(1e-3 * scale, 1e-12)
    dln_drho = -np.gradient(np.log(np.maximum(mean, floor)), rho_e)
    return {"mean": mean, "std": std, "dln_drho": dln_drho}


def edge_to_core_gradient_ratio(
    rho: np.ndarray,
    y: np.ndarray,
    *,
    core: tuple[float, float] = (0.25, 0.70),
    edge: tuple[float, float] = (0.85, 0.98),
) -> float | None:
    """max |dy/drho| in the edge band over median |dy/drho| in the core band.

    Unlike a/L = -d ln y / d rho, which grows toward the edge for any profile that falls
    to zero, this is ~2 for a parabola and > 5 for a tanh pedestal.
    """
    r = np.asarray(rho, dtype=np.float64)
    g = np.abs(np.gradient(np.asarray(y, dtype=np.float64), r))
    m_c = (r >= core[0]) & (r <= core[1]) & np.isfinite(g)
    m_e = (r >= edge[0]) & (r <= edge[1]) & np.isfinite(g)
    if not m_c.any() or not m_e.any():
        return None
    core_med = float(np.median(g[m_c]))
    scale = max(float(np.nanmax(np.abs(y))) if np.isfinite(y).any() else 0.0, 1e-12)
    return _safe_float(float(np.max(g[m_e])) / max(core_med, 1e-6 * scale))


def evaluate_radial_profile_slice(
    R_obs: np.ndarray,
    te_ev: np.ndarray,
    ne_m3: np.ndarray,
    eq_slice: Mapping[str, Any],
    *,
    ti_R_obs: np.ndarray | None = None,
    ti_ev: np.ndarray | None = None,
) -> dict[str, Any]:
    """Map radial Thomson (+ optional CXRS) to EFIT psi_N, run non-stationary GP,
    and compute scale lengths, monotonicity checks, and 1D thermal stored energy.
    """
    R_eq = eq_slice["R_eq"]
    Z_eq = eq_slice["Z_eq"]
    psi_zr = eq_slice["psi_zr"]
    psi_ax = float(eq_slice["psi_axis"])
    psi_bd = float(eq_slice["psi_boundary"])
    vol_psi = eq_slice["volume_psi"]
    pn_grid = eq_slice["psi_norm"]
    rho_grid = np.sqrt(np.clip(pn_grid, 0.0, 1.0))

    if abs(psi_bd - psi_ax) < 1e-9 or not np.isfinite(psi_ax) or not np.isfinite(psi_bd):
        return {"valid": False, "reason": "invalid_efit_psi"}

    itp = scipy.interpolate.RegularGridInterpolator(
        (Z_eq, R_eq), psi_zr, bounds_error=False, fill_value=np.nan
    )
    R_ts = np.asarray(R_obs, dtype=np.float64).ravel()
    psi_ts = itp(np.column_stack([np.full_like(R_ts, MAST_THOMSON_Z_M), R_ts]))
    psin = (psi_ts - psi_ax) / (psi_bd - psi_ax)

    te = np.asarray(te_ev, dtype=np.float64).ravel()
    ne = np.asarray(ne_m3, dtype=np.float64).ravel()
    if te.size != R_ts.size or ne.size != R_ts.size:
        raise ValueError(
            f"Thomson profile length mismatch: {R_ts.size} radii vs T_e {te.size} / n_e {ne.size}"
        )
    in_plasma = np.isfinite(psin) & (psin >= 0.0) & (psin <= 1.05)

    # Physical violation rates on raw data inside LCFS
    te_in = te[in_plasma & np.isfinite(te)]
    ne_in = ne[in_plasma & np.isfinite(ne)]
    te_neg_frac = float(np.mean(te_in <= 0.0)) if te_in.size > 0 else float("nan")
    ne_neg_frac = float(np.mean(ne_in <= 0.0)) if ne_in.size > 0 else float("nan")

    m_te = in_plasma & np.isfinite(te) & (te > 1.0) & (te < 2.0e4)
    m_ne = in_plasma & np.isfinite(ne) & (ne > 1.0e17) & (ne < 5.0e20)
    if int(m_te.sum()) < 6 or int(m_ne.sum()) < 6:
        return {"valid": False, "reason": "insufficient_finite_thomson_points"}

    rho_te = np.sqrt(np.clip(psin[m_te], 0.0, 1.05))
    rho_ne = np.sqrt(np.clip(psin[m_ne], 0.0, 1.05))

    gp_te = fit_nonstationary_radial_gp(rho_te, te[m_te], rho_grid)
    gp_ne = fit_nonstationary_radial_gp(rho_ne, ne[m_ne], rho_grid)

    te_fit = np.maximum(gp_te["mean"], 0.0)
    ne_fit = np.maximum(gp_ne["mean"], 0.0)

    # Optional CXRS T_i profile (mapped on midplane Z=0, filtered strictly to [10, 5000] eV)
    ti_fit: np.ndarray | None = None
    ti_source = "assumed_0.75_te"
    if ti_R_obs is not None and ti_ev is not None:
        R_cx = np.asarray(ti_R_obs, dtype=np.float64).ravel()
        ti_arr = np.asarray(ti_ev, dtype=np.float64).ravel()
        if ti_arr.size != R_cx.size:
            raise ValueError(f"CXRS profile length mismatch: {R_cx.size} radii vs T_i {ti_arr.size}")
        psi_cx = itp(np.column_stack([np.zeros_like(R_cx), R_cx]))
        psin_cx = (psi_cx - psi_ax) / (psi_bd - psi_ax)
        m_ti = (
            np.isfinite(psin_cx) & (psin_cx >= 0.0) & (psin_cx <= 1.02)
            & np.isfinite(ti_arr) & (ti_arr > 10.0) & (ti_arr < 5000.0)
        )
        if int(m_ti.sum()) >= 6:
            gp_ti = fit_nonstationary_radial_gp(
                np.sqrt(np.clip(psin_cx[m_ti], 0.0, 1.02)), ti_arr[m_ti], rho_grid
            )
            if np.isfinite(gp_ti["mean"]).all():
                ti_fit = np.maximum(gp_ti["mean"], 0.0)
                ti_source = "cxrs_gp"

    if ti_fit is None:
        ti_fit = 0.75 * te_fit

    # 1D flux-surface-integrated thermal stored energy:
    # W_th = (3/2) * int (n_e * e * T_e + n_i * e * T_i) dV, n_i = 0.85 * n_e (Z_eff ~ 1.5, Carbon)
    w_e_j = 1.5 * float(np.trapezoid(ne_fit * E_CHARGE * te_fit, vol_psi))
    w_i_j = 1.5 * float(np.trapezoid(0.85 * ne_fit * E_CHARGE * ti_fit, vol_psi))
    w_th_j = w_e_j + w_i_j
    w_mhd_j = float(eq_slice["plasma_energy"])

    # Inverse gradient lengths -d ln y / d rho with rho = sqrt(psi_N) (not r/a), core
    # [0.25, 0.70] and edge [0.85, 0.96]. These grow toward the edge for ANY profile
    # that falls to zero, so they are reported but not used as a pedestal indicator.
    m_core = (rho_grid >= 0.25) & (rho_grid <= 0.70)
    m_ped = (rho_grid >= 0.85) & (rho_grid <= 0.96)
    a_l_te_core = float(np.median(gp_te["dln_drho"][m_core]))
    a_l_te_ped = float(np.median(gp_te["dln_drho"][m_ped]))
    a_l_ne_core = float(np.median(gp_ne["dln_drho"][m_core]))
    a_l_ne_ped = float(np.median(gp_ne["dln_drho"][m_ped]))

    # Monotonicity check: dTe/drho <= 0 outside rho >= 0.25 (allow tiny 5% tolerance)
    m_mono = (rho_grid >= 0.25) & (rho_grid <= 0.98)
    dte_drho = np.gradient(te_fit, rho_grid)[m_mono]
    te_scale = max(float(te_fit[0]), 1.0)
    te_non_monotone_frac = float(np.mean(dte_drho > 0.05 * te_scale))
    # Pedestal indicator: edge |dTe/drho| against core |dTe/drho| (see edge_to_core_gradient_ratio)
    te_edge_core_ratio = edge_to_core_gradient_ratio(rho_grid, te_fit)
    pedestal_like = bool(te_edge_core_ratio is not None and te_edge_core_ratio > PEDESTAL_GRADIENT_RATIO_MIN)

    return {
        "valid": True,
        "n_ts_te": int(m_te.sum()),
        "n_ts_ne": int(m_ne.sum()),
        "te_core_ev": float(te_fit[0]),
        "ne_core_1e19": float(ne_fit[0] / 1e19),
        "ti_core_ev": float(ti_fit[0]),
        "ti_source": ti_source,
        "a_over_L_Te_core": a_l_te_core,
        "a_over_L_Te_ped": a_l_te_ped,
        "a_over_L_ne_core": a_l_ne_core,
        "a_over_L_ne_ped": a_l_ne_ped,
        "te_non_monotone_frac": te_non_monotone_frac,
        "te_edge_to_core_gradient_ratio": te_edge_core_ratio,
        "te_pedestal_like": pedestal_like,
        "te_neg_frac": _safe_float(te_neg_frac),
        "ne_neg_frac": _safe_float(ne_neg_frac),
        "W_e_kj": float(w_e_j / 1e3),
        "W_i_kj": float(w_i_j / 1e3),
        "W_th_1d_kj": float(w_th_j / 1e3),
        "W_mhd_efit_kj": float(w_mhd_j / 1e3),
        "W_th_to_W_mhd": float(w_th_j / max(w_mhd_j, 1.0)),
        "rho_grid": rho_grid,
        "te_profile_ev": te_fit,
        "ne_profile_m3": ne_fit,
        "ti_profile_ev": ti_fit,
    }


def _eq_slice_at(eq: zarr.Group, eq_t: np.ndarray, t_val: float) -> dict[str, Any]:
    """Nearest EFIT time slice in the layout ``evaluate_radial_profile_slice`` expects."""
    ie = int(np.argmin(np.abs(eq_t - t_val)))
    return {
        "R_eq": eq["major_radius"][:],
        "Z_eq": eq["z"][:],
        "psi_zr": eq["psi"][:, :, ie],
        "psi_axis": float(eq["psi_axis"][ie]),
        "psi_boundary": float(eq["psi_boundary"][ie]),
        "volume_psi": eq["volume_psi"][:, ie],
        "psi_norm": eq["psi_norm"][:],
        "plasma_energy": float(eq["plasma_energy"][ie]),
        "volume": float(eq["volume"][ie]),
        "efit_time_s": float(eq_t[ie]),
    }


def _l2_radial_slice(root: zarr.Group, t_val: float) -> dict[str, Any]:
    """GP-fit the L2 Thomson (+ CXRS T_i) profile nearest ``t_val``.

    Returns ``{"valid": False, "reason": ...}`` when no Thomson sample lies within
    ``THOMSON_TIME_TOL_S``; CXRS is used only within ``CXRS_TIME_TOL_S``.
    """
    if "thomson_scattering" not in root:
        return {"valid": False, "reason": "no_l2_thomson_scattering"}
    eq = root["equilibrium"]
    ts = root["thomson_scattering"]
    ts_t = np.asarray(ts["time"][:], dtype=np.float64)
    it = int(np.argmin(np.abs(ts_t - t_val)))
    if abs(float(ts_t[it]) - float(t_val)) > THOMSON_TIME_TOL_S:
        return {"valid": False, "reason": "no_thomson_sample_within_tolerance"}
    ti_vals = None
    R_cx = None
    if "charge_exchange" in root:
        cx = root["charge_exchange"]
        cx_t = np.asarray(cx["time"][:], dtype=np.float64)
        ic = int(np.argmin(np.abs(cx_t - t_val)))
        if abs(float(cx_t[ic]) - float(t_val)) < CXRS_TIME_TOL_S:
            ti_vals = cx["t_i"][:, ic]
            R_cx = cx["major_radius"][:]
    eq_sl = _eq_slice_at(eq, np.asarray(eq["time"][:], dtype=np.float64), float(t_val))
    res = evaluate_radial_profile_slice(
        ts["major_radius"][:], ts["t_e"][:, it], ts["n_e"][:, it], eq_sl, ti_R_obs=R_cx, ti_ev=ti_vals
    )
    if res.get("valid"):
        res["time_s"] = float(t_val)
        res["volume_m3"] = eq_sl["volume"]
    return res


def w_th_0d_pair(
    te_gt: np.ndarray,
    ne_gt: np.ndarray,
    ti_gt: np.ndarray | None,
    te_ro: np.ndarray,
    ne_ro: np.ndarray,
    ti_ro: np.ndarray | None,
    vol: np.ndarray,
    alpha_w: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """0D thermal energy for GT and rollout with the SAME T_i source per frame.

    Measured T_i is used for both only where GT and rollout T_i are both finite and
    positive; elsewhere both fall back to 0.75 * their own T_e. Returns
    ``(W_gt, W_ro, ti_measured_mask)``. W = alpha_W * 1.5 V n_e e (T_e + 0.85 T_i).
    """
    te_g = np.asarray(te_gt, dtype=np.float64)
    te_r = np.asarray(te_ro, dtype=np.float64)
    if ti_gt is not None and ti_ro is not None:
        tg = np.asarray(ti_gt, dtype=np.float64)
        tr = np.asarray(ti_ro, dtype=np.float64)
        both = np.isfinite(tg) & (tg > 0) & np.isfinite(tr) & (tr > 0)
    else:
        tg = tr = np.full_like(te_g, np.nan)
        both = np.zeros(te_g.shape, dtype=bool)
    ti_g_eff = np.where(both, tg, 0.75 * np.maximum(te_g, 0.0))
    ti_r_eff = np.where(both, tr, 0.75 * np.maximum(te_r, 0.0))

    def _w(te: np.ndarray, ne: Any, ti: np.ndarray) -> np.ndarray:
        n = np.maximum(np.asarray(ne, dtype=np.float64), 0.0)
        return alpha_w * 1.5 * vol * n * E_CHARGE * (np.maximum(te, 0.0) + 0.85 * ti)

    return _w(te_g, ne_gt, ti_g_eff), _w(te_r, ne_ro, ti_r_eff), both


def run_gate1_kinetic_profiles(
    shot_ctx: dict[str, Any],
    sample_times: np.ndarray,
) -> dict[str, Any]:
    """Gate 1: radial GP profile analysis + 0D thermal energy / tau_E from core traces."""
    root = shot_ctx["l2_root"]
    t_grid = shot_ctx["t_grid"]
    k0 = shot_ctx["k0"]
    eq = root["equilibrium"]
    eq_t = np.asarray(eq["time"][:], dtype=np.float64)
    R_ts = root["thomson_scattering/major_radius"][:] if "thomson_scattering" in root else None
    R_cx = root["charge_exchange/major_radius"][:] if "charge_exchange" in root else None

    # 1A. Radial GP on L2 GT (and on rollout 2D profiles when the bundle has them)
    gt_radial_slices: list[dict[str, Any]] = []
    ro_radial_slices: list[dict[str, Any]] = []
    has_full_radial_ro = (
        R_ts is not None
        and shot_ctx.get("rollout_thomson_te_2d") is not None
        and shot_ctx.get("rollout_thomson_ne_2d") is not None
    )

    for tv in sample_times:
        res_gt = _l2_radial_slice(root, float(tv))
        if res_gt.get("valid"):
            gt_radial_slices.append(res_gt)

        if has_full_radial_ro:
            fi = int(np.argmin(np.abs(t_grid - tv)))
            ro_ti_2d = shot_ctx.get("rollout_cxrs_ti_2d")
            ro_ti_sl = ro_ti_2d[fi] if ro_ti_2d is not None and fi < ro_ti_2d.shape[0] else None
            res_ro = evaluate_radial_profile_slice(
                R_ts,
                shot_ctx["rollout_thomson_te_2d"][fi],
                shot_ctx["rollout_thomson_ne_2d"][fi],
                _eq_slice_at(eq, eq_t, float(tv)),
                ti_R_obs=R_cx if ro_ti_sl is not None else None,
                ti_ev=ro_ti_sl,
            )
            if res_ro.get("valid"):
                res_ro["time_s"] = float(tv)
                ro_radial_slices.append(res_ro)

    def _agg_radial(slices: list[dict[str, Any]]) -> dict[str, Any]:
        if not slices:
            return {"n_valid_slices": 0}
        return {
            "n_valid_slices": len(slices),
            "median_a_over_L_Te_core": _nanstat("median", [s["a_over_L_Te_core"] for s in slices]),
            "median_a_over_L_Te_ped": _nanstat("median", [s["a_over_L_Te_ped"] for s in slices]),
            "median_a_over_L_ne_core": _nanstat("median", [s["a_over_L_ne_core"] for s in slices]),
            "median_a_over_L_ne_ped": _nanstat("median", [s["a_over_L_ne_ped"] for s in slices]),
            "median_te_edge_to_core_gradient_ratio": _nanstat(
                "median", [np.nan if s["te_edge_to_core_gradient_ratio"] is None else s["te_edge_to_core_gradient_ratio"] for s in slices]
            ),
            "pedestal_like_frac": _safe_float(np.mean([float(s["te_pedestal_like"]) for s in slices])),
            "mean_te_non_monotone_frac": _nanstat("mean", [s["te_non_monotone_frac"] for s in slices]),
            "mean_te_neg_frac": _nanstat("mean", [np.nan if s["te_neg_frac"] is None else s["te_neg_frac"] for s in slices]),
            "mean_ne_neg_frac": _nanstat("mean", [np.nan if s["ne_neg_frac"] is None else s["ne_neg_frac"] for s in slices]),
            "mean_W_th_1d_kj": _nanstat("mean", [s["W_th_1d_kj"] for s in slices]),
            "mean_W_mhd_efit_kj": _nanstat("mean", [s["W_mhd_efit_kj"] for s in slices]),
            "median_W_th_to_W_mhd": _nanstat("median", [s["W_th_to_W_mhd"] for s in slices]),
        }

    # Profile-peaking factor alpha_W from the GT 1D slices so the 0D W_th is calibrated:
    # W_th_1d = alpha_W * 1.5 * V * n_e_core * e * (T_e_core + 0.85 * T_i_core)
    peaking_factors = []
    for s in gt_radial_slices:
        w_box_kj = 1.5 * s["volume_m3"] * (s["ne_core_1e19"] * 1e19) * E_CHARGE * (s["te_core_ev"] + 0.85 * s["ti_core_ev"]) / 1e3
        if w_box_kj > 1.0:
            peaking_factors.append(s["W_th_1d_kj"] / w_box_kj)
    alpha_w = float(np.median(peaking_factors)) if peaking_factors else 0.40

    # 1B. 0D thermal energy & tau_E, GT vs rollout over the rollout horizon k0:
    gt_te_c = shot_ctx.get("gt_te_core_ev")
    ro_te_c = shot_ctx.get("ro_te_core_ev")
    gt_ne_c = shot_ctx.get("gt_ne_core_m3")
    ro_ne_c = shot_ctx.get("ro_ne_core_m3")
    gt_ti_c = shot_ctx.get("gt_ti_core_ev")
    ro_ti_c = shot_ctx.get("ro_ti_core_ev")

    vol_t = _interp_1d_safe(eq_t, eq["volume"][:], t_grid)
    wmhd_t = _interp_1d_safe(eq_t, eq["plasma_energy"][:], t_grid)
    # Unknown ohmic power stays NaN (frame excluded); it was zero-filled before 2026-12-07.
    p_nbi_t = np.maximum(_l2_on(root, "summary/power_nbi", t_grid), 0.0)
    p_ohm_t = np.maximum(_l2_on(root, "summary/power_ohm", t_grid), 0.0)
    p_in_t = p_nbi_t + p_ohm_t

    interp_0d: dict[str, Any] = {"available": False}
    if gt_te_c is not None and ro_te_c is not None and gt_ne_c is not None and ro_ne_c is not None:
        sl = slice(k0, len(t_grid))
        w_gt, w_ro, ti_meas = w_th_0d_pair(gt_te_c, gt_ne_c, gt_ti_c, ro_te_c, ro_ne_c, ro_ti_c, vol_t, alpha_w)
        dt = float(shot_ctx["dt_s"])
        # NaN propagates to neighbouring frames instead of creating zero-fill spikes.
        dw_gt_dt = np.gradient(w_gt, dt)
        dw_ro_dt = np.gradient(w_ro, dt)
        p_loss_gt = p_in_t - dw_gt_dt
        p_loss_ro = p_in_t - dw_ro_dt

        # tau_E = W_th / (P_in - dW/dt) where heating is known, above P_IN_MIN_W, before the
        # plasma ends, and the loss power is not dominated by the transient (> 10% of P_in).
        with np.errstate(invalid="ignore"):
            m_act = (
                np.isfinite(w_gt[sl]) & np.isfinite(w_ro[sl])
                & np.isfinite(p_loss_gt[sl]) & np.isfinite(p_loss_ro[sl])
                & np.isfinite(p_in_t[sl]) & (p_in_t[sl] > P_IN_MIN_W)
                & (p_loss_gt[sl] > 0.1 * p_in_t[sl]) & (p_loss_ro[sl] > 0.1 * p_in_t[sl])
                & (t_grid[sl] < shot_ctx["t_plasma_end_s"] - 0.01)
            )
        tau_gt_ms = np.full(len(t_grid) - k0, np.nan)
        tau_ro_ms = np.full(len(t_grid) - k0, np.nan)
        tau_gt_ms[m_act] = (w_gt[sl][m_act] / p_loss_gt[sl][m_act]) * 1e3
        tau_ro_ms[m_act] = (w_ro[sl][m_act] / p_loss_ro[sl][m_act]) * 1e3

        def _nonpos(x: np.ndarray) -> float | None:
            xs = np.asarray(x, dtype=np.float64)[sl]
            fin = np.isfinite(xs)
            return _frac_true(np.where(fin, xs, 1.0) <= 0.0, fin)

        has_ti = gt_ti_c is not None and ro_ti_c is not None
        interp_0d = {
            "available": True,
            "derived_from_core_traces": True,
            "note": (
                "W_th and tau_E are functions of the core T_e/n_e/T_i traces with L2 volume and "
                "L2 heating power shared by GT and rollout; they restate the trace errors."
            ),
            "calibrated_profile_peaking_alpha_W": round(alpha_w, 4),
            "ti_measured_frame_frac": _frac_true(ti_meas[sl], np.ones(len(t_grid) - k0, dtype=bool)),
            "te_core_nrmse": _nrmse(ro_te_c[sl], gt_te_c[sl]),
            "te_core_pearson_r": _pearson(ro_te_c[sl], gt_te_c[sl]),
            "ne_core_nrmse": _nrmse(ro_ne_c[sl], gt_ne_c[sl]),
            "ne_core_pearson_r": _pearson(ro_ne_c[sl], gt_ne_c[sl]),
            "ti_core_nrmse": _nrmse(ro_ti_c[sl], gt_ti_c[sl]) if has_ti else None,
            "ti_core_pearson_r": _pearson(ro_ti_c[sl], gt_ti_c[sl]) if has_ti else None,
            "W_th_0d_nrmse": _nrmse(w_ro[sl], w_gt[sl]),
            "W_th_0d_pearson_r": _pearson(w_ro[sl], w_gt[sl]),
            "W_th_0d_gt_mean_kj": None if _nanstat("mean", w_gt[sl]) is None else _nanstat("mean", w_gt[sl]) / 1e3,
            "W_th_0d_rollout_mean_kj": None if _nanstat("mean", w_ro[sl]) is None else _nanstat("mean", w_ro[sl]) / 1e3,
            "W_mhd_efit_mean_kj": None if _nanstat("mean", wmhd_t[sl]) is None else _nanstat("mean", wmhd_t[sl]) / 1e3,
            "n_tau_E_frames": int(m_act.sum()),
            "tau_E_gt_median_ms": _nanstat("median", tau_gt_ms),
            "tau_E_rollout_median_ms": _nanstat("median", tau_ro_ms),
            "tau_E_nrmse": _nrmse(tau_ro_ms, tau_gt_ms) if int(m_act.sum()) >= 4 else None,
            "gt_te_nonpositive_frac": _nonpos(gt_te_c),
            "rollout_te_nonpositive_frac": _nonpos(ro_te_c),
            "gt_ne_nonpositive_frac": _nonpos(gt_ne_c),
            "rollout_ne_nonpositive_frac": _nonpos(ro_ne_c),
        }

    return {
        "gp_backend": "scikit-learn Matern-5/2 with Chilenski Gibbs radial warping (gptools Py3.12 fallback)",
        "rho_definition": "sqrt(psi_N); a_over_L_* are -d ln y / d rho, not r/a based",
        "rollout_spatial_mode": "1d_full_radial_profile" if has_full_radial_ro else "0d_core_trace_only",
        "gt_radial_1d": _agg_radial(gt_radial_slices),
        "rollout_radial_1d": _agg_radial(ro_radial_slices) if has_full_radial_ro else None,
        "interpretive_0d_gt_vs_rollout": interp_0d,
    }


# ---------------------------------------------------------------------------
# Gate 2: Operational Physics Invariants (DisruptionPy Native MAST)
# ---------------------------------------------------------------------------


def interferometer_chord_length_m(root: zarr.Group, t_grid: np.ndarray) -> np.ndarray | None:
    """Interferometer chord length L(t) = n_e_line / line_average_n_e from L2 [m].

    Converts a line-integrated density [m^-2] to the line average [m^-3] used by the
    Greenwald limit. Measured 2026-12-07: median 5.24 m (28308), 5.38 m (29807).
    Returns ``None`` when either L2 signal is missing.
    """
    try:
        ti = np.asarray(root["interferometer/time"][:], dtype=np.float64)
        nl = np.asarray(root["interferometer/n_e_line"][:], dtype=np.float64).ravel()
        st = np.asarray(root["summary/time"][:], dtype=np.float64)
        la = np.asarray(root["summary/line_average_n_e"][:], dtype=np.float64)
    except KeyError:
        return None
    if nl.size != ti.size:
        return None
    la_i = _interp_1d_safe(st, la, ti)
    with np.errstate(invalid="ignore"):
        m = np.isfinite(la_i) & np.isfinite(nl) & (la_i > 1.0e18) & (nl > 0.0)
    if int(m.sum()) < 2:
        return None
    return _interp_1d_safe(ti[m], nl[m] / la_i[m], t_grid)


def disruption_precursor_metrics(
    t_grid: np.ndarray,
    k0: int,
    t_cq: float,
    *,
    gt_te: np.ndarray | None = None,
    ro_te: np.ndarray | None = None,
    gt_prad: np.ndarray | None = None,
    ro_prad: np.ndarray | None = None,
) -> dict[str, Any]:
    """T_e collapse and P_rad spike in the pre-quench window [t_cq - 50 ms, t_cq + 10 ms].

    Only frames at or after ``k0`` enter either window, so context frames (which the
    rollout copies or reconstructs from GT) never inflate the rollout scores.
    """
    t = np.asarray(t_grid, dtype=np.float64)
    after_ctx = t >= t[k0]
    pre_mask = (t >= t_cq - 0.050) & (t <= t_cq + 0.010) & after_ctx
    base_mask = (t >= max(float(t[k0]), t_cq - 0.150)) & (t < t_cq - 0.050)
    out: dict[str, Any] = {"n_precursor_frames": int(pre_mask.sum()), "n_baseline_frames": int(base_mask.sum())}
    if not pre_mask.any():
        return out
    has_base = bool(base_mask.any())  # collapse/spike ratios need a post-k0 baseline
    if gt_te is not None and ro_te is not None:
        out["tq_te_precursor_pearson_r"] = _pearson(ro_te[pre_mask], gt_te[pre_mask])
        if has_base:
            gb, rb = _nanstat("median", gt_te[base_mask]), _nanstat("median", ro_te[base_mask])
            gmin, rmin = _nanstat("min", gt_te[pre_mask]), _nanstat("min", ro_te[pre_mask])
            out["tq_te_min_to_base_gt"] = None if gb is None or gmin is None else gmin / max(gb, 1.0)
            out["tq_te_min_to_base_rollout"] = None if rb is None or rmin is None else rmin / max(rb, 1.0)
    if gt_prad is not None and ro_prad is not None:
        out["prad_precursor_pearson_r"] = _pearson(ro_prad[pre_mask], gt_prad[pre_mask])
        if has_base:
            gb, rb = _nanstat("median", gt_prad[base_mask]), _nanstat("median", ro_prad[base_mask])
            gmax, rmax = _nanstat("max", gt_prad[pre_mask]), _nanstat("max", ro_prad[pre_mask])
            out["prad_spike_ratio_gt"] = None if gb is None or gmax is None else gmax / max(gb, 1e4)
            out["prad_spike_ratio_rollout"] = None if rb is None or rmax is None else rmax / max(rb, 1e4)
    return out


def run_gate2_disruption_invariants(shot_ctx: dict[str, Any]) -> dict[str, Any]:
    """Gate 2: DisruptionPy MAST physics on L2 + Greenwald / radiated fraction / precursors."""
    PhysicsMethodParams, XarrayConnection, MastPhysicsMethods, Tokamak, LogSettings = _import_disruption_py()

    LogSettings(file_path=None, console_level="ERROR").setup_logging()

    shot = int(shot_ctx["shot"])
    t_grid = shot_ctx["t_grid"]
    k0 = int(shot_ctx["k0"])
    sl = slice(k0, len(t_grid))
    disrupted = bool(shot_ctx["disrupted"])
    t_cq = shot_ctx["t_cq_s"]
    t_end_op = float(shot_ctx["t_plasma_end_s"])
    l2_dir = Path(shot_ctx["level2_dir"])
    root = shot_ctx["l2_root"]

    # 2A. Native DisruptionPy MastPhysicsMethods on the FAIR-MAST L2 zarr. A shot is only
    # declared disrupted when the cache termination regime says so.
    conn = XarrayConnection(file_path=str(l2_dir), file_ext="zarr")
    conn.get_shot_connection(shot)
    params = PhysicsMethodParams(
        shot_id=shot,
        tokamak=Tokamak.MAST,
        disruption_time=float(t_cq) if disrupted else None,
        mds_conn=conn,
        times=t_grid,
    )
    from disruption_py.core.physics_method.errors import CalculationError

    def _dp(method: Any) -> Any:
        # A DisruptionPy method fails as a whole when one L2 array it reads is absent
        # (KeyError) or inconsistent: 3 of 25 sampled shots have summary/line_average_n_e
        # and summary/time of different lengths (CalculationError, 2026-12-07).
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=RuntimeWarning)
                return method(params)
        except (KeyError, CalculationError):
            return None

    dp_dens = _dp(MastPhysicsMethods.get_densities)
    dp_pwr = _dp(MastPhysicsMethods.get_power)
    dp_ip = _dp(MastPhysicsMethods.get_ip_parameters)
    dp_ts = _dp(MastPhysicsMethods.get_ts_parameters) if "thomson_scattering" in root else None

    # Same L2 summary arrays DisruptionPy interpolates, read per array so one missing
    # array (e.g. power_radiated) does not take I_p and P_NBI with it.
    ip_l2 = _l2_on(root, "summary/ip", t_grid)
    p_nbi_l2 = np.maximum(_l2_on(root, "summary/power_nbi", t_grid), 0.0)
    # Unknown ohmic power stays NaN so the frame is excluded (zero-filled before 2026-12-07).
    p_ohm_l2 = np.maximum(_l2_on(root, "summary/power_ohm", t_grid), 0.0)
    a_minor_l2 = _l2_on(root, "equilibrium/minor_radius", t_grid)

    # Rollout-decoded I_p / P_NBI when present, else the same L2 conditioning for both
    ip_gt = shot_ctx.get("gt_ip_a")
    ip_ro = shot_ctx.get("ro_ip_a")
    ip_from_rollout = ip_gt is not None and ip_ro is not None
    if not ip_from_rollout:
        ip_gt = ip_ro = ip_l2
    p_nbi_gt = shot_ctx.get("gt_p_nbi_w")
    p_nbi_ro = shot_ctx.get("ro_p_nbi_w")
    p_nbi_from_rollout = p_nbi_gt is not None and p_nbi_ro is not None
    if not p_nbi_from_rollout:
        p_nbi_gt = p_nbi_ro = p_nbi_l2
    p_in_gt = np.maximum(p_nbi_gt, 0.0) + p_ohm_l2
    p_in_ro = np.maximum(p_nbi_ro, 0.0) + p_ohm_l2

    # 2B. Greenwald fraction n_e / n_G, n_G = |I_p[MA]| / (pi a^2) * 1e20 (DisruptionPy).
    # The Greenwald limit is defined for the LINE-AVERAGED density. The decoded
    # interferometer signal is line-integrated, so it is divided by the L2 chord length.
    chord_m = interferometer_chord_length_m(root, t_grid)
    ne_gt = ne_ro = None
    if shot_ctx.get("gt_ne_line_int_m2") is not None and shot_ctx.get("ro_ne_line_int_m2") is not None and chord_m is not None:
        ne_gt = np.asarray(shot_ctx["gt_ne_line_int_m2"], dtype=np.float64) / chord_m
        ne_ro = np.asarray(shot_ctx["ro_ne_line_int_m2"], dtype=np.float64) / chord_m
        ne_label = "line_average_n_e (decoded interferometer n_e_line / L2 chord length)"
        limit_comparable = True
    elif shot_ctx.get("gt_ne_core_m3") is not None and shot_ctx.get("ro_ne_core_m3") is not None:
        ne_gt = np.asarray(shot_ctx["gt_ne_core_m3"], dtype=np.float64)
        ne_ro = np.asarray(shot_ctx["ro_ne_core_m3"], dtype=np.float64)
        ne_label = "thomson_core_n_e (peaked, not line-averaged)"
        limit_comparable = False

    fgw_res: dict[str, Any] = {"available": False}
    if ne_gt is not None and ne_ro is not None:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=RuntimeWarning)
            fgw_gt = np.asarray(MastPhysicsMethods._get_densities(
                t_grid, ne_gt, t_grid, ip_gt, t_grid, a_minor_l2, t_grid)["greenwald_fraction"], dtype=np.float64)
            fgw_ro = np.asarray(MastPhysicsMethods._get_densities(
                t_grid, ne_ro, t_grid, ip_ro, t_grid, a_minor_l2, t_grid)["greenwald_fraction"], dtype=np.float64)
        with np.errstate(invalid="ignore"):
            m_op = (
                np.isfinite(fgw_gt[sl]) & np.isfinite(fgw_ro[sl])
                & (np.abs(ip_gt[sl]) > 1.0e5) & (a_minor_l2[sl] > 0.15)
                & (t_grid[sl] <= t_end_op)
            )
        g, r = fgw_gt[sl][m_op], fgw_ro[sl][m_op]
        fgw_res = {
            "available": True,
            "density_signal_used": ne_label,
            "greenwald_limit_comparable": limit_comparable,
            "adds_information_beyond_density_trace": ip_from_rollout,
            "n_operational_frames": int(m_op.sum()),
            "f_GW_nrmse": _nrmse(r, g) if g.size >= 4 else None,
            "f_GW_pearson_r": _pearson(r, g) if g.size >= 4 else None,
            "f_GW_mae": _mae(r, g),
            # Limit-crossing statistics only mean something for a line-averaged density.
            "gt_f_GW_max": _nanstat("max", g) if limit_comparable else None,
            "rollout_f_GW_max": _nanstat("max", r) if limit_comparable else None,
            "gt_f_GW_gt_1_rate": (_safe_float(np.mean(g > 1.0)) if g.size else None) if limit_comparable else None,
            "rollout_f_GW_gt_1_rate": (_safe_float(np.mean(r > 1.0)) if r.size else None) if limit_comparable else None,
            "rollout_negative_f_GW_rate": _safe_float(np.mean(r < 0.0)) if r.size else None,
        }

    # 2C. Radiated power fraction f_rad = P_rad / (P_ohm + P_nbi), only where the heating
    # power is known and above P_IN_MIN_W (no 100 kW floor any more).
    prad_gt = shot_ctx.get("gt_p_rad_w")
    prad_ro = shot_ctx.get("ro_p_rad_w")
    frad_res: dict[str, Any] = {"available": False}
    if prad_gt is not None and prad_ro is not None:
        with np.errstate(invalid="ignore", divide="ignore"):
            frad_gt = prad_gt / p_in_gt
            frad_ro = prad_ro / p_in_ro
            m_op_r = (
                np.isfinite(frad_gt[sl]) & np.isfinite(frad_ro[sl])
                & (p_in_gt[sl] > P_IN_MIN_W) & (p_in_ro[sl] > P_IN_MIN_W)
                & (np.abs(ip_gt[sl]) > 1.0e5) & (t_grid[sl] <= t_end_op)
            )
        g, r = frad_gt[sl][m_op_r], frad_ro[sl][m_op_r]
        frad_res = {
            "available": True,
            "adds_information_beyond_prad_trace": p_nbi_from_rollout,
            "n_operational_frames": int(m_op_r.sum()),
            "f_rad_nrmse": _nrmse(r, g) if g.size >= 4 else None,
            "f_rad_pearson_r": _pearson(r, g) if g.size >= 4 else None,
            "f_rad_mae": _mae(r, g),
            "gt_f_rad_median": _nanstat("median", g),
            "rollout_f_rad_median": _nanstat("median", r),
            "gt_f_rad_max": _nanstat("max", g),
            "rollout_f_rad_max": _nanstat("max", r),
            "gt_f_rad_gt_1_rate": _safe_float(np.mean(g > 1.0)) if g.size else None,
            "rollout_f_rad_gt_1_rate": _safe_float(np.mean(r > 1.0)) if r.size else None,
            "gt_negative_p_rad_rate": _safe_float(np.mean(prad_gt[sl][m_op_r] < 0.0)) if g.size else None,
            "rollout_negative_p_rad_rate": _safe_float(np.mean(prad_ro[sl][m_op_r] < 0.0)) if r.size else None,
        }

    # 2D. Disruption precursors: only for shots the cache labels disruption_cq.
    precursor: dict[str, Any] = {
        "regime": shot_ctx.get("termination_regime"),
        "applicable": disrupted,
        "t_cq_s": _safe_float(t_cq) if t_cq is not None else None,
        "max_dip_dt_ma_s": _safe_float(shot_ctx.get("max_dip_dt_ma_s")),
    }
    if disrupted:
        precursor.update(disruption_precursor_metrics(
            t_grid, k0, float(t_cq),
            gt_te=shot_ctx.get("gt_te_core_ev"), ro_te=shot_ctx.get("ro_te_core_ev"),
            gt_prad=prad_gt, ro_prad=prad_ro,
        ))
    if shot_ctx.get("gt_hxr") is not None and shot_ctx.get("ro_hxr") is not None:
        gt_h, ro_h = shot_ctx["gt_hxr"], shot_ctx["ro_hxr"]
        precursor["hxr_full_nrmse"] = _nrmse(ro_h[sl], gt_h[sl])
        precursor["hxr_full_pearson_r"] = _pearson(ro_h[sl], gt_h[sl])
        if disrupted:
            pre_mask = (t_grid >= float(t_cq) - 0.050) & (t_grid <= float(t_cq) + 0.010) & (t_grid >= t_grid[k0])
            precursor["hxr_precursor_pearson_r"] = _pearson(ro_h[pre_mask], gt_h[pre_mask])

    # Rollout <EOS> head: first frame >= k0 with P(EOS) >= 0.5. A negative lead means the
    # alarm came after the current quench, i.e. no advance warning.
    termination_head: dict[str, Any] = {"available": False}
    if shot_ctx.get("term_p_eos") is not None:
        p_eos = np.asarray(shot_ctx["term_p_eos"], dtype=np.float64)
        hits = np.where((np.arange(len(p_eos)) >= k0) & np.isfinite(p_eos) & (p_eos >= 0.5))[0]
        t_alarm = float(t_grid[hits[0]]) if hits.size > 0 else None
        lead_ms = round((float(t_cq) - t_alarm) * 1e3, 1) if (disrupted and t_alarm is not None) else None
        termination_head = {
            "available": True,
            "p_eos_max_rollout": _nanstat("max", p_eos[sl]),
            "p_eos_alarm_t_s": t_alarm,
            "p_eos_lead_before_cq_ms": lead_ms,
            "warning_before_cq": (lead_ms > 0.0) if lead_ms is not None else None,
        }

    # DisruptionPy L2 baseline summary (GT only)
    def _sl_arr(x: Any) -> np.ndarray:
        return np.asarray(x, dtype=np.float64)[sl]

    nan_sl = np.full(len(t_grid) - k0, np.nan)
    fgw_dp = _sl_arr(dp_dens["greenwald_fraction"]) if dp_dens is not None else nan_sl
    m_dp = np.isfinite(fgw_dp) & (t_grid[sl] <= t_end_op)
    ip_max = _nanstat("max", np.abs(_sl_arr(dp_ip["ip"]))) if dp_ip is not None else None
    pnbi_max = _nanstat("max", _sl_arr(dp_pwr["p_nbi"])) if dp_pwr is not None else None
    prad_max = _nanstat("max", _sl_arr(dp_pwr["p_rad"])) if dp_pwr is not None else None
    dp_l2_summary = {
        "methods_failed_missing_l2": [
            n for n, v in (("get_densities", dp_dens), ("get_power", dp_pwr), ("get_ip_parameters", dp_ip)) if v is None
        ],
        "disruption_py_l2_f_GW_line_max": _nanstat("max", fgw_dp[m_dp]),
        "disruption_py_l2_ip_max_ka": None if ip_max is None else ip_max / 1e3,
        "disruption_py_l2_p_nbi_max_mw": None if pnbi_max is None else pnbi_max / 1e6,
        "disruption_py_l2_p_rad_max_mw": None if prad_max is None else prad_max / 1e6,
        "disruption_py_l2_te_core_max_ev": _nanstat("max", _sl_arr(dp_ts["t_e_core"])) if dp_ts is not None else None,
    }

    return {
        "solver": "disruption-py (Tokamak.MAST MastPhysicsMethods)",
        "ip_source": "rollout_magnetics_slow" if ip_from_rollout else "l2_conditioning_summary_ip",
        "p_nbi_source": "rollout_actuators_out" if p_nbi_from_rollout else "l2_conditioning_summary_power_nbi",
        "disruption_py_l2_baseline": dp_l2_summary,
        "greenwald_fraction": fgw_res,
        "radiated_power_fraction": frad_res,
        "disruption_precursor": precursor,
        "termination_head": termination_head,
    }


# ---------------------------------------------------------------------------
# Gate 3: 2D Bolometer & 50 kHz SXR Tomography (Tomotok MFR)
# ---------------------------------------------------------------------------


def _load_real_mast_bolo_geometry(root: zarr.Group) -> dict[str, Any]:
    """Load exact FAIR-MAST L2 poloidal bolometer chord geometry (channel_type == 0)."""
    b = root["bolometer"]
    ct = np.asarray(b["channel_type"][:], dtype=np.int64)
    val = np.asarray(b["validity"][:], dtype=np.int64)
    ch_id = np.asarray(b["bolometer_channel"][:], dtype=np.int64)
    r1 = np.asarray(b["first_point_r"][:], dtype=np.float64)
    z1 = np.asarray(b["first_point_z"][:], dtype=np.float64)
    p1 = np.asarray(b["first_point_phi"][:], dtype=np.float64)
    r2 = np.asarray(b["second_point_r"][:], dtype=np.float64)
    z2 = np.asarray(b["second_point_z"][:], dtype=np.float64)
    p2 = np.asarray(b["second_point_phi"][:], dtype=np.float64)
    live_idx = np.where((ct == 0) & (val == 1))[0]
    starts = np.column_stack([r1[live_idx] * np.cos(p1[live_idx]), r1[live_idx] * np.sin(p1[live_idx]), z1[live_idx]])
    ends = np.column_stack([r2[live_idx] * np.cos(p2[live_idx]), r2[live_idx] * np.sin(p2[live_idx]), z2[live_idx]])
    return {
        "live_indices": live_idx,
        "channel_ids": ch_id[live_idx],
        "starts_xyz": starts,
        "ends_xyz": ends,
        "n_poloidal_live": int(len(live_idx)),
    }


def _load_real_mast_sxr_geometry(root: zarr.Group) -> dict[str, Any]:
    """Load exact FAIR-MAST L2 horizontal upper & lower SXR chord geometry."""
    s = root["soft_x_rays"]
    starts_list, ends_list = [], []
    cam_ch_pairs: list[tuple[str, int]] = []
    for cam in ("horizontal_cam_upper", "horizontal_cam_lower"):
        or_r = np.asarray(s[f"{cam}_origin_r"][:], dtype=np.float64)
        or_z = np.asarray(s[f"{cam}_origin_z"][:], dtype=np.float64)
        en_r = np.asarray(s[f"{cam}_endpoint_r"][:], dtype=np.float64)
        en_z = np.asarray(s[f"{cam}_endpoint_z"][:], dtype=np.float64)
        phi = np.deg2rad(np.asarray(s[f"{cam}_phi"][:], dtype=np.float64))
        for i in range(len(or_r)):
            if (or_r[i] > 0.0) or (en_r[i] > 0.0):
                # Pinhole at endpoint (2.076, 0) looking to center column origin (0.196..0.280, +-Z)
                starts_list.append([en_r[i] * np.cos(phi[i]), en_r[i] * np.sin(phi[i]), en_z[i]])
                ends_list.append([or_r[i] * np.cos(phi[i]), or_r[i] * np.sin(phi[i]), or_z[i]])
                cam_ch_pairs.append((cam, i))
    return {
        "cam_ch_pairs": cam_ch_pairs,
        "starts_xyz": np.asarray(starts_list, dtype=np.float64),
        "ends_xyz": np.asarray(ends_list, dtype=np.float64),
        "n_chords_live": len(cam_ch_pairs),
    }


def run_tomotok_mfr_inversion(
    signals: np.ndarray,
    gmat_wall: sparse.csr_matrix,
    dmats: Any,
    grid: Any,
    wall_mask_flat: np.ndarray,
    lcfs_mask_flat: np.ndarray,
    *,
    rel_err: float = 0.05,
    mfi_num: int = 3,
    iter_max: int = 30,
) -> dict[str, Any]:
    """Run Tomotok Minimum-Fisher Regularization (MFR) on one multi-chord snapshot."""
    _, _, _, Mfr = _import_tomotok()

    sig = np.asarray(signals, dtype=np.float64).ravel()
    fin = np.isfinite(sig)
    if int(fin.sum()) < 4 or float(np.linalg.norm(sig[fin])) < 1e-12:
        return {"valid": False}

    sig_f = sig[fin]
    g_f = gmat_wall[fin]
    sigma = np.maximum(rel_err * np.abs(sig_f), 0.02 * float(np.max(np.abs(sig_f))) + 1e-9)
    sig_norm = sig_f / sigma
    g_norm = g_f.multiply(1.0 / sigma[:, None]).tocsr()

    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning, module=r"tomotok\..*")
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        g_rec, stats = Mfr().invert(
            sig_norm, g_norm, dmats, mfi_num=mfi_num, iter_max=iter_max, zero_negative=False
        )

    g_rec = np.asarray(g_rec, dtype=np.float64)
    pred = g_f @ g_rec
    rel_residual = float(np.linalg.norm(pred - sig_f) / max(float(np.linalg.norm(sig_f)), 1e-12))
    neg_frac = float(np.sum(np.maximum(-g_rec, 0.0)) / max(float(np.sum(np.abs(g_rec))), 1e-12))
    in_lcfs_w = lcfs_mask_flat[wall_mask_flat]
    pos_total = float(np.sum(np.maximum(g_rec, 0.0)))
    out_lcfs_frac = (
        float(np.sum(np.maximum(g_rec[~in_lcfs_w], 0.0)) / pos_total) if pos_total > 1e-12 else float("nan")
    )
    vol_int = float(np.sum(grid.nodevol.ravel()[wall_mask_flat] * g_rec))

    eps_2d = np.zeros(grid.size, dtype=np.float64)
    eps_2d[wall_mask_flat] = g_rec
    return {
        "valid": True,
        "n_chords": int(fin.sum()),
        "rel_forward_residual": rel_residual,
        "negative_emissivity_frac": neg_frac,
        "quality_ok": bool(rel_residual <= TOMO_MAX_REL_RESIDUAL and neg_frac <= TOMO_MAX_NEGATIVE_FRAC),
        "outside_lcfs_emissivity_frac": _safe_float(out_lcfs_frac),
        "chi2_final": _safe_float(stats["chi"][-1]),
        "logalpha_final": _safe_float(stats["logalpha"][-1]),
        "volume_integrated_total": vol_int,
        "eps_2d": eps_2d.reshape(grid.shape),
        "forward_pred": pred,
    }


def run_gate3_tomotok_tomography(
    shot_ctx: dict[str, Any],
    sample_times: np.ndarray,
) -> dict[str, Any]:
    """Gate 3: 2D Bolometer & 50 kHz SXR Tomography via Tomotok MFR with exact L2 chords."""
    compute_iso_dmats, sparse_line, RegularGrid, _ = _import_tomotok()

    root = shot_ctx["l2_root"]
    t_grid = shot_ctx["t_grid"]
    k0 = int(shot_ctx["k0"])
    sl = slice(k0, len(t_grid))

    wr = np.asarray(root["wall/limiter_r"][:], dtype=np.float64)
    wz = np.asarray(root["wall/limiter_z"][:], dtype=np.float64)
    eq = root["equilibrium"]
    eq_t = eq["time"][:]

    # Each camera runs only when its L2 group exists (20% of sampled shots lack the
    # bolometer group, measured 2026-12-07) and has at least 4 live chords.
    bolo_geo = _load_real_mast_bolo_geometry(root) if "bolometer" in root else None
    has_bolo = bolo_geo is not None and bolo_geo["n_poloidal_live"] >= 4
    has_sxr = "soft_x_rays" in root
    has_ro_bolo_2d = has_bolo and shot_ctx.get("rollout_bolometer_power_2d") is not None
    has_ro_sxr_2d = (
        has_sxr
        and shot_ctx.get("rollout_sxr_upper_2d") is not None
        and shot_ctx.get("rollout_sxr_lower_2d") is not None
    )
    bolo_gt_runs: list[dict[str, Any]] = []
    bolo_ro_runs: list[dict[str, Any]] = []
    bolo_2d_corrs: list[float] = []
    sxr_gt_runs: list[dict[str, Any]] = []
    sxr_ro_runs: list[dict[str, Any]] = []
    sxr_2d_corrs: list[float] = []
    last_gt_bolo_eps: np.ndarray | None = None
    last_gt_bolo_pred: np.ndarray | None = None
    bolo_inwall_len_m: np.ndarray | None = None
    grid_b = grid_s = None
    wall_flat_b = wall_flat_s = None
    sxr_geo: dict[str, Any] | None = None

    if has_bolo:
        # 3A. Bolometer 2D MFR Tomography (real poloidal fan chords)
        grid_b = RegularGrid(24, 36, (0.18, 1.92), (-1.85, 1.85))
        wall_mask_b = grid_b.is_inside(wr, wz)
        wall_flat_b = wall_mask_b.ravel()
        gmat_b_full = sparse_line(
            bolo_geo["starts_xyz"], bolo_geo["ends_xyz"], grid_b, step=2e-3, rmin=MAST_CENTER_COLUMN_RMIN_M
        )
        gmat_b_wall = gmat_b_full[:, wall_flat_b].tocsr()
        # Path length of each chord inside the wall polygon as tomotok sees it (pixelated)
        bolo_inwall_len_m = np.asarray(gmat_b_wall.sum(axis=1), dtype=np.float64).ravel()
        dmats_b = compute_iso_dmats(grid_b, derivatives=[1, 2], mask=wall_mask_b)

        b_grp = root["bolometer"]
        b_t = b_grp["time"][:]
        live_b = bolo_geo["live_indices"]
        for tv in sample_times:
            ib = int(np.argmin(np.abs(b_t - tv)))
            ie = int(np.argmin(np.abs(eq_t - tv)))
            lr, lz = eq["lcfs_r"][:, ie], eq["lcfs_z"][:, ie]
            ml = np.isfinite(lr) & np.isfinite(lz)
            if int(ml.sum()) < 4:
                continue
            lcfs_flat_b = grid_b.is_inside(lr[ml], lz[ml]).ravel()

            sig_gt = np.asarray(b_grp["power"][live_b, ib], dtype=np.float64)
            res_gt = run_tomotok_mfr_inversion(sig_gt, gmat_b_wall, dmats_b, grid_b, wall_flat_b, lcfs_flat_b)
            if res_gt.get("valid"):
                res_gt["l2_power_radiated_total_mw"] = float(b_grp["power_radiated_total"][ib]) / 1e6
                res_gt["tomo_power_radiated_mw"] = res_gt["volume_integrated_total"] / 1e6
                bolo_gt_runs.append(res_gt)
                last_gt_bolo_eps = res_gt["eps_2d"]
                last_gt_bolo_pred = res_gt["forward_pred"]

            if has_ro_bolo_2d:
                fi = int(np.argmin(np.abs(t_grid - tv)))
                sig_ro = np.asarray(shot_ctx["rollout_bolometer_power_2d"][fi, live_b], dtype=np.float64)
                res_ro = run_tomotok_mfr_inversion(sig_ro, gmat_b_wall, dmats_b, grid_b, wall_flat_b, lcfs_flat_b)
                if res_ro.get("valid"):
                    res_ro["tomo_power_radiated_mw"] = res_ro["volume_integrated_total"] / 1e6
                    bolo_ro_runs.append(res_ro)
                    if res_gt.get("valid"):
                        c2 = _pearson(res_ro["eps_2d"][wall_mask_b], res_gt["eps_2d"][wall_mask_b])
                        if c2 is not None:
                            bolo_2d_corrs.append(c2)

    if has_sxr:
        # 3B. 50 kHz SXR Upper + Lower 2D MFR Tomography (32 real horizontal chords)
        sxr_geo = _load_real_mast_sxr_geometry(root)
        grid_s = RegularGrid(24, 30, (0.18, 1.65), (-1.35, 1.35))
        wall_mask_s = grid_s.is_inside(wr, wz)
        wall_flat_s = wall_mask_s.ravel()
        gmat_s_full = sparse_line(
            sxr_geo["starts_xyz"], sxr_geo["ends_xyz"], grid_s, step=2e-3, rmin=MAST_CENTER_COLUMN_RMIN_M
        )
        gmat_s_wall = gmat_s_full[:, wall_flat_s].tocsr()
        dmats_s = compute_iso_dmats(grid_s, derivatives=[1, 2], mask=wall_mask_s)

        s_grp = root["soft_x_rays"]
        s_t = s_grp["time"][:]
        for tv in sample_times:
            ie = int(np.argmin(np.abs(eq_t - tv)))
            lr, lz = eq["lcfs_r"][:, ie], eq["lcfs_z"][:, ie]
            ml = np.isfinite(lr) & np.isfinite(lz)
            if int(ml.sum()) < 4:
                continue
            lcfs_flat_s = grid_s.is_inside(lr[ml], lz[ml]).ravel()

            # 5 ms frame average matching IGNITE dt=5 ms
            i0 = int(np.searchsorted(s_t, tv - 0.0025))
            i1 = int(np.searchsorted(s_t, tv + 0.0025))
            if i1 <= i0:
                continue
            cam_means = {
                cam: _safe_nanmean_axis1(np.asarray(s_grp[cam][:, i0:i1], dtype=np.float64))
                for cam in ("horizontal_cam_upper", "horizontal_cam_lower")
            }
            sig_s_gt = np.array([cam_means[cam][ch] for cam, ch in sxr_geo["cam_ch_pairs"]], dtype=np.float64)
            res_s_gt = run_tomotok_mfr_inversion(sig_s_gt, gmat_s_wall, dmats_s, grid_s, wall_flat_s, lcfs_flat_s)
            if res_s_gt.get("valid"):
                sxr_gt_runs.append(res_s_gt)

            if has_ro_sxr_2d:
                fi = int(np.argmin(np.abs(t_grid - tv)))
                ro_cam = {
                    "horizontal_cam_upper": np.asarray(shot_ctx["rollout_sxr_upper_2d"][fi], dtype=np.float64),
                    "horizontal_cam_lower": np.asarray(shot_ctx["rollout_sxr_lower_2d"][fi], dtype=np.float64),
                }
                sig_s_ro = np.array([ro_cam[cam][ch] for cam, ch in sxr_geo["cam_ch_pairs"]], dtype=np.float64)
                res_s_ro = run_tomotok_mfr_inversion(sig_s_ro, gmat_s_wall, dmats_s, grid_s, wall_flat_s, lcfs_flat_s)
                if res_s_ro.get("valid"):
                    sxr_ro_runs.append(res_s_ro)
                    if res_s_gt.get("valid"):
                        c2 = _pearson(res_s_ro["eps_2d"][wall_mask_s], res_s_gt["eps_2d"][wall_mask_s])
                        if c2 is not None:
                            sxr_2d_corrs.append(c2)

    def _agg_tomo(runs: list[dict[str, Any]], include_prad: bool = False) -> dict[str, Any]:
        if not runs:
            return {"n_frames_inverted": 0}
        out = {
            "n_frames_inverted": len(runs),
            "frac_frames_quality_ok": _safe_float(np.mean([float(r["quality_ok"]) for r in runs])),
            "mean_rel_forward_residual": _nanstat("mean", [r["rel_forward_residual"] for r in runs]),
            "mean_negative_emissivity_frac": _nanstat("mean", [r["negative_emissivity_frac"] for r in runs]),
            "mean_outside_lcfs_emissivity_frac": _nanstat(
                "mean", [np.nan if r["outside_lcfs_emissivity_frac"] is None else r["outside_lcfs_emissivity_frac"] for r in runs]
            ),
            "mean_chi2": _nanstat("mean", [np.nan if r["chi2_final"] is None else r["chi2_final"] for r in runs]),
        }
        if include_prad:
            out["mean_tomo_P_rad_mw"] = _nanstat("mean", [r["tomo_power_radiated_mw"] for r in runs])
            if "l2_power_radiated_total_mw" in runs[0]:
                out["mean_l2_P_rad_total_mw"] = _nanstat("mean", [r["l2_power_radiated_total_mw"] for r in runs])
                ratios = [
                    r["tomo_power_radiated_mw"] / r["l2_power_radiated_total_mw"]
                    for r in runs
                    if r["l2_power_radiated_total_mw"] > 1e-3
                ]
                out["median_tomo_to_l2_P_rad_ratio"] = _nanstat("median", ratios)
        return out

    # 3C. 1D summary comparison on bundle Bolometer P_rad & SXR Upper/Lower traces
    summary_1d: dict[str, Any] = {}
    if shot_ctx.get("gt_p_rad_w") is not None and shot_ctx.get("ro_p_rad_w") is not None:
        g_p, r_p = shot_ctx["gt_p_rad_w"][sl], shot_ctx["ro_p_rad_w"][sl]
        summary_1d["bolometer_total_p_rad_nrmse"] = _nrmse(r_p, g_p)
        summary_1d["bolometer_total_p_rad_pearson_r"] = _pearson(r_p, g_p)
    if shot_ctx.get("gt_sxr_upper_1d") is not None and shot_ctx.get("ro_sxr_upper_1d") is not None:
        g_u, r_u = shot_ctx["gt_sxr_upper_1d"][sl], shot_ctx["ro_sxr_upper_1d"][sl]
        summary_1d["sxr_upper_1d_nrmse"] = _nrmse(r_u, g_u)
        summary_1d["sxr_upper_1d_pearson_r"] = _pearson(r_u, g_u)
    if shot_ctx.get("gt_sxr_lower_1d") is not None and shot_ctx.get("ro_sxr_lower_1d") is not None:
        g_l, r_l = shot_ctx["gt_sxr_lower_1d"][sl], shot_ctx["ro_sxr_lower_1d"][sl]
        summary_1d["sxr_lower_1d_nrmse"] = _nrmse(r_l, g_l)
        summary_1d["sxr_lower_1d_pearson_r"] = _pearson(r_l, g_l)

    return {
        "solver": "tomotok (MFR + RegularGrid + sparse_line) with exact FAIR-MAST L2 chords & wall/LCFS",
        "rollout_tomo_mode": (
            "full_multichord_gt_vs_rollout"
            if (has_ro_bolo_2d or has_ro_sxr_2d)
            else "1d_summary_trace_only_multichord_not_in_bundle"
        ),
        "bolometer": ({
            "available": True,
            "geometry_source": "FAIR-MAST L2 bolometer first_point/second_point (channel_type==0, validity==1)",
            "n_live_poloidal_chords": bolo_geo["n_poloidal_live"],
            "geometry_note": (
                "single poloidal fan: the 2D emissivity shape is regularizer-dominated; the "
                "volume-integrated P_rad is the constrained quantity"
            ),
            "grid_shape_nz_nr": list(grid_b.shape),
            "n_wall_pixels": int(wall_flat_b.sum()),
            "gt_mfr": _agg_tomo(bolo_gt_runs, include_prad=True),
            "rollout_mfr": _agg_tomo(bolo_ro_runs, include_prad=True) if has_ro_bolo_2d else None,
            "mean_2d_emissivity_pearson_r": _safe_float(np.mean(bolo_2d_corrs)) if bolo_2d_corrs else None,
        } if has_bolo else {"available": False, "reason": "no_l2_bolometer_or_lt_4_live_chords"}),
        "sxr_horizontal_upper_lower": ({
            "available": True,
            "geometry_source": "FAIR-MAST L2 soft_x_rays horizontal_cam_{upper,lower} origin/endpoint (ch 2..17)",
            "n_live_chords": sxr_geo["n_chords_live"],
            "units": "uncalibrated V (relative emissivity; per-channel gains and filters not applied)",
            "emissivity_is_relative": True,
            "grid_shape_nz_nr": list(grid_s.shape),
            "n_wall_pixels": int(wall_flat_s.sum()),
            "gt_mfr": _agg_tomo(sxr_gt_runs, include_prad=False),
            "rollout_mfr": _agg_tomo(sxr_ro_runs, include_prad=False) if has_ro_sxr_2d else None,
            "mean_2d_emissivity_pearson_r": _safe_float(np.mean(sxr_2d_corrs)) if sxr_2d_corrs else None,
        } if has_sxr else {"available": False, "reason": "no_l2_soft_x_rays"}),
        "bundle_1d_trace_comparison": summary_1d,
        "_bolo_geo": bolo_geo,
        "_grid_b": grid_b,
        "_last_gt_bolo_eps": last_gt_bolo_eps,
        "_last_gt_bolo_pred": last_gt_bolo_pred,
        "_bolo_inwall_len_m": bolo_inwall_len_m,
    }


# ---------------------------------------------------------------------------
# Gate 4: 1.5D Core Transport (TORAX 2.0 JAX CPU with Real MAST EFIT EQDSK)
# ---------------------------------------------------------------------------


def build_mast_cocos11_eqdsk(eq_grp: zarr.Group, idx: int) -> dict[str, Any]:
    """Convert a FAIR-MAST L2 EFIT time slice to a verified COCOS-11 EQDSK dict for TORAX 2.0.

    Key verified transformations:
      1. FAIR-MAST ``psi`` has dims ``(z, major_radius, time)`` in ``Wb/rad`` ->
         transpose to ``(R, Z)`` and scale by ``-2*pi`` so ``psibdry > psimag`` in ``Wb``.
      2. FAIR-MAST ``f`` is negative (MAST ``B_phi < 0``) -> ``abs(f)`` for TORAX COCOS-11.
      3. FAIR-MAST ``q`` is a midplane ``q(R)`` array, NOT ``q(psi_norm)`` -> compute exact
         self-consistent ``q(psi_norm) = (F / 2*pi) * oint dl / (R^2 B_p)`` from ``psi(R, Z)``
         so TORAX's toroidal flux ``Phi`` and plasma volume match EFIT to <10% and ``Ip`` to <1%.
    """
    R = np.asarray(eq_grp["major_radius"][:], dtype=np.float64)
    Z = np.asarray(eq_grp["z"][:], dtype=np.float64)
    psi_11 = -2.0 * math.pi * np.asarray(eq_grp["psi"][:, :, idx], dtype=np.float64).T
    psimag = float(-2.0 * math.pi * eq_grp["psi_axis"][idx])
    psibdry = float(-2.0 * math.pi * eq_grp["psi_boundary"][idx])
    if psimag > psibdry:
        psi_11, psimag, psibdry = -psi_11, -psimag, -psibdry

    fpol = np.abs(np.asarray(eq_grp["f"][:, idx], dtype=np.float64))
    pprime = -np.asarray(eq_grp["dpressure_dpsi"][:, idx], dtype=np.float64) / (2.0 * math.pi)
    ffprime = -np.asarray(eq_grp["f_df_dpsi"][:, idx], dtype=np.float64) / (2.0 * math.pi)
    lcfs_r = np.asarray(eq_grp["lcfs_r"][:, idx], dtype=np.float64)
    lcfs_z = np.asarray(eq_grp["lcfs_z"][:, idx], dtype=np.float64)
    m_b = np.isfinite(lcfs_r) & np.isfinite(lcfs_z)
    xb, zb = lcfs_r[m_b], lcfs_z[m_b]
    Rax = float(eq_grp["magnetic_axis_r"][idx])
    Zax = float(eq_grp["magnetic_axis_z"][idx])

    # Compute exact flux-surface q(psi_norm) from contour integral
    itp = scipy.interpolate.RectBivariateSpline(R, Z, psi_11 - psimag, kx=3, ky=3, s=0)
    R2 = np.linspace(R[0], R[-1], 129)
    Z2 = np.linspace(Z[0], Z[-1], 129)
    X, Y = np.meshgrid(R2, Z2, indexing="ij")
    p2 = itp(R2, Z2)
    mask = (
        (X > xb.min() - 0.02) & (X < xb.max() + 0.02)
        & (Y > zb.min() - 0.02) & (Y < zb.max() + 0.02)
    )
    cg = contourpy.contour_generator(X, Y, np.ma.masked_where(~mask, p2))
    pn = np.asarray(eq_grp["psi_norm"][:], dtype=np.float64)
    q_comp = np.full(len(pn), np.nan, dtype=np.float64)
    for i in range(1, len(pn) - 1):
        lev = pn[i] * (psibdry - psimag)
        chosen = None
        for c in cg.create_contour(lev):
            if len(c) >= 4 and np.array_equal(c[0], c[-1]):
                poly = c[:-1]
                rs, zs = poly[:, 0], poly[:, 1]
                re, ze = np.roll(rs, -1), np.roll(zs, -1)
                st = (zs > Zax) != (ze > Zax)
                dz = np.where(st, ze - zs, 1.0)
                rc = rs + (re - rs) * (Zax - zs) / dz
                if int(np.sum(st & (Rax < rc))) % 2 == 1:
                    chosen = poly
                    break
        if chosen is not None and len(chosen) >= 12:
            xs, zs = chosen[:, 0], chosen[:, 1]
            seg = np.hypot(np.roll(xs, -1) - xs, np.roll(zs, -1) - zs)
            dl = 0.5 * (np.roll(seg, 1) + seg)
            gx = itp.ev(xs, zs, dx=1)
            gz = itp.ev(xs, zs, dy=1)
            bp = np.maximum(np.hypot(gx, gz) / (2.0 * math.pi * xs), 1e-6)
            q_comp[i] = (fpol[i] / (2.0 * math.pi)) * float(np.sum(dl / (xs**2 * bp)))

    fin = np.isfinite(q_comp)
    q_ax_efit = float(eq_grp["q_axis"][idx])
    q_comp[0] = q_ax_efit if (math.isfinite(q_ax_efit) and q_ax_efit > 0.3) else float(q_comp[fin][0])
    fin = np.isfinite(q_comp)
    qpsi = np.interp(pn, pn[fin], q_comp[fin])

    return {
        "nx": int(len(R)),
        "nz": int(len(Z)),
        "xdim": float(R[-1] - R[0]),
        "zdim": float(Z[-1] - Z[0]),
        "xcentre": float(eq_grp["bvac_r"][idx]),
        "bcentre": float(abs(eq_grp["bvac_val"][idx])),
        "xgrid1": float(R[0]),
        "zmid": float(0.5 * (Z[0] + Z[-1])),
        "xmag": Rax,
        "zmag": Zax,
        "psimag": psimag,
        "psibdry": psibdry,
        "cplasma": float(abs(eq_grp["ip"][idx])),
        "fpol": fpol,
        "pprime": pprime,
        "ffprime": ffprime,
        "qpsi": qpsi,
        "xbdry": xb,
        "zbdry": zb,
        "psi": psi_11,
    }


def flattop_window(shot_ctx: Mapping[str, Any]) -> dict[str, Any]:
    """I_p flattop inside the rollout horizon: |I_p| >= FLATTOP_IP_FRACTION * pre-end peak.

    The peak is taken over [t(k0), t_plasma_end - 15 ms] so the current spike at a
    disruption quench (791 kA vs 665 kA on 28308) does not define the flattop.
    """
    root = shot_ctx["l2_root"]
    t_grid = shot_ctx["t_grid"]
    k0 = int(shot_ctx["k0"])
    try:
        sum_t = np.asarray(root["summary/time"][:], dtype=np.float64)
        ip = np.abs(np.asarray(root["summary/ip"][:], dtype=np.float64))
    except KeyError:
        return {"valid": False, "reason": "no_l2_summary_ip"}
    t_lo = float(t_grid[k0])
    t_hi = min(float(t_grid[-1]), float(shot_ctx["t_plasma_end_s"]) - 0.015)
    in_win = (sum_t >= t_lo) & (sum_t <= t_hi) & np.isfinite(ip)
    if not in_win.any():
        return {"valid": False, "reason": "no_ip_samples_in_rollout_horizon"}
    peak = float(np.max(ip[in_win]))
    flat = in_win & (ip >= FLATTOP_IP_FRACTION * peak)
    t_flat = sum_t[flat]
    return {
        "valid": True,
        "t_start_s": float(t_flat.min()),
        "t_end_s": float(t_flat.max()),
        "ip_peak_a": peak,
        "definition": f"|I_p| >= {FLATTOP_IP_FRACTION} * max|I_p| over [t(k0), t_plasma_end - 15 ms]",
    }


def run_gate4_torax_transport(
    shot_ctx: dict[str, Any],
    *,
    skip_torax: bool = False,
    n_profile_knots: int = 8,
) -> dict[str, Any]:
    """Gate 4: 1.5D TORAX 2.0 (JAX CPU) heat+current transport baseline with real MAST EFIT.

    Interpretive density / predictive heat and current (``evolve_density=False``):
    n_e(rho, t) is prescribed from GP fits of L2 Thomson across the window (so TORAX
    sees the measured future density), T_e, T_i and psi evolve from the measured
    profile at the flattop start under the L2 I_p(t) and P_NBI(t). Transport is
    uncalibrated Bohm-gyroBohm, so the run is a sanity-gated baseline, not a tuned
    predictive model. IGNITE-vs-TORAX numbers are reported only when
    ``baseline_valid`` (W_th <= 1.1 W_MHD and T_e0 within a factor 2 of measured).
    """
    if skip_torax:
        return {"status": "skipped_by_flag"}

    torax = _import_torax()

    t0_wall = time.time()
    root = shot_ctx["l2_root"]
    eq = root["equilibrium"]
    eq_t = np.asarray(eq["time"][:], dtype=np.float64)
    t_grid = shot_ctx["t_grid"]

    win = flattop_window(shot_ctx)
    if not win["valid"]:
        return {"status": "skipped_no_flattop", "reason": win["reason"]}
    t_start, t_end = win["t_start_s"], win["t_end_s"]
    if t_end - t_start < 0.05:
        return {"status": "skipped_short_flattop_window", "flattop": win}

    # Measured GT profile series in the window: initial condition + prescribed n_e(rho, t)
    series = [s for s in (_l2_radial_slice(root, float(tk)) for tk in np.linspace(t_start, t_end, n_profile_knots)) if s.get("valid")]
    if not series:
        return {"status": "skipped_no_valid_thomson_profile", "flattop": win}
    t_start = float(series[0]["time_s"])
    if t_end - t_start < 0.05:
        return {"status": "skipped_short_flattop_window", "flattop": win}

    t_mid = 0.5 * (t_start + t_end)
    idx_eq = int(np.argmin(np.abs(eq_t - t_mid)))
    eqdsk_dict = build_mast_cocos11_eqdsk(eq, idx_eq)
    last_surface_factor = 0.96

    t_knots = np.linspace(t_start, t_end, 12)
    ip_knots = np.maximum(np.abs(_l2_on(root, "summary/ip", t_knots)), 1.0e5)
    # Absent NBI data means no beam heating in the model (MAST ohmic shots have no NBI array).
    p_nbi_knots = np.maximum(np.nan_to_num(_l2_on(root, "summary/power_nbi", t_knots), nan=0.0), 1.0e4)
    p_rad_knots = _l2_on(root, "summary/power_radiated", t_knots)
    p_ohm_knots = _l2_on(root, "summary/power_ohm", t_knots)
    with np.errstate(invalid="ignore", divide="ignore"):
        frad_k = p_rad_knots / (p_nbi_knots + np.maximum(p_ohm_knots, 0.0))
    f_rad_l2 = _nanstat("median", frad_k)
    f_rad_med = float(np.clip(f_rad_l2 if f_rad_l2 is not None else 0.1, 0.05, 0.70))

    ip_map = {float(tk): float(iv) for tk, iv in zip(t_knots, ip_knots)}
    p_nbi_map = {float(tk): float(pv) for tk, pv in zip(t_knots, p_nbi_knots)}

    s0 = series[0]
    rg = np.asarray(s0["rho_grid"], dtype=np.float64)
    sub_idx = np.linspace(0, len(rg) - 1, 15, dtype=int)
    te_kev = np.clip(np.asarray(s0["te_profile_ev"], dtype=np.float64) * 1e-3, 0.02, 5.0)
    ti_kev = np.clip(np.asarray(s0["ti_profile_ev"], dtype=np.float64) * 1e-3, 0.02, 5.0)
    te_init = {float(rg[j]): float(te_kev[j]) for j in sub_idx}
    ti_init = {float(rg[j]): float(ti_kev[j]) for j in sub_idx}
    ne_tv: dict[float, dict[float, float]] = {}
    ne_bc_tv: dict[float, float] = {}
    for sr in series:
        ne_m3 = np.clip(np.asarray(sr["ne_profile_m3"], dtype=np.float64), 2.0e18, 1.5e20)
        ne_tv[float(sr["time_s"])] = {float(rg[j]): float(ne_m3[j]) for j in sub_idx}
        ne_bc_tv[float(sr["time_s"])] = float(ne_m3[sub_idx[-1]])

    cfg_dict = {
        "profile_conditions": {
            "I_p": ip_map,
            "I_p_source": "profile_conditions",
            "psi_source": "geometry",
            "T_e": {float(t_start): te_init},
            "T_i": {float(t_start): ti_init},
            "n_e": ne_tv,
            "T_e_right_bc": float(te_init[max(te_init.keys())]),
            "T_i_right_bc": float(ti_init[max(ti_init.keys())]),
            "n_e_right_bc": ne_bc_tv,
            "n_e_bar_is_f_GW": False,
            "normalize_n_e": False,
        },
        "plasma_composition": {"main_ion": "D", "Z_eff": 1.5},
        "geometry": {
            "model_name": "eqdsk",
            "eqdsk_data": eqdsk_dict,
            "n_rho": 25,
            "last_surface_factor": last_surface_factor,
            "trapped_fraction_source": "sauter",
        },
        "sources": {
            "ohmic": {},
            "ei_exchange": {},
            "bremsstrahlung": {},
            "impurity_radiation": {
                "model_name": "P_in_scaled_flat_profile",
                "fraction_P_heating": f_rad_med,
            },
            "generic_heat": {
                "P_total": p_nbi_map,
                "gaussian_location": 0.2,
                "gaussian_width": 0.35,
                "electron_heat_fraction": 0.45,
            },
        },
        "pedestal": {},
        "transport": {
            "core_transport_models": {"bohm_gyrobohm": {"model_name": "bohm_gyrobohm"}},
            "chi_min": 0.1,
            "chi_max": 100.0,
        },
        "neoclassical": {"bootstrap_current": {}},
        "numerics": {
            "evolve_current": True,
            "evolve_ion_heat": True,
            "evolve_electron_heat": True,
            "evolve_density": False,
        },
        "solver": {"solver_type": "newton_raphson", "use_pereverzev": True},
        "time_step_calculator": {
            "calculator_type": "fixed",
            "dt": 0.01,
            "t_initial": float(t_start),
            "t_final": float(t_end),
        },
    }

    prev_level = logging.getLogger().level
    logging.getLogger().setLevel(logging.ERROR)
    try:
        tcfg = torax.ToraxConfig.from_dict(cfg_dict)
        out = torax.run_simulation(tcfg, progress_bar=False)
    finally:
        logging.getLogger().setLevel(prev_level)

    dxr = out.simulation_output_to_xr()
    prof = dxr["profiles"].dataset
    scal = dxr["scalars"].dataset
    t_sim = np.asarray(prof.time.values, dtype=np.float64)
    idx_mid_sim = int(np.argmin(np.abs(t_sim - float(eq_t[idx_eq]))))
    te0_torax_ev = np.asarray(prof.T_e.values[:, 0], dtype=np.float64) * 1e3
    ti0_torax_ev = np.asarray(prof.T_i.values[:, 0], dtype=np.float64) * 1e3
    wth_torax_kj = np.asarray(scal.W_thermal_total.values, dtype=np.float64) / 1e3

    # Measured references on the TORAX time grid, same definition as TORAX (GP value at rho=0)
    ts_s = np.asarray([s["time_s"] for s in series], dtype=np.float64)
    gt_te0_gp = _interp_1d_safe(ts_s, [s["te_core_ev"] for s in series], t_sim)
    cx_ok = [s["ti_source"] == "cxrs_gp" for s in series]
    gt_ti0_gp = (
        _interp_1d_safe(ts_s[cx_ok], [s["ti_core_ev"] for s, ok in zip(series, cx_ok) if ok], t_sim)
        if sum(cx_ok) >= 2 else None
    )
    gt_wth_1d_kj = _interp_1d_safe(ts_s, [s["W_th_1d_kj"] for s in series], t_sim)
    wmhd_sim_kj = _interp_1d_safe(eq_t, eq["plasma_energy"][:], t_sim) / 1e3

    # Geometry check at matched surfaces: TORAX's boundary is psi_N = last_surface_factor of
    # EFIT's, and its q95 sits at psi_N = 0.95 * last_surface_factor of the EFIT flux.
    pn = np.asarray(eq["psi_norm"][:], dtype=np.float64)
    vol_efit_lsf = float(np.interp(last_surface_factor, pn, np.asarray(eq["volume_psi"][:, idx_eq], dtype=np.float64)))
    q_efit_matched = float(np.interp(0.95 * last_surface_factor, pn, eqdsk_dict["qpsi"]))

    # Sanity gate for using TORAX as a comparator
    wth_mean = _nanstat("mean", wth_torax_kj)
    wmhd_mean = _nanstat("mean", wmhd_sim_kj)
    w_ratio = None if (wth_mean is None or not wmhd_mean) else wth_mean / max(wmhd_mean, 1.0)
    te_ratio = None
    m_te = np.isfinite(te0_torax_ev) & np.isfinite(gt_te0_gp)
    if m_te.any():
        te_ratio = float(np.mean(te0_torax_ev[m_te]) / max(float(np.mean(gt_te0_gp[m_te])), 1.0))
    checks = {
        "W_th_torax_over_W_mhd": _safe_float(w_ratio),
        "W_th_le_W_mhd": bool(w_ratio is not None and w_ratio <= TORAX_MAX_W_TH_OVER_W_MHD),
        "te0_torax_over_measured": _safe_float(te_ratio),
        "te0_within_factor": bool(te_ratio is not None and 1.0 / TORAX_MAX_TE0_FACTOR <= te_ratio <= TORAX_MAX_TE0_FACTOR),
    }
    baseline_valid = checks["W_th_le_W_mhd"] and checks["te0_within_factor"]

    # IGNITE vs its own GT trace (hero-bundle core definition) on the TORAX time grid
    gt_te_tr = _interp_1d_safe(t_grid, shot_ctx["gt_te_core_ev"], t_sim) if shot_ctx.get("gt_te_core_ev") is not None else None
    ro_te_tr = _interp_1d_safe(t_grid, shot_ctx["ro_te_core_ev"], t_sim) if shot_ctx.get("ro_te_core_ev") is not None else None

    torax_vs_measured = {
        "te0_nrmse_vs_gp_axis": _nrmse(te0_torax_ev, gt_te0_gp),
        "te0_pearson_vs_gp_axis": _pearson(te0_torax_ev, gt_te0_gp),
        "ti0_nrmse_vs_cxrs_gp_axis": _nrmse(ti0_torax_ev, gt_ti0_gp) if gt_ti0_gp is not None else None,
        "te0_mean_torax_ev": _nanstat("mean", te0_torax_ev),
        "te0_mean_measured_gp_ev": _nanstat("mean", gt_te0_gp),
        "ti0_mean_torax_ev": _nanstat("mean", ti0_torax_ev),
        "ti0_mean_measured_cxrs_gp_ev": _nanstat("mean", gt_ti0_gp) if gt_ti0_gp is not None else None,
        "W_th_mean_torax_kj": wth_mean,
        "W_th_1d_mean_measured_kj": _nanstat("mean", gt_wth_1d_kj),
        "W_mhd_mean_efit_kj": wmhd_mean,
        "tau_E_torax_median_ms": None if _nanstat("median", scal.tau_E.values) is None else _nanstat("median", scal.tau_E.values) * 1e3,
    }
    ignite_vs_gt_trace = {
        "te_core_nrmse": _nrmse(ro_te_tr, gt_te_tr) if (ro_te_tr is not None and gt_te_tr is not None) else None,
        "te_core_pearson": _pearson(ro_te_tr, gt_te_tr) if (ro_te_tr is not None and gt_te_tr is not None) else None,
        "te_core_definition": "hero-bundle trace: p90 over Thomson channels 35..84",
    }

    return {
        "status": "completed",
        "solver": (
            f"torax=={importlib.metadata.version('torax')} (JAX CPU, uncalibrated Bohm-gyroBohm, "
            "prescribed L2 GP n_e(rho,t), Ohmic + generic NBI heat + flat P_rad sink)"
        ),
        "density_mode": "prescribed_from_l2_thomson_gp (TORAX sees the measured future density)",
        "wall_time_s": round(time.time() - t0_wall, 2),
        "flattop": win,
        "window_s": [round(t_start, 4), round(t_end, 4)],
        "n_steps": int(len(t_sim)),
        "n_profile_knots_valid": len(series),
        "prescribed_f_rad_sink": round(f_rad_med, 3),
        "f_rad_sink_source": "l2_summary_median" if f_rad_l2 is not None else "default_0.1_no_l2_power_radiated",
        "eqdsk_cocos11_verification": {
            "efit_time_s": round(float(eq_t[idx_eq]), 4),
            "last_surface_factor": last_surface_factor,
            "R_major_efit_m": round(float(eq["geometric_axis_r"][idx_eq]), 4),
            "R_major_torax_m": round(float(scal.R_major.values[idx_mid_sim]), 4),
            "a_minor_efit_m": round(float(eq["minor_radius"][idx_eq]), 4),
            "a_minor_torax_m": round(float(scal.a_minor.values[idx_mid_sim]), 4),
            "volume_efit_at_lsf_m3": round(vol_efit_lsf, 3),
            "volume_efit_lcfs_m3": round(float(eq["volume"][idx_eq]), 3),
            "volume_torax_m3": round(float(prof.volume.values[idx_mid_sim, -1]), 3),
            "Ip_efit_ka": round(float(abs(eq["ip"][idx_eq])) / 1e3, 1),
            "Ip_torax_at_efit_t_ka": round(float(scal.I_p.values[idx_mid_sim]) / 1e3, 1),
            "q95_efit_lcfs": round(float(eq["q95"][idx_eq]), 2),
            "q_efit_at_matched_psi_n": round(q_efit_matched, 2),
            "q95_torax": round(float(scal.q95.values[idx_mid_sim]), 2),
        },
        "sanity_checks": checks,
        "baseline_valid": baseline_valid,
        "torax_vs_measured": torax_vs_measured,
        "ignite_vs_gt_trace": ignite_vs_gt_trace,
        # Head-to-head only when TORAX is a physically sane baseline.
        "head_to_head": (
            {
                "ignite_te_core_nrmse": ignite_vs_gt_trace["te_core_nrmse"],
                "torax_te0_nrmse": torax_vs_measured["te0_nrmse_vs_gp_axis"],
                "note": "each against its matched GT definition; TORAX is given the measured n_e(rho, t)",
            }
            if baseline_valid else None
        ),
    }


# ---------------------------------------------------------------------------
# Gate 5: 3D Ray-Tracing (CHERAB/Raysect), InDiCA LOS Cross-Check & Specs
# ---------------------------------------------------------------------------


def run_gate5_raytracing_and_adapters(
    shot_ctx: dict[str, Any],
    gate3_out: dict[str, Any],
) -> dict[str, Any]:
    """Gate 5: raysect wall-hit chord check, InDiCA LOS smoke test, and integration specs.

    Neither check evaluates the rollout, and no CHERAB plasma emission model is run.
    raysect gives the distance from each bolometer chord origin to the revolved limiter
    wall; it is compared with the in-wall path length of tomotok's geometry matrix
    (agreement 1.4-4.5 cm on 28308, pixel 7 x 10 cm, measured 2026-12-07). The L2
    ``second_point`` lies on the machine axis (R = 0), so it only sets the direction.
    The last GT emissivity is also re-integrated along the wall-truncated chord as a
    self-consistency check (same emissivity, same pixel grid).
    """
    root = shot_ctx["l2_root"]
    bolo_geo = gate3_out["_bolo_geo"]
    grid_b = gate3_out["_grid_b"]
    eps_2d = gate3_out["_last_gt_bolo_eps"]
    tomo_pred = gate3_out["_last_gt_bolo_pred"]

    starts = bolo_geo["starts_xyz"]
    ends = bolo_geo["ends_xyz"]
    wr = np.asarray(root["wall/limiter_r"][:], dtype=np.float64)
    wz = np.asarray(root["wall/limiter_z"][:], dtype=np.float64)

    # 5A. raysect: revolved MAST limiter wall, first wall hit along each bolometer chord
    raysect_res: dict[str, Any] = {"status": "unavailable"}
    try:
        from raysect.optical import Point3D, Ray, World
        from raysect.optical.material import AbsorbingSurface
        from raysect.primitive import mesh

        n_phi = 72
        phis = np.linspace(0.0, 2.0 * math.pi, n_phi, endpoint=False)
        n_p = len(wr)
        verts = [
            [float(wr[ir] * math.cos(phi)), float(wr[ir] * math.sin(phi)), float(wz[ir])]
            for phi in phis
            for ir in range(n_p)
        ]
        tris = []
        for ip in range(n_phi):
            ip_n = (ip + 1) % n_phi
            for ir in range(n_p):
                ir_n = (ir + 1) % n_p
                v00, v01 = ip * n_p + ir, ip * n_p + ir_n
                v10, v11 = ip_n * n_p + ir, ip_n * n_p + ir_n
                tris.append([v00, v10, v11])
                tris.append([v00, v11, v01])

        world = World()
        _ = mesh.Mesh(vertices=verts, triangles=tris, material=AbsorbingSurface(), parent=world)

        hit_dists = []
        ray_line_integrals = []
        for i in range(len(starts)):
            orig = Point3D(float(starts[i, 0]), float(starts[i, 1]), float(starts[i, 2]))
            dest = Point3D(float(ends[i, 0]), float(ends[i, 1]), float(ends[i, 2]))
            direction = orig.vector_to(dest).normalise()
            hit = world.hit(Ray(origin=orig, direction=direction))
            dist = float(hit.ray_distance) if hit is not None else float("nan")
            hit_dists.append(dist)

            # Re-integrate the Tomotok 2D emissivity along the wall-truncated chord (self-consistency)
            if eps_2d is not None and math.isfinite(dist) and dist > 0.0:
                n_s = 600
                s_vals = np.linspace(0.0, dist, n_s)
                dx, dy, dz = float(direction.x), float(direction.y), float(direction.z)
                xs = starts[i, 0] + s_vals * dx
                ys = starts[i, 1] + s_vals * dy
                zs = starts[i, 2] + s_vals * dz
                rs = np.hypot(xs, ys)
                ir_idx = np.searchsorted(grid_b.r_border, rs) - 1
                iz_idx = np.searchsorted(grid_b.z_border, zs) - 1
                ok = (ir_idx >= 0) & (ir_idx < grid_b.nr) & (iz_idx >= 0) & (iz_idx < grid_b.nz)
                vals = np.zeros(n_s, dtype=np.float64)
                vals[ok] = eps_2d[iz_idx[ok], ir_idx[ok]]
                ray_line_integrals.append(float(np.trapezoid(vals, s_vals)))
            else:
                ray_line_integrals.append(float("nan"))

        hit_arr = np.asarray(hit_dists, dtype=np.float64)
        ray_arr = np.asarray(ray_line_integrals, dtype=np.float64)
        # tomotok in-wall chord length vs raysect wall-hit distance (geometry consistency)
        inwall = gate3_out.get("_bolo_inwall_len_m")
        len_diff = (
            np.abs(np.asarray(inwall, dtype=np.float64) - hit_arr)
            if inwall is not None and len(inwall) == len(hit_arr) else np.full(len(hit_arr), np.nan)
        )
        xcheck_rel_diff = None
        xcheck_corr = None
        if tomo_pred is not None and len(tomo_pred) == len(ray_arr):
            m_ok = np.isfinite(ray_arr) & np.isfinite(tomo_pred)
            if int(m_ok.sum()) >= 4:
                xcheck_rel_diff = float(
                    np.linalg.norm(ray_arr[m_ok] - tomo_pred[m_ok])
                    / max(float(np.linalg.norm(tomo_pred[m_ok])), 1e-12)
                )
                xcheck_corr = _pearson(ray_arr[m_ok], tomo_pred[m_ok])

        raysect_res = {
            "status": "completed",
            "cherab_used": False,
            "evaluates_rollout": False,
            "mesh_vertices": len(verts),
            "mesh_triangles": len(tris),
            "bolometer_chords_hit_wall": f"{int(np.isfinite(hit_arr).sum())}/{len(hit_arr)}",
            "chord_length_min_m": _nanstat("min", hit_arr),
            "chord_length_max_m": _nanstat("max", hit_arr),
            "tomotok_inwall_length_vs_wall_hit_median_abs_diff_m": _nanstat("median", len_diff),
            "tomotok_inwall_length_vs_wall_hit_max_abs_diff_m": _nanstat("max", len_diff),
            "tomotok_selfconsistency_kind": "same emissivity, same pixel grid, wall-truncated chord",
            "tomotok_selfconsistency_rel_diff": _safe_float(xcheck_rel_diff),
            "tomotok_selfconsistency_pearson_r": _safe_float(xcheck_corr),
        }
    except Exception as exc:
        raysect_res = {"status": "error", "error": str(exc)}

    # 5B. InDiCA LineOfSightTransform built on the real MAST bolometer chords (smoke test)
    indica_res: dict[str, Any] = {"status": "unavailable"}
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            from indica.converters import LineOfSightTransform

        dirs = ends - starts
        norms = np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-12)
        u_dirs = dirs / norms
        los = LineOfSightTransform(
            starts[:, 0], starts[:, 1], starts[:, 2],
            u_dirs[:, 0], u_dirs[:, 1], u_dirs[:, 2],
            name="mast_abm_poloidal",
            machine_dimensions=((0.18, 1.92), (-1.90, 1.90)),
            dl=0.01,
        )
        los_r = np.asarray(los.R.values, dtype=np.float64)
        los_z = np.asarray(los.z.values, dtype=np.float64)
        indica_res = {
            "status": "smoke_test_los_constructed",
            "compares_physics": False,
            "evaluates_rollout": False,
            "n_chords": int(starts.shape[0]),
            "los_grid_shape": list(los_r.shape),
            "R_range_m": [_safe_float(np.nanmin(los_r)), _safe_float(np.nanmax(los_r))],
            "Z_range_m": [_safe_float(np.nanmin(los_z)), _safe_float(np.nanmax(los_z))],
        }
    except Exception as exc:
        indica_res = {"status": "error", "error": str(exc)}

    # 5C. Honest integration specs for tools needing external MAST CAD / ADAS / Fortran / HDF5-dev
    integration_specs = {
        "cherab_calcam_visible_camera": {
            "status": "needs_external_mast_cad_ccc_openadas",
            "installed_packages": ["cherab==1.6.0", "raysect==0.9.1", "calcam==2.19.0"],
            "missing_external_assets": [
                "MAST 3D first-wall & divertor CAD mesh (.rsm / .stl, e.g. cherab_mast)",
                "Calcam visible camera calibration file (.ccc) for MAST rgb/rbb viewports",
                "OPEN-ADAS adf11/adf15 atomic files (D-alpha PEC, C-III line emission)",
            ],
            "adapter_contract": (
                "Load calcam.Calibration('<mast_rgb>.ccc') -> extract pinhole/ray directions -> "
                "build cherab.core.Plasma from EFIT psi(R,Z) + Thomson Te/ne + OPEN-ADAS -> "
                "render synthetic RGB/D-alpha image via raysect PinholeCamera & score PSNR/SSIM vs IGNITE camera_rgb."
            ),
        },
        "indica_bda": {
            "status": "needs_mast_reader_config_and_openadas",
            "installed_packages": ["indica==0.1.26"],
            "missing_external_assets": [
                "MAST instrument calibration & reader config (indica ships JET/ST40 configs only)",
                "OPEN-ADAS adf11/adf15 files for Carbon/Deuterium (only Argon Data_Argon bundled)",
            ],
        },
        "aurorafusion": {
            "status": "blocked_on_aarch64_missing_gfortran",
            "root_cause": (
                "aurorafusion==3.0.6 has no aarch64 wheel; compiling aurora/{grids,impden,main,math}.f90 "
                "requires gfortran (absent on node13) and scikit-build-core<0.8, plus OPEN-ADAS adf11 files."
            ),
            "setup_command_when_gfortran_available": (
                "apt-get install -y gfortran && uv pip install 'scikit-build-core<0.8' && "
                "uv pip install --no-build-isolation --no-deps aurorafusion"
            ),
        },
        "ascot5": {
            "status": "blocked_on_aarch64_missing_libhdf5_dev",
            "root_cause": (
                "C orbit-following solver libascot.so requires h5cc / libhdf5-dev (hdf5.h absent on node13), "
                "plus MAST 3D wall and NBI injector geometry specs (SS/SW beamlines)."
            ),
            "setup_command_when_hdf5_dev_available": (
                "apt-get install -y libhdf5-dev && git clone https://github.com/ascot4fusion/ascot5.git && "
                "make -C ascot5/src libascot -j && uv pip install ./ascot5"
            ),
        },
    }

    return {
        "raysect_wall_chord_check": raysect_res,
        "indica_los_transform": indica_res,
        "external_data_and_blocked_specs": integration_specs,
    }


# ---------------------------------------------------------------------------
# Input loading (supports hero bundle .pt, rich decoded .pt, or v4_eval_rollout dir)
# ---------------------------------------------------------------------------


def _load_input_shots(
    input_path: Path,
    *,
    level2_dir: Path,
    cache_dir: Path,
    shots_filter: set[int] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Load rollout bundle or v4_eval_rollout directory into unified per-shot contexts."""
    resolved_pt: Path | None = None
    scorecard_meta: dict[str, Any] = {}

    if input_path.is_dir():
        for cand_name in (
            "decoded_rollouts.pt",
            "rollout_bundle.pt",
            "hero_rollout_bundle.pt",
            "raw_final_3k_bundle.pt",
        ):
            cand = input_path / cand_name
            if cand.exists():
                resolved_pt = cand
                break
        if resolved_pt is None:
            pts = sorted(input_path.glob("*.pt"))
            if pts:
                resolved_pt = pts[0]
        sc_path = input_path / "scorecard.json"
        if sc_path.exists():
            scorecard_meta = json.loads(sc_path.read_text(encoding="utf-8"))
    elif input_path.suffix == ".pt":
        resolved_pt = input_path
    elif input_path.suffix == ".json":
        scorecard_meta = json.loads(input_path.read_text(encoding="utf-8"))
    else:
        raise ValueError(f"Unsupported --input path: {input_path}")

    meta: dict[str, Any] = {
        "input_path": str(input_path),
        "resolved_bundle_pt": str(resolved_pt) if resolved_pt else None,
        "has_scorecard_json": bool(scorecard_meta),
    }

    raw_shots: list[dict[str, Any]] = []
    if resolved_pt is not None:
        payload = torch.load(resolved_pt, map_location="cpu", weights_only=False)
        if isinstance(payload, dict) and "shot_data" in payload:
            meta["bundle_metrics_summary"] = payload.get("metrics")
            raw_shots = list(payload["shot_data"])
        elif isinstance(payload, dict) and "shots" in payload and isinstance(payload["shots"], list):
            raw_shots = list(payload["shots"])
        elif isinstance(payload, list):
            raw_shots = payload
        else:
            raise ValueError(f"Unrecognized .pt bundle structure in {resolved_pt}: keys={list(payload.keys())}")
    elif scorecard_meta:
        # Directory contained only scorecard.json (no decoded rollout arrays saved)
        sc_shots = scorecard_meta.get("shots") or []
        if isinstance(sc_shots, dict):
            raw_shots = [{"shot": int(k)} for k in sc_shots.keys()]
        elif isinstance(sc_shots, list):
            raw_shots = [{"shot": int(s["shot"])} if isinstance(s, dict) else {"shot": int(s)} for s in sc_shots]
        meta["input_warning"] = (
            "Directory contains scorecard.json without decoded rollout .pt bundle; "
            "evaluating FAIR-MAST L2 reference physics & TORAX baselines only."
        )

    shot_contexts: list[dict[str, Any]] = []
    for entry in raw_shots:
        sh = int(entry["shot"])
        if shots_filter is not None and sh not in shots_filter:
            continue

        l2_path = level2_dir / f"{sh}.zarr"
        if not l2_path.exists():
            raise FileNotFoundError(f"FAIR-MAST Level 2 zarr not found for shot {sh}: {l2_path}")
        l2_root = zarr.open(str(l2_path), mode="r")

        # Timebase & termination metadata from the IGNITE v4_fpp cache when available.
        # termination.t_cq_s is None for most normal terminations and truncated records.
        cache_path = cache_dir / f"{sh}.pt"
        if cache_path.exists():
            centry = torch.load(cache_path, map_location="cpu", weights_only=False)
            t0_s = float(centry["t0_s"])
            dt_s = float(centry["dt_s"])
            n_frames = int(entry.get("n_frames", centry["n_frames"]))
            term = centry.get("termination") or {}
            term_regime = term.get("regime") or "unknown"
            t_cq_raw = term.get("t_cq_s")
            t_zero_raw = term.get("t_zero_s")
            max_dip_dt = term.get("max_dip_dt_ma_s")
        else:
            if "t0_s" in entry:
                t0_s = float(entry["t0_s"])
            else:
                t0_s = float(np.asarray(l2_root["summary/time"][:], dtype=np.float64)[0])
            dt_s = float(entry.get("dt_s", 0.005))
            n_frames = int(entry.get("n_frames", 100))
            term_regime = "unknown_no_cache"
            t_cq_raw = t_zero_raw = max_dip_dt = None

        k0_given = "k0" in entry
        k0 = int(entry.get("k0", 20))
        t_grid = t0_s + np.arange(n_frames, dtype=np.float64) * dt_s
        t_cq_s = float(t_cq_raw) if t_cq_raw is not None else None
        # End of the usable plasma phase: current quench, else I_p zero crossing, else window end.
        t_end_candidates = [x for x in (t_cq_s, None if t_zero_raw is None else float(t_zero_raw)) if x is not None]
        t_plasma_end_s = min(t_end_candidates[0], float(t_grid[-1])) if t_end_candidates else float(t_grid[-1])
        disrupted = term_regime == "disruption_cq" and t_cq_s is not None

        ctx: dict[str, Any] = {
            "shot": sh,
            "n_frames": n_frames,
            "k0": k0,
            "k0_source": "bundle" if k0_given else "default_20",
            "t0_s": t0_s,
            "dt_s": dt_s,
            "t_grid": t_grid,
            "t_cq_s": t_cq_s,
            "t_plasma_end_s": t_plasma_end_s,
            "disrupted": disrupted,
            "termination_regime": term_regime,
            "max_dip_dt_ma_s": max_dip_dt,
            "level2_dir": str(level2_dir),
            "l2_root": l2_root,
            "term_p_eos": entry.get("term_p_eos"),
        }

        # Extract 1D summary traces from hero bundle format (`entry["traces"]`)
        traces = entry.get("traces") or {}
        for label, gt_key, ro_key, scale in (
            ("Thomson Core T_e (eV)", "gt_te_core_ev", "ro_te_core_ev", 1.0),
            ("Thomson Core n_e (10¹⁹ m⁻³)", "gt_ne_core_m3", "ro_ne_core_m3", 1e19),
            ("CXRS Ion T_i (eV)", "gt_ti_core_ev", "ro_ti_core_ev", 1.0),
            ("Bolometer P_rad (MW)", "gt_p_rad_w", "ro_p_rad_w", 1e6),
            ("Core SXR Upper (V)", "gt_sxr_upper_1d", "ro_sxr_upper_1d", 1.0),
            ("Core SXR Lower (V)", "gt_sxr_lower_1d", "ro_sxr_lower_1d", 1.0),
            ("HXR Disruption", "gt_hxr", "ro_hxr", 1.0),
        ):
            if label in traces:
                g, r = traces[label][0], traces[label][1]
                ctx[gt_key] = np.asarray(g, dtype=np.float64)[:n_frames] * scale
                ctx[ro_key] = np.asarray(r, dtype=np.float64)[:n_frames] * scale

        # Rich decoded arrays (`entry["dec"]` from decode_v4_seed_to_physical); layouts are
        # documented in the module docstring and validated against the L2 channel counts.
        dec = entry.get("dec")
        if isinstance(dec, Mapping):
            slow = dec.get("slow") or {}
            slow_gt = slow.get("truth") or {}
            slow_ro = slow.get("rollout") or {}
            frame_idx = slow.get("frame_idx") or {}

            def _slow_pair(sig: str, n_ch: int | None) -> tuple[np.ndarray, np.ndarray] | None:
                if sig not in slow_gt or sig not in slow_ro:
                    return None
                fi = frame_idx.get(sig)
                return (
                    slow_signal_to_frames(slow_gt[sig], n_frames, n_channels=n_ch, frame_idx=fi, name=f"truth/{sig}"),
                    slow_signal_to_frames(slow_ro[sig], n_frames, n_channels=n_ch, frame_idx=fi, name=f"rollout/{sig}"),
                )

            has_ts = "thomson_scattering" in l2_root
            n_ts = int(l2_root["thomson_scattering/major_radius"].shape[0]) if has_ts else None
            te_pair = _slow_pair("thomson_scattering-t_e", n_ts)
            if te_pair is not None and has_ts:
                ctx["gt_thomson_te_2d"], ctx["rollout_thomson_te_2d"] = te_pair
                ctx.setdefault("gt_te_core_ev", thomson_core_trace(te_pair[0]))
                ctx.setdefault("ro_te_core_ev", thomson_core_trace(te_pair[1]))
            ne_pair = _slow_pair("thomson_scattering-n_e", n_ts)
            if ne_pair is not None and has_ts:
                ctx["gt_thomson_ne_2d"], ctx["rollout_thomson_ne_2d"] = ne_pair
                ctx.setdefault("gt_ne_core_m3", thomson_core_trace(ne_pair[0]))
                ctx.setdefault("ro_ne_core_m3", thomson_core_trace(ne_pair[1]))
            for sig, gt_key, ro_key in (
                ("summary-ip", "gt_ip_a", "ro_ip_a"),
                ("summary-power_nbi", "gt_p_nbi_w", "ro_p_nbi_w"),
                # Line-INTEGRATED density [m^-2]; Gate 2 converts it to a line average.
                ("interferometer-n_e_line", "gt_ne_line_int_m2", "ro_ne_line_int_m2"),
            ):
                pair = _slow_pair(sig, 1)
                if pair is not None:
                    ctx[gt_key], ctx[ro_key] = pair[0][:, 0], pair[1][:, 0]

            t1 = dec.get("v4_tier1") or {}
            bolo = t1.get("bolometer")
            if isinstance(bolo, Mapping) and "rollout_power" in bolo and "bolometer" in l2_root:
                n_b = int(l2_root["bolometer/power"].shape[0])
                bp = np.asarray(bolo["rollout_power"], dtype=np.float64)[:n_frames]
                if bp.ndim != 2 or bp.shape[1] != n_b:
                    raise ValueError(f"v4_tier1.bolometer.rollout_power: expected (F, {n_b}), got {bp.shape}")
                ctx["rollout_bolometer_power_2d"] = bp
                ctx.setdefault("gt_p_rad_w", np.asarray(bolo["truth_total"], dtype=np.float64)[:n_frames])
                ctx.setdefault("ro_p_rad_w", np.asarray(bolo["rollout_total"], dtype=np.float64)[:n_frames])
            cxrs = t1.get("cxrs")
            if isinstance(cxrs, Mapping) and "rollout_ti" in cxrs and "charge_exchange" in l2_root:
                n_c = int(l2_root["charge_exchange/major_radius"].shape[0])
                ti2 = np.asarray(cxrs["rollout_ti"], dtype=np.float64)[:n_frames]
                if ti2.ndim != 2 or ti2.shape[1] != n_c:
                    raise ValueError(f"v4_tier1.cxrs.rollout_ti: expected (F, {n_c}), got {ti2.shape}")
                ctx["rollout_cxrs_ti_2d"] = ti2

            fastts = dec.get("fastts") or {}
            for skey, l2_key, dst_key in (
                ("sxr_upper", "soft_x_rays/horizontal_cam_upper", "rollout_sxr_upper_2d"),
                ("sxr_lower", "soft_x_rays/horizontal_cam_lower", "rollout_sxr_lower_2d"),
            ):
                fe = fastts.get(skey)
                if isinstance(fe, Mapping) and "rollout" in fe and l2_key in l2_root:
                    n_s = int(l2_root[l2_key].shape[0])
                    arr = np.asarray(fe["rollout"], dtype=np.float64)[:n_frames]
                    if arr.ndim == 3:
                        arr = _safe_nanmean_last(arr)  # average the 5 ms sub-samples -> (F, n_ch)
                    if arr.ndim != 2 or arr.shape[1] != n_s:
                        raise ValueError(f"fastts.{skey}.rollout: expected (F, {n_s}[, n_t]), got {np.shape(fe['rollout'])}")
                    ctx[dst_key] = arr

        shot_contexts.append(ctx)

    return meta, shot_contexts


# ---------------------------------------------------------------------------
# Main pipeline runner
# ---------------------------------------------------------------------------


def evaluate_bundle(
    input_path: Path,
    *,
    level2_dir: Path = DEFAULT_LEVEL2_DIR,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    shots_filter: set[int] | None = None,
    n_sample_frames: int = 5,
    skip_torax: bool = False,
) -> dict[str, Any]:
    """Run all 5 SimulatorBench v2 gates across all shots in ``input_path``."""
    t_all = time.time()
    install_matrix = probe_install_matrix()
    meta, shot_contexts = _load_input_shots(
        input_path, level2_dir=level2_dir, cache_dir=cache_dir, shots_filter=shots_filter
    )

    shots_report: dict[str, Any] = {}
    for ctx in shot_contexts:
        sh = ctx["shot"]
        t_grid = ctx["t_grid"]
        k0 = ctx["k0"]

        root = ctx["l2_root"]
        missing = [g for g in L2_GROUPS_CHECKED if g not in root]

        def _gate(required: tuple[str, ...], fn: Any) -> dict[str, Any]:
            gone = [g for g in required if g not in root]
            if gone:
                return {"available": False, "status": "skipped_missing_l2_groups", "missing_l2_groups": gone}
            return fn()

        # Sample times evenly across the rollout horizon, from EFIT validity to plasma end
        if "equilibrium" in root:
            eq_t = np.asarray(root["equilibrium/time"][:], dtype=np.float64)
            eq_ip = np.asarray(root["equilibrium/ip"][:], dtype=np.float64)
            valid_eq = np.isfinite(eq_ip) & (np.abs(eq_ip) > 2.0e5)
        else:
            eq_t, valid_eq = np.zeros(0), np.zeros(0, dtype=bool)
        t_lo = max(float(t_grid[k0]), float(eq_t[valid_eq][0]) + 0.01) if valid_eq.any() else float(t_grid[k0])
        t_hi = min(float(t_grid[-1]), float(ctx["t_plasma_end_s"]) - 0.01)
        if t_hi <= t_lo:
            t_lo, t_hi = float(t_grid[k0]), float(t_grid[-1])
        sample_times = np.linspace(t_lo, t_hi, max(2, int(n_sample_frames)))

        g1 = _gate(("equilibrium", "summary"), lambda: run_gate1_kinetic_profiles(ctx, sample_times))
        g2 = _gate(("equilibrium", "summary"), lambda: run_gate2_disruption_invariants(ctx))
        g3 = _gate(("equilibrium", "wall"), lambda: run_gate3_tomotok_tomography(ctx, sample_times))
        g5 = _gate(
            ("wall", "bolometer"),
            lambda: run_gate5_raytracing_and_adapters(ctx, g3)
            if g3.get("_bolo_geo") is not None and g3["bolometer"].get("available")
            else {"available": False, "status": "skipped_no_bolometer_geometry"},
        )
        for priv in ("_bolo_geo", "_grid_b", "_last_gt_bolo_eps", "_last_gt_bolo_pred", "_bolo_inwall_len_m"):
            g3.pop(priv, None)
        g4 = _gate(
            ("equilibrium", "thomson_scattering", "summary"),
            lambda: run_gate4_torax_transport(ctx, skip_torax=skip_torax),
        )

        shots_report[str(sh)] = {
            "shot": sh,
            "n_frames": ctx["n_frames"],
            "k0": ctx["k0"],
            "k0_source": ctx["k0_source"],
            "termination_regime": ctx["termination_regime"],
            "disrupted": ctx["disrupted"],
            "t_plasma_end_s": round(float(ctx["t_plasma_end_s"]), 4),
            "missing_l2_groups": missing,
            "window_s": [round(float(t_grid[0]), 4), round(float(t_grid[-1]), 4)],
            "sample_times_s": [round(float(x), 4) for x in sample_times],
            "gate1_kinetic_profiles": g1,
            "gate2_disruption_invariants": g2,
            "gate3_tomotok_tomography": g3,
            "gate4_torax_transport": g4,
            "gate5_raytracing_and_adapters": g5,
        }

    return {
        "benchmark": "SimulatorBench v2 (Kinetic Profiles, Disruption Invariants, 2D Tomography, 1.5D TORAX, 3D Ray-Tracing)",
        "cpu_only_enforced": True,
        "elapsed_s": round(time.time() - t_all, 2),
        "input_meta": meta,
        "install_matrix": install_matrix,
        "shots": shots_report,
    }


def _fmt(x: Any, spec: str = ".3g") -> str:
    """Format a number, or ``-`` for ``None`` / non-numeric values."""
    if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x)):
        return format(float(x), spec)
    return "-" if x is None else str(x)


def _print_summary(report: Mapping[str, Any]) -> None:
    print(f"=== {report['benchmark']} (elapsed={report['elapsed_s']}s) ===")
    for sh, sr in report["shots"].items():
        g1 = sr["gate1_kinetic_profiles"]
        g2 = sr["gate2_disruption_invariants"]
        g3 = sr["gate3_tomotok_tomography"]
        g4 = sr["gate4_torax_transport"]
        g5 = sr["gate5_raytracing_and_adapters"]
        print(
            f"\n--- Shot #{sh} (frames={sr['n_frames']}, k0={sr['k0']}, "
            f"regime={sr['termination_regime']}, disrupted={sr['disrupted']}, "
            f"missing L2={sr['missing_l2_groups']}) ---"
        )

        if g1.get("available") is False:
            print(f"  [Gate 1 Profiles] skipped: missing {g1.get('missing_l2_groups')}")
        else:
            i0, gr = g1["interpretive_0d_gt_vs_rollout"], g1["gt_radial_1d"]
            print(
                f"  [Gate 1 Profiles] mode={g1['rollout_spatial_mode']} | "
                f"GT edge/core |dTe/drho|={_fmt(gr.get('median_te_edge_to_core_gradient_ratio'))} "
                f"(pedestal-like frac {_fmt(gr.get('pedestal_like_frac'))}) | "
                f"GT W_th/W_MHD={_fmt(gr.get('median_W_th_to_W_mhd'))} | "
                f"0D W_th NRMSE={_fmt(i0.get('W_th_0d_nrmse'))} r={_fmt(i0.get('W_th_0d_pearson_r'))} (derived) | "
                f"tau_E GT/RO={_fmt(i0.get('tau_E_gt_median_ms'))}/{_fmt(i0.get('tau_E_rollout_median_ms'))} ms"
            )

        if g2.get("available") is False:
            print(f"  [Gate 2 DisruptionPy] skipped: missing {g2.get('missing_l2_groups')}")
        else:
            fgw, frad, th = g2["greenwald_fraction"], g2["radiated_power_fraction"], g2["termination_head"]
            dp_max = g2["disruption_py_l2_baseline"].get("disruption_py_l2_f_GW_line_max")
            print(
                f"  [Gate 2 DisruptionPy] f_GW NRMSE={_fmt(fgw.get('f_GW_nrmse'))} r={_fmt(fgw.get('f_GW_pearson_r'))} "
                f"[{fgw.get('density_signal_used', '-')}] max GT/RO={_fmt(fgw.get('gt_f_GW_max'))}/"
                f"{_fmt(fgw.get('rollout_f_GW_max'))} (DP L2 line-avg max {_fmt(dp_max)}) | "
                f"f_rad NRMSE={_fmt(frad.get('f_rad_nrmse'))} r={_fmt(frad.get('f_rad_pearson_r'))} | "
                f"P(EOS) lead before CQ={_fmt(th.get('p_eos_lead_before_cq_ms'))} ms"
            )

        if g3.get("available") is False:
            print(f"  [Gate 3 Tomotok MFR] skipped: missing {g3.get('missing_l2_groups')}")
        else:
            b, sx = g3["bolometer"], g3["sxr_horizontal_upper_lower"]
            bg, sg = b.get("gt_mfr", {}), sx.get("gt_mfr", {})
            print(
                f"  [Gate 3 Tomotok MFR] mode={g3['rollout_tomo_mode']} | "
                f"Bolo GT ({b.get('n_live_poloidal_chords')} ch): res={_fmt(bg.get('mean_rel_forward_residual'))}, "
                f"neg={_fmt(bg.get('mean_negative_emissivity_frac'))}, "
                f"P_rad tomo/L2={_fmt(bg.get('median_tomo_to_l2_P_rad_ratio'))}, "
                f"quality-ok={_fmt(bg.get('frac_frames_quality_ok'))} | "
                f"SXR GT ({sx.get('n_live_chords')} ch, relative): res={_fmt(sg.get('mean_rel_forward_residual'))}, "
                f"quality-ok={_fmt(sg.get('frac_frames_quality_ok'))}"
            )

        if g4.get("status") == "completed":
            eqv, tm, chk = g4["eqdsk_cocos11_verification"], g4["torax_vs_measured"], g4["sanity_checks"]
            print(
                f"  [Gate 4 TORAX] {g4['wall_time_s']}s window={g4['window_s']} | "
                f"Vol={eqv['volume_torax_m3']}/{eqv['volume_efit_at_lsf_m3']} m3, "
                f"q95={eqv['q95_torax']}/{eqv['q_efit_at_matched_psi_n']} | "
                f"Te0 TORAX/meas={_fmt(tm['te0_mean_torax_ev'], '.0f')}/{_fmt(tm['te0_mean_measured_gp_ev'], '.0f')} eV, "
                f"W_th/W_MHD={_fmt(chk['W_th_torax_over_W_mhd'], '.2f')} | "
                f"baseline_valid={g4['baseline_valid']} | head-to-head={g4['head_to_head']}"
            )
        else:
            print(f"  [Gate 4 TORAX] {g4.get('status')} {g4.get('missing_l2_groups') or ''}")

        if g5.get("available") is False:
            print(f"  [Gate 5 Geometry] skipped: {g5.get('status')}")
        else:
            rc, ind = g5["raysect_wall_chord_check"], g5["indica_los_transform"]
            print(
                f"  [Gate 5 Geometry] raysect wall hits={rc.get('bolometer_chords_hit_wall')}, "
                f"tomotok in-wall length vs wall hit max |diff|={_fmt(rc.get('tomotok_inwall_length_vs_wall_hit_max_abs_diff_m'))} m, "
                f"tomotok self-consistency r={_fmt(rc.get('tomotok_selfconsistency_pearson_r'))} | "
                f"InDiCA={ind.get('status')}"
            )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="SimulatorBench v2 (CPU-only): Kinetic Profiles, DisruptionPy, Tomotok MFR, TORAX 2.0, CHERAB/InDiCA"
    )
    p.add_argument(
        "--input",
        required=True,
        help="Path to rollout bundle (.pt, e.g. /tmp/raw_final_3k_bundle.pt) or v4_eval_rollout output directory",
    )
    p.add_argument("--level2-dir", default=str(DEFAULT_LEVEL2_DIR), help="FAIR-MAST Level 2 zarr directory")
    p.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR), help="IGNITE v4_fpp shot cache directory")
    p.add_argument("--shots", default="", help="Optional comma-separated shot ID filter")
    p.add_argument("--tomo-frames", type=int, default=5, help="Number of rollout frames sampled for radial GP & Tomotok MFR")
    p.add_argument("--skip-torax", action="store_true", help="Skip TORAX 2.0 forward transport simulation")
    p.add_argument("--out-json", default="", help="Optional output path for JSON report")
    return p


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    shots_filter = (
        {int(tok.strip()) for tok in args.shots.split(",") if tok.strip()}
        if args.shots.strip()
        else None
    )
    report = evaluate_bundle(
        Path(args.input),
        level2_dir=Path(args.level2_dir),
        cache_dir=Path(args.cache_dir),
        shots_filter=shots_filter,
        n_sample_frames=int(args.tomo_frames),
        skip_torax=bool(args.skip_torax),
    )
    _print_summary(report)
    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2, sort_keys=False) + "\n", encoding="utf-8")
        print(f"\nWrote JSON report -> {out_p}")


if __name__ == "__main__":
    main()
