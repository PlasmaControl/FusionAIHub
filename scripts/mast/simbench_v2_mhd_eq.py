#!/usr/bin/env python3
"""SimulatorBench v2 — Equilibrium, MHD Stability, Alfvén Continuum & IMAS/gEQDSK Suite.

Strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`, `JAX_PLATFORMS="cpu"`) physics verification
harness for IGNITE MAST / FAIR-MAST rollouts using real tokamak-native solvers:

  1. Universal Exporter: FAIR-MAST / GSFit Equilibrium -> gEQDSK (`eqdsk` + `freeqdsk`),
     OMAS (`omas.ODS`), and official IMAS-Python (`imas.IDSFactory().equilibrium()`) with
     explicit Sauter & Medvedev (2013) COCOS tracking (FAIR-MAST native COCOS 3, GSFit
     COCOS 13, TokaMaker COCOS 7, CHEASE COCOS 2/3, IMAS DD 4.1 COCOS 17).
  2. Dual Inverse Magnetics-Only Grad-Shafranov Reconstructors:
       - Repo Picard GS (`scripts/mast/mast_gs_reconstructor.py`, reused directly),
       - Tokamak Energy Rust `gsfit_rs` (`gsfit`).
     On a rollout, the predicted-magnetics reconstruction is compared with the same solver run
     on the measured magnetics (not with EFIT), plus persistence and codec-roundtrip rows.
  3. `FreeGSNKE` Forward Free-Boundary Grad-Shafranov check (`NKGSsolver`) on the FAIR-MAST
     machine: 11 PF groups + P6L/P6U and 78 passive conductors (`pf_passive`, all groups
     except `coil_cases`) carrying their measured FAIR-MAST currents, 37-vertex limiter.
  4. `TokaMaker` (`OpenFUSIONToolkit`) 2D FEM Equilibrium + Linear Vertical Stability
     (`gamma_VDE [s^-1]`) & Resistive Wall Eddy Decay (`tau_w [ms]`) with the FAIR-MAST
     `pf_passive` conductors as the wall (58 of 78 elements; 20 that reach into the limiter
     polygon are dropped). Their resistivities are not in FAIR-MAST: all use
     an assumed stainless-steel 7.4e-7 Ohm m, so gamma_VDE is not calibrated.
  5. EPFL `CHEASE` Fixed-Boundary Bicubic-Hermite Equilibrium Refiner (`NEQDSK=1, COCOS 3`),
     checked by comparing its recomputed q profile and beta_p with the input equilibrium.
  6. Princeton `DCON` (`PrincetonUniversity/GPEC`) Ideal MHD Stability Solver
     (`n=1` free-boundary dW_plasma / dW_vacuum / dW_total, Mercier D_I/D_R, ideal ballooning),
     integrated from the axis so a q < 1 core (internal kink) is included.
  7. `ALFVEX` (`uwplasma/ALFVEX`, JAX CPU) Shear-Alfvén + Acoustic (Cheng & Chance) Continuum
     via exact axisymmetric Boozer coordinate transformation (verified by `jacobian_check`)
     coupled to a Mirnov OMV/CC Alfvén-gap spectroscopy score that reports its chance level,
     a frequency-flipped negative control and a persistence baseline.

Example CPU usage (zero GPUs!), in the locked uv env scripts/mast/simbench_env/mhd:
    CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu \\
      /models/envs/simbench_mhd_locked/bin/python scripts/mast/simbench_v2_mhd_eq.py \\
        --input /tmp/raw_final_3k_bundle.pt \\
        --out_json /tmp/simbench_v2_mhd_eq_report.json
"""

from __future__ import annotations

import os

# Enforce strictly CPU-only execution BEFORE importing torch / jax / numexpr
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("NUMEXPR_MAX_THREADS", "16")
os.environ.setdefault("OMP_NUM_THREADS", "8")

import argparse
import datetime
import importlib.util
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
import time
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy import interpolate

MU0: float = 4.0e-7 * math.pi
AMU_KG: float = 1.66053906660e-27
DEUTERIUM_AMU: float = 2.014101778

# Default paths on node13 (all overridable via CLI flags)
DEFAULT_FAIRMAST_LEVEL2: Path = Path("/models/mast/fairmast/level2")
DEFAULT_TOKAMARK_V1: Path = Path("/models/mast/tokamark/v1")
DEFAULT_V4_FPP_CACHE: Path = Path("/models/intermediate/mast/v4_fpp_5ms/cache")
DEFAULT_GEOM_ZARR: Path = DEFAULT_FAIRMAST_LEVEL2 / "24649.zarr"
DEFAULT_SIMBENCH_PROTO_DIR: Path = Path(__file__).resolve().parent  # holds mast_gs_reconstructor.py (vendored 2026-12-07 from agy scratch)
DEFAULT_GPEC_BIN_DIR: Path = Path("/models/envs/simbench_mhd/gpec_bin")

# Exact MAST 500 kHz Mirnov STFT frequency grid (from mirnov_data_v3.py: DC dropped -> bins 1..256)
MIRNOV_FS_HZ: float = 500_000.0
MIRNOV_N_FFT: int = 512
MIRNOV_FREQ_BINS: int = 256
MIRNOV_COLS_PER_5MS: int = 20
MIRNOV_FREQS_KHZ: np.ndarray = (
    np.arange(1, MIRNOV_FREQ_BINS + 1, dtype=np.float64) * (MIRNOV_FS_HZ / MIRNOV_N_FFT) * 1.0e-3
)

ALL_SOLVERS: tuple[str, ...] = (
    "exporters",
    "gs_picard",
    "gsfit_rs",
    "freegsnke",
    "tokamaker",
    "chease",
    "dcon",
    "alfvex",
    "spectroscopy",
)


# ---------------------------------------------------------------------------
# Helpers: Safe JSON sanitization & dynamic loader for existing GS solver
# ---------------------------------------------------------------------------


def sanitize_json(obj: Any) -> Any:
    """Convert NumPy scalars/arrays and non-finite floats into strict JSON-safe primitives."""
    if isinstance(obj, Mapping):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        fv = float(obj)
        return fv if math.isfinite(fv) else None
    if isinstance(obj, np.ndarray):
        return sanitize_json(obj.tolist())
    return obj


def _open_zarr_quiet(path: Path | str) -> Any:
    import zarr

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r".*Setting the shape on a NumPy array has been deprecated.*",
            category=DeprecationWarning,
        )
        return zarr.open(str(path), mode="r")


def load_mast_gs_reconstructor(proto_dir: Path | str = DEFAULT_SIMBENCH_PROTO_DIR) -> Any:
    """Reuse the repository's existing `mast_gs_reconstructor.py` without duplicating code."""
    p = Path(proto_dir) / "mast_gs_reconstructor.py"
    if not p.is_file():
        raise FileNotFoundError(f"mast_gs_reconstructor.py not found at {p}")
    mod_name = "_simbench_v2_mast_gs_reconstructor"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, p)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load module spec from {p}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_mast_machine_model(gs_mod: Any, geom_zarr: Path | str = DEFAULT_GEOM_ZARR) -> Any:
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r".*Setting the shape on a NumPy array has been deprecated.*",
            category=DeprecationWarning,
        )
        return gs_mod.MASTMachineModel.from_fairmast_zarr(geom_zarr)


# ---------------------------------------------------------------------------
# Section 1: Equilibrium Snapshot & Universal gEQDSK / OMAS / IMAS Exporter
# ---------------------------------------------------------------------------


@dataclass
class EquilibriumSnapshot:
    """Axisymmetric tokamak equilibrium in explicit Sauter-Medvedev COCOS 3 (FAIR-MAST native).

    Conventions (verified numerically on FAIR-MAST EFIT++):
      - COCOS 3: e_Bp=0 (psi in Wb/rad), sigma_Bp=-1 (psi_axis > psi_boundary for Ip > 0),
        sigma_RphiZ=+1 (CCW phi from top), sigma_rhothetaphi=-1 (q > 0 for Bt < 0, Ip > 0).
      - Grad-Shafranov: Delta* psi = -mu0 * R * j_phi = -mu0 * R^2 * p'(psi) - F(psi) * F'(psi).
      - psi_rz has shape (nZ, nR) corresponding to meshgrid(R, Z).
      - All quantities are in strict SI units (m, A, T, Pa, Wb/rad).
    """

    shot: int
    time_s: float
    R: np.ndarray              # (nR,) [m]
    Z: np.ndarray              # (nZ,) [m]
    psi_rz: np.ndarray         # (nZ, nR) [Wb/rad]
    psi_axis: float            # [Wb/rad]
    psi_boundary: float        # [Wb/rad]
    r_mag: float               # [m]
    z_mag: float               # [m]
    r_geo: float               # [m]
    z_geo: float               # [m]
    a_minor: float             # [m]
    kappa: float               # elongation
    delta: float               # average triangularity
    ip: float                  # [A]
    r_centr: float             # [m] reference radius for B_vac (1.0 m in FAIR-MAST)
    b_centr: float             # [T] signed vacuum toroidal field at r_centr (negative on MAST)
    psi_norm: np.ndarray       # (n_prof,) in [0, 1]
    fpol: np.ndarray           # (n_prof,) F = R * B_phi [T*m]
    pressure: np.ndarray       # (n_prof,) [Pa]
    ffprime: np.ndarray        # (n_prof,) F dF/dpsi [T^2*m^2 / (Wb/rad)]
    pprime: np.ndarray         # (n_prof,) dp/dpsi [Pa / (Wb/rad)]
    qpsi: np.ndarray           # (n_prof,) safety factor (positive in COCOS 3 for MAST)
    q_axis: float
    q95: float
    beta_pol: float            # dimensionless
    beta_tor_pct: float        # percent
    beta_n: float              # normalized beta [% * m * T / MA]
    li: float                  # internal inductance
    lcfs_r: np.ndarray         # (n_bnd,) [m]
    lcfs_z: np.ndarray         # (n_bnd,) [m]
    lim_r: np.ndarray          # (n_lim,) [m]
    lim_z: np.ndarray          # (n_lim,) [m]
    cocos: int = 3
    source: str = "fairmast_efit"
    # How qpsi was obtained: "contour_integral", "efit_q_of_psi", "gsfit_rs", or
    # "parabolic_fallback" (fewer than 4 closed surfaces found; q is then only a guess).
    qpsi_source: str = "unknown"


def _flux_surface_q_samples(
    R: np.ndarray,
    Z: np.ndarray,
    psi_rz: np.ndarray,
    *,
    psi_axis: float,
    psi_boundary: float,
    r_mag: float,
    z_mag: float,
    psi_norm: np.ndarray,
    fpol: np.ndarray,
    pn_samp: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """q(psi_norm) = (1/2pi) oint |F|/(R^2 B_p) dl on the closed surfaces among `pn_samp`.

    Returns (psi_norm, q) for the surfaces whose contour closes around the magnetic axis;
    surfaces that are not found are left out rather than filled in.
    """
    import contourpy

    spl = interpolate.RectBivariateSpline(Z, R, psi_rz, kx=3, ky=3)
    f_spl = interpolate.CubicSpline(psi_norm, np.abs(fpol))
    cg = contourpy.contour_generator(R, Z, psi_rz, name="serial", line_type="Separate")
    pn_ok: list[float] = []
    q_ok: list[float] = []
    for pn in np.atleast_1d(np.asarray(pn_samp, dtype=np.float64)):
        lev = psi_axis + float(pn) * (psi_boundary - psi_axis)
        segs = cg.lines(lev)
        best = None
        for seg in segs:
            if len(seg) < 10 or np.hypot(*(seg[0] - seg[-1])) > 0.08:
                continue
            ang = np.unwrap(np.arctan2(seg[:, 1] - z_mag, seg[:, 0] - r_mag))
            if abs(ang[-1] - ang[0]) > 5.0:
                best = seg
                break
        if best is None:
            continue
        rc, zc = best[:, 0], best[:, 1]
        if np.hypot(*(best[0] - best[-1])) < 1e-9:
            rc, zc = rc[:-1], zc[:-1]
        rc_c = np.append(rc, rc[0])
        zc_c = np.append(zc, zc[0])
        dl = np.hypot(np.diff(rc_c), np.diff(zc_c))
        rm = 0.5 * (rc_c[:-1] + rc_c[1:])
        zm = 0.5 * (zc_c[:-1] + zc_c[1:])
        dpsi_dz = spl.ev(zm, rm, dx=1, dy=0)
        dpsi_dr = spl.ev(zm, rm, dx=0, dy=1)
        bp = np.maximum(np.hypot(dpsi_dr, dpsi_dz) / np.maximum(rm, 1e-4), 1e-6)
        qv = float(np.sum((float(f_spl(pn)) / (rm * rm * bp)) * dl) / (2.0 * math.pi))
        if math.isfinite(qv) and 0.1 < qv < 50.0:
            pn_ok.append(float(pn))
            q_ok.append(qv)
    return np.asarray(pn_ok, dtype=np.float64), np.asarray(q_ok, dtype=np.float64)


def fairmast_q_at_psi_norm_series(
    eq: Any,
    time_idx: Sequence[int],
    *,
    psi_norm_target: float = 0.5,
) -> np.ndarray:
    """Flux-surface q at one psi_norm for the given FAIR-MAST equilibrium time indices.

    `equilibrium/q` in FAIR-MAST level2 is EFIT++ `EFM_Q(R)`, the midplane q(R), so no fixed
    row of it is q at a given psi_norm. This contour-integrates psi instead. Indices whose
    surface is not found return NaN; time indices not listed are NaN too.
    """
    t_eq = np.asarray(eq["time"][:], dtype=np.float64)
    out = np.full(t_eq.shape, np.nan, dtype=np.float64)
    R = np.asarray(eq["major_radius"][:], dtype=np.float64)
    Z = np.asarray(eq["z"][:], dtype=np.float64)
    psi_norm = np.asarray(eq["psi_norm"][:], dtype=np.float64)
    for it in time_idx:
        it = int(it)
        pn_grid = psi_norm[:, it] if psi_norm.ndim > 1 else psi_norm
        vals = [float(eq[k][it]) for k in ("psi_axis", "psi_boundary", "magnetic_axis_r", "magnetic_axis_z")]
        if not all(math.isfinite(v) for v in vals):
            continue
        fpol = np.asarray(eq["f"][:, it], dtype=np.float64)
        if not np.all(np.isfinite(fpol)):
            continue
        pn_ok, q_ok = _flux_surface_q_samples(
            R, Z, np.asarray(eq["psi"][:, :, it], dtype=np.float64),
            psi_axis=vals[0], psi_boundary=vals[1], r_mag=vals[2], z_mag=vals[3],
            psi_norm=pn_grid, fpol=fpol, pn_samp=np.array([psi_norm_target]),
        )
        if q_ok.size:
            out[it] = float(q_ok[0])
    return out


def _compute_q_of_psi_norm(
    R: np.ndarray,
    Z: np.ndarray,
    psi_rz: np.ndarray,
    *,
    psi_axis: float,
    psi_boundary: float,
    r_mag: float,
    z_mag: float,
    psi_norm: np.ndarray,
    fpol: np.ndarray,
    q_axis: float,
    q95: float,
) -> tuple[np.ndarray, str]:
    """1D safety factor q(psi_norm) from psi(Z, R) by flux-surface contour integration.

    FAIR-MAST level2 stores EFIT++ `EFM_Q(R)` (horizontal midplane q(R), U-shaped from HFS
    to LFS) under `equilibrium/q` even though `f`, `pressure`, `pprime`, and `ffprime` are on
    `psi_norm`, so q(psi_norm) has to be recomputed for gEQDSK / OMAS / IMAS `profiles_1d.q`.

    Returns (q, source). With fewer than 4 closed surfaces the profile is a parabola through
    EFIT's q_axis and q95 and source is "parabolic_fallback"; callers must report that.
    """
    pn_ok, q_ok = _flux_surface_q_samples(
        R, Z, psi_rz,
        psi_axis=psi_axis, psi_boundary=psi_boundary, r_mag=r_mag, z_mag=z_mag,
        psi_norm=psi_norm, fpol=fpol, pn_samp=np.linspace(0.03, 0.96, 28),
    )

    if len(pn_ok) < 4:
        q0_fb = q_axis if (math.isfinite(q_axis) and q_axis > 0.1) else 1.0
        q95_fb = q95 if (math.isfinite(q95) and q95 > q0_fb) else max(q0_fb * 3.0, 4.0)
        return q0_fb + (q95_fb - q0_fb) * (psi_norm ** 2), "parabolic_fallback"

    q0_use = q_axis if (math.isfinite(q_axis) and q_axis > 0.1) else float(q_ok[0])
    xs = np.concatenate([[0.0], pn_ok])
    ys = np.concatenate([[q0_use], q_ok])
    q_interp = np.interp(psi_norm, xs, ys)
    # Smoothly extrapolate edge [xs[-1]..1.0] without X-point infinity blowup
    if xs[-1] < 0.999 and len(xs) >= 3:
        slope = max(0.0, (ys[-1] - ys[-2]) / max(xs[-1] - xs[-2], 1e-3))
        edge_m = psi_norm > xs[-1]
        q_interp[edge_m] = ys[-1] + slope * (psi_norm[edge_m] - xs[-1])
    return np.maximum(q_interp, 0.1), "contour_integral"


def load_fairmast_equilibrium_snapshot(
    zarr_path: Path | str,
    t_target_s: float,
    *,
    shot: int | None = None,
) -> EquilibriumSnapshot:
    """Load an exact FAIR-MAST EFIT++ equilibrium time slice into COCOS 3 EquilibriumSnapshot."""
    zp = Path(zarr_path)
    z = _open_zarr_quiet(zp)
    eq = z["equilibrium"]
    wall = z["wall"]

    t_eq = np.asarray(eq["time"][:], dtype=np.float64)
    it = int(np.argmin(np.abs(t_eq - float(t_target_s))))
    t0 = float(t_eq[it])

    R = np.asarray(eq["major_radius"][:], dtype=np.float64)
    Z = np.asarray(eq["z"][:], dtype=np.float64)
    psi = np.asarray(eq["psi"][:, :, it], dtype=np.float64)
    psi_norm = np.asarray(eq["psi_norm"][:], dtype=np.float64)
    if psi_norm.ndim > 1:
        psi_norm = psi_norm[:, it]

    q_raw = np.asarray(eq["q"][:, it], dtype=np.float64).copy()
    q_axis = float(eq["q_axis"][it])
    q95 = float(eq["q95"][it])
    fpol_arr = np.asarray(eq["f"][:, it], dtype=np.float64)
    psi_ax_v = float(eq["psi_axis"][it])
    psi_bd_v = float(eq["psi_boundary"][it])
    r_mag_v = float(eq["magnetic_axis_r"][it])
    z_mag_v = float(eq["magnetic_axis_z"][it])

    # FAIR-MAST level2 maps UDA `EFM_Q(R)` (midplane q(R), U-shaped!) onto `equilibrium/q`.
    # Detect it via metadata or non-axis-anchored shape and compute exact flux-surface q(psi_norm).
    q_uda = str(eq["q"].attrs.get("uda_name", ""))
    mid_idx = len(q_raw) // 2
    looks_like_q_of_r = (
        "Q(R)" in q_uda.upper()
        or (len(q_raw) >= 16 and math.isfinite(q_raw[1]) and math.isfinite(q_raw[mid_idx]) and q_raw[1] > 1.5 * max(q_raw[mid_idx], 0.1))
    )
    if looks_like_q_of_r:
        q_psi, q_src = _compute_q_of_psi_norm(
            R, Z, psi,
            psi_axis=psi_ax_v, psi_boundary=psi_bd_v, r_mag=r_mag_v, z_mag=z_mag_v,
            psi_norm=psi_norm, fpol=fpol_arr, q_axis=q_axis, q95=q95,
        )
    else:
        q_psi, q_src = q_raw, "efit_q_of_psi"
        if not math.isfinite(q_psi[0]) or q_psi[0] <= 0.0:
            q_psi[0] = q_axis if (math.isfinite(q_axis) and q_axis > 0.0) else float(q_psi[1])
        if not math.isfinite(q_psi[-1]) or q_psi[-1] <= 0.0:
            q_psi[-1] = float(q_psi[-2])

    lcfs_r = np.asarray(eq["lcfs_r"][:, it], dtype=np.float64)
    lcfs_z = np.asarray(eq["lcfs_z"][:, it], dtype=np.float64)
    ok_b = np.isfinite(lcfs_r) & np.isfinite(lcfs_z) & (lcfs_r > 0.05)
    lcfs_r, lcfs_z = lcfs_r[ok_b], lcfs_z[ok_b]

    lim_r = np.asarray(wall["limiter_r"][:], dtype=np.float64)
    lim_z = np.asarray(wall["limiter_z"][:], dtype=np.float64)

    r_centr = float(eq["bvac_r"][it]) if "bvac_r" in eq else 1.0
    b_centr = float(eq["bvac_val"][it]) if "bvac_val" in eq else float(eq["f"][-1, it]) / max(r_centr, 1e-6)
    shot_id = int(shot) if shot is not None else int(re.sub(r"\D", "", zp.stem) or 0)

    return EquilibriumSnapshot(
        shot=shot_id,
        time_s=t0,
        R=R,
        Z=Z,
        psi_rz=psi,
        psi_axis=float(eq["psi_axis"][it]),
        psi_boundary=float(eq["psi_boundary"][it]),
        r_mag=float(eq["magnetic_axis_r"][it]),
        z_mag=float(eq["magnetic_axis_z"][it]),
        r_geo=float(eq["geometric_axis_r"][it]),
        z_geo=float(eq["geometric_axis_z"][it]),
        a_minor=float(eq["minor_radius"][it]),
        kappa=float(eq["elongation"][it]),
        delta=0.5 * (float(eq["triangularity_upper"][it]) + float(eq["triangularity_lower"][it])),
        ip=float(eq["ip"][it]),
        r_centr=r_centr,
        b_centr=b_centr,
        psi_norm=psi_norm,
        fpol=fpol_arr,
        pressure=np.maximum(np.asarray(eq["pressure"][:, it], dtype=np.float64), 0.0),
        ffprime=np.asarray(eq["f_df_dpsi"][:, it], dtype=np.float64),
        pprime=np.asarray(eq["dpressure_dpsi"][:, it], dtype=np.float64),
        qpsi=q_psi,
        q_axis=q_axis,
        q95=q95,
        beta_pol=float(eq["beta_pol"][it]),
        beta_tor_pct=float(eq["beta_tor"][it]),
        beta_n=float(eq["beta_tor_normal"][it]),
        li=float(eq["li"][it]),
        lcfs_r=lcfs_r,
        lcfs_z=lcfs_z,
        lim_r=lim_r,
        lim_z=lim_z,
        cocos=3,
        source="fairmast_efit",
        qpsi_source=q_src,
    )


def snapshot_from_gsfit_rs(
    plasma: Any,
    mach: Any,
    *,
    shot: int,
    time_s: float,
    b_centr: float,
    r_centr: float = 1.0,
    time_idx: int = 0,
    source: str = "gsfit_rs",
) -> EquilibriumSnapshot:
    """Convert a converged `gsfit_rs.Plasma` time slice (COCOS 13, Wb) -> COCOS 3 EquilibriumSnapshot."""
    import gsfit_rs

    ep = gsfit_rs.imas.equilibrium_paths
    ts = ep.time_slice[time_idx]
    psi_2d_wb = np.asarray(plasma.get(ts.profiles_2d[0].psi), dtype=np.float64)
    psi_rz = psi_2d_wb / (2.0 * math.pi)
    r_mag = float(plasma.get(ts.global_quantities.magnetic_axis.r))
    z_mag = float(plasma.get(ts.global_quantities.magnetic_axis.z))
    if psi_rz.shape == (len(mach.R), len(mach.Z)):
        ir_a = int(np.argmin(np.abs(mach.R - r_mag)))
        iz_a = int(np.argmin(np.abs(mach.Z - z_mag)))
        if psi_rz[ir_a, iz_a] > psi_rz[iz_a, ir_a]:
            psi_rz = psi_rz.T

    psi_ax = float(plasma.get(ts.global_quantities.psi_magnetic_axis)) / (2.0 * math.pi)
    psi_bd = float(plasma.get(ts.boundary.psi)) / (2.0 * math.pi)
    ip = float(plasma.get(ts.global_quantities.ip))
    # COCOS 13 -> COCOS 3: divide psi by 2pi; multiply d/dpsi by 2pi; keep |q| positive in COCOS 3
    p1d = ts.profiles_1d
    psi_1d_wb = np.asarray(plasma.get(p1d.psi), dtype=np.float64)
    psi_norm = np.clip((psi_1d_wb - psi_1d_wb[0]) / max(abs(psi_1d_wb[-1] - psi_1d_wb[0]), 1e-12) * np.sign(
        psi_1d_wb[-1] - psi_1d_wb[0]
    ), 0.0, 1.0)
    fpol = np.asarray(plasma.get(p1d.f), dtype=np.float64)
    pres = np.maximum(np.asarray(plasma.get(p1d.pressure), dtype=np.float64), 0.0)
    pp_wb = np.asarray(plasma.get(p1d.dpressure_dpsi), dtype=np.float64)
    ffp_wb = np.asarray(plasma.get(p1d.f_df_dpsi), dtype=np.float64)
    q_arr = np.abs(np.asarray(plasma.get(p1d.q), dtype=np.float64))
    if q_arr.size > 2:
        if not math.isfinite(q_arr[0]) or q_arr[0] <= 0.0:
            q_arr[0] = q_arr[1]
        if not math.isfinite(q_arr[-1]) or q_arr[-1] <= 0.0:
            q_arr[-1] = q_arr[-2]

    bnd_r = np.asarray(plasma.get(ts.boundary.outline.r), dtype=np.float64)
    bnd_z = np.asarray(plasma.get(ts.boundary.outline.z), dtype=np.float64)
    ok_b = np.isfinite(bnd_r) & np.isfinite(bnd_z) & (bnd_r > 0.05)
    bnd_r, bnd_z = bnd_r[ok_b], bnd_z[ok_b]
    r_geo = 0.5 * float(bnd_r.min() + bnd_r.max()) if bnd_r.size else r_mag
    z_geo = 0.5 * float(bnd_z.min() + bnd_z.max()) if bnd_z.size else z_mag
    a_min = 0.5 * float(bnd_r.max() - bnd_r.min()) if bnd_r.size else 0.55
    b_max = 0.5 * float(bnd_z.max() - bnd_z.min()) if bnd_z.size else 0.90
    kappa = b_max / max(a_min, 1e-4)
    i_top = int(np.argmax(bnd_z)) if bnd_z.size else 0
    i_bot = int(np.argmin(bnd_z)) if bnd_z.size else 0
    delta = (
        0.5 * ((r_geo - bnd_r[i_top]) / max(a_min, 1e-4) + (r_geo - bnd_r[i_bot]) / max(a_min, 1e-4))
        if bnd_r.size
        else 0.35
    )

    q_ax = abs(float(plasma.get(ts.global_quantities.q_axis)))
    q95 = abs(float(plasma.get(ts.global_quantities.q_95)))
    beta_p = float(plasma.get(ts.global_quantities.beta_pol))
    beta_t_pct = float(plasma.get(ts.global_quantities.beta_tor)) * 100.0
    # gsfit_rs computes beta_N = beta_T(%) / (Ip[MA] / (a * B_T)) with signed B_T < 0; EFIT++ uses |B_T|
    beta_n = abs(float(plasma.get(ts.global_quantities.beta_tor_norm)))
    li = float(plasma.get(ts.global_quantities.li_3))

    return EquilibriumSnapshot(
        shot=int(shot),
        time_s=float(time_s),
        R=mach.R.copy(),
        Z=mach.Z.copy(),
        psi_rz=psi_rz,
        psi_axis=psi_ax,
        psi_boundary=psi_bd,
        r_mag=r_mag,
        z_mag=z_mag,
        r_geo=r_geo,
        z_geo=z_geo,
        a_minor=a_min,
        kappa=kappa,
        delta=delta,
        ip=ip,
        r_centr=float(r_centr),
        b_centr=float(b_centr),
        psi_norm=psi_norm,
        fpol=fpol,
        pressure=pres,
        ffprime=ffp_wb * (2.0 * math.pi),
        pprime=pp_wb * (2.0 * math.pi),
        qpsi=q_arr,
        q_axis=q_ax if math.isfinite(q_ax) else float(q_arr[0]),
        q95=q95 if math.isfinite(q95) else float(np.interp(0.95, psi_norm, q_arr)),
        beta_pol=beta_p,
        beta_tor_pct=beta_t_pct,
        beta_n=beta_n,
        li=li,
        lcfs_r=bnd_r,
        lcfs_z=bnd_z,
        lim_r=mach.lim_r.copy(),
        lim_z=mach.lim_z.copy(),
        cocos=3,
        source=source,
        qpsi_source="gsfit_rs",
    )


def snapshot_to_eqdsk_interface(snap: EquilibriumSnapshot, target_cocos: int | None = None) -> Any:
    """Build an `eqdsk.EQDSKInterface` from `EquilibriumSnapshot` and optionally convert COCOS."""
    from eqdsk import EQDSKInterface

    n_prof = len(snap.R)
    pn_u = np.linspace(0.0, 1.0, n_prof, dtype=np.float64)
    fpol = np.interp(pn_u, snap.psi_norm, snap.fpol)
    pres = np.interp(pn_u, snap.psi_norm, snap.pressure)
    ffp = np.interp(pn_u, snap.psi_norm, snap.ffprime)
    pp = np.interp(pn_u, snap.psi_norm, snap.pprime)
    qpsi = np.interp(pn_u, snap.psi_norm, snap.qpsi)

    eqi = EQDSKInterface(
        bcentre=float(snap.b_centr),
        cplasma=float(snap.ip),
        dxc=np.array([], dtype=np.float64),
        dzc=np.array([], dtype=np.float64),
        ffprime=ffp,
        fpol=fpol,
        Ic=np.array([], dtype=np.float64),
        name=f"MAST_{snap.shot}_t{int(round(snap.time_s * 1000)):04d}ms",
        nbdry=int(len(snap.lcfs_r)),
        ncoil=0,
        nlim=int(len(snap.lim_r)),
        nx=int(len(snap.R)),
        nz=int(len(snap.Z)),
        pprime=pp,
        pressure=pres,
        psinorm=pn_u,
        psi=snap.psi_rz.T.copy(),  # EQDSKInterface stores (nx, nz) = (nR, nZ)
        psibdry=float(snap.psi_boundary),
        psimag=float(snap.psi_axis),
        xbdry=snap.lcfs_r.copy(),
        xc=np.array([], dtype=np.float64),
        xcentre=float(snap.r_centr),
        xdim=float(snap.R[-1] - snap.R[0]),
        xgrid1=float(snap.R[0]),
        xlim=snap.lim_r.copy(),
        xmag=float(snap.r_mag),
        zbdry=snap.lcfs_z.copy(),
        zc=np.array([], dtype=np.float64),
        zdim=float(snap.Z[-1] - snap.Z[0]),
        zlim=snap.lim_z.copy(),
        zmag=float(snap.z_mag),
        zmid=float(0.5 * (snap.Z[0] + snap.Z[-1])),
        qpsi=qpsi,
    )
    # Identify explicitly as COCOS 3 (CCW phi, Wb/rad)
    eqi.identify(clockwise_phi=False, volt_seconds_per_radian=(snap.cocos < 10))
    if target_cocos is not None and int(target_cocos) != int(snap.cocos):
        eqi = eqi.to_cocos(int(target_cocos))
    return eqi


def export_geqdsk(
    snap: EquilibriumSnapshot,
    out_path: Path | str,
    *,
    target_cocos: int = 3,
    verify_freeqdsk: bool = True,
) -> dict[str, Any]:
    """Write standard gEQDSK file and verify exact round-trip readback with `freeqdsk`."""
    from freeqdsk import geqdsk

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    eqi = snapshot_to_eqdsk_interface(snap, target_cocos=target_cocos)
    with tempfile.TemporaryDirectory() as td:
        tmp_stem = Path(td) / "out_eq"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            eqi.write(str(tmp_stem), file_format="geqdsk")
        written = next(Path(td).glob("out_eq*"))
        shutil.copyfile(written, out_p)

    info: dict[str, Any] = {
        "path": str(out_p),
        "cocos": int(target_cocos),
        "nx": int(len(snap.R)),
        "nz": int(len(snap.Z)),
        "psimag": float(eqi.psimag),
        "psibdry": float(eqi.psibdry),
        "freeqdsk_verified": False,
    }
    if verify_freeqdsk:
        with open(out_p, "r", encoding="utf-8") as fh:
            gd = geqdsk.read(fh)
        ir = int(np.argmin(np.abs(snap.R - snap.r_mag)))
        iz = int(np.argmin(np.abs(snap.Z - snap.z_mag)))
        psi_err = float(abs(gd.psi[ir, iz] - eqi.psi[ir, iz]))
        info["freeqdsk_verified"] = bool(gd.nx == len(snap.R) and gd.ny == len(snap.Z) and psi_err < 1e-4)
        info["freeqdsk_axis_psi_err"] = psi_err
    return info


def export_omas_and_imas(
    snap: EquilibriumSnapshot,
    *,
    profile_psi_norm: np.ndarray | None = None,
    ne_profile_m3: np.ndarray | None = None,
    te_profile_ev: np.ndarray | None = None,
) -> tuple[Any, Any, dict[str, Any]]:
    """Export `EquilibriumSnapshot` to IMAS DD 4.1 (COCOS 17) `imas.IDS` & `omas.ODS`.

    Kinetic profiles are written on their own measurement points: `profile_psi_norm` gives the
    psi_norm of each sample and is required with `ne_profile_m3` / `te_profile_ev`. Nothing is
    extrapolated outside the measured psi_norm range.
    """
    from eqdsk.cocos import KnownCOCOS

    if (ne_profile_m3 is not None or te_profile_ev is not None) and profile_psi_norm is None:
        raise ValueError("ne/te profiles need profile_psi_norm (their psi_norm coordinate)")

    eq17 = snapshot_to_eqdsk_interface(snap, target_cocos=KnownCOCOS.IMAS_4.cocos.index)
    psi_1d_17 = eq17.psimag + eq17.psinorm * (eq17.psibdry - eq17.psimag)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        import imas
        import omas

        # 1. OMAS ODS (COCOS 17, SI units)
        ods = omas.ODS()
        ods["equilibrium.time"] = np.array([snap.time_s], dtype=np.float64)
        ods["equilibrium.vacuum_toroidal_field.r0"] = float(eq17.xcentre)
        ods["equilibrium.vacuum_toroidal_field.b0"] = np.array([float(eq17.bcentre)], dtype=np.float64)
        ts0 = ods["equilibrium.time_slice.0"]
        ts0["time"] = float(snap.time_s)
        ts0["global_quantities.ip"] = float(eq17.cplasma)
        ts0["global_quantities.magnetic_axis.r"] = float(eq17.xmag)
        ts0["global_quantities.magnetic_axis.z"] = float(eq17.zmag)
        ts0["global_quantities.psi_axis"] = float(eq17.psimag)
        ts0["global_quantities.psi_boundary"] = float(eq17.psibdry)
        ts0["global_quantities.q_axis"] = float(eq17.qpsi[0])
        ts0["global_quantities.q_95"] = float(np.interp(0.95, eq17.psinorm, eq17.qpsi))
        ts0["global_quantities.beta_pol"] = float(snap.beta_pol)
        ts0["global_quantities.beta_normal"] = float(snap.beta_n)
        ts0["global_quantities.li_3"] = float(snap.li)
        ts0["boundary.outline.r"] = eq17.xbdry
        ts0["boundary.outline.z"] = eq17.zbdry
        ts0["profiles_1d.psi"] = psi_1d_17
        ts0["profiles_1d.f"] = eq17.fpol
        ts0["profiles_1d.pressure"] = eq17.pressure
        ts0["profiles_1d.dpressure_dpsi"] = eq17.pprime
        ts0["profiles_1d.f_df_dpsi"] = eq17.ffprime
        ts0["profiles_1d.q"] = eq17.qpsi
        ts0["profiles_2d.0.grid.dim1"] = snap.R.copy()
        ts0["profiles_2d.0.grid.dim2"] = snap.Z.copy()
        ts0["profiles_2d.0.psi"] = eq17.psi

        n_profile_pts = 0
        if profile_psi_norm is not None:
            pn_p = np.asarray(profile_psi_norm, dtype=np.float64).reshape(-1)
            order = np.argsort(pn_p, kind="stable")
            pn_p = pn_p[order]
            ods["core_profiles.time"] = np.array([snap.time_s], dtype=np.float64)
            cp0 = ods["core_profiles.profiles_1d.0"]
            cp0["time"] = float(snap.time_s)
            cp0["grid.psi"] = eq17.psimag + pn_p * (eq17.psibdry - eq17.psimag)
            for key, arr in (("electrons.density", ne_profile_m3), ("electrons.temperature", te_profile_ev)):
                if arr is None:
                    continue
                vals = np.asarray(arr, dtype=np.float64).reshape(-1)
                if vals.shape != order.shape:
                    raise ValueError(f"{key}: {vals.size} values for {order.size} psi_norm points")
                cp0[key] = vals[order]
            n_profile_pts = int(pn_p.size)
        omas_schema_checked = bool(ods.consistency_check)
        omas_requirements = ods.satisfy_imas_requirements(attempt_fix=False, raise_errors=False)

        # 2. Official IMAS-Python DD 4.1.1 equilibrium IDS + strict validate()
        fac = imas.IDSFactory()
        eq_ids = fac.equilibrium()
        eq_ids.ids_properties.homogeneous_time = imas.ids_defs.IDS_TIME_MODE_HOMOGENEOUS
        eq_ids.ids_properties.comment = f"SimulatorBench v2 export: MAST #{snap.shot} t={snap.time_s:.4f}s"
        eq_ids.time = np.array([snap.time_s], dtype=np.float64)
        eq_ids.vacuum_toroidal_field.r0 = float(eq17.xcentre)
        eq_ids.vacuum_toroidal_field.b0 = np.array([float(eq17.bcentre)], dtype=np.float64)
        eq_ids.time_slice.resize(1)
        s0 = eq_ids.time_slice[0]
        s0.time = float(snap.time_s)
        s0.global_quantities.ip = float(eq17.cplasma)
        s0.global_quantities.magnetic_axis.r = float(eq17.xmag)
        s0.global_quantities.magnetic_axis.z = float(eq17.zmag)
        s0.global_quantities.psi_axis = float(eq17.psimag)
        s0.global_quantities.psi_boundary = float(eq17.psibdry)
        s0.global_quantities.q_axis = float(eq17.qpsi[0])
        s0.global_quantities.q_95 = float(np.interp(0.95, eq17.psinorm, eq17.qpsi))
        s0.global_quantities.beta_pol = float(snap.beta_pol)
        s0.global_quantities.beta_tor = float(snap.beta_tor_pct) / 100.0
        s0.global_quantities.beta_tor_norm = float(snap.beta_n)
        s0.global_quantities.li_3 = float(snap.li)
        s0.boundary.outline.r = eq17.xbdry
        s0.boundary.outline.z = eq17.zbdry
        s0.profiles_1d.psi = psi_1d_17
        s0.profiles_1d.f = eq17.fpol
        s0.profiles_1d.pressure = eq17.pressure
        s0.profiles_1d.dpressure_dpsi = eq17.pprime
        s0.profiles_1d.f_df_dpsi = eq17.ffprime
        s0.profiles_1d.q = eq17.qpsi
        s0.profiles_2d.resize(1)
        s0.profiles_2d[0].grid.dim1 = snap.R.copy()
        s0.profiles_2d[0].grid.dim2 = snap.Z.copy()
        s0.profiles_2d[0].psi = eq17.psi
        eq_ids.validate()

    meta = {
        "imas_dd_version": str(fac.version),
        "target_cocos": 17,
        # Every ODS assignment above went through OMAS's IMAS data-dictionary path/type check
        # (consistency_check); satisfy_imas_requirements checks time/homogeneous_time info.
        "omas_schema_checked": omas_schema_checked,
        "omas_imas_requirements_ok": bool(omas_requirements is True),
        "imas_validate_passed": True,  # eq_ids.validate() above raises on failure
        "core_profile_points": n_profile_pts,
        "psi_axis_wb": float(eq17.psimag),
        "psi_boundary_wb": float(eq17.psibdry),
        "q_axis_cocos17": float(eq17.qpsi[0]),
    }
    return ods, eq_ids, meta


# ---------------------------------------------------------------------------
# Section 2: Dual Inverse Grad-Shafranov (`mast_gs_reconstructor` + `gsfit_rs`)
# ---------------------------------------------------------------------------


def run_gsfit_rs_reconstruction(
    mach: Any,
    pf_zarr: Any,
    *,
    fl_meas: np.ndarray,
    bp_meas: np.ndarray,
    pf_currents: np.ndarray,
    ip_meas: float,
    b_centr: float,
    r_centr: float = 1.0,
    time_s: float = 0.25,
    shot: int = 0,
    ref_mask: np.ndarray | None = None,
    gs_mod: Any | None = None,
    init_r: float = 0.85,
    init_z: float = 0.0,
) -> tuple[dict[str, Any], EquilibriumSnapshot | None]:
    """Run Tokamak Energy Rust `gsfit_rs` magnetics-only inverse Grad-Shafranov solve."""
    import gsfit_rs

    t_start = time.time()
    fl_m = np.asarray(fl_meas, dtype=np.float64).reshape(-1)
    bp_m = np.asarray(bp_meas, dtype=np.float64).reshape(-1)
    pf_i = np.nan_to_num(np.asarray(pf_currents, dtype=np.float64).reshape(-1), nan=0.0)
    ip_val = float(ip_meas)
    times_arr = np.array([time_s - 0.005, time_s, time_s + 0.005], dtype=np.float64)
    times_rec = np.array([time_s], dtype=np.float64)

    coil_groups = (
        "p2_inner_lower", "p2_inner_upper", "p2_outer_lower", "p2_outer_upper",
        "p3_lower", "p3_upper", "p4_lower", "p4_upper", "p5_lower", "p5_upper", "sol",
    )
    fl_names = (
        "CC03", "CC04", "CC05", "CC07", "CC09",
        "P3L/4", "P3U/1", "P3U/4", "P4L/1", "P4L/4",
        "P4U/4", "P5L/1", "P5L/4", "P5U/1", "P6L/1",
    )

    coils = gsfit_rs.Coils()
    for idx, cname in enumerate(coil_groups):
        cr = np.asarray(pf_zarr[f"{cname}_r"][:], dtype=np.float64)
        cz = np.asarray(pf_zarr[f"{cname}_z"][:], dtype=np.float64)
        coils.add_pf_coil(
            name=cname,
            r=cr,
            z=cz,
            d_r=np.zeros_like(cr),
            d_z=np.zeros_like(cz),
            time=times_arr,
            measured=np.full(3, float(pf_i[idx]), dtype=np.float64),
        )

    bp_probes = gsfit_rs.BpProbes()
    for i in range(len(mach.bp_r)):
        val = float(bp_m[i])
        ok = bool(math.isfinite(val))
        bp_probes.add_sensor(
            name=f"BP_{i:02d}",
            geometry_angle_pol=float(mach.bp_ang[i]),
            geometry_r=float(mach.bp_r[i]),
            geometry_z=float(mach.bp_z[i]),
            fit_settings_comment="",
            fit_settings_expected_value=0.15,
            fit_settings_include=ok,
            fit_settings_weight=(1.0 if ok else 0.0),
            time=times_arr,
            measured=np.full(3, val if ok else 0.0, dtype=np.float64),
        )

    flux_loops = gsfit_rs.FluxLoops()
    for i, nm in enumerate(fl_names):
        val = float(fl_m[i])
        ok = bool(math.isfinite(val) and abs(val) > 1e-3)
        flux_loops.add_sensor(
            name=nm,
            geometry_r=float(mach.fl_r[i]),
            geometry_z=float(mach.fl_z[i]),
            fit_settings_comment="",
            fit_settings_expected_value=0.50,
            fit_settings_include=ok,
            fit_settings_weight=(1.0 if ok else 0.0),
            time=times_arr,
            measured=np.full(3, val if ok else 0.0, dtype=np.float64),
        )

    rog = gsfit_rs.RogowskiCoils()
    rog.add_sensor(
        name="Ip_rog",
        r=mach.lim_r.copy(),
        z=mach.lim_z.copy(),
        fit_settings_comment="",
        fit_settings_expected_value=500_000.0,
        fit_settings_include=True,
        fit_settings_weight=100.0,
        time=times_arr,
        measured=np.full(3, ip_val, dtype=np.float64),
        gaps_r=np.array([]),
        gaps_z=np.array([]),
        gaps_d_r=np.array([]),
        gaps_d_z=np.array([]),
        gaps_name=[],
    )

    wall_rs = gsfit_rs.Wall()
    wall_rs.add_limiter_unit(name="mast_limiter", r=mach.lim_r.copy(), z=mach.lim_z.copy())

    tf_rs = gsfit_rs.Tf()
    tf_rs.set_r0(float(r_centr))
    tf_rs.set_b_field_phi_vacuum_r(time=times_arr, data=np.full(3, float(b_centr * r_centr), dtype=np.float64))

    passives = gsfit_rs.Passives()
    isoflux = gsfit_rs.Isoflux()
    isoflux_bnd = gsfit_rs.IsofluxBoundary()
    pressure = gsfit_rs.Pressure()
    stat_pt = gsfit_rs.StationaryPoint()
    dialoop = gsfit_rs.Dialoop()

    p_prime_sf = gsfit_rs.EfitPolynomial(2, np.array([[0.0, 4.5e-7]], dtype=np.float64))
    ff_prime_sf = gsfit_rs.EfitPolynomial(2, np.array([[0.0, 1.7]], dtype=np.float64))
    psi_n = np.linspace(0.0, 1.0, 65, dtype=np.float64)

    # Try Picard-seeded full MAST ellipse first (safely clamped inside limiter), then neutral fallback
    seed_r = float(np.clip(init_r, 0.80, 1.05)) if math.isfinite(init_r) else 0.85
    seed_z = float(np.clip(init_z, -0.20, 0.20)) if math.isfinite(init_z) else 0.0
    seed_attempts = [
        (seed_r, seed_z, 0.50, 1.60),
        (0.88, 0.0, 0.45, 1.45),
    ]

    bp_probes.greens_with_coils(coils)
    flux_loops.greens_with_coils(coils)
    rog.greens_with_coils(coils)
    bp_probes.greens_with_passives(passives)
    flux_loops.greens_with_passives(passives)
    rog.greens_with_passives(passives)
    isoflux.greens_with_coils(coils)
    isoflux.greens_with_passives(passives)
    isoflux_bnd.greens_with_coils(coils)
    isoflux_bnd.greens_with_passives(passives)
    pressure.greens_with_coils(coils)
    pressure.greens_with_passives(passives)
    stat_pt.greens_with_coils(coils)
    stat_pt.greens_with_passives(passives)

    ep = gsfit_rs.imas.equilibrium_paths
    ts0 = ep.time_slice[0]
    plasma = None
    last_err = "NoMagneticAxisFound"
    for sr, sz, sa, sk in seed_attempts:
        p_cand = gsfit_rs.Plasma(
            len(mach.R),
            len(mach.Z),
            float(mach.R[0]),
            float(mach.R[-1]),
            float(mach.Z[0]),
            float(mach.Z[-1]),
            psi_n,
            p_prime_sf,
            ff_prime_sf,
            ip_val,
            sr,
            sz,
            sa,
            sk,
            80,
            0,
            1,
            1e-4,
            False,
            0.1,
            times_rec,
            False,
            1e-4,
        )
        p_cand.greens_with_coils(coils)
        p_cand.greens_with_passives(passives)
        bp_probes.greens_with_plasma(p_cand)
        flux_loops.greens_with_plasma(p_cand)
        rog.greens_with_plasma(p_cand)
        isoflux.greens_with_plasma(p_cand)
        isoflux_bnd.greens_with_plasma(p_cand)
        pressure.greens_with_plasma(p_cand)
        stat_pt.greens_with_plasma(p_cand)
        try:
            gsfit_rs.solve_grad_shafranov(
                p_cand, wall_rs, tf_rs, coils, passives, bp_probes, flux_loops, rog,
                isoflux, isoflux_bnd, pressure, stat_pt, dialoop, pulse_schedule=None,
            )
            r_mag = float(p_cand.get(ts0.global_quantities.magnetic_axis.r))
            z_mag = float(p_cand.get(ts0.global_quantities.magnetic_axis.z))
            if math.isfinite(r_mag) and math.isfinite(z_mag):
                plasma = p_cand
                break
            last_err = "NoMagneticAxisFound"
        except BaseException as exc:  # catches Rust PanicException if unphysical inputs prevent convergence
            last_err = f"{type(exc).__name__}: {exc}"

    if plasma is None:
        return {
            "converged": False,
            "error": last_err,
            "wall_ms": (time.time() - t_start) * 1e3,
        }, None

    snap = snapshot_from_gsfit_rs(
        plasma, mach, shot=shot, time_s=time_s, b_centr=b_centr, r_centr=r_centr, time_idx=0
    )
    iou = float("nan")
    if ref_mask is not None and gs_mod is not None:
        _, _, _, _, mask_rs = gs_mod._find_axis_and_boundary(
            snap.psi_rz, mach, ip_sign=(1.0 if ip_val >= 0.0 else -1.0)
        )
        iou = float(gs_mod.lcfs_mask_iou(mask_rs, ref_mask))

    metrics = {
        "converged": True,
        "wall_ms": (time.time() - t_start) * 1e3,
        "r_mag": snap.r_mag,
        "z_mag": snap.z_mag,
        "ip_fit": snap.ip,
        "q_axis": snap.q_axis,
        "q95": snap.q95,
        "kappa": snap.kappa,
        "beta_pol": snap.beta_pol,
        "beta_n": snap.beta_n,
        "li": snap.li,
        "lcfs_iou_vs_ref": iou,
    }
    return metrics, snap


# ---------------------------------------------------------------------------
# Section 3: FreeGSNKE Forward Free-Boundary Magnetic & Equilibrium Verifier
# ---------------------------------------------------------------------------


# The 11 PF groups TokaMark v1 / IGNITE `pf_active-coil_current` + `solenoid_current` carry
TOKAMARK_PF_GROUPS: tuple[str, ...] = (
    "p2_inner_lower", "p2_inner_upper", "p2_outer_lower", "p2_outer_upper",
    "p3_lower", "p3_upper", "p4_lower", "p4_upper", "p5_lower", "p5_upper", "sol",
)
# P6L/P6U (vertical control) are measured in FAIR-MAST `pf_active/coil_current` but are not in
# TokaMark v1, so IGNITE does not predict them.
FAIRMAST_P6_CHANNELS: dict[str, str] = {"p6_lower": "P6L", "p6_upper": "P6U"}
# `coil_cases` has geometry but no current trace in FAIR-MAST and overlaps the PF coils.
PASSIVE_SKIP_GROUPS: tuple[str, ...] = ("coil_cases",)
# FAIR-MAST carries no passive-conductor resistivities. 7.4e-7 Ohm m (304L stainless steel) is an
# assumption for every element; the static FreeGSNKE solve does not use it, TokaMaker's
# gamma_VDE and tau_wall do.
ASSUMED_PASSIVE_ETA_OHM_M: float = 7.4e-7


def load_fairmast_passive_elements(z_root: Any) -> list[dict[str, Any]]:
    """FAIR-MAST `pf_passive` conductor elements (EFIT machine description), one dict per element.

    EFIT parallelograms (non-zero shapeAngle1/2, 8 of 78 elements in the 24649 geometry) are kept as rectangles of
    the same centre, width and height; `angled` marks them.
    """
    pp = z_root["pf_passive"]
    groups = sorted({k[:-2] for k in pp.keys() if k.endswith("_r")})
    out: list[dict[str, Any]] = []
    for g in groups:
        if g in PASSIVE_SKIP_GROUPS or f"{g}_current" not in pp:
            continue
        r = np.asarray(pp[f"{g}_r"][:], dtype=np.float64).reshape(-1)
        zz = np.asarray(pp[f"{g}_z"][:], dtype=np.float64).reshape(-1)
        w = np.abs(np.asarray(pp[f"{g}_width"][:], dtype=np.float64).reshape(-1))
        h = np.abs(np.asarray(pp[f"{g}_height"][:], dtype=np.float64).reshape(-1))
        a1 = np.asarray(pp[f"{g}_shapeAngle1"][:], dtype=np.float64).reshape(-1) if f"{g}_shapeAngle1" in pp else np.zeros_like(r)
        a2 = np.asarray(pp[f"{g}_shapeAngle2"][:], dtype=np.float64).reshape(-1) if f"{g}_shapeAngle2" in pp else np.zeros_like(r)
        for i in range(r.size):
            out.append({
                "name": f"{g}_{i}", "group": g, "index": i,
                "R": float(r[i]), "Z": float(zz[i]), "dR": float(w[i]), "dZ": float(h[i]),
                "angled": bool(a1[i] != 0.0 or a2[i] != 0.0),
            })
    return out


def load_fairmast_p6_and_passive_currents(
    z_root: Any, t_s: float, elements: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """Measured P6L/P6U and passive-element currents [A] at the FAIR-MAST sample nearest `t_s`."""
    pa = z_root["pf_active"]
    t_pa = np.asarray(pa["time"][:], dtype=np.float64)
    i = int(np.argmin(np.abs(t_pa - t_s)))
    chans = [str(c).strip().upper() for c in pa["current_channel"][:]]
    p6: dict[str, float] = {}
    for g, ch in FAIRMAST_P6_CHANNELS.items():
        p6[g] = float(pa["coil_current"][chans.index(ch), i]) if ch in chans else float("nan")

    pp = z_root["pf_passive"]
    t_pp = np.asarray(pp["time"][:], dtype=np.float64)
    j = int(np.argmin(np.abs(t_pp - t_s)))
    passive: dict[str, float] = {}
    cur_cache: dict[str, np.ndarray] = {}
    for e in elements:
        g = str(e["group"])
        if g not in cur_cache:
            cur_cache[g] = np.asarray(pp[f"{g}_current"][:], dtype=np.float64).reshape(-1, t_pp.size)
        passive[str(e["name"])] = float(cur_cache[g][int(e["index"]), j])
    return {
        "p6": p6,
        "passive": passive,
        "dt_pf_active_s": float(abs(t_pa[i] - t_s)),
        "dt_pf_passive_s": float(abs(t_pp[j] - t_s)),
    }


class FreeGSNKEMASTVerifier:
    """FAIR-MAST machine in FreeGSNKE: 11 PF groups + P6L/P6U + passive conductors + limiter.

    The forward solve fixes every coil and passive current, so it tests whether the measured
    currents plus a two-parameter (beta_p, Ip) profile reproduce EFIT's plasma and the sensors.

    Measured 2026-12-07 on #28308 t=0.25 s (FreeGSNKE 4.0.0): the solve does not converge.
    The GS relative residual stalls at 1.6e-2 to 3e-2 (target 1e-5) with or without P6 and the
    passive currents, from the default or the EFIT initial flux, for either fvac sign and with
    1000 iterations; the plasma drifts to R_mag ~1.17 m (EFIT 0.94 m). Until that is understood
    the row is reported with `converged: False` and its numbers are not a verification.
    """

    def __init__(
        self,
        mach: Any,
        pf_zarr: Any,
        passive_elements: Sequence[Mapping[str, Any]] | None = None,
    ) -> None:
        from freegsnke import build_machine

        self.mach = mach
        self.pf_groups = TOKAMARK_PF_GROUPS
        self.p6_groups = tuple(FAIRMAST_P6_CHANNELS)
        active_coils: dict[str, Any] = {}
        for cname in self.pf_groups + self.p6_groups:
            cr = np.asarray(pf_zarr[f"{cname}_r"][:], dtype=np.float64)
            cz = np.asarray(pf_zarr[f"{cname}_z"][:], dtype=np.float64)
            dw = float(np.median(np.asarray(pf_zarr[f"{cname}_width"][:], dtype=np.float64))) if f"{cname}_width" in pf_zarr else 0.02
            dh = float(np.median(np.asarray(pf_zarr[f"{cname}_height"][:], dtype=np.float64))) if f"{cname}_height" in pf_zarr else 0.02
            active_coils[cname] = {
                "R": cr,
                "Z": cz,
                "dR": max(dw, 1e-3),
                "dZ": max(dh, 1e-3),
                "resistivity": 1.7e-8,
                "polarity": 1.0,
                "multiplier": 1.0,
            }
        self.passive_names: tuple[str, ...] = tuple(str(e["name"]) for e in (passive_elements or ()))
        passive_data = []
        for e in passive_elements or ():
            r0, z0, hw, hh = float(e["R"]), float(e["Z"]), 0.5 * float(e["dR"]), 0.5 * float(e["dZ"])
            passive_data.append({
                "R": [r0 - hw, r0 + hw, r0 + hw, r0 - hw],
                "Z": [z0 - hh, z0 - hh, z0 + hh, z0 + hh],
                "resistivity": ASSUMED_PASSIVE_ETA_OHM_M,
                "name": str(e["name"]),
            })
        limiter_data = [{"R": float(r), "Z": float(zv)} for r, zv in zip(mach.lim_r, mach.lim_z)]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.tokamak = build_machine.tokamak(
                active_coils_data=active_coils,
                passive_coils_data=passive_data or None,
                limiter_data=limiter_data,
            )

    def solve_forward(
        self,
        *,
        pf_currents: np.ndarray,
        ip: float,
        beta_pol: float,
        fvac: float,
        p6_currents: Mapping[str, float] | None = None,
        passive_currents: Mapping[str, float] | None = None,
        fl_meas: np.ndarray | None = None,
        bp_meas: np.ndarray | None = None,
        ref_mask: np.ndarray | None = None,
        gs_mod: Any | None = None,
        target_relative_tolerance: float = 1e-5,
    ) -> dict[str, Any]:
        from freegsnke.equilibrium_update import Equilibrium
        from freegsnke.GSstaticsolver import NKGSsolver
        from freegsnke.jtor_update import ConstrainBetapIp

        t0 = time.time()
        pf_i = np.asarray(pf_currents, dtype=np.float64).reshape(-1)
        if pf_i.size != len(self.pf_groups) or not np.all(np.isfinite(pf_i)):
            bad = [self.pf_groups[k] for k in np.flatnonzero(~np.isfinite(pf_i)) if k < len(self.pf_groups)]
            return {"converged": False, "error": f"PF currents missing/non-finite: size={pf_i.size}, nan={bad}"}
        if not math.isfinite(beta_pol):
            return {"converged": False, "error": "beta_pol is not finite"}
        p6 = dict(p6_currents or {})
        if any(not math.isfinite(float(p6.get(g, float("nan")))) for g in self.p6_groups):
            return {"converged": False, "error": f"P6 currents missing/non-finite: {p6}"}
        pas = dict(passive_currents or {})
        missing_pas = [n for n in self.passive_names if not math.isfinite(float(pas.get(n, float("nan"))))]
        if missing_pas:
            return {"converged": False, "error": f"{len(missing_pas)} passive currents missing, e.g. {missing_pas[:3]}"}

        for idx, cname in enumerate(self.pf_groups):
            self.tokamak.set_coil_current(cname, float(pf_i[idx]))
        for g in self.p6_groups:
            self.tokamak.set_coil_current(g, float(p6[g]))
        for n in self.passive_names:
            self.tokamak.set_coil_current(n, float(pas[n]))

        bp_used = float(np.clip(beta_pol, 0.05, 2.5))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            eq_fg = Equilibrium(
                tokamak=self.tokamak,
                Rmin=float(self.mach.R[0]),
                Rmax=float(self.mach.R[-1]),
                Zmin=float(self.mach.Z[0]),
                Zmax=float(self.mach.Z[-1]),
                nx=len(self.mach.R),
                ny=len(self.mach.Z),
            )
            profiles = ConstrainBetapIp(
                eq_fg, betap=bp_used, Ip=float(ip), fvac=float(fvac), alpha_m=1.0, alpha_n=1.5
            )
            solver = NKGSsolver(eq_fg)
            try:
                solver.solve(
                    eq_fg, profiles, constrain=None, target_relative_tolerance=target_relative_tolerance,
                    verbose=False, suppress=True,
                )
            except Exception as exc:
                return {
                    "converged": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "wall_ms": (time.time() - t0) * 1e3,
                }
        rel_change = float(getattr(solver, "relative_change", float("nan")))

        psi_fg = np.asarray(eq_fg.psi(), dtype=np.float64).T  # FreeGSNKE (nR, nZ) -> (nZ, nR)
        ip_fg = float(eq_fg.plasmaCurrent())
        spl_fg = interpolate.RectBivariateSpline(self.mach.Z, self.mach.R, psi_fg, kx=3, ky=3)
        fl_pred = 2.0 * math.pi * spl_fg.ev(self.mach.fl_z, self.mach.fl_r)
        br_pred = -spl_fg.ev(self.mach.bp_z, self.mach.bp_r, dx=1, dy=0) / self.mach.bp_r
        bz_pred = +spl_fg.ev(self.mach.bp_z, self.mach.bp_r, dx=0, dy=1) / self.mach.bp_r
        bp_pred = br_pred * np.cos(self.mach.bp_ang) + bz_pred * np.sin(self.mach.bp_ang)

        out: dict[str, Any] = {
            "converged": bool(math.isfinite(rel_change) and rel_change <= target_relative_tolerance),
            "gs_relative_residual": rel_change,
            "wall_ms": (time.time() - t0) * 1e3,
            "ip_fg": ip_fg,
            "beta_pol_used": bp_used,
            "beta_pol_clipped": bool(bp_used != float(beta_pol)),
            "n_passive_conductors": len(self.passive_names),
            "passive_current_total_a": float(sum(pas.get(n, 0.0) for n in self.passive_names)),
            "p6_currents_a": {g: float(p6[g]) for g in self.p6_groups},
        }
        if gs_mod is not None:
            r_fg, z_fg, _, _, mask_fg = gs_mod._find_axis_and_boundary(
                psi_fg, self.mach, ip_sign=(1.0 if ip >= 0.0 else -1.0)
            )
            out["r_mag"] = float(r_fg)
            out["z_mag"] = float(z_fg)
            if ref_mask is not None:
                out["lcfs_iou_vs_ref"] = float(gs_mod.lcfs_mask_iou(mask_fg, ref_mask))

        if fl_meas is not None:
            fl_m = np.asarray(fl_meas, dtype=np.float64).reshape(-1)
            ok_fl = np.isfinite(fl_m) & (np.abs(fl_m) > 1e-3)
            if ok_fl.any():
                out["fwd_med_fl_mWb"] = float(np.median(np.abs(fl_pred[ok_fl] - fl_m[ok_fl])) * 1e3)
        if bp_meas is not None:
            bp_m = np.asarray(bp_meas, dtype=np.float64).reshape(-1)
            ok_bp = np.isfinite(bp_m)
            if ok_bp.any():
                out["fwd_med_bp_mT"] = float(np.median(np.abs(bp_pred[ok_bp] - bp_m[ok_bp])) * 1e3)
        return out


# ---------------------------------------------------------------------------
# Section 4: TokaMaker (OpenFUSIONToolkit) FEM Equilibrium + VDE Stability
# ---------------------------------------------------------------------------


def _passive_mesh_polygons(
    elements: Sequence[Mapping[str, Any]],
    lim_pts: np.ndarray,
    coil_boxes: Sequence[Any],
    *,
    gap_m: float = 0.003,
    merge_tol_m: float = 0.002,
) -> tuple[list[tuple[str, np.ndarray]], dict[str, Any]]:
    """Conductor polygons for the TokaMaker mesh from FAIR-MAST passive elements.

    TokaMaker regions may not overlap or share edges ("unclaimed region" error). Elements
    closer than `merge_tol_m` (4 overlapping `mid` pairs, touching wall segments) are merged
    into one region each. Elements that reach inside the limiter polygon or a coil box
    (within `gap_m`) are dropped, not clipped: clipped polygons made Triangle hang (no mesh
    after 240 s, 2026-12-07). Dropping happens before merging so one bad element does not
    take its neighbours with it. The dropped elements are listed in the summary.
    Returns [(region_name, polygon (n, 2))] and a summary.
    """
    from shapely.geometry import Polygon, box
    from shapely.ops import unary_union

    keep_out = unary_union([Polygon(lim_pts).buffer(gap_m)] + [cb.buffer(gap_m) for cb in coil_boxes])
    shapes: list[tuple[list[str], Any]] = []
    dropped: list[str] = []
    for e in elements:
        r0, z0, hw, hh = float(e["R"]), float(e["Z"]), 0.5 * float(e["dR"]), 0.5 * float(e["dZ"])
        b = box(r0 - hw, z0 - hh, r0 + hw, z0 + hh)
        if b.intersects(keep_out):
            dropped.append(str(e["name"]))
        else:
            shapes.append(([str(e["name"])], b))
    merged = True
    while merged:
        merged = False
        for i in range(len(shapes)):
            for j in range(i + 1, len(shapes)):
                if shapes[i][1].distance(shapes[j][1]) < merge_tol_m:
                    shapes[i] = (shapes[i][0] + shapes[j][0], unary_union([shapes[i][1], shapes[j][1]]))
                    del shapes[j]
                    merged = True
                    break
            if merged:
                break
    out: list[tuple[str, np.ndarray]] = []
    for names, shp in shapes:
        if shp.intersects(keep_out):  # a merged region bridged into the keep-out zone
            dropped.extend(names)
            continue
        shp = shp.buffer(merge_tol_m, join_style="mitre").buffer(-merge_tol_m, join_style="mitre")
        out.append(("+".join(names), np.asarray(shp.exterior.coords, dtype=np.float64)[:-1]))
    return out, {
        "n_elements": len(elements),
        "n_regions": len(out),
        "n_dropped": len(dropped),
        "dropped": dropped,
    }


class TokaMakerMASTRunner:
    """Persistent TokaMaker FEM model of MAST: 13 PF coils, FAIR-MAST passive conductors, limiter.

    The wall is the FAIR-MAST `pf_passive` conductor set (see `_passive_mesh_polygons`) with an
    assumed resistivity `ASSUMED_PASSIVE_ETA_OHM_M` for every element. FAIR-MAST has no
    resistivities, so gamma_VDE and tau_wall are not calibrated against MAST.
    """

    def __init__(
        self,
        geom_zarr: Path | str = DEFAULT_GEOM_ZARR,
        *,
        nthreads: int = 4,
        passive_eta_ohm_m: float = ASSUMED_PASSIVE_ETA_OHM_M,
    ) -> None:
        from OpenFUSIONToolkit import OFT_env
        from OpenFUSIONToolkit.TokaMaker import TokaMaker
        from OpenFUSIONToolkit.TokaMaker.meshing import gs_Domain
        from shapely.geometry import box

        z = _open_zarr_quiet(geom_zarr)
        pf = z["pf_active"]
        wall = z["wall"]
        lim_r = np.asarray(wall["limiter_r"][:], dtype=np.float64)
        lim_z = np.asarray(wall["limiter_z"][:], dtype=np.float64)
        lim_pts = np.column_stack([lim_r, lim_z])
        if np.hypot(*(lim_pts[0] - lim_pts[-1])) < 1e-4:
            lim_pts = lim_pts[:-1]

        coil_specs = (
            ("SOL", "sol"),
            ("P2IL", "p2_inner_lower"), ("P2IU", "p2_inner_upper"),
            ("P2OL", "p2_outer_lower"), ("P2OU", "p2_outer_upper"),
            ("P3L", "p3_lower"), ("P3U", "p3_upper"),
            ("P4L", "p4_lower"), ("P4U", "p4_upper"),
            ("P5L", "p5_lower"), ("P5U", "p5_upper"),
            ("P6L", "p6_lower"), ("P6U", "p6_upper"),
        )
        coil_rects: list[tuple[str, float, float, float, float]] = []
        for short, g in coil_specs:
            r = np.asarray(pf[f"{g}_r"][:], dtype=np.float64)
            zv = np.asarray(pf[f"{g}_z"][:], dtype=np.float64)
            rc, zc = float(r.mean()), float(zv.mean())
            w = min(max(float(r.max() - r.min()), 0.020), 0.12)
            h = max(float(zv.max() - zv.min()), 0.040)
            if short in ("P4L", "P4U"):
                h = min(h, 0.10)
            coil_rects.append((short, rc, zc, w, h))

        passive_polys, self.passive_mesh_info = _passive_mesh_polygons(
            load_fairmast_passive_elements(z),
            lim_pts,
            [box(rc - w / 2, zc - h / 2, rc + w / 2, zc + h / 2) for _, rc, zc, w, h in coil_rects],
        )
        self.passive_eta_ohm_m = float(passive_eta_ohm_m)

        mesh_dom = gs_Domain()
        mesh_dom.define_region("air", 0.14, "boundary")
        mesh_dom.define_region("plasma", 0.05, "plasma")
        mesh_dom.add_polygon(lim_pts, "plasma", parent_name="air")
        for k, (_, poly) in enumerate(passive_polys):
            ext = poly.max(axis=0) - poly.min(axis=0)
            dx_k = float(np.clip(0.5 * float(np.min(ext)), 0.01, 0.03))
            mesh_dom.define_region(f"PS{k:03d}", dx_k, "conductor", eta=self.passive_eta_ohm_m)
            mesh_dom.add_polygon(poly, f"PS{k:03d}", parent_name="air")
        self.passive_region_names = [nm for nm, _ in passive_polys]

        self.coil_names: list[str] = []
        for short, rc, zc, w, h in coil_rects:
            mesh_dom.define_region(short, 0.055, "coil")
            mesh_dom.add_rectangle(rc, zc, w, h, short, parent_name="air")
            self.coil_names.append(short)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mesh_pts, mesh_lc, mesh_reg = mesh_dom.build_mesh()
        self._oft_env = OFT_env(nthreads=int(nthreads))
        self.gs = TokaMaker(self._oft_env)
        self.gs.setup_mesh(mesh_pts, mesh_lc, mesh_reg)
        self.gs.setup_regions(cond_dict=mesh_dom.get_conductors(), coil_dict=mesh_dom.get_coils())
        self.gs.setup(order=2, F0=0.40)
        self.n_mesh_pts = int(len(mesh_pts))
        self.n_mesh_tris = int(len(mesh_lc))

    def evaluate_snapshot(self, snap: EquilibriumSnapshot) -> dict[str, Any]:
        """Solve FEM equilibrium matching `snap` & compute linear VDE growth rate + wall eddy tau_w."""
        t0 = time.time()
        ffp_y = np.maximum(snap.ffprime, 0.0).copy()
        pp_y = np.maximum(snap.pprime, 0.0).copy()
        if ffp_y.size > 0:
            ffp_y[-1] = 0.0
        if pp_y.size > 0:
            pp_y[-1] = 0.0
        if ffp_y.max() > 0:
            ffp_y = ffp_y / ffp_y.max()
        else:
            ffp_y = np.maximum(1.0 - snap.psi_norm, 0.0)
        if pp_y.max() > 0:
            pp_y = pp_y / pp_y.max()
        else:
            pp_y = np.maximum(1.0 - snap.psi_norm, 0.0)

        f0_abs = abs(float(snap.b_centr * snap.r_centr))
        pax = max(float(snap.pressure[0]), 100.0)
        try:
            self.gs.set_profiles(
                ffp_prof={"type": "linterp", "x": snap.psi_norm, "y": ffp_y},
                foffset=f0_abs,
                pp_prof={"type": "linterp", "x": snap.psi_norm, "y": pp_y},
            )
            self.gs.set_targets(Ip=abs(float(snap.ip)), pax=pax)

            n_iso = min(32, len(snap.lcfs_r))
            idx_iso = np.linspace(0, len(snap.lcfs_r) - 1, n_iso, endpoint=False).astype(int)
            iso_pts = np.column_stack([snap.lcfs_r[idx_iso], snap.lcfs_z[idx_iso]])
            self.gs.set_isoflux_constraints(iso_pts)
            reg_terms = [self.gs.coil_reg_term({c: 1.0}, target=0.0, weight=1e-2) for c in self.coil_names]
            self.gs.set_coil_reg(reg_terms=reg_terms)

            self.gs.init_psi(snap.r_geo, snap.z_geo, snap.a_minor, snap.kappa, snap.delta)
            eq_tm = self.gs.solve()
            stats = eq_tm.get_stats()
            eig_hi, _ = eq_tm.compute_linear_stability(omega=1e3, nmodes=4)
            eig_lo, _ = eq_tm.compute_linear_stability(omega=1e1, nmodes=4)
        except Exception as exc:
            return {
                "converged": False,
                "error": f"{type(exc).__name__}: {exc}",
                "wall_ms": (time.time() - t0) * 1e3,
            }

        e_all = np.concatenate([np.asarray(eig_hi, dtype=np.float64), np.asarray(eig_lo, dtype=np.float64)])
        pos = e_all[e_all > 0.0]
        neg = e_all[e_all < 0.0]
        gamma_vde = float(np.max(pos)) if pos.size > 0 else float(np.max(e_all))
        tau_vde_ms = float(1e3 / gamma_vde) if gamma_vde > 1e-6 else float("inf")
        wall_decay = float(np.max(neg)) if neg.size > 0 else float("nan")
        tau_wall_ms = float(-1e3 / wall_decay) if (math.isfinite(wall_decay) and wall_decay < -1e-6) else float("nan")

        return {
            "converged": True,
            "wall_ms": (time.time() - t0) * 1e3,
            "ip": float(stats["Ip"]),
            "r_geo": float(stats["R_geo"]),
            "a_geo": float(stats["a_geo"]),
            "kappa": float(stats["kappa"]),
            "q0": float(stats["q_0"]),
            "q95": float(stats["q_95"]),
            "beta_pol": float(stats["beta_pol"]) / 100.0,  # TokaMaker reports beta_pol in %
            "beta_tor_pct": float(stats["beta_tor"]),
            "beta_n": float(stats["beta_n"]),
            "li": float(stats["l_i"]),
            "gamma_vde_s_inv": gamma_vde,
            "tau_vde_ms": tau_vde_ms,
            "vde_unstable": bool(gamma_vde > 0.0),
            "wall_eddy_decay_s_inv": wall_decay,
            "tau_wall_ms": tau_wall_ms,
            "eig_vals_hi": [float(v) for v in eig_hi],
            "eig_vals_lo": [float(v) for v in eig_lo],
        }


# ---------------------------------------------------------------------------
# Section 5: EPFL CHEASE & Princeton DCON Ideal MHD Stability Gates
# ---------------------------------------------------------------------------


def run_chease_fixed_boundary(
    snap: EquilibriumSnapshot,
    *,
    chease_bin: Path = DEFAULT_GPEC_BIN_DIR / "chease",
    timeout_s: int = 30,
) -> dict[str, Any]:
    """Run compiled EPFL `CHEASE` fixed-boundary bicubic-Hermite solver directly on COCOS-3 gEQDSK."""
    if not Path(chease_bin).is_file():
        return {"available": False, "error": f"CHEASE binary not found at {chease_bin}"}

    t0 = time.time()
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        export_geqdsk(snap, tdp / "EXPEQ", target_cocos=3, verify_freeqdsk=False)
        (tdp / "chease_namelist").write_text(
            f"""*** SimulatorBench v2 CHEASE MAST #{snap.shot} t={snap.time_s:.4f}s
***
***
***
 &EQDATA
  NEQDSK=1,
  COCOS_IN=3,
  COCOS_OUT=3,
  NSURF=6,
  NPPFUN=4,
  NSTTP=1,
  NPROPT=1,
  NS=32,
  NT=32,
  NPSI=65,
  NCHI=65,
  NIDEAL=6,
  NBAL=1,
  EPSLON=1.0E-6,
  TENSBND=-0.01,
  TENSPROF=-0.01,
  NVERBOSE=1,
 /
""",
            encoding="utf-8",
        )
        res = subprocess.run(
            [str(chease_bin)], cwd=td, capture_output=True, text=True, timeout=timeout_s
        )
        out_eq = tdp / "EQDSK_COCOS_03.OUT"
        ip_m = re.search(r"TOTAL CURRENT --> \[A\]\s+([-+0-9.Ee]+)", res.stdout)
        bp_m = re.search(r"([-+0-9.Ee]+)\s+POLOIDAL BETA", res.stdout)
        bt_m = re.search(r"([-+0-9.Ee]+)\s+BETA_EXP=", res.stdout)
        ar_m = re.search(r"([-+0-9.Ee]+)\s+ASPECT RATIO", res.stdout)
        ip_ch = float(ip_m.group(1)) if ip_m else float("nan")
        bp_ch = float(bp_m.group(1)) if bp_m else float("nan")
        bt_ch_pct = float(bt_m.group(1)) * 100.0 if bt_m else float("nan")
        ar_ch = float(ar_m.group(1)) if ar_m else float("nan")
        out: dict[str, Any] = {
            "available": True,
            "converged": bool(res.returncode == 0 and out_eq.is_file() and math.isfinite(ip_ch)),
            "returncode": int(res.returncode),
            "wall_ms": (time.time() - t0) * 1e3,
            # CHEASE rescales the solution to the input Ip, so this equals |Ip_in| (measured
            # 2026-12-07: relative difference 0.0 on #28308); it is not a check.
            "ip_chease_a": ip_ch,
            "beta_pol_chease": bp_ch,
            "beta_pol_rel_err": abs(bp_ch - snap.beta_pol) / max(abs(snap.beta_pol), 1e-6) if math.isfinite(bp_ch) else float("nan"),
            "beta_exp_pct": bt_ch_pct,
            "aspect_ratio": ar_ch,
        }
        if not out["converged"]:
            # CHEASE can exit 0 without writing its output (seen 2026-12-07 on persistence rows
            # with q0 ~ 0.3); keep its last words so the failure has a reason in the report.
            tail = "\n".join((res.stdout or "").strip().splitlines()[-6:])
            out["error"] = (
                f"returncode={res.returncode}, output_eqdsk={out_eq.is_file()}, "
                f"total_current_parsed={ip_m is not None}; stdout tail: {tail}"
                + (f"; stderr: {res.stderr.strip()[-300:]}" if (res.stderr or "").strip() else "")
            )
        # Consistency check: q recomputed by CHEASE from the input p', FF' and boundary vs the
        # input equilibrium's q(psi_norm).
        if out_eq.is_file():
            from freeqdsk import geqdsk

            try:
                with open(out_eq, "r", encoding="utf-8") as fh:
                    g_out = geqdsk.read(fh)
                q_ch = np.abs(np.asarray(g_out.qpsi, dtype=np.float64))
                pn_ch = np.linspace(0.0, 1.0, q_ch.size)
                q_in = np.interp(pn_ch, snap.psi_norm, snap.qpsi)
                core = (pn_ch >= 0.1) & (pn_ch <= 0.9)
                out["q_axis_chease"] = float(q_ch[0])
                out["q95_chease"] = float(np.interp(0.95, pn_ch, q_ch))
                out["q_axis_rel_err"] = abs(float(q_ch[0]) - snap.q_axis) / max(snap.q_axis, 1e-6)
                out["q95_rel_err"] = abs(out["q95_chease"] - snap.q95) / max(snap.q95, 1e-6)
                out["q_profile_med_rel_err_0p1_0p9"] = float(np.median(np.abs(q_ch[core] - q_in[core]) / np.maximum(q_in[core], 1e-6)))
                out["input_qpsi_source"] = snap.qpsi_source
            except (OSError, ValueError) as exc:
                out["q_compare_error"] = f"{type(exc).__name__}: {exc}"
        return out


def run_dcon_ideal_mhd(
    snap: EquilibriumSnapshot,
    *,
    dcon_bin: Path = DEFAULT_GPEC_BIN_DIR / "dcon",
    vac_in_template: Path = DEFAULT_GPEC_BIN_DIR / "vac.in",
    nn: int = 1,
    qlow: float = 0.0,
    timeout_s: int = 300,
) -> dict[str, Any]:
    """Run compiled Princeton `DCON` (`PrincetonUniversity/GPEC`) ideal MHD stability gate.

    `qlow` is DCON's lower q bound for the integration. The default 0.0 starts at `psilow`
    (near the axis), so when q_axis < 1 the q = 1 surface and the n = 1 internal kink are
    inside the domain; a qlow above q_axis would skip them.
    `timeout_s`: DCON takes 19-37 s per equilibrium on node13 when idle; one run exceeded 90 s
    at load average 527 (2026-12-07), hence the 300 s default.
    """
    import netCDF4 as nc

    if not Path(dcon_bin).is_file() or not Path(vac_in_template).is_file():
        return {"available": False, "error": f"DCON binary or vac.in not found under {dcon_bin.parent}"}

    t0 = time.time()
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        gname = f"g{snap.shot:06d}.eqdsk"
        export_geqdsk(snap, tdp / gname, target_cocos=3, verify_freeqdsk=False)
        shutil.copyfile(vac_in_template, tdp / "vac.in")
        (tdp / "equil.in").write_text(
            f"""&EQUIL_CONTROL
    eq_type="efit"
    eq_filename="{gname}"
    jac_type="pest"
    grid_type="ldp"
    psilow=1e-2
    psihigh=0.990
    mpsi=96
    mtheta=128
    etol=1e-6
/
&EQUIL_OUTPUT
    gse_flag=f out_eq_1d=f bin_eq_1d=f out_eq_2d=f bin_eq_2d=f out_2d=f bin_2d=f
/
""",
            encoding="utf-8",
        )
        (tdp / "dcon.in").write_text(
            f"""&DCON_CONTROL
    bal_flag=t mat_flag=f ode_flag=t vac_flag=t mer_flag=t
    sas_flag=f psiedge=0.990 qlow={float(qlow):.4f} qhigh=20.0
    nn={int(nn)} delta_mlow=6 delta_mhigh=6 mthvac=256
    kin_flag=f con_flag=f tol_nr=1e-5 tol_r=1e-6 crossover=1e-2 singfac_min=1e-4 ucrit=1e3
    termbycross_flag=f
/
&DCON_OUTPUT
    out_fund=f crit_break=f ahb_flag=f bin_euler=f bin_vac=f
    out_bal1=f bin_bal1=f out_bal2=f bin_bal2=f netcdf_out=t
/
""",
            encoding="utf-8",
        )
        try:
            res = subprocess.run(
                [str(dcon_bin)], cwd=td, capture_output=True, text=True, timeout=timeout_s
            )
        except subprocess.TimeoutExpired:
            return {"available": True, "converged": False, "error": f"DCON timeout ({timeout_s}s)", "qlow": float(qlow)}

        nc_path = tdp / f"dcon_output_n{int(nn)}.nc"
        if res.returncode != 0 or not nc_path.is_file():
            return {
                "available": True,
                "converged": False,
                "returncode": int(res.returncode),
                "wall_ms": (time.time() - t0) * 1e3,
                "error": (res.stderr or res.stdout)[-400:].strip(),
            }

        with nc.Dataset(nc_path, "r") as ds:
            wt = np.asarray(ds.variables["W_t_eigenvalue"][:], dtype=np.float64)
            wp = np.asarray(ds.variables["W_p_eigenvalue"][:], dtype=np.float64)
            wv = np.asarray(ds.variables["W_v_eigenvalue"][:], dtype=np.float64)
            di = np.asarray(ds.variables["di"][:], dtype=np.float64)
            dr = np.asarray(ds.variables["dr"][:], dtype=np.float64)
            ca1 = np.asarray(ds.variables["ca1"][:], dtype=np.float64)
            # W_t_eigenvalue has shape (2, mpert) = (real, imag) in DCON NetCDF
            wt_real = wt[0] if wt.ndim == 2 else wt
            wp_real = wp[0] if wp.ndim == 2 else wp
            min_wt = float(np.min(wt_real))
            min_wp = float(np.min(wp_real))
            min_wv = float(np.min(wv))
            # Parse explicit DCON stdout energy summary as cross-check
            m_en = re.search(
                r"Energies:\s*plasma\s*=\s*([-+0-9.Ee]+),\s*vacuum\s*=\s*([-+0-9.Ee]+),\s*real\s*=\s*([-+0-9.Ee]+)",
                res.stdout,
            )
            dw_plasma = float(m_en.group(1)) if m_en else min_wp
            dw_vac = float(m_en.group(2)) if m_en else min_wv
            dw_total = float(m_en.group(3)) if m_en else min_wt
            free_bnd_stable = ("All free-boundary modes stable" in res.stdout) and (dw_total > 0.0)
            # Mercier criterion: D_I < 0 is stable (Glasser-Greene-Johnson convention: D_I > 0 unstable)
            mercier_unstable_frac = float(np.mean(di > 0.0)) if di.size else float("nan")
            resistive_interchange_unstable_frac = float(np.mean(dr > 0.0)) if dr.size else float("nan")
            # Ballooning criterion ca1: ca1 > 0 is stable, ca1 < 0 unstable, and ca1 == 0 means DCON
            # did not test that surface. Measured 2026-12-07 on #28308 (97 surfaces): at t=0.38 s
            # 71 had ca1 > 0 and 26 ca1 == 0 (exactly the 26 Mercier-unstable ones), none < 0; at
            # t=0.25 s 37 were untested (31 Mercier-unstable + 6 others). Scaling the pressure to
            # 0.05 p (beta_N 0.07) turned all but those 6 into ca1 > 0, which only fits ca1 > 0 =
            # stable. The old `ca1 > 0 = unstable` reading reported 73-100 % unstable.
            ballooning_unstable_frac = float(np.mean(ca1 < 0.0)) if ca1.size else float("nan")
            ballooning_not_tested_frac = float(np.mean(ca1 == 0.0)) if ca1.size else float("nan")
            return {
                "available": True,
                "converged": True,
                "wall_ms": (time.time() - t0) * 1e3,
                "nn": int(nn),
                "qlow": float(qlow),
                "dw_plasma": dw_plasma,
                "dw_vacuum": dw_vac,
                "dw_total": dw_total,
                "min_wt_eigenvalue_real": min_wt,
                "ideal_free_boundary_stable": bool(free_bnd_stable),
                "mercier_unstable_frac": mercier_unstable_frac,
                "resistive_interchange_unstable_frac": resistive_interchange_unstable_frac,
                "ballooning_unstable_frac": ballooning_unstable_frac,
                "ballooning_not_tested_frac": ballooning_not_tested_frac,
                "n_surfaces": int(ca1.size),
                "q0": float(ds.getncattr("q0")),
                "q95": float(ds.getncattr("q95")),
                "betan": float(ds.getncattr("betan")),
                "betat_pct": float(ds.getncattr("betat")) * 100.0,
                "li1": float(ds.getncattr("li1")),
                "r_mag": float(ds.getncattr("ro")),
                "z_mag": float(ds.getncattr("zo")),
                "ip_ma": float(ds.getncattr("crnt")),
            }


# ---------------------------------------------------------------------------
# Section 6: ALFVEX (JAX CPU) Exact Boozer Transform + Alfvén Continuum &
#            Physics-Grounded Mirnov MHD-Spectroscopy Validator
# ---------------------------------------------------------------------------


def axisymmetric_eq_to_alfvex_boozer(
    snap: EquilibriumSnapshot,
    *,
    n_surf: int = 16,
    n_theta: int = 128,
    m_max: int = 12,
) -> tuple[Any, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Exact axisymmetric Boozer coordinate transform from COCOS-3 `EquilibriumSnapshot` -> `alfvex.Geometry`.

    Uses closed contour tracing of `psi(Z, R)` and exact poloidal arc-length Boozer quadrature:
      G(psi) = |F(psi)| = |R B_phi|,
      I(psi) = (1 / 2pi) oint B_p dl = mu0 I_p(psi) / (2pi),
      q(psi) = (1 / 2pi) oint (G / (R^2 B_p)) dl,   iota = 1 / q,
      d(theta_B)/dl = (B^2 / B_p) / (q * (G + iota * I)),
      d(phi - zeta_B)/dl = G / (R^2 B_p) - q * d(theta_B)/dl.
    """
    import contourpy
    import jax.numpy as jnp
    from alfvex.geometry import Geometry

    spl = interpolate.RectBivariateSpline(snap.Z, snap.R, snap.psi_rz, kx=3, ky=3)
    f_spl = interpolate.CubicSpline(snap.psi_norm, np.abs(snap.fpol))
    p_spl = interpolate.CubicSpline(snap.psi_norm, np.maximum(snap.pressure, 0.0))

    psi_n_grid = np.linspace(0.05, 0.92, int(n_surf))
    cg = contourpy.contour_generator(snap.R, snap.Z, snap.psi_rz, name="serial", line_type="Separate")
    theta_u = np.linspace(0.0, 2.0 * math.pi, int(n_theta), endpoint=False)

    valid_pn: list[float] = []
    psi_vals: list[float] = []
    q_list: list[float] = []
    G_list: list[float] = []
    I_list: list[float] = []
    p_list: list[float] = []
    R_th_list: list[np.ndarray] = []
    Z_th_list: list[np.ndarray] = []
    B_th_list: list[np.ndarray] = []
    nu_th_list: list[np.ndarray] = []

    for pn in psi_n_grid:
        lev = snap.psi_axis + float(pn) * (snap.psi_boundary - snap.psi_axis)
        segs = cg.lines(lev)
        best = None
        for seg in segs:
            if len(seg) < 12 or np.hypot(*(seg[0] - seg[-1])) > 0.06:
                continue
            ang = np.unwrap(np.arctan2(seg[:, 1] - snap.z_mag, seg[:, 0] - snap.r_mag))
            if abs(ang[-1] - ang[0]) > 5.0:
                best = seg
                break
        if best is None:
            continue

        rc, zc = best[:, 0].copy(), best[:, 1].copy()
        if np.hypot(*(best[0] - best[-1])) < 1e-9:
            rc, zc = rc[:-1], zc[:-1]
        ang = np.unwrap(np.arctan2(zc - snap.z_mag, rc - snap.r_mag))
        if ang[-1] < ang[0]:
            rc, zc = rc[::-1], zc[::-1]
        outb = np.where(rc > snap.r_mag, np.abs(zc - snap.z_mag), 1e9)
        i0 = int(np.argmin(outb))
        rc = np.roll(rc, -i0)
        zc = np.roll(zc, -i0)

        rc_c = np.append(rc, rc[0])
        zc_c = np.append(zc, zc[0])
        dl = np.hypot(np.diff(rc_c), np.diff(zc_c))
        ell = np.concatenate([[0.0], np.cumsum(dl)])
        L_tot = float(ell[-1])
        if L_tot < 1e-4:
            continue

        n_quad = 512
        ell_q = np.linspace(0.0, L_tot, n_quad, endpoint=False)
        dl_q = L_tot / n_quad
        rq = np.interp(ell_q, ell, rc_c)
        zq = np.interp(ell_q, ell, zc_c)

        dpsi_dZ = spl.ev(zq, rq, dx=1, dy=0)
        dpsi_dR = spl.ev(zq, rq, dx=0, dy=1)
        Bp = np.maximum(np.hypot(dpsi_dR, dpsi_dZ) / np.maximum(rq, 1e-4), 1e-6)
        G_val = float(f_spl(pn))
        Bt = G_val / np.maximum(rq, 1e-4)
        Bmag = np.hypot(Bt, Bp)

        I_val = float(np.sum(Bp * dl_q) / (2.0 * math.pi))
        q_val = float(np.sum((G_val / (rq * rq * Bp)) * dl_q) / (2.0 * math.pi))
        if not (math.isfinite(q_val) and q_val > 0.1):
            continue
        iota_val = 1.0 / q_val

        dtheta_dl = (Bmag * Bmag / Bp) / (q_val * (G_val + iota_val * I_val))
        th_q = np.concatenate([[0.0], np.cumsum(dtheta_dl * dl_q)])
        th_q = th_q * (2.0 * math.pi / th_q[-1])

        dnu_dl = (G_val / (rq * rq * Bp)) - q_val * dtheta_dl
        nu_q = np.concatenate([[0.0], np.cumsum(dnu_dl * dl_q)])
        nu_q = nu_q - nu_q[0]
        nu_q = nu_q - np.linspace(0.0, nu_q[-1], len(nu_q))

        R_th_list.append(np.interp(theta_u, th_q, np.append(rq, rq[0])))
        Z_th_list.append(np.interp(theta_u, th_q, np.append(zq, zq[0])))
        B_th_list.append(np.interp(theta_u, th_q, np.append(Bmag, Bmag[0])))
        nu_th_list.append(np.interp(theta_u, th_q, nu_q))
        valid_pn.append(float(pn))
        psi_vals.append(abs(lev - snap.psi_axis))
        q_list.append(q_val)
        G_list.append(G_val)
        I_list.append(I_val)
        p_list.append(max(float(p_spl(pn)), 0.0))

    if len(valid_pn) < 4:
        raise ValueError(f"Only {len(valid_pn)} closed flux surfaces found for Boozer transform")

    psi_val_arr = np.asarray(psi_vals, dtype=np.float64)
    q_arr = np.asarray(q_list, dtype=np.float64)
    q0_use = snap.q_axis if (math.isfinite(snap.q_axis) and snap.q_axis > 0.1) else float(q_arr[0])
    psi_ext = np.concatenate([[0.0], psi_val_arr, [abs(snap.psi_boundary - snap.psi_axis)]])
    q_ext = np.concatenate([[q0_use], q_arr, [q_arr[-1] * 1.15]])
    phi_ext = np.concatenate([[0.0], np.cumsum(0.5 * (q_ext[:-1] + q_ext[1:]) * np.diff(psi_ext))]) * (2.0 * math.pi)
    phi_edge = float(phi_ext[-1])
    s_arr = phi_ext[1:-1] / phi_edge

    xm = np.arange(0, int(m_max) + 1, dtype=np.float64)
    xn = np.zeros_like(xm)
    ns, nm = len(s_arr), len(xm)
    rmnc = np.zeros((ns, nm)); rmns = np.zeros((ns, nm))
    zmnc = np.zeros((ns, nm)); zmns = np.zeros((ns, nm))
    bmnc = np.zeros((ns, nm)); bmns = np.zeros((ns, nm))
    pmnc = np.zeros((ns, nm)); pmns = np.zeros((ns, nm))
    gmnc = np.zeros((ns, nm)); gmns = np.zeros((ns, nm))
    G_arr = np.asarray(G_list, dtype=np.float64)
    I_arr = np.asarray(I_list, dtype=np.float64)
    iota_arr = 1.0 / q_arr

    def _fft_cs(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        c = np.fft.rfft(y) / len(y)
        cc = np.zeros(nm, dtype=np.float64)
        sc = np.zeros(nm, dtype=np.float64)
        cc[0] = float(c[0].real)
        for m in range(1, nm):
            cc[m] = float(2.0 * c[m].real)
            sc[m] = float(-2.0 * c[m].imag)
        return cc, sc

    for i in range(ns):
        rmnc[i], rmns[i] = _fft_cs(R_th_list[i])
        zmnc[i], zmns[i] = _fft_cs(Z_th_list[i])
        bmnc[i], bmns[i] = _fft_cs(B_th_list[i])
        pmnc[i], pmns[i] = _fft_cs(nu_th_list[i])
        jb_th = (G_arr[i] + iota_arr[i] * I_arr[i]) / (B_th_list[i] ** 2)
        gmnc[i], gmns[i] = _fft_cs(jb_th)

    geo = Geometry.from_arrays(
        1,
        axisymmetric=True,
        nfp_periodic=True,
        s=jnp.asarray(s_arr),
        xm=jnp.asarray(xm),
        xn=jnp.asarray(xn),
        bmnc=jnp.asarray(bmnc),
        bmns=jnp.asarray(bmns),
        rmnc=jnp.asarray(rmnc),
        rmns=jnp.asarray(rmns),
        zmnc=jnp.asarray(zmnc),
        zmns=jnp.asarray(zmns),
        pmnc=jnp.asarray(pmnc),
        pmns=jnp.asarray(pmns),
        gmnc=jnp.asarray(gmnc),
        gmns=jnp.asarray(gmns),
        iota=jnp.asarray(iota_arr),
        G=jnp.asarray(G_arr),
        I=jnp.asarray(I_arr),
    )
    return geo, np.asarray(valid_pn), s_arr, q_arr, np.asarray(p_list), phi_edge


def run_alfvex_continuum(
    snap: EquilibriumSnapshot,
    *,
    ne_psi_norm: np.ndarray,
    ne_m3: np.ndarray,
    n_modes: Sequence[int] = (1, 2, 3),
    ion_mass_amu: float = DEUTERIUM_AMU,
    n_surf: int = 16,
) -> dict[str, Any]:
    """Compute real `ALFVEX` shear-Alfvén & acoustic-coupled continua + TAE/EAE/BAE gap bounds."""
    from alfvex.continuum import continuum, mass_density, mode_family
    from alfvex.geometry import jacobian_check

    t0 = time.time()
    geo, psi_n_s, s_arr, q_arr, p_arr, phi_edge = axisymmetric_eq_to_alfvex_boozer(
        snap, n_surf=n_surf, n_theta=128, m_max=12
    )
    psi_prime_mean, rel_std = jacobian_check(geo, ntheta=64, nzeta=8)
    psi_prime_exact = phi_edge / (2.0 * math.pi)
    jac_ratio = float(np.mean(np.asarray(psi_prime_mean)) / max(psi_prime_exact, 1e-12))
    jac_med_rel_std = float(np.median(np.asarray(rel_std)))

    ne_s = np.interp(psi_n_s, ne_psi_norm, ne_m3)
    ne_s = np.maximum(ne_s, 1.0e18)
    rho_D = mass_density(ne_s, ion_mass_amu=ion_mass_amu)

    # Analytic local v_A(psi_n) and f_TAE(psi_n) = v_A / (4*pi*q*R0)
    b_axis = abs(snap.b_centr * snap.r_centr) / max(snap.r_mag, 0.2)
    va_ms = b_axis / np.sqrt(MU0 * np.asarray(rho_D, dtype=np.float64))
    f_tae_ana_khz = (va_ms / (4.0 * math.pi * q_arr * snap.r_mag)) * 1.0e-3

    # Compute ALFVEX shear-Alfven + acoustic continua for each toroidal mode n
    modes_out: dict[str, Any] = {}
    tae_lo_cands: list[float] = []
    tae_hi_cands: list[float] = []
    bae_hi_cands: list[float] = []

    for n_tor in n_modes:
        h = mode_family(n=int(n_tor), m_max=10, m_min=0)
        f_lb_khz = np.asarray(continuum(geo, h, rho_D), dtype=np.float64) * 1.0e-3
        f_ac_khz = np.asarray(continuum(geo, h, rho_D, pressure=p_arr), dtype=np.float64) * 1.0e-3
        # Branch 0 tip (lower TAE continuum tip) & Branch 1 floor (upper TAE continuum floor)
        # over core-to-midradius surfaces (0.15 <= psi_n <= 0.80) where TAEs localize
        core_m = (psi_n_s >= 0.15) & (psi_n_s <= 0.80)
        if not core_m.any():
            core_m = np.ones_like(psi_n_s, dtype=bool)
        b0_max = float(np.percentile(f_lb_khz[core_m, 0], 85))
        b1_min = float(np.percentile(f_lb_khz[core_m, 1], 15))
        bae_top = float(np.percentile(f_ac_khz[core_m, 1], 75))
        tae_lo_cands.append(b0_max)
        tae_hi_cands.append(b1_min)
        bae_hi_cands.append(bae_top)
        modes_out[f"n={int(n_tor)}"] = {
            "low_beta_branch0_med_khz": float(np.median(f_lb_khz[core_m, 0])),
            "low_beta_branch0_p85_khz": b0_max,
            "low_beta_branch1_p15_khz": b1_min,
            "low_beta_branch1_med_khz": float(np.median(f_lb_khz[core_m, 1])),
            "acoustic_branch0_med_khz": float(np.median(f_ac_khz[core_m, 0])),
            "acoustic_branch1_p75_khz": bae_top,
        }

    # Per-n TAE gap: above the branch-0 continuum (85th pct over the core) and below branch 1
    # (15th pct). A gap whose edges cross is closed for that n and left out.
    gaps_by_n = [(float(lo), float(hi)) for lo, hi in zip(tae_lo_cands, tae_hi_cands) if hi > lo]
    tae_gap_lo_khz = float(min(lo for lo, _ in gaps_by_n)) if gaps_by_n else float("nan")
    tae_gap_hi_khz = float(max(hi for _, hi in gaps_by_n)) if gaps_by_n else float("nan")
    # Informational only (not used by the spectroscopy band): 2 f_TAE, capped at 250 kHz Nyquist
    eae_gap_hi_khz = float(min(250.0, 2.0 * float(np.percentile(f_tae_ana_khz, 85))))
    bae_top_khz = float(np.median(bae_hi_cands))

    return {
        "converged": bool(gaps_by_n),
        "wall_ms": (time.time() - t0) * 1e3,
        "n_surfaces": int(len(s_arr)),
        "boozer_jacobian_ratio": jac_ratio,
        "boozer_jacobian_med_rel_std": jac_med_rel_std,
        "va_core_m_s": float(va_ms[0]),
        "va_median_m_s": float(np.median(va_ms)),
        "f_tae_analytic_median_khz": float(np.median(f_tae_ana_khz)),
        "f_tae_analytic_range_khz": [float(np.min(f_tae_ana_khz)), float(np.max(f_tae_ana_khz))],
        "alfvex_bae_top_khz": bae_top_khz,
        "alfvex_tae_gap_khz": [tae_gap_lo_khz, tae_gap_hi_khz],
        "alfvex_tae_gaps_by_n_khz": [list(g) for g in gaps_by_n],
        "alfvex_eae_upper_khz": eae_gap_hi_khz,
        "by_mode": modes_out,
    }


def score_mirnov_alfven_spectroscopy(
    *,
    mirnov_gt: np.ndarray,
    mirnov_gen: np.ndarray,
    k0: int,
    n_frames: int,
    t0_s: float,
    eq_times_s: np.ndarray,
    eq_b_axis_t: np.ndarray,
    eq_r_mag_m: np.ndarray,
    eq_q_core: np.ndarray,
    ne_gt_core_m3: np.ndarray,
    ne_gen_core_m3: np.ndarray | None,
    alfvex_gap_khz: tuple[float, float] | None = None,
    alfvex_gap_refs: Sequence[tuple[float, Sequence[tuple[float, float]]]] | None = None,
    dt_frame_s: float = 0.005,
    ion_mass_amu: float = DEUTERIUM_AMU,
    prominence_dex: float = 1.25,
    low_mhd_cutoff_khz: float = 25.0,
) -> dict[str, Any]:
    """Score GT vs predicted Mirnov spectrograms against the ALFVEX TAE gap.

    Per 5 ms frame: v_A(t) = |B(t)| / sqrt(mu0 n_e(t) m_D) and f_TAE(t) = v_A / (4 pi q R_0),
    with q = flux-surface q at psi_norm 0.5. The gap band comes only from ALFVEX:
      * `alfvex_gap_refs`: [(t_ref_s, [(lo, hi) per open n-gap])]; each column uses the nearest
        reference, scaled by f_TAE(t) / f_TAE(t_ref) (continuum frequencies scale with v_A/qR);
      * `alfvex_gap_khz`: one static (lo, hi) band, unscaled.
    With neither, gap metrics are not computed. "Allowed" bins are f <= low_mhd_cutoff_khz or
    inside the gap.

    Reported next to each ridge fraction: its chance level (the fraction of bins the band
    covers, what uniformly placed ridges would score), a frequency-flipped GT negative control,
    and a persistence baseline (GT spectrogram of the last context frame k0-1 held over the
    horizon). `ne_gen_core_m3=None` (no predicted density) skips the f_TAE propagation metrics
    instead of substituting GT.
    """
    gt = np.asarray(mirnov_gt, dtype=np.float64)
    gen = np.asarray(mirnov_gen, dtype=np.float64)
    if gt.shape[0] != MIRNOV_FREQ_BINS or gen.shape[0] != MIRNOV_FREQ_BINS:
        raise ValueError(f"Expected (256, T) Mirnov spectrogram, got gt={gt.shape}, gen={gen.shape}")
    if alfvex_gap_khz is None and not alfvex_gap_refs:
        return {"valid": False, "error": "No ALFVEX gap supplied; the gap band is not defined without it"}

    t_sub = max(1, gt.shape[1] // max(int(n_frames), 1))
    s0 = int(k0) * t_sub
    s1 = min(gt.shape[1], gen.shape[1], int(n_frames) * t_sub)
    gt_r = gt[:, s0:s1]
    gen_r = gen[:, s0:s1]
    n_cols = gt_r.shape[1]
    if n_cols < 4 or s0 < t_sub:
        return {"valid": False, "error": "Too few rollout spectrogram columns or no context frame"}
    ctx = gt[:, s0 - t_sub : s0]
    pers_r = np.tile(ctx, (1, int(math.ceil(n_cols / t_sub))))[:, :n_cols]

    t_frames = float(t0_s) + (np.arange(int(n_frames), dtype=np.float64) + 0.5) * float(dt_frame_s)
    t_cols = float(t0_s) + (np.arange(s0, s1, dtype=np.float64) + 0.5) * (float(dt_frame_s) / t_sub)

    def _interp_finite(t_eval: np.ndarray, t_src: np.ndarray, y_src: np.ndarray) -> np.ndarray:
        ok = np.isfinite(t_src) & np.isfinite(y_src)
        if not ok.any():
            return np.full_like(t_eval, np.nan)
        return np.interp(t_eval, t_src[ok], y_src[ok])

    B_f = np.abs(_interp_finite(t_frames, eq_times_s, eq_b_axis_t))
    R0_f = np.maximum(_interp_finite(t_frames, eq_times_s, eq_r_mag_m), 0.3)
    q_f = np.clip(_interp_finite(t_frames, eq_times_s, eq_q_core), 0.5, 6.0)
    fr_idx = np.arange(int(n_frames), dtype=np.float64)

    def _ne_frames(ne: np.ndarray) -> np.ndarray:
        a = np.asarray(ne, dtype=np.float64)[: int(n_frames)]
        out_ne = _interp_finite(fr_idx[: a.size], fr_idx[: a.size], np.where(a > 1e17, a, np.nan))
        if out_ne.size < int(n_frames):
            out_ne = np.concatenate([out_ne, np.full(int(n_frames) - out_ne.size, np.nan)])
        return out_ne

    ne_gt_f = _ne_frames(ne_gt_core_m3)
    if not np.isfinite(ne_gt_f).any() or not np.isfinite(q_f).any() or not np.isfinite(B_f).any():
        return {"valid": False, "error": "No finite GT n_e, q(psi_n=0.5) or B in the rollout window"}

    def _ftae_khz(ne_f: np.ndarray) -> np.ndarray:
        va = B_f / np.sqrt(MU0 * ne_f * ion_mass_amu * AMU_KG)
        return (va / (4.0 * math.pi * q_f * R0_f)) * 1.0e-3

    ftae_gt_khz = _ftae_khz(ne_gt_f)
    sl = slice(int(k0), int(n_frames))
    ne_metrics: dict[str, Any] = {"ne_gen_available": ne_gen_core_m3 is not None}
    ftae_gen_khz: np.ndarray | None = None
    if ne_gen_core_m3 is not None:
        ftae_gen_khz = _ftae_khz(_ne_frames(ne_gen_core_m3))
        ok = np.isfinite(ftae_gen_khz[sl]) & np.isfinite(ftae_gt_khz[sl])
        if ok.any():
            err = ftae_gen_khz[sl][ok] - ftae_gt_khz[sl][ok]
            ne_metrics.update({
                "gen_ftae_median_khz": float(np.median(ftae_gen_khz[sl][ok])),
                "ne_propagated_ftae_rmse_khz": float(np.sqrt(np.mean(err ** 2))),
                "ne_propagated_ftae_med_rel_err": float(np.median(np.abs(err) / np.maximum(ftae_gt_khz[sl][ok], 1.0))),
            })

    ftae_col_gt = _interp_finite(t_cols, t_frames, ftae_gt_khz)
    ftae_col_gen = _interp_finite(t_cols, t_frames, ftae_gen_khz) if ftae_gen_khz is not None else ftae_col_gt
    fgrid = MIRNOV_FREQS_KHZ[:, None]
    hf_mask = fgrid > float(low_mhd_cutoff_khz)

    def _gap_mask(scale_col: np.ndarray, gaps_per_col: list[Sequence[tuple[float, float]]]) -> np.ndarray:
        m = np.zeros((MIRNOV_FREQ_BINS, n_cols), dtype=bool)
        for c in range(n_cols):
            for lo, hi in gaps_per_col[c]:
                lo_c = max(float(low_mhd_cutoff_khz), lo * scale_col[c])
                hi_c = min(245.0, hi * scale_col[c])
                if hi_c > lo_c:
                    m[:, c] |= (MIRNOV_FREQS_KHZ >= lo_c) & (MIRNOV_FREQS_KHZ <= hi_c)
        return m

    if alfvex_gap_refs:
        refs = sorted((float(tr), list(gl)) for tr, gl in alfvex_gap_refs)
        t_refs = np.array([tr for tr, _ in refs])
        ref_idx = np.argmin(np.abs(t_cols[:, None] - t_refs[None, :]), axis=1)
        ftae_ref = _interp_finite(t_refs, t_frames, ftae_gt_khz)
        gaps_cols = [refs[int(i)][1] for i in ref_idx]
        scale_gt = ftae_col_gt / ftae_ref[ref_idx]
        scale_gen = ftae_col_gen / ftae_ref[ref_idx]
        gap_source = "alfvex_time_scaled"
    else:
        lo_s, hi_s = float(alfvex_gap_khz[0]), float(alfvex_gap_khz[1])
        gaps_cols = [[(lo_s, hi_s)]] * n_cols
        scale_gt = np.ones(n_cols)
        scale_gen = ftae_col_gen / ftae_col_gt
        gap_source = "alfvex_static"
    gap_gt = _gap_mask(np.nan_to_num(scale_gt, nan=1.0), gaps_cols)
    gap_gen = _gap_mask(np.nan_to_num(scale_gen, nan=1.0), gaps_cols)
    allowed_gt = (fgrid <= low_mhd_cutoff_khz) | gap_gt
    allowed_gen = (fgrid <= low_mhd_cutoff_khz) | gap_gen

    chance_hf_in_gap = float((gap_gt & hf_mask).sum() / max(int(hf_mask.sum()) * n_cols, 1))
    chance_in_allowed = float(allowed_gt.mean())

    def _score_single(spec: np.ndarray, gap_mask: np.ndarray, allowed_mask: np.ndarray) -> dict[str, Any]:
        col_med = np.median(spec, axis=0, keepdims=True)
        ridges = (spec - col_med) >= float(prominence_dex)
        hf_ridges = ridges & hf_mask
        n_ridges = int(ridges.sum())
        n_hf = int(hf_ridges.sum())
        in_allowed_frac = float((ridges & allowed_mask).sum() / n_ridges) if n_ridges > 0 else float("nan")
        hf_in_gap_frac = float((hf_ridges & gap_mask).sum() / n_hf) if n_hf > 0 else float("nan")
        hf_freqs = MIRNOV_FREQS_KHZ[np.where(hf_ridges)[0]]
        flr = np.percentile(spec, 20, axis=0, keepdims=True)
        pos_exc = np.maximum(spec - flr, 0.0)
        tot_exc = float(pos_exc.sum()) + 1e-12
        return {
            "n_ridge_bins": n_ridges,
            "n_hf_ridge_bins": n_hf,
            "ridge_in_mhd_alfven_band_frac": in_allowed_frac,
            "hf_ridge_in_alfven_gap_frac": hf_in_gap_frac,
            "hf_ridge_in_gap_lift_over_chance": hf_in_gap_frac - chance_hf_in_gap if math.isfinite(hf_in_gap_frac) else float("nan"),
            "excess_energy_in_mhd_alfven_frac": float(pos_exc[allowed_mask].sum() / tot_exc),
            "excess_energy_in_alfven_gap_frac": float(pos_exc[gap_mask].sum() / tot_exc),
            "hf_ridge_median_khz": float(np.median(hf_freqs)) if hf_freqs.size else float("nan"),
            "hf_ridge_p90_khz": float(np.percentile(hf_freqs, 90)) if hf_freqs.size else float("nan"),
            "_gap_energy_series": np.where(gap_mask, pos_exc, 0.0).mean(axis=0),
        }

    s_gt = _score_single(gt_r, gap_gt, allowed_gt)
    s_gen_vs_gt_eq = _score_single(gen_r, gap_gt, allowed_gt)
    s_gen_self = _score_single(gen_r, gap_gen, allowed_gen)
    s_pers = _score_single(pers_r, gap_gt, allowed_gt)
    s_null_flip = _score_single(gt_r[::-1, :], gap_gt, allowed_gt)

    e_gt = s_gt.pop("_gap_energy_series")
    e_gen = s_gen_vs_gt_eq.pop("_gap_energy_series")
    e_pers = s_pers.pop("_gap_energy_series")
    s_gen_self.pop("_gap_energy_series")
    s_null_flip.pop("_gap_energy_series")

    def _band_series_scores(e_ref: np.ndarray, e_cmp: np.ndarray) -> tuple[float, float]:
        n_f_r = n_cols // t_sub
        if n_f_r < 4:
            return float("nan"), float("nan")
        a = e_ref[: n_f_r * t_sub].reshape(n_f_r, t_sub).mean(axis=1)
        b = e_cmp[: n_f_r * t_sub].reshape(n_f_r, t_sub).mean(axis=1)
        a0, b0 = a - a.mean(), b - b.mean()
        den = float(np.sqrt(np.sum(a0 * a0) * np.sum(b0 * b0)))
        corr = float(np.sum(a0 * b0) / den) if den > 1e-12 else float("nan")
        nrmse = float(np.sqrt(np.mean((b - a) ** 2)) / max(float(np.std(a)), 1e-6))
        return corr, nrmse

    band_corr, band_nrmse = _band_series_scores(e_gt, e_gen)
    pers_corr, pers_nrmse = _band_series_scores(e_gt, e_pers)

    return {
        "valid": True,
        "gap_source": gap_source,
        "chance_hf_in_gap_frac": chance_hf_in_gap,
        "chance_in_mhd_alfven_band_frac": chance_in_allowed,
        "gt_ftae_median_khz": float(np.nanmedian(ftae_gt_khz[sl])),
        **ne_metrics,
        "alfven_gap_band_energy_corr": band_corr,
        "alfven_gap_band_energy_nrmse": band_nrmse,
        "gt": s_gt,
        "gen_on_gt_eq_band": s_gen_vs_gt_eq,
        "gen_self_consistent_ne_band": s_gen_self,
        "persistence_baseline": {
            **{k: s_pers[k] for k in ("ridge_in_mhd_alfven_band_frac", "hf_ridge_in_alfven_gap_frac", "hf_ridge_median_khz")},
            "alfven_gap_band_energy_corr": pers_corr,
            "alfven_gap_band_energy_nrmse": pers_nrmse,
        },
        "negative_control_freq_flipped": {
            "ridge_in_mhd_alfven_band_frac": s_null_flip["ridge_in_mhd_alfven_band_frac"],
            "hf_ridge_in_alfven_gap_frac": s_null_flip["hf_ridge_in_alfven_gap_frac"],
            "hf_ridge_median_khz": s_null_flip["hf_ridge_median_khz"],
        },
        "gt_beats_flipped_control": bool(
            math.isfinite(s_gt["hf_ridge_in_alfven_gap_frac"])
            and math.isfinite(s_null_flip["hf_ridge_in_alfven_gap_frac"])
            and s_gt["hf_ridge_in_alfven_gap_frac"] > s_null_flip["hf_ridge_in_alfven_gap_frac"]
        ),
    }


# ---------------------------------------------------------------------------
# Section 7: Universal Rollout Input Loader (Hero Bundle / SimBench PT / Eval Dir)
# ---------------------------------------------------------------------------


def _frame_reduce(arr: np.ndarray, n_frames: int) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    t_len = int(a.shape[-1])
    if t_len == n_frames:
        return a
    spf = t_len // max(n_frames, 1)
    if spf >= 1 and spf * n_frames == t_len:
        return a.reshape(*a.shape[:-1], n_frames, spf).mean(axis=-1)
    idx = np.clip(np.round((np.arange(n_frames) + 0.5) * (t_len / max(n_frames, 1))).astype(int), 0, t_len - 1)
    return a[..., idx]


def _extract_mag_bundle_from_slow(slow: Mapping[str, Any], n_frames: int) -> dict[str, np.ndarray] | None:
    req = (
        "magnetics-flux_loop_flux",
        "magnetics-b_field_pol_probe_ccbv_field",
        "magnetics-b_field_pol_probe_obr_field",
        "magnetics-b_field_pol_probe_obv_field",
        "pf_active-coil_current",
        "pf_active-solenoid_current",
        "summary-ip",
    )
    if not all(k in slow for k in req):
        return None
    fl = _frame_reduce(slow["magnetics-flux_loop_flux"], n_frames).T
    bp = np.concatenate(
        [
            _frame_reduce(slow["magnetics-b_field_pol_probe_ccbv_field"], n_frames).T,
            _frame_reduce(slow["magnetics-b_field_pol_probe_obr_field"], n_frames).T,
            _frame_reduce(slow["magnetics-b_field_pol_probe_obv_field"], n_frames).T,
        ],
        axis=1,
    )
    pf = np.concatenate(
        [
            _frame_reduce(slow["pf_active-coil_current"], n_frames).T,
            _frame_reduce(slow["pf_active-solenoid_current"], n_frames).T,
        ],
        axis=1,
    )
    ip = _frame_reduce(slow["summary-ip"], n_frames).reshape(n_frames)
    out = {"fl": fl, "bp": bp, "pf": pf, "ip": ip}
    if "equilibrium-psi" in slow:
        psi_raw = np.asarray(slow["equilibrium-psi"], dtype=np.float64)
        if psi_raw.ndim == 3 and psi_raw.shape[-1] >= n_frames:
            out["psi"] = np.transpose(psi_raw[..., :n_frames], (2, 0, 1))
    return out


def _mag_roles_from_slow(slow: Mapping[str, Any], n_frames: int) -> dict[str, Any]:
    """pred_mag / codec_gt_mag / pers_mag from a decoded `slow` block ({rollout, truth, persistence})."""
    out: dict[str, Any] = {}
    for role, key in (("rollout", "pred_mag"), ("truth", "codec_gt_mag"), ("persistence", "pers_mag")):
        if isinstance(slow.get(role), Mapping):
            out[key] = _extract_mag_bundle_from_slow(slow[role], n_frames)
    return out


def _resolve_input_pt(input_path: Path) -> Path:
    """Resolve either a `.pt` bundle file or a `v4_eval_rollout` output directory."""
    if input_path.is_file():
        return input_path
    if input_path.is_dir():
        for pattern in ("decoded_rollouts_simbench.pt", "*bundle*.pt", "rollouts_cache*.pt", "*.pt"):
            cands = sorted(input_path.glob(pattern))
            if cands:
                return cands[0]
        raise FileNotFoundError(f"No rollout .pt bundle found in directory {input_path}")
    raise FileNotFoundError(f"Input path does not exist: {input_path}")


def load_rollout_records(
    input_path: Path | None,
    *,
    shot_filter: Sequence[int] | None = None,
    cache_dir: Path = DEFAULT_V4_FPP_CACHE,
) -> tuple[str, dict[str, Any], list[dict[str, Any]]]:
    """Load rollout records from hero bundle, `decoded_rollouts_simbench.pt`, `rollouts_cache*.pt`, or shots list."""
    import torch

    def _cache_t0(sh: int) -> float | None:
        if (cache_dir / f"{sh}.pt").is_file():
            ce = torch.load(cache_dir / f"{sh}.pt", map_location="cpu", weights_only=False)
            if ce.get("t0_s") is not None:
                return float(ce["t0_s"])
        return None

    def _norm_mirnov(m: Any, k0: int, n_frames: int) -> dict[str, Any]:
        # Bundles written from `decode_v4_seed_to_physical` (e.g. the IGNITE-MAST-v1 bundle
        # rigor_v1_step3500/simbench_v2_v1_bundle.pt) name the roles truth/rollout/persistence
        # and keep every probe as (frames, probes, 256, t_sub); the hero bundle and the scorer
        # use gt/gen/pers and one probe's (256, frames * t_sub) spectrogram. Before 2026-12-07
        # the truth/rollout naming made the spectroscopy gate skip every shot without saying so.
        out: dict[str, Any] = {}
        for fam, blk in (m or {}).items():
            if not isinstance(blk, Mapping):
                continue
            b = dict(blk)
            for src, dst in (("truth", "gt"), ("rollout", "gen"), ("persistence", "pers")):
                if dst not in b and src in b:
                    b[dst] = b.pop(src)
            gt4 = np.asarray(b["gt"]) if "gt" in b else None
            if gt4 is not None and gt4.ndim == 4:
                nf = min(n_frames, gt4.shape[0])
                ok = np.asarray(b.get("probe_ok", np.ones(gt4.shape[1], dtype=bool)), dtype=bool)
                ok_idx = np.flatnonzero(ok)
                if ok_idx.size == 0:
                    continue
                # Same probe rule as v4_export_simbench_rollouts.py and the hero renderer:
                # the healthy probe with the largest post-k0 GT variance.
                ch = int(ok_idx[int(np.argmax([float(np.nanstd(gt4[k0:nf, c])) for c in ok_idx]))])
                for role in ("gt", "gen", "pers"):
                    if role in b:
                        a = np.asarray(b[role], dtype=np.float32)[:nf]
                        b[role] = np.concatenate([a[f, ch] for f in range(nf)], axis=1)
                b["ch"] = ch
                b["ch_rule"] = "max_post_k0_gt_std_over_healthy_probes"
            out[fam] = b
        return out

    def _empty_rec(sh: int, k0: int, n_frames: int, t0_s: float | None) -> dict[str, Any]:
        return {"shot": int(sh), "k0": int(k0), "n_frames": int(n_frames), "t0_s": t0_s, "mirnov": {}, "traces": {},
                "pred_mag": None, "gt_mag": None, "codec_gt_mag": None, "pers_mag": None}

    if input_path is None:
        shots = list(shot_filter or (28308, 29807))
        recs = [_empty_rec(int(s), 20, 110, _cache_t0(int(s))) for s in shots]
        return "fairmast_gt_audit", {"mode": "gt_only"}, recs

    if input_path.is_dir():
        try:
            pt_path = _resolve_input_pt(input_path)
        except FileNotFoundError:
            sc_path = input_path / "scorecard.json"
            if not sc_path.is_file():
                raise
            sc = json.loads(sc_path.read_text(encoding="utf-8"))
            sc_shots = [int(s) for s in (sc.get("shots") or [])]
            if shot_filter:
                sc_shots = [s for s in sc_shots if s in shot_filter]
            recs = [
                _empty_rec(s, int(sc.get("k0", 20)), int(sc.get("horizon", 100)) + int(sc.get("k0", 20)), _cache_t0(s))
                for s in sc_shots
            ]
            return (
                f"step_{sc.get('step', input_path.name)}",
                {"mode": "eval_dir_scorecard_gt_only", "scorecard_json": str(sc_path), "note": "No decoded .pt bundle in eval dir; running GT equilibrium/MHD reference audit on scorecard shots."},
                recs,
            )
    else:
        pt_path = _resolve_input_pt(input_path)
    doc = torch.load(pt_path, map_location="cpu", weights_only=False)
    records: list[dict[str, Any]] = []
    meta: dict[str, Any] = {"input_pt": str(pt_path)}

    # Format A: Hero rollout bundle (e.g. /tmp/raw_final_3k_bundle.pt)
    if isinstance(doc, Mapping) and "shot_data" in doc:
        metrics_doc = doc.get("metrics") or {}
        label = f"step_{metrics_doc.get('step', '?')}"
        meta.update({k: v for k, v in metrics_doc.items() if k != "shots"})
        for sd in doc["shot_data"]:
            sh = int(sd["shot"])
            if shot_filter and sh not in shot_filter:
                continue
            t0_s = sd.get("t0_s")
            if t0_s is None:
                t0_s = _cache_t0(sh)
            rec_a = _empty_rec(sh, int(sd.get("k0", 20)), int(sd["n_frames"]), float(t0_s) if t0_s is not None else None)
            rec_a.update({"mirnov": _norm_mirnov(sd.get("mirnov"), int(sd.get("k0", 20)), int(sd["n_frames"])), "traces": sd.get("traces") or {}})
            if "slow" in sd and isinstance(sd["slow"], Mapping):
                rec_a.update(_mag_roles_from_slow(sd["slow"], int(sd["n_frames"])))
            records.append(rec_a)
        return label, meta, records

    # Format B: decoded_rollouts_simbench.pt (`{"model_label": ..., "shots": {sh: {...}}}`)
    if isinstance(doc, Mapping) and "shots" in doc:
        label = str(doc.get("model_label", pt_path.stem))
        meta["ckpt"] = str(doc.get("ckpt", ""))
        for k_sh, rec in doc["shots"].items():
            sh = int(k_sh)
            if shot_filter and sh not in shot_filter:
                continue
            nf = int(rec.get("n_frames", 100))
            t0_s = rec.get("t0_s")
            if t0_s is None:
                t0_s = _cache_t0(sh)
            rec_b = _empty_rec(sh, int(rec.get("k0", 20)), nf, float(t0_s) if t0_s is not None else None)
            rec_b.update({"mirnov": _norm_mirnov(rec.get("mirnov"), int(rec.get("k0", 20)), nf), "traces": rec.get("traces") or {}})
            if "slow" in rec and isinstance(rec["slow"], Mapping):
                rec_b.update(_mag_roles_from_slow(rec["slow"], nf))
            elif all(k in rec for k in ("fl", "bp", "pf", "ip")):
                rec_b["pred_mag"] = {k: np.asarray(rec[k], dtype=np.float64) for k in ("fl", "bp", "pf", "ip")}
            records.append(rec_b)
        return label, meta, records

    # Format C: rollouts_cache_*.pt (`{shot_int: {"gt_codec": {...}, "seeds": [...]}}`)
    if isinstance(doc, Mapping) and all(isinstance(k, (int, np.integer)) or str(k).isdigit() for k in doc.keys()):
        label = pt_path.stem
        for k_sh, rec in doc.items():
            sh = int(k_sh)
            if shot_filter and sh not in shot_filter:
                continue
            seeds = rec.get("seeds") or []
            t0_s = rec.get("t0_s")
            if t0_s is None:
                t0_s = _cache_t0(sh)
            rec_c = _empty_rec(sh, int(rec.get("k0", 20)), int(rec.get("n_frames", len(rec["gt_codec"]["ip"]))),
                               float(t0_s) if t0_s is not None else None)
            rec_c["pred_mag"] = seeds[0] if seeds else rec.get("seed_bundle")
            rec_c["gt_mag"] = rec.get("gt_codec")
            records.append(rec_c)
        return label, meta, records

    raise ValueError(f"Unrecognized rollout bundle schema in {pt_path}: keys={list(doc.keys())[:10]}")


def _load_tokamark_gt_magnetics_at_time(shot: int, t0: float, tokamark_dir: Path = DEFAULT_TOKAMARK_V1) -> dict[str, Any] | None:
    tp = tokamark_dir / f"{int(shot)}.zarr"
    if not tp.exists():
        return None
    tz = _open_zarr_quiet(tp)
    tm_mag, tm_pf, tm_sum = tz["magnetics"], tz["pf_active"], tz["summary"]
    im = int(np.argmin(np.abs(np.asarray(tm_mag["time"][:], dtype=np.float64) - t0)))
    ipf = int(np.argmin(np.abs(np.asarray(tm_pf["time"][:], dtype=np.float64) - t0)))
    isum = int(np.argmin(np.abs(np.asarray(tm_sum["time"][:], dtype=np.float64) - t0)))
    fl = np.asarray(tm_mag["flux_loop_flux"][:15, im], dtype=np.float64)
    bp = np.concatenate(
        [
            np.asarray(tm_mag["b_field_pol_probe_ccbv_field"][:40, im], dtype=np.float64),
            np.asarray(tm_mag["b_field_pol_probe_obr_field"][:18, im], dtype=np.float64),
            np.asarray(tm_mag["b_field_pol_probe_obv_field"][:18, im], dtype=np.float64),
        ]
    )
    pf = np.concatenate(
        [
            np.asarray(tm_pf["coil_current"][:10, ipf], dtype=np.float64),
            [float(tm_pf["solenoid_current"][ipf])],
        ]
    )
    ip = float(tm_sum["ip"][isum])
    return {"fl": fl, "bp": bp, "pf": pf, "ip": ip}


def _extract_ts_ne_profile_on_psi_norm(
    zarr_root: Any, snap: EquilibriumSnapshot
) -> tuple[np.ndarray, np.ndarray] | None:
    """Map FAIR-MAST Thomson scattering n_e(R_ts, t) onto normalized flux psi_norm.

    Returns None when fewer than 4 valid Thomson points fall inside the plasma.
    """
    ts = zarr_root["thomson_scattering"]
    t_ts = np.asarray(ts["time"][:], dtype=np.float64)
    its = int(np.argmin(np.abs(t_ts - snap.time_s)))
    r_ts = np.asarray(ts["major_radius"][:], dtype=np.float64)
    ne_ts = np.asarray(ts["n_e"][:, its], dtype=np.float64)
    spl = interpolate.RectBivariateSpline(snap.Z, snap.R, snap.psi_rz, kx=3, ky=3)
    psi_ts = spl.ev(np.full_like(r_ts, snap.z_mag), r_ts)
    pn_ts = (psi_ts - snap.psi_axis) / (snap.psi_boundary - snap.psi_axis)
    ok = np.isfinite(ne_ts) & (ne_ts > 1e17) & (pn_ts >= 0.0) & (pn_ts <= 1.0)
    if int(ok.sum()) < 4:
        return None
    order = np.argsort(pn_ts[ok])
    return pn_ts[ok][order], ne_ts[ok][order]


# ---------------------------------------------------------------------------
# Section 8: End-to-End Orchestrator & CLI
# ---------------------------------------------------------------------------


_SNAP_COMPARE_KEYS: tuple[str, ...] = ("r_mag", "z_mag", "q_axis", "q95", "kappa", "beta_pol", "beta_n", "li")


def _snap_scalars(snap: EquilibriumSnapshot) -> dict[str, float]:
    return {k: float(getattr(snap, k)) for k in _SNAP_COMPARE_KEYS}


def _scalar_deltas(row: Mapping[str, Any], ref: Mapping[str, Any], keys: Sequence[str]) -> dict[str, float]:
    out: dict[str, float] = {}
    for k in keys:
        a, b = row.get(k), ref.get(k)
        if isinstance(a, (int, float)) and isinstance(b, (int, float)) and math.isfinite(a) and math.isfinite(b):
            out[k] = float(a) - float(b)
    return out


def run_simbench_v2(
    *,
    input_path: Path | None,
    shots: Sequence[int] | None = None,
    solvers: Sequence[str] = ALL_SOLVERS,
    n_eq_slices: int = 2,
    export_dir: Path | None = None,
    fairmast_dir: Path = DEFAULT_FAIRMAST_LEVEL2,
    tokamark_dir: Path = DEFAULT_TOKAMARK_V1,
    cache_dir: Path = DEFAULT_V4_FPP_CACHE,
    geom_zarr: Path = DEFAULT_GEOM_ZARR,
    simbench_proto_dir: Path = DEFAULT_SIMBENCH_PROTO_DIR,
    gpec_bin_dir: Path = DEFAULT_GPEC_BIN_DIR,
    dcon_timeout_s: int = 300,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run all selected SimulatorBench v2 MHD / Equilibrium / Alfvén gates and return report dict.

    Rows per equilibrium slice:
      * `gt`: measured magnetics (TokaMark v1) for the reconstructions; EFIT for the
        downstream gates (TokaMaker, CHEASE, DCON, ALFVEX).
      * with predicted magnetics: `pred` (rollout), `codec_gt` (GT through the magnetics codec,
        the reconstruction floor) and `persistence` (frame k0-1 held). The downstream gates also
        get `gt_gsfit` (gsfit on measured magnetics), the like-for-like reference for `pred`:
        rows are compared with the same solver on measured data, never with EFIT alone.
    """
    t_all = time.time()
    solver_set = set(solvers)
    label, input_meta, records = load_rollout_records(
        input_path, shot_filter=shots, cache_dir=cache_dir
    )
    gt_only = input_meta.get("mode") in ("gt_only", "eval_dir_scorecard_gt_only")

    gs_mod = load_mast_gs_reconstructor(simbench_proto_dir)
    mach = load_mast_machine_model(gs_mod, geom_zarr)
    geom_root = _open_zarr_quiet(geom_zarr)
    pf_geom = geom_root["pf_active"]
    passive_elements = load_fairmast_passive_elements(geom_root)

    fg_verifier = FreeGSNKEMASTVerifier(mach, pf_geom, passive_elements) if "freegsnke" in solver_set else None
    tm_runner = TokaMakerMASTRunner(geom_zarr, nthreads=4) if "tokamaker" in solver_set else None
    machine_info: dict[str, Any] = {
        "geom_zarr": str(geom_zarr),
        "n_passive_elements": len(passive_elements),
        "passive_groups_skipped": list(PASSIVE_SKIP_GROUPS),
        "assumed_passive_eta_ohm_m": ASSUMED_PASSIVE_ETA_OHM_M,
    }
    if tm_runner is not None:
        machine_info["tokamaker_passive_mesh"] = tm_runner.passive_mesh_info
        machine_info["tokamaker_mesh"] = {"n_pts": tm_runner.n_mesh_pts, "n_tris": tm_runner.n_mesh_tris}

    def _mask_of(snap: EquilibriumSnapshot) -> np.ndarray:
        _, _, _, _, m = gs_mod._find_axis_and_boundary(snap.psi_rz, mach, ip_sign=(1.0 if snap.ip >= 0.0 else -1.0))
        return m

    shots_report: dict[str, Any] = {}
    for rec in records:
        sh = int(rec["shot"])
        k0 = int(rec["k0"])
        n_f = int(rec["n_frames"])
        zp = fairmast_dir / f"{sh}.zarr"
        if not zp.exists():
            shots_report[str(sh)] = {"error": f"FAIR-MAST level2 zarr missing: {zp}"}
            continue

        z = _open_zarr_quiet(zp)
        eq_z = z["equilibrium"]
        t_eq = np.asarray(eq_z["time"][:], dtype=np.float64)
        ip_eq = np.asarray(eq_z["ip"][:], dtype=np.float64)
        t0_raw = rec["t0_s"]
        if t0_raw is None and not gt_only:
            shots_report[str(sh)] = {"error": "Rollout start time t0_s unknown (not in the bundle or the v4 cache)"}
            continue
        if t0_raw is None:
            live = np.flatnonzero(np.isfinite(ip_eq) & (np.abs(ip_eq) >= 1.5e5))
            if live.size == 0:
                shots_report[str(sh)] = {"error": "No EFIT slice with |Ip| >= 150 kA"}
                continue
            t_roll_start, t_roll_end = float(t_eq[live[0]]), float(t_eq[live[-1]])
            t0_s, window_source = t_roll_start - k0 * 0.005, "fairmast_efit_ip_above_150kA"
        else:
            t0_s, window_source = float(t0_raw), "rollout_t0_s"
            t_roll_start = t0_s + k0 * 0.005
            t_roll_end = t0_s + n_f * 0.005
        in_win = (t_eq >= t_roll_start + 0.03) & (t_eq <= t_roll_end - 0.03) & np.isfinite(ip_eq)
        ip_peak = float(np.max(np.abs(ip_eq[in_win]))) if np.any(in_win) else float(np.nanmax(np.abs(ip_eq)))
        ip_thresh = max(3.0e5, 0.75 * ip_peak)
        flattop_idx = np.flatnonzero(in_win & (np.abs(ip_eq) >= ip_thresh))
        if flattop_idx.size < int(n_eq_slices):
            flattop_idx = np.flatnonzero(in_win & (np.abs(ip_eq) >= 2.5e5))
        if flattop_idx.size == 0:
            shots_report[str(sh)] = {"error": "No EFIT slice with |Ip| >= 250 kA inside the rollout horizon"}
            continue
        n_pick = min(int(n_eq_slices), len(flattop_idx))
        q_frac = np.array([0.5]) if n_pick == 1 else np.linspace(0.2, 0.8, n_pick)
        pick = flattop_idx[np.unique(np.round(q_frac * (len(flattop_idx) - 1)).astype(int))]
        slice_times = [float(t_eq[i]) for i in pick]
        has_pred = rec["pred_mag"] is not None

        if verbose:
            print(
                f"[SimBench-v2] Shot #{sh} ({label}): rollout=[{t_roll_start:.3f}..{t_roll_end:.3f}s] ({window_source}), "
                f"eval_slices={[round(t, 3) for t in slice_times]}, pred_mag={has_pred}",
                flush=True,
            )

        slice_results: list[dict[str, Any]] = []
        alfvex_gap_refs: list[tuple[float, list[tuple[float, float]]]] = []

        for t_eval in slice_times:
            snap_gt = load_fairmast_equilibrium_snapshot(zp, t_eval, shot=sh)
            mask_efit = _mask_of(snap_gt)
            f_idx = int(np.clip(math.floor((snap_gt.time_s - t0_s) / 0.005), 0, n_f - 1))

            # Raw GT magnetics (prefer bundled gt_mag if present, else TokaMark v1 zarr)
            if rec["gt_mag"] is not None:
                gt_mag_t = {k: rec["gt_mag"][k][f_idx] for k in ("fl", "bp", "pf", "ip")}
            else:
                gt_mag_t = _load_tokamark_gt_magnetics_at_time(sh, snap_gt.time_s, tokamark_dir=tokamark_dir)
            mag_rows: dict[str, dict[str, Any]] = {}
            if gt_mag_t is not None:
                mag_rows["gt"] = gt_mag_t
            if has_pred:
                for row, key in (("pred", "pred_mag"), ("codec_gt", "codec_gt_mag"), ("persistence", "pers_mag")):
                    if rec.get(key) is not None:
                        mag_rows[row] = {k: rec[key][k][f_idx] for k in ("fl", "bp", "pf", "ip")}

            s_res: dict[str, Any] = {
                "time_s": snap_gt.time_s,
                "frame_idx": f_idx,
                "efit_reference": {**_snap_scalars(snap_gt), "ip": snap_gt.ip, "beta_tor_pct": snap_gt.beta_tor_pct,
                                   "qpsi_source": snap_gt.qpsi_source},
            }
            ts_prof = _extract_ts_ne_profile_on_psi_norm(z, snap_gt)

            # 1. Universal gEQDSK / OMAS / IMAS-Python Exporters
            if "exporters" in solver_set:
                with tempfile.TemporaryDirectory() as td:
                    gpath = (
                        Path(export_dir) / f"g{sh:06d}.{int(round(snap_gt.time_s * 1000)):05d}_gt.eqdsk"
                        if export_dir is not None
                        else Path(td) / f"g{sh:06d}.eqdsk"
                    )
                    g_info = export_geqdsk(snap_gt, gpath, target_cocos=3, verify_freeqdsk=True)
                    _, _, imas_info = export_omas_and_imas(
                        snap_gt,
                        profile_psi_norm=ts_prof[0] if ts_prof is not None else None,
                        ne_profile_m3=ts_prof[1] if ts_prof is not None else None,
                    )
                    s_res["exporters_gt"] = {"geqdsk": g_info, "omas_imas": imas_info}

            # 2a. Picard GS on every magnetics row; rows compared with EFIT and with Picard on GT
            picard: dict[str, Any] = {}
            if "gs_picard" in solver_set and "gt" in mag_rows:
                masks_p: dict[str, np.ndarray] = {}
                for row, mg in mag_rows.items():
                    r_p = gs_mod.reconstruct_equilibrium_magnetics_only(
                        mach, fl_meas=mg["fl"], bp_meas=mg["bp"], pf_currents=mg["pf"], ip_meas=float(mg["ip"])
                    )
                    picard[row] = r_p
                    masks_p[row] = r_p["lcfs_mask"]
                s_res["gs_picard"] = {}
                for row, r_p in picard.items():
                    ent = {
                        "converged": bool(r_p["converged"]),
                        "r_mag": float(r_p["r_mag"]),
                        "z_mag": float(r_p["z_mag"]),
                        "lcfs_iou_vs_efit": float(gs_mod.lcfs_mask_iou(r_p["lcfs_mask"], mask_efit)),
                        "chi2_total": float(r_p["chi2_total"]),
                        "med_bp_mT": float(r_p["med_bp_mT"]),
                        "med_fl_mWb": float(r_p["med_fl_mWb"]),
                    }
                    if row != "gt":
                        ent["lcfs_iou_vs_gt_row"] = float(gs_mod.lcfs_mask_iou(r_p["lcfs_mask"], masks_p["gt"]))
                        ent["delta_vs_gt_row"] = _scalar_deltas(ent, s_res["gs_picard"]["gt"], ("r_mag", "z_mag"))
                    s_res["gs_picard"][row] = ent

            # 2b. gsfit_rs on every magnetics row; rows compared with EFIT and with gsfit on GT
            gsfit_snaps: dict[str, EquilibriumSnapshot] = {}
            if "gsfit_rs" in solver_set and "gt" in mag_rows:
                s_res["gsfit_rs"] = {}
                for row, mg in mag_rows.items():
                    seed = picard.get(row)
                    ok_seed = seed is not None and bool(seed.get("converged"))
                    m_rs, snap_rs = run_gsfit_rs_reconstruction(
                        mach, pf_geom,
                        fl_meas=mg["fl"], bp_meas=mg["bp"], pf_currents=mg["pf"], ip_meas=float(mg["ip"]),
                        b_centr=snap_gt.b_centr, r_centr=snap_gt.r_centr, time_s=snap_gt.time_s, shot=sh,
                        ref_mask=mask_efit, gs_mod=gs_mod,
                        init_r=float(seed["r_mag"]) if ok_seed else 0.85,
                        init_z=float(seed["z_mag"]) if ok_seed else 0.0,
                    )
                    m_rs["lcfs_iou_vs_efit"] = m_rs.pop("lcfs_iou_vs_ref", float("nan"))
                    if snap_rs is not None:
                        gsfit_snaps[row] = snap_rs
                    s_res["gsfit_rs"][row] = m_rs
                if "gt" in gsfit_snaps:
                    mask_rs_gt = _mask_of(gsfit_snaps["gt"])
                    for row, snap_rs in gsfit_snaps.items():
                        if row == "gt":
                            continue
                        s_res["gsfit_rs"][row]["lcfs_iou_vs_gt_row"] = float(gs_mod.lcfs_mask_iou(_mask_of(snap_rs), mask_rs_gt))
                        s_res["gsfit_rs"][row]["delta_vs_gt_row"] = _scalar_deltas(
                            _snap_scalars(snap_rs), _snap_scalars(gsfit_snaps["gt"]), _SNAP_COMPARE_KEYS
                        )
                if export_dir is not None and "exporters" in solver_set and "pred" in gsfit_snaps:
                    export_geqdsk(
                        gsfit_snaps["pred"],
                        Path(export_dir) / f"g{sh:06d}.{int(round(snap_gt.time_s * 1000)):05d}_pred.eqdsk",
                        target_cocos=3,
                        verify_freeqdsk=True,
                    )

            # 3. FreeGSNKE forward solve with measured P6 + passive currents (not predicted by IGNITE)
            if fg_verifier is not None and "gt" in mag_rows:
                cur = load_fairmast_p6_and_passive_currents(z, snap_gt.time_s, passive_elements)
                fvac = snap_gt.b_centr * snap_gt.r_centr
                s_res["freegsnke"] = {"p6_and_passive_currents": "fairmast_measured", "dt_pf_passive_s": cur["dt_pf_passive_s"]}
                for row, mg in mag_rows.items():
                    if row == "gt":
                        beta_p = snap_gt.beta_pol
                    elif row in gsfit_snaps:
                        beta_p = gsfit_snaps[row].beta_pol
                    else:
                        s_res["freegsnke"][row] = {"converged": False, "error": "no gsfit beta_pol for this row"}
                        continue
                    s_res["freegsnke"][row] = fg_verifier.solve_forward(
                        pf_currents=mg["pf"], ip=float(mg["ip"]), beta_pol=beta_p, fvac=fvac,
                        p6_currents=cur["p6"], passive_currents=cur["passive"],
                        fl_meas=mg["fl"], bp_meas=mg["bp"], ref_mask=mask_efit, gs_mod=gs_mod,
                    )

            # Downstream gates: EFIT (gt), and with a rollout gsfit on GT / pred / persistence
            eq_rows: dict[str, EquilibriumSnapshot] = {"gt": snap_gt}
            if has_pred and "gt" in gsfit_snaps:
                eq_rows["gt_gsfit"] = gsfit_snaps["gt"]
                for row in ("pred", "persistence"):
                    if row in gsfit_snaps:
                        eq_rows[row] = gsfit_snaps[row]

            def _gate(name: str, fn: Any, keys: Sequence[str]) -> None:
                res_g: dict[str, Any] = {row: fn(sn) for row, sn in eq_rows.items()}
                ref = res_g.get("gt_gsfit")
                if ref is not None:
                    # On the "gt" (EFIT) row this delta is the spread between two reconstructions
                    # of the same measured shot: the floor below which a rollout's delta means
                    # nothing. Measured 2026-12-07 it exceeds the rollout's delta for gamma_VDE
                    # and DCON dW on several slices.
                    for row in ("gt", "pred", "persistence"):
                        if row in res_g:
                            res_g[row]["delta_vs_gt_gsfit"] = _scalar_deltas(res_g[row], ref, keys)
                s_res[name] = res_g

            # 4. TokaMaker FEM equilibrium + vertical stability (gamma_VDE) & wall eddy decay
            if tm_runner is not None:
                _gate("tokamaker", tm_runner.evaluate_snapshot,
                      ("q0", "q95", "beta_pol", "li", "kappa", "gamma_vde_s_inv", "tau_wall_ms"))

            # 5. CHEASE fixed-boundary consistency (q profile, beta_p)
            if "chease" in solver_set:
                _gate("chease", lambda sn: run_chease_fixed_boundary(sn, chease_bin=gpec_bin_dir / "chease"),
                      ("beta_pol_chease", "q_axis_chease", "q95_chease"))

            # 6. DCON ideal MHD stability (n=1 dW from the axis, Mercier, ballooning)
            if "dcon" in solver_set:
                _gate(
                    "dcon",
                    lambda sn: run_dcon_ideal_mhd(
                        sn, dcon_bin=gpec_bin_dir / "dcon", vac_in_template=gpec_bin_dir / "vac.in", nn=1,
                        timeout_s=dcon_timeout_s,
                    ),
                    ("dw_total", "q0", "q95", "betan", "mercier_unstable_frac", "ballooning_unstable_frac"),
                )

            # 7. ALFVEX shear-Alfvén & acoustic continuum (GT Thomson n_e profile for every row)
            if "alfvex" in solver_set:
                if ts_prof is None:
                    s_res["alfvex"] = {"gt": {"converged": False, "error": "fewer than 4 Thomson n_e points inside the LCFS"}}
                else:
                    _gate("alfvex",
                          lambda sn: run_alfvex_continuum(sn, ne_psi_norm=ts_prof[0], ne_m3=ts_prof[1], n_modes=(1, 2, 3)),
                          ("f_tae_analytic_median_khz",))
                    s_res["alfvex"]["ne_profile_source"] = "fairmast_thomson_gt"
                    alf_gt = s_res["alfvex"]["gt"]
                    if alf_gt.get("converged"):
                        alfvex_gap_refs.append((snap_gt.time_s, [tuple(g) for g in alf_gt["alfvex_tae_gaps_by_n_khz"]]))

            slice_results.append(s_res)

        # 8. Mirnov Alfvén-gap spectroscopy across the rollout horizon
        spectro_res: dict[str, Any] = {}
        if "spectroscopy" in solver_set and rec["mirnov"]:
            b_axis_ts = np.abs(np.asarray(eq_z["bvac_rmag"][:], dtype=np.float64))
            rmag_ts = np.asarray(eq_z["magnetic_axis_r"][:], dtype=np.float64)
            # Flux-surface q at psi_norm = 0.5 (FAIR-MAST `equilibrium/q` is midplane q(R))
            win_idx = np.flatnonzero((t_eq >= t_roll_start - 0.01) & (t_eq <= t_roll_end + 0.01))
            q_mid_ts = fairmast_q_at_psi_norm_series(eq_z, win_idx, psi_norm_target=0.5)

            ne_key = next((k for k in rec["traces"] if "n_e" in k), None)
            ne_source: str
            if ne_key is not None:
                tr = rec["traces"][ne_key]
                ne_gt_19, ne_gen_19 = tr[0], tr[1]
                scale = 1.0e19 if float(np.nanmax(ne_gt_19)) < 1e3 else 1.0
                ne_gt_m3 = np.asarray(ne_gt_19, dtype=np.float64) * scale
                ne_gen_m3: np.ndarray | None = np.asarray(ne_gen_19, dtype=np.float64) * scale
                ne_source = f"bundle_trace:{ne_key}"
            else:
                ts_z = z["thomson_scattering"]
                t_ts = np.asarray(ts_z["time"][:], dtype=np.float64)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    ne_core_z = np.nanpercentile(np.asarray(ts_z["n_e"][:, :], dtype=np.float64), 90, axis=0)
                ok_ts = np.isfinite(ne_core_z)
                t_frames = t0_s + (np.arange(n_f) + 0.5) * 0.005
                ne_gt_m3 = np.interp(t_frames, t_ts[ok_ts], ne_core_z[ok_ts]) if ok_ts.any() else np.full(n_f, np.nan)
                ne_gen_m3 = None
                ne_source = "fairmast_thomson_gt_only (no predicted n_e: propagation metrics skipped)"

            for mkey in ("mirnov_omv", "mirnov_cc"):
                if mkey in rec["mirnov"] and "gt" in rec["mirnov"][mkey] and "gen" in rec["mirnov"][mkey]:
                    spectro_res[mkey] = score_mirnov_alfven_spectroscopy(
                        mirnov_gt=rec["mirnov"][mkey]["gt"],
                        mirnov_gen=rec["mirnov"][mkey]["gen"],
                        k0=k0,
                        n_frames=n_f,
                        t0_s=t0_s,
                        eq_times_s=t_eq,
                        eq_b_axis_t=b_axis_ts,
                        eq_r_mag_m=rmag_ts,
                        eq_q_core=q_mid_ts,
                        ne_gt_core_m3=ne_gt_m3,
                        ne_gen_core_m3=ne_gen_m3,
                        alfvex_gap_refs=alfvex_gap_refs or None,
                    )
                    spectro_res[mkey]["ne_source"] = ne_source
                    spectro_res[mkey]["q_source"] = "fairmast_psi_contour_q_at_psi_norm_0.5"
                elif mkey in rec["mirnov"]:
                    spectro_res[mkey] = {
                        "valid": False,
                        "reason": f"mirnov block lacks gt/gen roles (keys: {sorted(rec['mirnov'][mkey].keys())})",
                    }

        shots_report[str(sh)] = {
            "shot": sh,
            "n_frames": n_f,
            "k0": k0,
            "t0_s": t0_s,
            "window_source": window_source,
            "has_predicted_magnetics_slow": has_pred,
            "has_mirnov_spectrograms": bool(len(rec["mirnov"]) > 0),
            "equilibrium_slices": slice_results,
            "alfven_mhd_spectroscopy": spectro_res,
        }

    report = sanitize_json(
        {
            "suite": "SimulatorBench_v2_MHD_Equilibrium_Alfven",
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "model_label": label,
            "input_meta": input_meta,
            "machine": machine_info,
            "solvers_requested": list(solvers),
            "total_wall_s": round(time.time() - t_all, 2),
            "shots": shots_report,
        }
    )
    return report


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Decoded rollout bundle (.pt: hero bundle, decoded_rollouts_simbench.pt, rollouts_cache*.pt) or v4_eval_rollout output directory",
    )
    ap.add_argument("--shots", default="", help="Optional comma-separated shot IDs (default: all in bundle or 28308,29807)")
    ap.add_argument(
        "--solvers",
        default="all",
        help=f"Comma-separated solvers or 'all'. Choices: {','.join(ALL_SOLVERS)}",
    )
    ap.add_argument("--n_eq_slices", type=int, default=2, help="Number of flattop equilibrium slices per shot (default 2)")
    ap.add_argument("--out_json", type=Path, required=True, help="Output JSON report path")
    ap.add_argument("--export_dir", type=Path, default=None, help="Optional directory to persist exported .eqdsk files")
    ap.add_argument("--fairmast_dir", type=Path, default=DEFAULT_FAIRMAST_LEVEL2)
    ap.add_argument("--tokamark_dir", type=Path, default=DEFAULT_TOKAMARK_V1)
    ap.add_argument("--cache_dir", type=Path, default=DEFAULT_V4_FPP_CACHE)
    ap.add_argument("--geom_zarr", type=Path, default=DEFAULT_GEOM_ZARR)
    ap.add_argument("--simbench_proto_dir", type=Path, default=DEFAULT_SIMBENCH_PROTO_DIR)
    ap.add_argument("--gpec_bin_dir", type=Path, default=DEFAULT_GPEC_BIN_DIR)
    ap.add_argument("--dcon_timeout_s", type=int, default=300, help="Per-run DCON timeout (default 300 s)")
    ap.add_argument("--quiet", action="store_true")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    shot_list = [int(s.strip()) for s in args.shots.split(",") if s.strip()] if args.shots else None
    solvers = ALL_SOLVERS if args.solvers.strip().lower() == "all" else tuple(
        s.strip() for s in args.solvers.split(",") if s.strip()
    )
    unknown = sorted(set(solvers) - set(ALL_SOLVERS))
    if unknown:
        ap.error(f"Unknown solver(s): {unknown}. Valid choices: {ALL_SOLVERS}")

    report = run_simbench_v2(
        input_path=args.input,
        shots=shot_list,
        solvers=solvers,
        n_eq_slices=int(args.n_eq_slices),
        export_dir=args.export_dir,
        fairmast_dir=args.fairmast_dir,
        tokamark_dir=args.tokamark_dir,
        cache_dir=args.cache_dir,
        geom_zarr=args.geom_zarr,
        simbench_proto_dir=args.simbench_proto_dir,
        gpec_bin_dir=args.gpec_bin_dir,
        dcon_timeout_s=int(args.dcon_timeout_s),
        verbose=not args.quiet,
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if not args.quiet:
        print(f"[SimBench-v2] Wrote report -> {args.out_json} ({report['total_wall_s']:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
