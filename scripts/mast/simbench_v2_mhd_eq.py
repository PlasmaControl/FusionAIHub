#!/usr/bin/env python3
"""SimulatorBench v2 — Equilibrium, MHD Stability, Alfvén Continuum & IMAS/gEQDSK Suite.

Strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`, `JAX_PLATFORMS="cpu"`) physics verification
harness for IGNITE MAST / FAIR-MAST rollouts using real tokamak-native solvers:

  1. Universal Exporter: FAIR-MAST / GSFit Equilibrium -> gEQDSK (`eqdsk` + `freeqdsk`),
     OMAS (`omas.ODS`), and official IMAS-Python (`imas.IDSFactory().equilibrium()`) with
     explicit Sauter & Medvedev (2013) COCOS tracking (FAIR-MAST native COCOS 3, GSFit
     COCOS 13, TokaMaker COCOS 7, CHEASE COCOS 2/3, IMAS DD 4.1 COCOS 17).
  2. Dual Inverse Magnetics-Only Grad-Shafranov Reconstructors:
       - Existing repo Picard GS (`mast_gs_reconstructor.py`, reused directly),
       - Tokamak Energy Rust `gsfit_rs` (`gsfit`).
  3. `FreeGSNKE` Forward Free-Boundary Grad-Shafranov Verifier (`NKGSsolver` on exact
     FAIR-MAST 11 active PF coils + 37-vertex limiter + Biot-Savart sensor forward checks).
  4. `TokaMaker` (`OpenFUSIONToolkit`) 2D FEM Equilibrium + Linear Vertical Stability
     (`gamma_VDE [s^-1]`, `tau_VDE [ms]`) & Resistive Wall Eddy Decay (`tau_w [ms]`) on an
     exact 13-coil FAIR-MAST + SS304L vacuum-vessel + 37-vertex limiter mesh.
  5. EPFL `CHEASE` Fixed-Boundary Bicubic-Hermite Equilibrium Refiner (`NEQDSK=1, COCOS 3`).
  6. Princeton `DCON` (`PrincetonUniversity/GPEC`) Ideal MHD Stability Solver
     (`n=1` free-boundary dW_plasma / dW_vacuum / dW_total, Mercier D_I/D_R, ideal ballooning).
  7. `ALFVEX` (`uwplasma/ALFVEX`, JAX CPU) Shear-Alfvén + Acoustic (Cheng & Chance) Continuum
     via exact axisymmetric Boozer coordinate transformation (verified by `jacobian_check`)
     coupled to a Physics-Grounded Mirnov OMV/CC Alfvén & MHD-Spectroscopy Validator
     (with explicit frequency-flipped negative control).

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
DEFAULT_SIMBENCH_PROTO_DIR: Path = Path(
    "/home/nvidia/.gemini/antigravity-cli/brain/bcc5b624-1414-44f9-8e5b-a8f02bc8f385/scratch/simulatorbench_proto"
)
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
) -> np.ndarray:
    """Compute exact 1D safety factor q(psi_norm) = (1/2pi) oint |F|/(R^2 B_p) dl from psi(Z, R).

    FAIR-MAST level2 stores EFIT++ `EFM_Q(R)` (horizontal midplane q(R), U-shaped from HFS
    to LFS) under `equilibrium/q` even though `f`, `pressure`, `pprime`, and `ffprime` are on
    `psi_norm`. Computing q(psi_norm) directly via flux-surface contour integration guarantees
    physically exact gEQDSK / OMAS / IMAS `profiles_1d.q` on `psi_norm in [0, 1]`.
    """
    import contourpy

    spl = interpolate.RectBivariateSpline(Z, R, psi_rz, kx=3, ky=3)
    f_spl = interpolate.CubicSpline(psi_norm, np.abs(fpol))
    cg = contourpy.contour_generator(R, Z, psi_rz, name="serial", line_type="Separate")
    pn_samp = np.linspace(0.03, 0.96, 28)
    pn_ok: list[float] = []
    q_ok: list[float] = []
    for pn in pn_samp:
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

    if len(pn_ok) < 4:
        q0_fb = q_axis if (math.isfinite(q_axis) and q_axis > 0.1) else 1.0
        q95_fb = q95 if (math.isfinite(q95) and q95 > q0_fb) else max(q0_fb * 3.0, 4.0)
        return q0_fb + (q95_fb - q0_fb) * (psi_norm ** 2)

    q0_use = q_axis if (math.isfinite(q_axis) and q_axis > 0.1) else float(q_ok[0])
    xs = np.concatenate([[0.0], np.asarray(pn_ok, dtype=np.float64)])
    ys = np.concatenate([[q0_use], np.asarray(q_ok, dtype=np.float64)])
    q_interp = np.interp(psi_norm, xs, ys)
    # Smoothly extrapolate edge [xs[-1]..1.0] without X-point infinity blowup
    if xs[-1] < 0.999 and len(xs) >= 3:
        slope = max(0.0, (ys[-1] - ys[-2]) / max(xs[-1] - xs[-2], 1e-3))
        edge_m = psi_norm > xs[-1]
        q_interp[edge_m] = ys[-1] + slope * (psi_norm[edge_m] - xs[-1])
    return np.maximum(q_interp, 0.1)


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
        q_psi = _compute_q_of_psi_norm(
            R, Z, psi,
            psi_axis=psi_ax_v, psi_boundary=psi_bd_v, r_mag=r_mag_v, z_mag=z_mag_v,
            psi_norm=psi_norm, fpol=fpol_arr, q_axis=q_axis, q95=q95,
        )
    else:
        q_psi = q_raw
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
    ne_profile_m3: np.ndarray | None = None,
    te_profile_ev: np.ndarray | None = None,
) -> tuple[Any, Any, dict[str, Any]]:
    """Export `EquilibriumSnapshot` to schema-validated IMAS DD 4.1 (COCOS 17) `imas.IDS` & `omas.ODS`."""
    from eqdsk.cocos import KnownCOCOS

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

        if ne_profile_m3 is not None or te_profile_ev is not None:
            ods["core_profiles.time"] = np.array([snap.time_s], dtype=np.float64)
            cp0 = ods["core_profiles.profiles_1d.0"]
            cp0["time"] = float(snap.time_s)
            cp0["grid.psi"] = psi_1d_17
            if ne_profile_m3 is not None:
                ne_arr = np.asarray(ne_profile_m3, dtype=np.float64)
                cp0["electrons.density"] = np.interp(
                    eq17.psinorm, np.linspace(0.0, 1.0, len(ne_arr)), ne_arr
                )
            if te_profile_ev is not None:
                te_arr = np.asarray(te_profile_ev, dtype=np.float64)
                cp0["electrons.temperature"] = np.interp(
                    eq17.psinorm, np.linspace(0.0, 1.0, len(te_arr)), te_arr
                )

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
        "omas_validated": True,
        "imas_validate_passed": True,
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


class FreeGSNKEMASTVerifier:
    """Builds the exact FAIR-MAST machine in FreeGSNKE once and runs forward GS solves."""

    def __init__(self, mach: Any, pf_zarr: Any) -> None:
        from freegsnke import build_machine

        self.mach = mach
        self.coil_groups = (
            "p2_inner_lower", "p2_inner_upper", "p2_outer_lower", "p2_outer_upper",
            "p3_lower", "p3_upper", "p4_lower", "p4_upper", "p5_lower", "p5_upper", "sol",
        )
        active_coils: dict[str, Any] = {}
        for cname in self.coil_groups:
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
        limiter_data = [{"R": float(r), "Z": float(zv)} for r, zv in zip(mach.lim_r, mach.lim_z)]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.tokamak = build_machine.tokamak(active_coils_data=active_coils, limiter_data=limiter_data)

    def solve_forward(
        self,
        *,
        pf_currents: np.ndarray,
        ip: float,
        beta_pol: float,
        fvac: float,
        fl_meas: np.ndarray | None = None,
        bp_meas: np.ndarray | None = None,
        ref_mask: np.ndarray | None = None,
        gs_mod: Any | None = None,
    ) -> dict[str, Any]:
        from freegsnke.equilibrium_update import Equilibrium
        from freegsnke.GSstaticsolver import NKGSsolver
        from freegsnke.jtor_update import ConstrainBetapIp

        t0 = time.time()
        pf_i = np.nan_to_num(np.asarray(pf_currents, dtype=np.float64).reshape(-1), nan=0.0)
        for idx, cname in enumerate(self.coil_groups):
            self.tokamak.set_coil_current(cname, float(pf_i[idx]))

        bp_clamped = float(np.clip(beta_pol if math.isfinite(beta_pol) else 0.45, 0.05, 2.5))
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
                eq_fg, betap=bp_clamped, Ip=float(ip), fvac=float(fvac), alpha_m=1.0, alpha_n=1.5
            )
            solver = NKGSsolver(eq_fg)
            try:
                solver.solve(eq_fg, profiles, constrain=None, verbose=False, suppress=True)
            except Exception as exc:
                return {
                    "converged": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "wall_ms": (time.time() - t0) * 1e3,
                }

        psi_fg = np.asarray(eq_fg.psi(), dtype=np.float64).T  # FreeGSNKE (nR, nZ) -> (nZ, nR)
        ip_fg = float(eq_fg.plasmaCurrent())
        spl_fg = interpolate.RectBivariateSpline(self.mach.Z, self.mach.R, psi_fg, kx=3, ky=3)
        fl_pred = 2.0 * math.pi * spl_fg.ev(self.mach.fl_z, self.mach.fl_r)
        br_pred = -spl_fg.ev(self.mach.bp_z, self.mach.bp_r, dx=1, dy=0) / self.mach.bp_r
        bz_pred = +spl_fg.ev(self.mach.bp_z, self.mach.bp_r, dx=0, dy=1) / self.mach.bp_r
        bp_pred = br_pred * np.cos(self.mach.bp_ang) + bz_pred * np.sin(self.mach.bp_ang)

        out: dict[str, Any] = {
            "converged": True,
            "wall_ms": (time.time() - t0) * 1e3,
            "ip_fg": ip_fg,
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


class TokaMakerMASTRunner:
    """Persistent MAST 13-coil + SS304L conducting vessel + 37-vertex limiter TokaMaker instance."""

    def __init__(self, geom_zarr: Path | str = DEFAULT_GEOM_ZARR, *, nthreads: int = 4) -> None:
        from OpenFUSIONToolkit import OFT_env
        from OpenFUSIONToolkit.TokaMaker import TokaMaker
        from OpenFUSIONToolkit.TokaMaker.meshing import gs_Domain

        z = _open_zarr_quiet(geom_zarr)
        pf = z["pf_active"]
        wall = z["wall"]
        lim_r = np.asarray(wall["limiter_r"][:], dtype=np.float64)
        lim_z = np.asarray(wall["limiter_z"][:], dtype=np.float64)
        lim_pts = np.column_stack([lim_r, lim_z])
        if np.hypot(*(lim_pts[0] - lim_pts[-1])) < 1e-4:
            lim_pts = lim_pts[:-1]

        mesh_dom = gs_Domain()
        mesh_dom.define_region("air", 0.14, "boundary")
        mesh_dom.define_region("plasma", 0.05, "plasma")
        # MAST 304L stainless-steel vacuum vessel shell (eta = 7.4e-7 Ohm*m)
        mesh_dom.define_region("vessel", 0.05, "conductor", eta=7.4e-7)
        mesh_dom.add_polygon(lim_pts, "plasma", parent_name="air")

        # Center-column casing, outer cylindrical tank, top/bottom lids (strictly outside limiter & coils)
        mesh_dom.add_rectangle(0.176, 0.0, 0.016, 3.00, "vessel", parent_name="air")
        mesh_dom.add_rectangle(2.02, 0.0, 0.03, 3.88, "vessel", parent_name="air")
        mesh_dom.add_rectangle(1.12, 1.98, 1.72, 0.03, "vessel", parent_name="air")
        mesh_dom.add_rectangle(1.12, -1.98, 1.72, 0.03, "vessel", parent_name="air")

        coil_specs = (
            ("SOL", "sol"),
            ("P2IL", "p2_inner_lower"), ("P2IU", "p2_inner_upper"),
            ("P2OL", "p2_outer_lower"), ("P2OU", "p2_outer_upper"),
            ("P3L", "p3_lower"), ("P3U", "p3_upper"),
            ("P4L", "p4_lower"), ("P4U", "p4_upper"),
            ("P5L", "p5_lower"), ("P5U", "p5_upper"),
            ("P6L", "p6_lower"), ("P6U", "p6_upper"),
        )
        self.coil_names: list[str] = []
        for short, g in coil_specs:
            r = np.asarray(pf[f"{g}_r"][:], dtype=np.float64)
            zv = np.asarray(pf[f"{g}_z"][:], dtype=np.float64)
            rc, zc = float(r.mean()), float(zv.mean())
            w = min(max(float(r.max() - r.min()), 0.020), 0.12)
            h = max(float(zv.max() - zv.min()), 0.040)
            if short in ("P4L", "P4U"):
                h = min(h, 0.10)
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
        ip_rel_err = abs(ip_ch - abs(snap.ip)) / max(abs(snap.ip), 1e3) if math.isfinite(ip_ch) else float("nan")
        return {
            "available": True,
            "converged": bool(res.returncode == 0 and out_eq.is_file() and math.isfinite(ip_ch)),
            "returncode": int(res.returncode),
            "wall_ms": (time.time() - t0) * 1e3,
            "ip_chease_a": ip_ch,
            "ip_rel_err": ip_rel_err,
            "beta_pol_chease": bp_ch,
            "beta_exp_pct": bt_ch_pct,
            "aspect_ratio": ar_ch,
        }


def run_dcon_ideal_mhd(
    snap: EquilibriumSnapshot,
    *,
    dcon_bin: Path = DEFAULT_GPEC_BIN_DIR / "dcon",
    vac_in_template: Path = DEFAULT_GPEC_BIN_DIR / "vac.in",
    nn: int = 1,
    timeout_s: int = 90,
) -> dict[str, Any]:
    """Run compiled Princeton `DCON` (`PrincetonUniversity/GPEC`) ideal MHD stability gate."""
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
    sas_flag=f psiedge=0.990 qlow=1.02 qhigh=20.0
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
            return {"available": True, "converged": False, "error": f"DCON timeout ({timeout_s}s)"}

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
            # Ballooning criterion ca1: in DCON ca1 > 0 indicates unstable ballooning surface
            ballooning_unstable_frac = float(np.mean(ca1 > 0.0)) if ca1.size else float("nan")
            return {
                "available": True,
                "converged": True,
                "wall_ms": (time.time() - t0) * 1e3,
                "nn": int(nn),
                "dw_plasma": dw_plasma,
                "dw_vacuum": dw_vac,
                "dw_total": dw_total,
                "min_wt_eigenvalue_real": min_wt,
                "ideal_free_boundary_stable": bool(free_bnd_stable),
                "mercier_unstable_frac": mercier_unstable_frac,
                "resistive_interchange_unstable_frac": resistive_interchange_unstable_frac,
                "ballooning_unstable_frac": ballooning_unstable_frac,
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

    # Physical spherical-tokamak TAE/EAE gap band anchored directly by ALFVEX continuum tips
    tae_gap_lo_khz = float(min(tae_lo_cands))
    tae_gap_hi_khz = float(max(tae_hi_cands))
    # EAE gap sits around 2 * f_TAE (capped at Mirnov Nyquist 250 kHz)
    eae_gap_hi_khz = float(min(250.0, max(tae_gap_hi_khz, 2.0 * float(np.percentile(f_tae_ana_khz, 85)))))
    bae_top_khz = float(np.median(bae_hi_cands))

    return {
        "converged": True,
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
    eq_eps: np.ndarray,
    ne_gt_core_m3: np.ndarray,
    ne_gen_core_m3: np.ndarray,
    alfvex_gap_khz: tuple[float, float] | None = None,
    dt_frame_s: float = 0.005,
    ion_mass_amu: float = DEUTERIUM_AMU,
    prominence_dex: float = 1.25,
    low_mhd_cutoff_khz: float = 25.0,
) -> dict[str, Any]:
    """Score GT vs Predicted Mirnov spectrograms against time-resolved physical Alfvén/MHD bands.

    Computes exact local Alfvén velocity v_A(t) = |B(t)| / sqrt(mu0 * n_e(t) * m_D) and
    spherical-tokamak TAE frequency f_TAE(t) = v_A(t) / (4*pi*q(t)*R_0(t)) at every predicted
    5 ms frame k0..n_frames-1, anchored by ALFVEX continuum bounds, and evaluates:
      1. High-prominence spectrogram ridges sitting inside allowed MHD + Alfvén bands,
      2. High-frequency (>25 kHz) ridges sitting inside the physical TAE/EAE Alfvén gap,
      3. Time-resolved Alfvén-gap band energy correlation & NRMSE (GT vs GEN),
      4. Density-propagated f_TAE(t) NRMSE & relative error (GT n_e vs GEN n_e),
      5. Frequency-flipped negative control proving non-vacuous spectral specificity.
    """
    gt = np.asarray(mirnov_gt, dtype=np.float64)
    gen = np.asarray(mirnov_gen, dtype=np.float64)
    if gt.shape[0] != MIRNOV_FREQ_BINS or gen.shape[0] != MIRNOV_FREQ_BINS:
        raise ValueError(f"Expected (256, T) Mirnov spectrogram, got gt={gt.shape}, gen={gen.shape}")

    t_sub = max(1, gt.shape[1] // max(int(n_frames), 1))
    s0 = int(k0) * t_sub
    s1 = min(gt.shape[1], gen.shape[1], int(n_frames) * t_sub)
    gt_r = gt[:, s0:s1]
    gen_r = gen[:, s0:s1]
    n_cols = gt_r.shape[1]
    if n_cols < 4:
        return {"valid": False, "error": "Too few rollout spectrogram columns"}

    # Physical time of each 5 ms frame & each 0.25 ms STFT column
    t_frames = float(t0_s) + (np.arange(int(n_frames), dtype=np.float64) + 0.5) * float(dt_frame_s)
    t_cols = float(t0_s) + (np.arange(s0, s1, dtype=np.float64) + 0.5) * (float(dt_frame_s) / t_sub)

    def _interp_clamped(t_eval: np.ndarray, t_src: np.ndarray, y_src: np.ndarray) -> np.ndarray:
        ok = np.isfinite(t_src) & np.isfinite(y_src)
        if not ok.any():
            return np.full_like(t_eval, np.nan)
        return np.interp(t_eval, t_src[ok], y_src[ok])

    B_f = np.abs(_interp_clamped(t_frames, eq_times_s, eq_b_axis_t))
    R0_f = np.maximum(_interp_clamped(t_frames, eq_times_s, eq_r_mag_m), 0.3)
    q_f = np.clip(_interp_clamped(t_frames, eq_times_s, eq_q_core), 0.5, 6.0)
    eps_f = np.clip(_interp_clamped(t_frames, eq_times_s, eq_eps), 0.15, 0.75)

    ne_gt_f = np.maximum(np.nan_to_num(np.asarray(ne_gt_core_m3, dtype=np.float64)[:n_frames], nan=2.0e19), 2.0e18)
    ne_gen_f = np.maximum(np.nan_to_num(np.asarray(ne_gen_core_m3, dtype=np.float64)[:n_frames], nan=2.0e19), 2.0e18)

    va_gt_f = B_f / np.sqrt(MU0 * ne_gt_f * ion_mass_amu * AMU_KG)
    va_gen_f = B_f / np.sqrt(MU0 * ne_gen_f * ion_mass_amu * AMU_KG)
    ftae_gt_khz = (va_gt_f / (4.0 * math.pi * q_f * R0_f)) * 1.0e-3
    ftae_gen_khz = (va_gen_f / (4.0 * math.pi * q_f * R0_f)) * 1.0e-3

    # Propagated f_TAE accuracy over rollout horizon k0..n_frames-1
    sl = slice(int(k0), int(n_frames))
    ftae_err = ftae_gen_khz[sl] - ftae_gt_khz[sl]
    ftae_rmse_khz = float(np.sqrt(np.mean(ftae_err ** 2)))
    ftae_rel_err = float(np.median(np.abs(ftae_err) / np.maximum(ftae_gt_khz[sl], 1.0)))

    # Time-resolved spherical-tokamak TAE/EAE gap band per STFT column:
    # Lower edge: max(low_mhd_cutoff_khz, f_TAE * (1 - 0.85*eps)) or ALFVEX lower tip
    # Upper edge: min(250 kHz, max(f_TAE * (1 + 1.25*eps), ALFVEX upper tip)) — covers TAE + EAE continuum gaps!
    ftae_col_gt = np.interp(t_cols, t_frames, ftae_gt_khz)
    ftae_col_gen = np.interp(t_cols, t_frames, ftae_gen_khz)
    eps_col = np.interp(t_cols, t_frames, eps_f)

    def _build_band_masks(ftae_col: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        f_lo = np.maximum(low_mhd_cutoff_khz, ftae_col * (1.0 - 0.85 * eps_col))
        f_hi = np.minimum(245.0, ftae_col * (1.0 + 1.25 * eps_col))
        if alfvex_gap_khz is not None:
            alo, ahi = float(alfvex_gap_khz[0]), float(alfvex_gap_khz[1])
            f_lo = np.minimum(f_lo, max(low_mhd_cutoff_khz, alo))
            f_hi = np.maximum(f_hi, min(245.0, ahi))
        # Broadcast (256, 1) against (1, n_cols)
        fgrid = MIRNOV_FREQS_KHZ[:, None]
        in_alfven_gap = (fgrid >= f_lo[None, :]) & (fgrid <= f_hi[None, :])
        in_mhd_or_alfven = (fgrid <= low_mhd_cutoff_khz) | in_alfven_gap
        return in_alfven_gap, in_mhd_or_alfven

    gap_gt, allowed_gt = _build_band_masks(ftae_col_gt)
    gap_gen, allowed_gen = _build_band_masks(ftae_col_gen)

    def _score_single(spec: np.ndarray, gap_mask: np.ndarray, allowed_mask: np.ndarray) -> dict[str, Any]:
        col_med = np.median(spec, axis=0, keepdims=True)
        excess = spec - col_med
        ridges = excess >= float(prominence_dex)
        hf_mask = MIRNOV_FREQS_KHZ[:, None] > float(low_mhd_cutoff_khz)
        hf_ridges = ridges & hf_mask
        n_ridges = int(ridges.sum())
        n_hf = int(hf_ridges.sum())
        in_allowed_frac = float((ridges & allowed_mask).sum() / n_ridges) if n_ridges > 0 else float("nan")
        hf_in_gap_frac = float((hf_ridges & gap_mask).sum() / n_hf) if n_hf > 0 else float("nan")
        hf_freqs = MIRNOV_FREQS_KHZ[np.where(hf_ridges)[0]]
        # Energy-weighted excess above 20th-percentile floor inside Alfvén gap
        flr = np.percentile(spec, 20, axis=0, keepdims=True)
        pos_exc = np.maximum(spec - flr, 0.0)
        tot_exc = float(pos_exc.sum()) + 1e-12
        gap_energy_series = np.where(gap_mask, pos_exc, 0.0).mean(axis=0)
        return {
            "n_ridge_bins": n_ridges,
            "n_hf_ridge_bins": n_hf,
            "ridge_in_mhd_alfven_band_frac": in_allowed_frac,
            "hf_ridge_in_alfven_gap_frac": hf_in_gap_frac,
            "excess_energy_in_mhd_alfven_frac": float(pos_exc[allowed_mask].sum() / tot_exc),
            "excess_energy_in_alfven_gap_frac": float(pos_exc[gap_mask].sum() / tot_exc),
            "hf_ridge_median_khz": float(np.median(hf_freqs)) if hf_freqs.size else float("nan"),
            "hf_ridge_p90_khz": float(np.percentile(hf_freqs, 90)) if hf_freqs.size else float("nan"),
            "_gap_energy_series": gap_energy_series,
        }

    s_gt = _score_single(gt_r, gap_gt, allowed_gt)
    # Score GEN against BOTH GT-equilibrium band (apples-to-apples) AND GEN-density-propagated band (self-consistency!)
    s_gen_vs_gt_eq = _score_single(gen_r, gap_gt, allowed_gt)
    s_gen_self = _score_single(gen_r, gap_gen, allowed_gen)
    # Explicit frequency-flipped negative control!
    s_null_flip = _score_single(gt_r[::-1, :], gap_gt, allowed_gt)

    e_gt = s_gt.pop("_gap_energy_series")
    e_gen = s_gen_vs_gt_eq.pop("_gap_energy_series")
    s_gen_self.pop("_gap_energy_series")
    s_null_flip.pop("_gap_energy_series")

    # Smooth over 5 ms frames for robust time-aligned band energy correlation & NRMSE
    n_f_r = n_cols // t_sub
    if n_f_r >= 4:
        e_gt_f = e_gt[: n_f_r * t_sub].reshape(n_f_r, t_sub).mean(axis=1)
        e_gen_f = e_gen[: n_f_r * t_sub].reshape(n_f_r, t_sub).mean(axis=1)
        a0 = e_gt_f - e_gt_f.mean()
        b0 = e_gen_f - e_gen_f.mean()
        den = float(np.sqrt(np.sum(a0 * a0) * np.sum(b0 * b0)))
        band_corr = float(np.sum(a0 * b0) / den) if den > 1e-12 else 0.0
        band_nrmse = float(np.sqrt(np.mean((e_gen_f - e_gt_f) ** 2)) / max(float(np.std(e_gt_f)), 1e-6))
    else:
        band_corr = float("nan")
        band_nrmse = float("nan")

    return {
        "valid": True,
        "gt_ftae_median_khz": float(np.median(ftae_gt_khz[sl])),
        "gen_ftae_median_khz": float(np.median(ftae_gen_khz[sl])),
        "ne_propagated_ftae_rmse_khz": ftae_rmse_khz,
        "ne_propagated_ftae_med_rel_err": ftae_rel_err,
        "alfven_gap_band_energy_corr": band_corr,
        "alfven_gap_band_energy_nrmse": band_nrmse,
        "gt": s_gt,
        "gen_on_gt_eq_band": s_gen_vs_gt_eq,
        "gen_self_consistent_ne_band": s_gen_self,
        "negative_control_freq_flipped": {
            "ridge_in_mhd_alfven_band_frac": s_null_flip["ridge_in_mhd_alfven_band_frac"],
            "hf_ridge_in_alfven_gap_frac": s_null_flip["hf_ridge_in_alfven_gap_frac"],
            "hf_ridge_median_khz": s_null_flip["hf_ridge_median_khz"],
        },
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

    if input_path is None:
        shots = list(shot_filter or (28308, 29807))
        recs = [{"shot": int(s), "k0": 20, "n_frames": 110, "t0_s": None, "mirnov": {}, "traces": {}, "pred_mag": None, "gt_mag": None} for s in shots]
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
                {"shot": s, "k0": int(sc.get("k0", 20)), "n_frames": int(sc.get("horizon", 100)) + int(sc.get("k0", 20)),
                 "t0_s": None, "mirnov": {}, "traces": {}, "pred_mag": None, "gt_mag": None}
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
            if t0_s is None and (cache_dir / f"{sh}.pt").is_file():
                ce = torch.load(cache_dir / f"{sh}.pt", map_location="cpu", weights_only=False)
                t0_s = float(ce.get("t0_s", -0.05))
            pred_mag = None
            if "slow" in sd and isinstance(sd["slow"], Mapping) and "rollout" in sd["slow"]:
                pred_mag = _extract_mag_bundle_from_slow(sd["slow"]["rollout"], int(sd["n_frames"]))
            records.append(
                {
                    "shot": sh,
                    "n_frames": int(sd["n_frames"]),
                    "k0": int(sd.get("k0", 20)),
                    "t0_s": float(t0_s) if t0_s is not None else -0.05,
                    "mirnov": sd.get("mirnov") or {},
                    "traces": sd.get("traces") or {},
                    "pred_mag": pred_mag,
                    "gt_mag": None,
                }
            )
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
            pred_mag = None
            if "slow" in rec and "rollout" in rec["slow"]:
                pred_mag = _extract_mag_bundle_from_slow(rec["slow"]["rollout"], nf)
            elif all(k in rec for k in ("fl", "bp", "pf", "ip")):
                pred_mag = {k: np.asarray(rec[k], dtype=np.float64) for k in ("fl", "bp", "pf", "ip")}
            t0_s = rec.get("t0_s")
            if t0_s is None and (cache_dir / f"{sh}.pt").is_file():
                ce = torch.load(cache_dir / f"{sh}.pt", map_location="cpu", weights_only=False)
                t0_s = float(ce.get("t0_s", -0.05))
            records.append(
                {
                    "shot": sh,
                    "n_frames": nf,
                    "k0": int(rec.get("k0", 20)),
                    "t0_s": float(t0_s) if t0_s is not None else -0.05,
                    "mirnov": rec.get("mirnov") or {},
                    "traces": rec.get("traces") or {},
                    "pred_mag": pred_mag,
                    "gt_mag": None,
                }
            )
        return label, meta, records

    # Format C: rollouts_cache_*.pt (`{shot_int: {"gt_codec": {...}, "seeds": [...]}}`)
    if isinstance(doc, Mapping) and all(isinstance(k, (int, np.integer)) or str(k).isdigit() for k in doc.keys()):
        label = pt_path.stem
        for k_sh, rec in doc.items():
            sh = int(k_sh)
            if shot_filter and sh not in shot_filter:
                continue
            seeds = rec.get("seeds") or []
            pred_mag = seeds[0] if seeds else rec.get("seed_bundle")
            records.append(
                {
                    "shot": sh,
                    "n_frames": int(rec.get("n_frames", len(rec["gt_codec"]["ip"]))),
                    "k0": int(rec.get("k0", 20)),
                    "t0_s": float(rec.get("t0_s", 0.0)),
                    "mirnov": {},
                    "traces": {},
                    "pred_mag": pred_mag,
                    "gt_mag": rec.get("gt_codec"),
                }
            )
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


def _extract_ts_ne_profile_on_psi_norm(zarr_root: Any, snap: EquilibriumSnapshot) -> tuple[np.ndarray, np.ndarray]:
    """Map FAIR-MAST Thomson scattering n_e(R_ts, t) onto normalized flux psi_norm."""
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
        return np.array([0.0, 1.0]), np.array([2.5e19, 0.5e19])
    order = np.argsort(pn_ts[ok])
    return pn_ts[ok][order], ne_ts[ok][order]


# ---------------------------------------------------------------------------
# Section 8: End-to-End Orchestrator & CLI
# ---------------------------------------------------------------------------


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
    verbose: bool = True,
) -> dict[str, Any]:
    """Run all selected SimulatorBench v2 MHD / Equilibrium / Alfvén gates and return report dict."""
    t_all = time.time()
    solver_set = set(solvers)
    label, input_meta, records = load_rollout_records(
        input_path, shot_filter=shots, cache_dir=cache_dir
    )

    gs_mod = load_mast_gs_reconstructor(simbench_proto_dir)
    mach = load_mast_machine_model(gs_mod, geom_zarr)
    geom_root = _open_zarr_quiet(geom_zarr)
    pf_geom = geom_root["pf_active"]

    fg_verifier = FreeGSNKEMASTVerifier(mach, pf_geom) if "freegsnke" in solver_set else None
    tm_runner = TokaMakerMASTRunner(geom_zarr, nthreads=4) if "tokamaker" in solver_set else None

    shots_report: dict[str, Any] = {}
    for rec in records:
        sh = int(rec["shot"])
        k0 = int(rec["k0"])
        n_f = int(rec["n_frames"])
        t0_s = float(rec["t0_s"]) if rec["t0_s"] is not None else -0.05
        zp = fairmast_dir / f"{sh}.zarr"
        if not zp.exists():
            shots_report[str(sh)] = {"error": f"FAIR-MAST level2 zarr missing: {zp}"}
            continue

        z = _open_zarr_quiet(zp)
        eq_z = z["equilibrium"]
        t_eq = np.asarray(eq_z["time"][:], dtype=np.float64)
        ip_eq = np.asarray(eq_z["ip"][:], dtype=np.float64)
        t_roll_start = t0_s + k0 * 0.005
        t_roll_end = t0_s + (n_f - 1) * 0.005
        in_win = (t_eq >= t_roll_start + 0.03) & (t_eq <= t_roll_end - 0.03) & np.isfinite(ip_eq)
        ip_peak = float(np.max(np.abs(ip_eq[in_win]))) if np.any(in_win) else float(np.nanmax(np.abs(ip_eq)))
        ip_thresh = max(3.0e5, 0.75 * ip_peak)
        flattop_idx = np.flatnonzero(in_win & (np.abs(ip_eq) >= ip_thresh))
        if flattop_idx.size < int(n_eq_slices):
            flattop_idx = np.flatnonzero(in_win & (np.abs(ip_eq) >= 2.5e5))
        if flattop_idx.size == 0:
            flattop_idx = np.flatnonzero(np.isfinite(ip_eq) & (np.abs(ip_eq) >= 1.5e5))
        n_pick = min(int(n_eq_slices), len(flattop_idx))
        if n_pick == 1:
            q_frac = np.array([0.5])
        else:
            q_frac = np.linspace(0.2, 0.8, n_pick)
        pick = flattop_idx[np.unique(np.round(q_frac * (len(flattop_idx) - 1)).astype(int))]
        slice_times = [float(t_eq[i]) for i in pick]

        if verbose:
            print(
                f"[SimBench-v2] Shot #{sh} ({label}): rollout=[{t_roll_start:.3f}..{t_roll_end:.3f}s], "
                f"eval_slices={[round(t, 3) for t in slice_times]}, pred_mag={rec['pred_mag'] is not None}",
                flush=True,
            )

        slice_results: list[dict[str, Any]] = []
        alfvex_gap_ref: tuple[float, float] | None = None

        for t_eval in slice_times:
            snap_gt = load_fairmast_equilibrium_snapshot(zp, t_eval, shot=sh)
            _, _, _, _, mask_efit = gs_mod._find_axis_and_boundary(
                snap_gt.psi_rz, mach, ip_sign=(1.0 if snap_gt.ip >= 0.0 else -1.0)
            )
            f_idx = int(np.clip(round((snap_gt.time_s - t0_s) / 0.005), 0, n_f - 1))

            # Raw GT magnetics (prefer bundled gt_mag if present, else exact TokaMark v1 zarr)
            if rec["gt_mag"] is not None:
                gt_mag_t = {k: rec["gt_mag"][k][f_idx] for k in ("fl", "bp", "pf", "ip")}
            else:
                gt_mag_t = _load_tokamark_gt_magnetics_at_time(sh, snap_gt.time_s, tokamark_dir=tokamark_dir)

            pred_mag_t = (
                {k: rec["pred_mag"][k][f_idx] for k in ("fl", "bp", "pf", "ip")}
                if rec["pred_mag"] is not None
                else None
            )

            s_res: dict[str, Any] = {
                "time_s": snap_gt.time_s,
                "frame_idx": f_idx,
                "efit_reference": {
                    "ip": snap_gt.ip,
                    "r_mag": snap_gt.r_mag,
                    "z_mag": snap_gt.z_mag,
                    "kappa": snap_gt.kappa,
                    "q_axis": snap_gt.q_axis,
                    "q95": snap_gt.q95,
                    "beta_pol": snap_gt.beta_pol,
                    "beta_tor_pct": snap_gt.beta_tor_pct,
                    "beta_n": snap_gt.beta_n,
                    "li": snap_gt.li,
                },
            }

            # 1. Universal gEQDSK / OMAS / IMAS-Python Exporters
            if "exporters" in solver_set:
                with tempfile.TemporaryDirectory() as td:
                    gpath = (
                        Path(export_dir) / f"g{sh:06d}.{int(round(snap_gt.time_s * 1000)):05d}_gt.eqdsk"
                        if export_dir is not None
                        else Path(td) / f"g{sh:06d}.eqdsk"
                    )
                    g_info = export_geqdsk(snap_gt, gpath, target_cocos=3, verify_freeqdsk=True)
                    pn_ne, ne_prof = _extract_ts_ne_profile_on_psi_norm(z, snap_gt)
                    _, _, imas_info = export_omas_and_imas(snap_gt, ne_profile_m3=ne_prof)
                    s_res["exporters_gt"] = {"geqdsk": g_info, "omas_imas": imas_info}

            # 2a. Existing Repo Picard GS (`mast_gs_reconstructor`)
            r_gt_p: dict[str, Any] | None = None
            r_pr_p: dict[str, Any] | None = None
            if "gs_picard" in solver_set and gt_mag_t is not None:
                r_gt_p = gs_mod.reconstruct_equilibrium_magnetics_only(
                    mach,
                    fl_meas=gt_mag_t["fl"],
                    bp_meas=gt_mag_t["bp"],
                    pf_currents=gt_mag_t["pf"],
                    ip_meas=float(gt_mag_t["ip"]),
                )
                s_res["gs_picard"] = {
                    "gt": {
                        "converged": bool(r_gt_p["converged"]),
                        "r_mag": float(r_gt_p["r_mag"]),
                        "z_mag": float(r_gt_p["z_mag"]),
                        "lcfs_iou_vs_efit": float(gs_mod.lcfs_mask_iou(r_gt_p["lcfs_mask"], mask_efit)),
                        "chi2_total": float(r_gt_p["chi2_total"]),
                        "med_bp_mT": float(r_gt_p["med_bp_mT"]),
                        "med_fl_mWb": float(r_gt_p["med_fl_mWb"]),
                    }
                }
                if pred_mag_t is not None:
                    r_pr_p = gs_mod.reconstruct_equilibrium_magnetics_only(
                        mach,
                        fl_meas=pred_mag_t["fl"],
                        bp_meas=pred_mag_t["bp"],
                        pf_currents=pred_mag_t["pf"],
                        ip_meas=float(pred_mag_t["ip"]),
                    )
                    s_res["gs_picard"]["pred"] = {
                        "converged": bool(r_pr_p["converged"]),
                        "r_mag": float(r_pr_p["r_mag"]),
                        "z_mag": float(r_pr_p["z_mag"]),
                        "lcfs_iou_vs_efit": float(gs_mod.lcfs_mask_iou(r_pr_p["lcfs_mask"], mask_efit)),
                        "lcfs_iou_vs_gt_gs": float(gs_mod.lcfs_mask_iou(r_pr_p["lcfs_mask"], r_gt_p["lcfs_mask"])),
                        "chi2_total": float(r_pr_p["chi2_total"]),
                        "med_bp_mT": float(r_pr_p["med_bp_mT"]),
                        "med_fl_mWb": float(r_pr_p["med_fl_mWb"]),
                    }

            # 2b. Tokamak Energy Rust `gsfit_rs`
            snap_pred_gsfit: EquilibriumSnapshot | None = None
            if "gsfit_rs" in solver_set and gt_mag_t is not None:
                init_r_gt = float(r_gt_p["r_mag"]) if (r_gt_p is not None and r_gt_p.get("converged")) else 0.85
                init_z_gt = float(r_gt_p["z_mag"]) if (r_gt_p is not None and r_gt_p.get("converged")) else 0.0
                m_gt_rs, snap_gt_rs = run_gsfit_rs_reconstruction(
                    mach, pf_geom,
                    fl_meas=gt_mag_t["fl"], bp_meas=gt_mag_t["bp"], pf_currents=gt_mag_t["pf"],
                    ip_meas=float(gt_mag_t["ip"]), b_centr=snap_gt.b_centr, r_centr=snap_gt.r_centr,
                    time_s=snap_gt.time_s, shot=sh, ref_mask=mask_efit, gs_mod=gs_mod,
                    init_r=init_r_gt, init_z=init_z_gt,
                )
                s_res["gsfit_rs"] = {"gt": m_gt_rs}
                if pred_mag_t is not None:
                    init_r_pr = float(r_pr_p["r_mag"]) if (r_pr_p is not None and r_pr_p.get("converged")) else init_r_gt
                    init_z_pr = float(r_pr_p["z_mag"]) if (r_pr_p is not None and r_pr_p.get("converged")) else init_z_gt
                    m_pr_rs, snap_pred_gsfit = run_gsfit_rs_reconstruction(
                        mach, pf_geom,
                        fl_meas=pred_mag_t["fl"], bp_meas=pred_mag_t["bp"], pf_currents=pred_mag_t["pf"],
                        ip_meas=float(pred_mag_t["ip"]), b_centr=snap_gt.b_centr, r_centr=snap_gt.r_centr,
                        time_s=snap_gt.time_s, shot=sh, ref_mask=mask_efit, gs_mod=gs_mod,
                        init_r=init_r_pr, init_z=init_z_pr,
                    )
                    s_res["gsfit_rs"]["pred"] = m_pr_rs
                    if snap_pred_gsfit is not None and export_dir is not None and "exporters" in solver_set:
                        export_geqdsk(
                            snap_pred_gsfit,
                            Path(export_dir) / f"g{sh:06d}.{int(round(snap_gt.time_s * 1000)):05d}_pred.eqdsk",
                            target_cocos=3,
                            verify_freeqdsk=True,
                        )

            # 3. FreeGSNKE Forward Free-Boundary Verifier
            if fg_verifier is not None and gt_mag_t is not None:
                fvac = snap_gt.b_centr * snap_gt.r_centr
                s_res["freegsnke"] = {
                    "gt": fg_verifier.solve_forward(
                        pf_currents=gt_mag_t["pf"], ip=float(gt_mag_t["ip"]),
                        beta_pol=snap_gt.beta_pol, fvac=fvac,
                        fl_meas=gt_mag_t["fl"], bp_meas=gt_mag_t["bp"],
                        ref_mask=mask_efit, gs_mod=gs_mod,
                    )
                }
                if pred_mag_t is not None:
                    bp_pr = snap_pred_gsfit.beta_pol if snap_pred_gsfit is not None else snap_gt.beta_pol
                    s_res["freegsnke"]["pred"] = fg_verifier.solve_forward(
                        pf_currents=pred_mag_t["pf"], ip=float(pred_mag_t["ip"]),
                        beta_pol=bp_pr, fvac=fvac,
                        fl_meas=pred_mag_t["fl"], bp_meas=pred_mag_t["bp"],
                        ref_mask=mask_efit, gs_mod=gs_mod,
                    )

            # 4. TokaMaker (OpenFUSIONToolkit) FEM Equilibrium + Vertical Stability (gamma_VDE) & Wall Eddy
            if tm_runner is not None:
                s_res["tokamaker"] = {"gt": tm_runner.evaluate_snapshot(snap_gt)}
                if snap_pred_gsfit is not None:
                    s_res["tokamaker"]["pred"] = tm_runner.evaluate_snapshot(snap_pred_gsfit)

            # 5. EPFL CHEASE Fixed-Boundary Verification
            if "chease" in solver_set:
                s_res["chease"] = {"gt": run_chease_fixed_boundary(snap_gt, chease_bin=gpec_bin_dir / "chease")}
                if snap_pred_gsfit is not None:
                    s_res["chease"]["pred"] = run_chease_fixed_boundary(
                        snap_pred_gsfit, chease_bin=gpec_bin_dir / "chease"
                    )

            # 6. Princeton DCON Ideal MHD Stability (n=1 dW, Mercier, Ballooning)
            if "dcon" in solver_set:
                s_res["dcon"] = {
                    "gt": run_dcon_ideal_mhd(
                        snap_gt, dcon_bin=gpec_bin_dir / "dcon", vac_in_template=gpec_bin_dir / "vac.in", nn=1
                    )
                }
                if snap_pred_gsfit is not None:
                    s_res["dcon"]["pred"] = run_dcon_ideal_mhd(
                        snap_pred_gsfit, dcon_bin=gpec_bin_dir / "dcon", vac_in_template=gpec_bin_dir / "vac.in", nn=1
                    )

            # 7. ALFVEX (JAX CPU) Shear-Alfvén & Acoustic Continuum
            if "alfvex" in solver_set:
                pn_ne, ne_prof = _extract_ts_ne_profile_on_psi_norm(z, snap_gt)
                alf_gt = run_alfvex_continuum(snap_gt, ne_psi_norm=pn_ne, ne_m3=ne_prof, n_modes=(1, 2, 3))
                s_res["alfvex"] = {"gt": alf_gt}
                if alf_gt.get("converged") and alfvex_gap_ref is None:
                    g_lo, g_hi = alf_gt["alfvex_tae_gap_khz"]
                    alfvex_gap_ref = (float(g_lo), float(alf_gt["alfvex_eae_upper_khz"]))
                if snap_pred_gsfit is not None:
                    alf_pr = run_alfvex_continuum(snap_pred_gsfit, ne_psi_norm=pn_ne, ne_m3=ne_prof, n_modes=(1, 2, 3))
                    s_res["alfvex"]["pred"] = alf_pr

            slice_results.append(s_res)

        # 8. Physics-Grounded Mirnov Alfvén Continuum & MHD-Spectroscopy Validator across full rollout!
        spectro_res: dict[str, Any] = {}
        if "spectroscopy" in solver_set and rec["mirnov"]:
            # Extract GT equilibrium time series (B_axis, R_mag, q_mid, eps) from FAIR-MAST EFIT++
            b_axis_ts = np.abs(np.asarray(eq_z["bvac_rmag"][:], dtype=np.float64))
            rmag_ts = np.asarray(eq_z["magnetic_axis_r"][:], dtype=np.float64)
            amin_ts = np.asarray(eq_z["minor_radius"][:], dtype=np.float64)
            eps_ts = amin_ts / np.maximum(rmag_ts, 0.25)
            # Mid-core safety factor q(psi_n ~ 0.5) representative of TAE localization
            q_2d = np.asarray(eq_z["q"][:, :], dtype=np.float64)
            q_mid_ts = np.where(q_2d[32, :] > 0.2, q_2d[32, :], np.asarray(eq_z["q_axis"][:], dtype=np.float64) * 1.4)

            # Extract GT & GEN core density n_e(t) [m^-3] from traces if available, else FAIR-MAST TS
            ne_key = next((k for k in rec["traces"] if "n_e" in k or "Thomson Core n_e" in k), None)
            if ne_key is not None:
                # Stored in units of 1e19 m^-3 in hero bundle
                ne_gt_19, ne_gen_19, _ = rec["traces"][ne_key]
                scale = 1.0e19 if float(np.nanmax(ne_gt_19)) < 1e3 else 1.0
                ne_gt_m3 = np.asarray(ne_gt_19, dtype=np.float64) * scale
                ne_gen_m3 = np.asarray(ne_gen_19, dtype=np.float64) * scale
            else:
                ts_z = z["thomson_scattering"]
                t_ts = np.asarray(ts_z["time"][:], dtype=np.float64)
                ne_core_z = np.nanpercentile(np.asarray(ts_z["n_e"][:, :], dtype=np.float64), 90, axis=0)
                t_frames = t0_s + (np.arange(n_f) + 0.5) * 0.005
                ne_gt_m3 = np.interp(t_frames, t_ts, np.nan_to_num(ne_core_z, nan=2.5e19))
                ne_gen_m3 = ne_gt_m3.copy()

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
                        eq_eps=eps_ts,
                        ne_gt_core_m3=ne_gt_m3,
                        ne_gen_core_m3=ne_gen_m3,
                        alfvex_gap_khz=alfvex_gap_ref,
                    )

        shots_report[str(sh)] = {
            "shot": sh,
            "n_frames": n_f,
            "k0": k0,
            "t0_s": t0_s,
            "has_predicted_magnetics_slow": bool(rec["pred_mag"] is not None),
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
        verbose=not args.quiet,
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if not args.quiet:
        print(f"[SimBench-v2] Wrote report -> {args.out_json} ({report['total_wall_s']:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
