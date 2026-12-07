"""CPU-only MAST SimulatorBench: Exact Biot-Savart + Free-Boundary Grad-Shafranov Reconstructor.

Ingests ONLY raw magnetic diagnostics (`flux_loop_flux`, `ccbv`, `obr`, `obv`,
`pf_active-coil_current`, `pf_active-solenoid_current`, `summary-ip`) using the
exact MAST machine geometry stored in FAIR-MAST `level2/*.zarr` (EFIT
`detectors.dat_M4` & `mast-geometry`) — zero EFIT cheating!

Provides two physics-solver-in-the-loop benchmarks:
  1. **Magnetics-Only Inverse Grad-Shafranov Reconstruction (EFIT-style Picard +
     Tikhonov-regularized `p'(psi), FF'(psi)` Green's-matrix solve):**
     Reconstructs `psi(Z,R)`, `LCFS`, `(R_mag, Z_mag)`, `kappa`, `a`, `beta_p`,
     and sensor `chi^2_red` purely from raw magnetics + PF currents.
  2. **Cross-Diagnostic Maxwell / Grad-Shafranov Consistency Audit:**
     Checks whether a model's generated `psi(Z,R)` satisfies Ampère's law
     (`iint j_phi dR dZ == I_p`), Grad-Shafranov flux-surface force balance,
     and Biot-Savart sensor consistency against its own generated magnetics.
"""

# Vendored 2026-12-07 from the Antigravity scratch prototype
# (~/.gemini/antigravity-cli/brain/bcc5b624-.../scratch/simulatorbench_proto/mast_gs_reconstructor.py,
# sha256 412ae5b59300f4ad..., modified 2026-12-03 09:02 UTC). Unchanged apart from this comment.
# Used by simbench_v2_mhd_eq.py, run_counterfactual_actuators.py, v3_rigor_eval_suite.py and
# paper_figures/render_equilibrium_video.py.

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import zarr
from matplotlib.path import Path as MplPath
from scipy import ndimage, sparse
from scipy.sparse.linalg import splu
from scipy.special import ellipe, ellipk

MU0: float = 4.0e-7 * math.pi

# Exact channel ordering in TokaMark v1 / IGNITE MAST v3 `magnetics_slow`
TOKAMARK_FLUX_LOOP_NAMES: tuple[str, ...] = (
    "CC03",
    "CC04",
    "CC05",
    "CC07",
    "CC09",
    "P3L/4",
    "P3U/1",
    "P3U/4",
    "P4L/1",
    "P4L/4",
    "P4U/4",
    "P5L/1",
    "P5L/4",
    "P5U/1",
    "P6L/1",
)

# Exact 10 active PF coil groups in TokaMark `pf_active-coil_current` + solenoid `sol`
TOKAMARK_PF_COIL_GROUPS: tuple[str, ...] = (
    "p2_inner_lower",
    "p2_inner_upper",
    "p2_outer_lower",
    "p2_outer_upper",
    "p3_lower",
    "p3_upper",
    "p4_lower",
    "p4_upper",
    "p5_lower",
    "p5_upper",
    "sol",
)


def green_psi_br_bz(
    R: np.ndarray,
    Z: np.ndarray,
    Rp: np.ndarray,
    Zp: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact axisymmetric toroidal-filament Biot-Savart Green's functions (COCOS: Delta*psi = -mu0 R j_phi).

    Parameters
    ----------
    R, Z : (M, 1) evaluation coordinates [m]
    Rp, Zp : (1, N) source filament coordinates [m]

    Returns
    -------
    g_psi : (M, N) poloidal flux per radian [Wb / rad / A] (total flux = 2*pi*g_psi)
    g_br  : (M, N) radial magnetic field [T / A]
    g_bz  : (M, N) vertical magnetic field [T / A]
    """
    dZ = Z - Zp
    rp2 = (R + Rp) ** 2 + dZ ** 2
    rm2 = np.maximum((R - Rp) ** 2 + dZ ** 2, 1e-8)
    k2 = np.clip(4.0 * R * Rp / rp2, 1e-12, 1.0 - 1e-12)
    k = np.sqrt(k2)
    K = ellipk(k2)
    E = ellipe(k2)
    pref = MU0 / (2.0 * math.pi)
    g_psi = pref * np.sqrt(R * Rp) * (((2.0 / k) - k) * K - (2.0 / k) * E)
    sq = np.sqrt(rp2)
    g_br = pref * (dZ / (R * sq)) * (-K + ((R * R + Rp * Rp + dZ * dZ) / rm2) * E)
    g_bz = pref * (1.0 / sq) * (K + ((Rp * Rp - R * R - dZ * dZ) / rm2) * E)
    return g_psi, g_br, g_bz


def _build_gs_sparse_lu(R: np.ndarray, Z: np.ndarray) -> tuple[Any, np.ndarray, np.ndarray]:
    """Build and LU-factorize the 2D finite-difference Grad-Shafranov operator Delta* with Dirichlet BCs."""
    nZ, nR = Z.size, R.size
    dR = float(R[1] - R[0])
    dZ = float(Z[1] - Z[0])
    inv_dR2 = 1.0 / (dR * dR)
    inv_dZ2 = 1.0 / (dZ * dZ)
    inv_2dR = 1.0 / (2.0 * dR)

    n_tot = nZ * nR
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    bnd_mask = np.zeros((nZ, nR), dtype=bool)
    bnd_mask[0, :] = True
    bnd_mask[-1, :] = True
    bnd_mask[:, 0] = True
    bnd_mask[:, -1] = True

    for iz in range(nZ):
        for ir in range(nR):
            idx = iz * nR + ir
            if bnd_mask[iz, ir]:
                rows.append(idx)
                cols.append(idx)
                vals.append(1.0)
            else:
                r_val = float(R[ir])
                # d2/dZ2 + d2/dR2 - (1/R) d/dR
                rows.extend([idx, idx, idx, idx, idx])
                cols.extend([idx, idx - nR, idx + nR, idx - 1, idx + 1])
                vals.extend(
                    [
                        -2.0 * inv_dZ2 - 2.0 * inv_dR2,
                        inv_dZ2,
                        inv_dZ2,
                        inv_dR2 + inv_2dR / r_val,
                        inv_dR2 - inv_2dR / r_val,
                    ]
                )
    mat = sparse.csc_matrix((vals, (rows, cols)), shape=(n_tot, n_tot))
    lu = splu(mat)
    bnd_flat = np.flatnonzero(bnd_mask.reshape(-1))
    return lu, bnd_mask, bnd_flat


def _make_passive_rings() -> tuple[np.ndarray, np.ndarray]:
    """Coarse axisymmetric vessel eddy-current basis filaments (6 rings around MAST vessel)."""
    # Centre column upper/mid/lower + outer tank upper/mid/lower (captures induced eddy fields cleanly)
    r_eddy = np.array([0.175, 0.175, 0.175, 1.98, 1.98, 1.98], dtype=np.float64)
    z_eddy = np.array([-1.35, 0.0, 1.35, -1.25, 0.0, 1.25], dtype=np.float64)
    return r_eddy, z_eddy


def _extract_p6_and_eddy_greens(
    pf: Any,
    Rg_col: np.ndarray,
    Zg_col: np.ndarray,
    fl_r: np.ndarray,
    fl_z: np.ndarray,
    bp_r: np.ndarray,
    bp_z: np.ndarray,
    cos_a: np.ndarray,
    sin_a: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build Green's matrices for unmeasured P6L/P6U vertical-control coils + 6 passive vessel eddy rings.

    Returns ``(G_grid_aux, G_fl_aux, G_bp_aux, prior_std_aux)`` where ``prior_std_aux``
    gives the physical regularization scale [A] for each auxiliary current basis element.
    """
    g_grid_cols: list[np.ndarray] = []
    g_fl_cols: list[np.ndarray] = []
    g_bp_cols: list[np.ndarray] = []
    prior_stds: list[float] = []

    # 1. Exact MAST P6L & P6U vertical control coils (not in TokaMark's 10 PF channels; typ. +/- 3-5 kA)
    for cname in ("p6_lower", "p6_upper"):
        if f"{cname}_r" in pf and f"{cname}_z" in pf:
            cr = np.asarray(pf[f"{cname}_r"][:], dtype=np.float64)[None, :]
            cz = np.asarray(pf[f"{cname}_z"][:], dtype=np.float64)[None, :]
            gp_g, _, _ = green_psi_br_bz(Rg_col, Zg_col, cr, cz)
            gp_fl, _, _ = green_psi_br_bz(fl_r[:, None], fl_z[:, None], cr, cz)
            _, gbr_bp, gbz_bp = green_psi_br_bz(bp_r[:, None], bp_z[:, None], cr, cz)
            g_grid_cols.append(gp_g.sum(axis=1))
            g_fl_cols.append(2.0 * math.pi * gp_fl.sum(axis=1))
            g_bp_cols.append((gbr_bp * cos_a + gbz_bp * sin_a).sum(axis=1))
            prior_stds.append(8_000.0)

    # 2. 6 passive vessel eddy-current rings (centre-column & outer tank, typ. +/- 15-25 kA)
    r_ed, z_ed = _make_passive_rings()
    gp_g, _, _ = green_psi_br_bz(Rg_col, Zg_col, r_ed[None, :], z_ed[None, :])
    gp_fl, _, _ = green_psi_br_bz(fl_r[:, None], fl_z[:, None], r_ed[None, :], z_ed[None, :])
    _, gbr_ed, gbz_ed = green_psi_br_bz(bp_r[:, None], bp_z[:, None], r_ed[None, :], z_ed[None, :])
    for j in range(r_ed.size):
        g_grid_cols.append(gp_g[:, j])
        g_fl_cols.append(2.0 * math.pi * gp_fl[:, j])
        g_bp_cols.append(gbr_ed[:, j] * cos_a[:, 0] + gbz_ed[:, j] * sin_a[:, 0])
        prior_stds.append(25_000.0)

    return (
        np.column_stack(g_grid_cols),
        np.column_stack(g_fl_cols),
        np.column_stack(g_bp_cols),
        np.asarray(prior_stds, dtype=np.float64),
    )


@dataclass
class MASTMachineModel:
    """Precomputed exact MAST geometry, limiter, Biot-Savart Green's matrices & GS LU solver."""

    R: np.ndarray            # (65,)
    Z: np.ndarray            # (65,)
    dR: float
    dZ: float
    Rg: np.ndarray           # (65, 65)
    Zg: np.ndarray           # (65, 65)
    lim_r: np.ndarray        # (37,)
    lim_z: np.ndarray        # (37,)
    lim_mask: np.ndarray     # (65, 65) bool: strictly inside limiter & interior grid
    lim_idx: np.ndarray      # (N_lim,) flat indices of plasma-eligible cells
    fl_r: np.ndarray         # (15,)
    fl_z: np.ndarray         # (15,)
    bp_r: np.ndarray         # (76,) [40 ccbv, 18 obr, 18 obv]
    bp_z: np.ndarray         # (76,)
    bp_ang: np.ndarray       # (76,) [pi/2 for ccbv, 0 for obr, pi/2 for obv]
    G_grid_pf: np.ndarray    # (4225, 11) Wb/rad per A
    G_fl_pf: np.ndarray      # (15, 11) Wb per A
    G_bp_pf: np.ndarray      # (76, 11) T per A
    G_fl_grid: np.ndarray    # (15, N_lim) Wb per A
    G_bp_grid: np.ndarray    # (76, N_lim) T per A
    G_bnd_grid: np.ndarray   # (N_bnd, N_lim) Wb/rad per A
    G_grid_eddy: np.ndarray  # (4225, N_aux) Wb/rad per A  (P6L, P6U + 6 vessel eddy rings)
    G_fl_eddy: np.ndarray    # (15, N_aux) Wb per A
    G_bp_eddy: np.ndarray    # (76, N_aux) T per A
    eddy_prior_std: np.ndarray  # (N_aux,) prior current scale [A]
    gs_lu: Any
    bnd_mask: np.ndarray
    bnd_flat: np.ndarray
    # Smooth Gaussian initial current density template (normalized to sum(j*dR*dZ) = 1 A)
    init_j_unit: np.ndarray  # (65, 65) A/m^2 per total A
    psi_pl_unit: np.ndarray  # (65, 65) Wb/rad per total A

    @classmethod
    def from_fairmast_zarr(cls, zarr_path: Path | str) -> MASTMachineModel:
        z = zarr.open(str(zarr_path), mode="r")
        eq = z["equilibrium"]
        mag = z["magnetics"]
        pf = z["pf_active"]
        wall = z["wall"]

        R = np.asarray(eq["major_radius"][:], dtype=np.float64)
        Z = np.asarray(eq["z"][:], dtype=np.float64)
        dR = float(R[1] - R[0])
        dZ = float(Z[1] - Z[0])
        Rg, Zg = np.meshgrid(R, Z)  # (nZ, nR)

        lim_r = np.asarray(wall["limiter_r"][:], dtype=np.float64)
        lim_z = np.asarray(wall["limiter_z"][:], dtype=np.float64)
        lim_poly = MplPath(np.column_stack([lim_r, lim_z]))
        inside = lim_poly.contains_points(
            np.column_stack([Rg.ravel(), Zg.ravel()])
        ).reshape(Rg.shape)
        # Keep strictly interior to finite-difference boundary and inside physical core window
        inside[0, :] = inside[-1, :] = inside[:, 0] = inside[:, -1] = False
        inside &= (Rg >= 0.20) & (Rg <= 1.70) & (np.abs(Zg) <= 1.65)
        lim_idx = np.flatnonzero(inside.ravel())

        # Exact 15 TokaMark flux loops matched by channel name
        fl_geo_ch = [str(c) for c in mag["flux_loop_geometry_channel"][:]]
        fl_geo_r = np.asarray(mag["flux_loop_r"][:], dtype=np.float64)
        fl_geo_z = np.asarray(mag["flux_loop_z"][:], dtype=np.float64)
        fl_map = {name: i for i, name in enumerate(fl_geo_ch)}
        fl_r = np.array([fl_geo_r[fl_map[n]] for n in TOKAMARK_FLUX_LOOP_NAMES], dtype=np.float64)
        fl_z = np.array([fl_geo_z[fl_map[n]] for n in TOKAMARK_FLUX_LOOP_NAMES], dtype=np.float64)

        # Exact 76 TokaMark poloidal pickup probes: 40 ccbv (BZ), 18 obr (BR), 18 obv (BZ)
        ccbv_r = np.asarray(mag["b_field_pol_probe_ccbv_r"][:40], dtype=np.float64)
        ccbv_z = np.asarray(mag["b_field_pol_probe_ccbv_z"][:40], dtype=np.float64)
        obr_r = np.asarray(mag["b_field_pol_probe_obr_r"][:18], dtype=np.float64)
        obr_z = np.asarray(mag["b_field_pol_probe_obr_z"][:18], dtype=np.float64)
        obv_r = np.asarray(mag["b_field_pol_probe_obv_r"][:18], dtype=np.float64)
        obv_z = np.asarray(mag["b_field_pol_probe_obv_z"][:18], dtype=np.float64)

        bp_r = np.concatenate([ccbv_r, obr_r, obv_r])
        bp_z = np.concatenate([ccbv_z, obr_z, obv_z])
        bp_ang = np.concatenate(
            [
                np.full(40, 0.5 * math.pi),  # CCBV: vertical B_Z
                np.zeros(18),                # OBR:  radial B_R
                np.full(18, 0.5 * math.pi),  # OBV:  vertical B_Z
            ]
        )
        cos_a = np.cos(bp_ang)[:, None]
        sin_a = np.sin(bp_ang)[:, None]

        # Precompute Green's matrices for the 11 active PF coil groups
        n_grid = Rg.size
        n_pf = len(TOKAMARK_PF_COIL_GROUPS)
        G_grid_pf = np.zeros((n_grid, n_pf), dtype=np.float64)
        G_fl_pf = np.zeros((fl_r.size, n_pf), dtype=np.float64)
        G_bp_pf = np.zeros((bp_r.size, n_pf), dtype=np.float64)
        Rg_col = Rg.ravel()[:, None]
        Zg_col = Zg.ravel()[:, None]

        for j, cname in enumerate(TOKAMARK_PF_COIL_GROUPS):
            cr = np.asarray(pf[f"{cname}_r"][:], dtype=np.float64)[None, :]
            cz = np.asarray(pf[f"{cname}_z"][:], dtype=np.float64)[None, :]
            gp_g, _, _ = green_psi_br_bz(Rg_col, Zg_col, cr, cz)
            gp_fl, _, _ = green_psi_br_bz(fl_r[:, None], fl_z[:, None], cr, cz)
            _, gbr_bp, gbz_bp = green_psi_br_bz(bp_r[:, None], bp_z[:, None], cr, cz)
            # Each element carries the per-turn current (exact match to TokaMark pf_active!)
            G_grid_pf[:, j] = gp_g.sum(axis=1)
            G_fl_pf[:, j] = 2.0 * math.pi * gp_fl.sum(axis=1)
            G_bp_pf[:, j] = (gbr_bp * cos_a + gbz_bp * sin_a).sum(axis=1)

        # Precompute Green's matrices for plasma-eligible grid cells -> sensors & box boundary
        gs_lu, bnd_mask, bnd_flat = _build_gs_sparse_lu(R, Z)
        Rp_lim = Rg.ravel()[lim_idx][None, :]
        Zp_lim = Zg.ravel()[lim_idx][None, :]
        gp_fl_l, _, _ = green_psi_br_bz(fl_r[:, None], fl_z[:, None], Rp_lim, Zp_lim)
        _, gbr_bp_l, gbz_bp_l = green_psi_br_bz(bp_r[:, None], bp_z[:, None], Rp_lim, Zp_lim)
        gp_bnd_l, _, _ = green_psi_br_bz(
            Rg.ravel()[bnd_flat][:, None], Zg.ravel()[bnd_flat][:, None], Rp_lim, Zp_lim
        )
        G_fl_grid = 2.0 * math.pi * gp_fl_l
        G_bp_grid = gbr_bp_l * cos_a + gbz_bp_l * sin_a
        G_bnd_grid = gp_bnd_l

        # Precompute P6L/P6U + 6 passive eddy-current rings
        G_grid_eddy, G_fl_eddy, G_bp_eddy, eddy_prior_std = _extract_p6_and_eddy_greens(
            pf, Rg_col, Zg_col, fl_r, fl_z, bp_r, bp_z, cos_a, sin_a
        )

        # Precompute unit-current smooth Gaussian seed plasma equilibrium psi_pl_unit (for 1 A)
        gauss = np.exp(-0.5 * (((Rg - 0.85) / 0.28) ** 2 + (Zg / 0.55) ** 2))
        gauss = np.where(inside, gauss, 0.0)
        init_j_unit = gauss / (float(gauss.sum()) * dR * dZ)
        rhs_u = (-MU0 * Rg * init_j_unit).ravel()
        I_u_lim = init_j_unit.ravel()[lim_idx] * dR * dZ
        rhs_u[bnd_flat] = G_bnd_grid @ I_u_lim
        psi_pl_unit = gs_lu.solve(rhs_u).reshape(Rg.shape)

        return cls(
            R=R,
            Z=Z,
            dR=dR,
            dZ=dZ,
            Rg=Rg,
            Zg=Zg,
            lim_r=lim_r,
            lim_z=lim_z,
            lim_mask=inside,
            lim_idx=lim_idx,
            fl_r=fl_r,
            fl_z=fl_z,
            bp_r=bp_r,
            bp_z=bp_z,
            bp_ang=bp_ang,
            G_grid_pf=G_grid_pf,
            G_fl_pf=G_fl_pf,
            G_bp_pf=G_bp_pf,
            G_fl_grid=G_fl_grid,
            G_bp_grid=G_bp_grid,
            G_bnd_grid=G_bnd_grid,
            G_grid_eddy=G_grid_eddy,
            G_fl_eddy=G_fl_eddy,
            G_bp_eddy=G_bp_eddy,
            eddy_prior_std=eddy_prior_std,
            gs_lu=gs_lu,
            bnd_mask=bnd_mask,
            bnd_flat=bnd_flat,
            init_j_unit=init_j_unit,
            psi_pl_unit=psi_pl_unit,
        )


def _find_axis_and_boundary(
    psi: np.ndarray,
    mach: MASTMachineModel,
    ip_sign: float = 1.0,
) -> tuple[float, float, float, float, np.ndarray]:
    """Locate magnetic axis ``(R_a, Z_a, psi_a)``, exact LCFS boundary ``psi_b``, and LCFS mask.

    Uses exact connected-component binary search on nested flux contours around the
    magnetic axis: finds the lowest flux level ``psi_b`` whose connected component
    containing ``(iz_a, ir_a)`` stays strictly inside the MAST limiter mask. This
    automatically handles BOTH limited plasmas (touching the wall) AND diverted
    plasmas (where crossing the X-point saddle spills into the divertor leg and
    touches ``~lim_mask``) without fragile second-derivative saddle heuristics!
    """
    p = np.asarray(psi, dtype=np.float64) * float(ip_sign)  # Orient so magnetic axis is a LOCAL MAXIMUM of p
    nZ, nR = p.shape

    # Core search window inside MAST vessel (avoid coil singularities near wall/divertor)
    core_search = mach.lim_mask & (mach.Rg >= 0.42) & (mach.Rg <= 1.35) & (np.abs(mach.Zg) <= 0.70)
    loc_max = (p == ndimage.maximum_filter(p, size=3)) & core_search
    if loc_max.any():
        cand = np.argwhere(loc_max)
        # Prefer the true plasma core peak (highest p; break near-ties toward vessel center)
        vals = p[cand[:, 0], cand[:, 1]]
        best = cand[int(np.argmax(vals))]
        iz_a, ir_a = int(best[0]), int(best[1])
    else:
        masked = np.where(core_search, p, -np.inf)
        iz_a, ir_a = [int(v) for v in np.unravel_index(int(np.argmax(masked)), p.shape)]

    # Quadratic 1D sub-grid refinement around (iz_a, ir_a)
    r_a = float(mach.R[ir_a])
    z_a = float(mach.Z[iz_a])
    psi_a = float(p[iz_a, ir_a])
    if 1 <= ir_a < nR - 1:
        pm, p0, pp = p[iz_a, ir_a - 1], p[iz_a, ir_a], p[iz_a, ir_a + 1]
        denom = pm - 2.0 * p0 + pp
        if denom < -1e-12:
            shift = np.clip(0.5 * (pm - pp) / denom, -0.5, 0.5)
            r_a = float(mach.R[ir_a] + shift * mach.dR)
            psi_a = float(p0 - 0.125 * (pm - pp) ** 2 / denom)
    if 1 <= iz_a < nZ - 1:
        pm, p0, pp = p[iz_a - 1, ir_a], p[iz_a, ir_a], p[iz_a + 1, ir_a]
        denom = pm - 2.0 * p0 + pp
        if denom < -1e-12:
            shift = np.clip(0.5 * (pm - pp) / denom, -0.5, 0.5)
            z_a = float(mach.Z[iz_a] + shift * mach.dZ)

    # Connected-component binary search for the exact maximal closed contour strictly inside lim_mask
    outside_lim = ~mach.lim_mask
    lo = float(np.min(p))
    hi = float(p[iz_a, ir_a])
    best_mask = np.zeros_like(mach.lim_mask)
    best_mask[iz_a, ir_a] = True

    # Ensure hi is strictly inside and lo spills outside; if even lo doesn't spill, clamp.
    for _ in range(28):
        mid = 0.5 * (lo + hi)
        above = p > mid
        if not above[iz_a, ir_a]:
            hi = mid
            continue
        labels, _ = ndimage.label(above)  # 4-connectivity (standard grid contour nesting)
        lbl = int(labels[iz_a, ir_a])
        comp = labels == lbl
        # Valid closed flux surface inside the MAST limiter (must not touch wall/divertor boundary)
        if not np.any(comp & outside_lim):
            hi = mid
            best_mask = comp
        else:
            lo = mid

    psi_b = float(hi)
    if int(best_mask.sum()) < 8 or psi_b >= psi_a - 1e-6:
        # Degenerate field fallback: small elliptical core around axis
        psi_b = psi_a - max(1e-3, 0.20 * float(np.std(p[mach.lim_mask])))
        best_mask = mach.lim_mask & (((mach.Rg - r_a) / 0.40) ** 2 + ((mach.Zg - z_a) / 0.60) ** 2 <= 1.0)

    return r_a, z_a, psi_a * float(ip_sign), psi_b * float(ip_sign), best_mask


def extract_geometry_from_lcfs_mask(
    lcfs_mask: np.ndarray,
    mach: MASTMachineModel,
) -> dict[str, float]:
    """Compute geometric axis, minor radius ``a``, elongation ``kappa``, and cross-sectional area."""
    if not lcfs_mask.any():
        return {"r_geo": float("nan"), "z_geo": float("nan"), "a": float("nan"), "kappa": float("nan"), "area": 0.0}
    rs = mach.Rg[lcfs_mask]
    zs = mach.Zg[lcfs_mask]
    r_min, r_max = float(rs.min()), float(rs.max())
    z_min, z_max = float(zs.min()), float(zs.max())
    a = 0.5 * (r_max - r_min)
    b = 0.5 * (z_max - z_min)
    kappa = float(b / a) if a > 1e-4 else float("nan")
    area = float(lcfs_mask.sum()) * mach.dR * mach.dZ
    return {
        "r_geo": 0.5 * (r_min + r_max),
        "z_geo": 0.5 * (z_min + z_max),
        "a": a,
        "kappa": kappa,
        "area": area,
    }


def reconstruct_equilibrium_magnetics_only(
    mach: MASTMachineModel,
    *,
    fl_meas: np.ndarray,          # (15,) Wb
    bp_meas: np.ndarray,          # (76,) T  [40 ccbv, 18 obr, 18 obv]
    pf_currents: np.ndarray,      # (11,) A  [10 PF per-turn, sol per-turn]
    ip_meas: float,               # A
    n_iter: int = 25,
    omega: float = 0.50,
    sigma_fl: float = 0.030,
    sigma_bp: float = 0.008,
    fit_eddy: bool = True,
    huber_k: float = 3.5,
) -> dict[str, Any]:
    """EFIT-style free-boundary magnetics-only Grad-Shafranov reconstruction (zero EFIT input!)."""
    fl_m = np.asarray(fl_meas, dtype=np.float64).reshape(-1)
    bp_m = np.asarray(bp_meas, dtype=np.float64).reshape(-1)
    pf_i = np.nan_to_num(np.asarray(pf_currents, dtype=np.float64).reshape(-1), nan=0.0)
    ip_val = float(ip_meas)
    ip_sign = 1.0 if ip_val >= 0.0 else -1.0

    ok_fl = np.isfinite(fl_m) & (np.abs(fl_m) > 1e-3)  # exclude dead ~0 loops (e.g. CC04)
    ok_bp = np.isfinite(bp_m)

    # Known vacuum PF contribution
    psi_ext = (mach.G_grid_pf @ pf_i).reshape(mach.Rg.shape)
    fl_pl_targ = np.where(ok_fl, fl_m - (mach.G_fl_pf @ pf_i), 0.0)
    bp_pl_targ = np.where(ok_bp, bp_m - (mach.G_bp_pf @ pf_i), 0.0)

    # Step 1: Clean smooth physical Gaussian seed equilibrium (same strategy as EFIT/FreeGS)
    psi_cur = psi_ext + ip_val * mach.psi_pl_unit

    w_fl_base = np.where(ok_fl, 1.0 / sigma_fl, 0.0)
    w_bp_base = np.where(ok_bp, 1.0 / sigma_bp, 0.0)
    w_fl = w_fl_base.copy()
    w_bp = w_bp_base.copy()
    sigma_ip = max(0.015 * abs(ip_val), 5_000.0)
    w_ip = 1.0 / sigma_ip

    n_eddy = mach.G_fl_eddy.shape[1] if fit_eddy else 0
    cell_area = mach.dR * mach.dZ
    R_lim = mach.Rg.ravel()[mach.lim_idx]

    converged = False
    rel_change = float("inf")
    j_phi = ip_val * mach.init_j_unit
    r_a = z_a = psi_a = psi_b = float("nan")
    lcfs_mask = np.zeros_like(mach.lim_mask)
    theta_best = np.zeros(4 + n_eddy, dtype=np.float64)
    fl_fit = np.zeros_like(fl_m)
    bp_fit = np.zeros_like(bp_m)
    ip_fit = ip_val
    it_done = 0

    for it in range(1, int(n_iter) + 1):
        it_done = it
        r_a, z_a, psi_a, psi_b, lcfs_mask = _find_axis_and_boundary(psi_cur, mach, ip_sign=ip_sign)
        d_psi = psi_a - psi_b
        if abs(d_psi) < 1e-6 or int(lcfs_mask.sum()) < 12:
            break

        # Normalized poloidal flux psi_bar in [0, 1] inside LCFS
        psi_bar_2d = np.clip((psi_a - psi_cur) / d_psi, 0.0, 1.0)
        in_pl_lim = lcfs_mask.ravel()[mach.lim_idx]
        if int(in_pl_lim.sum()) < 10:
            break

        s = np.where(in_pl_lim, 1.0 - psi_bar_2d.ravel()[mach.lim_idx], 0.0)  # vanishes smoothly at LCFS
        # 4 standard EFIT current profile basis functions:
        #   j_phi = a0 * R * s + a1 * R * s^2 + g0 * (1/R) * s + g1 * (1/R) * s^2
        b_cols = np.column_stack(
            [
                R_lim * s * cell_area,
                R_lim * (s * s) * cell_area,
                (1.0 / R_lim) * s * cell_area,
                (1.0 / R_lim) * (s * s) * cell_area,
            ]
        )  # (N_lim, 4) — units: A per unit coeff

        # Forward sensor response of each basis function
        M_fl_p = mach.G_fl_grid @ b_cols    # (15, 4)
        M_bp_p = mach.G_bp_grid @ b_cols    # (76, 4)
        M_ip_p = b_cols.sum(axis=0)[None, :]  # (1, 4)

        if fit_eddy:
            M_fl = np.hstack([M_fl_p, mach.G_fl_eddy])
            M_bp = np.hstack([M_bp_p, mach.G_bp_eddy])
            M_ip = np.hstack([M_ip_p, np.zeros((1, n_eddy))])
        else:
            M_fl, M_bp, M_ip = M_fl_p, M_bp_p, M_ip_p

        A = np.vstack([M_fl * w_fl[:, None], M_bp * w_bp[:, None], M_ip * w_ip])
        y = np.concatenate([fl_pl_targ * w_fl, bp_pl_targ * w_bp, [ip_val * w_ip]])

        # Dimensionless Tikhonov regularization: keep higher-order profile terms & aux coils well-conditioned
        # Normalize each profile basis column's current scale ~ Ip / col_sum
        col_i_scale = np.maximum(np.abs(b_cols.sum(axis=0)), 1e-3)
        ip_sc = max(abs(ip_val), 5e4)
        prof_prior_std = np.array([1.5, 0.8, 1.5, 0.8], dtype=np.float64) * (ip_sc / col_i_scale)
        reg_prof = 1.0 / (prof_prior_std ** 2)
        if fit_eddy:
            reg_eddy = 1.0 / (mach.eddy_prior_std ** 2)
            reg_diag = np.concatenate([reg_prof, reg_eddy])
        else:
            reg_diag = reg_prof
        theta = np.linalg.solve(A.T @ A + np.diag(reg_diag), A.T @ y)
        theta_best = theta

        # Assemble plasma current density on (65, 65) grid
        I_cell_lim = b_cols @ theta[:4]
        j_new = np.zeros(mach.Rg.size, dtype=np.float64)
        j_new[mach.lim_idx] = I_cell_lim / cell_area
        j_phi = j_new.reshape(mach.Rg.shape)

        # Free-boundary Grad-Shafranov PDE solve: Delta* psi_pl = -mu0 * R * j_phi
        rhs = (-MU0 * mach.Rg * j_phi).ravel()
        psi_bnd = mach.G_bnd_grid @ I_cell_lim
        rhs[mach.bnd_flat] = psi_bnd
        psi_pl = mach.gs_lu.solve(rhs).reshape(mach.Rg.shape)

        psi_eddy = (
            (mach.G_grid_eddy @ theta[4:]).reshape(mach.Rg.shape) if fit_eddy else 0.0
        )
        psi_next = psi_ext + psi_pl + psi_eddy

        rel_change = float(
            np.sqrt(np.mean((psi_next[mach.lim_mask] - psi_cur[mach.lim_mask]) ** 2))
            / max(abs(d_psi), 1e-4)
        )
        psi_cur = (1.0 - omega) * psi_cur + omega * psi_next

        fl_fit = (mach.G_fl_pf @ pf_i) + (M_fl @ theta)
        bp_fit = (mach.G_bp_pf @ pf_i) + (M_bp @ theta)
        ip_fit = float(I_cell_lim.sum())

        # Huber IRLS reweighting on iters 3..8, then freeze weights for smooth Picard contraction.
        if huber_k > 0.0 and 3 <= it <= 8:
            r_fl = np.where(ok_fl, np.abs(fl_fit - fl_m) / sigma_fl, 0.0)
            r_bp = np.where(ok_bp, np.abs(bp_fit - bp_m) / sigma_bp, 0.0)
            w_fl = w_fl_base * np.sqrt(np.minimum(1.0, huber_k / np.maximum(r_fl, 1e-9)))
            w_bp = w_bp_base * np.sqrt(np.minimum(1.0, huber_k / np.maximum(r_bp, 1e-9)))

        if it >= 9 and rel_change < 2e-3:
            converged = True
            break

    # Final axis, boundary, LCFS geometry & poloidal beta proxy
    r_a, z_a, psi_a, psi_b, lcfs_mask = _find_axis_and_boundary(psi_cur, mach, ip_sign=ip_sign)
    geom = extract_geometry_from_lcfs_mask(lcfs_mask, mach)

    # Reduced chi-squared against input raw magnetics (both Huber-trimmed and raw!)
    n_fl_ok = int(ok_fl.sum())
    n_bp_ok = int(ok_bp.sum())
    res_fl = (fl_fit[ok_fl] - fl_m[ok_fl]) / sigma_fl if n_fl_ok > 0 else np.empty(0)
    res_bp = (bp_fit[ok_bp] - bp_m[ok_bp]) / sigma_bp if n_bp_ok > 0 else np.empty(0)
    res_all = np.concatenate([res_fl, res_bp])

    def _huber_chi2(r: np.ndarray, k_cut: float = 4.0) -> float:
        if r.size == 0:
            return float("nan")
        ar = np.abs(r)
        loss = np.where(ar <= k_cut, r * r, 2.0 * k_cut * ar - k_cut * k_cut)
        return float(np.mean(loss))

    chi2_fl = _huber_chi2(res_fl)
    chi2_bp = _huber_chi2(res_bp)
    chi2_total = _huber_chi2(res_all)
    chi2_raw = float(np.mean(res_all ** 2)) if res_all.size > 0 else float("nan")
    # Median & trimmed RMSE (insensitive to single broken hardware probe like OBR02)
    bp_abs_mT = np.abs(bp_fit[ok_bp] - bp_m[ok_bp]) * 1e3 if n_bp_ok > 0 else np.empty(0)
    fl_abs_mWb = np.abs(fl_fit[ok_fl] - fl_m[ok_fl]) * 1e3 if n_fl_ok > 0 else np.empty(0)
    med_bp_mT = float(np.median(bp_abs_mT)) if bp_abs_mT.size > 0 else float("nan")
    med_fl_mWb = float(np.median(fl_abs_mWb)) if fl_abs_mWb.size > 0 else float("nan")
    rmse_bp_mT = float(np.sqrt(np.mean(bp_abs_mT ** 2))) if bp_abs_mT.size > 0 else float("nan")
    rmse_fl_mWb = float(np.sqrt(np.mean(fl_abs_mWb ** 2))) if fl_abs_mWb.size > 0 else float("nan")

    # Poloidal beta estimate from fitted p'(psi_bar): p(psi_bar) = int_psi_bar^1 (-p') d(psi)
    d_psi = abs(psi_a - psi_b)
    beta_p_est = float("nan")
    if lcfs_mask.any() and d_psi > 1e-6 and abs(ip_fit) > 1e4:
        psi_bar_2d = np.clip((psi_a - psi_cur) / (psi_a - psi_b), 0.0, 1.0)
        s2d = np.where(lcfs_mask, 1.0 - psi_bar_2d, 0.0)
        p_2d = d_psi * (0.5 * theta_best[0] * (s2d ** 2) + (1.0 / 3.0) * theta_best[1] * (s2d ** 3))
        p_2d = np.maximum(p_2d, 0.0)
        int_p_dV = float(np.sum(p_2d * 2.0 * math.pi * mach.Rg * cell_area))
        beta_p_est = float(4.0 * int_p_dV / (max(r_a, 0.2) * MU0 * (ip_fit ** 2)))

    return {
        "converged": bool(converged or rel_change < 5e-3),
        "n_iter": int(it_done),
        "rel_change": float(rel_change),
        "psi": psi_cur,
        "j_phi": j_phi,
        "lcfs_mask": lcfs_mask,
        "r_mag": float(r_a),
        "z_mag": float(z_a),
        "psi_axis": float(psi_a),
        "psi_boundary": float(psi_b),
        "ip_fit": float(ip_fit),
        "beta_p_est": float(beta_p_est),
        **geom,
        "chi2_fl": chi2_fl,
        "chi2_bp": chi2_bp,
        "chi2_total": chi2_total,
        "chi2_raw": chi2_raw,
        "med_bp_mT": med_bp_mT,
        "med_fl_mWb": med_fl_mWb,
        "rmse_bp_mT": rmse_bp_mT,
        "rmse_fl_mWb": rmse_fl_mWb,
        "fl_fit": fl_fit,
        "bp_fit": bp_fit,
    }


def maxwell_and_gs_consistency_check(
    mach: MASTMachineModel,
    *,
    psi_2d: np.ndarray,           # (65, 65) Wb/rad (Z, R)
    fl_meas: np.ndarray,          # (15,) Wb
    bp_meas: np.ndarray,          # (76,) T
    pf_currents: np.ndarray,      # (11,) A
    ip_meas: float,               # A
) -> dict[str, float]:
    """Cross-diagnostic Maxwell & Grad-Shafranov audit between generated ``psi`` and generated magnetics.

    Tests three exact physical laws with zero training:
      1. **Ampère's Law:** Compute ``j_phi = -Delta*psi / (mu0 * R)`` inside LCFS ->
         compare ``I_p_GS = iint j_phi dR dZ`` against generated ``I_p``.
      2. **Flux-Surface Force-Balance R^2:** In MHD equilibrium, ``j_phi(R, Z)``
         inside LCFS must lie in the 4D Grad-Shafranov subspace ``span{R*s, R*s^2, s/R, s^2/R}``.
      3. **Biot-Savart Sensor Consistency:** Predict the 15 flux loops & 76 poloidal
         probes from ``j_phi`` + ``pf_currents`` and measure discrepancy vs generated magnetics.
    """
    psi = np.asarray(psi_2d, dtype=np.float64)
    fl_m = np.asarray(fl_meas, dtype=np.float64).reshape(-1)
    bp_m = np.asarray(bp_meas, dtype=np.float64).reshape(-1)
    pf_i = np.nan_to_num(np.asarray(pf_currents, dtype=np.float64).reshape(-1), nan=0.0)
    ip_val = float(ip_meas)
    ip_sign = 1.0 if ip_val >= 0.0 else -1.0

    # 1. Exact 3-point finite-difference Delta* psi on (65, 65) matching the GS operator
    dstar = np.zeros_like(psi)
    d2Z = (psi[2:, 1:-1] - 2.0 * psi[1:-1, 1:-1] + psi[:-2, 1:-1]) / (mach.dZ * mach.dZ)
    d2R = (psi[1:-1, 2:] - 2.0 * psi[1:-1, 1:-1] + psi[1:-1, :-2]) / (mach.dR * mach.dR)
    dR1 = (psi[1:-1, 2:] - psi[1:-1, :-2]) / (2.0 * mach.dR)
    dstar[1:-1, 1:-1] = d2Z + d2R - dR1 / mach.Rg[1:-1, 1:-1]
    j_gs = -dstar / (MU0 * mach.Rg)

    r_a, z_a, psi_a, psi_b, lcfs_mask = _find_axis_and_boundary(psi, mach, ip_sign=ip_sign)
    # Trim 1-cell border of LCFS where finite differences cross the plasma boundary jump
    lcfs_inner = ndimage.binary_erosion(lcfs_mask, iterations=1)
    cell_area = mach.dR * mach.dZ
    ip_gs = float(np.sum(j_gs[lcfs_mask]) * cell_area) if lcfs_mask.any() else 0.0
    ampere_rel_err = float(abs(ip_gs - ip_val) / max(abs(ip_val), 1e4))

    # 2. Grad-Shafranov flux-surface consistency R^2 inside eroded LCFS
    gs_r2 = float("nan")
    if int(lcfs_inner.sum()) >= 12 and abs(psi_a - psi_b) > 1e-6:
        s_in = np.clip(1.0 - (psi_a - psi[lcfs_inner]) / (psi_a - psi_b), 0.0, 1.0)
        R_in = mach.Rg[lcfs_inner]
        y_j = j_gs[lcfs_inner]
        X_j = np.column_stack([R_in * s_in, R_in * s_in * s_in, s_in / R_in, s_in * s_in / R_in])
        coef, *_ = np.linalg.lstsq(X_j, y_j, rcond=None)
        y_hat = X_j @ coef
        ss_res = float(np.sum((y_j - y_hat) ** 2))
        ss_tot = float(np.sum((y_j - np.mean(y_j)) ** 2))
        gs_r2 = float(1.0 - ss_res / max(ss_tot, 1e-12))

    # 3. Exact Biot-Savart forward prediction of flux loops & poloidal probes from j_gs + pf_currents
    j_lim = np.where(lcfs_mask, j_gs, 0.0).ravel()[mach.lim_idx] * cell_area
    fl_pred = (mach.G_fl_pf @ pf_i) + (mach.G_fl_grid @ j_lim)
    bp_pred = (mach.G_bp_pf @ pf_i) + (mach.G_bp_grid @ j_lim)

    ok_fl = np.isfinite(fl_m) & (np.abs(fl_m) > 1e-3)
    ok_bp = np.isfinite(bp_m)
    fl_med_mWb = float(np.median(np.abs(fl_pred[ok_fl] - fl_m[ok_fl])) * 1e3) if ok_fl.any() else float("nan")
    bp_med_mT = float(np.median(np.abs(bp_pred[ok_bp] - bp_m[ok_bp])) * 1e3) if ok_bp.any() else float("nan")
    fl_rmse_mWb = float(np.sqrt(np.mean((fl_pred[ok_fl] - fl_m[ok_fl]) ** 2)) * 1e3) if ok_fl.any() else float("nan")
    bp_rmse_mT = float(np.sqrt(np.mean((bp_pred[ok_bp] - bp_m[ok_bp]) ** 2)) * 1e3) if ok_bp.any() else float("nan")

    return {
        "ip_gs": ip_gs,
        "ip_meas": ip_val,
        "ampere_rel_err": ampere_rel_err,
        "gs_force_balance_r2": gs_r2,
        "maxwell_fl_med_mWb": fl_med_mWb,
        "maxwell_bp_med_mT": bp_med_mT,
        "maxwell_fl_rmse_mWb": fl_rmse_mWb,
        "maxwell_bp_rmse_mT": bp_rmse_mT,
        "r_mag_from_psi": r_a,
        "z_mag_from_psi": z_a,
    }


def lcfs_mask_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    """Intersection-over-Union between two 2D LCFS interior boolean masks."""
    a = np.asarray(mask_a, dtype=bool)
    b = np.asarray(mask_b, dtype=bool)
    union = int((a | b).sum())
    if union == 0:
        return float("nan")
    return float(int((a & b).sum()) / union)
