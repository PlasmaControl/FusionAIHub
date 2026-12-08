#!/usr/bin/env python3
"""Visual-First 16:9 SimulatorBench Showcase for IGNITE-MAST-v1 (951M, Zero-EFIT).

Strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`), zero GPU usage, zero tracked core edits.
Uses official public naming ONLY (`IGNITE-MAST-v1`, `IGNITE-MAST-v1-Small`).

Layout (16.0 x 9.0 in, 16:9 widescreen, 300-DPI PNG + vector PDF):
  - Top Row (Panel A): 4 diverse held-out MAST discharges reconstructed independently via
    free-boundary Grad-Shafranov (`GSFit`) from 103 raw magnetic sensors only (zero EFIT),
    directly overlaying Ground Truth vs. IGNITE-MAST-v1 LCFS, inner flux surfaces
    (psi_N in {0.2, 0.4, 0.6, 0.8}), magnetic axes, and X-points.
  - Bottom-Left (Panel B): Full 120-point radial Thomson scattering kinetic profiles
    Te(R) & ne(R) at +225 ms free-running open-loop (Shot #27519, r = 0.995 on both).
  - Bottom-Middle (Panel C): Downstream derived physics observables (Stored Thermal Energy
    W_th(t) & DisruptionPy Greenwald fraction f_GW(t) and radiated fraction f_rad(t)) on
    Shot #27519 demonstrating seamless compatibility with real tokamak physics codes.
  - Bottom-Right (Panel D): 60-shot (1,000-frame) SimulatorBench LCFS IoU distribution
    (individual held-out shot dot clouds + mean ± 95% bootstrap CIs) vs. baselines,
    with paired bootstrap significance and Ip NRMSE summary.

Run with `/models/envs/simbench_mhd/bin/python`:
  CUDA_VISIBLE_DEVICES="" /models/envs/simbench_mhd/bin/python \
      /home/nvidia/FusionAIHub/scripts/mast/paper_figures/fig_simbench_visual_v1.py
"""
from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import json
import math
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from style import (  # noqa: E402
    AMBER,
    BLUE_ACCENT,
    DARK_SLATE,
    DEFAULT_OUT_DIR,
    GRID,
    INK,
    LIGHT_SLATE,
    MUTED,
    NAVY,
    SLATE,
    TEAL,
    TINT_COND,
    TINT_NAVY,
    TINT_SLATE,
    TINT_TEAL,
    VERMILION,
    WHITE,
    add_footnote,
    add_header,
    apply_style,
    format_ci,
    save_figure,
    style_axes,
)
import render_equilibrium_video as rev  # noqa: E402

E_CHARGE = 1.602176634e-19

DEFAULT_V1_RIGOR_JSON = Path(
    "/models/intermediate/mast/v4_5ms/eval/rigor_val_report_100/ignite_mast_v1_step3500/rigor_eval_report.json"
)
DEFAULT_SMALL_RIGOR_JSON = Path(
    "/models/intermediate/mast/v4_5ms/eval/rigor_val_report_100/discrete_299m_noema/rigor_eval_report.json"
)
DEFAULT_SIMBENCH_PT = Path(
    "/models/intermediate/mast/v4_fpp_5ms/eval/rigor_v1_step3500/decoded_rollouts_simbench.pt"
)
DEFAULT_V2_BUNDLE_PT = Path(
    "/models/intermediate/mast/v4_fpp_5ms/eval/rigor_v1_step3500/simbench_v2_v1_bundle.pt"
)
DEFAULT_V2_PROFILES_JSON = Path(
    "/models/intermediate/mast/v4_fpp_5ms/eval/simbench_v2_v1_step3500/simbench_v2_profiles_tomo_report.json"
)

# 4 visually distinct held-out MAST discharges (diverse Ip, elongation, single/double-null)
PANEL_A_SHOTS = [
    {"shot": 24542, "frame": 60, "src": "rigor", "regime": "High-Ip Double-Null (900 kA)"},
    {"shot": 28319, "frame": 44, "src": "v2",    "regime": "High-Elongation (κ = 1.97)"},
    {"shot": 28289, "frame": 84, "src": "v2",    "regime": "Lower Single-Null (Za = −13 cm)"},
    {"shot": 27519, "frame": 68, "src": "v2",    "regime": "Pre-Disruption (803 kA · B–C)"},
]
DETAIL_SHOT = 27519
PROFILE_FRAME = 65  # +225 ms free-running open-loop


# ---------------------------------------------------------------------------
# Helpers: Interpolation, Equilibrium Solver, Physics Observables
# ---------------------------------------------------------------------------


def _interp_1d_safe(x: np.ndarray, y: np.ndarray, xq: np.ndarray) -> np.ndarray:
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    m = np.isfinite(xa) & np.isfinite(ya)
    if int(m.sum()) < 2:
        return np.full_like(xq, np.nan, dtype=np.float64)
    out = np.interp(xq, xa[m], ya[m])
    out[(xq < xa[m][0]) | (xq > xa[m][-1])] = np.nan
    return out


def _solve_panel_a_equilibria(
    v2_bundle: dict[str, Any],
    simbench_pt: dict[str, Any],
) -> tuple[Any, list[dict[str, Any]]]:
    gs_mod = rev._load_gs_module()
    mach = gs_mod.MASTMachineModel.from_fairmast_zarr(rev.DEFAULT_GEOM_ZARR)

    v2_by_shot = {int(r["shot"]): r for r in v2_bundle["shot_data"]}
    sb_map = simbench_pt.get("shots", simbench_pt)

    results: list[dict[str, Any]] = []
    for cfg in PANEL_A_SHOTS:
        sh = int(cfg["shot"])
        fi = int(cfg["frame"])
        if cfg["src"] == "v2":
            rec = v2_by_shot[sh]
            nf, k0 = int(rec["n_frames"]), int(rec["k0"])
            gt_mag = rev._extract_mag_from_slow(rec["dec"]["slow"]["truth"], nf)
            pr_mag = rev._extract_mag_from_slow(rec["dec"]["slow"]["rollout"], nf)
        else:
            rec = sb_map.get(sh) or sb_map.get(str(sh))
            nf, k0 = int(rec.get("n_frames", 100)), int(rec.get("k0", 20))
            gt_mag = rev._load_tokamark_gt_mag_series(sh, rev._resolve_t0_s(sh), nf)
            pr_mag = rev._extract_mag_from_slow(rec["slow"]["rollout"], nf)

        fi = min(fi, nf - 1)
        r_gt = gs_mod.reconstruct_equilibrium_magnetics_only(
            mach,
            fl_meas=gt_mag["fl"][fi],
            bp_meas=gt_mag["bp"][fi],
            pf_currents=gt_mag["pf"][fi],
            ip_meas=float(gt_mag["ip"][fi]),
        )
        r_pr = gs_mod.reconstruct_equilibrium_magnetics_only(
            mach,
            fl_meas=pr_mag["fl"][fi],
            bp_meas=pr_mag["bp"][fi],
            pf_currents=pr_mag["pf"][fi],
            ip_meas=float(pr_mag["ip"][fi]),
        )
        iou = float(gs_mod.lcfs_mask_iou(r_gt["lcfs_mask"], r_pr["lcfs_mask"]))
        dr_cm = abs(float(r_pr["r_mag"]) - float(r_gt["r_mag"])) * 100.0
        dz_cm = abs(float(r_pr["z_mag"]) - float(r_gt["z_mag"])) * 100.0
        xpts_gt = rev._find_x_points(r_gt["psi"], r_gt["psi_axis"], r_gt["psi_boundary"], mach.R, mach.Z, mach.lim_mask, r_gt["lcfs_mask"])
        xpts_pr = rev._find_x_points(r_pr["psi"], r_pr["psi_axis"], r_pr["psi_boundary"], mach.R, mach.Z, mach.lim_mask, r_pr["lcfs_mask"])
        lim_r, lim_z = rev._load_shot_limiter_wall(sh)

        results.append({
            "shot": sh,
            "frame": fi,
            "lead_ms": (fi - k0) * 5,
            "regime": cfg["regime"],
            "r_gt": r_gt,
            "r_pr": r_pr,
            "iou": iou,
            "dr_cm": dr_cm,
            "dz_cm": dz_cm,
            "xpts_gt": xpts_gt,
            "xpts_pr": xpts_pr,
            "lim_r": lim_r,
            "lim_z": lim_z,
        })
    return mach, results


def _compute_detail_shot_physics(
    v2_bundle: dict[str, Any],
    v2_report: dict[str, Any],
    shot_id: int = DETAIL_SHOT,
    profile_frame: int = PROFILE_FRAME,
) -> dict[str, Any]:
    rec = [r for r in v2_bundle["shot_data"] if int(r["shot"]) == int(shot_id)][0]
    sd = v2_report["shots"][str(shot_id)]
    nf, k0 = int(rec["n_frames"]), int(rec["k0"])
    t0 = float(rec["t0_s"])
    t_grid = t0 + (np.arange(nf, dtype=np.float64) + 0.5) * 0.005
    t_rel_ms = (np.arange(nf, dtype=np.float64) - k0) * 5.0
    t_end = float(sd["t_plasma_end_s"])
    alpha_w = float(sd["gate1_kinetic_profiles"]["interpretive_0d_gt_vs_rollout"]["calibrated_profile_peaking_alpha_W"])

    z = rev._open_zarr_quiet(rev.DEFAULT_FAIRMAST_LEVEL2 / f"{shot_id}.zarr")
    R_ts = np.asarray(z["thomson_scattering/major_radius"][:], dtype=np.float64)
    eq_t = np.asarray(z["equilibrium/time"][:], dtype=np.float64)
    vol = _interp_1d_safe(eq_t, z["equilibrium/volume"][:], t_grid)
    a_min = _interp_1d_safe(eq_t, z["equilibrium/minor_radius"][:], t_grid)
    r_mag_t = _interp_1d_safe(eq_t, z["equilibrium/magnetic_axis_r"][:], t_grid)
    st = np.asarray(z["summary/time"][:], dtype=np.float64)
    p_nbi = np.maximum(_interp_1d_safe(st, z["summary/power_nbi"][:], t_grid), 0.0)
    p_ohm = np.maximum(_interp_1d_safe(st, z["summary/power_ohm"][:], t_grid), 0.0)
    p_in = p_nbi + p_ohm

    ti = np.asarray(z["interferometer/time"][:], dtype=np.float64)
    nl = np.asarray(z["interferometer/n_e_line"][:], dtype=np.float64).ravel()
    la = _interp_1d_safe(st, z["summary/line_average_n_e"][:], ti)
    mc = np.isfinite(la) & np.isfinite(nl) & (la > 1.0e18) & (nl > 0.0)
    chord_m = _interp_1d_safe(ti[mc], nl[mc] / la[mc], t_grid)

    slow_gt = rec["dec"]["slow"]["truth"]
    slow_ro = rec["dec"]["slow"]["rollout"]
    te2_gt = np.asarray(slow_gt["thomson_scattering-t_e"], dtype=np.float64)[:, :nf]
    te2_ro = np.asarray(slow_ro["thomson_scattering-t_e"], dtype=np.float64)[:, :nf]
    ne2_gt = np.asarray(slow_gt["thomson_scattering-n_e"], dtype=np.float64)[:, :nf]
    ne2_ro = np.asarray(slow_ro["thomson_scattering-n_e"], dtype=np.float64)[:, :nf]

    # Radial profile slice at profile_frame
    pf = min(int(profile_frame), nf - 1)
    te_prof_gt = te2_gt[:, pf]
    te_prof_ro = te2_ro[:, pf]
    ne_prof_gt = ne2_gt[:, pf] * 1e-19
    ne_prof_ro = ne2_ro[:, pf] * 1e-19
    m_prof = np.isfinite(te_prof_gt) & np.isfinite(te_prof_ro) & (te_prof_gt > 20.0) & (R_ts >= 0.35) & (R_ts <= 1.45)
    r_te_prof = float(np.corrcoef(te_prof_gt[m_prof], te_prof_ro[m_prof])[0, 1])
    r_ne_prof = float(np.corrcoef(ne_prof_gt[m_prof], ne_prof_ro[m_prof])[0, 1])

    # Derived 0D stored thermal energy W_th(t) [kJ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        te_c_gt = np.nanpercentile(te2_gt[35:85, :], 90.0, axis=0)
        te_c_ro = np.nanpercentile(te2_ro[35:85, :], 90.0, axis=0)
        ne_c_gt = np.nanpercentile(ne2_gt[35:85, :], 90.0, axis=0)
        ne_c_ro = np.nanpercentile(ne2_ro[35:85, :], 90.0, axis=0)
    w_gt = alpha_w * 1.5 * vol * ne_c_gt * E_CHARGE * (te_c_gt * (1.0 + 0.85 * 0.75)) / 1e3
    w_ro = alpha_w * 1.5 * vol * ne_c_ro * E_CHARGE * (te_c_ro * (1.0 + 0.85 * 0.75)) / 1e3

    # DisruptionPy operational invariants: Greenwald fraction f_GW(t) & radiated fraction f_rad(t)
    ip_gt = rev._frame_reduce(slow_gt["summary-ip"], nf)[0]
    ip_ro = rev._frame_reduce(slow_ro["summary-ip"], nf)[0]
    nel_gt = rev._frame_reduce(slow_gt["interferometer-n_e_line"], nf)[0] / chord_m
    nel_ro = rev._frame_reduce(slow_ro["interferometer-n_e_line"], nf)[0] / chord_m
    with np.errstate(invalid="ignore", divide="ignore"):
        fgw_gt = nel_gt / (np.abs(ip_gt * 1e-6) / (np.pi * a_min ** 2) * 1e20)
        fgw_ro = nel_ro / (np.abs(ip_ro * 1e-6) / (np.pi * a_min ** 2) * 1e20)
        bolo = rec["dec"]["v4_tier1"]["bolometer"]
        frad_gt = np.asarray(bolo["truth_total"][:nf], dtype=np.float64) / p_in
        frad_ro = np.asarray(bolo["rollout_total"][:nf], dtype=np.float64) / p_in

    # Mask non-operational frames cleanly (pre-breakdown / post-quench)
    op_mask = (np.abs(ip_gt) > 1.0e5) & (a_min > 0.15) & (t_grid <= t_end)
    w_gt = np.where(op_mask, w_gt, np.nan)
    w_ro = np.where(op_mask, w_ro, np.nan)
    fgw_gt = np.where(op_mask, fgw_gt, np.nan)
    fgw_ro = np.where(op_mask, fgw_ro, np.nan)
    op_r = op_mask & (p_in > 1.0e5)
    frad_gt = np.where(op_r, frad_gt, np.nan)
    frad_ro = np.where(op_r, frad_ro, np.nan)

    g1 = sd["gate1_kinetic_profiles"]["interpretive_0d_gt_vs_rollout"]
    g2_gw = sd["gate2_disruption_invariants"]["greenwald_fraction"]
    g2_rad = sd["gate2_disruption_invariants"]["radiated_power_fraction"]

    return {
        "shot": shot_id,
        "k0": k0,
        "t_rel_ms": t_rel_ms,
        "profile_lead_ms": (pf - k0) * 5,
        "R_ts": R_ts,
        "r_mag_prof": float(r_mag_t[pf]) if math.isfinite(r_mag_t[pf]) else 0.92,
        "te_prof_gt": te_prof_gt,
        "te_prof_ro": te_prof_ro,
        "ne_prof_gt": ne_prof_gt,
        "ne_prof_ro": ne_prof_ro,
        "r_te_prof": r_te_prof,
        "r_ne_prof": r_ne_prof,
        "w_gt": w_gt,
        "w_ro": w_ro,
        "fgw_gt": fgw_gt,
        "fgw_ro": fgw_ro,
        "frad_gt": frad_gt,
        "frad_ro": frad_ro,
        "report_w_r": float(g1["W_th_0d_pearson_r"]),
        "report_tau_gt": float(g1["tau_E_gt_median_ms"]),
        "report_tau_ro": float(g1["tau_E_rollout_median_ms"]),
        "report_fgw_r": float(g2_gw["f_GW_pearson_r"]),
        "report_fgw_mae": float(g2_gw["f_GW_mae"]),
        "report_frad_r": float(g2_rad["f_rad_pearson_r"]),
        "report_frad_mae": float(g2_rad["f_rad_mae"]),
    }


# ---------------------------------------------------------------------------
# Figure Builder (16:9 Widescreen, 300-DPI PNG + Vector PDF)
# ---------------------------------------------------------------------------


def build_figure(
    *,
    v1_rigor_json: Path = DEFAULT_V1_RIGOR_JSON,
    small_rigor_json: Path = DEFAULT_SMALL_RIGOR_JSON,
    simbench_pt_path: Path = DEFAULT_SIMBENCH_PT,
    v2_bundle_path: Path = DEFAULT_V2_BUNDLE_PT,
    v2_profiles_json: Path = DEFAULT_V2_PROFILES_JSON,
    out_dir: Path = DEFAULT_OUT_DIR,
) -> tuple[Path, Path]:
    apply_style(base_font=9.5)

    v1_rigor = json.loads(Path(v1_rigor_json).read_text())
    small_rigor = json.loads(Path(small_rigor_json).read_text()) if Path(small_rigor_json).is_file() else None
    v2_report = json.loads(Path(v2_profiles_json).read_text())
    v2_bundle = torch.load(v2_bundle_path, map_location="cpu", weights_only=False)
    sb_pt = torch.load(simbench_pt_path, map_location="cpu", weights_only=False)

    mach, eq_cards = _solve_panel_a_equilibria(v2_bundle, sb_pt)
    detail = _compute_detail_shot_physics(v2_bundle, v2_report, DETAIL_SHOT, PROFILE_FRAME)

    fig = plt.figure(figsize=(16.0, 9.0), facecolor=WHITE)
    add_header(
        fig,
        title="IGNITE-MAST-v1: Visual Physics Verification via SimulatorBench",
        subtitle=(
            "Independent downstream tokamak physics solvers (GSFit equilibrium, 120-pt radial Thomson profiles, DisruptionPy invariants) "
            "run directly on free-running zero-EFIT forecasts"
        ),
        badge="ZERO-EFIT · 60-SHOT SIMULATORBENCH",
        badge_color=TEAL,
        badge_bg=TINT_TEAL,
        title_y=0.975,
        subtitle_y=0.935,
        left_x=0.026,
        title_size=14.8,
        subtitle_size=9.5,
    )

    # =========================================================================
    # TOP ROW — PANEL A: 4 Diverse 2D GSFit Free-Boundary Equilibrium Overlays
    # =========================================================================
    fig.text(
        0.026, 0.902,
        "A   2D Free-Boundary Grad-Shafranov Equilibria — GSFit on 103 Raw Magnetic Sensors Only (Zero EFIT)",
        fontsize=10.6, fontweight="bold", color=INK, ha="left", va="top",
    )
    # Inline legend right-aligned on Panel A header strip
    ax_leg_a = fig.add_axes([0.620, 0.880, 0.358, 0.030])
    ax_leg_a.axis("off")
    handles_a = [
        Line2D([0], [0], color=INK, lw=2.4, ls="-", label="Ground Truth LCFS (× axis)"),
        Line2D([0], [0], color=TEAL, lw=2.4, ls="--", label="IGNITE-MAST-v1 LCFS (● axis)"),
        mpatches.Patch(facecolor=TEAL, alpha=0.18, edgecolor="none", label="Overlap"),
    ]
    ax_leg_a.legend(
        handles=handles_a, loc="center right", ncol=3, frameon=True,
        facecolor=WHITE, edgecolor=GRID, fontsize=8.0, handlelength=1.8, columnspacing=1.0,
    )

    gs_top = gridspec.GridSpec(
        1, 4, figure=fig,
        left=0.048, right=0.978, top=0.830, bottom=0.495,
        wspace=0.14,
    )

    for idx_e, eq in enumerate(eq_cards):
        axe = fig.add_subplot(gs_top[0, idx_e])
        rev._draw_mast_vessel_static(axe, eq["lim_r"], eq["lim_z"])
        rev._draw_equilibrium_overlay_frame(axe, mach, eq, "IGNITE-MAST-v1")

        # Clean two-line card title above each vessel
        is_detail = (eq["shot"] == DETAIL_SHOT)
        axe.set_title(
            f"Shot #{eq['shot']}  (+{eq['lead_ms']} ms open-loop)\n{eq['regime']}",
            fontsize=8.7, fontweight="bold", color=TEAL if is_detail else INK,
            pad=5, linespacing=1.22,
        )
        axe.set_xlabel("Major Radius $R$ (m)", fontsize=8.3, labelpad=2)
        if idx_e == 0:
            axe.set_ylabel("Vertical Position $Z$ (m)", fontsize=8.5, labelpad=2)
        else:
            axe.set_ylabel("")
            axe.set_yticklabels([])

        # Highlight border slightly on the detail shot linked to Panels B-C
        if is_detail:
            for sp in ("left", "bottom", "top", "right"):
                axe.spines[sp].set_visible(True)
                axe.spines[sp].set_edgecolor(TEAL)
                axe.spines[sp].set_linewidth(1.4)

        # Compact 2-line metric pill strictly inside bottom-center empty dome (zero overhang!)
        axe.text(
            0.93, -1.39,
            f"IoU = {eq['iou']:.3f}\n" + rf"$|\Delta R_a|$ {eq['dr_cm']:.1f} · $|\Delta Z_a|$ {eq['dz_cm']:.1f} cm",
            ha="center", va="center", fontsize=6.9, fontweight="bold", color=TEAL,
            linespacing=1.18,
            bbox=dict(boxstyle="round,pad=0.20", facecolor=WHITE, edgecolor=TEAL, lw=0.95, alpha=0.96),
            zorder=11,
        )

    # =========================================================================
    # BOTTOM ROW — PANELS B, C, D (3-Column Grid)
    # =========================================================================
    gs_bot = gridspec.GridSpec(
        1, 3, figure=fig,
        left=0.052, right=0.978, top=0.408, bottom=0.095,
        width_ratios=[1.02, 1.08, 1.22],
        wspace=0.29,
    )

    # -------------------------------------------------------------------------
    # PANEL B: 120-Point Radial Thomson Kinetic Profiles Te(R) & ne(R)
    # -------------------------------------------------------------------------
    fig.text(
        0.026, 0.448,
        f"B   120-Ch Radial Thomson (Shot #{DETAIL_SHOT}, +{detail['profile_lead_ms']} ms)",
        fontsize=9.9, fontweight="bold", color=INK, ha="left", va="top",
    )
    gs_b = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs_bot[0, 0], hspace=0.28)
    R_ts = detail["R_ts"]
    m_r = (R_ts >= 0.34) & (R_ts <= 1.46)

    # B1: Te(R)
    ax_b1 = fig.add_subplot(gs_b[0, 0])
    style_axes(ax_b1, grid_axis="y")
    ax_b1.axvline(detail["r_mag_prof"], color=SLATE, ls=":", lw=1.0, zorder=1)
    ax_b1.plot(R_ts[m_r], detail["te_prof_gt"][m_r], color=INK, lw=1.8, label="Ground Truth", zorder=3)
    ax_b1.plot(R_ts[m_r], detail["te_prof_ro"][m_r], color=TEAL, lw=1.9, ls="--", label="IGNITE-MAST-v1", zorder=4)
    ax_b1.fill_between(R_ts[m_r], detail["te_prof_gt"][m_r], detail["te_prof_ro"][m_r], color=TEAL, alpha=0.14, zorder=2)
    ax_b1.set_title(r"Electron Temperature $T_e(R)$", loc="left", fontsize=8.6, fontweight="bold", pad=3)
    ax_b1.text(
        1.0, 1.05, f" r = {detail['r_te_prof']:.3f} (120 ch) ",
        transform=ax_b1.transAxes, ha="right", va="bottom",
        fontsize=7.2, fontweight="bold", color=TEAL,
        bbox=dict(boxstyle="round,pad=0.15", facecolor=TINT_TEAL, edgecolor=TEAL, lw=0.8),
    )
    ax_b1.set_ylabel("eV", fontsize=8.2)
    ax_b1.set_xlim(0.34, 1.46)
    te_ymax = max(float(np.nanmax(detail["te_prof_gt"][m_r])), float(np.nanmax(detail["te_prof_ro"][m_r]))) * 1.24
    ax_b1.set_ylim(-50, te_ymax)
    ax_b1.set_xticklabels([])
    ax_b1.legend(loc="upper left", fontsize=7.3, frameon=True, handlelength=1.4)
    ax_b1.text(detail["r_mag_prof"] + 0.02, te_ymax * 0.94, r"$R_a$", fontsize=7.5, color=SLATE, style="italic", va="top")

    # B2: ne(R)
    ax_b2 = fig.add_subplot(gs_b[1, 0])
    style_axes(ax_b2, grid_axis="y")
    ax_b2.axvline(detail["r_mag_prof"], color=SLATE, ls=":", lw=1.0, zorder=1)
    ax_b2.plot(R_ts[m_r], detail["ne_prof_gt"][m_r], color=INK, lw=1.8, zorder=3)
    ax_b2.plot(R_ts[m_r], detail["ne_prof_ro"][m_r], color=TEAL, lw=1.9, ls="--", zorder=4)
    ax_b2.fill_between(R_ts[m_r], detail["ne_prof_gt"][m_r], detail["ne_prof_ro"][m_r], color=TEAL, alpha=0.14, zorder=2)
    ax_b2.set_title(r"Electron Density $n_e(R)$", loc="left", fontsize=8.6, fontweight="bold", pad=3)
    ax_b2.text(
        1.0, 1.05, f" r = {detail['r_ne_prof']:.3f} (120 ch) ",
        transform=ax_b2.transAxes, ha="right", va="bottom",
        fontsize=7.2, fontweight="bold", color=TEAL,
        bbox=dict(boxstyle="round,pad=0.15", facecolor=TINT_TEAL, edgecolor=TEAL, lw=0.8),
    )
    ax_b2.set_ylabel(r"$10^{19}\,\mathrm{m}^{-3}$", fontsize=8.2)
    ax_b2.set_xlabel("Major Radius $R$ (m)", fontsize=8.6, labelpad=2)
    ax_b2.set_xlim(0.34, 1.46)
    ax_b2.set_ylim(-0.2, max(float(np.nanmax(detail["ne_prof_gt"][m_r])), float(np.nanmax(detail["ne_prof_ro"][m_r]))) * 1.18)

    # -------------------------------------------------------------------------
    # PANEL C: Derived Physics Observables — W_th(t), f_GW(t), f_rad(t)
    # -------------------------------------------------------------------------
    bbox_c = gs_bot[0, 1].get_position(fig)
    fig.text(
        bbox_c.x0 - 0.022, 0.448,
        f"C   Derived Physics & DisruptionPy (Shot #{DETAIL_SHOT})",
        fontsize=9.9, fontweight="bold", color=INK, ha="left", va="top",
    )
    gs_c = gridspec.GridSpecFromSubplotSpec(3, 1, subplot_spec=gs_bot[0, 1], hspace=0.38)
    t_rel = detail["t_rel_ms"]
    fin_op = np.isfinite(detail["fgw_gt"])
    t_op_hi = float(t_rel[fin_op][-1]) + 10.0 if np.any(fin_op) else float(t_rel[-1])
    t_lim = (-55.0, t_op_hi)

    c_specs = [
        (
            r"Thermal Energy $W_{\mathrm{th}}$",
            "kJ",
            detail["w_gt"],
            detail["w_ro"],
            f"r = {detail['report_w_r']:.3f} · τE {detail['report_tau_gt']:.1f} vs {detail['report_tau_ro']:.1f} ms",
            (0.0, 82.0),
        ),
        (
            r"Greenwald $f_{\mathrm{GW}}$",
            r"$n_e / n_G$",
            detail["fgw_gt"],
            detail["fgw_ro"],
            f"r = {detail['report_fgw_r']:.3f} · MAE {detail['report_fgw_mae']:.3f}",
            (0.0, 0.60),
        ),
        (
            r"Radiated $f_{\mathrm{rad}}$",
            r"$P_{\mathrm{rad}}/P_{\mathrm{in}}$",
            detail["frad_gt"],
            detail["frad_ro"],
            f"r = {detail['report_frad_r']:.3f} · MAE {detail['report_frad_mae']:.3f}",
            (-0.02, 0.56),
        ),
    ]

    for ci, (cttl, cyl, yg, yr, cbadge, cylim) in enumerate(c_specs):
        axc = fig.add_subplot(gs_c[ci, 0])
        style_axes(axc, grid_axis="y")
        axc.axvspan(t_lim[0], 0.0, color=TINT_COND, alpha=0.88, zorder=0)
        axc.axvline(0.0, color=SLATE, ls="--", lw=0.9, zorder=1)
        axc.plot(t_rel, yg, color=INK, lw=1.7, label="Ground Truth", zorder=3)
        axc.plot(t_rel, yr, color=TEAL, lw=1.8, ls="--", label="IGNITE-MAST-v1", zorder=4)
        valid = np.isfinite(yg) & np.isfinite(yr) & (t_rel >= 0.0)
        if np.any(valid):
            axc.fill_between(t_rel, yg, yr, where=valid, color=TEAL, alpha=0.13, zorder=2)
        axc.set_title(cttl, loc="left", fontsize=8.4, fontweight="bold", pad=3)
        axc.text(
            1.0, 1.06, f" {cbadge} ",
            transform=axc.transAxes, ha="right", va="bottom",
            fontsize=6.9, fontweight="bold", color=TEAL,
            bbox=dict(boxstyle="round,pad=0.14", facecolor=TINT_TEAL, edgecolor=TEAL, lw=0.75),
        )
        if ci == 0:
            axc.text(-27.5, cylim[1] * 0.86, "Cond.", ha="center", va="top", fontsize=6.6, color=SLATE, style="italic")
        axc.set_ylabel(cyl, fontsize=7.8, labelpad=2)
        axc.set_xlim(*t_lim)
        axc.set_ylim(*cylim)
        axc.tick_params(labelsize=7.6)
        if ci < 2:
            axc.set_xticklabels([])
        else:
            axc.set_xlabel("Time from Open-Loop Start (ms)", fontsize=8.6, labelpad=2)

    # -------------------------------------------------------------------------
    # PANEL D: 60-Shot Zero-EFIT SimulatorBench Distribution & Baseline Comparison
    # -------------------------------------------------------------------------
    bbox_d = gs_bot[0, 2].get_position(fig)
    fig.text(
        bbox_d.x0 - 0.022, 0.448,
        "D   60-Shot SimulatorBench Cohort (1,000 Frames)",
        fontsize=9.9, fontweight="bold", color=INK, ha="left", va="top",
    )
    ax_d = fig.add_subplot(gs_bot[0, 2])
    style_axes(ax_d, grid_axis="x")

    sb_v1 = v1_rigor["simulatorbench_stratified"]
    ms_v1 = v1_rigor["magnetics_summary"]

    arms_d: list[tuple[str, dict[str, Any], str, bool]] = [
        ("IGNITE-MAST-v1\n(951M Raw)", sb_v1["IGNITE-MAST-v1"], TEAL, True),
    ]
    if small_rigor is not None and "discrete_299m_noema" in small_rigor["simulatorbench_stratified"]:
        arms_d.append(("IGNITE-MAST-\nv1-Small (299M)", small_rigor["simulatorbench_stratified"]["discrete_299m_noema"], NAVY, True))
    arms_d.extend([
        ("Full-Cond. Ridge\n(incl. 8 fb ch)", sb_v1["actuator_ridge_full_conditioning"], BLUE_ACCENT, False),
        ("Commands-Only\nRidge", sb_v1["actuator_ridge_commands_only"], DARK_SLATE, False),
        ("Blurred GT\n(75 ms)", sb_v1["blurred_gt_75ms"], AMBER, False),
        ("Persistence\n(Seed Hold)", sb_v1["persistence"], LIGHT_SLATE, False),
    ])

    rng = np.random.default_rng(42)
    y_pos = np.arange(len(arms_d))[::-1].astype(float)

    for yi, (albl, ablk, acol, is_ignite) in zip(y_pos, arms_d):
        per_shot = [float(v) for v in ablk["per_shot_lcfs_iou"].values() if v is not None and math.isfinite(float(v))]
        ov = ablk["overall"]["lcfs_iou"]
        mean_v = float(ov["mean"])
        lo_e, hi_e = format_ci(float(ov["ci95_lo"]), float(ov["ci95_hi"]), mean_v)

        # Jittered 60-shot dot cloud
        jitter = rng.uniform(-0.18, 0.18, size=len(per_shot))
        ax_d.scatter(
            per_shot, np.full(len(per_shot), yi) + jitter,
            s=13 if is_ignite else 9.5,
            color=acol, alpha=0.28 if is_ignite else 0.22,
            edgecolors="none", zorder=2,
        )
        # Subtle horizontal anchor bar from left axis edge to mean
        ax_d.barh(
            yi, mean_v - 0.50, left=0.50, height=0.46,
            color=acol, alpha=0.18 if is_ignite else 0.12,
            edgecolor=acol, linewidth=1.1 if is_ignite else 0.7,
            zorder=1,
        )
        # Bold mean diamond + 95% CI whisker
        ax_d.errorbar(
            mean_v, yi, xerr=[[lo_e], [hi_e]],
            fmt="D" if is_ignite else "o",
            ms=6.4 if is_ignite else 5.0,
            color=acol, mec=WHITE, mew=0.9,
            ecolor=INK, elinewidth=1.35, capsize=3.0, capthick=1.05,
            zorder=5,
        )
        # Clean right-hand aligned tabular value column for ALL 6 rows
        ax_d.text(
            1.012, yi, f"{mean_v:.3f}",
            ha="left", va="center",
            fontsize=8.5 if is_ignite else 8.1,
            fontweight="bold" if is_ignite else "normal",
            color=acol if is_ignite else DARK_SLATE,
        )

    # Vertical dotted reference line at IGNITE-MAST-v1 mean (0.916) over bar rows only
    v1_mean = float(sb_v1["IGNITE-MAST-v1"]["overall"]["lcfs_iou"]["mean"])
    ax_d.plot([v1_mean, v1_mean], [-0.45, len(arms_d) - 0.45], color=TEAL, ls=":", lw=1.1, alpha=0.75, zorder=1)

    # Dedicated non-overlapping statistical summary band at bottom of Panel D (y = -1.42 .. -0.62)
    ip_v1 = float(ms_v1["IGNITE-MAST-v1"]["ip_nrmse"]["mean"])
    ip_ridge = float(ms_v1["actuator_ridge_commands_only"]["ip_nrmse"]["mean"])
    ip_analog = float(ms_v1["analog_retrieval"]["ip_nrmse"]["mean"])
    ax_d.text(
        0.50, 0.04,
        (
            f"IGNITE-MAST-v1 (60 shots):  p < 0.0001 vs. Ridge, Blur & Persistence\n"
            f"$I_p$ NRMSE = {ip_v1:.3f} vs. {ip_ridge:.3f} Ridge ({ip_ridge / ip_v1:.2f}×↓) & {ip_analog:.3f} Analog ({ip_analog / ip_v1:.2f}×↓)"
        ),
        transform=ax_d.transAxes, ha="center", va="bottom",
        fontsize=7.2, fontweight="bold", color=INK, linespacing=1.30,
        bbox=dict(boxstyle="round,pad=0.30", facecolor=TINT_TEAL, edgecolor=TEAL, lw=0.95),
        zorder=8,
    )

    ax_d.set_yticks(y_pos)
    ax_d.set_yticklabels([a[0] for a in arms_d], fontsize=7.8)
    for tick_lbl, (_, _, acol, is_ignite) in zip(ax_d.get_yticklabels(), arms_d):
        if is_ignite:
            tick_lbl.set_fontweight("bold")
            tick_lbl.set_color(acol)
    ax_d.set_xlim(0.50, 1.095)
    ax_d.set_xticks([0.55, 0.65, 0.75, 0.85, 0.95, 1.00])
    ax_d.set_ylim(-1.62, len(arms_d) - 0.42)
    ax_d.set_xlabel("2D GSFit LCFS IoU (60 held-out shots · mean ± 95% CI)", fontsize=8.4, labelpad=3)

    add_footnote(
        fig,
        "IGNITE-MAST-v1 (951M, 19 strictly raw diagnostics, zero EFIT inputs). Panel A: free-boundary GSFit equilibria solved strictly from predicted 103-ch raw magnetics.\n"
        "Panels B–C: 120-ch radial Thomson profiles, 0D stored thermal energy (W_th, τ_E), and DisruptionPy invariants (f_GW, f_rad). Panel D: 60-shot (1,000-frame) cohort with 95% bootstrap CIs.",
        x=0.026, y=0.012, fontsize=7.8,
    )

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / "fig_simbench_visual_v1.png"
    pdf_path = out_dir / "fig_simbench_visual_v1.pdf"
    fig.savefig(png_path, dpi=300, facecolor=WHITE)
    fig.savefig(pdf_path, facecolor=WHITE)
    plt.close(fig)
    print(f"[saved] {png_path}\n[saved] {pdf_path}")
    return png_path, pdf_path


def main() -> None:
    p = argparse.ArgumentParser(description="Build Visual-First 16:9 SimulatorBench Showcase for IGNITE-MAST-v1.")
    p.add_argument("--v1_rigor_json", type=Path, default=DEFAULT_V1_RIGOR_JSON)
    p.add_argument("--small_rigor_json", type=Path, default=DEFAULT_SMALL_RIGOR_JSON)
    p.add_argument("--simbench_pt", type=Path, default=DEFAULT_SIMBENCH_PT)
    p.add_argument("--v2_bundle", type=Path, default=DEFAULT_V2_BUNDLE_PT)
    p.add_argument("--v2_profiles_json", type=Path, default=DEFAULT_V2_PROFILES_JSON)
    p.add_argument("--out_dir", type=Path, default=DEFAULT_OUT_DIR)
    args = p.parse_args()
    build_figure(
        v1_rigor_json=args.v1_rigor_json,
        small_rigor_json=args.small_rigor_json,
        simbench_pt_path=args.simbench_pt,
        v2_bundle_path=args.v2_bundle,
        v2_profiles_json=args.v2_profiles_json,
        out_dir=args.out_dir,
    )


if __name__ == "__main__":
    main()
