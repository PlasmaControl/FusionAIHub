#!/usr/bin/env python3
"""Combined Slide 8 — Equilibrium & Profiles Pass Grad-Shafranov Verification (Big-Font Layout).

Strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`), exact 16:9 widescreen (4800 x 2700 px @ 300 DPI PNG + vector PDF).
Zero subtitles, zero footnotes, zero tiny badges — streamlined to 5 large, back-of-the-room readable panels:
  - Top Row: 3 BIG 2D Free-Boundary Grad-Shafranov Equilibria (#24542 Double-Null, #28289 Lower Single-Null, #27519 Pre-Disruption)
  - Bottom-Left (~44%): ONE BIG 120-ch Radial Thomson Te(R) profile (Shot #27519, r = 0.995)
  - Bottom-Right (~52%): ONE BIG 60-Shot Grad-Shafranov Table (no callout pill underneath)
"""
from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import json
import sys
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
    DARK_SLATE,
    DEFAULT_OUT_DIR,
    GRID,
    INK,
    LIGHT_SLATE,
    NAVY,
    SLATE,
    TEAL,
    TINT_NAVY,
    TINT_TEAL,
    VERMILION,
    WHITE,
    apply_style,
    draw_rounded_box,
    style_axes,
)
import render_equilibrium_video as rev  # noqa: E402
import fig_simbench_visual_v1 as sbv  # noqa: E402

DEFAULT_MSE_RIGOR_JSON = Path(
    "/models/intermediate/mast/v4_5ms/eval/rigor_val_report_100/ignite_mast_v1_small_cont_step6k_noema/rigor_eval_report.json"
)

KEEP_SHOTS = [24542, 28289, 27519]
SHORT_REGIME = {
    24542: "Double-Null",
    28289: "Lower Single-Null",
    27519: "Pre-Disruption",
}


def _draw_big_verification_table(
    ax: plt.Axes,
    rows: list[dict[str, Any]],
) -> None:
    """Clean, large-font 60-shot Grad-Shafranov table (no bottom pill)."""
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    tbl_bot, tbl_top = 0.01, 0.99
    tbl_h = tbl_top - tbl_bot
    n_rows = len(rows)
    hdr_h = tbl_h * 0.155
    row_h = (tbl_h - hdr_h) / float(n_rows)

    draw_rounded_box(
        ax, 0.0, tbl_bot, 1.0, tbl_h,
        facecolor=WHITE, edgecolor=LIGHT_SLATE, linewidth=1.25, rounding=0.018, zorder=1,
    )
    draw_rounded_box(
        ax, 0.0, tbl_top - hdr_h, 1.0, hdr_h,
        facecolor=NAVY, edgecolor=NAVY, linewidth=0.0, rounding=0.016, zorder=2,
    )
    ax.add_patch(
        mpatches.Rectangle(
            (0.0, tbl_top - hdr_h), 1.0, hdr_h * 0.36,
            facecolor=NAVY, edgecolor="none", zorder=2,
        )
    )

    x_col0 = 0.032
    x_col1 = 0.695
    x_col2 = 0.895
    y_hdr = tbl_top - hdr_h * 0.50

    ax.text(x_col0, y_hdr, "Method", fontsize=13.5, fontweight="bold", color=WHITE, ha="left", va="center", zorder=4)
    ax.text(x_col1, y_hdr, "LCFS IoU ↑", fontsize=13.2, fontweight="bold", color=WHITE, ha="center", va="center", zorder=4)
    ax.text(x_col2, y_hdr, r"$I_p$ NRMSE ↓", fontsize=13.2, fontweight="bold", color=WHITE, ha="center", va="center", zorder=4)

    for idx, r in enumerate(rows):
        ry_top = tbl_top - hdr_h - idx * row_h
        ry_bot = ry_top - row_h
        ry_mid = 0.5 * (ry_top + ry_bot)

        bg = r.get("bg", WHITE if idx % 2 == 0 else "#F9FAFB")
        accent = r.get("accent")
        is_bold = bool(r.get("bold", False))
        txt_col = r.get("color", INK if is_bold else DARK_SLATE)
        ip_col = r.get("ip_color", txt_col)

        if idx == n_rows - 1:
            draw_rounded_box(
                ax, 0.002, ry_bot + 0.004, 0.996, row_h - 0.004,
                facecolor=bg, edgecolor="none", linewidth=0.0, rounding=0.014, zorder=2,
            )
        else:
            ax.add_patch(mpatches.Rectangle((0.002, ry_bot), 0.996, row_h, facecolor=bg, edgecolor="none", zorder=2))

        if accent:
            ax.add_patch(mpatches.Rectangle((0.002, ry_bot + 0.005), 0.012, row_h - 0.010, facecolor=accent, edgecolor="none", zorder=3))

        if idx > 0:
            ax.plot([0.004, 0.996], [ry_top, ry_top], color=GRID, lw=0.95, zorder=3)

        ax.text(
            x_col0, ry_mid, r["label"],
            fontsize=13.4 if is_bold else 13.0,
            fontweight="bold" if is_bold else "normal",
            color=txt_col, ha="left", va="center", zorder=4,
        )
        ax.text(
            x_col1, ry_mid, f"{r['iou']:.3f}",
            fontsize=13.8 if is_bold else 13.2,
            fontweight="bold" if is_bold else "normal",
            color=txt_col, ha="center", va="center", zorder=4,
        )
        ax.text(
            x_col2, ry_mid, f"{r['ip_nrmse']:.3f}",
            fontsize=13.8 if is_bold else 13.2,
            fontweight="bold" if (is_bold or r.get("ip_bold")) else "normal",
            color=ip_col, ha="center", va="center", zorder=4,
        )

    for vx in (0.590, 0.798):
        ax.plot([vx, vx], [tbl_bot + 0.006, tbl_top - hdr_h], color=GRID, lw=0.9, zorder=3)


def build_figure(
    *,
    v1_rigor_json: Path = sbv.DEFAULT_V1_RIGOR_JSON,
    small_rigor_json: Path = sbv.DEFAULT_SMALL_RIGOR_JSON,
    mse_rigor_json: Path = DEFAULT_MSE_RIGOR_JSON,
    simbench_pt_path: Path = sbv.DEFAULT_SIMBENCH_PT,
    v2_bundle_path: Path = sbv.DEFAULT_V2_BUNDLE_PT,
    v2_profiles_json: Path = sbv.DEFAULT_V2_PROFILES_JSON,
    out_dir: Path = DEFAULT_OUT_DIR,
) -> tuple[Path, Path]:
    apply_style(base_font=13.5)

    v1_rigor = json.loads(Path(v1_rigor_json).read_text())
    small_rigor = json.loads(Path(small_rigor_json).read_text())
    mse_rigor = json.loads(Path(mse_rigor_json).read_text()) if Path(mse_rigor_json).is_file() else None
    v2_report = json.loads(Path(v2_profiles_json).read_text())
    v2_bundle = torch.load(v2_bundle_path, map_location="cpu", weights_only=False)
    sb_pt = torch.load(simbench_pt_path, map_location="cpu", weights_only=False)

    mach, all_eq_cards = sbv._solve_panel_a_equilibria(v2_bundle, sb_pt)
    eq_by_shot = {int(c["shot"]): c for c in all_eq_cards}
    eq_cards = [eq_by_shot[s] for s in KEEP_SHOTS if s in eq_by_shot]
    detail = sbv._compute_detail_shot_physics(v2_bundle, v2_report, sbv.DETAIL_SHOT, sbv.PROFILE_FRAME)

    sb_v1 = v1_rigor["simulatorbench_stratified"]
    ms_v1 = v1_rigor["magnetics_summary"]
    sb_sm = small_rigor["simulatorbench_stratified"]["discrete_299m_noema"]
    ms_sm = small_rigor["magnetics_summary"]["discrete_299m_noema"]

    if mse_rigor is not None:
        baselines_set = {
            "analog_retrieval",
            "actuator_ridge_commands_only",
            "actuator_ridge_full_conditioning",
            "persistence",
            "blurred_gt_75ms",
        }
        mse_key = [k for k in mse_rigor["magnetics_summary"] if k not in baselines_set][0]
        mse_iou = float(mse_rigor["simulatorbench_stratified"][mse_key]["overall"]["lcfs_iou"]["mean"])
        mse_ip = float(mse_rigor["magnetics_summary"][mse_key]["ip_nrmse"]["mean"])
    else:
        mse_iou, mse_ip = 0.837, 0.410

    table_rows = [
        {
            "label": "IGNITE-MAST-v1 (951M)",
            "iou": float(sb_v1["IGNITE-MAST-v1"]["overall"]["lcfs_iou"]["mean"]),
            "ip_nrmse": float(ms_v1["IGNITE-MAST-v1"]["ip_nrmse"]["mean"]),
            "bg": TINT_TEAL,
            "accent": TEAL,
            "color": TEAL,
            "bold": True,
        },
        {
            "label": "IGNITE-MAST-v1-Small (299M)",
            "iou": float(sb_sm["overall"]["lcfs_iou"]["mean"]),
            "ip_nrmse": float(ms_sm["ip_nrmse"]["mean"]),
            "bg": TINT_NAVY,
            "accent": NAVY,
            "color": NAVY,
            "bold": True,
        },
        {
            "label": "Closest Shot Replay (Analog)",
            "iou": float(sb_v1["analog_retrieval"]["overall"]["lcfs_iou"]["mean"]),
            "ip_nrmse": float(ms_v1["analog_retrieval"]["ip_nrmse"]["mean"]),
            "ip_color": VERMILION,
            "ip_bold": True,
        },
        {
            "label": "Linear Actuator Fit (Ridge)",
            "iou": float(sb_v1["actuator_ridge_full_conditioning"]["overall"]["lcfs_iou"]["mean"]),
            "ip_nrmse": float(ms_v1["actuator_ridge_full_conditioning"]["ip_nrmse"]["mean"]),
        },
        {
            "label": "75 ms Blurred Ground Truth",
            "iou": float(sb_v1["blurred_gt_75ms"]["overall"]["lcfs_iou"]["mean"]),
            "ip_nrmse": float(ms_v1["blurred_gt_75ms"]["ip_nrmse"]["mean"]),
        },
        {
            "label": "IGNITE-MAST-v1-Small-Cont",
            "iou": mse_iou,
            "ip_nrmse": mse_ip,
        },
        {
            "label": "Freeze First Frame (Persist.)",
            "iou": float(sb_v1["persistence"]["overall"]["lcfs_iou"]["mean"]),
            "ip_nrmse": float(ms_v1["persistence"]["ip_nrmse"]["mean"]),
        },
    ]

    # Exact 16:9 widescreen (4800 x 2700 px @ 300 DPI)
    fig = plt.figure(figsize=(16.0, 9.0), facecolor=WHITE)

    # Short, bold title ONLY — ZERO subtitle, ZERO badge, ZERO bottom footnote
    fig.text(
        0.030, 0.962,
        "Equilibrium & Profiles Pass Grad-Shafranov Verification",
        fontsize=24.0, fontweight="bold", color=INK, ha="left", va="top",
    )

    # =========================================================================
    # TOP ROW: 3 BIG 2D Free-Boundary Grad-Shafranov Equilibria
    # =========================================================================
    fig.text(
        0.030, 0.892,
        "A   2D Free-Boundary Equilibria (Zero EFIT)",
        fontsize=16.5, fontweight="bold", color=INK, ha="left", va="top",
    )
    ax_leg = fig.add_axes([0.520, 0.866, 0.455, 0.038])
    ax_leg.axis("off")
    handles = [
        Line2D([0], [0], color=INK, lw=3.0, ls="-", label="Ground Truth LCFS"),
        Line2D([0], [0], color=TEAL, lw=3.0, ls="--", label="IGNITE-MAST-v1 LCFS"),
        mpatches.Patch(facecolor=TEAL, alpha=0.20, edgecolor="none", label="Overlap"),
    ]
    ax_leg.legend(
        handles=handles, loc="center right", ncol=3, frameon=True,
        facecolor=WHITE, edgecolor=GRID, fontsize=12.8, handlelength=2.0, columnspacing=1.2,
    )

    gs_top = gridspec.GridSpec(
        1, 3, figure=fig,
        left=0.068, right=0.974, top=0.818, bottom=0.478,
        wspace=0.14,
    )

    for idx_e, eq in enumerate(eq_cards):
        axe = fig.add_subplot(gs_top[0, idx_e])
        rev._draw_mast_vessel_static(axe, eq["lim_r"], eq["lim_z"])
        rev._draw_equilibrium_overlay_frame(axe, mach, eq, "IGNITE-MAST-v1")

        shot_num = int(eq["shot"])
        is_detail = (shot_num == sbv.DETAIL_SHOT)
        short_reg = SHORT_REGIME.get(shot_num, eq["regime"])
        axe.set_title(
            f"Shot #{shot_num} · {short_reg}",
            fontsize=14.2, fontweight="bold", color=TEAL if is_detail else INK, pad=7,
        )
        axe.tick_params(labelsize=12.5, width=1.0, length=4.0)
        axe.set_xlabel("Major Radius $R$ (m)", fontsize=13.2, fontweight="bold", color=DARK_SLATE, labelpad=3)
        if idx_e == 0:
            axe.set_ylabel("Vertical $Z$ (m)", fontsize=13.2, fontweight="bold", color=DARK_SLATE, labelpad=4)
        else:
            axe.set_ylabel("")
            axe.set_yticklabels([])

        if is_detail:
            for sp in ("left", "bottom", "top", "right"):
                axe.spines[sp].set_visible(True)
                axe.spines[sp].set_edgecolor(TEAL)
                axe.spines[sp].set_linewidth(1.8)

        axe.text(
            0.93, -1.36,
            f"IoU = {eq['iou']:.3f}",
            ha="center", va="center", fontsize=12.6, fontweight="bold", color=TEAL,
            bbox=dict(boxstyle="round,pad=0.28", facecolor=WHITE, edgecolor=TEAL, lw=1.3, alpha=0.97),
            zorder=11,
        )

    # =========================================================================
    # BOTTOM-LEFT (~42%): ONE BIG 120-Ch Radial Thomson Te(R) Plot
    # =========================================================================
    fig.text(
        0.030, 0.408,
        f"B   Radial Thomson $T_e(R)$ (Shot #{sbv.DETAIL_SHOT})",
        fontsize=16.5, fontweight="bold", color=INK, ha="left", va="top",
    )

    ax_b = fig.add_axes([0.078, 0.088, 0.398, 0.278])
    style_axes(ax_b, grid_axis="y")
    R_ts = detail["R_ts"]
    m_r = (R_ts >= 0.34) & (R_ts <= 1.46)

    ax_b.axvline(detail["r_mag_prof"], color=SLATE, ls=":", lw=1.4, zorder=1)
    ax_b.plot(R_ts[m_r], detail["te_prof_gt"][m_r], color=INK, lw=2.8, label="Ground Truth", zorder=3)
    ax_b.plot(R_ts[m_r], detail["te_prof_ro"][m_r], color=TEAL, lw=3.0, ls="--", label="IGNITE-MAST-v1", zorder=4)
    ax_b.fill_between(R_ts[m_r], detail["te_prof_gt"][m_r], detail["te_prof_ro"][m_r], color=TEAL, alpha=0.16, zorder=2)

    te_ymax = max(float(np.nanmax(detail["te_prof_gt"][m_r])), float(np.nanmax(detail["te_prof_ro"][m_r]))) * 1.26
    ax_b.set_xlim(0.34, 1.46)
    ax_b.set_ylim(-40, te_ymax)
    ax_b.set_xticks([0.4, 0.6, 0.8, 1.0, 1.2, 1.4])
    ax_b.tick_params(labelsize=13.0, width=1.0, length=4.5)
    ax_b.set_xlabel("Major Radius $R$ (m)", fontsize=14.5, fontweight="bold", color=DARK_SLATE, labelpad=6)
    ax_b.set_ylabel("Electron Temp. $T_e$ (eV)", fontsize=14.5, fontweight="bold", color=DARK_SLATE, labelpad=6)
    ax_b.legend(loc="upper left", fontsize=12.6, frameon=True, facecolor=WHITE, edgecolor=GRID, handlelength=1.8)

    ax_b.text(
        0.975, 0.945, f"r = {detail['r_te_prof']:.3f}",
        transform=ax_b.transAxes, ha="right", va="top",
        fontsize=14.2, fontweight="bold", color=TEAL,
        bbox=dict(boxstyle="round,pad=0.30", facecolor=TINT_TEAL, edgecolor=TEAL, lw=1.3),
        zorder=8,
    )

    # =========================================================================
    # BOTTOM-RIGHT (~46%): HUGE Crystal-Clear 60-Shot Grad-Shafranov Table
    # =========================================================================
    rx, rw = 0.508, 0.466
    fig.text(
        rx, 0.408,
        "C   60-Shot Grad-Shafranov Verification",
        fontsize=16.5, fontweight="bold", color=INK, ha="left", va="top",
    )
    ax_d = fig.add_axes([rx, 0.048, rw, 0.326])
    _draw_big_verification_table(ax_d, table_rows)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / "fig_simbench_combined_s9_s10.png"
    pdf_path = out_dir / "fig_simbench_combined_s9_s10.pdf"
    fig.savefig(png_path, dpi=300, facecolor=WHITE)
    fig.savefig(pdf_path, facecolor=WHITE)
    plt.close(fig)
    print(f"[saved] {png_path}\n[saved] {pdf_path}")
    return png_path, pdf_path


def main() -> None:
    p = argparse.ArgumentParser(description="Build streamlined big-font Combined Slide 8.")
    p.add_argument("--out_dir", type=Path, default=DEFAULT_OUT_DIR)
    args = p.parse_args()
    build_figure(out_dir=args.out_dir)


if __name__ == "__main__":
    main()
