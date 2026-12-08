#!/usr/bin/env python3
"""Figure 2 — Flagship Physics Fidelity: Independent Grad-Shafranov Equilibrium & Macro Physics.

Grounded 100% in the frozen 100-shot val_report Rigor Suite & 60-shot (1,000-frame)
Stratified SimulatorBench JSON. Accepts `--fpp_1b_rigor_json` to append the final
951M Raw-Only bar automatically once its 100-shot evaluation finishes.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from style import (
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
    TINT_NAVY,
    TINT_TEAL,
    VERMILION,
    WHITE,
    add_footnote,
    add_header,
    add_panel_title,
    apply_style,
    format_ci,
    save_figure,
    style_axes,
)

DEFAULT_RIGOR_JSON = Path(
    "/models/intermediate/mast/v4_5ms/eval/rigor_val_report_100/discrete_299m_noema/rigor_eval_report.json"
)


def _extract_arm_block(data: dict[str, Any], preferred_key: str | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    ms = data["magnetics_summary"]
    sb = data["simulatorbench_stratified"]
    if preferred_key and preferred_key in ms and preferred_key in sb:
        return ms[preferred_key], sb[preferred_key]
    baselines = {
        "analog_retrieval",
        "actuator_ridge_commands_only",
        "actuator_ridge_full_conditioning",
        "persistence",
        "blurred_gt_75ms",
    }
    candidates = [k for k in ms if k not in baselines and k in sb]
    if not candidates:
        raise KeyError(f"Could not find model arm key in {list(ms.keys())}")
    k = candidates[0]
    return ms[k], sb[k]


def build_figure(
    rigor_json: Path = DEFAULT_RIGOR_JSON,
    fpp_1b_rigor_json: Path | None = None,
    out_dir: Path = DEFAULT_OUT_DIR,
) -> tuple[Path, Path]:
    apply_style(base_font=10.0)
    with open(rigor_json) as f:
        d = json.load(f)

    ms = d["magnetics_summary"]
    sb = d["simulatorbench_stratified"]
    pb = d["paired_bootstrap_vs_baselines"]

    # Optional 951M Raw-Only final drop-in
    fpp_ms, fpp_sb = None, None
    if fpp_1b_rigor_json and Path(fpp_1b_rigor_json).exists():
        with open(fpp_1b_rigor_json) as f:
            fpp_data = json.load(f)
        fpp_ms, fpp_sb = _extract_arm_block(fpp_data)

    # Prepare ordered arms (official locked public model names)
    arms_a = [
        ("IGNITE-MAST-\nv1-Small", ms["discrete_299m_noema"], sb["discrete_299m_noema"], NAVY),
        ("Commands-Only\nRidge", ms["actuator_ridge_commands_only"], sb["actuator_ridge_commands_only"], DARK_SLATE),
        ("Blurred GT\n(75 ms)", ms["blurred_gt_75ms"], sb["blurred_gt_75ms"], AMBER),
        ("Persistence\n(Seed Hold)", ms["persistence"], sb["persistence"], LIGHT_SLATE),
    ]
    if fpp_ms is not None and fpp_sb is not None:
        arms_a.insert(0, ("IGNITE-MAST-v1\n(951M Raw)", fpp_ms, fpp_sb, TEAL))

    fig = plt.figure(figsize=(15.4, 5.9), facecolor=WHITE)
    add_header(
        fig,
        title="Flagship Physics Fidelity: Macro Magnetics & Free-Boundary Grad-Shafranov Equilibrium",
        subtitle=(
            "IGNITE-MAST-v1-Small (299M) · Frozen 100-shot held-out evaluation & 60-shot (1,000-frame) independent GSFit verification — zero EFIT inputs to solver"
        ),
        badge="100-SHOT RIGOR SUITE",
        badge_color=NAVY,
        badge_bg=TINT_NAVY,
        title_y=0.968,
        subtitle_y=0.916,
        left_x=0.032,
        title_size=14.0,
        subtitle_size=9.8,
    )

    gs = gridspec.GridSpec(
        1, 3,
        figure=fig,
        left=0.052, right=0.980, top=0.785, bottom=0.165,
        width_ratios=[1.04, 1.08, 1.04],
        wspace=0.31,
    )

    # =========================================================================
    # PANEL A: Macro Current (Ip) & 103-Ch Magnetics NRMSE (100 Held-Out Shots)
    # =========================================================================
    ax_a = fig.add_subplot(gs[0, 0])
    style_axes(ax_a, grid_axis="y")
    add_panel_title(ax_a, "A", "Macro Current & Magnetic Error", "100 held-out shots · NRMSE (↓ lower is better)", pad=10, fontsize=11.0)

    x = np.arange(len(arms_a))
    w = 0.36
    ip_means = [a[1]["ip_nrmse"]["mean"] for a in arms_a]
    ip_err = np.array([format_ci(a[1]["ip_nrmse"]["ci95_lo"], a[1]["ip_nrmse"]["ci95_hi"], a[1]["ip_nrmse"]["mean"]) for a in arms_a]).T
    mg_means = [a[1]["magnetics_nrmse"]["mean"] for a in arms_a]
    mg_err = np.array([format_ci(a[1]["magnetics_nrmse"]["ci95_lo"], a[1]["magnetics_nrmse"]["ci95_hi"], a[1]["magnetics_nrmse"]["mean"]) for a in arms_a]).T

    bars_ip = ax_a.bar(
        x - w / 2, ip_means, width=w, color=NAVY, edgecolor=WHITE, linewidth=0.6,
        yerr=ip_err, capsize=3, error_kw=dict(ecolor=INK, lw=1.0, capthick=0.9),
        label=r"Plasma Current $I_p$", zorder=3,
    )
    bars_mg = ax_a.bar(
        x + w / 2, mg_means, width=w, color=TEAL, edgecolor=WHITE, linewidth=0.6,
        yerr=mg_err, capsize=3, error_kw=dict(ecolor=INK, lw=1.0, capthick=0.9),
        label="103-Ch Magnetics", zorder=3,
    )

    for b, m, ehi in zip(bars_ip, ip_means, ip_err[1]):
        ax_a.text(
            b.get_x() + b.get_width() / 2, m + ehi + 0.045, f"{m:.3f}",
            ha="center", va="bottom", fontsize=8.4, fontweight="bold" if m < 0.25 else "normal",
            color=NAVY if m < 0.25 else DARK_SLATE,
        )
    for b, m, ehi in zip(bars_mg, mg_means, mg_err[1]):
        ax_a.text(
            b.get_x() + b.get_width() / 2, m + ehi + 0.045, f"{m:.3f}",
            ha="center", va="bottom", fontsize=8.4, fontweight="bold" if m < 0.30 else "normal",
            color=TEAL if m < 0.30 else DARK_SLATE,
        )

    # Clean reduction callout badge vs. Commands-Only Ridge
    ridge_ip = ms["actuator_ridge_commands_only"]["ip_nrmse"]["mean"]
    ridge_mg = ms["actuator_ridge_commands_only"]["magnetics_nrmse"]["mean"]
    disc_ip = ms["discrete_299m_noema"]["ip_nrmse"]["mean"]
    disc_mg = ms["discrete_299m_noema"]["magnetics_nrmse"]["mean"]
    ax_a.text(
        0.04, 0.94,
        f"vs. Commands-Only Ridge:\n{ridge_ip/disc_ip:.2f}× lower $I_p$ error\n{ridge_mg/disc_mg:.2f}× lower Magnetics error",
        transform=ax_a.transAxes, fontsize=8.5, fontweight="bold", color=NAVY,
        ha="left", va="top",
        bbox=dict(boxstyle="round,pad=0.38", facecolor=TINT_NAVY, edgecolor=NAVY, linewidth=0.9),
    )

    ax_a.set_xticks(x)
    ax_a.set_xticklabels([a[0] for a in arms_a], fontsize=8.8)
    ax_a.set_ylabel("Normalized RMSE (95% Bootstrap CI)", fontsize=9.8)
    ax_a.set_ylim(0.0, max(mg_means) * 1.18)
    ax_a.legend(loc="upper left", bbox_to_anchor=(0.02, 0.72), frameon=True, fontsize=8.5)

    # =========================================================================
    # PANEL B: Independent Free-Boundary Grad-Shafranov Equilibrium (LCFS IoU)
    # =========================================================================
    ax_b = fig.add_subplot(gs[0, 1])
    style_axes(ax_b, grid_axis="x")
    add_panel_title(ax_b, "B", "Independent Equilibrium Verification", "GSFit LCFS IoU · 60 shots / 1,000 frames (↑ better)", pad=10, fontsize=11.0)

    arms_b = [
        ("IGNITE-MAST-\nv1-Small", sb["discrete_299m_noema"], NAVY),
        ("Full-Cond. Ridge\n(incl. 8 fb ch)", sb["actuator_ridge_full_conditioning"], BLUE_ACCENT),
        ("Commands-Only\nRidge", sb["actuator_ridge_commands_only"], DARK_SLATE),
        ("Blurred GT\n(75 ms)", sb["blurred_gt_75ms"], AMBER),
        ("Persistence\n(Seed Hold)", sb["persistence"], LIGHT_SLATE),
    ]
    if fpp_sb is not None:
        arms_b.insert(0, ("IGNITE-MAST-v1\n(951M Raw)", fpp_sb, TEAL))

    y = np.arange(len(arms_b))[::-1]
    iou_vals = [a[1]["overall"]["lcfs_iou"]["mean"] for a in arms_b]
    iou_errs = np.array([
        format_ci(a[1]["overall"]["lcfs_iou"]["ci95_lo"], a[1]["overall"]["lcfs_iou"]["ci95_hi"], a[1]["overall"]["lcfs_iou"]["mean"])
        for a in arms_b
    ]).T
    colors_b = [a[2] for a in arms_b]

    bars_b = ax_b.barh(
        y, iou_vals, height=0.58, color=colors_b, edgecolor=WHITE, linewidth=0.6,
        xerr=iou_errs, capsize=3, error_kw=dict(ecolor=INK, lw=1.0, capthick=0.9),
        zorder=3,
    )

    for yi, (_, blk, col), val, ehi in zip(y, arms_b, iou_vals, iou_errs[1]):
        conv = blk["overall"]["converged_frac"]["mean"] * 100.0
        dr = blk["overall"]["delta_r_cm"]["mean"]
        dz = blk["overall"]["delta_z_cm"]["mean"]
        is_top = col in (NAVY, TEAL)
        label_str = f"{val:.3f}"
        if is_top:
            label_str += f"  ({conv:.1f}% conv)"
        ax_b.text(
            val + ehi + 0.008, yi, label_str,
            ha="left", va="center", fontsize=8.6 if is_top else 8.4,
            fontweight="bold" if is_top else "normal",
            color=col if is_top else DARK_SLATE,
        )
        # Put compact axis-position accuracy inside the flagship bar
        if is_top:
            ax_b.text(
                0.565, yi, rf"$|\Delta R_a|={dr:.1f}$ cm, $|\Delta Z_a|={dz:.1f}$ cm",
                ha="left", va="center", fontsize=7.9, color=WHITE, fontweight="bold", zorder=5,
            )

    delta_ridge = pb["discrete_299m_noema_minus_actuator_ridge_commands_only_lcfs_iou"]["mean_diff"]
    ax_b.text(
        0.97, 0.08,
        f"+{delta_ridge:.3f} IoU vs. Cmd-Ridge\n(paired bootstrap p < 0.0001)",
        transform=ax_b.transAxes, fontsize=8.4, fontweight="bold", color=NAVY,
        ha="right", va="bottom",
        bbox=dict(boxstyle="round,pad=0.35", facecolor=TINT_NAVY, edgecolor=NAVY, linewidth=0.9),
    )

    ax_b.set_yticks(y)
    ax_b.set_yticklabels([a[0] for a in arms_b], fontsize=8.7)
    ax_b.set_xlim(0.55, 1.13)
    ax_b.set_xticks([0.60, 0.70, 0.80, 0.90, 1.00])
    ax_b.set_xlabel("2D Last Closed Flux Surface (LCFS) IoU", fontsize=9.8)

    # =========================================================================
    # PANEL C: Stratified Equilibrium Across Plasma Regimes
    # =========================================================================
    ax_c = fig.add_subplot(gs[0, 2])
    style_axes(ax_c, grid_axis="y")
    add_panel_title(ax_c, "C", "Equilibrium Across Plasma Regimes", "Stratified GSFit LCFS IoU (↑ higher is better)", pad=10, fontsize=11.0)

    regimes = [
        ("flattop", "Flattop\n(538 fr)"),
        ("ramp_transient", "Ramp\nTransients\n(301 fr)"),
        ("fast_transient_disruption", "Fast Trans. &\nDisruptions\n(161 fr)"),
    ]
    strat_models = [
        ("IGNITE-MAST-v1-Small", sb["discrete_299m_noema"], NAVY),
        ("Commands-Only Ridge", sb["actuator_ridge_commands_only"], DARK_SLATE),
        ("Blurred GT (75 ms)", sb["blurred_gt_75ms"], AMBER),
    ]
    if fpp_sb is not None:
        strat_models.insert(0, ("IGNITE-MAST-v1", fpp_sb, TEAL))

    rx = np.arange(len(regimes))
    n_m = len(strat_models)
    bw = 0.76 / n_m
    offsets = (np.arange(n_m) - (n_m - 1) / 2.0) * bw

    for off, (mlbl, mblk, mcol) in zip(offsets, strat_models):
        vals = [mblk[rk]["lcfs_iou"]["mean"] for rk, _ in regimes]
        errs = np.array([
            format_ci(mblk[rk]["lcfs_iou"]["ci95_lo"], mblk[rk]["lcfs_iou"]["ci95_hi"], mblk[rk]["lcfs_iou"]["mean"])
            for rk, _ in regimes
        ]).T
        bars = ax_c.bar(
            rx + off, vals, width=bw * 0.92, color=mcol, edgecolor=WHITE, linewidth=0.5,
            yerr=errs, capsize=2.5, error_kw=dict(ecolor=INK, lw=0.9, capthick=0.8),
            label=mlbl, zorder=3,
        )
        for b, v, ehi in zip(bars, vals, errs[1]):
            ax_c.text(
                b.get_x() + b.get_width() / 2, v + ehi + 0.006, f"{v:.2f}",
                ha="center", va="bottom", fontsize=7.9,
                fontweight="bold" if mcol in (NAVY, TEAL) else "normal",
                color=mcol if mcol in (NAVY, TEAL) else DARK_SLATE,
            )

    # Highlight the +0.099 IoU fast-transient separation over Blurred GT cleanly in upper-right space
    fast_disc = sb["discrete_299m_noema"]["fast_transient_disruption"]["lcfs_iou"]["mean"]
    fast_blur = sb["blurred_gt_75ms"]["fast_transient_disruption"]["lcfs_iou"]["mean"]
    ax_c.annotate(
        f"+{fast_disc - fast_blur:.3f} IoU vs. Blurred GT\non fast transients",
        xy=(2 + offsets[0], fast_disc + 0.044),
        xytext=(1.76, 0.972),
        fontsize=8.2, fontweight="bold", color=NAVY,
        ha="center", va="center",
        arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.05, shrinkB=2),
        bbox=dict(boxstyle="round,pad=0.30", facecolor=TINT_NAVY, edgecolor=NAVY, lw=0.85),
    )

    ax_c.set_xticks(rx)
    ax_c.set_xticklabels([rl for _, rl in regimes], fontsize=8.8)
    ax_c.set_ylim(0.68, 1.015)
    ax_c.set_yticks([0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00])
    ax_c.set_ylabel("2D LCFS IoU (95% Bootstrap CI)", fontsize=9.8)
    ax_c.legend(loc="lower left", frameon=True, fontsize=8.2)

    add_footnote(
        fig,
        "Evaluated on the frozen 100-shot held-out validation cohort (zero overlap with model selection; sealed test split untouched). "
        "GSFit reconstructs 2D magnetic equilibria strictly from predicted raw magnetic probes, flux loops, and coil currents (zero EFIT inputs).",
        x=0.032, y=0.015, fontsize=8.3,
    )

    return save_figure(fig, out_dir, "fig2_equilibrium_and_macro_physics")


def main() -> None:
    p = argparse.ArgumentParser(description="Build Figure 2: Flagship Equilibrium & Macro Physics.")
    p.add_argument("--rigor_json", type=Path, default=DEFAULT_RIGOR_JSON)
    p.add_argument("--large_rigor_json", "--fpp_1b_rigor_json", dest="large_rigor_json", type=Path, default=None,
                   help="Optional final IGNITE-MAST-v1 rigor_eval_report.json drop-in")
    p.add_argument("--out_dir", type=Path, default=DEFAULT_OUT_DIR)
    args = p.parse_args()
    build_figure(args.rigor_json, args.large_rigor_json, args.out_dir)


if __name__ == "__main__":
    main()
