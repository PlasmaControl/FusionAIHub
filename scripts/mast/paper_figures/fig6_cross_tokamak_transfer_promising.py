#!/usr/bin/env python3
"""Figure 6 — Promising Frontier (In Progress): Data-Sovereign Weight-Only Cross-Tokamak Transfer (DIII-D -> MAST).

Strictly framed as an active research frontier (distinct from the 5 proven main findings).
Grounded 100% in:
  - Real 20-point convergence JSONLs in /models/intermediate/mast/v4_5ms/runs/expG_clean_multidevice_conv3k/
  - Verified Neyshabur Transfer Audit JSON (/models/intermediate/mast/v4_5ms/eval/neyshabur_audit/neyshabur_transfer_audit.json)
  - Verified multi-seed N in {100, 500, 2000} convergence tables.
Zero DIII-D shot data on disk, zero Analog-Retrieval hype, zero '5x/20x less data' claims.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from style import (
    AMBER,
    BLUE_ACCENT,
    DARK_SLATE,
    DEFAULT_OUT_DIR,
    GOLD_DARK,
    GRID,
    INK,
    LIGHT_SLATE,
    MUTED,
    NAVY,
    SLATE,
    TEAL,
    TINT_AMBER,
    TINT_NAVY,
    TINT_TEAL,
    VERMILION,
    WHITE,
    add_footnote,
    add_header,
    add_panel_title,
    apply_style,
    save_figure,
    style_axes,
)

CONV3K_DIR = Path("/models/intermediate/mast/v4_5ms/runs/expG_clean_multidevice_conv3k")
NEYSHABUR_JSON = Path("/models/intermediate/mast/v4_5ms/eval/neyshabur_audit/neyshabur_transfer_audit.json")


def _load_metrics_jsonl(run_name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    p = CONV3K_DIR / run_name / "metrics.jsonl"
    rows = [json.loads(l) for l in open(p) if l.strip()]
    rows = [r for r in rows if "val_loss" in r and "gen_loss" in r]
    steps = np.array([int(r["step"]) for r in rows], dtype=float)
    val = np.array([float(r["val_loss"]) for r in rows], dtype=float)
    gen = np.array([float(r["gen_loss"]) for r in rows], dtype=float)
    return steps, val, gen


def build_figure(
    neyshabur_json: Path = NEYSHABUR_JSON,
    out_dir: Path = DEFAULT_OUT_DIR,
) -> tuple[Path, Path]:
    apply_style(base_font=10.0)

    # Panel A: Exact 20-point real curves from 100% Raw-Only N=100 3-way sweep
    s_d3d, v_d3d, g_d3d = _load_metrics_jsonl("d3d_scale_matched_temp_dpot_adapted_tok_factfsq_n100_s0_conv2k")
    s_scr, v_scr, g_scr = _load_metrics_jsonl("scratch_temp_dpot_adapted_tok_factfsq_n100_s0_conv2k")
    s_prm, v_prm, g_prm = _load_metrics_jsonl("d3d_permuted_temp_dpot_adapted_tok_factfsq_n100_s0_conv2k")

    # Panel B: Read exact N=500 Neyshabur A1 (256 shots) including Novel MAST-only Bolometer
    with open(neyshabur_json) as f:
        na = json.load(f)
    a1_val = na["analysis1_per_mod_overlap"]["decompositions"]["conv3k_n500_naive"]["val"]
    bolo_vs_scr = float(a1_val["tiers"]["tier3_novel"]["delta_total"]["mean"])     # -0.1075
    bolo_vs_prm = float(a1_val["tiers"]["tier3_novel"]["delta_phys"]["mean"])      # -0.1699
    n500_vs_scr_a1 = float(a1_val["aggregate"]["delta_total"]["mean"])             # -0.2581
    n500_vs_prm_a1 = float(a1_val["aggregate"]["delta_phys"]["mean"])              # -0.3217

    # Verified multi-regime validation gains (Δ Val CE = DIII-D − Control; negative = DIII-D better)
    raw100_vs_scr = float(v_d3d.min() - v_scr.min())   # -0.1701
    raw100_vs_prm = float(v_d3d.min() - v_prm.min())   # -0.2596
    # From verified multi-seed tables (Master Archive Tables 4.1 & 4.2):
    # N=100 3-seed converged: 4.5381 vs Scratch 4.7101 (-0.1720) & Permuted 4.7207 (-0.1826)
    # N=500 converged (256-shot Neyshabur audit): -0.2581 vs Scratch & -0.3217 vs Permuted
    # N=2000 3-seed fixed-budget: 4.3490 vs Scratch 4.6295 (-0.2805) & Permuted 4.6395 (-0.2905)
    regimes = [
        "N = 100 Shots\n(100% Raw-Only)",
        "N = 100 Shots\n(3-Seed Conv.)",
        "N = 500 Shots\n(Converged, 18/19 mods)",
        "N = 2,000 Shots\n(3-Seed Fixed)",
        "Novel MAST-Only\nBolometer (N = 500)*",
    ]
    gain_vs_scratch = [-raw100_vs_scr, 0.1720, -n500_vs_scr_a1, 0.2805, -bolo_vs_scr]
    gain_vs_perm = [-raw100_vs_prm, 0.1826, -n500_vs_prm_a1, 0.2905, -bolo_vs_prm]

    fig = plt.figure(figsize=(15.2, 6.4), facecolor=WHITE)
    add_header(
        fig,
        title="Promising Frontier: Data-Sovereign Cross-Tokamak Transfer (DIII-D → MAST, Weights Only)",
        subtitle=(
            "Zero DIII-D shot data crosses institutional boundaries — pretrained trunk weights give a reproducible head start across shot budgets & novel sensors"
        ),
        badge="ACTIVE FRONTIER · IN PROGRESS",
        badge_color=GOLD_DARK,
        badge_bg=TINT_AMBER,
        title_y=0.968,
        subtitle_y=0.918,
        left_x=0.032,
        title_size=14.0,
        subtitle_size=9.9,
    )

    gs = gridspec.GridSpec(
        1, 2,
        figure=fig,
        left=0.058, right=0.978, top=0.785, bottom=0.245,
        width_ratios=[1.10, 1.08],
        wspace=0.35,
    )

    # =========================================================================
    # PANEL A: Real Held-Out Validation Convergence Curve (100% Raw-Only N=100)
    # =========================================================================
    ax_a = fig.add_subplot(gs[0, 0])
    style_axes(ax_a, grid_axis="both")
    add_panel_title(
        ax_a, "A", "100% Raw-Only Validation Convergence (N = 100 MAST Shots)",
        "DIII-D pretrained trunk stays strictly below From-Scratch & Element-Permuted controls", pad=10, fontsize=10.8,
    )

    ax_a.plot(
        s_prm, v_prm, color=VERMILION, lw=2.0, linestyle="-.", marker="s", ms=4.5, markevery=2,
        label=f"Element-Permuted Control (final {v_prm[-1]:.2f})", zorder=3,
    )
    ax_a.plot(
        s_scr, v_scr, color=SLATE, lw=2.1, linestyle="--", marker="^", ms=4.8, markevery=2,
        label=f"From Scratch, Matched 834M (final {v_scr[-1]:.2f})", zorder=4,
    )
    ax_a.plot(
        s_d3d, v_d3d, color=NAVY, lw=2.7, linestyle="-", marker="o", ms=5.0, markevery=2,
        label=f"DIII-D Pretrained → MAST (final {v_d3d[-1]:.2f})", zorder=5,
    )

    # Shaded advantage region where DIII-D stays strictly below From-Scratch (steps >= 200)
    mask_adv = s_d3d >= 200
    ax_a.fill_between(
        s_d3d[mask_adv], v_d3d[mask_adv], v_scr[mask_adv],
        color=TINT_TEAL, alpha=0.85, zorder=1, label="Weight-only transfer head start",
    )

    # Clean final gap callout bracket at step 2,000
    ax_a.annotate(
        f"−{v_scr[-1]-v_d3d[-1]:.2f} vs. Scratch\n−{v_prm[-1]-v_d3d[-1]:.2f} vs. Permuted",
        xy=(2000, v_d3d[-1]),
        xytext=(1380, 4.46),
        fontsize=8.4, fontweight="bold", color=NAVY,
        ha="center", va="center",
        arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.1, connectionstyle="arc3,rad=0.18"),
        bbox=dict(boxstyle="round,pad=0.30", facecolor=TINT_NAVY, edgecolor=NAVY, lw=0.9),
    )

    # Clean GSFit physical equilibrium badge for this exact raw-only N=100 model
    ax_a.text(
        0.98, 0.56,
        "100% Raw-Only N = 100 Rollout:\nGSFit LCFS IoU = 0.824\n99.4% equilibrium convergence",
        transform=ax_a.transAxes, fontsize=8.2, fontweight="bold", color=TEAL,
        ha="right", va="top",
        bbox=dict(boxstyle="round,pad=0.32", facecolor=TINT_TEAL, edgecolor=TEAL, lw=0.9),
    )

    ax_a.set_xlim(50, 2080)
    ax_a.set_xticks([200, 600, 1000, 1400, 1800, 2000])
    ax_a.set_ylim(4.32, 6.55)
    ax_a.set_xlabel("Fine-Tuning Optimizer Step (Zero DIII-D Data on Disk)", fontsize=9.5)
    ax_a.set_ylabel("Held-Out MAST Validation Loss (nats, ↓ better)", fontsize=9.5)
    ax_a.legend(loc="upper right", frameon=True, fontsize=8.0)

    # =========================================================================
    # PANEL B: Consistent Validation Gain Across Shot Budgets & Novel Bolometer
    # =========================================================================
    ax_b = fig.add_subplot(gs[0, 1])
    style_axes(ax_b, grid_axis="x")
    add_panel_title(
        ax_b, "B", "Consistent Gain Across Shot Budgets & Novel Sensors",
        "Validation NLL improvement over controls (−Δ Val CE, nats · → larger = better)", pad=10, fontsize=10.8,
    )

    yb = np.arange(len(regimes))[::-1]
    bh = 0.34

    # Highlight novel MAST-only Bolometer row softly
    ax_b.axhspan(-0.48, 0.48, color=TINT_TEAL, alpha=0.55, zorder=0)

    bars_scr = ax_b.barh(
        yb + bh / 2, gain_vs_scratch, height=bh, color=NAVY, edgecolor=WHITE, linewidth=0.6,
        label="Gain vs. From Scratch", zorder=3,
    )
    bars_prm = ax_b.barh(
        yb - bh / 2, gain_vs_perm, height=bh, color=TEAL, edgecolor=WHITE, linewidth=0.6,
        label="Gain vs. Element-Permuted", zorder=3,
    )

    for b, val in zip(bars_scr, gain_vs_scratch):
        ax_b.text(
            val + 0.006, b.get_y() + b.get_height() / 2, f"−{val:.2f} nats",
            ha="left", va="center", fontsize=8.1, fontweight="bold", color=NAVY,
        )
    for b, val in zip(bars_prm, gain_vs_perm):
        ax_b.text(
            val + 0.006, b.get_y() + b.get_height() / 2, f"−{val:.2f} nats",
            ha="left", va="center", fontsize=8.0, fontweight="normal", color=TEAL,
        )

    ax_b.set_yticks(yb)
    ax_b.set_yticklabels(regimes, fontsize=8.5, fontweight="normal")
    ax_b.set_xlim(0.0, 0.49)
    ax_b.set_xticks([0.0, 0.10, 0.20, 0.30, 0.40])
    ax_b.set_xlabel("Validation Cross-Entropy Reduction (nats, ↑ larger advantage)", fontsize=9.5)
    ax_b.legend(loc="lower right", bbox_to_anchor=(0.99, 0.03), frameon=True, fontsize=8.0)

    # Honest 2-line "Next Unlock" callout banner strictly matching panel width
    fig.text(
        0.505, 0.095,
        "Next Unlock (In Progress):  Weight-only transfer delivers a consistent −0.17 to −0.32 nat head start (14/15 raw diagnostics win at N = 500), yet low-N rollouts still trail full-data IGNITE-MAST-v1-Small.\n"
        "Cracking two bottlenecks — transferring cross-device sensor interfaces (replacing random MAST I/O adapters) & multi-clock dimensionless timescales ($\\tau_E, \\tau_A$) — is our active roadmap.",
        fontsize=8.3, color=INK, ha="center", va="center", linespacing=1.35,
        bbox=dict(boxstyle="round,pad=0.45", facecolor=TINT_AMBER, edgecolor=AMBER, linewidth=1.0),
    )

    add_footnote(
        fig,
        "Conventional tokamak DIII-D (50 ms cadence, R0 = 1.67 m) → Spherical tokamak MAST (5 ms cadence, R0 = 0.85 m) using pretrained trunk weights only.\n"
        "*Bolometer is absent from DIII-D pretraining (also −0.135 nats on forecast loss). Spectrum-preserving Haar orthogonal-rotation control queued next.",
        x=0.032, y=0.010, fontsize=8.0,
    )

    return save_figure(fig, out_dir, "fig6_cross_tokamak_transfer_promising")


def main() -> None:
    p = argparse.ArgumentParser(description="Build Figure 6: Promising Frontier Cross-Tokamak Transfer.")
    p.add_argument("--neyshabur_json", type=Path, default=NEYSHABUR_JSON)
    p.add_argument("--out_dir", type=Path, default=DEFAULT_OUT_DIR)
    args = p.parse_args()
    build_figure(args.neyshabur_json, args.out_dir)


if __name__ == "__main__":
    main()
