#!/usr/bin/env python3
"""Figure 7 — Future Development Roadmap: Toward a Full Multi-Physics Tokamak Digital Twin Benchmark.

Clean vector architectural diagram contrasting:
  - Stage 1: IGNITE Multimodal World Model Core (v4 Raw-Only -> v5 Multi-Machine)
  - Stage 2: SimulatorBench Tier 1 — Open-Source Physics Verification Gates (Live Today)
  - Stage 3: SimulatorBench Tier 2 — PPPL High-Fidelity Verification & Closed-Loop Control (Roadmap)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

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
    TINT_SLATE,
    TINT_TEAL,
    VERMILION,
    WHITE,
    add_footnote,
    add_header,
    apply_style,
    draw_rounded_box,
    save_figure,
)


def _draw_card(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str,
    accent: str,
    bg: str,
    tag: str | None = None,
    tag_bg: str | None = None,
) -> None:
    draw_rounded_box(ax, x, y, w, h, facecolor=bg, edgecolor=accent, linewidth=1.15, rounding=0.012, zorder=3)
    # Left accent bar
    draw_rounded_box(ax, x, y, 0.007, h, facecolor=accent, edgecolor=accent, linewidth=0.0, rounding=0.003, zorder=4)
    ax.text(
        x + 0.015, y + h - 0.018, title,
        fontsize=9.2, fontweight="bold", color=INK, ha="left", va="top", zorder=5,
    )
    ax.text(
        x + 0.015, y + h - 0.048, body,
        fontsize=8.2, color=DARK_SLATE, ha="left", va="top", linespacing=1.30, zorder=5,
    )
    if tag:
        ax.text(
            x + w - 0.012, y + h - 0.016, f" {tag} ",
            fontsize=7.3, fontweight="bold", color=accent,
            ha="right", va="top", zorder=6,
            bbox=dict(boxstyle="round,pad=0.18", facecolor=tag_bg or WHITE, edgecolor=accent, lw=0.75),
        )


def _draw_arrow(ax: plt.Axes, x0: float, y0: float, x1: float, y1: float, color: str = NAVY) -> None:
    ax.annotate(
        "",
        xy=(x1, y1), xytext=(x0, y0),
        arrowprops=dict(
            arrowstyle="-|>,head_length=0.65,head_width=0.38",
            color=color, lw=2.2, shrinkA=0, shrinkB=0,
        ),
        zorder=6,
    )


def build_figure(out_dir: Path = DEFAULT_OUT_DIR) -> tuple[Path, Path]:
    apply_style(base_font=10.0)

    fig = plt.figure(figsize=(15.5, 7.6), facecolor=WHITE)
    add_header(
        fig,
        title="Roadmap: Toward a Physics-Certified Multi-Tokamak Digital Twin Benchmark",
        subtitle=(
            "Bridging generative raw-sensor world models (IGNITE-MAST-v1 → Next-Gen) with fast open-source verification (Tier 1) "
            "and institutional PPPL physics codes (Tier 2)"
        ),
        badge="FUTURE DEVELOPMENT · ROADMAP",
        badge_color=GOLD_DARK,
        badge_bg=TINT_AMBER,
        title_y=0.968,
        subtitle_y=0.922,
        left_x=0.028,
        title_size=14.4,
        subtitle_size=10.0,
    )

    ax = fig.add_axes([0.025, 0.055, 0.950, 0.835])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Column geometry (3 balanced architectural pillars + generous arrow channels)
    col_w = 0.278
    c1_x = 0.010
    c2_x = 0.361
    c3_x = 0.712
    col_top = 0.965
    col_bot = 0.135
    col_h = col_top - col_bot

    # =========================================================================
    # Outer Column Enclosures
    # =========================================================================
    pillars = [
        (c1_x, "1. Generative World Model", "IGNITE-MAST-v1 (Today) → Next-Gen", NAVY, TINT_NAVY),
        (c2_x, "2. SimulatorBench Tier 1", "Open-Source Physics Gates (Live Today)", TEAL, TINT_TEAL),
        (c3_x, "3. SimulatorBench Tier 2", "PPPL High-Fidelity Verification (Roadmap)", GOLD_DARK, TINT_AMBER),
    ]

    for cx, ptitle, psub, pcol, pbg in pillars:
        draw_rounded_box(ax, cx, col_bot, col_w, col_h, facecolor=pbg, edgecolor=pcol, linewidth=1.4, rounding=0.016, zorder=1)
        # Header banner inside pillar
        draw_rounded_box(ax, cx, col_top - 0.095, col_w, 0.095, facecolor=pcol, edgecolor=pcol, linewidth=0.0, rounding=0.014, zorder=2)
        # Flatten bottom corners of header banner visually
        ax.add_patch(mpatches.Rectangle((cx, col_top - 0.095), col_w, 0.022, facecolor=pcol, edgecolor="none", zorder=2))
        ax.text(cx + 0.016, col_top - 0.022, ptitle, fontsize=11.0, fontweight="bold", color=WHITE, ha="left", va="top", zorder=4)
        ax.text(cx + 0.016, col_top - 0.057, psub, fontsize=8.6, color="#E5E7EB", ha="left", va="top", zorder=4)

    # =========================================================================
    # COLUMN 1: IGNITE v4 -> v5 World Model Core (4 Cards)
    # =========================================================================
    c1_cards = [
        (
            "IGNITE-MAST-v1 (Raw-Only)",
            "951M parameters · 19 strictly raw diagnostics\n5 ms cadence · Zero derived EFIT inputs",
            NAVY, WHITE, "LIVE", TINT_NAVY,
        ),
        (
            "Cross-Phase Mirnov Tokenization",
            "Multi-coil phase-preserving STFT codecs\nfor integer (n, m) MHD mode-number fidelity",
            BLUE_ACCENT, WHITE, "NEXT-GEN", TINT_NAVY,
        ),
        (
            "Hybrid Flow & Multi-Clock RoPE",
            "Per-token Rectified Flow / Diffusion Forcing +\ndimensionless ($\\tau_E, \\tau_A, \\tau_R$) plasma clocks",
            BLUE_ACCENT, WHITE, "NEXT-GEN", TINT_NAVY,
        ),
        (
            "Multi-Tokamak & Closed-Loop Control",
            "Irregular sensor Perceiver (DIII-D + MAST →\nSPARC/ITER) for real-time MPC & RL control",
            NAVY, WHITE, "TARGET", TINT_NAVY,
        ),
    ]
    y_cursor = col_top - 0.125
    c1_h = 0.152
    c1_gap = 0.024
    for title, body, acc, bg, tag, tbg in c1_cards:
        _draw_card(ax, c1_x + 0.014, y_cursor - c1_h, col_w - 0.028, c1_h, title, body, acc, bg, tag, tbg)
        y_cursor -= (c1_h + c1_gap)

    # =========================================================================
    # COLUMN 2: SimulatorBench Tier 1 — Open-Source Gates (5 Cards)
    # =========================================================================
    c2_cards = [
        (
            "GSFit + TokaMaker (Equilibrium)",
            "Free-boundary 2D Grad-Shafranov from raw probes\n(v1: IoU = 0.916 zero-EFIT · v1-Small: 0.928)",
            TEAL, WHITE, "LIVE", TINT_TEAL,
        ),
        (
            "TokEye (MHD Spectrograms)",
            "Automated Alfvén, tearing & ELM mode\nsegmentation on 500 kHz Mirnov rollouts",
            TEAL, WHITE, "LIVE", TINT_TEAL,
        ),
        (
            "DisruptionPy (Invariants)",
            "Coupled operational limits: $f_{\\mathrm{GW}}, f_{\\mathrm{rad}}$,\n$\\beta_N, q_{95}$, locked modes & loop voltage",
            TEAL, WHITE, "LIVE", TINT_TEAL,
        ),
        (
            "profiletools + gptools",
            "Gaussian-process kinetic fits $T_e(\\psi), n_e(\\psi)$\n& thermal stored-energy power balance ($W_{\\mathrm{th}}, \\tau_E$)",
            TEAL, WHITE, "LIVE", TINT_TEAL,
        ),
        (
            "Tomotok + CHEASE / ALFVEX",
            "2D poloidal Bolometer tomography & ideal MHD\ncontinuum / equilibrium consistency checks",
            TEAL, WHITE, "LIVE", TINT_TEAL,
        ),
    ]
    y_cursor = col_top - 0.118
    c2_h = 0.121
    c2_gap = 0.018
    for title, body, acc, bg, tag, tbg in c2_cards:
        _draw_card(ax, c2_x + 0.014, y_cursor - c2_h, col_w - 0.028, c2_h, title, body, acc, bg, tag, tbg)
        y_cursor -= (c2_h + c2_gap)

    # =========================================================================
    # COLUMN 3: SimulatorBench Tier 2 — PPPL High-Fidelity Verification (4 Cards)
    # =========================================================================
    c3_cards = [
        (
            "TRANSP + NUBEAM Kick",
            "Interpretive 1.5D core transport, neutral-beam\ntorque & fast-ion slowing-down power balance",
            GOLD_DARK, WHITE, "TIER 2", TINT_AMBER,
        ),
        (
            "NOVA / FAR3d / MINERVA",
            "Energetic-particle & Alfvén eigenmode (TAE/\nRSAE) linear & nonlinear stability validation",
            GOLD_DARK, WHITE, "TIER 2", TINT_AMBER,
        ),
        (
            "GPEC / DCON",
            "Ideal MHD & 3D perturbed-equilibrium stability\n(DCON δW live today · GPEC 3D RWM roadmap)",
            GOLD_DARK, WHITE, "DCON LIVE", TINT_AMBER,
        ),
        (
            "Certified Closed-Loop Digital Twin",
            "Physics-vetted rollouts driving disruption\navoidance, scenario design & next-gen commissioning",
            VERMILION, WHITE, "NORTH STAR", "#FDEEE8",
        ),
    ]
    y_cursor = col_top - 0.125
    c3_h = 0.152
    c3_gap = 0.024
    for title, body, acc, bg, tag, tbg in c3_cards:
        _draw_card(ax, c3_x + 0.014, y_cursor - c3_h, col_w - 0.028, c3_h, title, body, acc, bg, tag, tbg)
        y_cursor -= (c3_h + c3_gap)

    # =========================================================================
    # Connecting Flow Arrows Between Pillars
    # =========================================================================
    mid_y = (col_top - 0.095 + col_bot) / 2.0
    for dy in (0.16, 0.0, -0.16):
        _draw_arrow(ax, c1_x + col_w + 0.009, mid_y + dy, c2_x - 0.009, mid_y + dy, color=NAVY)
        _draw_arrow(ax, c2_x + col_w + 0.009, mid_y + dy, c3_x - 0.009, mid_y + dy, color=TEAL)

    ax.text(
        (c1_x + col_w + c2_x) / 2.0, mid_y + 0.225, "Raw Sensor\nRollouts",
        fontsize=7.8, fontweight="bold", color=NAVY, ha="center", va="bottom",
    )
    ax.text(
        (c2_x + col_w + c3_x) / 2.0, mid_y + 0.225, "Tier-1 Verified\nDischarges",
        fontsize=7.8, fontweight="bold", color=TEAL, ha="center", va="bottom",
    )

    # =========================================================================
    # Bottom End-to-End Pipeline Summary Bar
    # =========================================================================
    draw_rounded_box(ax, 0.010, 0.015, 0.979, 0.088, facecolor=TINT_SLATE, edgecolor=LIGHT_SLATE, linewidth=1.0, rounding=0.012, zorder=2)
    stages = [
        (0.115, "Open-Loop Forecast", "19 Raw Diagnostics · 5 ms", NAVY),
        (0.365, "Tier-1 Fast Gates (Seconds)", "GSFit · TokEye · DisruptionPy · Tomotok", TEAL),
        (0.640, "Tier-2 PPPL Physics Audit", "TRANSP/NUBEAM · NOVA/FAR3d · GPEC/DCON", GOLD_DARK),
        (0.885, "Deployment", "SPARC / ITER Control", VERMILION),
    ]
    for idx, (sx, stitle, ssub, scol) in enumerate(stages):
        ax.text(sx, 0.072, stitle, fontsize=9.0, fontweight="bold", color=scol, ha="center", va="center", zorder=4)
        ax.text(sx, 0.038, ssub, fontsize=7.9, color=DARK_SLATE, ha="center", va="center", zorder=4)
        if idx < len(stages) - 1:
            nx = stages[idx + 1][0]
            mid = (sx + nx) / 2.0
            ax.text(mid, 0.056, "→", fontsize=14.0, fontweight="bold", color=SLATE, ha="center", va="center", zorder=4)

    add_footnote(
        fig,
        "Tier 1 codes are 100% open-source (zero institutional license barriers) for rapid community benchmarking; "
        "Tier 2 integrates gold-standard PPPL transport, energetic-particle, and 3D MHD stability codes.",
        x=0.028, y=0.012, fontsize=8.2,
    )

    return save_figure(fig, out_dir, "fig7_digital_twin_roadmap")


def main() -> None:
    p = argparse.ArgumentParser(description="Build Figure 7: Digital Twin Benchmark Roadmap.")
    p.add_argument("--out_dir", type=Path, default=DEFAULT_OUT_DIR)
    args = p.parse_args()
    build_figure(args.out_dir)


if __name__ == "__main__":
    main()
