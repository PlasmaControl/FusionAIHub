#!/usr/bin/env python3
"""Slide 12 — Cross-Device Transfer: DIII-D → MAST (Decluttered, Projector-Grade Fonts).

Exact 16:9 widescreen (4800 x 2700 px @ 300 DPI PNG + vector PDF), CPU-only.
Zero subtitles, zero footnotes, zero tiny annotation boxes — built for effortless
back-of-the-room legibility.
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
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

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
    TINT_SLATE,
    TINT_TEAL,
    VERMILION,
    WHITE,
    apply_style,
    draw_rounded_box,
    style_axes,
)

CONV3K_DIR = Path("/models/intermediate/mast/v4_5ms/runs/expG_clean_multidevice_conv3k")
NEYSHABUR_JSON = Path("/models/intermediate/mast/v4_5ms/eval/neyshabur_audit/neyshabur_transfer_audit.json")


def _load_metrics_jsonl(run_name: str) -> tuple[np.ndarray, np.ndarray]:
    p = CONV3K_DIR / run_name / "metrics.jsonl"
    rows = [json.loads(line) for line in open(p) if line.strip()]
    rows = [r for r in rows if "val_loss" in r]
    steps = np.array([int(r["step"]) for r in rows], dtype=float)
    val = np.array([float(r["val_loss"]) for r in rows], dtype=float)
    return steps, val


def _first_crossing_step(steps: np.ndarray, vals: np.ndarray, target: float) -> float:
    for i in range(len(steps) - 1):
        if vals[i] >= target >= vals[i + 1]:
            frac = (vals[i] - target) / max(1e-12, vals[i] - vals[i + 1])
            return float(steps[i] + frac * (steps[i + 1] - steps[i]))
    return float(steps[-1])


def _draw_big_table(ax: plt.Axes, rows: list[dict[str, Any]]) -> None:
    """Clean, large-font 3-row executive summary table (no clutter)."""
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    tbl_bot, tbl_top = 0.02, 0.98
    tbl_h = tbl_top - tbl_bot
    n_rows = len(rows)
    hdr_h = tbl_h * 0.26
    row_h = (tbl_h - hdr_h) / float(n_rows)

    draw_rounded_box(
        ax, 0.0, tbl_bot, 1.0, tbl_h,
        facecolor=WHITE, edgecolor=LIGHT_SLATE, linewidth=1.3, rounding=0.025, zorder=1,
    )
    draw_rounded_box(
        ax, 0.0, tbl_top - hdr_h, 1.0, hdr_h,
        facecolor=NAVY, edgecolor=NAVY, linewidth=0.0, rounding=0.022, zorder=2,
    )
    ax.add_patch(
        mpatches.Rectangle(
            (0.0, tbl_top - hdr_h), 1.0, hdr_h * 0.38,
            facecolor=NAVY, edgecolor="none", zorder=2,
        )
    )

    xs = [0.135, 0.390, 0.635, 0.875]
    headers = ["Shots", "DIII-D", "Scratch", "Gain"]
    y_hdr = tbl_top - hdr_h * 0.50
    for x, htxt in zip(xs, headers):
        ax.text(x, y_hdr, htxt, fontsize=14.5, fontweight="bold", color=WHITE, ha="center", va="center", zorder=4)

    for idx, r in enumerate(rows):
        ry_top = tbl_top - hdr_h - idx * row_h
        ry_bot = ry_top - row_h
        ry_mid = 0.5 * (ry_top + ry_bot)

        bg = r.get("bg", WHITE if idx % 2 == 0 else "#F8FAFC")
        if idx == n_rows - 1:
            draw_rounded_box(
                ax, 0.003, ry_bot + 0.005, 0.994, row_h - 0.005,
                facecolor=bg, edgecolor="none", linewidth=0.0, rounding=0.018, zorder=2,
            )
        else:
            ax.add_patch(mpatches.Rectangle((0.003, ry_bot), 0.994, row_h, facecolor=bg, edgecolor="none", zorder=2))

        if idx > 0:
            ax.plot([0.005, 0.995], [ry_top, ry_top], color=GRID, lw=1.1, zorder=3)

        ax.text(xs[0], ry_mid, r["shots"], fontsize=15.0, fontweight="bold", color=INK, ha="center", va="center", zorder=4)
        ax.text(xs[1], ry_mid, r["d3d"], fontsize=15.0, fontweight="bold", color=NAVY, ha="center", va="center", zorder=4)
        ax.text(xs[2], ry_mid, r["scratch"], fontsize=15.0, fontweight="normal", color=DARK_SLATE, ha="center", va="center", zorder=4)
        ax.text(xs[3], ry_mid, r["gain"], fontsize=15.0, fontweight="bold", color=TEAL, ha="center", va="center", zorder=4)

    for vx in (0.265, 0.515, 0.755):
        ax.plot([vx, vx], [tbl_bot + 0.010, tbl_top - hdr_h], color=GRID, lw=1.0, zorder=3)


def build_figure(
    neyshabur_json: Path = NEYSHABUR_JSON,
    out_dir: Path = DEFAULT_OUT_DIR,
) -> tuple[Path, Path]:
    apply_style(base_font=14.0)

    s_d3d, v_d3d = _load_metrics_jsonl("d3d_scale_matched_temp_dpot_adapted_tok_factfsq_n100_s0_conv2k")
    s_scr, v_scr = _load_metrics_jsonl("scratch_temp_dpot_adapted_tok_factfsq_n100_s0_conv2k")
    s_prm, v_prm = _load_metrics_jsonl("d3d_permuted_temp_dpot_adapted_tok_factfsq_n100_s0_conv2k")

    scr_final = float(v_scr[-1])
    step_match = _first_crossing_step(s_d3d, v_d3d, scr_final)
    speedup = float(s_d3d[-1]) / step_match

    with open(neyshabur_json) as f:
        na = json.load(f)
    n500_gain = abs(float(na["analysis1_per_mod_overlap"]["decompositions"]["conv3k_n500_naive"]["val"]["aggregate"]["delta_total"]["mean"]))

    fig = plt.figure(figsize=(16.0, 9.0), facecolor=WHITE)

    # Short, bold title ONLY — zero subtitle, zero badge, zero footnote
    fig.text(
        0.032, 0.952,
        "Cross-Device Transfer: DIII-D → MAST",
        fontsize=25.0, fontweight="bold", color=INK, ha="left", va="top",
    )

    # =========================================================================
    # LEFT HERO (~56%): ONE Big Spacious Loss Curve + ONE Bold Callout
    # =========================================================================
    fig.text(
        0.032, 0.858,
        "Held-Out Validation Loss (N = 100 MAST Shots)",
        fontsize=17.0, fontweight="bold", color=INK, ha="left", va="top",
    )

    ax = fig.add_axes([0.082, 0.115, 0.512, 0.690])
    style_axes(ax, grid_axis="both")

    ax.plot(
        s_prm, v_prm, color=VERMILION, lw=3.0, linestyle="-.", marker="s", ms=7.2, markevery=2,
        label="Permuted Control", zorder=3,
    )
    ax.plot(
        s_scr, v_scr, color=SLATE, lw=3.2, linestyle="--", marker="^", ms=7.6, markevery=2,
        label="From Scratch", zorder=4,
    )
    ax.plot(
        s_d3d, v_d3d, color=NAVY, lw=4.0, linestyle="-", marker="o", ms=8.0, markevery=2,
        label="DIII-D Pretrained", zorder=5,
    )

    mask_adv = s_d3d >= 200
    ax.fill_between(s_d3d[mask_adv], v_d3d[mask_adv], v_scr[mask_adv], color=TINT_TEAL, alpha=0.85, zorder=1)

    # Single bold horizontal convergence speedup callout (3.4x faster)
    ax.annotate(
        "",
        xy=(step_match + 15, scr_final),
        xytext=(1985.0, scr_final),
        arrowprops=dict(arrowstyle="<->", color=TEAL, lw=2.3, shrinkA=0, shrinkB=0),
        zorder=6,
    )
    ax.scatter([step_match], [scr_final], s=95, color=TEAL, edgecolor=WHITE, linewidth=1.6, zorder=7)
    ax.scatter([2000.0], [scr_final], s=75, color=SLATE, edgecolor=WHITE, linewidth=1.4, zorder=7)

    ax.annotate(
        f"{speedup:.1f}× faster",
        xy=(step_match, scr_final),
        xytext=(1060, 4.49),
        fontsize=16.5, fontweight="bold", color=TEAL,
        ha="center", va="center",
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=2.0, connectionstyle="arc3,rad=-0.16"),
        bbox=dict(boxstyle="round,pad=0.45", facecolor=TINT_TEAL, edgecolor=TEAL, lw=1.6),
        zorder=8,
    )

    ax.set_xlim(40, 2090)
    ax.set_xticks([200, 600, 1000, 1400, 1800, 2000])
    ax.set_ylim(4.32, 6.55)
    ax.set_yticks([4.5, 5.0, 5.5, 6.0, 6.5])
    ax.tick_params(labelsize=13.5, width=1.1, length=5.0)
    ax.set_xlabel("Optimizer Step", fontsize=15.5, fontweight="bold", color=DARK_SLATE, labelpad=10)
    ax.set_ylabel("Validation Loss (nats, ↓)", fontsize=15.5, fontweight="bold", color=DARK_SLATE, labelpad=10)
    ax.legend(
        loc="upper right", frameon=True, fontsize=14.0,
        facecolor=WHITE, edgecolor=GRID, framealpha=0.97,
        borderpad=0.65, labelspacing=0.50, handlelength=2.3,
    )

    # =========================================================================
    # RIGHT COLUMN (~36%): Big 3-Row Table + ONE Clean 3-Bullet Takeaway Card
    # =========================================================================
    rx, rw = 0.624, 0.348

    fig.text(
        rx, 0.858,
        "Multi-Seed Summary (nats)",
        fontsize=17.0, fontweight="bold", color=INK, ha="left", va="top",
    )

    table_rows = [
        {"shots": "100", "d3d": "4.54", "scratch": "4.71", "gain": "−0.17", "bg": WHITE},
        {"shots": "500", "d3d": "4.59", "scratch": "4.85", "gain": f"−{n500_gain:.2f}", "bg": TINT_TEAL},
        {"shots": "2,000", "d3d": "4.35", "scratch": "4.63", "gain": "−0.28", "bg": WHITE},
    ]
    ax_tbl = fig.add_axes([rx, 0.505, rw, 0.305])
    _draw_big_table(ax_tbl, table_rows)

    # Single clean light-slate takeaway card with 3 short big-font bullets
    ax_card = fig.add_axes([rx, 0.115, rw, 0.345])
    ax_card.set_xlim(0.0, 1.0)
    ax_card.set_ylim(0.0, 1.0)
    ax_card.axis("off")

    draw_rounded_box(
        ax_card, 0.0, 0.0, 1.0, 1.0,
        facecolor=TINT_SLATE, edgecolor=LIGHT_SLATE, linewidth=1.3, rounding=0.028, zorder=1,
    )
    draw_rounded_box(
        ax_card, 0.0, 0.0, 0.022, 1.0,
        facecolor=NAVY, edgecolor=NAVY, linewidth=0.0, rounding=0.010, zorder=2,
    )

    ax_card.text(
        0.062, 0.895, "Key Takeaways",
        fontsize=16.5, fontweight="bold", color=INK, ha="left", va="top", zorder=4,
    )

    bullets = [
        ("Wins 9 / 9 seeds across all budgets", TEAL),
        ("Transfers to unseen MAST Bolometer", TEAL),
        ("Small forecast gain without\naligned tokenizers", NAVY),
    ]
    y_positions = [0.680, 0.455, 0.235]
    for (txt, col), by in zip(bullets, y_positions):
        ax_card.plot(0.078, by - 0.028, marker="o", ms=7.2, color=col, zorder=4)
        ax_card.text(
            0.120, by, txt,
            fontsize=14.0, fontweight="bold", color=DARK_SLATE,
            ha="left", va="top", linespacing=1.30, zorder=4,
        )

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / "fig6_cross_device_slide.png"
    pdf_path = out_dir / "fig6_cross_device_slide.pdf"
    fig.savefig(png_path, dpi=300, facecolor=WHITE)
    fig.savefig(pdf_path, facecolor=WHITE)
    plt.close(fig)
    print(f"[saved] {png_path}\n[saved] {pdf_path}")
    return png_path, pdf_path


def main() -> None:
    p = argparse.ArgumentParser(description="Build decluttered Slide 12: Cross-Device Transfer.")
    p.add_argument("--neyshabur_json", type=Path, default=NEYSHABUR_JSON)
    p.add_argument("--out_dir", type=Path, default=DEFAULT_OUT_DIR)
    args = p.parse_args()
    build_figure(args.neyshabur_json, args.out_dir)


if __name__ == "__main__":
    main()
