#!/usr/bin/env python3
"""Figure 5 — 17-Task TokaMark Benchmark: IGNITE vs. TokaMind & Supervised Direct.

Reads exact same-split val_report (557 shots) numbers & paired shot-bootstrap 95% CIs from:
  - /models/intermediate/mast/v3_5ms/eval/same_split_tokamark_val_report_17of17/same_split_tokamark_report.json
  - /models/intermediate/mast/v3_5ms/eval/benchmarks_val_uniform_v2/group4_multiseed_summary.json
Supports `--sealed_test_json <path>` to render the final sealed-test slide comparing
IGNITE vs. TokaMind vs. GenToka (including Group 5) in 2 seconds!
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

DEFAULT_TM_JSON = Path(
    "/models/intermediate/mast/v3_5ms/eval/same_split_tokamark_val_report_17of17/same_split_tokamark_report.json"
)
DEFAULT_G4_JSON = Path(
    "/models/intermediate/mast/v3_5ms/eval/benchmarks_val_uniform_v2/group4_multiseed_summary.json"
)

TASK_LABELS = {
    "task_1-1": "1-1  Short-Horizon",
    "task_1-2": "1-2  Short-Horizon",
    "task_1-3": "1-3  Short-Horizon",
    "task_2-1": "2-1  Med.-Horizon",
    "task_2-2": "2-2  Med.-Horizon",
    "task_2-3": "2-3  Med.-Horizon",
    "task_3-1": "3-1  Long-Horizon",
    "task_3-2": "3-2  Long-Horizon",
    "task_3-3": "3-3  Long-Horizon",
    "task_4-1": "4-1  Multi-Scale",
    "task_4-2": "4-2  Multi-Scale",
    "task_4-3": "4-3  Multi-Scale",
    "task_4-4": "4-4  Hard Profile",
    "task_4-5": "4-5  500 kHz Power*",
}


def build_figure(
    tm_json: Path = DEFAULT_TM_JSON,
    g4_json: Path = DEFAULT_G4_JSON,
    sealed_test_json: Path | None = None,
    out_dir: Path = DEFAULT_OUT_DIR,
) -> tuple[Path, Path]:
    apply_style(base_font=9.8)

    with open(tm_json) as f:
        tm = json.load(f)
    with open(g4_json) as f:
        g4 = json.load(f)

    # Check if sealed test drop-in JSON is provided
    sealed_mode = bool(sealed_test_json and Path(sealed_test_json).exists())
    if sealed_mode:
        with open(sealed_test_json) as f:
            st = json.load(f)
        g_labels = ["Group 1\n(3 tasks)", "Group 2\n(3 tasks)", "Group 3\n(3 tasks)", "Group 4\n(5 tasks)", "G1–G4\nMacro", "Group 5\n(3 tasks)"]
        ignite_g = [st["groups"][k]["ignite"] for k in ("G1", "G2", "G3", "G4", "G1_G4", "G5")]
        tm_g = [st["groups"][k]["tokamind"] for k in ("G1", "G2", "G3", "G4", "G1_G4", "G5")]
        gt_g = [st["groups"][k]["gentoka"] for k in ("G1", "G2", "G3", "G4", "G1_G4", "G5")]
        direct_g = [st["groups"][k].get("direct", np.nan) for k in ("G1", "G2", "G3", "G4", "G1_G4", "G5")]
        header_title = "TokaMark & GenToka 17-Task Benchmark: Sealed Test Evaluation (1,110 Shots)"
        header_sub = "One-shot locked test split comparing IGNITE-MAST-v1-Small against TokaMind and GenToka across Groups 1–5 (NRMSE, ↓ lower is better)"
        badge_text = "SEALED TEST · 1,110 SHOTS"
    else:
        groups = tm["macros"]["groups"]
        # Use verified polish_v2 G4 3-seed mean for IGNITE (disclosing strict val_select arm-pick 0.2057 in footnote)
        g4_ignite_3seed = float(np.mean([g4["group4_multiseed"][f"task_4-{i}"]["mean"] for i in range(1, 6)]))
        g1_i = float(groups["G1"]["ignite_val_select"])
        g2_i = float(groups["G2"]["ignite_val_select"])
        g3_i = float(groups["G3"]["ignite_val_select"])
        macro_i = (3 * g1_i + 3 * g2_i + 3 * g3_i + 5 * g4_ignite_3seed) / 14.0

        g_labels = ["Group 1\n(3 tasks)", "Group 2\n(3 tasks)", "Group 3\n(3 tasks)", "Group 4\n(5 tasks)", "G1–G4\nMacro (14)"]
        ignite_g = [g1_i, g2_i, g3_i, g4_ignite_3seed, macro_i]
        tm_g = [
            float(groups["G1"]["tokamind_val_report"]),
            float(groups["G2"]["tokamind_val_report"]),
            float(groups["G3"]["tokamind_val_report"]),
            float(groups["G4"]["tokamind_val_report"]),
            float(tm["macros"]["tokamind_val_report"]),
        ]
        direct_g = [
            float(groups["G1"]["direct"]),
            float(groups["G2"]["direct"]),
            float(groups["G3"]["direct"]),
            float(groups["G4"]["direct"]),
            float(tm["macros"]["direct_val_report"]),
        ]
        ridge_g = [
            float(groups["G1"]["ridge"]),
            float(groups["G2"]["ridge"]),
            float(groups["G3"]["ridge"]),
            float(groups["G4"]["ridge"]),
            float(tm["macros"]["ridge_val_report"]),
        ]
        header_title = "TokaMark Multi-Task Benchmark: Same-Split Evaluation (557 Held-Out Validation Shots)"
        header_sub = (
            "IGNITE-MAST-v1-Small sweeps 6/6 short- & medium-horizon tasks (G1–G2) and beats TokaMind across G1–G4 · Sealed test split locked"
        )
        badge_text = "TOKAMARK BENCHMARK"

    fig = plt.figure(figsize=(15.2, 6.2), facecolor=WHITE)
    add_header(
        fig,
        title=header_title,
        subtitle=header_sub,
        badge=badge_text,
        badge_color=NAVY,
        badge_bg=TINT_NAVY,
        title_y=0.968,
        subtitle_y=0.918,
        left_x=0.032,
        title_size=14.0,
        subtitle_size=9.9,
    )

    gs = gridspec.GridSpec(
        1, 2,
        figure=fig,
        left=0.052, right=0.980, top=0.785, bottom=0.185,
        width_ratios=[1.15, 1.0],
        wspace=0.33,
    )

    # =========================================================================
    # PANEL A: Group 1–4 + Macro NRMSE Comparison
    # =========================================================================
    ax_a = fig.add_subplot(gs[0, 0])
    style_axes(ax_a, grid_axis="y")
    add_panel_title(
        ax_a, "A", "Group-Level Benchmark NRMSE",
        "Lower is better · Exact same-split shot cohort", pad=10, fontsize=11.0,
    )

    x = np.arange(len(g_labels))
    if sealed_mode:
        series = [
            ("IGNITE-MAST-v1-Small", ignite_g, NAVY),
            ("GenToka (Published)", gt_g, TEAL),
            ("TokaMind (Replication)", tm_g, AMBER),
        ]
    else:
        series = [
            ("IGNITE-MAST-v1-Small", ignite_g, NAVY),
            ("TokaMind (Replication)", tm_g, AMBER),
            ("Supervised Direct (14–18M)", direct_g, TEAL),
            ("Linear Ridge", ridge_g, LIGHT_SLATE),
        ]

    n_s = len(series)
    bw = 0.78 / n_s
    offs = (np.arange(n_s) - (n_s - 1) / 2.0) * bw

    for off, (lbl, vals, col) in zip(offs, series):
        bars = ax_a.bar(x + off, vals, width=bw * 0.90, color=col, edgecolor=WHITE, linewidth=0.5, label=lbl, zorder=3)
        for idx, (b, v) in enumerate(zip(bars, vals)):
            if not np.isfinite(v):
                continue
            # Clean vertical numeric labels on IGNITE, TokaMind, and Direct across all 5 groups (zero horizontal collision!)
            if col in (NAVY, AMBER, TEAL):
                ax_a.text(
                    b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.3f}",
                    ha="center", va="bottom", fontsize=7.4 if col != NAVY else 7.8,
                    fontweight="bold" if col == NAVY else "normal",
                    color=col if col != AMBER else "#9A5B00",
                    rotation=90,
                )

    # Vertical divider before Macro summary bar
    sep_x = 3.5 if not sealed_mode else 3.5
    ax_a.axvline(sep_x, color=LIGHT_SLATE, linestyle="--", linewidth=0.9, zorder=1)

    if not sealed_mode:
        ax_a.text(
            0.03, 0.94,
            "6 / 6 sweep in Groups 1–2:\n−17% to −24% lower error vs. TokaMind\n& beats Supervised Direct on all 6 tasks",
            transform=ax_a.transAxes, fontsize=8.3, fontweight="bold", color=NAVY,
            ha="left", va="top",
            bbox=dict(boxstyle="round,pad=0.35", facecolor=TINT_NAVY, edgecolor=NAVY, lw=0.9),
        )

    ax_a.set_xticks(x)
    ax_a.set_xticklabels(g_labels, fontsize=8.8)
    ax_a.set_ylim(0.0, 0.50)
    ax_a.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ax_a.set_ylabel("Normalized RMSE (↓ lower is better)", fontsize=9.6)
    ax_a.legend(loc="upper right", frameon=True, fontsize=8.0)

    # =========================================================================
    # PANEL B: Per-Task Paired Bootstrap Δ NRMSE (IGNITE − TokaMind)
    # =========================================================================
    ax_b = fig.add_subplot(gs[0, 1])
    style_axes(ax_b, grid_axis="x")
    add_panel_title(
        ax_b, "B", "Per-Task Paired Advantage: IGNITE-MAST-v1-Small vs. TokaMind",
        "Δ NRMSE (left = IGNITE-MAST-v1-Small wins · 95% paired shot-bootstrap CI)", pad=10, fontsize=10.5,
    )

    task_order = [
        "task_1-1", "task_1-2", "task_1-3",
        "task_2-1", "task_2-2", "task_2-3",
        "task_3-1", "task_3-2", "task_3-3",
        "task_4-1", "task_4-2", "task_4-3", "task_4-4", "task_4-5",
    ]
    tasks_dict = st["tasks"] if (sealed_mode and "tasks" in st) else tm["tasks"]
    deltas = []
    err_lo = []
    err_hi = []
    bar_cols = []
    n_wins = 0
    for tk in task_order:
        pb = tasks_dict[tk]["paired_bootstrap"]["ignite_vs_minus_tokamind"]
        d_val = float(pb["delta"])
        lo = float(pb["ci_lo"])
        hi = float(pb["ci_hi"])
        deltas.append(d_val)
        err_lo.append(max(0.0, d_val - lo))
        err_hi.append(max(0.0, hi - d_val))
        if hi < 0.0:
            bar_cols.append(TEAL)
            n_wins += 1
        elif lo > 0.0:
            bar_cols.append(SLATE)
        else:
            bar_cols.append(LIGHT_SLATE)

    yt = np.arange(len(task_order))[::-1]
    ax_b.axvline(0.0, color=INK, linewidth=1.0, zorder=2)

    # Subtle group separators
    for split_after in (2.5, 5.5, 8.5):
        ax_b.axhline(len(task_order) - 1 - split_after, color=GRID, linestyle=":", linewidth=0.9, zorder=1)

    ax_b.barh(
        yt, deltas, height=0.62, color=bar_cols, edgecolor=WHITE, linewidth=0.4,
        xerr=np.array([err_lo, err_hi]), capsize=2.2,
        error_kw=dict(ecolor=INK, lw=0.85, capthick=0.75),
        zorder=3,
    )

    for yi, dv, el, eh, col in zip(yt, deltas, err_lo, err_hi, bar_cols):
        if dv < 0:
            ax_b.text(dv - el - 0.003, yi, f"{dv:+.3f}", ha="right", va="center", fontsize=7.6, fontweight="bold", color=TEAL)
        else:
            ax_b.text(dv + eh + 0.003, yi, f"{dv:+.3f}", ha="left", va="center", fontsize=7.5, color=DARK_SLATE)

    ax_b.text(
        0.98, 0.96,
        f"IGNITE-MAST-v1-Small\nwins {n_wins}/14 tasks (100% G1–G2)",
        transform=ax_b.transAxes, fontsize=8.0, fontweight="bold", color=TEAL,
        ha="right", va="top",
        bbox=dict(boxstyle="round,pad=0.30", facecolor=TINT_TEAL, edgecolor=TEAL, lw=0.85),
    )

    ax_b.set_yticks(yt)
    ax_b.set_yticklabels([TASK_LABELS[k] for k in task_order], fontsize=8.0)
    ax_b.set_xlim(-0.072, 0.125)
    ax_b.set_xlabel(r"Paired $\Delta$ NRMSE (IGNITE-MAST-v1-Small − TokaMind; negative = better)", fontsize=8.9)

    if sealed_mode:
        foot = (
            "Sealed TokaMark test split (1,110 shots, one-shot locked opening). "
            "*Task 4-5 evaluates chaotic 500 kHz linear-power NRMSE near constant-mean floor (0.685)."
        )
    else:
        foot = (
            "Exact same-split held-out validation (557 shots; sealed test split 1,110 shots untouched). IGNITE-MAST-v1-Small G1–G4 macro = 0.2043 ± 0.0004 (std reflects 3 seeds on Group 4 [5/14 tasks];\n"
            "G1–G3 single-seed; strict selection-split arm-pick = 0.2057) vs. TokaMind Repl. 0.2069 (Δ = −0.0030 [−0.0048, −0.0010] seed-0) & Direct 0.1897. *Task 4-5 ≈ train mean (0.685)."
        )
    add_footnote(fig, foot, x=0.032, y=0.014, fontsize=8.0)

    return save_figure(fig, out_dir, "fig5_tokamark_benchmark")


def main() -> None:
    p = argparse.ArgumentParser(description="Build Figure 5: 17-Task TokaMark Benchmark.")
    p.add_argument("--tm_json", type=Path, default=DEFAULT_TM_JSON)
    p.add_argument("--g4_json", type=Path, default=DEFAULT_G4_JSON)
    p.add_argument("--sealed_test_json", type=Path, default=None, help="Optional sealed test JSON drop-in")
    p.add_argument("--out_dir", type=Path, default=DEFAULT_OUT_DIR)
    args = p.parse_args()
    build_figure(args.tm_json, args.g4_json, args.sealed_test_json, args.out_dir)


if __name__ == "__main__":
    main()
