#!/usr/bin/env python3
"""Slide 11 — Live-Updating TokaMark Benchmark Table (14 Sealed Test Tasks).

Reads live scores directly from disk every time it runs:
  - Published test references (TokaMind & GenToka) + IGNITE 0-Shot (k=16):
      /models/intermediate/mast/v3_5ms/eval/same_split_tokamark_val_report_17of17/same_split_tokamark_report.json
  - IGNITE (Finetuned) official sealed test scores:
      /models/intermediate/mast/v3_5ms/eval/sealed_tokamark_test_official/ignite_v3/{task}/score.json
  - Optional live drop-in for IGNITE-MAST-v1-Small Wave 1 sealed test upgrades:
      --v1_small_dir /models/intermediate/mast/v4_5ms/runs/tokamark_v1_small_wave1

Exact 16:9 widescreen (4800 x 2700 px @ 300 DPI PNG + vector PDF), CPU-only.
Zero subtitle, zero bottom footnote — large, crisp projector typography throughout.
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
    BLUE_ACCENT,
    DARK_SLATE,
    DEFAULT_OUT_DIR,
    GOLD_DARK,
    GRID,
    INK,
    LIGHT_SLATE,
    NAVY,
    SLATE,
    TEAL,
    TINT_AMBER,
    TINT_NAVY,
    TINT_SLATE,
    TINT_TEAL,
    WHITE,
    apply_style,
    draw_rounded_box,
)

TINT_BLUE = "#E8F3FC"  # Soft light-blue highlight/chip when beating one baseline

DEFAULT_REPORT_JSON = Path(
    "/models/intermediate/mast/v3_5ms/eval/same_split_tokamark_val_report_17of17/same_split_tokamark_report.json"
)
DEFAULT_SEALED_DIR = Path(
    "/models/intermediate/mast/v3_5ms/eval/sealed_tokamark_test_official/ignite_v3"
)
DEFAULT_V1_SMALL_DIR = Path(
    "/models/intermediate/mast/v4_5ms/eval/sealed_tokamark_test_v1_small"
)

V1_SMALL_TUNING_TASKS = {
    "task_1-1", "task_2-1", "task_3-3",
    "task_4-1", "task_4-2", "task_4-3", "task_4-4", "task_4-5",
}

TASKS_META: list[tuple[str, str]] = [
    ("task_1-1", "1-1   Eq. Scalars (15)"),
    ("task_1-2", "1-2   LCFS Boundary (R, Z)"),
    ("task_1-3", "1-3   2D Flux ψ(R, Z)"),
    ("task_2-1", "2-1   Forecast Eq. Scalars"),
    ("task_2-2", "2-2   Forecast LCFS (R, Z)"),
    ("task_2-3", "2-3   Forecast Flux ψ(R, Z)"),
    ("task_3-1", "3-1   Thomson Profiles Te / ne"),
    ("task_3-2", "3-2   Soft X-Ray & D-α"),
    ("task_3-3", "3-3   Eq. + Thomson (200 ms)"),
    ("task_4-1", "4-1   Fast SXR (Horiz.)"),
    ("task_4-2", "4-2   Fast SXR (Multimodal)"),
    ("task_4-3", "4-3   Magnetic Axis Z"),
    ("task_4-4", "4-4   Plasma Current Ip"),
    ("task_4-5", "4-5   500 kHz Mirnov MHD"),
]

GROUP_BREAK_INDICES = {3, 6, 9}


def _read_score_file(base_dir: Path | None, task: str) -> float | None:
    if base_dir is None or not base_dir.exists():
        return None
    candidates = [
        base_dir / task / "score.json",
        base_dir / task / "eval_test" / "score.json",
        base_dir / task / "test_score.json",
        base_dir / task / "sealed_test" / "score.json",
        base_dir / task / "pretrained" / "test_score.json",
    ]
    for p in candidates:
        if p.is_file():
            try:
                d = json.loads(p.read_text())
                if d.get("split", "test") == "test" and isinstance(d.get("nrmse"), (int, float)):
                    return float(d["nrmse"])
            except Exception:
                continue
    return None


def _fmt(v: float | None) -> str:
    return f"{v:.3f}" if isinstance(v, (int, float)) else "—"


def build_figure(
    report_json: Path = DEFAULT_REPORT_JSON,
    sealed_dir: Path = DEFAULT_SEALED_DIR,
    v1_small_dir: Path | None = DEFAULT_V1_SMALL_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
) -> tuple[Path, Path]:
    apply_style(base_font=12.5)

    rep = json.loads(Path(report_json).read_text())
    tasks_data = rep["tasks"]

    rows: list[dict[str, Any]] = []
    n_done = 0
    n_beats_tm = 0
    n_beats_gt = 0
    n_beats_both = 0
    n_v1s_upgraded = 0

    for tk, label in TASKS_META:
        tv = tasks_data[tk]
        ref = tv.get("published_test_reference", {})
        tm_v = float(ref["tokamind_paper"])
        gt_v = float(ref["gentoka_pub"])
        zs_raw = tv.get("ignite_zero_shot", {}).get("k16")
        zs_v = float(zs_raw["nrmse"]) if isinstance(zs_raw, dict) else (float(zs_raw) if zs_raw is not None else None)

        ft_v3 = _read_score_file(sealed_dir, tk)
        ft_v1s = _read_score_file(v1_small_dir, tk)

        used_v1s = False
        if ft_v1s is not None:
            # Always replace legacy placeholder with official IGNITE-MAST-v1-Small (v4) once evaluated
            ft_v = ft_v1s
            used_v1s = True
            n_v1s_upgraded += 1
        else:
            ft_v = ft_v3

        if ft_v is not None:
            n_done += 1
            beats_tm = ft_v < tm_v - 1e-6
            beats_gt = ft_v < gt_v - 1e-6
            ties_gt = abs(ft_v - gt_v) <= 0.0006
            if beats_tm:
                n_beats_tm += 1
            if beats_gt:
                n_beats_gt += 1
            if beats_tm and beats_gt:
                n_beats_both += 1

            if used_v1s:
                if beats_tm and beats_gt:
                    status_txt, status_col, status_bg = "✓ Beats both", TEAL, TINT_TEAL
                elif beats_gt:
                    status_txt, status_col, status_bg = "✓ Beats GT", BLUE_ACCENT, TINT_BLUE
                elif beats_tm:
                    status_txt, status_col, status_bg = "✓ Beats TM", BLUE_ACCENT, TINT_BLUE
                elif ties_gt:
                    status_txt, status_col, status_bg = "Ties GenToka", DARK_SLATE, TINT_SLATE
                else:
                    status_txt, status_col, status_bg = "Complete", SLATE, TINT_SLATE
            elif tk in V1_SMALL_TUNING_TASKS:
                status_txt, status_col, status_bg = "Tuning…", GOLD_DARK, TINT_AMBER
            elif beats_tm and beats_gt:
                status_txt, status_col, status_bg = "✓ Beats both", TEAL, TINT_TEAL
            elif beats_gt:
                status_txt, status_col, status_bg = "✓ Beats GT", BLUE_ACCENT, TINT_BLUE
            elif ties_gt:
                status_txt, status_col, status_bg = "Ties GenToka", DARK_SLATE, TINT_SLATE
            elif beats_tm:
                status_txt, status_col, status_bg = "✓ Beats TM", BLUE_ACCENT, TINT_BLUE
            else:
                status_txt, status_col, status_bg = "Complete", SLATE, TINT_SLATE
        else:
            status_txt, status_col, status_bg = "Running test…", SLATE, TINT_SLATE

        rows.append({
            "task": tk,
            "label": label,
            "tm": tm_v,
            "gt": gt_v,
            "zs": zs_v,
            "ft": ft_v,
            "used_v1s": used_v1s,
            "status_txt": status_txt,
            "status_col": status_col,
            "status_bg": status_bg,
        })

    # Live macro averages across completed sealed-test tasks (apples-to-apples subset)
    done_rows = [r for r in rows if r["ft"] is not None]
    macro_tm = float(np.mean([r["tm"] for r in done_rows])) if done_rows else None
    macro_gt = float(np.mean([r["gt"] for r in done_rows])) if done_rows else None
    macro_zs = float(np.mean([r["zs"] for r in done_rows if r["zs"] is not None])) if done_rows else None
    macro_ft = float(np.mean([r["ft"] for r in done_rows])) if done_rows else None

    # Exact 16:9 widescreen (4800 x 2700 px @ 300 DPI)
    fig = plt.figure(figsize=(16.0, 9.0), facecolor=WHITE)

    # Short bold title ONLY + crisp top-right live status pill (ZERO subtitle, ZERO footnote!)
    fig.text(
        0.028, 0.958,
        "TokaMark Benchmark: IGNITE vs. TokaMind & GenToka",
        fontsize=23.0, fontweight="bold", color=INK, ha="left", va="top",
    )

    if n_done == 14 and n_v1s_upgraded == 14:
        pill_txt = "  SEALED TEST · 14/14 IGNITE-MAST-v1-Small  "
        pill_col, pill_bg = TEAL, TINT_TEAL
    elif n_v1s_upgraded > 0:
        pill_txt = f"  LIVE · v1-Small {n_v1s_upgraded}/14 Sealed Test  "
        pill_col, pill_bg = GOLD_DARK, TINT_AMBER
    else:
        pill_txt = f"  LIVE · Sealed Test {n_done}/14 · v1-Small Tuning  "
        pill_col, pill_bg = GOLD_DARK, TINT_AMBER

    fig.text(
        0.972, 0.954,
        pill_txt,
        fontsize=11.5, fontweight="bold", color=pill_col,
        ha="right", va="top",
        bbox=dict(boxstyle="round,pad=0.36,rounding_size=0.35", facecolor=pill_bg, edgecolor=pill_col, lw=1.25),
    )

    # Full-width spacious table canvas (zero subtitle, zero bottom footnote)
    ax = fig.add_axes([0.028, 0.032, 0.944, 0.860])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    tbl_bot, tbl_top = 0.006, 0.994
    tbl_h = tbl_top - tbl_bot
    n_data = len(rows)
    hdr_h = 0.068
    macro_h = 0.068
    row_h = (tbl_h - hdr_h - macro_h) / float(n_data)

    # Outer table frame
    draw_rounded_box(
        ax, 0.0, tbl_bot, 1.0, tbl_h,
        facecolor=WHITE, edgecolor=LIGHT_SLATE, linewidth=1.3, rounding=0.014, zorder=1,
    )

    # Navy rounded header bar
    draw_rounded_box(
        ax, 0.0, tbl_top - hdr_h, 1.0, hdr_h,
        facecolor=NAVY, edgecolor=NAVY, linewidth=0.0, rounding=0.012, zorder=2,
    )
    ax.add_patch(
        mpatches.Rectangle(
            (0.0, tbl_top - hdr_h), 1.0, hdr_h * 0.38,
            facecolor=NAVY, edgecolor="none", zorder=2,
        )
    )

    # Column geometry (6 clean, well-proportioned columns including IGNITE 0-Shot)
    x_task = 0.018
    x_tm = 0.378
    x_gt = 0.495
    x_zs = 0.625
    x_ft = 0.768
    x_st = 0.918
    v_seps = (0.316, 0.436, 0.556, 0.692, 0.842)

    y_hdr = tbl_top - hdr_h * 0.50
    hdr_specs = [
        (x_task, "Task (NRMSE ↓)", "left"),
        (x_tm, "TokaMind", "center"),
        (x_gt, "GenToka", "center"),
        (x_zs, "IGNITE (0-Shot)", "center"),
        (x_ft, "IGNITE (Finetuned)", "center"),
        (x_st, "Live Update", "center"),
    ]
    for hx, hlbl, halign in hdr_specs:
        ax.text(hx, y_hdr, hlbl, fontsize=12.8, fontweight="bold", color=WHITE, ha=halign, va="center", zorder=4)

    # Draw 14 task rows
    for idx, r in enumerate(rows):
        ry_top = tbl_top - hdr_h - idx * row_h
        ry_bot = ry_top - row_h
        ry_mid = 0.5 * (ry_top + ry_bot)

        bg = WHITE if idx % 2 == 0 else "#F8FAFC"
        ax.add_patch(mpatches.Rectangle((0.002, ry_bot), 0.996, row_h, facecolor=bg, edgecolor="none", zorder=2))

        # Determine lowest (best) NRMSE among all 4 model columns for this row
        vals = [("tm", r["tm"]), ("gt", r["gt"])]
        if r["zs"] is not None:
            vals.append(("zs", r["zs"]))
        if r["ft"] is not None:
            vals.append(("ft", r["ft"]))
        best_val = min(v for _, v in vals)

        # Bolding rules:
        # 1. Bold overall lowest NRMSE in each row.
        # 2. If IGNITE (0-Shot) beats BOTH TokaMind and GenToka while IGNITE (Finetuned) wins, bold BOTH.
        # 3. If IGNITE (0-Shot) beats at least one of TokaMind / GenToka (e.g., 4-5 vs GenToka), highlight in bold navy.
        zs_beats_both = (r["zs"] is not None) and (r["zs"] < min(r["tm"], r["gt"]) - 1e-6)
        zs_beats_one = (r["zs"] is not None) and (r["zs"] < max(r["tm"], r["gt"]) - 1e-6)
        zs_is_best = (r["zs"] is not None) and (r["zs"] <= best_val + 1e-6)
        ft_is_best = (r["ft"] is not None) and (r["ft"] <= best_val + 1e-6)

        ft_beats_one_pill = r["status_txt"] in ("✓ Beats TM", "✓ Beats GT")

        # Soft teal cell highlight when IGNITE Finetuned beats both; soft light-blue when beating one
        if ft_is_best:
            ax.add_patch(
                mpatches.Rectangle(
                    (v_seps[3] + 0.002, ry_bot + 0.002),
                    v_seps[4] - v_seps[3] - 0.004,
                    row_h - 0.004,
                    facecolor=TINT_TEAL, edgecolor="none", zorder=2,
                )
            )
            ax.add_patch(
                mpatches.Rectangle(
                    (0.002, ry_bot + 0.004), 0.008, row_h - 0.008,
                    facecolor=TEAL, edgecolor="none", zorder=3,
                )
            )
        elif ft_beats_one_pill:
            ax.add_patch(
                mpatches.Rectangle(
                    (v_seps[3] + 0.002, ry_bot + 0.002),
                    v_seps[4] - v_seps[3] - 0.004,
                    row_h - 0.004,
                    facecolor=TINT_BLUE, edgecolor="none", zorder=2,
                )
            )
            ax.add_patch(
                mpatches.Rectangle(
                    (0.002, ry_bot + 0.004), 0.008, row_h - 0.008,
                    facecolor=BLUE_ACCENT, edgecolor="none", zorder=3,
                )
            )
        if zs_is_best or zs_beats_both:
            ax.add_patch(
                mpatches.Rectangle(
                    (v_seps[2] + 0.002, ry_bot + 0.002),
                    v_seps[3] - v_seps[2] - 0.004,
                    row_h - 0.004,
                    facecolor=TINT_TEAL, edgecolor="none", zorder=2,
                )
            )

        # Row separators (stronger between TokaMark groups 1/2/3/4)
        if idx > 0:
            is_grp = idx in GROUP_BREAK_INDICES
            ax.plot(
                [0.003, 0.997], [ry_top, ry_top],
                color=LIGHT_SLATE if is_grp else GRID,
                lw=1.35 if is_grp else 0.85,
                zorder=3,
            )

        # Task name
        ax.text(
            x_task, ry_mid, r["label"],
            fontsize=12.6, fontweight="bold" if (ft_is_best or zs_is_best) else "normal",
            color=INK if (ft_is_best or zs_is_best) else DARK_SLATE, ha="left", va="center", zorder=4,
        )

        # TokaMind
        tm_best = abs(r["tm"] - best_val) <= 1e-6
        ax.text(
            x_tm, ry_mid, _fmt(r["tm"]),
            fontsize=12.6, fontweight="bold" if tm_best else "normal",
            color=INK if tm_best else DARK_SLATE, ha="center", va="center", zorder=4,
        )

        # GenToka
        gt_best = abs(r["gt"] - best_val) <= 1e-6
        ax.text(
            x_gt, ry_mid, _fmt(r["gt"]),
            fontsize=12.6, fontweight="bold" if gt_best else "normal",
            color=INK if gt_best else DARK_SLATE, ha="center", va="center", zorder=4,
        )

        # IGNITE (0-Shot)
        if zs_is_best or zs_beats_both:
            zs_weight, zs_col, zs_size = "bold", TEAL, 12.8
        elif zs_beats_one:
            zs_weight, zs_col, zs_size = "bold", NAVY, 12.6
        else:
            zs_weight, zs_col, zs_size = "normal", SLATE, 12.3
        ax.text(
            x_zs, ry_mid, _fmt(r["zs"]),
            fontsize=zs_size, fontweight=zs_weight, color=zs_col,
            ha="center", va="center", zorder=4,
        )

        # IGNITE (Finetuned)
        if r["ft"] is not None:
            ft_beats_one = r["ft"] < max(r["tm"], r["gt"]) - 1e-6
            ft_col = TEAL if ft_is_best else (BLUE_ACCENT if ft_beats_one_pill else (NAVY if ft_beats_one else DARK_SLATE))
            ax.text(
                x_ft, ry_mid, _fmt(r["ft"]),
                fontsize=12.9 if ft_is_best else 12.6,
                fontweight="bold" if (ft_is_best or ft_beats_one) else "normal",
                color=ft_col, ha="center", va="center", zorder=4,
            )
        else:
            ax.text(
                x_ft, ry_mid, "Running…",
                fontsize=11.8, style="italic", color=SLATE, ha="center", va="center", zorder=4,
            )

        # Live Status Pill
        is_running = (r["ft"] is None)
        ax.text(
            x_st, ry_mid, f" {r['status_txt']} ",
            fontsize=10.8,
            fontweight="normal" if is_running else "bold",
            style="italic" if is_running else "normal",
            color=r["status_col"], ha="center", va="center", zorder=5,
            bbox=dict(
                boxstyle="round,pad=0.22",
                facecolor=r["status_bg"],
                edgecolor=r["status_col"],
                lw=0.85,
            ),
        )

    # =========================================================================
    # Bold Macro Average Summary Row (Bottom)
    # =========================================================================
    my_top = tbl_bot + macro_h
    my_mid = tbl_bot + macro_h * 0.50

    draw_rounded_box(
        ax, 0.002, tbl_bot + 0.002, 0.996, macro_h - 0.002,
        facecolor=TINT_NAVY, edgecolor="none", linewidth=0.0, rounding=0.012, zorder=2,
    )
    ax.add_patch(
        mpatches.Rectangle(
            (0.002, my_top - macro_h * 0.35), 0.996, macro_h * 0.35,
            facecolor=TINT_NAVY, edgecolor="none", zorder=2,
        )
    )
    ax.add_patch(
        mpatches.Rectangle(
            (0.002, tbl_bot + 0.004), 0.009, macro_h - 0.008,
            facecolor=NAVY, edgecolor="none", zorder=3,
        )
    )
    ax.plot([0.002, 0.998], [my_top, my_top], color=NAVY, lw=1.8, zorder=4)

    ax.text(
        x_task, my_mid, f"Macro Avg ({n_done} / 14 Sealed Test)",
        fontsize=13.2, fontweight="bold", color=NAVY, ha="left", va="center", zorder=5,
    )
    ax.text(x_tm, my_mid, _fmt(macro_tm), fontsize=13.2, fontweight="bold", color=DARK_SLATE, ha="center", va="center", zorder=5)
    ax.text(x_gt, my_mid, _fmt(macro_gt), fontsize=13.2, fontweight="bold", color=DARK_SLATE, ha="center", va="center", zorder=5)
    ax.text(x_zs, my_mid, _fmt(macro_zs), fontsize=12.8, fontweight="bold", color=SLATE, ha="center", va="center", zorder=5)

    ft_macro_best = (macro_ft is not None) and (macro_gt is not None) and (macro_ft <= macro_gt + 1e-6)
    ax.text(
        x_ft, my_mid, _fmt(macro_ft),
        fontsize=13.6, fontweight="bold", color=TEAL if ft_macro_best else NAVY,
        ha="center", va="center", zorder=5,
    )
    ax.text(
        x_st, my_mid, f" Beats TM {n_beats_tm}/{n_done} · GT {n_beats_gt}/{n_done} ",
        fontsize=10.6, fontweight="bold", color=NAVY, ha="center", va="center", zorder=5,
        bbox=dict(boxstyle="round,pad=0.24", facecolor=WHITE, edgecolor=NAVY, lw=1.0),
    )

    # Subtle vertical grid separators
    for vx in v_seps:
        ax.plot([vx, vx], [tbl_bot + 0.005, tbl_top - hdr_h], color=GRID, lw=0.9, zorder=3)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / "fig5_tokamark_live_slide.png"
    pdf_path = out_dir / "fig5_tokamark_live_slide.pdf"
    fig.savefig(png_path, dpi=300, facecolor=WHITE)
    fig.savefig(pdf_path, facecolor=WHITE)
    plt.close(fig)
    print(f"[saved] {png_path}\n[saved] {pdf_path}")
    return png_path, pdf_path


def main() -> None:
    p = argparse.ArgumentParser(description="Build Slide 11: Live-Updating TokaMark Benchmark Table.")
    p.add_argument("--report_json", type=Path, default=DEFAULT_REPORT_JSON)
    p.add_argument("--sealed_dir", type=Path, default=DEFAULT_SEALED_DIR)
    p.add_argument("--v1_small_dir", type=Path, default=DEFAULT_V1_SMALL_DIR)
    p.add_argument("--out_dir", type=Path, default=DEFAULT_OUT_DIR)
    args = p.parse_args()
    build_figure(args.report_json, args.sealed_dir, args.v1_small_dir, args.out_dir)


if __name__ == "__main__":
    main()
