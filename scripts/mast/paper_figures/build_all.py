#!/usr/bin/env python3
"""Master runner to build all 7 publication- and presentation-grade IGNITE-MAST figures.

Official public model naming locked across every figure:
  - IGNITE-MAST-v1            (951M, 19 raw diagnostics + 4 registers, zero EFIT)
  - IGNITE-MAST-v1-Small      (299M, matched discrete flagship)
  - IGNITE-MAST-v1-Small-Cont (278M, continuous-MSE ablation — Figure 3 only)

CPU-only, zero GPU usage. Generates both 300-DPI PNG and vector PDF for every figure
in /models/intermediate/mast/v4_fpp_5ms/eval/presentation_figures/.

One-command final drop-in usage once step 3,500 + step 6,000 + sealed test finish:
  CUDA_VISIBLE_DEVICES="" /models/envs/faith/bin/python \
      /home/nvidia/FusionAIHub/scripts/mast/paper_figures/build_all.py \
      --npz <hero_screening_dir>/rollout_cache/shot_<id>.npz \
      --metrics_json <hero_screening_dir>/screening_leaderboard.json \
      --step_label "Step 3,500" \
      --large_rigor_json <final_v1_rigor_eval_report.json> \
      --cont_final_scorecard <final_v1_small_cont_scorecard.json> \
      --unified_eval_json <matched_allrank_pure_ce.json> \
      --sealed_test_json <sealed_test_tokamark.json>
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from style import DEFAULT_OUT_DIR  # noqa: E402
import fig1_hero_multidiagnostic_slide as f1  # noqa: E402
import fig2_equilibrium_and_macro_physics as f2  # noqa: E402
import fig3_why_discrete_beats_mse as f3  # noqa: E402
import fig4_1b_raw_scaling_and_families as f4  # noqa: E402
import fig5_tokamark_benchmark as f5  # noqa: E402
import fig6_cross_tokamak_transfer_promising as f6  # noqa: E402
import fig7_digital_twin_roadmap as f7  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description="Build all 7 IGNITE-MAST presentation figures (PNG + PDF).")
    p.add_argument("--out_dir", type=Path, default=DEFAULT_OUT_DIR)
    # Fig 1 inputs (prefers clean .npz from screen_and_render_hero_shots.py; --bundle kept as fallback)
    p.add_argument("--npz", type=Path, default=None, help="Clean rollout_cache/shot_<id>.npz for Figure 1")
    p.add_argument("--metrics_json", type=Path, default=None, help="Optional screening_leaderboard.json for Figure 1")
    p.add_argument("--bundle", type=Path, default=None, help="Legacy .pt bundle fallback for Figure 1")
    p.add_argument("--shot", type=int, default=None, help="Shot ID for Figure 1 (inferred from --npz if omitted)")
    p.add_argument("--step_label", type=str, default=None, help="Optional step tag for Figure 1 (e.g. 'Step 3,500')")
    # Final drop-in hooks for Figs 2–5
    p.add_argument("--large_rigor_json", "--fpp_1b_rigor_json", dest="large_rigor_json", type=Path, default=None)
    p.add_argument("--cont_final_scorecard", "--mse_final_scorecard", dest="cont_final_scorecard", type=Path, default=None)
    p.add_argument("--unified_eval_json", type=Path, default=None)
    p.add_argument("--sealed_test_json", type=Path, default=None)
    p.add_argument("--only", type=str, default=None, help="Comma-separated figure numbers e.g. '2,3,4,5,6,7'")
    args = p.parse_args()

    selected = set(int(x.strip()) for x in args.only.split(",")) if args.only else {1, 2, 3, 4, 5, 6, 7}

    if 1 in selected:
        if args.npz is None and args.bundle is None:
            print("[skip] Figure 1 skipped (no --npz or --bundle supplied; pass --npz rollout_cache/shot_<id>.npz to render).")
        else:
            f1.build_figure(
                npz_path=args.npz,
                metrics_json=args.metrics_json,
                bundle_path=args.bundle,
                shot_id=args.shot,
                step_label=args.step_label,
                out_dir=args.out_dir,
            )
    if 2 in selected:
        f2.build_figure(f2.DEFAULT_RIGOR_JSON, args.large_rigor_json, args.out_dir)
    if 3 in selected:
        f3.build_figure(
            f3.DEFAULT_DISC_SCORECARD,
            f3.DEFAULT_MSE_PREVIEW,
            f3.DEFAULT_MSE_HISTORY,
            args.cont_final_scorecard,
            args.out_dir,
        )
    if 4 in selected:
        f4.build_figure(f4.DEFAULT_FPP_HISTORY, args.unified_eval_json, args.out_dir)
    if 5 in selected:
        f5.build_figure(f5.DEFAULT_TM_JSON, f5.DEFAULT_G4_JSON, args.sealed_test_json, args.out_dir)
    if 6 in selected:
        f6.build_figure(f6.NEYSHABUR_JSON, args.out_dir)
    if 7 in selected:
        f7.build_figure(args.out_dir)

    print(f"\n[DONE] Built figures {sorted(selected)} in {args.out_dir}")


if __name__ == "__main__":
    main()
