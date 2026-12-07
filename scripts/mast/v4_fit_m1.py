"""Fit and persist FAIR-MAST v4 M1 artifacts (64-ch Actuators v4, Tier-1 Fixed Codecs v4, SXR Tangential stats).

Strictly train-only (TokaMark train + 385 extra FAIR-MAST L2 shots); TokaMark val & test are NEVER fitted on.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from tokamak_foundation_model.ignite.mast.v4 import (
    actuators_v4,
    codecs_v4,
    frame_cache_v4,
    timebase_v4,
)


def _evaluate_tier1_val(
    tier1: codecs_v4.Tier1FixedCodecsV4,
    val_shots: list[int],
    *,
    level2_dir: Path,
    cache_v1_dir: Path,
    zarr_root: Path,
    max_eval_shots: int = 100,
) -> dict[str, Any]:
    """Compute val presence + Ordered-256 soft-pair roundtrip NRMSE on held-out val shots."""
    from tokamak_foundation_model.ignite.mast import transform

    stats_npz = cache_v1_dir / "stats.npz"
    all_stats = transform.load_stats(stats_npz) if stats_npz.is_file() else None
    rng = np.random.default_rng(1)
    eval_shots = (
        sorted(int(s) for s in rng.choice(val_shots, size=max_eval_shots, replace=False))
        if max_eval_shots > 0 and len(val_shots) > max_eval_shots
        else list(val_shots)
    )
    present_counts: dict[str, int] = {m: 0 for m in timebase_v4.V4_TIER1_FIXED_MODALITIES}
    sq_err: dict[str, float] = {m: 0.0 for m in timebase_v4.V4_TIER1_FIXED_MODALITIES}
    sq_tot: dict[str, float] = {m: 0.0 for m in timebase_v4.V4_TIER1_FIXED_MODALITIES}
    n_pts: dict[str, int] = {m: 0 for m in timebase_v4.V4_TIER1_FIXED_MODALITIES}
    n_eval = 0

    for s in eval_shots:
        w_t0, n_live = codecs_v4._resolve_shot_window_t0_nlive(
            s, cache_v1_dir=cache_v1_dir, level2_dir=level2_dir, all_stats=all_stats
        )
        if w_t0 is None or n_live is None:
            continue
        n_eval += 1
        sls_raw = codecs_v4._extract_sxr_level_stats_for_shot(
            s,
            w_t0,
            n_live,
            cache_v1_dir=cache_v1_dir,
            zarr_root=zarr_root,
            level2_dir=level2_dir,
            all_stats=all_stats,
        )
        codes, weights, pres = tier1.encode_shot_soft(
            s,
            w_t0,
            n_live,
            padded_frames=n_live,
            level2_dir=level2_dir,
            sxr_level_stats_raw=sls_raw,
        )
        for m, ok in pres.items():
            if ok:
                present_counts[m] += 1

        def _acc(mod: str, true_arr: np.ndarray, pred_arr: np.ndarray) -> None:
            ok = np.isfinite(true_arr) & np.isfinite(pred_arr)
            if not ok.any():
                return
            t_v = true_arr[ok].astype(np.float64)
            p_v = pred_arr[ok].astype(np.float64)
            diff = p_v - t_v
            sq_err[mod] += float((diff * diff).sum())
            sq_tot[mod] += float((t_v * t_v).sum())
            n_pts[mod] += int(ok.sum())

        # bolometer (transformed space)
        if pres["bolometer"]:
            bp_t, bt_t = codecs_v4.load_bolometer_frames(s, w_t0, n_live, level2_dir=level2_dir)
            bp_p, bt_p = tier1.decode_bolometer_soft(codes["bolometer"], weights["bolometer"])
            bp_px = codecs_v4.apply_signal_transform(
                bp_p, "asinh", codecs_v4.BOLO_POWER_CLIP[0], codecs_v4.BOLO_POWER_CLIP[1], codecs_v4.BOLO_POWER_ASINH_SCALE
            )
            bt_px = codecs_v4.apply_signal_transform(
                bt_p, "asinh", codecs_v4.BOLO_TOTAL_CLIP[0], codecs_v4.BOLO_TOTAL_CLIP[1], codecs_v4.BOLO_TOTAL_ASINH_SCALE
            )
            _acc("bolometer", bp_t, bp_px)
            _acc("bolometer", bt_t[:, 0], bt_px)

        # summary_extra (transformed space)
        if pres["summary_extra"]:
            se_t = codecs_v4.load_summary_extra_frames(s, w_t0, n_live, level2_dir=level2_dir)
            from tokamak_foundation_model.ignite.mast.v3 import fixed_codecs as fc_v3
            se_p = fc_v3.decode_soft_pair_values(
                tier1.grids["summary_extra"], codes["summary_extra"], weights["summary_extra"]
            )
            _acc("summary_extra", se_t, se_p)

        # eq_profiles (transformed space)
        if pres["eq_profiles"]:
            eq_t = codecs_v4.load_eq_profiles_frames(s, w_t0, n_live, level2_dir=level2_dir)
            from tokamak_foundation_model.ignite.mast.v3 import fixed_codecs as fc_v3
            eq_vals = fc_v3.decode_soft_pair_values(
                tier1.grids["eq_profiles"], codes["eq_profiles"], weights["eq_profiles"]
            )
            off = 0
            for var, *_ in codecs_v4.EQ_PROFILE_SPECS:
                rec_x = tier1.eq_pcas[var].reconstruct(
                    eq_vals[..., off : off + codecs_v4.EQ_PROFILE_N_COMP]
                )
                _acc("eq_profiles", eq_t[var], rec_x)
                off += codecs_v4.EQ_PROFILE_N_COMP

        # cxrs (physical eV / m/s space, after strict clipping)
        if pres["cxrs"]:
            ti_t, vi_t = codecs_v4.load_cxrs_frames(s, w_t0, n_live, level2_dir=level2_dir)
            ti_p, vi_p = tier1.decode_cxrs_soft(codes["cxrs"], weights["cxrs"])
            _acc("cxrs", ti_t, ti_p)
            _acc("cxrs", vi_t, vi_p)

        # sxr_level_stats
        if pres["sxr_level_stats"]:
            from tokamak_foundation_model.ignite.mast.v3 import fixed_codecs as fc_v3
            sls_p = fc_v3.decode_soft_pair_values(
                tier1.grids["sxr_level_stats"], codes["sxr_level_stats"], weights["sxr_level_stats"]
            )
            _acc("sxr_level_stats", sls_raw, sls_p)

    rel_rmse = {
        m: (float(np.sqrt(sq_err[m] / max(sq_tot[m], 1e-12))) if n_pts[m] > 0 else float("nan"))
        for m in timebase_v4.V4_TIER1_FIXED_MODALITIES
    }
    return {
        "n_val_shots_evaluated": n_eval,
        "val_presence_counts": present_counts,
        "val_presence_frac": {
            m: (float(c) / n_eval if n_eval > 0 else 0.0) for m, c in present_counts.items()
        },
        "val_rel_rmse_soft_pair": rel_rmse,
        "val_n_points": n_pts,
    }


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache-v1", type=Path, default=timebase_v4.CACHE_V1_DEFAULT)
    ap.add_argument("--zarr-root", type=Path, default=timebase_v4.TOKAMARK_ZARR_DEFAULT)
    ap.add_argument("--level1", type=Path, default=timebase_v4.LEVEL1_DEFAULT)
    ap.add_argument("--level1-act", type=Path, default=timebase_v4.LEVEL1_ACT_DEFAULT)
    ap.add_argument("--level2", type=Path, default=timebase_v4.LEVEL2_DEFAULT)
    ap.add_argument("--out", type=Path, default=timebase_v4.DEFAULT_V4_CODECS_DIR)
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--fit-shots", type=int, default=2000)
    ap.add_argument("--sxrt-stats-shots", type=int, default=500)
    ap.add_argument("--eval-shots", type=int, default=100)
    ap.add_argument("--max-train-shots", type=int, default=0)
    ap.add_argument("--no-extra-l2", action="store_true")
    args = ap.parse_args(argv)

    t0 = time.time()
    splits = timebase_v4.load_splits_v4(
        args.cache_v1, level2_dir=args.level2, include_extra_l2=not args.no_extra_l2
    )
    train_shots = list(splits["train"])
    if args.max_train_shots > 0:
        train_shots = train_shots[: args.max_train_shots]
    val_shots = list(splits["val"])
    test_shots = list(splits["test"])
    assert set(train_shots).isdisjoint(set(val_shots) | set(test_shots))

    args.out.mkdir(parents=True, exist_ok=True)
    print(
        f"[v4_fit_m1] train={len(train_shots)} (incl. extra L2={not args.no_extra_l2}), "
        f"val={len(val_shots)}, test={len(test_shots)} (untouched), out={args.out}",
        flush=True,
    )

    # 1. Fit 64-ch Actuators v4 stats strictly on train split
    print("[v4_fit_m1] 1/3 fitting 64-ch Actuators v4 global stats...", flush=True)
    act_stats = actuators_v4.fit_actuator_stats_v4(
        train_shots,
        val_shots=val_shots,
        test_shots=test_shots,
        level1_dir=args.level1,
        level1_act_dir=args.level1_act,
        level2_dir=args.level2,
        cache_v1_dir=args.cache_v1,
        workers=args.workers,
    )
    act_stats.save(args.out)

    # 2. Fit 5 new Tier-1 Ordered-256 soft two-bin fixed codecs
    print(
        f"[v4_fit_m1] 2/3 fitting Tier-1 v4 fixed codecs (max_shots={args.fit_shots})...",
        flush=True,
    )
    tier1 = codecs_v4.fit_tier1_fixed_codecs_v4(
        train_shots,
        val_shots=val_shots,
        test_shots=test_shots,
        level2_dir=args.level2,
        cache_v1_dir=args.cache_v1,
        zarr_root=args.zarr_root,
        max_shots=args.fit_shots,
    )
    tier1.save(args.out / "tier1_fixed_codecs")

    # 3. Fit sxr_tangential 50 kHz boxcar norm stats
    print(
        f"[v4_fit_m1] 3/3 fitting sxr_tangential 50 kHz norm stats (max_shots={args.sxrt_stats_shots})...",
        flush=True,
    )
    sxrt_stats = codecs_v4.fit_sxr_tangential_norm_stats(
        train_shots,
        val_shots=val_shots,
        test_shots=test_shots,
        level2_dir=args.level2,
        zarr_root=args.zarr_root,
        max_shots=args.sxrt_stats_shots,
    )
    sxrt_stats.save(args.out)

    # 4. Val presence + roundtrip reconstruction check
    val_eval = _evaluate_tier1_val(
        tier1,
        val_shots,
        level2_dir=args.level2,
        cache_v1_dir=args.cache_v1,
        zarr_root=args.zarr_root,
        max_eval_shots=args.eval_shots,
    )

    act_nonzero_ch = int((act_stats.n_valid_frames > 0).sum())
    act_v4_extra_counts = {
        actuators_v4.ACTUATOR_FLAT_CHANNEL_NAMES_V4[j]: int(act_stats.n_valid_frames[j])
        for j in range(54, actuators_v4.D_ACT_V4)
    }

    summary = {
        "n_train_shots": len(train_shots),
        "n_val_shots": len(val_shots),
        "n_test_shots_untouched": len(test_shots),
        "d_act_v4": actuators_v4.D_ACT_V4,
        "d_act_packed_v4": actuators_v4.D_ACT_PACKED_V4,
        "act_populated_channels": act_nonzero_ch,
        "act_v4_extra_valid_frames": act_v4_extra_counts,
        "total_tokens_per_frame_v4": timebase_v4.TOTAL_TOKENS_PER_FRAME_V4,
        "act_n_train_shots_used": act_stats.n_train_shots,
        "tier1_n_train_shots_used": tier1.n_train_shots,
        "sxrt_n_train_shots_used": sxrt_stats.n_train_shots,
        "val_eval": val_eval,
        "elapsed_s": float(time.time() - t0),
    }
    frame_cache_v4.save_json_atomic(summary, args.out / "m1_fit_report_v4.json", indent=2)
    frame_cache_v4.save_json_atomic(summary, args.out / "v4_m1_summary.json", indent=2)
    print(
        f"[v4_fit_m1] DONE in {summary['elapsed_s']:.1f}s -> {args.out / 'm1_fit_report_v4.json'}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
