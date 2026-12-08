"""Fit and persist MAST v3 M1 artifacts (5 ms Actuators, Ordered-256 Fixed Codecs, 5 ms Mirnov Norm Stats, Group 5 Target Stds)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from tokamak_foundation_model.ignite.mast import cache, transform
from tokamak_foundation_model.ignite.mast.v3 import (
    actuators,
    fixed_codecs,
    group5_tasks,
    mirnov_data_v3,
    phase_a_codecs,
    timebase,
)


def _select_shots(shots: list[int], n: int, seed: int = 0) -> list[int]:
    if n <= 0 or len(shots) <= n:
        return list(shots)
    rng = np.random.default_rng(seed)
    return sorted(int(s) for s in rng.choice(shots, size=n, replace=False))


def _evaluate_fixed_codecs_v3(
    bundle: fixed_codecs.FixedCodecBundleV3,
    val_shots: list[int],
    cache_v1_dir: Path,
    zarr_root: Path,
    level2_dir: Path,
    *,
    max_eval_shots: int = 200,
) -> dict[str, Any]:
    """Evaluate Ordered-256 soft-pair & discrete roundtrip NRMSE on val shots."""
    all_stats = transform.load_stats(cache_v1_dir / "stats.npz")
    specs = fixed_codecs._signal_specs_map()
    ip_stats = all_stats[timebase.PLASMA_IP_SIGNAL]
    eval_shots = _select_shots(val_shots, max_eval_shots, seed=1)

    h5_sigs = sorted(
        {
            s
            for s in (*fixed_codecs.ALL_FIXED_V3_SIGNALS, timebase.PLASMA_IP_SIGNAL)
            if s != group5_tasks.GAS_VALVE_G5_SIGNAL
        }
    )

    sq_soft: dict[str, float] = {s: 0.0 for s in fixed_codecs.ALL_FIXED_V3_SIGNALS}
    sq_disc: dict[str, float] = {s: 0.0 for s in fixed_codecs.ALL_FIXED_V3_SIGNALS}
    sq_ref: dict[str, float] = {s: 0.0 for s in fixed_codecs.ALL_FIXED_V3_SIGNALS}
    n_pts: dict[str, int] = {s: 0 for s in fixed_codecs.ALL_FIXED_V3_SIGNALS}
    n_shots_eval = 0

    for shot in eval_shots:
        h5_path = cache_v1_dir / "shots" / f"{shot}.h5"
        if not h5_path.is_file():
            continue
        sd = cache.read_shot(h5_path, h5_sigs)
        grid, _ = timebase.shot_window_span(sd, ip_stats)
        if grid is None:
            continue
        w_t0 = float(grid["window_t0"])
        n_live = int(grid["n_live_frames"])
        n_shots_eval += 1

        sd_full = dict(sd)
        sd_full[group5_tasks.GAS_VALVE_G5_SIGNAL] = group5_tasks.load_g5_gas_valves_cached_signal(
            shot, zarr_root=zarr_root, level2_dir=level2_dir
        )

        codes, soft_w, _ = bundle.encode_frame_soft(
            sd_full, w_t0, n_live, padded_frames=n_live
        )
        fi_map: dict[str, np.ndarray] = {}
        truth_phys: dict[str, np.ndarray] = {}
        for sn in fixed_codecs.ALL_FIXED_V3_SIGNALS:
            cs = sd_full.get(sn)
            if cs is None or cs.values.shape[-1] == 0:
                continue
            fi = timebase.sample_frame_index(cs.values.shape[-1], cs.t0, cs.dt, w_t0)
            in_win = (fi >= 0) & (fi < n_live)
            if not in_win.any():
                continue
            fi_map[sn] = fi[in_win]
            if sn in all_stats:
                truth_phys[sn] = transform.to_physical(cs.values[..., in_win], all_stats[sn])
            else:
                truth_phys[sn] = cs.values[..., in_win].astype(np.float64)

        dec_soft = bundle.decode_soft_to_signals(
            codes, soft_w, sample_frames_by_signal=fi_map, n_frames=n_live
        )
        dec_disc = bundle.decode_codes_to_signals(
            codes, sample_frames_by_signal=fi_map, n_frames=n_live
        )
        for sn, true_x in truth_phys.items():
            pred_s = dec_soft[sn]
            pred_d = dec_disc[sn]
            ok = np.isfinite(true_x) & np.isfinite(pred_s) & np.isfinite(pred_d)
            if not ok.any():
                continue
            tm_sd = float(specs[sn].std) if float(specs[sn].std) > 0 else 1.0
            ds = (pred_s[ok] - true_x[ok]).astype(np.float64)
            dd = (pred_d[ok] - true_x[ok]).astype(np.float64)
            sq_soft[sn] += float((ds * ds).sum())
            sq_disc[sn] += float((dd * dd).sum())
            sq_ref[sn] += float(ok.sum()) * (tm_sd ** 2)
            n_pts[sn] += int(ok.sum())

    per_signal: dict[str, dict[str, float]] = {}
    soft_nrmses: list[float] = []
    disc_nrmses: list[float] = []
    for sn in fixed_codecs.ALL_FIXED_V3_SIGNALS:
        if n_pts[sn] > 0 and sq_ref[sn] > 0:
            s_nr = float(np.sqrt(sq_soft[sn] / sq_ref[sn]))
            d_nr = float(np.sqrt(sq_disc[sn] / sq_ref[sn]))
            per_signal[sn] = {
                "nrmse_soft_pair": s_nr,
                "nrmse_discrete": d_nr,
                "n_valid_samples": float(n_pts[sn]),
            }
            soft_nrmses.append(s_nr)
            disc_nrmses.append(d_nr)
        else:
            per_signal[sn] = {
                "nrmse_soft_pair": float("nan"),
                "nrmse_discrete": float("nan"),
                "n_valid_samples": 0.0,
            }

    return {
        "n_val_shots_evaluated": n_shots_eval,
        "mean_nrmse_soft_pair": float(np.mean(soft_nrmses)) if soft_nrmses else float("nan"),
        "mean_nrmse_discrete": float(np.mean(disc_nrmses)) if disc_nrmses else float("nan"),
        "max_nrmse_soft_pair": float(np.max(soft_nrmses)) if soft_nrmses else float("nan"),
        "per_signal": per_signal,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache-v1", type=Path, default=timebase.CACHE_V1_DEFAULT)
    ap.add_argument("--level1-act", type=Path, default=actuators.LEVEL1_ACT_DEFAULT)
    ap.add_argument("--level2", type=Path, default=actuators.LEVEL2_DEFAULT)
    ap.add_argument("--zarr-root", type=Path, default=mirnov_data_v3.DEFAULT_ZARR_ROOT)
    ap.add_argument("--tokeye-scores", type=Path, default=phase_a_codecs.DEFAULT_TOKEYE_SCORES_DIR)
    ap.add_argument("--out", type=Path, default=timebase.DEFAULT_CODECS_DIR)
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--fit-shots", type=int, default=2000)
    ap.add_argument("--mirnov-shots", type=int, default=400)
    ap.add_argument("--g5-stats-shots", type=int, default=0)
    ap.add_argument("--eval-shots", type=int, default=200)
    ap.add_argument("--max-train-shots", type=int, default=0)
    args = ap.parse_args(argv)

    splits = timebase.load_splits(args.cache_v1)
    train_shots = splits["train"]
    if args.max_train_shots > 0:
        train_shots = train_shots[: args.max_train_shots]
    val_shots = splits["val"]
    test_shots = splits["test"]
    assert set(train_shots).isdisjoint(set(val_shots) | set(test_shots))

    args.out.mkdir(parents=True, exist_ok=True)
    print(
        f"[v3_fit_m1] train={len(train_shots)}, val={len(val_shots)}, out={args.out}",
        flush=True,
    )

    # 1. Fit 5 ms Actuators v3 stats strictly on train split
    print("[v3_fit_m1] fitting 5 ms Actuators v3 global stats...", flush=True)
    act_stats = actuators.fit_actuator_stats(
        train_shots,
        val_shots=val_shots,
        test_shots=test_shots,
        level1_act_dir=args.level1_act,
        level2_dir=args.level2,
        cache_v1_dir=args.cache_v1,
        workers=args.workers,
    )
    act_stats.save(args.out)

    # 2. Fit 6 grouped Ordered-256 soft two-bin 5 ms fixed codecs
    print(f"[v3_fit_m1] fitting 6 Ordered-256 fixed codecs (max_shots={args.fit_shots})...", flush=True)
    bundle = fixed_codecs.fit_fixed_codec_bundle_v3(
        train_shots,
        val_shots=val_shots,
        test_shots=test_shots,
        cache_v1_dir=args.cache_v1,
        zarr_root=args.zarr_root,
        level2_dir=args.level2,
        max_shots=args.fit_shots,
    )
    bundle.save(args.out / "fixed_codecs")

    # 3. Fit 5 ms causal STFT Mirnov OMV & CC norm stats (stricter CC pickup < 0.05)
    print(f"[v3_fit_m1] fitting 5 ms Mirnov norm stats (max_shots={args.mirnov_shots})...", flush=True)
    tokeye_audit = phase_a_codecs.load_tokeye_audit(args.tokeye_scores)
    m_shots = _select_shots(train_shots, args.mirnov_shots, seed=0)
    ip_stats = transform.load_stats(args.cache_v1 / "stats.npz")[timebase.PLASMA_IP_SIGNAL]
    plasma_ranges: dict[int, tuple[float, int]] = {}
    for s in m_shots:
        h5_path = args.cache_v1 / "shots" / f"{s}.h5"
        if not h5_path.is_file():
            continue
        sd = cache.read_shot(h5_path, [timebase.PLASMA_IP_SIGNAL])
        grid, _ = timebase.shot_window_span(sd, ip_stats)
        if grid is not None:
            plasma_ranges[s] = (float(grid["window_t0"]), int(grid["n_live_frames"]))

    mirnov_stats = {
        mod: mirnov_data_v3.fit_mirnov_norm_stats_v3(
            train_shots if mod == "mirnov_cc" else m_shots,
            mod,
            val_shots=val_shots,
            test_shots=test_shots,
            zarr_root=args.zarr_root,
            plasma_ranges=plasma_ranges if mod != "mirnov_cc" else None,
            max_shots=args.mirnov_shots,
            tokeye_audit=tokeye_audit.get(mod) if mod == "mirnov_cc" else None,
        )
        for mod in ("mirnov_omv", "mirnov_cc")
    }
    mirnov_data_v3.save_mirnov_norm_stats(mirnov_stats, args.out)

    # 4. Fit GenToka Group 5 train-split global target stds
    print("[v3_fit_m1] fitting Group 5 train-split target stds...", flush=True)
    g5_stats = group5_tasks.fit_group5_target_stats(
        train_shots,
        val_shots=val_shots,
        test_shots=test_shots,
        cache_v1_dir=args.cache_v1,
        zarr_root=args.zarr_root,
        level2_dir=args.level2,
        max_shots=args.g5_stats_shots,
    )
    g5_stats.save(args.out / "group5_target_stats.json")

    # 5. Evaluate Ordered-256 fixed codecs on val
    print(f"[v3_fit_m1] evaluating Ordered-256 fixed codecs on {args.eval_shots} val shots...", flush=True)
    val_eval = _evaluate_fixed_codecs_v3(
        bundle,
        val_shots,
        args.cache_v1,
        args.zarr_root,
        args.level2,
        max_eval_shots=args.eval_shots,
    )

    report = {
        "schema_version": "mast_v3_m1_report_v1",
        "dt_s": timebase.DT_FRAME_S,
        "splits": {k: len(v) for k, v in splits.items()},
        "actuators": {
            "dim": act_stats.dim,
            "n_train_shots": act_stats.n_train_shots,
            "zero_valid_channels": [
                act_stats.channel_names[i]
                for i in range(act_stats.dim)
                if act_stats.n_valid_frames[i] == 0
            ],
        },
        "fixed_codecs": {
            "n_tokens": bundle.n_tokens(),
            "total_tokens": sum(bundle.n_tokens().values()),
            "val_eval": val_eval,
        },
        "mirnov_norm_stats": {
            mod: {
                "raw_mean": st["raw_mean"],
                "raw_std": st["raw_std"],
                "clipped_floor_frac": st["clipped_floor_frac"],
                "n_shots_used": st["n_shots_used"],
                "n_windows_used": st["n_windows_used"],
                **({"campaign_gain": st["campaign_gain"]} if "campaign_gain" in st else {}),
            }
            for mod, st in mirnov_stats.items()
        },
        "group5_target_stats": g5_stats.to_dict(),
    }
    report_path = args.out / "m1_fit_report_v3.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"[v3_fit_m1] DONE: fixed_soft_nrmse={val_eval['mean_nrmse_soft_pair']:.5f} "
        f"(discrete={val_eval['mean_nrmse_discrete']:.5f}) -> {report_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
