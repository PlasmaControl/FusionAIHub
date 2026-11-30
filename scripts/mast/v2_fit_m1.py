"""Fit and persist M1 artifacts (Actuators v2, 5 grouped fixed codecs, Mirnov norm stats)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from tokamak_foundation_model.ignite.mast import cache, registry, transform
from tokamak_foundation_model.ignite.mast.v2 import (
    actuators,
    fixed_codecs,
    mirnov_data,
    timebase,
)


def _select_shots(shots: list[int], n: int, seed: int = 0) -> list[int]:
    if n <= 0 or len(shots) <= n:
        return list(shots)
    rng = np.random.default_rng(seed)
    return sorted(int(s) for s in rng.choice(shots, size=n, replace=False))


def _evaluate_fixed_codecs(
    bundle: fixed_codecs.FixedCodecBundle,
    val_shots: list[int],
    cache_v1_dir: Path,
    *,
    max_eval_shots: int = 200,
) -> dict[str, Any]:
    """Compute per-signal validation roundtrip NRMSE (TokaMark units & physical std units)."""
    all_stats = transform.load_stats(cache_v1_dir / "stats.npz")
    specs = {s.name: s for s in registry.all_signals()}
    ip_stats = all_stats[timebase.PLASMA_IP_SIGNAL]
    eval_shots = _select_shots(val_shots, max_eval_shots, seed=1)

    sq_err: dict[str, float] = {s: 0.0 for s in fixed_codecs.ALL_FIXED_SIGNALS}
    sq_ref_phys: dict[str, float] = {s: 0.0 for s in fixed_codecs.ALL_FIXED_SIGNALS}
    n_pts: dict[str, int] = {s: 0 for s in fixed_codecs.ALL_FIXED_SIGNALS}
    shot_nrmses: dict[str, list[float]] = {s: [] for s in fixed_codecs.ALL_FIXED_SIGNALS}
    n_shots_eval = 0

    read_names = list(fixed_codecs.ALL_FIXED_SIGNALS)
    if timebase.PLASMA_IP_SIGNAL not in read_names:
        read_names.append(timebase.PLASMA_IP_SIGNAL)

    for shot in eval_shots:
        h5_path = cache_v1_dir / "shots" / f"{shot}.h5"
        if not h5_path.is_file():
            continue
        sd = cache.read_shot(h5_path, read_names)
        grid, _ = timebase.plasma_frame_range_25ms(sd, ip_stats)
        if grid is None:
            continue
        w_t0 = float(grid["window_t0"])
        n_live = int(grid["n_live_frames"])
        n_shots_eval += 1

        codes, _ = bundle.encode_frame(sd, w_t0, n_live, padded_frames=n_live)
        fi_map: dict[str, np.ndarray] = {}
        truth_phys: dict[str, np.ndarray] = {}
        for sn in fixed_codecs.ALL_FIXED_SIGNALS:
            cs = sd.get(sn)
            if cs is None or cs.values.shape[-1] == 0:
                continue
            fi = timebase.sample_frame_index(cs.values.shape[-1], cs.t0, cs.dt, w_t0)
            in_win = (fi >= 0) & (fi < n_live)
            if not in_win.any():
                continue
            fi_map[sn] = fi[in_win]
            truth_phys[sn] = transform.to_physical(
                cs.values[..., in_win], all_stats[sn]
            )

        dec = bundle.decode_to_signals(
            codes, sample_frames_by_signal=fi_map, n_frames=n_live
        )
        for sn, true_x in truth_phys.items():
            pred_x = dec[sn]
            ok = np.isfinite(true_x) & np.isfinite(pred_x)
            if not ok.any():
                continue
            diff = (pred_x[ok] - true_x[ok]).astype(np.float64)
            s_sq = float((diff * diff).sum())
            sq_err[sn] += s_sq
            # Global TokaMark signal std normalization
            tm_sd = float(specs[sn].std) if float(specs[sn].std) > 0 else 1.0
            sq_ref_phys[sn] += float(ok.sum()) * (tm_sd ** 2)
            n_pts[sn] += int(ok.sum())
            shot_nrmses[sn].append(float(np.sqrt(s_sq / float(ok.sum())) / tm_sd))

    per_signal: dict[str, dict[str, float]] = {}
    nrmses: list[float] = []
    med_nrmses: list[float] = []
    for sn in fixed_codecs.ALL_FIXED_SIGNALS:
        if n_pts[sn] > 0 and sq_ref_phys[sn] > 0:
            rmse = float(np.sqrt(sq_err[sn] / n_pts[sn]))
            tm_nrmse = float(np.sqrt(sq_err[sn] / sq_ref_phys[sn]))
            s_arr = np.asarray(shot_nrmses[sn], dtype=np.float64)
            med_s = float(np.median(s_arr)) if s_arr.size else float("nan")
            p90_s = float(np.percentile(s_arr, 90)) if s_arr.size else float("nan")
            per_signal[sn] = {
                "rmse_phys": rmse,
                "nrmse_tokamark_std": tm_nrmse,
                "median_shot_nrmse_tokamark_std": med_s,
                "p90_shot_nrmse_tokamark_std": p90_s,
                "n_valid_samples": float(n_pts[sn]),
            }
            nrmses.append(tm_nrmse)
            if np.isfinite(med_s):
                med_nrmses.append(med_s)
        else:
            per_signal[sn] = {
                "rmse_phys": float("nan"),
                "nrmse_tokamark_std": float("nan"),
                "median_shot_nrmse_tokamark_std": float("nan"),
                "p90_shot_nrmse_tokamark_std": float("nan"),
                "n_valid_samples": 0.0,
            }

    return {
        "n_val_shots_evaluated": n_shots_eval,
        "mean_nrmse_tokamark_std": float(np.mean(nrmses)) if nrmses else float("nan"),
        "mean_median_shot_nrmse_tokamark_std": (
            float(np.mean(med_nrmses)) if med_nrmses else float("nan")
        ),
        "max_nrmse_tokamark_std": float(np.max(nrmses)) if nrmses else float("nan"),
        "per_signal": per_signal,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache-v1", type=Path, default=timebase.CACHE_V1_DEFAULT)
    ap.add_argument("--level1-act", type=Path, default=actuators.LEVEL1_ACT_DEFAULT)
    ap.add_argument("--level2", type=Path, default=actuators.LEVEL2_DEFAULT)
    ap.add_argument("--zarr-root", type=Path, default=mirnov_data.DEFAULT_ZARR_ROOT)
    ap.add_argument("--out", type=Path, default=Path("/models/intermediate/mast/v2_25ms/codecs"))
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--fit-shots", type=int, default=2000)
    ap.add_argument("--mirnov-shots", type=int, default=400)
    ap.add_argument("--eval-shots", type=int, default=200)
    ap.add_argument("--max-train-shots", type=int, default=0)
    ap.add_argument(
        "--refit-mirnov-cc-only",
        action="store_true",
        help="Refit ONLY mirnov_cc norm stats (with TokEye cls=='ok' filter & <20k campaign gain), preserving mirnov_omv verbatim.",
    )
    args = ap.parse_args(argv)

    splits = timebase.load_splits(args.cache_v1)
    train_shots = splits["train"]
    if args.max_train_shots > 0:
        train_shots = train_shots[: args.max_train_shots]
    val_shots = splits["val"]

    args.out.mkdir(parents=True, exist_ok=True)
    if args.refit_mirnov_cc_only:
        from tokamak_foundation_model.ignite.mast.v2 import phase_a_codecs

        existing = mirnov_data.load_mirnov_norm_stats(args.out)
        if "mirnov_omv" not in existing:
            raise RuntimeError(f"--refit-mirnov-cc-only requires existing mirnov_omv stats in {args.out}")
        omv_before = {
            k: np.asarray(existing["mirnov_omv"][k], dtype=np.float64).copy()
            for k in ("raw_mean", "raw_std", "logpow_freq_mean", "logpow_freq_std")
        }
        tokeye_audit = phase_a_codecs.load_tokeye_audit()["mirnov_cc"]
        ok_cc_train = [
            s
            for s in train_shots
            if (s in tokeye_audit)
            and any(bool(b) for b in tokeye_audit[s].get("probe_ok", [True, True, True]))
        ]
        m_shots = _select_shots(ok_cc_train, args.mirnov_shots, seed=0)
        ip_stats = transform.load_stats(args.cache_v1 / "stats.npz")[timebase.PLASMA_IP_SIGNAL]
        plasma_ranges: dict[int, tuple[float, int]] = {}
        for s in m_shots:
            h5_path = args.cache_v1 / "shots" / f"{s}.h5"
            if not h5_path.is_file():
                continue
            sd = cache.read_shot(h5_path, [timebase.PLASMA_IP_SIGNAL])
            grid, _ = timebase.plasma_frame_range_25ms(sd, ip_stats)
            if grid is not None:
                plasma_ranges[s] = (float(grid["window_t0"]), int(grid["n_live_frames"]))

        print(
            f"[v2_fit_m1] refitting ONLY mirnov_cc norm stats (selected={len(m_shots)} ok train shots)...",
            flush=True,
        )
        new_cc = mirnov_data.fit_mirnov_norm_stats(
            m_shots,
            "mirnov_cc",
            zarr_root=args.zarr_root,
            plasma_ranges=plasma_ranges,
            max_shots=args.mirnov_shots,
            tokeye_audit=tokeye_audit,
        )
        mirnov_data.save_mirnov_norm_stats(
            {"mirnov_omv": existing["mirnov_omv"], "mirnov_cc": new_cc},
            args.out,
        )
        reloaded = mirnov_data.load_mirnov_norm_stats(args.out)
        for k, arr_before in omv_before.items():
            arr_after = np.asarray(reloaded["mirnov_omv"][k], dtype=np.float64)
            assert np.array_equal(arr_before, arr_after), f"mirnov_omv::{k} changed!"
        lp_std = np.asarray(new_cc["logpow_freq_std"], dtype=np.float64)
        print(
            f"[v2_fit_m1] mirnov_cc refit DONE: shots={new_cc['n_shots_used']} "
            f"wins={new_cc['n_windows_used']} campaign_gain={new_cc['campaign_gain']:.4f} "
            f"shot_lt={new_cc['campaign_gain_shot_lt']} "
            f"lp_std_med={[round(float(np.median(lp_std[c])), 4) for c in range(3)]} "
            f"clipped_floor_frac={new_cc['clipped_floor_frac']:.6g}",
            flush=True,
        )
        return 0

    print(
        f"[v2_fit_m1] train={len(train_shots)}, val={len(val_shots)}, out={args.out}",
        flush=True,
    )

    # 1. Fit Actuators v2 global stats across training shots
    print("[v2_fit_m1] fitting Actuators v2 global stats...", flush=True)
    act_stats = actuators.fit_actuator_stats(
        train_shots,
        level1_act_dir=args.level1_act,
        level2_dir=args.level2,
        cache_v1_dir=args.cache_v1,
        workers=args.workers,
    )
    act_stats.save(args.out)

    # 2. Fit 5 grouped 25 ms fixed codecs
    print(f"[v2_fit_m1] fitting 5 grouped fixed codecs (max_shots={args.fit_shots})...", flush=True)
    bundle = fixed_codecs.fit_fixed_codec_bundle(
        train_shots,
        cache_v1_dir=args.cache_v1,
        max_shots=args.fit_shots,
    )
    bundle.save(args.out / "fixed_codecs")

    # 3. Fit Mirnov OMV & CC normalization stats (post-raw-std STFT space)
    print(f"[v2_fit_m1] fitting Mirnov norm stats (max_shots={args.mirnov_shots})...", flush=True)
    # Precompute plasma ranges for selected Mirnov shots so windows sit inside plasma
    m_shots = _select_shots(train_shots, args.mirnov_shots, seed=0)
    ip_stats = transform.load_stats(args.cache_v1 / "stats.npz")[timebase.PLASMA_IP_SIGNAL]
    plasma_ranges: dict[int, tuple[float, int]] = {}
    for s in m_shots:
        h5_path = args.cache_v1 / "shots" / f"{s}.h5"
        if not h5_path.is_file():
            continue
        sd = cache.read_shot(h5_path, [timebase.PLASMA_IP_SIGNAL])
        grid, _ = timebase.plasma_frame_range_25ms(sd, ip_stats)
        if grid is not None:
            plasma_ranges[s] = (float(grid["window_t0"]), int(grid["n_live_frames"]))

    mirnov_stats = {
        mod: mirnov_data.fit_mirnov_norm_stats(
            m_shots,
            mod,
            zarr_root=args.zarr_root,
            plasma_ranges=plasma_ranges,
            max_shots=args.mirnov_shots,
        )
        for mod in ("mirnov_omv", "mirnov_cc")
    }
    mirnov_data.save_mirnov_norm_stats(mirnov_stats, args.out)

    # 4. Evaluate fixed codecs on validation shots
    print(f"[v2_fit_m1] evaluating fixed codecs on {args.eval_shots} val shots...", flush=True)
    val_eval = _evaluate_fixed_codecs(
        bundle, val_shots, args.cache_v1, max_eval_shots=args.eval_shots
    )

    report = {
        "splits": {k: len(v) for k, v in splits.items()},
        "actuators": {
            "dim": act_stats.dim,
            "n_train_shots": act_stats.n_train_shots,
            "n_valid_frames_by_group": {
                g: int(act_stats.n_valid_frames[sl].min())
                for g, sl in actuators._GROUP_SLICES.items()
            },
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
            }
            for mod, st in mirnov_stats.items()
        },
    }
    report_path = args.out / "m1_fit_report.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(f"[v2_fit_m1] done. Report -> {report_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
