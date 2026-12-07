"""Train the single new v4 5 ms Arm-B FastTS5msCodec for 18-ch sxr_tangential (500 kHz -> 50 kHz boxcar)."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tokamak_foundation_model.ignite.mast.v3 import fastts_data_v3, phase_a_codecs
from tokamak_foundation_model.ignite.mast.v4 import codecs_v4, timebase_v4


def _extract_shot_worker(
    args: tuple[int, str, str, str, np.ndarray, np.ndarray, np.ndarray | None, float, int, int],
) -> tuple[int, list[np.ndarray], list[np.ndarray]]:
    shot_id, l2_str, zarr_str, v1_str, mu, sd, asinh_sc, clip_z, seqs_per_shot, seed = args
    norm_stats = codecs_v4.SxrTangentialNormStats(
        mean=mu, std=sd, n_train_shots=0, asinh_scale=asinh_sc, clip_z=clip_z
    )
    w_t0, n_live = codecs_v4._resolve_shot_window_t0_nlive(
        shot_id, cache_v1_dir=v1_str, level2_dir=l2_str, all_stats=None
    )
    seq_f = fastts_data_v3.FASTTS_SEQ_FRAMES_25MS
    if w_t0 is None or n_live is None or n_live < seq_f:
        return shot_id, [], []
    loaded = codecs_v4.load_sxr_tangential_50khz(
        shot_id, level2_dir=l2_str, zarr_root=zarr_str, norm_stats=norm_stats
    )
    if loaded is None:
        return shot_id, [], []
    vals_50k, sig_t0, sig_dt = loaded
    frames, vmask = fastts_data_v3.extract_fastts_frames_5ms(
        vals_50k, sig_t0, sig_dt, w_t0, n_live
    )
    ch_live = codecs_v4.compute_sxr_tangential_liveness(frames, vmask)
    if not bool(ch_live.any()):
        return shot_id, [], []

    live_idx = np.flatnonzero(ch_live)
    f_ok = vmask[:, live_idx, :].any(axis=(1, 2))
    cand_starts = [
        f0 for f0 in range(0, n_live - seq_f + 1) if bool(f_ok[f0 : f0 + seq_f].all())
    ]
    if not cand_starts:
        return shot_id, [], []

    rng = np.random.default_rng(seed + shot_id)
    k_pick = min(int(seqs_per_shot), len(cand_starts))
    picked = rng.choice(cand_starts, size=k_pick, replace=False)
    seqs: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    ch_f32 = ch_live.astype(np.float32)
    for f0 in picked:
        seg = frames[f0 : f0 + seq_f]  # (5, 18, 250)
        seqs.append(seg.astype(np.float32))
        masks.append(ch_f32)
    return shot_id, seqs, masks


def _extract_sxr_tangential_5f_pool(
    shots: list[int],
    *,
    level2_dir: Path,
    zarr_root: Path,
    cache_v1_dir: Path,
    norm_stats: codecs_v4.SxrTangentialNormStats,
    seqs_per_shot: int = 8,
    max_shots: int = 0,
    max_seqs: int = 35_000,
    workers: int = 32,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    """Extract 5-frame (25 ms, 1250-sample @ 50 kHz) training sequences for ``sxr_tangential``."""
    rng = np.random.default_rng(seed)
    pool_shots = list(shots)
    rng.shuffle(pool_shots)
    if max_shots > 0:
        pool_shots = pool_shots[:max_shots]
    elif max_seqs > 0:
        # Cap candidate shots generously (2x needed) so parallel map finishes quickly
        est_needed = max(500, int((max_seqs / max(1, seqs_per_shot)) * 1.8))
        pool_shots = pool_shots[:est_needed]

    jobs = [
        (
            int(s),
            str(level2_dir),
            str(zarr_root),
            str(cache_v1_dir),
            norm_stats.mean,
            norm_stats.std,
            norm_stats.asinh_scale,
            float(norm_stats.clip_z),
            int(seqs_per_shot),
            int(seed),
        )
        for s in pool_shots
    ]

    seqs: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    used: list[int] = []

    t0 = time.time()
    if workers <= 1 or len(jobs) <= 1:
        iterator: Any = map(_extract_shot_worker, jobs)
        for s_id, s_list, m_list in iterator:
            if not s_list:
                continue
            used.append(s_id)
            seqs.extend(s_list)
            masks.extend(m_list)
            if max_seqs > 0 and len(seqs) >= max_seqs:
                break
    else:
        ctx = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=min(int(workers), len(jobs)), mp_context=ctx
        ) as ex:
            for s_id, s_list, m_list in ex.map(_extract_shot_worker, jobs, chunksize=16):
                if not s_list:
                    continue
                used.append(s_id)
                seqs.extend(s_list)
                masks.extend(m_list)
                if max_seqs > 0 and len(seqs) >= max_seqs:
                    break

    if not seqs:
        raise RuntimeError("No valid sxr_tangential 5-frame sequences extracted")
    if max_seqs > 0 and len(seqs) > max_seqs:
        seqs = seqs[:max_seqs]
        masks = masks[:max_seqs]
    print(
        f"[v4_train_sxr_tangential] extracted {len(seqs)} seqs from {len(used)} shots in {time.time() - t0:.1f}s",
        flush=True,
    )
    return (
        torch.from_numpy(np.stack(seqs, axis=0)),
        torch.from_numpy(np.stack(masks, axis=0)),
        used,
    )


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    torch.set_num_threads(4)

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache-v1", type=Path, default=timebase_v4.CACHE_V1_DEFAULT)
    ap.add_argument("--zarr-root", type=Path, default=timebase_v4.TOKAMARK_ZARR_DEFAULT)
    ap.add_argument("--level2", type=Path, default=timebase_v4.LEVEL2_DEFAULT)
    ap.add_argument("--v4-codecs", type=Path, default=timebase_v4.DEFAULT_V4_CODECS_DIR)
    ap.add_argument("--out", type=Path, default=timebase_v4.DEFAULT_V4_CODECS_DIR / "sxr_tangential")
    ap.add_argument("--steps", type=int, default=10_000)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seqs-per-shot", type=int, default=8)
    ap.add_argument("--max-seqs", type=int, default=35_000)
    ap.add_argument("--max-train-shots", type=int, default=0)
    ap.add_argument("--val-seqs", type=int, default=192)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)

    splits = timebase_v4.load_splits_v4(args.cache_v1, level2_dir=args.level2, include_extra_l2=True)
    train_shots = list(splits["train"])
    val_shots = list(splits["val"])
    test_set = set(splits["test"])
    assert set(train_shots).isdisjoint(test_set)
    assert set(val_shots).isdisjoint(test_set)

    stats_path = args.v4_codecs / "sxr_tangential_stats.json"
    if stats_path.is_file():
        norm_stats = codecs_v4.SxrTangentialNormStats.load(stats_path)
    else:
        norm_stats = codecs_v4.fit_sxr_tangential_norm_stats(
            train_shots,
            val_shots=val_shots,
            test_shots=splits["test"],
            level2_dir=args.level2,
            zarr_root=args.zarr_root,
        )
        norm_stats.save(stats_path)

    cfg = codecs_v4.default_sxr_tangential_config_5ms()
    print(
        f"[v4_train_sxr_tangential] extracting 5-frame 50 kHz sequences (workers={args.workers}, device={args.device})...",
        flush=True,
    )
    tr_seqs, tr_masks, tr_used = _extract_sxr_tangential_5f_pool(
        train_shots,
        level2_dir=args.level2,
        zarr_root=args.zarr_root,
        cache_v1_dir=args.cache_v1,
        norm_stats=norm_stats,
        seqs_per_shot=args.seqs_per_shot,
        max_shots=args.max_train_shots,
        max_seqs=args.max_seqs,
        workers=args.workers,
        seed=args.seed,
    )
    assert set(tr_used).isdisjoint(test_set)

    val_seqs, val_masks, val_used = _extract_sxr_tangential_5f_pool(
        val_shots,
        level2_dir=args.level2,
        zarr_root=args.zarr_root,
        cache_v1_dir=args.cache_v1,
        norm_stats=norm_stats,
        seqs_per_shot=2,
        max_shots=min(250, len(val_shots)),
        max_seqs=args.val_seqs,
        workers=max(1, min(16, args.workers)),
        seed=args.seed + 777,
    )
    assert set(val_used).isdisjoint(test_set)
    print(
        f"[v4_train_sxr_tangential] train={tuple(tr_seqs.shape)} ({len(tr_used)} shots), "
        f"val={tuple(val_seqs.shape)} ({len(val_used)} shots)",
        flush=True,
    )

    ds = phase_a_codecs.FastTS5msSeqDataset(tr_seqs, tr_masks)
    summary = phase_a_codecs.train_fastts_v3(
        cfg,
        ds,
        val_seqs,
        val_masks,
        modality="sxr_tangential",
        out_dir=args.out,
        steps=args.steps,
        batch_size=args.batch_size,
        eval_every=args.eval_every,
        lr=args.lr,
        seed=args.seed,
        device=args.device,
    )
    summary["train_shots_count"] = len(tr_used)
    summary["val_shots_count"] = len(val_used)
    (args.out / "gate.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        f"[v4_train_sxr_tangential] DONE: ncode={summary.get('n_distinct_codes')} "
        f"nrmse={summary.get('fastts_nrmse'):.4f} corr={summary.get('waveform_corr'):.4f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
