#!/usr/bin/env python3
"""Train the lightweight 5 ms monochrome ELM/filament camera FSQ codec (``rbb_camera``, 16 tok/f) for v4_fpp.

Extracts 5 ms nearest-bin-center ``level1/<shot>.zarr/rbb`` grayscale frames resized to ``64x64``
with log1p dynamic-range compression in ``[0, 1]``, strictly using train/val splits (zero ``test``
leakage), and trains ``RBB5msCodec`` (``4x4 = 16`` FSQ[8,5,5,5] tokens/frame).

Example (1 GPU, ~6 min wall time):
    CUDA_VISIBLE_DEVICES=0 bash scripts/mast/py.sh scripts/mast/v4_fpp_train_rbb_codec.py \\
        --steps 8000 --batch-size 64 --max-frames 60000 --workers 16
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing
import sys
import time
from pathlib import Path

import numpy as np
import torch

from tokamak_foundation_model.ignite.mast.v4 import codecs_v4, fpp_v4, rbb_codec_v4, timebase_v4


def _extract_rbb_shot_worker(
    args: tuple[int, str, str, str, int, int, int, int],
) -> tuple[int, np.ndarray | None]:
    shot_id, v4_cdir_str, l1_str, l2_str, height, width, frames_per_shot, seed = args
    w_t0: float | None = None
    n_live: int | None = None
    v4_pt = Path(v4_cdir_str) / f"{shot_id}.pt"
    if v4_pt.is_file():
        try:
            entry = torch.load(v4_pt, map_location="cpu", weights_only=False)
            w_t0 = float(entry["t0_s"])
            n_live = int(entry.get("n_live", entry["n_frames"]))
        except Exception:
            w_t0 = None
    if w_t0 is None or n_live is None:
        w_t0, n_live = codecs_v4._resolve_shot_window_t0_nlive(
            shot_id, cache_v1_dir=timebase_v4.CACHE_V1_DEFAULT, level2_dir=l2_str, all_stats=None
        )
    if w_t0 is None or n_live is None or n_live <= 0:
        return shot_id, None

    loaded = rbb_codec_v4.load_rbb_frames_5ms(
        shot_id, w_t0, n_live, level1_dir=l1_str, height=height, width=width
    )
    if loaded is None:
        return shot_id, None
    frames, valid = loaded
    v_idx = np.flatnonzero(valid)
    if v_idx.size == 0:
        return shot_id, None

    rng = np.random.default_rng(int(seed) + int(shot_id))
    k = min(int(frames_per_shot), int(v_idx.size))
    pick = np.sort(rng.choice(v_idx, size=k, replace=False))
    return shot_id, frames[pick].astype(np.float32)


def extract_rbb_frame_pool(
    shots: list[int],
    *,
    v4_cache_dir: Path,
    level1_dir: Path,
    level2_dir: Path,
    height: int = rbb_codec_v4.RBB_HEIGHT,
    width: int = rbb_codec_v4.RBB_WIDTH,
    frames_per_shot: int = 16,
    max_shots: int = 0,
    max_frames: int = 60_000,
    workers: int = 16,
    seed: int = 0,
) -> tuple[torch.Tensor, list[int]]:
    rng = np.random.default_rng(seed)
    pool = list(shots)
    rng.shuffle(pool)
    if max_shots > 0:
        pool = pool[:max_shots]
    elif max_frames > 0:
        est_shots = max(600, int((max_frames / max(1, frames_per_shot)) * 2.0))
        pool = pool[:est_shots]

    jobs = [
        (int(s), str(v4_cache_dir), str(level1_dir), str(level2_dir), int(height), int(width), int(frames_per_shot), int(seed))
        for s in pool
    ]
    chunks: list[np.ndarray] = []
    used: list[int] = []
    n_tot = 0
    t0 = time.time()

    if workers <= 1 or len(jobs) <= 1:
        for sid, arr in map(_extract_rbb_shot_worker, jobs):
            if arr is None:
                continue
            used.append(sid)
            chunks.append(arr)
            n_tot += int(arr.shape[0])
            if max_frames > 0 and n_tot >= max_frames:
                break
    else:
        ctx = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=min(int(workers), len(jobs)), mp_context=ctx
        ) as ex:
            for sid, arr in ex.map(_extract_rbb_shot_worker, jobs, chunksize=16):
                if arr is None:
                    continue
                used.append(sid)
                chunks.append(arr)
                n_tot += int(arr.shape[0])
                if max_frames > 0 and n_tot >= max_frames:
                    break

    if not chunks:
        raise RuntimeError("No valid level1/rbb frames extracted!")
    cat = np.concatenate(chunks, axis=0)
    if max_frames > 0 and cat.shape[0] > max_frames:
        cat = cat[:max_frames]
    print(
        f"[v4_fpp_train_rbb] extracted {cat.shape[0]} frames ({tuple(cat.shape)}) from {len(used)} shots in {time.time() - t0:.1f}s",
        flush=True,
    )
    return torch.from_numpy(cat), used


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--v4-cache-dir", type=Path, default=timebase_v4.DEFAULT_V4_CACHE_DIR)
    ap.add_argument("--cache-v1", type=Path, default=timebase_v4.CACHE_V1_DEFAULT)
    ap.add_argument("--level1", type=Path, default=timebase_v4.LEVEL1_DEFAULT)
    ap.add_argument("--level2", type=Path, default=timebase_v4.LEVEL2_DEFAULT)
    ap.add_argument("--out", type=Path, default=fpp_v4.DEFAULT_V4_FPP_CODECS_DIR / "rbb")
    ap.add_argument("--height", type=int, default=rbb_codec_v4.RBB_HEIGHT)
    ap.add_argument("--width", type=int, default=rbb_codec_v4.RBB_WIDTH)
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--enc-depth", type=int, default=4)
    ap.add_argument("--dec-depth", type=int, default=4)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--frames-per-shot", type=int, default=16)
    ap.add_argument("--max-frames", type=int, default=60_000)
    ap.add_argument("--max-train-shots", type=int, default=0)
    ap.add_argument("--val-frames", type=int, default=1024)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    return ap


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    args = build_parser().parse_args(argv)

    splits = timebase_v4.load_splits_v4(args.cache_v1, level2_dir=args.level2, include_extra_l2=True)
    train_shots = list(splits["train"])
    val_shots = list(splits["val"])
    test_set = set(splits["test"])
    assert set(train_shots).isdisjoint(test_set)
    assert set(val_shots).isdisjoint(test_set)

    tr_frames, tr_used = extract_rbb_frame_pool(
        train_shots,
        v4_cache_dir=args.v4_cache_dir,
        level1_dir=args.level1,
        level2_dir=args.level2,
        height=args.height,
        width=args.width,
        frames_per_shot=args.frames_per_shot,
        max_shots=args.max_train_shots,
        max_frames=args.max_frames,
        workers=args.workers,
        seed=args.seed,
    )
    assert set(tr_used).isdisjoint(test_set)

    va_frames, va_used = extract_rbb_frame_pool(
        val_shots,
        v4_cache_dir=args.v4_cache_dir,
        level1_dir=args.level1,
        level2_dir=args.level2,
        height=args.height,
        width=args.width,
        frames_per_shot=6,
        max_shots=min(300, len(val_shots)),
        max_frames=args.val_frames,
        workers=max(1, min(16, args.workers)),
        seed=args.seed + 777,
    )
    assert set(va_used).isdisjoint(test_set)

    cfg = rbb_codec_v4.RBBCodecConfig(
        height=int(args.height),
        width=int(args.width),
        d_model=int(args.d_model),
        enc_depth=int(args.enc_depth),
        dec_depth=int(args.dec_depth),
        heads=int(args.heads),
    )
    summary = rbb_codec_v4.train_rbb_codec_5ms(
        cfg,
        tr_frames,
        va_frames,
        out_dir=args.out,
        steps=args.steps,
        batch_size=args.batch_size,
        eval_every=args.eval_every,
        lr=args.lr,
        seed=args.seed,
        device=args.device,
    )
    summary["train_shots_count"] = len(tr_used)
    summary["val_shots_count"] = len(va_used)
    (args.out / "gate.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"[v4_fpp_train_rbb] DONE: psnr={summary.get('val_psnr'):.2f}dB "
        f"ssim={summary.get('val_ssim'):.4f} codes={summary.get('n_distinct_codes')}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
