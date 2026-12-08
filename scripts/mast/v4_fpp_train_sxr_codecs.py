#!/usr/bin/env python3
"""Train per-frame physical-Volt RMS level-factorized 5 ms SXR FSQ codecs (sxr_upper / sxr_lower) for v4_fpp.

Eliminates the v3 ``asinh``/``sinh`` Jensen amplitude overshoot by training ``FastTS5msCodec`` on
zero-mean, unit-RMS physical-Volt 5 ms frames (10 tok/f, ``FSQ[8,5,5,5]``), paired with physical
``sxr_level_stats`` (``[mean_V, log10_rms_V]``) for linear physical reconstruction.

Example (2 GPUs in parallel, ~10 min wall time):
    CUDA_VISIBLE_DEVICES=0 bash scripts/mast/py.sh scripts/mast/v4_fpp_train_sxr_codecs.py --modality sxr_upper
    CUDA_VISIBLE_DEVICES=1 bash scripts/mast/py.sh scripts/mast/v4_fpp_train_sxr_codecs.py --modality sxr_lower
"""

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

from tokamak_foundation_model.ignite.mast import transform
from tokamak_foundation_model.ignite.mast.v3 import fastts_data_v3, phase_a_codecs
from tokamak_foundation_model.ignite.mast.v4 import codecs_v4, fpp_v4, timebase_v4


def _extract_sxr_rms_worker(
    args: tuple[int, str, str, str, str, str, int, int],
) -> tuple[int, list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    shot_id, modality, v4_cdir_str, v1_str, zarr_str, l2_str, seqs_per_shot, seed = args
    seq_f = fastts_data_v3.FASTTS_SEQ_FRAMES_25MS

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
        stats_npz = Path(v1_str) / "stats.npz"
        st = transform.load_stats(stats_npz) if stats_npz.is_file() else {}
        w_t0, n_live = codecs_v4._resolve_shot_window_t0_nlive(
            shot_id, cache_v1_dir=v1_str, level2_dir=l2_str, all_stats=st
        )
    if w_t0 is None or n_live is None or n_live < seq_f:
        return shot_id, [], [], []

    loaded = fpp_v4.load_sxr_physical_50khz_frames(
        shot_id,
        modality,
        w_t0,
        n_live,
        cache_v1_dir=v1_str,
        zarr_root=zarr_str,
        level2_dir=l2_str,
    )
    if loaded is None:
        return shot_id, [], [], []
    phys_frames, vmask, ch_live = loaded
    if not bool(ch_live.any()):
        return shot_id, [], [], []

    shape_frames, level_stats = fpp_v4.factorize_sxr_frames_rms(phys_frames, vmask, ch_live)
    live_idx = np.flatnonzero(ch_live)
    f_ok = vmask[:, live_idx, :].any(axis=(1, 2)) & np.isfinite(level_stats).all(axis=1)
    cand_starts = [
        f0 for f0 in range(0, n_live - seq_f + 1) if bool(f_ok[f0 : f0 + seq_f].all())
    ]
    if not cand_starts:
        return shot_id, [], [], []

    rng = np.random.default_rng(int(seed) + int(shot_id))
    k_pick = min(int(seqs_per_shot), len(cand_starts))
    picked = rng.choice(cand_starts, size=k_pick, replace=False)

    seqs: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    lvls: list[np.ndarray] = []
    ch_f32 = ch_live.astype(np.float32)
    for f0 in picked:
        seqs.append(shape_frames[f0 : f0 + seq_f].astype(np.float32))
        masks.append(ch_f32)
        lvls.append(level_stats[f0 : f0 + seq_f].astype(np.float64))
    return shot_id, seqs, masks, lvls


def extract_sxr_rms_5f_pool(
    shots: list[int],
    *,
    modality: str,
    v4_cache_dir: Path,
    cache_v1_dir: Path,
    zarr_root: Path,
    level2_dir: Path,
    seqs_per_shot: int = 8,
    max_shots: int = 0,
    max_seqs: int = 35_000,
    workers: int = 16,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, np.ndarray, list[int]]:
    """Extract 5-frame (25 ms) RMS-normalized SXR shape sequences + physical level stats."""
    rng = np.random.default_rng(seed)
    pool_shots = list(shots)
    rng.shuffle(pool_shots)
    if max_shots > 0:
        pool_shots = pool_shots[:max_shots]
    elif max_seqs > 0:
        est_needed = max(500, int((max_seqs / max(1, seqs_per_shot)) * 1.8))
        pool_shots = pool_shots[:est_needed]

    jobs = [
        (
            int(s),
            str(modality),
            str(v4_cache_dir),
            str(cache_v1_dir),
            str(zarr_root),
            str(level2_dir),
            int(seqs_per_shot),
            int(seed),
        )
        for s in pool_shots
    ]

    seqs: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    lvls: list[np.ndarray] = []
    used: list[int] = []
    t0 = time.time()

    if workers <= 1 or len(jobs) <= 1:
        for s_id, s_list, m_list, l_list in map(_extract_sxr_rms_worker, jobs):
            if not s_list:
                continue
            used.append(s_id)
            seqs.extend(s_list)
            masks.extend(m_list)
            lvls.extend(l_list)
            if max_seqs > 0 and len(seqs) >= max_seqs:
                break
    else:
        ctx = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=min(int(workers), len(jobs)), mp_context=ctx
        ) as ex:
            for s_id, s_list, m_list, l_list in ex.map(_extract_sxr_rms_worker, jobs, chunksize=16):
                if not s_list:
                    continue
                used.append(s_id)
                seqs.extend(s_list)
                masks.extend(m_list)
                lvls.extend(l_list)
                if max_seqs > 0 and len(seqs) >= max_seqs:
                    break

    if not seqs:
        raise RuntimeError(f"No valid {modality} RMS-factorized 5-frame sequences extracted")
    if max_seqs > 0 and len(seqs) > max_seqs:
        seqs = seqs[:max_seqs]
        masks = masks[:max_seqs]
        lvls = lvls[:max_seqs]
    print(
        f"[v4_fpp_train_sxr:{modality}] extracted {len(seqs)} seqs from {len(used)} shots in {time.time() - t0:.1f}s",
        flush=True,
    )
    return (
        torch.from_numpy(np.stack(seqs, axis=0)),
        torch.from_numpy(np.stack(masks, axis=0)),
        np.stack(lvls, axis=0),
        used,
    )


@torch.no_grad()
def evaluate_physical_volt_reconstruction(
    codec_ckpt: Path,
    val_seqs: torch.Tensor,
    val_masks: torch.Tensor,
    val_levels: np.ndarray,
    *,
    device: str | torch.device = "cpu",
) -> dict[str, float]:
    """Evaluate reconstructed physical Volts via linear RMS un-factorization (zero Jensen overshoot)."""
    codec, _, _ = phase_a_codecs.load_fastts_v3_checkpoint(codec_ckpt, device=device)
    dev = torch.device(device)
    n_seq, n_f, n_c, n_t = val_seqs.shape
    flat = val_seqs.reshape(n_seq * n_f, n_c, n_t).to(dev)
    recs: list[np.ndarray] = []
    for i in range(0, flat.shape[0], 64):
        xb = flat[i : i + 64]
        out = codec(xb)
        rec_b = out["recon"] if isinstance(out, dict) else out[0]
        recs.append(rec_b.detach().cpu().numpy())
    rec_shape = np.concatenate(recs, axis=0).reshape(n_seq, n_f, n_c, n_t)
    gt_shape = val_seqs.numpy()

    gt_phys_list: list[np.ndarray] = []
    rec_phys_list: list[np.ndarray] = []
    gt_rms_list: list[float] = []
    rec_rms_list: list[float] = []
    for i in range(n_seq):
        live_ch = np.flatnonzero(val_masks[i].numpy() > 0.5)
        if live_ch.size == 0:
            continue
        gp = fpp_v4.reconstruct_sxr_frames_from_rms(gt_shape[i], val_levels[i])[:, live_ch, :]
        rp = fpp_v4.reconstruct_sxr_frames_from_rms(rec_shape[i], val_levels[i])[:, live_ch, :]
        gt_phys_list.append(gp.reshape(-1))
        rec_phys_list.append(rp.reshape(-1))
        for f in range(n_f):
            gt_rms_list.append(float(np.std(gp[f])))
            rec_rms_list.append(float(np.std(rp[f])))

    if not gt_phys_list:
        return {"phys_nrmse": float("nan"), "phys_p99_ratio": float("nan"), "phys_level_corr": float("nan")}
    gp_all = np.concatenate(gt_phys_list)
    rp_all = np.concatenate(rec_phys_list)
    fin = np.isfinite(gp_all) & np.isfinite(rp_all)
    gp_all, rp_all = gp_all[fin], rp_all[fin]
    rmse = float(np.sqrt(np.mean((rp_all - gp_all) ** 2)))
    std_g = float(np.std(gp_all))
    phys_nrmse = float(rmse / max(std_g, 1e-12))
    p99_g = float(np.percentile(np.abs(gp_all), 99))
    p99_r = float(np.percentile(np.abs(rp_all), 99))
    p99_ratio = float(p99_r / max(p99_g, 1e-12))
    corr = float(np.corrcoef(gt_rms_list, rec_rms_list)[0, 1]) if len(gt_rms_list) >= 2 else float("nan")
    return {
        "phys_nrmse": phys_nrmse,
        "phys_p99_ratio": p99_ratio,
        "phys_level_corr": corr,
    }


def train_one_sxr_modality(modality: str, args: argparse.Namespace) -> dict[str, Any]:
    splits = timebase_v4.load_splits_v4(args.cache_v1, level2_dir=args.level2, include_extra_l2=True)
    train_shots = list(splits["train"])
    val_shots = list(splits["val"])
    test_set = set(splits["test"])
    assert set(train_shots).isdisjoint(test_set)
    assert set(val_shots).isdisjoint(test_set)

    out_dir = Path(args.out_root) / modality
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = fpp_v4.default_fpp_sxr_config_5ms()

    tr_seqs, tr_masks, _, tr_used = extract_sxr_rms_5f_pool(
        train_shots,
        modality=modality,
        v4_cache_dir=args.v4_cache_dir,
        cache_v1_dir=args.cache_v1,
        zarr_root=args.zarr_root,
        level2_dir=args.level2,
        seqs_per_shot=args.seqs_per_shot,
        max_shots=args.max_train_shots,
        max_seqs=args.max_seqs,
        workers=args.workers,
        seed=args.seed,
    )
    assert set(tr_used).isdisjoint(test_set)

    val_seqs, val_masks, val_levels, val_used = extract_sxr_rms_5f_pool(
        val_shots,
        modality=modality,
        v4_cache_dir=args.v4_cache_dir,
        cache_v1_dir=args.cache_v1,
        zarr_root=args.zarr_root,
        level2_dir=args.level2,
        seqs_per_shot=2,
        max_shots=min(250, len(val_shots)),
        max_seqs=args.val_seqs,
        workers=max(1, min(16, args.workers)),
        seed=args.seed + 777,
    )
    assert set(val_used).isdisjoint(test_set)

    ds = phase_a_codecs.FastTS5msSeqDataset(tr_seqs, tr_masks)
    summary = phase_a_codecs.train_fastts_v3(
        cfg,
        ds,
        val_seqs,
        val_masks,
        modality=modality,
        out_dir=out_dir,
        steps=args.steps,
        batch_size=args.batch_size,
        eval_every=args.eval_every,
        lr=args.lr,
        seed=args.seed,
        device=args.device,
    )
    best_ckpt = out_dir / "codec_best.pt"
    if not best_ckpt.is_file():
        best_ckpt = out_dir / "best.pt"
    if best_ckpt.is_file():
        phys_metrics = evaluate_physical_volt_reconstruction(
            best_ckpt, val_seqs, val_masks, val_levels, device=args.device
        )
        summary["physical_volt_eval"] = phys_metrics
    summary["normalization"] = "per_frame_physical_volt_rms"
    summary["rms_floor_v"] = float(fpp_v4.SXR_RMS_FLOOR_V)
    summary["clip_z"] = float(fpp_v4.SXR_SHAPE_CLIP_Z)
    summary["train_shots_count"] = len(tr_used)
    summary["val_shots_count"] = len(val_used)
    (out_dir / "gate.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"[v4_fpp_train_sxr:{modality}] DONE: ncode={summary.get('n_distinct_codes')} "
        f"shape_nrmse={summary.get('fastts_nrmse')} phys={summary.get('physical_volt_eval')}",
        flush=True,
    )
    return summary


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--modality", default="both", choices=("sxr_upper", "sxr_lower", "both"))
    ap.add_argument("--v4-cache-dir", type=Path, default=timebase_v4.DEFAULT_V4_CACHE_DIR)
    ap.add_argument("--cache-v1", type=Path, default=timebase_v4.CACHE_V1_DEFAULT)
    ap.add_argument("--zarr-root", type=Path, default=timebase_v4.TOKAMARK_ZARR_DEFAULT)
    ap.add_argument("--level2", type=Path, default=timebase_v4.LEVEL2_DEFAULT)
    ap.add_argument("--out-root", type=Path, default=fpp_v4.DEFAULT_V4_FPP_CODECS_DIR)
    ap.add_argument("--steps", type=int, default=10_000)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seqs-per-shot", type=int, default=8)
    ap.add_argument("--max-seqs", type=int, default=35_000)
    ap.add_argument("--max-train-shots", type=int, default=0)
    ap.add_argument("--val-seqs", type=int, default=192)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    return ap


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    args = build_parser().parse_args(argv)
    mods = ("sxr_upper", "sxr_lower") if args.modality == "both" else (args.modality,)
    for mod in mods:
        train_one_sxr_modality(mod, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
