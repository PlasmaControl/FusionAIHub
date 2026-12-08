"""Train 5 ms Arm-B FastTS5msCodec (dalpha, sxr_upper, sxr_lower) with 5-frame (25 ms) SSIM + PatchGAN."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

from tokamak_foundation_model.ignite.mast.v3 import (
    fastts_data_v3,
    phase_a_codecs,
    timebase,
)

ALL_FASTTS_MODS: tuple[str, ...] = ("dalpha", "sxr_upper", "sxr_lower")


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    torch.set_num_threads(4)

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--modality", choices=(*ALL_FASTTS_MODS, "all"), default="all")
    ap.add_argument("--cache-v1", type=Path, default=timebase.CACHE_V1_DEFAULT)
    ap.add_argument(
        "--sxr-liveness", type=Path, default=fastts_data_v3.DEFAULT_SXR_LIVENESS_PATH
    )
    ap.add_argument("--out", type=Path, default=timebase.DEFAULT_CODECS_DIR)
    ap.add_argument("--steps", type=int, default=10_000)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--recon-loss", choices=("auto", "mse", "nrmse"), default="auto")
    ap.add_argument("--pixel-anchor", type=float, default=None)
    ap.add_argument("--seqs-per-shot", type=int, default=8)
    ap.add_argument("--max-seqs", type=int, default=35_000)
    ap.add_argument("--max-train-shots", type=int, default=0)
    ap.add_argument("--val-seqs", type=int, default=192)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)

    splits = timebase.load_splits(args.cache_v1)
    train_shots = list(splits["train"])
    val_shots = list(splits["val"])
    test_set = set(splits["test"])
    assert set(train_shots).isdisjoint(test_set)
    assert set(val_shots).isdisjoint(test_set)

    mods = list(ALL_FASTTS_MODS) if args.modality == "all" else [args.modality]
    for idx, mod in enumerate(mods):
        print(f"[v3_train_fastts] === {mod} 5ms Arm-B (device={args.device}) ===", flush=True)
        overrides = {}
        if args.recon_loss != "auto":
            overrides["recon_loss"] = args.recon_loss
        if args.pixel_anchor is not None:
            overrides["pixel_anchor_weight"] = float(args.pixel_anchor)
        cfg = phase_a_codecs.build_fastts_v3_config(mod, **overrides)
        tr_seqs, tr_masks, tr_used = phase_a_codecs.extract_fastts_5f_pool_v3(
            train_shots,
            mod,
            cache_v1_dir=args.cache_v1,
            sxr_liveness_path=args.sxr_liveness,
            seqs_per_shot=args.seqs_per_shot,
            max_shots=args.max_train_shots,
            max_seqs=args.max_seqs,
            workers=args.workers,
            seed=args.seed + idx * 10,
        )
        assert set(tr_used).isdisjoint(test_set)

        val_seqs, val_masks, val_used = phase_a_codecs.extract_fastts_5f_pool_v3(
            val_shots,
            mod,
            cache_v1_dir=args.cache_v1,
            sxr_liveness_path=args.sxr_liveness,
            seqs_per_shot=2,
            max_shots=min(250, len(val_shots)),
            max_seqs=args.val_seqs,
            workers=max(1, min(16, args.workers)),
            seed=args.seed + 777 + idx * 10,
        )
        assert set(val_used).isdisjoint(test_set)
        print(
            f"[v3_train_fastts] {mod}: train={tuple(tr_seqs.shape)} ({len(tr_used)} shots), "
            f"val={tuple(val_seqs.shape)} ({len(val_used)} shots), "
            f"mean_live_ch={float(tr_masks.sum(dim=1).mean()):.2f}/{tr_masks.shape[1]}",
            flush=True,
        )

        out_dir = args.out if args.out.name == mod else args.out / mod
        ds = phase_a_codecs.FastTS5msSeqDataset(tr_seqs, tr_masks)
        summary = phase_a_codecs.train_fastts_v3(
            cfg,
            ds,
            val_seqs,
            val_masks,
            modality=mod,
            out_dir=out_dir,
            steps=args.steps,
            batch_size=args.batch_size,
            eval_every=args.eval_every,
            lr=args.lr,
            seed=args.seed + idx,
            device=args.device,
        )
        summary["train_shots_count"] = len(tr_used)
        summary["val_shots_count"] = len(val_used)
        (out_dir / "gate.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(
            f"[v3_train_fastts] {mod} DONE: ncode={summary.get('n_distinct_codes')} "
            f"nrmse={summary.get('fastts_nrmse'):.4f} corr={summary.get('waveform_corr'):.4f}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
