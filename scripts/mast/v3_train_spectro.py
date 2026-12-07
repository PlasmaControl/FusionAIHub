"""Train 5 ms Phase-A Mirnov5msSpectroCodec (mirnov_omv / mirnov_cc) with 5-frame (25 ms) critic & MS-SSIM."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

from tokamak_foundation_model.ignite.mast.v3 import (
    mirnov_data_v3,
    phase_a_codecs,
    timebase,
)


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    torch.set_num_threads(4)

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--modality", choices=("mirnov_omv", "mirnov_cc", "both"), default="mirnov_omv")
    ap.add_argument("--cache-v1", type=Path, default=timebase.CACHE_V1_DEFAULT)
    ap.add_argument("--zarr-root", type=Path, default=mirnov_data_v3.DEFAULT_ZARR_ROOT)
    ap.add_argument(
        "--norm-stats",
        type=Path,
        default=timebase.DEFAULT_CODECS_DIR / "mirnov_norm_stats_v3.npz",
    )
    ap.add_argument("--tokeye-scores", type=Path, default=phase_a_codecs.DEFAULT_TOKEYE_SCORES_DIR)
    ap.add_argument("--tokeye-ckpt", type=Path, default=phase_a_codecs.DEFAULT_TOKEYE_CKPT)
    ap.add_argument("--out", type=Path, default=timebase.DEFAULT_CODECS_DIR)
    ap.add_argument("--steps", type=int, default=18_000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seqs-per-shot", type=int, default=8)
    ap.add_argument("--max-seqs", type=int, default=40_000)
    ap.add_argument("--max-train-shots", type=int, default=0)
    ap.add_argument("--val-seqs", type=int, default=128)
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

    norm_all = mirnov_data_v3.load_mirnov_norm_stats(args.norm_stats)
    audit_all = phase_a_codecs.load_tokeye_audit(args.tokeye_scores)
    mods = ["mirnov_omv", "mirnov_cc"] if args.modality == "both" else [args.modality]

    for idx, mod in enumerate(mods):
        print(f"[v3_train_spectro] === {mod} 5ms (device={args.device}) ===", flush=True)
        cfg = phase_a_codecs.build_mirnov_v3_config(mod, norm_stats=norm_all[mod])
        audit = audit_all.get(mod, {})

        tr_specs, tr_masks, tr_used = phase_a_codecs.extract_mirnov_5f_pool_v3(
            train_shots,
            mod,
            cfg,
            tokeye_audit=audit,
            norm_stats=norm_all[mod],
            zarr_root=args.zarr_root,
            cache_v1_dir=args.cache_v1,
            seqs_per_shot=args.seqs_per_shot,
            max_shots=args.max_train_shots,
            max_seqs=args.max_seqs,
            workers=args.workers,
            seed=args.seed + idx * 10,
            stft_device=args.device,
        )
        assert set(tr_used).isdisjoint(test_set)

        val_specs, val_masks, val_used = phase_a_codecs.extract_mirnov_5f_pool_v3(
            val_shots,
            mod,
            cfg,
            tokeye_audit=audit,
            norm_stats=norm_all[mod],
            eval_true_probe_mask=True,
            zarr_root=args.zarr_root,
            cache_v1_dir=args.cache_v1,
            seqs_per_shot=2,
            max_shots=min(200, len(val_shots)),
            max_seqs=args.val_seqs,
            workers=max(1, min(16, args.workers)),
            seed=args.seed + 777 + idx * 10,
            stft_device=args.device,
        )
        assert set(val_used).isdisjoint(test_set)
        print(
            f"[v3_train_spectro] {mod}: train={tuple(tr_specs.shape)} ({len(tr_used)} shots), "
            f"val={tuple(val_specs.shape)} ({len(val_used)} shots)",
            flush=True,
        )

        out_dir = args.out if args.out.name == mod else args.out / mod
        train_ds = phase_a_codecs.Mirnov5msSeqDataset(tr_specs, tr_masks)
        phase_a_codecs.train_mirnov_spectro_v3(
            cfg,
            train_ds,
            val_specs,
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

        best_codec, best_cfg, _ = phase_a_codecs.load_spectro_v3_checkpoint(
            out_dir / "best.pt", device=args.device
        )
        tokeye_model = None
        if args.tokeye_ckpt.is_file():
            from labeler.events.unet import load_unet

            tokeye_model = load_unet(str(args.tokeye_ckpt), device=args.device).eval()

        # Reference 25 ms train pool for DiagFD
        n_ref = min(512, int(tr_specs.shape[0]))
        tr_ref_25 = (
            tr_specs[:n_ref].permute(0, 2, 3, 1, 4).reshape(n_ref, 3, 256, 100).numpy()
        )
        tr_mask_25 = tr_masks[:n_ref].permute(0, 2, 1, 3).reshape(n_ref, 3, 100).numpy()
        eval_summary = phase_a_codecs.evaluate_mirnov_codec_5ms(
            best_codec,
            best_cfg,
            val_specs,
            val_masks,
            modality=mod,
            train_specs_ref_25ms=tr_ref_25,
            train_masks_ref_25ms=tr_mask_25,
            tokeye_model=tokeye_model,
            device=args.device,
        )
        eval_summary["train_shots_count"] = len(tr_used)
        eval_summary["val_shots_count"] = len(val_used)
        (out_dir / "gate.json").write_text(
            json.dumps(eval_summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(
            f"[v3_train_spectro] {mod} DONE: ncode={eval_summary.get('n_distinct_codes')} "
            f"env={eval_summary.get('envelope_corr'):.4f} c2d={eval_summary.get('spec_corr2d'):.4f} "
            f"tokeye_f1={eval_summary.get('tokeye_f1')}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
