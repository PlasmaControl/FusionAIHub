"""Train 25 ms Phase-A Mirnov SpectroCodec (mirnov_omv / mirnov_cc) using Section 5.1 v4 recipe."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from tokamak_foundation_model.ignite.mast.v2 import (
    mirnov_data,
    phase_a_codecs,
    spectral_metrics,
    timebase,
)


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    torch.set_num_threads(4)

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--modality",
        choices=("mirnov_omv", "mirnov_cc", "both"),
        default="mirnov_omv",
    )
    ap.add_argument("--cache-v1", type=Path, default=timebase.CACHE_V1_DEFAULT)
    ap.add_argument("--zarr-root", type=Path, default=mirnov_data.DEFAULT_ZARR_ROOT)
    ap.add_argument(
        "--norm-stats",
        type=Path,
        default=phase_a_codecs.DEFAULT_V2_ROOT / "codecs" / "mirnov_norm_stats.npz",
    )
    ap.add_argument(
        "--tokeye-scores",
        type=Path,
        default=phase_a_codecs.DEFAULT_TOKEYE_SCORES_DIR,
    )
    ap.add_argument(
        "--tokeye-ckpt",
        type=Path,
        default=phase_a_codecs.DEFAULT_TOKEYE_CKPT,
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=phase_a_codecs.DEFAULT_V2_ROOT / "codecs",
    )
    ap.add_argument("--steps", type=int, default=18_000)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--windows-per-shot", type=int, default=6)
    ap.add_argument("--max-windows", type=int, default=40_000)
    ap.add_argument("--max-train-shots", type=int, default=0)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--device",
        default="cuda:0" if torch.cuda.is_available() else "cpu",
    )
    args = ap.parse_args(argv)

    splits = timebase.load_splits(args.cache_v1)
    train_shots = list(splits["train"])
    val_shots = list(splits["val"])
    test_set = set(splits["test"])
    assert set(train_shots).isdisjoint(test_set)
    assert set(val_shots).isdisjoint(test_set)

    norm_all = mirnov_data.load_mirnov_norm_stats(args.norm_stats)
    audit_all = phase_a_codecs.load_tokeye_audit(args.tokeye_scores)

    mods = ["mirnov_omv", "mirnov_cc"] if args.modality == "both" else [args.modality]

    for idx, mod in enumerate(mods):
        print(f"[v2_train_spectro] === {mod} (device={args.device}) ===", flush=True)
        cfg = phase_a_codecs.build_mirnov_v4_config(mod, norm_stats=norm_all[mod])
        audit = audit_all.get(mod, {})

        train_specs, train_masks, tr_shots_used = phase_a_codecs.extract_mirnov_window_pool(
            train_shots,
            mod,
            cfg,
            tokeye_audit=audit,
            norm_stats=norm_all[mod],
            zarr_root=args.zarr_root,
            cache_v1_dir=args.cache_v1,
            windows_per_shot=args.windows_per_shot,
            max_shots=args.max_train_shots,
            max_windows=args.max_windows,
            workers=args.workers,
            seed=args.seed + idx * 10,
            stft_device=args.device,
        )
        assert set(tr_shots_used).isdisjoint(test_set)
        print(
            f"[v2_train_spectro] {mod}: preloaded {train_specs.shape[0]} train windows "
            f"from {len(tr_shots_used)} kept shots",
            flush=True,
        )

        eval_pairs, frame_seq, val_shots_used = phase_a_codecs.build_mirnov_eval_data(
            val_shots,
            mod,
            cfg,
            tokeye_audit=audit,
            norm_stats=norm_all[mod],
            zarr_root=args.zarr_root,
            cache_v1_dir=args.cache_v1,
            eval_batches=8,
            eval_batch_size=8,
            eval_frames=6,
            seed=args.seed + 777 + idx * 10,
        )
        assert set(val_shots_used).isdisjoint(test_set)

        out_dir = args.out if args.out.name == mod else args.out / mod
        train_ds = phase_a_codecs.Mirnov25msPairDataset(train_specs, train_masks)

        phase_a_codecs.train_mirnov_spectro_v2(
            cfg,
            train_ds,
            eval_pairs,
            frame_seq,
            modality=mod,
            out_dir=out_dir,
            steps=args.steps,
            batch_size=args.batch_size,
            eval_every=args.eval_every,
            lr=args.lr,
            num_workers=args.num_workers,
            seed=args.seed + idx,
            device=args.device,
        )

        best_codec, best_cfg, _ = phase_a_codecs.load_spectro_checkpoint(
            out_dir / "best.pt", device=args.device
        )
        tokeye_model = None
        if args.tokeye_ckpt.is_file():
            from labeler.events.unet import load_unet

            tokeye_model = load_unet(str(args.tokeye_ckpt), device=args.device).eval()
        train_ref_t, train_ref_masks_t, _ = phase_a_codecs.extract_mirnov_window_pool(
            train_shots,
            mod,
            best_cfg,
            tokeye_audit=audit,
            norm_stats=norm_all[mod],
            eval_true_probe_mask=True,
            zarr_root=args.zarr_root,
            cache_v1_dir=args.cache_v1,
            windows_per_shot=3,
            max_shots=min(1500, max(1, args.max_train_shots)) if args.max_train_shots > 0 else 1500,
            max_windows=1800,
            workers=max(1, min(16, args.workers)),
            seed=args.seed + 313 + idx,
            stft_device=args.device,
        )
        train_ref_np = train_ref_t.numpy()
        train_ref_mask_np = train_ref_masks_t.numpy()

        eval_summary = phase_a_codecs.evaluate_mirnov_codec_25ms(
            best_codec,
            best_cfg,
            eval_pairs,
            frame_seq,
            train_ref_np,
            train_masks_ref=train_ref_mask_np,
            modality=mod,
            tokeye_model=tokeye_model,
            device=args.device,
        )
        # Recompute DiagFD on a representative shuffled active val pool vs shuffled train pool
        val_ref, val_ref_masks, _ = phase_a_codecs.extract_mirnov_window_pool(
            val_shots,
            mod,
            best_cfg,
            tokeye_audit=audit,
            norm_stats=norm_all[mod],
            eval_true_probe_mask=True,
            zarr_root=args.zarr_root,
            cache_v1_dir=args.cache_v1,
            windows_per_shot=3,
            max_shots=1500,
            max_windows=1800,
            workers=max(1, min(16, args.workers)),
            seed=args.seed + 60 + idx,
            stft_device=args.device,
        )
        with torch.no_grad():
            val_ref_recons = []
            for lo in range(0, val_ref.shape[0], 32):
                val_ref_recons.append(best_codec(val_ref[lo : lo + 32].to(args.device))["recon"].cpu())
            val_ref_recon_np = torch.cat(val_ref_recons, dim=0).numpy()
        rep_fd = spectral_metrics.compute_diag_fd_with_lower_bound(
            val_ref_recon_np,
            val_ref.numpy(),
            train_ref_np,
            mask_pred=val_ref_masks.numpy(),
            mask_val=val_ref_masks.numpy(),
            mask_train=train_ref_mask_np,
        )
        rep_fd["diag_fd_train_vs_recon"] = float(
            spectral_metrics.diag_log_fas_fd(
                train_ref_np,
                val_ref_recon_np,
                mask_obs=train_ref_mask_np,
                mask_syn=val_ref_masks.numpy(),
            )
        )
        eval_summary.update(rep_fd)
        eval_summary["train_shots_count"] = len(tr_shots_used)
        eval_summary["val_shots_used"] = val_shots_used
        (out_dir / "gate.json").write_text(
            json.dumps(eval_summary, indent=2, sort_keys=True) + "\n"
        )
        print(
            f"[v2_train_spectro] {mod} DONE: "
            f"ncode={eval_summary.get('n_distinct_codes')} "
            f"env_corr={eval_summary.get('envelope_corr'):.4f} "
            f"spec_nrmse={eval_summary.get('spec_nrmse'):.4f} "
            f"diag_fd={eval_summary.get('diag_fd'):.2f} "
            f"(lb={eval_summary.get('diag_fd_lower_bound'):.2f}) "
            f"tokeye_f1={eval_summary.get('tokeye_f1')}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
