"""Train & evaluate Phase-A FastTSCodec Arm (A) vs Arm (B) gate for dalpha, sxr_upper, sxr_lower."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import shutil
import sys
from pathlib import Path

import torch

from tokamak_foundation_model.ignite.mast.v2 import (
    phase_a_codecs,
    spectral_metrics,
    timebase,
)

ALL_FASTTS_MODS: tuple[str, ...] = ("dalpha", "sxr_upper", "sxr_lower")


def _atomic_merge_write_json(
    target_path: Path,
    updates: dict,
    lock_path: Path,
) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        try:
            merged: dict = {}
            if target_path.is_file():
                try:
                    existing = json.loads(target_path.read_text())
                    if isinstance(existing, dict):
                        merged.update(existing)
                except Exception:
                    pass
            merged.update(updates)
            all_shots: set[int] = set()
            for mod_key in ALL_FASTTS_MODS:
                sec = merged.get(mod_key)
                if isinstance(sec, dict) and isinstance(sec.get("shots_used"), list):
                    all_shots.update(int(s) for s in sec["shots_used"])
            if all_shots:
                merged["shots_used"] = sorted(all_shots)
            clean = spectral_metrics.sanitize_json(merged)
            tmp = target_path.with_name(f"{target_path.name}.{os.getpid()}.tmp")
            tmp.write_text(json.dumps(clean, indent=2, sort_keys=True) + "\n")
            os.replace(tmp, target_path)
        finally:
            fcntl.flock(lf, fcntl.LOCK_UN)


def _mirror_arm_dir(src_dir: Path, mirror_dir: Path) -> None:
    mirror_dir.parent.mkdir(parents=True, exist_ok=True)
    if mirror_dir.is_symlink() or mirror_dir.exists():
        if mirror_dir.is_symlink() or mirror_dir.is_file():
            mirror_dir.unlink()
        else:
            shutil.rmtree(mirror_dir)
    mirror_dir.symlink_to(src_dir.resolve())


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--modality",
        choices=(*ALL_FASTTS_MODS, "all"),
        default="all",
    )
    ap.add_argument("--arm", choices=("A", "B", "both"), default="both")
    ap.add_argument("--cache-v1", type=Path, default=timebase.CACHE_V1_DEFAULT)
    ap.add_argument(
        "--out",
        type=Path,
        default=phase_a_codecs.DEFAULT_V2_ROOT / "codecs",
    )
    ap.add_argument(
        "--eval-out",
        type=Path,
        default=phase_a_codecs.DEFAULT_V2_ROOT / "eval" / "fastts_ab_gate.json",
    )
    ap.add_argument("--steps", type=int, default=10_000)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--windows-per-shot", type=int, default=6)
    ap.add_argument("--max-windows", type=int, default=35_000)
    ap.add_argument("--max-train-shots", type=int, default=0)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-only", action="store_true")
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

    mods = list(ALL_FASTTS_MODS) if args.modality == "all" else [args.modality]
    arms = ["A", "B"] if args.arm == "both" else [args.arm]

    gate_results: dict[str, dict] = {}
    if args.eval_out.is_file():
        try:
            existing = json.loads(args.eval_out.read_text())
            if isinstance(existing, dict):
                gate_results.update(existing)
        except Exception:
            pass

    all_val_shots_used: set[int] = set()
    for idx, mod in enumerate(mods):
        mod_dir = args.out / mod
        arm_a_dir = mod_dir / "arm_a"
        arm_b_dir = mod_dir / "arm_b"

        raw_eval_pairs, raw_frame_seq, val_shots_used = phase_a_codecs.build_fastts_eval_data(
            val_shots,
            mod,
            cache_v1_dir=args.cache_v1,
            eval_batches=12,
            eval_batch_size=8,
            eval_frames=6,
            seed=args.seed + 777 + idx * 10,
        )
        assert set(val_shots_used).isdisjoint(test_set)
        all_val_shots_used.update(val_shots_used)

        if not args.eval_only:
            raw_pool, tr_shots_used = phase_a_codecs.extract_fastts_raw_pool(
                train_shots,
                mod,
                cache_v1_dir=args.cache_v1,
                tail_samples=128,
                windows_per_shot=args.windows_per_shot,
                max_shots=args.max_train_shots,
                max_windows=args.max_windows,
                workers=args.workers,
                seed=args.seed + idx * 10,
            )
            assert set(tr_shots_used).isdisjoint(test_set)
            print(
                f"[v2_train_fastts_gate] {mod}: preloaded {raw_pool.shape[0]} train windows "
                f"from {len(tr_shots_used)} shots (shape={tuple(raw_pool.shape)})",
                flush=True,
            )

            for arm_name in arms:
                if arm_name == "A":
                    cfg = phase_a_codecs.build_fastts_mode_a_config(mod)
                    arm_dir = arm_a_dir
                else:
                    cfg = phase_a_codecs.build_fastts_mode_b_config(mod)
                    arm_dir = arm_b_dir

                ds = phase_a_codecs.FastTS25msPairDataset(raw_pool, cfg, seed=args.seed + idx)
                phase_a_codecs.train_fastts_v2(
                    cfg,
                    ds,
                    raw_eval_pairs,
                    raw_frame_seq,
                    modality=mod,
                    arm=arm_name,
                    out_dir=arm_dir,
                    steps=args.steps,
                    batch_size=args.batch_size,
                    eval_every=args.eval_every,
                    lr=args.lr,
                    num_workers=args.num_workers,
                    seed=args.seed + idx + (0 if arm_name == "A" else 100),
                    device=args.device,
                )
                mirror = args.out / "fastts_gate" / mod / f"arm_{arm_name.lower()}"
                _mirror_arm_dir(arm_dir, mirror)

        # If both Arm A and Arm B checkpoints exist, run head-to-head comparison & select winner
        ckpt_a = arm_a_dir / "best.pt"
        ckpt_b = arm_b_dir / "best.pt"
        if ckpt_a.is_file() and ckpt_b.is_file():
            codec_a, cfg_a, _ = phase_a_codecs.load_fastts_checkpoint(ckpt_a, device=args.device)
            codec_b, cfg_b, _ = phase_a_codecs.load_fastts_checkpoint(ckpt_b, device=args.device)
            comp = phase_a_codecs.evaluate_fastts_ab_comparison(
                codec_a,
                cfg_a,
                codec_b,
                cfg_b,
                raw_eval_pairs,
                raw_frame_seq,
                modality=mod,
                cache_v1_dir=args.cache_v1,
                physical_units=True,
                val_shots=val_shots,
                device=args.device,
            )
            winner = comp["winner"]
            winner_src = (arm_a_dir if winner == "A" else arm_b_dir) / "best.pt"
            for alias in ("best.pt", "codec_best.pt", "codec_final.pt"):
                shutil.copy2(winner_src, mod_dir / alias)
            comp["winner_ckpt"] = str((mod_dir / "best.pt").resolve())
            comp["arm_a_ckpt"] = str(ckpt_a.resolve())
            comp["arm_b_ckpt"] = str(ckpt_b.resolve())
            comp["shots_used"] = val_shots_used
            gate_results[mod] = comp
            print(
                f"[v2_train_fastts_gate] {mod} WINNER={winner}: "
                f"A(ncode={comp['arm_a']['n_distinct_codes']}, tf1={comp['arm_a']['impulse_metrics'].get('burst_timing_f1'):.3f}, "
                f"ssim_c={comp['arm_a']['impulse_metrics'].get('fastts_ssim_contrast'):.3f}) vs "
                f"B(ncode={comp['arm_b']['n_distinct_codes']}, tf1={comp['arm_b']['impulse_metrics'].get('burst_timing_f1'):.3f}, "
                f"ssim_c={comp['arm_b']['impulse_metrics'].get('fastts_ssim_contrast'):.3f}) | {comp['rationale']}",
                flush=True,
            )

    if any(m in gate_results for m in ALL_FASTTS_MODS):
        mod_updates = {m: gate_results[m] for m in ALL_FASTTS_MODS if m in gate_results}
        lock_file = args.out / ".fastts_gate_write.lock"
        _atomic_merge_write_json(args.eval_out, mod_updates, lock_file)
        winner_alias = args.out / "phase_a_gate_winner.json"
        _atomic_merge_write_json(winner_alias, mod_updates, lock_file)
        print(f"[v2_train_fastts_gate] Gate JSON -> {args.eval_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
