#!/usr/bin/env python3
"""Train IGNITE on MAST v2 (25 ms) Phase-B dynamics model.

Enforces Phase-A gate approval, IGNITE_ACT_GLOBAL unset compatibility,
25 ms FrameCodeDataset timebase (t0_start=0.0, frame_s=0.025) BEFORE
combined TokEye+ELM oversampling, nccl->gloo auto-fallback with coalesced
gradient sync, and writes config.json, train_log.csv, and val_metrics.json.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

from tokamak_foundation_model.ignite.mast.v2 import (
    actuators,
    dynamics_v2,
    frame_cache,
    timebase,
)
from tokamak_foundation_model.ignite.mast.v2.dynamics_v2 import td


def _build_v2_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="IGNITE on MAST v2 (25 ms) Phase-B dynamics trainer",
        add_help=True,
    )
    p.add_argument("--cache_dir", default=str(dynamics_v2.DEFAULT_CACHE_DIR))
    p.add_argument("--codecs_dir", default=str(dynamics_v2.DEFAULT_CODECS_DIR))
    p.add_argument("--out_dir", default=None)
    p.add_argument("--gate_status", default=str(dynamics_v2.DEFAULT_GATE_STATUS_PATH))
    p.add_argument("--oversample_parquet", default="")
    p.add_argument("--no_oversample", action="store_true")
    p.add_argument("--ddp_backend", default="auto", choices=("auto", "nccl", "gloo"))

    # Aliases & v2-enforced flags
    p.add_argument("--steps", type=int, default=10_000)
    p.add_argument("--max_steps", type=int, default=None)
    p.add_argument("--d_model", type=int, default=512)
    p.add_argument("--depth", type=int, default=12)
    p.add_argument("--n_heads", type=int, default=8)
    p.add_argument("--k0_seed", type=int, default=timebase.K0_SEED)
    p.add_argument("--n_predict", type=int, default=timebase.N_PREDICT)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--accum_steps", type=int, default=1)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--grad_ckpt", type=int, default=1)
    p.add_argument("--act_cross_attn", type=int, default=0)
    p.add_argument("--ckpt_every", type=int, default=1000)
    p.add_argument("--snapshot_every", type=int, default=1000)
    p.add_argument("--val_windows", type=int, default=32)

    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--warmup_steps", type=int, default=100)
    p.add_argument("--min_lr_ratio", type=float, default=1.0)
    p.add_argument("--beta2", type=float, default=0.9)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--wd_exclude_norms", type=int, default=1)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--grad_clip", type=float, default=1.0)

    p.add_argument("--ss_final_frac", type=float, default=0.75)
    p.add_argument("--ss_ramp_steps", type=int, default=2000)
    p.add_argument("--gen_mask_p", type=float, default=0.0)
    p.add_argument("--block_forcing", type=int, default=0)

    p.add_argument("--rollout_horizon", type=int, default=0)
    p.add_argument("--rollout_weight", type=float, default=1.0)
    p.add_argument("--rollout_temperature", type=float, default=1.0)

    p.add_argument("--mod_weights_json", default="")
    p.add_argument("--live_end_json", default="")
    p.add_argument("--presence_path", default="")
    p.add_argument("--window_sample", default=os.environ.get("WINDOW_SAMPLE", "live"))
    p.add_argument("--val_window_sample", default=os.environ.get("VAL_WINDOW_SAMPLE", "first"))
    p.add_argument("--best_metric", default=dynamics_v2.CANONICAL_BEST_METRIC)

    p.add_argument("--use_live", dest="use_live", action="store_true")
    p.add_argument("--no_use_live", dest="use_live", action="store_false")
    p.set_defaults(use_live=True)

    p.add_argument("--mask_absent", dest="mask_absent", action="store_true")
    p.add_argument("--no_mask_absent", dest="mask_absent", action="store_false")
    p.set_defaults(mask_absent=True)

    p.add_argument("--warm_start", default="")
    p.add_argument("--resume", default="")
    return p


def run(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    parser = _build_v2_parser()
    args, extra_argv = parser.parse_known_args(raw_argv)

    cache_dir = Path(args.cache_dir)
    codecs_dir = Path(args.codecs_dir)
    steps = int(args.max_steps) if args.max_steps is not None else int(args.steps)

    # Resolve modality names for upfront mod_weights validation (even before out_dir check)
    manifest_path = cache_dir / "_codec_manifest.json"
    if manifest_path.is_file():
        manifest = dynamics_v2.load_manifest(cache_dir)
        modality_names = list(manifest["modalities"].keys())
        actuator_dim = int(manifest["actuators"]["total_dim"])
    else:
        modality_names = [m.name for m in frame_cache.CANONICAL_MODALITIES]
        actuator_dim = 2 * actuators.D_ACT

    resolved_mod_weights: dict[str, float] | None = None
    if str(args.mod_weights_json).strip():
        resolved_mod_weights = td.resolve_mod_weights(args.mod_weights_json, modality_names)

    # Validate Phase-B v2 invariants upfront
    dynamics_v2.validate_v2_train_args(
        use_live=bool(args.use_live),
        k0_seed=int(args.k0_seed),
        n_predict=int(args.n_predict),
        max_frames=int(args.k0_seed) + int(args.n_predict),
        rollout_horizon=int(args.rollout_horizon),
        snapshot_every=int(args.snapshot_every),
        ckpt_every=int(args.ckpt_every),
        mask_absent=bool(args.mask_absent),
        mod_weights=resolved_mod_weights,
        act_cross_attn=bool(int(args.act_cross_attn)),
    )

    if not args.out_dir:
        raise SystemExit("--out_dir is required for training")
    out_dir = Path(args.out_dir)

    # Enforce gate APPROVED & IGNITE_ACT_GLOBAL unset
    frame_cache.validate_gate_status(args.gate_status)
    actuators.check_ignite_act_global_compat(None)

    live_end_json = str(args.live_end_json or (cache_dir / "live_end.json"))
    presence_path = str(args.presence_path or (cache_dir / "_presence.json"))
    oversample_pq: Path | None = None
    if not args.no_oversample:
        cand_pq = (
            Path(args.oversample_parquet)
            if str(args.oversample_parquet).strip()
            else cache_dir / "tokeye_elm_oversample.parquet"
        )
        if cand_pq.is_file():
            oversample_pq = cand_pq

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", os.environ.get("SLURM_PROCID", 0)))
    eff_batch = int(args.batch_size) * world_size * int(args.accum_steps)

    warm_start_src = str(args.warm_start or args.resume or "").strip()
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        if warm_start_src and not (out_dir / "dynamics_latest.pt").exists():
            src_p = Path(warm_start_src)
            if not src_p.is_file():
                raise FileNotFoundError(f"Warm-start checkpoint not found: {src_p}")
            dst_p = out_dir / "dynamics_latest.pt"
            tmp_p = out_dir / f"dynamics_latest.pt.{os.getpid()}.tmp"
            try:
                shutil.copy2(src_p, tmp_p)
                os.replace(tmp_p, dst_p)
            finally:
                tmp_p.unlink(missing_ok=True)

        cfg_doc: dict[str, Any] = {
            "d_model": int(args.d_model),
            "depth": int(args.depth),
            "n_heads": int(args.n_heads),
            "act_cross_attn": bool(int(args.act_cross_attn)),
            "k0_seed": int(args.k0_seed),
            "n_predict": int(args.n_predict),
            "max_frames": int(args.k0_seed) + int(args.n_predict),
            "actuator_dim": int(actuator_dim),
            "modalities": modality_names,
            "use_live": bool(args.use_live),
            "mask_absent": bool(args.mask_absent),
            "mod_weights": resolved_mod_weights,
            "mod_weights_json": str(args.mod_weights_json),
            "ss_final_frac": float(args.ss_final_frac),
            "ss_ramp_steps": int(args.ss_ramp_steps),
            "block_forcing": bool(int(args.block_forcing)),
            "gen_mask_p": float(args.gen_mask_p),
            "lr": float(args.lr),
            "warmup_steps": int(args.warmup_steps),
            "min_lr_ratio": float(args.min_lr_ratio),
            "beta2": float(args.beta2),
            "weight_decay": float(args.weight_decay),
            "wd_exclude_norms": bool(int(args.wd_exclude_norms)),
            "dropout": float(args.dropout),
            "grad_clip": float(args.grad_clip),
            "snapshot_every": int(args.snapshot_every),
            "ckpt_every": int(args.ckpt_every),
            "val_windows": int(args.val_windows),
            "batch_size": int(args.batch_size),
            "accum_steps": int(args.accum_steps),
            "world_size": world_size,
            "effective_batch": eff_batch,
            "steps": steps,
            "max_steps": steps,
            "best_metric": str(args.best_metric),
            "rollout_horizon": int(args.rollout_horizon),
            "rollout_weight": float(args.rollout_weight),
            "rollout_temperature": float(args.rollout_temperature),
            "window_sample": str(args.window_sample),
            "val_window_sample": str(args.val_window_sample),
            "oversample_enabled": oversample_pq is not None,
            "oversample_parquet": str(oversample_pq) if oversample_pq else None,
            "ddp_backend": str(args.ddp_backend),
            "cache_dir": str(cache_dir),
            "codecs_dir": str(codecs_dir),
            "out_dir": str(out_dir),
            "live_end_json": live_end_json,
            "presence_path": presence_path,
            "warm_start": warm_start_src or None,
            "resume": warm_start_src or None,
        }
        frame_cache.save_json_atomic(cfg_doc, out_dir / "config.json", indent=2)

    td_best_metric = (
        args.best_metric
        if str(args.best_metric).lower() in ("masked", "gen", "skill", "task")
        else "masked"
    )

    forwarded = [
        "--cache_dir", str(cache_dir),
        "--out_dir", str(out_dir),
        "--steps", str(steps),
        "--d_model", str(args.d_model),
        "--depth", str(args.depth),
        "--n_heads", str(args.n_heads),
        "--k0_seed", str(args.k0_seed),
        "--n_predict", str(args.n_predict),
        "--batch_size", str(args.batch_size),
        "--accum_steps", str(args.accum_steps),
        "--num_workers", str(args.num_workers),
        "--grad_ckpt", str(int(args.grad_ckpt)),
        "--act_cross_attn", str(int(args.act_cross_attn)),
        "--ckpt_every", str(args.ckpt_every),
        "--snapshot_every", str(args.snapshot_every),
        "--val_windows", str(args.val_windows),
        "--lr", str(args.lr),
        "--warmup_steps", str(args.warmup_steps),
        "--min_lr_ratio", str(args.min_lr_ratio),
        "--beta2", str(args.beta2),
        "--weight_decay", str(args.weight_decay),
        "--wd_exclude_norms", str(int(args.wd_exclude_norms)),
        "--dropout", str(args.dropout),
        "--grad_clip", str(args.grad_clip),
        "--ss_final_frac", str(args.ss_final_frac),
        "--ss_ramp_steps", str(args.ss_ramp_steps),
        "--gen_mask_p", str(args.gen_mask_p),
        "--block_forcing", str(int(args.block_forcing)),
        "--rollout_horizon", str(args.rollout_horizon),
        "--rollout_weight", str(args.rollout_weight),
        "--rollout_temperature", str(args.rollout_temperature),
        "--live_end_json", live_end_json,
        "--presence_path", presence_path,
        "--window_sample", str(args.window_sample),
        "--val_window_sample", str(args.val_window_sample),
        "--best_metric", td_best_metric,
        "--mask_absent",
    ]
    if str(args.mod_weights_json).strip():
        forwarded.extend(["--mod_weights_json", str(args.mod_weights_json)])
    forwarded.extend(extra_argv)

    with dynamics_v2.patched_ignite_v2(
        cache_dir,
        codecs_dir=codecs_dir,
        oversample_parquet=oversample_pq,
        ddp_backend=args.ddp_backend,
        best_metric=str(args.best_metric),
    ):
        td.main(forwarded)
        if rank == 0 and (out_dir / "loss_history.jsonl").is_file():
            dynamics_v2.export_train_logs_and_metrics(
                out_dir, best_metric=str(args.best_metric)
            )
    return 0


def main(argv: list[str] | None = None) -> int:
    return run(argv)


if __name__ == "__main__":
    raise SystemExit(main())
