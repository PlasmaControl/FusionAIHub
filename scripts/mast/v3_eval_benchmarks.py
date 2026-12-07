#!/usr/bin/env python3
"""Evaluate IGNITE MAST v3 (5 ms) on all 14 TokaMark G1–G4 + 3 GenToka Group 5 tasks.

Modes:
- ``--mode unified``: Zero per-task weights — runs a single pretrained ``IGNITEv3Model``
  checkpoint directly on any task, reporting ``K=1`` single-sample NRMSE, ``K=16``
  physical-space ensemble-mean NRMSE + ``NRMSE(K)`` curve (``1,2,4,8,16``), and
  expected-value ordered-bin readout NRMSE.
- ``--mode adapt``: Per-task adaptation from ``IGNITEv3Model`` (``best_physical.pt``) or
  ``--scratch`` control on exact 5 ms windows (``--readout_mode hybrid|token_ev``,
  ``--ft_mode full|lora``, full ``history_s=0.20s`` on G4).
- ``--mode adapt_eval``: Evaluate an already-adapted ``best.pt`` checkpoint.
- ``--mode aggregate``: Aggregate unified + adapted + scratch scores into JSON & Markdown.

Strict Sealed-Test Guard:
Refuses ``--split test`` unless ``--allow-sealed-test`` is passed AND
``/models/intermediate/mast/v3_5ms/eval/SEALED_TEST_DONE.json`` does not already record
that exact ``(task, mode)``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch

from tokamak_foundation_model.ignite.mast import tasks
from tokamak_foundation_model.ignite.mast.v3 import benchmark_v3 as bv3
from tokamak_foundation_model.ignite.mast.v3 import dynamics_v3 as dv3
from tokamak_foundation_model.ignite.mast.v3 import group5_tasks as g5


def _parse_int_csv(val: str) -> list[int]:
    out = [int(x.strip()) for x in str(val).split(",") if x.strip()]
    if not out or any(k < 1 for k in out):
        raise argparse.ArgumentTypeError(f"Expected positive comma-separated integers, got {val!r}")
    return out


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="IGNITE MAST v3 TokaMark (G1–G4) & GenToka Group 5 (5-1..5-3) Benchmark CLI"
    )
    p.add_argument(
        "--mode",
        choices=("unified", "adapt", "adapt_eval", "aggregate"),
        default="unified",
        help="Evaluation/adaptation mode (default: unified)",
    )
    p.add_argument(
        "--task",
        choices=list(bv3.ALL_BENCHMARK_TASKS),
        default="task_4-4",
        help="Target benchmark task (any of 14 TokaMark G1–G4 or 3 Group 5 tasks)",
    )
    p.add_argument(
        "--split",
        choices=("val_report", "val_select", "val", "test"),
        default="val_report",
        help="Evaluation split (default: val_report; 'test' requires --allow-sealed-test)",
    )
    p.add_argument(
        "--allow-sealed-test",
        dest="allow_sealed_test",
        action="store_true",
        help="Explicitly authorize a single non-repeatable evaluation on the sealed 'test' split",
    )
    p.add_argument(
        "--sealed-test-log",
        dest="sealed_test_log",
        default=str(bv3.DEFAULT_SEALED_TEST_LOG),
        help="Path to SEALED_TEST_DONE.json registry",
    )

    # Paths & hardware
    p.add_argument("--ckpt_path", default=str(bv3.DEFAULT_CKPT_PATH))
    p.add_argument("--adapt_ckpt", default=None, help="Adapted best.pt for --mode adapt_eval")
    p.add_argument("--codecs_dir", default=str(bv3.DEFAULT_CODECS_DIR))
    p.add_argument("--actuator_stats_path", default=str(bv3.DEFAULT_ACTUATOR_STATS_PATH))
    p.add_argument("--group5_stats_path", default=str(bv3.DEFAULT_GROUP5_STATS_PATH))
    p.add_argument("--out_dir", default=None)
    p.add_argument("--runs_root", default=str(bv3.DEFAULT_RUNS_ROOT))
    p.add_argument("--eval_dir", default=str(bv3.DEFAULT_EVAL_DIR))
    p.add_argument("--gpu", default=None)
    p.add_argument("--device", default="auto")
    p.add_argument("--num_workers", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)

    # Mode 1 (--mode unified)
    p.add_argument("--k_curve", type=_parse_int_csv, default=[1, 2, 4, 8, 16])
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--gumbel", type=float, default=3.0)
    p.add_argument(
        "--per_modality_gumbel_json",
        default=None,
        help="Optional JSON file mapping modality name -> Gumbel noise scale (overrides scalar --gumbel)",
    )
    p.add_argument("--cfg_scale", type=float, default=1.0)
    p.add_argument("--max_shots", type=int, default=0)
    p.add_argument("--max_windows_per_shot", type=int, default=0)

    # Mode 2 (--mode adapt)
    p.add_argument("--scratch", action="store_true", help="Train from scratch (pretraining-gain control)")
    p.add_argument("--readout_mode", choices=("hybrid", "token_ev"), default="hybrid")
    p.add_argument("--ft_mode", choices=("full", "lora"), default=None)
    p.add_argument("--lora_rank", type=int, default=32)
    p.add_argument("--lora_alpha", type=float, default=64.0)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument("--history_s", type=float, default=None)
    p.add_argument("--max_steps", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--accum_steps", type=int, default=None)
    p.add_argument("--stride_s", type=float, default=0.005)
    p.add_argument("--backbone_lr", type=float, default=None)
    p.add_argument("--head_lr", type=float, default=None)
    p.add_argument("--ema_decay", type=float, default=0.995)
    p.add_argument("--warmup_steps", type=int, default=500)
    p.add_argument("--weight_decay", type=float, default=0.05)
    p.add_argument("--dropout", type=float, default=None, help="Override dropout (default: 0.1)")
    p.add_argument(
        "--last_valid_skip",
        type=int,
        choices=(0, 1),
        default=None,
        help="Override last_valid_skip (0=off, 1=on; default: 1)",
    )
    p.add_argument(
        "--loss_type",
        choices=("smooth_nrmse", "mse"),
        default="smooth_nrmse",
        help="Mode 2 training loss (default: smooth_nrmse)",
    )
    p.add_argument("--huber_delta", type=float, default=4.0, help="Huber delta for smooth_nrmse loss")
    p.add_argument(
        "--shuffle_pool",
        type=int,
        default=16,
        help="Cross-shot reservoir shuffle pool factor in batches (<=1 disables pooling)",
    )
    p.add_argument(
        "--compile",
        type=int,
        choices=(0, 1),
        default=0,
        help="Enable torch.compile on Mode 2 training forward pass (0=off, 1=on)",
    )
    p.add_argument("--val_every", type=int, default=1000)
    p.add_argument("--val_shots", type=int, default=200)
    p.add_argument(
        "--grad_ckpt",
        type=int,
        choices=(0, 1),
        default=None,
        help="Override gradient checkpointing (0=off, 1=on; default: task-group default)",
    )
    p.add_argument("--force", action="store_true")
    p.add_argument("--no_eval_after", action="store_true")
    return p


def _load_or_fit_group5_stats(stats_path: Path) -> g5.Group5TargetStats:
    if stats_path.is_file():
        return g5.Group5TargetStats.load(stats_path)
    st = g5.fit_group5_target_stats(
        tasks.split_shots("train"),
        val_shots=tasks.split_shots("val"),
        test_shots=tasks.split_shots("test"),
    )
    st.save(stats_path)
    return st


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    # Strict sealed-test guard BEFORE touching any data, GPU, or CUDA context!
    if args.mode != "aggregate":
        init_tag = "scratch" if args.scratch else "pretrained"
        mode_tag = (
            "unified"
            if args.mode == "unified"
            else f"adapt_{init_tag}_{args.readout_mode}_{args.ft_mode or 'default'}"
        )
        try:
            bv3.check_sealed_test_guard(
                args.split,
                task_name=args.task,
                mode=mode_tag,
                allow_sealed_test=bool(args.allow_sealed_test),
                sealed_test_log=args.sealed_test_log,
            )
        except bv3.SealedTestGuardError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2

    if args.gpu is not None and not os.environ.get("CUDA_VISIBLE_DEVICES"):
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    if args.mode == "aggregate":
        payload = bv3.aggregate_benchmark_results_v3(
            runs_root=args.runs_root,
            eval_dir=args.eval_dir,
        )
        print(
            f"[v3_eval_benchmarks] aggregated {len(payload['tasks'])} tasks -> "
            f"{Path(args.eval_dir) / 'benchmarks_v3_summary.{json,md}'}",
            flush=True,
        )
        return 0

    group5_stats = (
        _load_or_fit_group5_stats(Path(args.group5_stats_path))
        if bv3.is_group5_task(args.task)
        else None
    )

    if args.mode == "unified":
        out_dir = (
            Path(args.out_dir)
            if args.out_dir is not None
            else Path(args.runs_root) / "unified" / args.task
        )
        eff_device = (
            "cuda:0" if (str(args.device) == "auto" and torch.cuda.is_available()) else str(args.device)
        )
        gumbel_arg: float | dict[str, float] = float(args.gumbel)
        if args.per_modality_gumbel_json:
            raw_g = json.loads(Path(args.per_modality_gumbel_json).read_text(encoding="utf-8"))
            if not isinstance(raw_g, dict):
                raise ValueError(
                    f"--per_modality_gumbel_json must contain a JSON object, got {type(raw_g).__name__}"
                )
            gumbel_arg = {str(k): float(v) for k, v in raw_g.items()}
        model, _cfg, _ckpt = dv3.load_v3_checkpoint(args.ckpt_path, device="cpu")
        adapter = bv3.V3CodecAdapter(args.codecs_dir, device=eff_device)
        rec = bv3.evaluate_unified_v3(
            args.task,
            model,
            out_dir,
            codec_adapter=adapter,
            actuator_stats_path=args.actuator_stats_path,
            group5_stats=group5_stats,
            split=args.split,
            allow_sealed_test=bool(args.allow_sealed_test),
            sealed_test_log=args.sealed_test_log,
            history_s=args.history_s,
            k_curve=args.k_curve,
            temperature=float(args.temperature),
            gumbel=gumbel_arg,
            cfg_scale=float(args.cfg_scale),
            seed_base=int(args.seed),
            batch_size=int(args.batch_size) if args.batch_size is not None else 32,
            num_workers=int(args.num_workers),
            max_shots=int(args.max_shots),
            max_windows_per_shot=int(args.max_windows_per_shot),
            device=eff_device,
            ckpt_path_label=str(args.ckpt_path),
        )
        print(
            f"[v3_eval_benchmarks] unified {args.task} ({args.split}): "
            f"K=1={rec['nrmse_k1']} | K={rec['k_max']}={rec['nrmse_kmax']} | "
            f"EV={rec['nrmse_expected_value']}",
            flush=True,
        )
        return 0

    init = "scratch" if args.scratch else "pretrained"
    out_dir = (
        Path(args.out_dir)
        if args.out_dir is not None
        else Path(args.runs_root) / "adapt" / args.task / init
    )

    if args.mode == "adapt":
        cfg = bv3.default_adapt_config_v3(
            args.task,
            init=init,
            ckpt_path=args.ckpt_path,
            actuator_stats_path=args.actuator_stats_path,
            codecs_dir=args.codecs_dir,
            readout_mode=args.readout_mode,
            ft_mode=args.ft_mode,
            lora_rank=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            history_s=args.history_s,
            max_steps=args.max_steps,
            batch_size=args.batch_size,
            accum_steps=args.accum_steps,
            stride_s=float(args.stride_s),
            backbone_lr=args.backbone_lr,
            head_lr=args.head_lr,
            ema_decay=float(args.ema_decay),
            warmup_steps=int(args.warmup_steps),
            weight_decay=float(args.weight_decay),
            dropout=args.dropout,
            use_last_valid_skip=(None if args.last_valid_skip is None else bool(args.last_valid_skip)),
            loss_type=str(args.loss_type),
            huber_delta=float(args.huber_delta),
            shuffle_pool_factor=int(args.shuffle_pool),
            use_compile=bool(args.compile),
            val_every=int(args.val_every),
            val_shots=int(args.val_shots),
            grad_checkpointing=(None if args.grad_ckpt is None else bool(args.grad_ckpt)),
            seed=int(args.seed),
        )
        best_ckpt = bv3.train_adapt_v3(
            args.task,
            cfg,
            out_dir,
            device=args.device,
            num_workers=int(args.num_workers),
            force=bool(args.force),
            group5_stats=group5_stats,
        )
        if not args.no_eval_after:
            rec = bv3.eval_adapt_v3(
                args.task,
                best_ckpt,
                out_dir,
                device=args.device,
                split=args.split,
                allow_sealed_test=bool(args.allow_sealed_test),
                sealed_test_log=args.sealed_test_log,
                group5_stats=group5_stats,
                num_workers=int(args.num_workers),
                batch_size=max(64, cfg.batch_size),
                max_shots=int(args.max_shots),
                max_windows_per_shot=int(args.max_windows_per_shot),
            )
            print(
                f"[v3_eval_benchmarks] adapt {args.task} ({init}, {cfg.readout_mode}, {args.split}): "
                f"NRMSE={rec['nrmse']:.4f} [{rec['ci_lo']:.4f}, {rec['ci_hi']:.4f}]",
                flush=True,
            )
        return 0

    if args.mode == "adapt_eval":
        ckpt = Path(args.adapt_ckpt) if args.adapt_ckpt else (out_dir / "best.pt")
        rec = bv3.eval_adapt_v3(
            args.task,
            ckpt,
            out_dir,
            device=args.device,
            split=args.split,
            allow_sealed_test=bool(args.allow_sealed_test),
            sealed_test_log=args.sealed_test_log,
            group5_stats=group5_stats,
            num_workers=int(args.num_workers),
            batch_size=int(args.batch_size) if args.batch_size is not None else 64,
            max_shots=int(args.max_shots),
            max_windows_per_shot=int(args.max_windows_per_shot),
        )
        print(
            f"[v3_eval_benchmarks] adapt_eval {args.task} ({args.split}): "
            f"NRMSE={rec['nrmse']:.4f} [{rec['ci_lo']:.4f}, {rec['ci_hi']:.4f}]",
            flush=True,
        )
        return 0

    parser.error(f"Unhandled mode {args.mode!r}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
