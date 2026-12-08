#!/usr/bin/env python3
"""Train, evaluate, zero-shot rollout, and aggregate TokaMark benchmark results on IGNITE MAST v2."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from tokamak_foundation_model.ignite.mast import paths, tasks
from tokamak_foundation_model.ignite.mast.v2 import tokamark_ft


def _parse_optional_bool(val: str) -> bool:
    s = str(val).strip().lower()
    if s in ("1", "true", "yes", "on"):
        return True
    if s in ("0", "false", "no", "off"):
        return False
    raise argparse.ArgumentTypeError(f"Expected boolean flag value, got {val!r}")


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="TokaMark downstream finetuning & zero-shot benchmark on IGNITE MAST v2"
    )
    p.add_argument(
        "--mode",
        choices=("train", "eval", "zeroshot", "aggregate"),
        default="train",
        help="Execution mode (default: train)",
    )
    p.add_argument(
        "--zeroshot",
        action="store_true",
        help="Alias for --mode zeroshot (task_4-4 unadapted rollout check)",
    )
    p.add_argument(
        "--aggregate",
        action="store_true",
        help="Alias for --mode aggregate (write tokamark_ft_b2s5000.{json,md})",
    )
    p.add_argument("--task", choices=list(tasks.ALL_TASKS), default="task_4-4")
    p.add_argument("--init", choices=("pretrained", "scratch"), default="pretrained")
    p.add_argument(
        "--split",
        choices=("val_report", "val_select", "val", "test"),
        default="val_report",
        help="Evaluation split (default: val_report; 'test' is strictly refused)",
    )
    p.add_argument(
        "--gpu",
        default=None,
        help="Optional GPU id if CUDA_VISIBLE_DEVICES is not already set by caller",
    )
    p.add_argument("--device", default="auto", help="Device string ('auto', 'cuda:0', 'cpu')")
    p.add_argument("--max_steps", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--accum_steps", type=int, default=None)
    p.add_argument("--history_s", type=float, default=None)
    p.add_argument("--ft_mode", choices=("lora", "full"), default=None)
    p.add_argument("--lora_rank", type=int, default=None)
    p.add_argument("--lora_alpha", type=float, default=None)
    p.add_argument("--lora_dropout", type=float, default=None)
    p.add_argument(
        "--use_v2_codec_tokens",
        nargs="?",
        const=True,
        default=None,
        type=_parse_optional_bool,
        help="Encode input frames 0..F_in-1 via frozen v2 codecs (default: True)",
    )
    p.add_argument("--stride_s", type=float, default=0.005)
    p.add_argument("--val_every", type=int, default=None)
    p.add_argument("--val_shots", type=int, default=None)
    p.add_argument("--backbone_lr", type=float, default=None)
    p.add_argument("--head_lr", type=float, default=None)
    p.add_argument("--ema_decay", type=float, default=None)
    p.add_argument("--warmup_steps", type=int, default=500)
    p.add_argument("--weight_decay", type=float, default=0.05)
    p.add_argument("--num_workers", type=int, default=24)
    p.add_argument("--out_dir", default=None)
    p.add_argument("--ckpt_path", default=str(tokamark_ft.DEFAULT_CKPT_PATH))
    p.add_argument("--ft_ckpt", default=None, help="Finetuned checkpoint path for --mode eval")
    p.add_argument("--actuator_stats_path", default=str(tokamark_ft.DEFAULT_ACTUATOR_STATS_PATH))
    p.add_argument("--codecs_dir", default=str(tokamark_ft.DEFAULT_CODECS_DIR))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--force", action="store_true")
    p.add_argument(
        "--zeroshot_shots",
        type=int,
        default=100,
        help="Number of evenly spaced val_report shots for zero-shot task_4-4 (0 = all)",
    )
    p.add_argument("--zeroshot_temperature", type=float, default=1.0)
    p.add_argument("--zeroshot_gumbel", type=float, default=3.0)
    p.add_argument(
        "--max_eval_shots",
        type=int,
        default=0,
        help="Optional cap on evaluation shots (0 = full val_report)",
    )
    p.add_argument("--runs_root", default=str(tokamark_ft.DEFAULT_RUNS_ROOT))
    p.add_argument("--eval_dir", default=str(tokamark_ft.DEFAULT_EVAL_DIR))
    return p


def _resolve_device(spec: str) -> str:
    if spec != "auto":
        return spec
    import torch

    return "cuda:0" if torch.cuda.is_available() else "cpu"


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    mode = args.mode
    if args.zeroshot:
        mode = "zeroshot"
    elif args.aggregate:
        mode = "aggregate"

    # Strict split hygiene: refuse 'test' before loading any data or CUDA context
    if args.split == "test":
        print(
            "refused: 'test' split is strictly held out and sealed; use --split val_report",
            file=sys.stderr,
        )
        return 2

    if args.gpu is not None and not os.environ.get("CUDA_VISIBLE_DEVICES"):
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    if mode == "aggregate":
        e_dir = paths.prepare_write_root(Path(args.eval_dir))
        tmp_dir = e_dir / f".tmp_agg_{os.getpid()}"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        try:
            payload = tokamark_ft.aggregate_tokamark_results(
                runs_root=args.runs_root,
                eval_dir=tmp_dir,
            )
            for ext in ("json", "md"):
                src = tmp_dir / f"tokamark_ft_b2s5000.{ext}"
                dst = e_dir / f"tokamark_ft_b2s5000.{ext}"
                if src.is_file():
                    os.replace(src, dst)
        finally:
            if tmp_dir.is_dir():
                for child in tmp_dir.iterdir():
                    child.unlink(missing_ok=True)
                tmp_dir.rmdir()
        print(
            f"[v2_eval_tokamark] aggregated {len(payload['tasks'])} tasks -> "
            f"{e_dir / 'tokamark_ft_b2s5000.{json,md}'}",
            flush=True,
        )
        return 0

    dev = _resolve_device(args.device)

    if mode == "zeroshot":
        out_dir = (
            Path(args.out_dir)
            if args.out_dir is not None
            else Path(args.runs_root) / "zeroshot_task_4-4"
        )
        explicit_workers = any(
            a == "--num_workers" or a.startswith("--num_workers=")
            for a in (argv if argv is not None else sys.argv[1:])
        )
        zs_workers = (
            min(int(args.num_workers), int(args.zeroshot_shots))
            if int(args.zeroshot_shots) > 0
            else int(args.num_workers)
        )
        if not explicit_workers:
            zs_workers = min(8, zs_workers)
        tokamark_ft.eval_zeroshot_task_4_4(
            out_dir,
            ckpt_path=args.ckpt_path,
            actuator_stats_path=args.actuator_stats_path,
            split=args.split,
            allow_test=False,
            max_shots=int(args.zeroshot_shots),
            temperature=float(args.zeroshot_temperature),
            gumbel=float(args.zeroshot_gumbel),
            seed=int(args.seed),
            batch_size=int(args.batch_size) if args.batch_size is not None else 128,
            num_workers=zs_workers,
            device=dev,
        )
        return 0

    task = tasks.load_task(args.task)
    out_dir = (
        Path(args.out_dir)
        if args.out_dir is not None
        else Path(args.runs_root) / args.task / args.init
    )

    if mode == "train":
        cfg = tokamark_ft.default_ft_config(
            task,
            init=args.init,
            ckpt_path=args.ckpt_path,
            actuator_stats_path=args.actuator_stats_path,
            codecs_dir=args.codecs_dir,
            use_v2_codec_tokens=args.use_v2_codec_tokens,
            ft_mode=args.ft_mode,
            lora_rank=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            batch_size=args.batch_size,
            accum_steps=args.accum_steps,
            history_s=args.history_s,
            max_steps=args.max_steps,
            stride_s=float(args.stride_s),
            val_every=args.val_every,
            val_shots=args.val_shots,
            backbone_lr=args.backbone_lr,
            head_lr=args.head_lr,
            ema_decay=args.ema_decay,
            warmup_steps=int(args.warmup_steps),
            weight_decay=float(args.weight_decay),
            seed=int(args.seed),
        )
        best_ckpt = tokamark_ft.train_tokamark_ft(
            task,
            cfg,
            out_dir,
            dev,
            num_workers=int(args.num_workers),
            force=bool(args.force),
        )
        tokamark_ft.eval_tokamark_ft(
            task,
            best_ckpt,
            out_dir,
            dev,
            split=args.split,
            allow_test=False,
            num_workers=int(args.num_workers),
            batch_size=max(128, cfg.batch_size),
            max_shots=int(args.max_eval_shots),
        )
        return 0

    if mode == "eval":
        ft_ckpt = Path(args.ft_ckpt) if args.ft_ckpt is not None else (out_dir / "best.pt")
        tokamark_ft.eval_tokamark_ft(
            task,
            ft_ckpt,
            out_dir,
            dev,
            split=args.split,
            allow_test=False,
            num_workers=int(args.num_workers),
            batch_size=int(args.batch_size) if args.batch_size is not None else 128,
            max_shots=int(args.max_eval_shots),
        )
        return 0

    parser.error(f"Unhandled mode {mode!r}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
