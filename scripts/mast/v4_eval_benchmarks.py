#!/usr/bin/env python3
"""Evaluate IGNITE MAST v4 (1B / 435M / 299M) on all 14 TokaMark G1–G4 + 3 GenToka Group 5 tasks.

Wraps ``IGNITEv4Model`` in :class:`IGNITEv4AsV3BackboneAdapter` so it plugs directly into the
exact TokaMark/GenToka ``benchmark_v3`` Mode 2 (``polish_v2``: bidirectional Group 5,
``last_valid_skip``, 4 kHz history actuator adapter, Smooth-NRMSE, 16x cross-shot shuffle pool,
``--compile 1``) pipeline with 100% TokaMark-legal actuator masking (v4 extra actuators 54..63
strictly zeroed with valid=0).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from tokamak_foundation_model.ignite.mast.v3 import benchmark_v3 as bv3
from tokamak_foundation_model.ignite.mast.v3 import group5_tasks as g5
from tokamak_foundation_model.ignite.mast.v4 import actuators_v4, dynamics_v4 as dv4

DEFAULT_V4_CKPT: Path = Path("/models/intermediate/mast/v4_5ms/runs/v4_1b_wsd_cooldown/best_physical.pt")
DEFAULT_V4_RUNS_ROOT: Path = Path("/models/intermediate/mast/v4_5ms/runs/adapt_v4_1b")
DEFAULT_V4_EVAL_DIR: Path = Path("/models/intermediate/mast/v4_5ms/eval/benchmarks_val_adapt_v4_1b")
DEFAULT_V4_SEALED_LOG: Path = Path("/models/intermediate/mast/v4_5ms/eval/SEALED_TEST_DONE_V4.json")


def _pad_acts_108_to_128(acts_108: torch.Tensor) -> torch.Tensor:
    """Zero-pad TokaMark-legal 108-D (54 val + 54 valid) actuators to v4 128-D (64 val + 64 valid)."""
    if acts_108.shape[-1] == actuators_v4.D_ACT_PACKED_V4:
        return acts_108
    if acts_108.shape[-1] != 108:
        raise ValueError(f"Expected 108-D or 128-D actuators, got {tuple(acts_108.shape)}")
    extra = actuators_v4.D_ACT_V4 - 54  # 10
    vals = F.pad(acts_108[..., :54], (0, extra))
    valids = F.pad(acts_108[..., 54:], (0, extra))
    return torch.cat([vals, valids], dim=-1)


class IGNITEv4AsV3BackboneAdapter(nn.Module):
    """Thin adapter exposing :class:`IGNITEv4Model` with the exact ``BenchmarkAdaptModelV3`` interface."""

    def __init__(self, v4_model: dv4.IGNITEv4Model) -> None:
        super().__init__()
        self.v4 = v4_model

    @property
    def cfg(self) -> dv4.IGNITEv4Config:
        return self.v4.cfg

    @property
    def tok(self) -> dv4.MultiModalTokenEmbeddingV4:
        return self.v4.tok

    def slice_modalities(
        self, active_modalities: Sequence[str], **_kwargs: Any
    ) -> IGNITEv4AsV3BackboneAdapter:
        return IGNITEv4AsV3BackboneAdapter(self.v4.slice_modalities(active_modalities))

    def encode(
        self,
        x_diag: Mapping[str, torch.Tensor] | torch.Tensor,
        acts_108: torch.Tensor,
        *,
        temporal_causal: bool = True,
    ) -> torch.Tensor:
        acts_128 = _pad_acts_108_to_128(acts_108)
        if isinstance(x_diag, dict):
            h_full = self.v4.encode(
                x_diag, acts_128, device_id=0, temporal_causal=temporal_causal
            )
        else:
            h_full = self.v4.encode_embeddings(
                x_diag, acts_128, device_id=0, temporal_causal=temporal_causal
            )
        # Strip prepended device_id token -> (B, F, N_tok, d_model)
        return self.v4.tok._strip_prefix(h_full)


def load_v4_backbone_adapter(
    ckpt_path: Path | str,
    *,
    use_ema: bool = True,
    dropout: float | None = None,
    grad_ckpt_mode: str = "none",
    device: str | torch.device = "cpu",
) -> IGNITEv4AsV3BackboneAdapter:
    """Load an ``IGNITEv4Model`` checkpoint (preferring EMA weights) into the benchmark adapter."""
    raw = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
    cfg_dict = dict(raw["cfg"])
    if dropout is not None:
        cfg_dict["dropout"] = float(dropout)
    cfg_dict["grad_ckpt_mode"] = str(grad_ckpt_mode)
    cfg = dv4.IGNITEv4Config.from_dict(cfg_dict)
    model = dv4.IGNITEv4Model(cfg)
    state = raw.get("ema_model") if (use_ema and raw.get("ema_model") is not None) else raw["model"]
    # Strip optional `_orig_mod.` prefix from torch.compile checkpoints
    clean_state = {
        (k[len("_orig_mod.") :] if k.startswith("_orig_mod.") else k): v for k, v in state.items()
    }
    model.load_state_dict(clean_state, strict=True)
    model.to(device=device)
    return IGNITEv4AsV3BackboneAdapter(model)


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("adapt", "eval", "aggregate"), default="adapt")
    p.add_argument("--adapt_ckpt", default="", help="Existing adapt best.pt for --mode eval")
    p.add_argument("--task", choices=list(bv3.ALL_BENCHMARK_TASKS), default="task_1-1")
    p.add_argument("--split", choices=("val_report", "val_select", "val", "test"), default="val_report")
    p.add_argument("--allow-sealed-test", dest="allow_sealed_test", action="store_true")
    p.add_argument("--sealed-test-log", dest="sealed_test_log", default=str(DEFAULT_V4_SEALED_LOG))
    p.add_argument("--ckpt_path", default=str(DEFAULT_V4_CKPT))
    p.add_argument("--use_ema", type=int, default=1)
    p.add_argument("--codecs_dir", default=str(bv3.DEFAULT_CODECS_DIR))
    p.add_argument("--actuator_stats_path", default=str(bv3.DEFAULT_ACTUATOR_STATS_PATH))
    p.add_argument("--group5_stats_path", default=str(bv3.DEFAULT_GROUP5_STATS_PATH))
    p.add_argument("--runs_root", default=str(DEFAULT_V4_RUNS_ROOT))
    p.add_argument("--eval_dir", default=str(DEFAULT_V4_EVAL_DIR))
    p.add_argument("--out_dir", default=None)
    p.add_argument("--device", default="auto")
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    # Polish v2 defaults for 1B
    p.add_argument("--ft_mode", choices=("full", "lora"), default="full")
    p.add_argument("--readout_mode", choices=("hybrid", "token_ev"), default="hybrid")
    p.add_argument("--loss_type", choices=("smooth_nrmse", "mse"), default="smooth_nrmse")
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--grad_ckpt_mode", choices=("none", "selective", "full"), default="selective")
    p.add_argument("--compile", type=int, default=1)
    p.add_argument("--shuffle_pool", type=int, default=16)
    p.add_argument("--max_steps", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--accum_steps", type=int, default=None)
    p.add_argument("--backbone_lr", type=float, default=None)
    p.add_argument("--head_lr", type=float, default=None)
    p.add_argument("--stride_s", type=float, default=0.005)
    p.add_argument("--scratch", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    args = _build_parser().parse_args(argv)
    dev = (
        torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )

    if args.mode == "aggregate":
        out_dir = Path(args.eval_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        res = bv3.aggregate_benchmark_results(
            runs_root=Path(args.runs_root),
            eval_dir=out_dir,
            split=args.split,
        )
        print(json.dumps(res.get("macros", {}), indent=2), flush=True)
        return 0

    if args.split == "test":
        bv3.check_sealed_test_guard(
            args.split,
            task_name=args.task,
            mode="adapt_v4_1b",
            allow_sealed_test=bool(args.allow_sealed_test),
            sealed_test_log=Path(args.sealed_test_log),
        )

    adapter = load_v4_backbone_adapter(
        args.ckpt_path,
        use_ema=bool(args.use_ema),
        dropout=args.dropout,
        grad_ckpt_mode=args.grad_ckpt_mode,
        device=dev,
    )
    print(
        f"[v4_eval_benchmarks] Loaded v4 backbone ({sum(p.numel() for p in adapter.parameters()) / 1e6:.2f}M) "
        f"for {args.task} ({args.ft_mode}, {args.loss_type}, compile={args.compile}, dev={dev})",
        flush=True,
    )

    cfg = bv3.default_adapt_config_v3(
        args.task,
        init="scratch" if bool(args.scratch) else "pretrained",
        readout_mode=args.readout_mode,
        ft_mode=args.ft_mode,
    )
    overrides: dict[str, Any] = {
        "loss_type": args.loss_type,
        "dropout": float(args.dropout),
        "compile_model": bool(args.compile),
        "shuffle_pool_factor": int(args.shuffle_pool),
        "stride_s": float(args.stride_s),
        "num_workers": int(args.num_workers),
        "seed": int(args.seed),
    }
    if args.max_steps is not None:
        overrides["max_steps"] = int(args.max_steps)
    if args.batch_size is not None:
        overrides["batch_size"] = int(args.batch_size)
    if args.accum_steps is not None:
        overrides["accum_steps"] = int(args.accum_steps)
    if args.backbone_lr is not None:
        overrides["backbone_lr"] = float(args.backbone_lr)
    if args.head_lr is not None:
        overrides["head_lr"] = float(args.head_lr)
    for k, v in overrides.items():
        if hasattr(cfg, k):
            setattr(cfg, k, v)

    out_dir = (
        Path(args.out_dir)
        if args.out_dir is not None
        else Path(args.runs_root) / "adapt" / args.task / ("scratch" if args.scratch else "pretrained")
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    g5_stats = None
    if bv3.is_group5_task(args.task):
        from tokamak_foundation_model.ignite.mast.v3 import group5_tasks as g5

        g5_path = Path(args.group5_stats_path)
        if not g5_path.is_file():
            g5_path = Path("/models/intermediate/mast/v3_5ms/codecs/group5_target_stats.json")
        g5_stats = g5.Group5TargetStats.load(g5_path)

    if args.mode == "eval":
        best_path = Path(args.adapt_ckpt) if str(args.adapt_ckpt).strip() else (out_dir / "best.pt")
        if not best_path.is_file():
            raise FileNotFoundError(f"--mode eval checkpoint not found: {best_path}")
    else:
        best_path = bv3.train_adapt_v3(
            args.task,
            cfg,
            out_dir,
            device=dev,
            num_workers=int(args.num_workers),
            force=True,
            group5_stats=g5_stats,
            pretrained_model=adapter,  # type: ignore[arg-type]
        )

    # Evaluate best.pt with the v4 backbone adapter (zero edits to benchmark_v3.py).
    _orig_load = bv3.load_adapt_model_v3

    def _load_v4_adapt_model(task: Any, ckpt_path: Path | str, device: torch.device) -> tuple[Any, Any, dict[str, Any]]:
        saved = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
        eval_cfg = cfg
        if isinstance(saved.get("cfg"), dict):
            for ck, cv in saved["cfg"].items():
                if hasattr(eval_cfg, ck):
                    setattr(eval_cfg, ck, cv)
        model = bv3.BenchmarkAdaptModelV3(task, eval_cfg, pretrained_model=adapter).to(device)  # type: ignore[arg-type]
        state = saved.get("state") or saved.get("ema") or saved.get("model") or saved
        clean_state = {
            (k[len("_orig_mod.") :] if k.startswith("_orig_mod.") else k): v
            for k, v in state.items()
        }
        model.load_state_dict(clean_state, strict=True)
        model.eval()
        return model, eval_cfg, saved

    bv3.load_adapt_model_v3 = _load_v4_adapt_model  # type: ignore[assignment]
    try:
        score = bv3.eval_adapt_v3(
            args.task,
            best_path,
            out_dir,
            device=dev,
            split=args.split,
            group5_stats=g5_stats,
            num_workers=int(args.num_workers),
            allow_sealed_test=bool(args.allow_sealed_test),
            sealed_test_log=Path(args.sealed_test_log),
        )
    finally:
        bv3.load_adapt_model_v3 = _orig_load  # type: ignore[assignment]

    print(f"[v4_eval_benchmarks] DONE {args.task}: {json.dumps(score, indent=2)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
