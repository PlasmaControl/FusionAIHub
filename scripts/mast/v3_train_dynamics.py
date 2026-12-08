#!/usr/bin/env python3
"""Train IGNITE MAST v3 (5 ms) Phase-B dynamics model (4-GPU torchrun ready).

Features:
- Native 5 ms cadence (``T = 80`` frames = 400 ms), 13 modalities (``527`` tokens/frame),
  ``TemporalRoPE`` (zero ``max_frames`` cap), ``SafeAttentionDispatch`` (FA4 for ``B <= 65535``
  with automatic SDPA fallback), and ordered-256 soft two-bin embeddings & CE loss.
- Benchmark-matched training masker (``15%`` ``k0=0``, ``25%`` ``k0=1``, ``60%`` ``k0 in [4, 60]``,
  ``30%`` modality-subset dropout, ``30%`` TokaMark-legal actuator-subset masking, ``10%`` CFG
  ``act_drop_p``, ``10%`` Group-5 inverse-control masking) + scheduled sampling (``0 -> 0.75``
  over 2,000 steps).
- Configurable DDP backend (``auto`` nccl -> coalesced bf16 gloo fallback, ``nccl``, ``gloo``).
- Cosine LR schedule (``1e-3 -> 1e-4``, ``warmup=300``), ``snapshot_every=1000``,
  ``loss_history.jsonl``, ``train_log.csv``, ``val_metrics.json``, resume / warm-start, and
  strict ``splits.json`` hygiene (``test`` split strictly held out).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, DistributedSampler

from tokamak_foundation_model.ignite.mast.v3 import dynamics_v3 as dv3


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="IGNITE MAST v3 (5 ms) Phase-B dynamics trainer",
        add_help=True,
    )
    p.add_argument("--cache_dir", default=str(dv3.DEFAULT_CACHE_DIR))
    p.add_argument("--out_dir", required=True)
    p.add_argument("--ddp_backend", default="auto", choices=("auto", "nccl", "gloo"))
    p.add_argument("--preset", default="custom", choices=("custom", "default_d1024", "smoke_d512"))

    # Architecture
    p.add_argument("--d_model", type=int, default=1024)
    p.add_argument("--depth", type=int, default=16)
    p.add_argument("--n_heads", type=int, default=16)
    p.add_argument("--ffn_mult", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--grad_ckpt", type=int, default=1)
    p.add_argument("--act_cross_attn", type=int, default=1)
    p.add_argument("--rope_base", type=float, default=10000.0)
    p.add_argument("--window_frames", type=int, default=dv3.TRAIN_FRAMES)

    # Optimization & schedule
    p.add_argument("--steps", type=int, default=20_000)
    p.add_argument("--max_steps", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--accum_steps", type=int, default=1)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--min_lr_ratio", type=float, default=0.1)  # 1e-3 -> 1e-4
    p.add_argument("--warmup_steps", type=int, default=300)
    p.add_argument("--beta1", type=float, default=0.9)
    p.add_argument("--beta2", type=float, default=0.95)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--amp_bf16", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)

    # Scheduled sampling & benchmark-matched masking
    p.add_argument("--ss_final_frac", type=float, default=0.75)
    p.add_argument("--ss_ramp_steps", type=int, default=2000)
    p.add_argument("--p_k0_zero", type=float, default=0.15)
    p.add_argument("--p_k0_one", type=float, default=0.25)
    p.add_argument("--k0_hist_min", type=int, default=4)
    p.add_argument("--k0_hist_max", type=int, default=60)
    p.add_argument("--p_mod_subset_drop", type=float, default=0.30)
    p.add_argument("--p_act_subset_mask", type=float, default=0.30)
    p.add_argument("--act_drop_p", type=float, default=0.10)
    p.add_argument("--p_group5_inverse", type=float, default=0.10)
    p.add_argument("--label_smoothing", type=float, default=0.0)
    p.add_argument("--mod_weights_json", default="")

    # Data & hygiene
    p.add_argument("--oversample_parquet", default="")
    p.add_argument("--no_oversample", action="store_true")
    p.add_argument("--train_cap", type=int, default=0)
    p.add_argument("--window_sample", default="live", choices=("live", "first"))
    p.add_argument("--val_window_sample", default="first", choices=("live", "first"))
    p.add_argument("--use_live", dest="use_live", action="store_true")
    p.add_argument("--no_use_live", dest="use_live", action="store_false")
    p.set_defaults(use_live=True)
    p.add_argument("--mask_absent", dest="mask_absent", action="store_true")
    p.add_argument("--no_mask_absent", dest="mask_absent", action="store_false")
    p.set_defaults(mask_absent=True)

    # Checkpointing & logging
    p.add_argument("--log_every", type=int, default=50)
    p.add_argument("--val_every", type=int, default=1000)
    p.add_argument("--val_windows", type=int, default=32)
    p.add_argument("--val_gen_k0", type=int, default=20)
    p.add_argument("--ckpt_every", type=int, default=1000)
    p.add_argument("--snapshot_every", type=int, default=1000)
    p.add_argument("--resume", default="")
    p.add_argument("--warm_start", default="")
    return p


def _cosine_lr(step: int, total_steps: int, base_lr: float, warmup_steps: int, min_lr_ratio: float) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * float(step + 1) / float(warmup_steps)
    denom = max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, float(step - warmup_steps) / float(denom)))
    cos_val = 0.5 * (1.0 + math.cos(math.pi * progress))
    mult = float(min_lr_ratio) + (1.0 - float(min_lr_ratio)) * cos_val
    return base_lr * mult


def _build_optimizer(
    model: dv3.IGNITEv3Model,
    *,
    lr: float,
    weight_decay: float,
    beta1: float,
    beta2: float,
) -> torch.optim.AdamW:
    decay: list[torch.nn.Parameter] = []
    no_decay: list[torch.nn.Parameter] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or "norm" in name or "embed" in name or name.endswith(".bias") or "chan_id" in name:
            no_decay.append(p)
        else:
            decay.append(p)
    groups = []
    if decay:
        groups.append({"params": decay, "weight_decay": float(weight_decay)})
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0})
    return torch.optim.AdamW(groups, lr=float(lr), betas=(float(beta1), float(beta2)))


def _move_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        "shots": batch["shots"],
        "codes": {k: v.to(device, non_blocking=True) for k, v in batch["codes"].items()},
        "soft_hi_weight": {
            k: v.to(device, non_blocking=True) for k, v in batch["soft_hi_weight"].items()
        },
        "actuators": batch["actuators"].to(device, non_blocking=True),
        "live": batch["live"].to(device, non_blocking=True),
        "present": batch["present"].to(device, non_blocking=True),
    }


@torch.no_grad()
def _run_validation(
    model: dv3.IGNITEv3Model,
    val_loader: DataLoader,
    mod_weights: dict[str, float],
    ddp: dv3.DDPContextV3,
    *,
    max_windows: int,
    gen_k0: int,
    use_bf16: bool,
) -> tuple[float, dict[str, float], float, dict[str, float]]:
    model.eval()
    gen = torch.Generator(device=ddp.device).manual_seed(1234 + ddp.rank)
    amp_enabled = bool(use_bf16 and ddp.device.type == "cuda")

    masked_losses: list[float] = []
    gen_losses: list[float] = []
    masked_pm: dict[str, list[float]] = {}
    gen_pm: dict[str, list[float]] = {}
    seen = 0

    for raw_batch in val_loader:
        batch = _move_batch(raw_batch, ddp.device)
        bsz = int(batch["actuators"].shape[0])
        with torch.autocast(device_type=ddp.device.type, dtype=torch.bfloat16, enabled=amp_enabled):
            pm_m: dict[str, float] = {}
            l_m = model.training_loss(
                batch["codes"],
                batch["actuators"],
                soft_hi_weight=batch["soft_hi_weight"],
                present=batch["present"],
                live=batch["live"],
                mod_weights=mod_weights,
                ss_frac=0.0,
                generator=gen,
                per_modality=pm_m,
                ratio_override=0.5,
                history_frames_override=0,
            )
            masked_losses.append(float(l_m.detach()))
            for k, v in pm_m.items():
                masked_pm.setdefault(k, []).append(v)

            n_fr = int(batch["actuators"].shape[1])
            k0_eff = min(max(1, int(gen_k0)), max(1, n_fr - 1)) if n_fr > 1 else 0
            pm_g: dict[str, float] = {}
            l_g = model.training_loss(
                batch["codes"],
                batch["actuators"],
                soft_hi_weight=batch["soft_hi_weight"],
                present=batch["present"],
                live=batch["live"],
                mod_weights=mod_weights,
                ss_frac=0.0,
                generator=gen,
                per_modality=pm_g,
                ratio_override=1.0,
                history_frames_override=k0_eff,
            )
            gen_losses.append(float(l_g.detach()))
            for k, v in pm_g.items():
                gen_pm.setdefault(k, []).append(v)

        seen += bsz
        if max_windows > 0 and seen >= max_windows:
            break

    val_loss = float(np.mean(masked_losses)) if masked_losses else float("nan")
    gen_loss = float(np.mean(gen_losses)) if gen_losses else float("nan")
    val_permod = {k: float(np.mean(v)) for k, v in masked_pm.items()}
    gen_permod = {k: float(np.mean(v)) for k, v in gen_pm.items()}

    if ddp.world_size > 1 and dist.is_initialized():
        stats = torch.tensor(
            [val_loss if math.isfinite(val_loss) else 0.0, gen_loss if math.isfinite(gen_loss) else 0.0, 1.0 if masked_losses else 0.0],
            device=ddp.device,
            dtype=torch.float64,
        )
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        denom = max(float(stats[2].item()), 1.0)
        val_loss = float(stats[0].item()) / denom
        gen_loss = float(stats[1].item()) / denom

    model.train()
    return val_loss, val_permod, gen_loss, gen_permod


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, sort_keys=False) + "\n")


def run(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if not args.use_live:
        raise ValueError("MAST v3 requires --use_live (padded tails must be masked out)")
    if not args.mask_absent:
        raise ValueError("MAST v3 requires --mask_absent (absent diagnostics must be masked out)")

    ddp = dv3.init_ddp_v3(args.ddp_backend)
    cache_dir = Path(args.cache_dir)
    out_dir = Path(args.out_dir)
    total_steps = int(args.max_steps) if args.max_steps is not None else int(args.steps)

    # Resolve modalities from cache manifest if present, else canonical v3 layout
    if (cache_dir / "_codec_manifest.json").is_file():
        modalities = dv3.modality_specs_from_v3_manifest(cache_dir)
    else:
        modalities = dv3.CANONICAL_MODALITIES_V3

    if args.preset == "default_d1024":
        d_model, depth, n_heads = 1024, 16, 16
    elif args.preset == "smoke_d512":
        d_model, depth, n_heads = 512, 12, 8
    else:
        d_model, depth, n_heads = int(args.d_model), int(args.depth), int(args.n_heads)

    cfg = dv3.IGNITEv3Config(
        modalities=modalities,
        d_model=d_model,
        depth=depth,
        n_heads=n_heads,
        ffn_mult=int(args.ffn_mult),
        dropout=float(args.dropout),
        grad_checkpointing=bool(int(args.grad_ckpt)),
        dt_s=dv3.DT_FRAME_S,
        rope_base=float(args.rope_base),
        rope_t_ref_s=dv3.DT_FRAME_S,
        actuator_dim=dv3.ACTUATOR_DIM,
        act_cross_attn=bool(int(args.act_cross_attn)),
        ss_ramp_final_frac=float(args.ss_final_frac),
        ss_ramp_steps=int(args.ss_ramp_steps),
        train_frames=int(args.window_frames),
    )
    mask_cfg = dv3.V3MaskConfig(
        p_k0_zero=float(args.p_k0_zero),
        p_k0_one=float(args.p_k0_one),
        k0_hist_min=int(args.k0_hist_min),
        k0_hist_max=int(args.k0_hist_max),
        p_mod_subset_drop=float(args.p_mod_subset_drop),
        p_act_subset_mask=float(args.p_act_subset_mask),
        act_drop_p=float(args.act_drop_p),
        p_group5_inverse=float(args.p_group5_inverse),
        label_smoothing=float(args.label_smoothing),
    )
    mod_weights = dv3.resolve_mod_weights_v3(
        args.mod_weights_json, [m.name for m in cfg.modalities]
    )

    if ddp.is_main:
        out_dir.mkdir(parents=True, exist_ok=True)

    train_shots, val_shots, _test_shots_held_out = dv3.resolve_v3_split(
        cache_dir,
        out_dir=out_dir if ddp.is_main else None,
        train_cap=int(args.train_cap),
        write=ddp.is_main,
        log=print if ddp.is_main else None,
    )
    if not train_shots:
        raise RuntimeError(f"No cached train shots found in {cache_dir}")

    oversample_weights = None
    if not args.no_oversample:
        cand_pq = (
            Path(args.oversample_parquet)
            if str(args.oversample_parquet).strip()
            else cache_dir / "tokeye_elm_oversample.parquet"
        )
        oversample_weights = dv3.load_oversample_weights(cand_pq)

    torch.manual_seed(int(args.seed) + ddp.rank)
    np.random.seed(int(args.seed) + ddp.rank)

    model = dv3.IGNITEv3Model(cfg).to(ddp.device)
    optimizer = _build_optimizer(
        model,
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
        beta1=float(args.beta1),
        beta2=float(args.beta2),
    )

    start_step = 0
    resume_path = str(args.resume).strip()
    warm_start_path = str(args.warm_start).strip()
    if resume_path:
        ckpt = torch.load(Path(resume_path), map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"], strict=True)
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        start_step = int(ckpt.get("step", 0))
        if ddp.is_main:
            print(f"[v3_train_dynamics] resumed from {resume_path} at step {start_step}", flush=True)
    elif warm_start_path:
        ckpt = torch.load(Path(warm_start_path), map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"], strict=True)
        if ddp.is_main:
            print(f"[v3_train_dynamics] warm-started weights from {warm_start_path}", flush=True)

    # Broadcast rank-0 parameters so all ranks start bit-identical
    if ddp.world_size > 1 and dist.is_initialized():
        for p in model.parameters():
            dist.broadcast(p.data, src=0)

    if ddp.is_main:
        n_params = sum(p.numel() for p in model.parameters())
        cfg_doc = {
            "model_cfg": cfg.to_dict(),
            "mask_cfg": {
                "p_k0_zero": mask_cfg.p_k0_zero,
                "p_k0_one": mask_cfg.p_k0_one,
                "k0_hist_min": mask_cfg.k0_hist_min,
                "k0_hist_max": mask_cfg.k0_hist_max,
                "p_mod_subset_drop": mask_cfg.p_mod_subset_drop,
                "p_act_subset_mask": mask_cfg.p_act_subset_mask,
                "act_drop_p": mask_cfg.act_drop_p,
                "p_group5_inverse": mask_cfg.p_group5_inverse,
                "label_smoothing": mask_cfg.label_smoothing,
            },
            "mod_weights": mod_weights,
            "n_params": int(n_params),
            "steps": total_steps,
            "start_step": start_step,
            "batch_size": int(args.batch_size),
            "accum_steps": int(args.accum_steps),
            "world_size": ddp.world_size,
            "effective_batch": int(args.batch_size) * ddp.world_size * int(args.accum_steps),
            "ddp_backend": ddp.backend,
            "lr": float(args.lr),
            "min_lr_ratio": float(args.min_lr_ratio),
            "warmup_steps": int(args.warmup_steps),
            "weight_decay": float(args.weight_decay),
            "grad_clip": float(args.grad_clip),
            "amp_bf16": bool(int(args.amp_bf16)),
            "snapshot_every": int(args.snapshot_every),
            "ckpt_every": int(args.ckpt_every),
            "val_every": int(args.val_every),
            "cache_dir": str(cache_dir),
            "out_dir": str(out_dir),
            "n_train_shots": len(train_shots),
            "n_val_shots": len(val_shots),
            "test_held_out": True,
        }
        dv3.save_json_atomic(cfg_doc, out_dir / "config.json", indent=2)
        print(
            f"[v3_train_dynamics] {n_params / 1e6:.2f}M params | d={cfg.d_model} L={cfg.depth} "
            f"H={cfg.n_heads} | S={cfg.tokens_per_frame} tok/f | F={cfg.train_frames} (5ms) | "
            f"world={ddp.world_size} ({ddp.backend}) | eff_bs={cfg_doc['effective_batch']} | "
            f"steps={start_step}->{total_steps}",
            flush=True,
        )

    train_ds = dv3.V3FrameCodeDataset(
        cache_dir,
        train_shots,
        cfg.modalities,
        window_frames=cfg.train_frames,
        use_live=True,
        mask_absent=True,
        window_sample=args.window_sample,
        oversample_weights=oversample_weights,
        seed=int(args.seed),
    )
    collator = dv3.V3TrainingCollator(cfg.modalities)
    train_sampler = (
        DistributedSampler(
            train_ds, num_replicas=ddp.world_size, rank=ddp.rank, shuffle=True, drop_last=False
        )
        if ddp.world_size > 1
        else None
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=int(args.batch_size),
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=int(args.num_workers),
        collate_fn=collator,
        pin_memory=(ddp.device.type == "cuda"),
        drop_last=False,
    )

    val_loader: DataLoader | None = None
    if val_shots:
        # Deterministically permute val_shots so val_windows spans all MAST
        # campaigns (including later shots with camera_rgb and mirnov_cc).
        val_rng = np.random.default_rng(int(args.seed) + 777)
        val_shots_eval = [val_shots[i] for i in val_rng.permutation(len(val_shots))]
        val_ds = dv3.V3FrameCodeDataset(
            cache_dir,
            val_shots_eval,
            cfg.modalities,
            window_frames=cfg.train_frames,
            use_live=True,
            mask_absent=True,
            window_sample=args.val_window_sample,
            seed=int(args.seed) + 777,
        )
        val_sampler = (
            DistributedSampler(
                val_ds, num_replicas=ddp.world_size, rank=ddp.rank, shuffle=False, drop_last=False
            )
            if ddp.world_size > 1
            else None
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=min(int(args.batch_size), max(1, len(val_ds))),
            shuffle=False,
            sampler=val_sampler,
            num_workers=min(int(args.num_workers), 2),
            collate_fn=collator,
            pin_memory=(ddp.device.type == "cuda"),
        )

    amp_enabled = bool(int(args.amp_bf16) and ddp.device.type == "cuda")
    accum_steps = max(1, int(args.accum_steps))
    train_gen = torch.Generator(device=ddp.device).manual_seed(int(args.seed) + 1009 * (ddp.rank + 1))

    epoch = 0
    data_iter = iter(train_loader)
    hist_path = out_dir / "loss_history.jsonl"
    best_val_loss = float("inf")
    model.train()

    for step in range(start_step + 1, total_steps + 1):
        t0 = time.monotonic()
        lr_now = _cosine_lr(
            step - 1, total_steps, float(args.lr), int(args.warmup_steps), float(args.min_lr_ratio)
        )
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now
        ss_now = model.ss_fraction(step - 1)

        optimizer.zero_grad(set_to_none=True)
        loss_acc = 0.0
        for _ in range(accum_steps):
            try:
                raw_batch = next(data_iter)
            except StopIteration:
                epoch += 1
                train_ds.set_epoch(epoch)
                if train_sampler is not None:
                    train_sampler.set_epoch(epoch)
                data_iter = iter(train_loader)
                raw_batch = next(data_iter)

            batch = _move_batch(raw_batch, ddp.device)
            with torch.autocast(
                device_type=ddp.device.type, dtype=torch.bfloat16, enabled=amp_enabled
            ):
                loss = model.training_loss(
                    batch["codes"],
                    batch["actuators"],
                    soft_hi_weight=batch["soft_hi_weight"],
                    present=batch["present"],
                    live=batch["live"],
                    mod_weights=mod_weights,
                    ss_frac=ss_now,
                    mask_cfg=mask_cfg,
                    generator=train_gen,
                    label_smoothing=mask_cfg.label_smoothing,
                )
            (loss / float(accum_steps)).backward()
            loss_acc += float(loss.detach()) / float(accum_steps)

        dv3.all_reduce_gradients_v3(model, ddp)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), float(args.grad_clip)))
        if math.isfinite(loss_acc) and math.isfinite(grad_norm):
            optimizer.step()
        else:
            optimizer.zero_grad(set_to_none=True)

        dt_step = time.monotonic() - t0

        do_log = (step % max(1, int(args.log_every)) == 0) or step == 1 or step == total_steps
        do_val = val_loader is not None and (
            (int(args.val_every) > 0 and step % int(args.val_every) == 0) or step == total_steps
        )
        do_snap = (int(args.snapshot_every) > 0 and step % int(args.snapshot_every) == 0) or (
            step == total_steps
        )
        do_ckpt = (int(args.ckpt_every) > 0 and step % int(args.ckpt_every) == 0) or do_snap

        rec: dict[str, Any] = {
            "step": step,
            "loss": loss_acc,
            "lr": lr_now,
            "ss": ss_now,
            "grad_norm": grad_norm,
            "sec_per_step": round(dt_step, 4),
        }

        if do_val:
            assert val_loader is not None
            val_loss, val_pm, gen_loss, gen_pm = _run_validation(
                model,
                val_loader,
                mod_weights,
                ddp,
                max_windows=int(args.val_windows),
                gen_k0=int(args.val_gen_k0),
                use_bf16=bool(int(args.amp_bf16)),
            )
            rec["val_loss"] = val_loss
            rec["gen_loss"] = gen_loss
            rec["val_permod"] = val_pm
            rec["gen_permod"] = gen_pm
            if ddp.is_main and math.isfinite(val_loss) and val_loss < best_val_loss:
                best_val_loss = val_loss
                dv3.save_v3_checkpoint(
                    out_dir / "dynamics_best_val.pt",
                    model,
                    optimizer=optimizer,
                    step=step,
                    extra={"val_loss": val_loss, "gen_loss": gen_loss},
                )

        if ddp.is_main and (do_log or do_val):
            _append_jsonl(hist_path, rec)
            if do_val:
                dv3.export_train_logs_and_metrics_v3(out_dir)
                print(
                    f"[v3_train_dynamics] step {step}/{total_steps} loss={loss_acc:.4f} "
                    f"val={rec['val_loss']:.4f} gen={rec['gen_loss']:.4f} "
                    f"lr={lr_now:.2e} ss={ss_now:.2f} gnorm={grad_norm:.2f} ({dt_step:.2f}s/step)",
                    flush=True,
                )
            else:
                print(
                    f"[v3_train_dynamics] step {step}/{total_steps} loss={loss_acc:.4f} "
                    f"lr={lr_now:.2e} ss={ss_now:.2f} gnorm={grad_norm:.2f} ({dt_step:.2f}s/step)",
                    flush=True,
                )

        if ddp.is_main and do_ckpt:
            dv3.save_v3_checkpoint(out_dir / "dynamics_latest.pt", model, optimizer=optimizer, step=step)
        if ddp.is_main and do_snap:
            dv3.save_v3_checkpoint(
                out_dir / f"dynamics_step{step}.pt", model, optimizer=optimizer, step=step
            )

    if ddp.is_main and hist_path.is_file():
        dv3.export_train_logs_and_metrics_v3(out_dir)

    if ddp.world_size > 1 and dist.is_initialized():
        dist.barrier()
    return 0


def main(argv: list[str] | None = None) -> int:
    return run(argv)


if __name__ == "__main__":
    raise SystemExit(main())
