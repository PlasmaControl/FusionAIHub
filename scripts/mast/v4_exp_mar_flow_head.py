"""15-min Small-Scale Pass/Fail Gate for Pitch #1: MAR Rectified-Flow Head.

Compares 3 matched arms sharing an identical ~18M causal spatial-temporal
Transformer (L=6, D=384, H=6) on N=500 train / N=100 val MAST v4_fpp_5ms shots
across 4 modalities (237 tok/f: efit_scalars=17, magnetics_slow=140, rbb=16,
mirnov_omv=64):
  1. discrete_ce     -- Soft-target CE on Ordered-256 + CE on FSQ-1000
  2. continuous_mse  -- Direct continuous MSE regression
  3. mar_flow        -- Typed RectifiedFlowHead (d_x=1 scalars, d_x=4 FSQ)

Usage:
  CUDA_VISIBLE_DEVICES=0 bash scripts/mast/py.sh scripts/mast/v4_exp_mar_flow_head.py \
      --steps 2000 --out_dir /models/intermediate/mast/v4_fpp_5ms/eval/exp_mar_flow_head
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from tokamak_foundation_model.ignite.codec import SpectroCodec
from tokamak_foundation_model.ignite.mast.v4.flow_head import (
    RectifiedFlowHead,
    fsq_indices_to_codes,
    ordered256_soft_to_continuous,
)
from tokamak_foundation_model.ignite.mast.v4.rbb_codec_v4 import (
    RBB5msCodec,
    RBBCodecConfig,
)

# Modality slice layout (S = 237 tokens/frame)
N_EFIT = 17
N_MAG = 140
N_SCALAR = N_EFIT + N_MAG  # 157
N_RBB = 16
N_MIRNOV = 64
N_FSQ = N_RBB + N_MIRNOV  # 80
S_TOTAL = N_SCALAR + N_FSQ  # 237

SL_EFIT = slice(0, N_EFIT)
SL_MAG = slice(N_EFIT, N_SCALAR)
SL_SCALAR = slice(0, N_SCALAR)
SL_RBB = slice(N_SCALAR, N_SCALAR + N_RBB)
SL_MIRNOV = slice(N_SCALAR + N_RBB, S_TOTAL)
SL_FSQ = slice(N_SCALAR, S_TOTAL)


# ---------------------------------------------------------------------------
# Data loading (strictly train/val from splits.json, NEVER test)
# ---------------------------------------------------------------------------

def _is_present(d: dict[str, Any], key: str) -> bool:
    p = d["present"].get(key, False)
    if isinstance(p, Tensor):
        return bool(p.any().item())
    return bool(p)


def load_shot_subset(
    cache_dir: Path,
    shot_ids: list[int],
    n_target: int,
    min_frames: int,
    seed: int,
) -> list[dict[str, Tensor]]:
    rng = random.Random(seed)
    ids = list(shot_ids)
    rng.shuffle(ids)
    shots: list[dict[str, Tensor]] = []
    req = ("efit_scalars", "magnetics_slow", "rbb", "mirnov_omv")
    for sid in ids:
        if len(shots) >= n_target:
            break
        p = cache_dir / f"{sid}.pt"
        if not p.exists():
            continue
        d = torch.load(p, map_location="cpu", weights_only=False)
        n_live = int(d.get("n_live", 0))
        if n_live < min_frames:
            continue
        if not all(_is_present(d, k) for k in req):
            continue
        efit_c = d["codes"]["efit_scalars"][:n_live].to(torch.int16)
        mag_c = d["codes"]["magnetics_slow"][:n_live].to(torch.int16)
        efit_s = d["soft_hi_weight"]["efit_scalars"][:n_live].to(torch.float16)
        mag_s = d["soft_hi_weight"]["magnetics_slow"][:n_live].to(torch.float16)
        rbb_c = d["codes"]["rbb"][:n_live].to(torch.int16)
        mir_c = d["codes"]["mirnov_omv"][:n_live].to(torch.int16)
        act = torch.nan_to_num(d["actuators"][:n_live].float(), nan=0.0, posinf=0.0, neginf=0.0)
        act = act.clamp(-10.0, 10.0).to(torch.float16)

        shots.append(
            {
                "shot": torch.tensor(sid, dtype=torch.int64),
                "scalar_codes": torch.cat([efit_c, mag_c], dim=-1),       # (F, 157) int16
                "scalar_soft": torch.cat([efit_s, mag_s], dim=-1),        # (F, 157) fp16
                "fsq_codes": torch.cat([rbb_c, mir_c], dim=-1),           # (F, 80)  int16
                "actuators": act,                                         # (F, 152) fp16
            }
        )
    if len(shots) < n_target:
        print(f"[warn] Requested {n_target} shots, found {len(shots)} with all 4 modalities.")
    return shots


def sample_batch(
    shots: list[dict[str, Tensor]],
    batch_size: int,
    t_len: int,
    device: torch.device,
    rng: random.Random,
) -> dict[str, Tensor]:
    sc_codes, sc_soft, fq_codes, acts = [], [], [], []
    for _ in range(batch_size):
        sh = shots[rng.randrange(len(shots))]
        n_f = sh["scalar_codes"].shape[0]
        start = rng.randint(0, n_f - t_len)
        sl = slice(start, start + t_len)
        sc_codes.append(sh["scalar_codes"][sl])
        sc_soft.append(sh["scalar_soft"][sl])
        fq_codes.append(sh["fsq_codes"][sl])
        acts.append(sh["actuators"][sl])
    return {
        "scalar_codes": torch.stack(sc_codes).to(device=device, dtype=torch.long),
        "scalar_soft": torch.stack(sc_soft).to(device=device, dtype=torch.float32),
        "fsq_codes": torch.stack(fq_codes).to(device=device, dtype=torch.long),
        "actuators": torch.stack(acts).to(device=device, dtype=torch.float32),
    }


# ---------------------------------------------------------------------------
# Shared ~18M Causal Spatial-Temporal Transformer (L=6, D=384, H=6)
# ---------------------------------------------------------------------------

class _RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        norm = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(x.dtype) * self.weight


class _SwiGLU(nn.Module):
    def __init__(self, d: int, hidden: int) -> None:
        super().__init__()
        self.w12 = nn.Linear(d, 2 * hidden, bias=False)
        self.w3 = nn.Linear(hidden, d, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(a) * b)


class _FactorizedSTBlock(nn.Module):
    """Bidirectional spatial attention within frame + causal temporal attention."""

    def __init__(self, d: int, n_heads: int, ffn_hidden: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d // n_heads

        self.norm_s = _RMSNorm(d)
        self.qkv_s = nn.Linear(d, 3 * d, bias=False)
        self.proj_s = nn.Linear(d, d, bias=False)

        self.norm_t = _RMSNorm(d)
        self.qkv_t = nn.Linear(d, 3 * d, bias=False)
        self.proj_t = nn.Linear(d, d, bias=False)

        self.norm_f = _RMSNorm(d)
        self.ffn = _SwiGLU(d, ffn_hidden)

    def _attn(self, x: Tensor, qkv_layer: nn.Linear, proj_layer: nn.Linear, causal: bool) -> Tensor:
        b, n, d = x.shape
        qkv = qkv_layer(x).reshape(b, n, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
        return proj_layer(y.transpose(1, 2).reshape(b, n, d))

    def forward(self, x: Tensor) -> Tensor:
        # x: (B, T, S, D)
        b, t, s, d = x.shape
        # Spatial attention per frame
        xs = self.norm_s(x).reshape(b * t, s, d)
        x = x + self._attn(xs, self.qkv_s, self.proj_s, causal=False).reshape(b, t, s, d)
        # Causal temporal attention per token slot
        xt = self.norm_t(x).permute(0, 2, 1, 3).reshape(b * s, t, d)
        x = x + self._attn(xt, self.qkv_t, self.proj_t, causal=True).reshape(b, s, t, d).permute(0, 2, 1, 3)
        # FFN
        x = x + self.ffn(self.norm_f(x))
        return x


class PlasmaWorldModelArm(nn.Module):
    """Unified wrapper supporting discrete_ce, continuous_mse, and mar_flow arms."""

    def __init__(
        self,
        arm: str,
        d_model: int = 384,
        n_layers: int = 6,
        n_heads: int = 6,
        ffn_hidden: int = 1024,
        max_t: int = 32,
        d_act: int = 152,
        flow_mlp: int = 512,
        flow_blocks: int = 3,
        diff_mul: int = 4,
    ) -> None:
        super().__init__()
        assert arm in ("discrete_ce", "continuous_mse", "mar_flow")
        self.arm = arm
        self.d_model = d_model

        if arm == "discrete_ce":
            self.emb_scalar = nn.Embedding(256, d_model)
            self.emb_fsq = nn.Embedding(1000, d_model)
        else:
            self.in_scalar = nn.Linear(1, d_model)
            self.in_fsq = nn.Linear(4, d_model)

        self.slot_embed = nn.Parameter(torch.randn(1, 1, S_TOTAL, d_model) * 0.02)
        self.time_embed = nn.Parameter(torch.randn(1, max_t, 1, d_model) * 0.02)
        self.act_in = nn.Linear(d_act, d_model)
        self.act_next = nn.Linear(d_act, d_model)

        self.blocks = nn.ModuleList(
            [_FactorizedSTBlock(d_model, n_heads, ffn_hidden) for _ in range(n_layers)]
        )
        self.norm_out = _RMSNorm(d_model)

        if arm == "discrete_ce":
            self.head_scalar = nn.Linear(d_model, 256)
            self.head_fsq = nn.Linear(d_model, 1000)
        elif arm == "continuous_mse":
            self.head_scalar = nn.Linear(d_model, 1)
            self.head_fsq = nn.Linear(d_model, 4)
        else:
            self.head_scalar = RectifiedFlowHead(
                d_cond=d_model, d_x=1, d_mlp=flow_mlp, n_blocks=flow_blocks, diff_mul=diff_mul
            )
            self.head_fsq = RectifiedFlowHead(
                d_cond=d_model, d_x=4, d_mlp=flow_mlp, n_blocks=flow_blocks, diff_mul=diff_mul
            )

    def encode_trunk(self, batch: dict[str, Tensor]) -> Tensor:
        """Return next-frame conditioning hidden state h: (B, T-1, S, D)."""
        sc_codes = batch["scalar_codes"]
        sc_soft = batch["scalar_soft"]
        fq_codes = batch["fsq_codes"]
        act = batch["actuators"]
        t = sc_codes.shape[1]

        if self.arm == "discrete_ce":
            e_sc = self.emb_scalar(sc_codes[:, :-1].clamp(0, 255))
            e_fq = self.emb_fsq(fq_codes[:, :-1].clamp(0, 999))
        else:
            x_sc = ordered256_soft_to_continuous(sc_codes[:, :-1], sc_soft[:, :-1], symmetric=True).unsqueeze(-1)
            x_fq = fsq_indices_to_codes(fq_codes[:, :-1])
            e_sc = self.in_scalar(x_sc)
            e_fq = self.in_fsq(x_fq)

        x = torch.cat([e_sc, e_fq], dim=2)  # (B, T-1, S, D)
        x = x + self.slot_embed + self.time_embed[:, : t - 1] + self.act_in(act[:, :-1]).unsqueeze(2)
        for blk in self.blocks:
            x = blk(x)
        h = self.norm_out(x)
        # Condition prediction of frame t+1 on next-frame actuator a_{t+1}
        h = h + self.act_next(act[:, 1:]).unsqueeze(2)
        return h

    def compute_loss(self, batch: dict[str, Tensor]) -> tuple[Tensor, dict[str, float]]:
        h = self.encode_trunk(batch)
        h_sc = h[:, :, SL_SCALAR]
        h_fq = h[:, :, SL_FSQ]

        tgt_sc_codes = batch["scalar_codes"][:, 1:].clamp(0, 255)
        tgt_sc_soft = batch["scalar_soft"][:, 1:].clamp(0.0, 1.0)
        tgt_fq_codes = batch["fsq_codes"][:, 1:].clamp(0, 999)

        if self.arm == "discrete_ce":
            logits_sc = self.head_scalar(h_sc).float()  # (B, T-1, 157, 256)
            logp = F.log_softmax(logits_sc, dim=-1)
            lo = tgt_sc_codes
            hi = (lo + 1).clamp(max=255)
            nll_lo = -logp.gather(-1, lo.unsqueeze(-1)).squeeze(-1)
            nll_hi = -logp.gather(-1, hi.unsqueeze(-1)).squeeze(-1)
            loss_sc = ((1.0 - tgt_sc_soft) * nll_lo + tgt_sc_soft * nll_hi).mean()

            logits_fq = self.head_fsq(h_fq).float()
            loss_fq = F.cross_entropy(logits_fq.reshape(-1, 1000), tgt_fq_codes.reshape(-1))
            loss = loss_sc + loss_fq
            return loss, {"loss_sc": float(loss_sc.item()), "loss_fq": float(loss_fq.item())}

        tgt_sc_cont = ordered256_soft_to_continuous(tgt_sc_codes, tgt_sc_soft, symmetric=True).unsqueeze(-1)
        tgt_fq_cont = fsq_indices_to_codes(tgt_fq_codes)

        if self.arm == "continuous_mse":
            pred_sc = self.head_scalar(h_sc).float()
            pred_fq = self.head_fsq(h_fq).float()
            loss_sc = F.mse_loss(pred_sc, tgt_sc_cont.float())
            loss_fq = F.mse_loss(pred_fq, tgt_fq_cont.float())
            loss = loss_sc + loss_fq
            return loss, {"loss_sc": float(loss_sc.item()), "loss_fq": float(loss_fq.item())}

        loss_sc = self.head_scalar.loss(h_sc, tgt_sc_cont)
        loss_fq = self.head_fsq.loss(h_fq, tgt_fq_cont)
        loss = loss_sc + loss_fq
        return loss, {"loss_sc": float(loss_sc.item()), "loss_fq": float(loss_fq.item())}


# ---------------------------------------------------------------------------
# Metrics: Scalar NRMSE, RBB Sobel Sharpness, Mirnov 2D Spectral Corr, Overhead
# ---------------------------------------------------------------------------

def sobel_edge_sharpness(img: Tensor) -> Tensor:
    """Mean Sobel gradient magnitude per image for (N, 1, H, W) tensor."""
    kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=img.device).view(1, 1, 3, 3)
    ky = kx.transpose(-1, -2)
    gx = F.conv2d(img.float(), kx, padding=1)
    gy = F.conv2d(img.float(), ky, padding=1)
    return torch.sqrt(gx * gx + gy * gy + 1e-12).mean(dim=(1, 2, 3))


def batch_pearson_corr2d(pred: Tensor, target: Tensor) -> Tensor:
    """Per-sample 2D Pearson correlation over (C, F, T) spectrograms."""
    p = pred.float().reshape(pred.shape[0], -1)
    t = target.float().reshape(target.shape[0], -1)
    p = p - p.mean(dim=-1, keepdim=True)
    t = t - t.mean(dim=-1, keepdim=True)
    num = (p * t).sum(dim=-1)
    den = torch.sqrt(p.pow(2).sum(dim=-1) * t.pow(2).sum(dim=-1) + 1e-12)
    return num / den


@torch.no_grad()
def evaluate_arm(
    model: PlasmaWorldModelArm,
    val_shots: list[dict[str, Tensor]],
    rbb_codec: RBB5msCodec,
    mirnov_codec: SpectroCodec,
    t_len: int,
    device: torch.device,
    flow_steps: int = 10,
) -> dict[str, float]:
    model.eval()
    rng = random.Random(12345)
    gen = torch.Generator(device=device).manual_seed(777)

    # Build deterministic validation batches: 2 windows per val shot -> 200 windows
    val_batches: list[dict[str, Tensor]] = []
    windows: list[tuple[int, int]] = []
    for i, sh in enumerate(val_shots):
        n_f = sh["scalar_codes"].shape[0]
        for frac in (0.30, 0.65):
            st = min(max(0, int(frac * (n_f - t_len))), n_f - t_len)
            windows.append((i, st))

    bs = 16
    for idx0 in range(0, len(windows), bs):
        chunk = windows[idx0 : idx0 + bs]
        val_batches.append(
            {
                "scalar_codes": torch.stack([val_shots[i]["scalar_codes"][st : st + t_len] for i, st in chunk]).to(device, torch.long),
                "scalar_soft": torch.stack([val_shots[i]["scalar_soft"][st : st + t_len] for i, st in chunk]).to(device, torch.float32),
                "fsq_codes": torch.stack([val_shots[i]["fsq_codes"][st : st + t_len] for i, st in chunk]).to(device, torch.long),
                "actuators": torch.stack([val_shots[i]["actuators"][st : st + t_len] for i, st in chunk]).to(device, torch.float32),
            }
        )

    gt_sc_all, pred_sc_s1_all, pred_sc_mean_all = [], [], []
    rbb_sharp_pred, rbb_sharp_gt, rbb_psnr = [], [], []
    mirnov_corr2d = []

    bins_01 = torch.arange(256, device=device, dtype=torch.float32) / 255.0

    for b_idx, batch in enumerate(val_batches):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            h = model.encode_trunk(batch)
        h_sc = h[:, :, SL_SCALAR]
        h_fq = h[:, :, SL_FSQ]

        # Exact continuous scalar ground truth in [0, 1]
        gt_sc = ordered256_soft_to_continuous(
            batch["scalar_codes"][:, 1:], batch["scalar_soft"][:, 1:], symmetric=False
        )
        gt_sc_all.append(gt_sc.cpu())

        if model.arm == "discrete_ce":
            logits_sc = model.head_scalar(h_sc).float()
            probs_sc = F.softmax(logits_sc, dim=-1)
            mean_sc = (probs_sc * bins_01).sum(dim=-1)
            flat_p = probs_sc.reshape(-1, 256)
            samp_idx = torch.multinomial(flat_p, 1, generator=gen).reshape(probs_sc.shape[:-1])
            s1_sc = samp_idx.float() / 255.0

            # Decode last frame (t = T-1) of each window for RBB & Mirnov (200 frames total)
            logits_fq_last = model.head_fsq(h_fq[:, -1]).float()  # (B, 80, 1000)
            probs_fq = F.softmax(logits_fq_last, dim=-1)
            fq_samp = torch.multinomial(probs_fq.reshape(-1, 1000), 1, generator=gen).reshape(logits_fq_last.shape[:2])
            z_pred_last = fsq_indices_to_codes(fq_samp)  # (B, 80, 4)
        elif model.arm == "continuous_mse":
            pred_sc = ((model.head_scalar(h_sc).float().squeeze(-1) + 1.0) * 0.5).clamp(0.0, 1.0)
            s1_sc = pred_sc
            mean_sc = pred_sc
            z_pred_last = model.head_fsq(h_fq[:, -1]).float().clamp(-1.0, 1.0)
        else:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                s1_raw = model.head_scalar.sample(h_sc, steps=flow_steps, n_draws=1, generator=gen).squeeze(-1)
                mean_raw = model.head_scalar.sample(h_sc, steps=flow_steps, n_draws=4, generator=gen).squeeze(-1)
                z_pred_last = model.head_fsq.sample(h_fq[:, -1], steps=flow_steps, n_draws=1, generator=gen)
            s1_sc = ((s1_raw.float() + 1.0) * 0.5).clamp(0.0, 1.0)
            mean_sc = ((mean_raw.float() + 1.0) * 0.5).clamp(0.0, 1.0)
            z_pred_last = z_pred_last.float().clamp(-1.0, 1.0)

        pred_sc_s1_all.append(s1_sc.cpu())
        pred_sc_mean_all.append(mean_sc.cpu())

        # Decode RBB (16 tokens -> 64x64 image)
        z_gt_last = fsq_indices_to_codes(batch["fsq_codes"][:, -1]).to(device)
        rbb_gt = rbb_codec.decode(z_gt_last[:, :N_RBB])
        rbb_pr = rbb_codec.decode(z_pred_last[:, :N_RBB])
        rbb_sharp_gt.append(sobel_edge_sharpness(rbb_gt).cpu())
        rbb_sharp_pred.append(sobel_edge_sharpness(rbb_pr).cpu())
        mse_img = (rbb_pr.float() - rbb_gt.float()).pow(2).mean(dim=(1, 2, 3)).clamp(min=1e-10)
        rbb_psnr.append((-10.0 * torch.log10(mse_img)).cpu())

        # Decode Mirnov OMV (64 tokens -> (3, 256, 20) spectrogram)
        m_gt_q = mirnov_codec.quantizer.fsq.project_out(z_gt_last[:, N_RBB:])
        m_pr_q = mirnov_codec.quantizer.fsq.project_out(z_pred_last[:, N_RBB:])
        spec_gt = mirnov_codec.decode(m_gt_q)
        spec_pr = mirnov_codec.decode(m_pr_q)
        mirnov_corr2d.append(batch_pearson_corr2d(spec_pr, spec_gt).cpu())

    gt_cat = torch.cat(gt_sc_all, dim=0)        # (N_win, T-1, 157)
    s1_cat = torch.cat(pred_sc_s1_all, dim=0)
    mn_cat = torch.cat(pred_sc_mean_all, dim=0)

    def _nrmse(pred: Tensor, gt: Tensor, sl: slice) -> float:
        p = pred[..., sl]
        g = gt[..., sl]
        std = g.reshape(-1, g.shape[-1]).std(dim=0)
        rmse = (p - g).pow(2).reshape(-1, g.shape[-1]).mean(dim=0).sqrt()
        live = std > 0.02
        if bool(live.any()):
            return float((rmse[live] / std[live]).mean().item())
        return float((rmse / std.clamp(min=1e-4)).mean().item())

    sharp_gt_val = float(torch.cat(rbb_sharp_gt).mean().item())
    sharp_pr_val = float(torch.cat(rbb_sharp_pred).mean().item())

    metrics = {
        "efit_nrmse_s1": _nrmse(s1_cat, gt_cat, SL_EFIT),
        "mag_nrmse_s1": _nrmse(s1_cat, gt_cat, SL_MAG),
        "scalar_nrmse_s1": _nrmse(s1_cat, gt_cat, SL_SCALAR),
        "efit_nrmse_mean": _nrmse(mn_cat, gt_cat, SL_EFIT),
        "mag_nrmse_mean": _nrmse(mn_cat, gt_cat, SL_MAG),
        "scalar_nrmse_mean": _nrmse(mn_cat, gt_cat, SL_SCALAR),
        "rbb_sharpness": sharp_pr_val,
        "rbb_sharpness_ratio_gt": sharp_pr_val / max(sharp_gt_val, 1e-8),
        "rbb_psnr_db": float(torch.cat(rbb_psnr).mean().item()),
        "mirnov_spec_corr2d": float(torch.cat(mirnov_corr2d).mean().item()),
    }

    # Benchmark 10-step ODE sampling overhead vs Transformer forward (1 next-frame step)
    if model.arm == "mar_flow" and device.type == "cuda":
        b0 = val_batches[0]
        # Warmup
        for _ in range(5):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h0 = model.encode_trunk(b0)
                _ = model.head_scalar.sample(h0[:, -1], steps=flow_steps, n_draws=1)
                _ = model.head_fsq.sample(h0[:, -1], steps=flow_steps, n_draws=1)
        torch.cuda.synchronize()

        ev0, ev1, ev2 = torch.cuda.Event(True), torch.cuda.Event(True), torch.cuda.Event(True)
        t_tf, t_flow = [], []
        for _ in range(20):
            ev0.record()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h0 = model.encode_trunk(b0)
            ev1.record()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _ = model.head_scalar.sample(h0[:, -1], steps=flow_steps, n_draws=1)
                _ = model.head_fsq.sample(h0[:, -1], steps=flow_steps, n_draws=1)
            ev2.record()
            torch.cuda.synchronize()
            t_tf.append(ev0.elapsed_time(ev1))
            t_flow.append(ev1.elapsed_time(ev2))
        tf_ms = float(np.median(t_tf))
        fl_ms = float(np.median(t_flow))
        metrics["transformer_fwd_ms"] = tf_ms
        metrics["flow_10step_ms"] = fl_ms
        metrics["flow_overhead_pct"] = 100.0 * fl_ms / max(tf_ms, 1e-6)

    return metrics


def train_arm(
    arm: str,
    train_shots: list[dict[str, Tensor]],
    val_shots: list[dict[str, Tensor]],
    rbb_codec: RBB5msCodec,
    mirnov_codec: SpectroCodec,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    model = PlasmaWorldModelArm(
        arm=arm,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        ffn_hidden=args.ffn_hidden,
        max_t=args.t_len,
        flow_mlp=args.flow_mlp,
        flow_blocks=3,
        diff_mul=args.diff_mul,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n[{arm}] params={n_params/1e6:.2f}M | steps={args.steps} | bs={args.batch_size} | T={args.t_len}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))
    warmup = min(100, max(1, args.steps // 10))

    def _lr_mult(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(1, args.steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    t0 = time.time()
    model.train()
    last_info: dict[str, float] = {}
    for step in range(1, args.steps + 1):
        lr_now = args.lr * _lr_mult(step - 1)
        for pg in opt.param_groups:
            pg["lr"] = lr_now

        batch = sample_batch(train_shots, args.batch_size, args.t_len, device, rng)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            loss, info = model.compute_loss(batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        last_info = info

        if step == 1 or step % max(1, args.steps // 5) == 0 or step == args.steps:
            el = time.time() - t0
            print(
                f"  [{arm}] step {step:4d}/{args.steps} | loss={loss.item():.4f} "
                f"(sc={info['loss_sc']:.4f}, fq={info['loss_fq']:.4f}) | lr={lr_now:.2e} | {el:.1f}s",
                flush=True,
            )

    train_s = time.time() - t0
    t_eval = time.time()
    metrics = evaluate_arm(model, val_shots, rbb_codec, mirnov_codec, args.t_len, device, flow_steps=10)
    eval_s = time.time() - t_eval
    print(f"  [{arm}] EVAL ({eval_s:.1f}s): {json.dumps({k: round(v, 4) for k, v in metrics.items()})}", flush=True)
    return {
        "arm": arm,
        "n_params": n_params,
        "train_seconds": round(train_s, 1),
        "eval_seconds": round(eval_s, 1),
        "final_train_loss": last_info,
        "metrics": metrics,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", type=Path, default=Path("/models/intermediate/mast/v4_fpp_5ms/cache"))
    ap.add_argument("--out_dir", type=Path, default=Path("/models/intermediate/mast/v4_fpp_5ms/eval/exp_mar_flow_head"))
    ap.add_argument("--train_shots", type=int, default=500)
    ap.add_argument("--val_shots", type=int, default=100)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--t_len", type=int, default=16)
    ap.add_argument("--d_model", type=int, default=384)
    ap.add_argument("--n_layers", type=int, default=6)
    ap.add_argument("--n_heads", type=int, default=6)
    ap.add_argument("--ffn_hidden", type=int, default=1024)
    ap.add_argument("--flow_mlp", type=int, default=512)
    ap.add_argument("--diff_mul", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[MAR-Flow Gate] device={device} | N_train={args.train_shots} N_val={args.val_shots} steps={args.steps}")

    splits = json.loads((args.cache_dir / "splits.json").read_text())
    t_load = time.time()
    train_shots = load_shot_subset(args.cache_dir, splits["train"], args.train_shots, args.t_len, seed=args.seed)
    val_shots = load_shot_subset(args.cache_dir, splits["val"], args.val_shots, args.t_len, seed=args.seed + 1)
    print(f"[Data] loaded {len(train_shots)} train + {len(val_shots)} val all-4-present shots in {time.time()-t_load:.1f}s")

    # Load frozen RBB & Mirnov decoders for physical eval
    rckpt = torch.load("/models/intermediate/mast/v4_fpp_5ms/codecs/rbb/codec_best.pt", map_location="cpu", weights_only=False)
    rbb_codec = RBB5msCodec(RBBCodecConfig(**rckpt["cfg"])).to(device).eval()
    rbb_codec.load_state_dict(rckpt["model"])

    mckpt = torch.load("/models/intermediate/mast/v3_5ms/codecs/mirnov_omv/codec_best.pt", map_location="cpu", weights_only=False)
    mirnov_codec = SpectroCodec(mckpt["cfg"]).to(device).eval()
    mirnov_codec.load_state_dict(mckpt["codec"])

    results: dict[str, Any] = {}
    for arm in ("discrete_ce", "continuous_mse", "mar_flow"):
        results[arm] = train_arm(arm, train_shots, val_shots, rbb_codec, mirnov_codec, args, device)

    # Evaluate strict Pass/Fail Gate
    m_ce = results["discrete_ce"]["metrics"]
    m_mse = results["continuous_mse"]["metrics"]
    m_fl = results["mar_flow"]["metrics"]

    nrmse_gain_s1_pct = 100.0 * (m_ce["scalar_nrmse_s1"] - m_fl["scalar_nrmse_s1"]) / max(m_ce["scalar_nrmse_s1"], 1e-8)
    nrmse_gain_mean_pct = 100.0 * (m_ce["scalar_nrmse_mean"] - m_fl["scalar_nrmse_mean"]) / max(m_ce["scalar_nrmse_mean"], 1e-8)
    rbb_sharp_vs_ce = m_fl["rbb_sharpness"] / max(m_ce["rbb_sharpness"], 1e-8)
    rbb_sharp_vs_mse = m_fl["rbb_sharpness"] / max(m_mse["rbb_sharpness"], 1e-8)
    mirnov_vs_ce = m_fl["mirnov_spec_corr2d"] / max(m_ce["mirnov_spec_corr2d"], 1e-8)
    overhead_pct = m_fl.get("flow_overhead_pct", 0.0)

    gate1_pass = nrmse_gain_s1_pct >= 5.0
    gate2_pass = (rbb_sharp_vs_ce >= 0.90) and (mirnov_vs_ce >= 0.95)
    gate3_pass = overhead_pct < 20.0

    summary = {
        "config": vars(args) | {"cache_dir": str(args.cache_dir), "out_dir": str(args.out_dir)},
        "arms": results,
        "gate": {
            "nrmse_gain_s1_pct_vs_ce": round(nrmse_gain_s1_pct, 2),
            "nrmse_gain_mean_pct_vs_ce": round(nrmse_gain_mean_pct, 2),
            "rbb_sharpness_ratio_vs_ce": round(rbb_sharp_vs_ce, 4),
            "rbb_sharpness_ratio_vs_mse": round(rbb_sharp_vs_mse, 4),
            "mirnov_corr2d_ratio_vs_ce": round(mirnov_vs_ce, 4),
            "flow_overhead_pct": round(overhead_pct, 2),
            "gate1_scalar_nrmse_pass": gate1_pass,
            "gate2_rbb_mirnov_pass": gate2_pass,
            "gate3_overhead_pass": gate3_pass,
            "OVERALL_PASS": bool(gate1_pass and gate2_pass and gate3_pass),
        },
    }
    out_json = args.out_dir / "results.json"
    out_json.write_text(json.dumps(summary, indent=2))
    print("\n=== MAR RECTIFIED-FLOW GATE SUMMARY ===")
    print(json.dumps(summary["gate"], indent=2))
    print(f"Saved: {out_json}")


if __name__ == "__main__":
    main()
