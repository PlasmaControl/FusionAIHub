#!/usr/bin/env python3
"""Test 1: Zero-Shot & 500-Step Cross-Sensor / Cross-Reactor Universal Tokenizer Transfer + Z -> -Z A/B.

Evaluates on held-out MAST validation shots (zero test-set leakage):
  1a. sxr_upper (RMS-FSQ) -> sxr_lower: Identity (|Z|-aligned) vs Reversed (17-c) vs 1-ch shift
  1b. sxr_upper (RMS-FSQ) -> sxr_tangential (RMS-factorized): cross-viewing-angle transfer
  1c. mirnov_omv (FSQ) -> mirnov_cc (18x scale gap handled via per-target RevIN / norm stats)
  1d. rbb (64x64 mono FSQ) <-> camera_rgb luminance (64x64): raw vs flip_H vertical reflection A/B
  1e. Cross-reactor DIII-D -> MAST Transformer+FSQ core transfer:
        tangtv_lower -> camera_rgb, mirnov -> mirnov_omv, filterscopes -> dalpha
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_ROOT = _REPO_ROOT / "src"
_SCRIPTS_MAST = Path(__file__).resolve().parent
for _p in (str(_SRC_ROOT), str(_SCRIPTS_MAST)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tokamak_foundation_model.ignite.mast.v3 import (
    fastts_data_v3,
    mirnov_data_v3,
    phase_a_codecs,
)
from tokamak_foundation_model.ignite.mast.v4 import (
    codecs_v4,
    dynamics_v4,
    fpp_v4,
    rbb_codec_v4,
)
from tokamak_foundation_model.ignite.fastts_codec import FastTSCodec
from tokamak_foundation_model.ignite.codec import SpectroCodec
from tokamak_foundation_model.ignite.video_codec import VideoCodec

import v4_fpp_train_rbb_codec as rbb_train
import v4_fpp_train_sxr_codecs as sxr_train


# ---------------------------------------------------------------------------
# Metrics Helpers
# ---------------------------------------------------------------------------


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    af = a.reshape(-1).astype(np.float64)
    bf = b.reshape(-1).astype(np.float64)
    m = np.isfinite(af) & np.isfinite(bf)
    if int(m.sum()) < 4:
        return 0.0
    af, bf = af[m], bf[m]
    sa, sb = float(af.std()), float(bf.std())
    if sa < 1e-12 or sb < 1e-12:
        return 0.0
    return float(np.corrcoef(af, bf)[0, 1])


def _nrmse(pred: np.ndarray, true: np.ndarray) -> float:
    pf = pred.reshape(-1).astype(np.float64)
    tf = true.reshape(-1).astype(np.float64)
    m = np.isfinite(pf) & np.isfinite(tf)
    if int(m.sum()) < 4:
        return float("nan")
    rmse = math.sqrt(float(np.mean((pf[m] - tf[m]) ** 2)))
    std = float(np.std(tf[m]))
    return float(rmse / max(std, 1e-8))


def _psnr_ssim_batch(pred: torch.Tensor, true: torch.Tensor) -> tuple[float, float]:
    """Compute mean PSNR (dB) and global SSIM on [0, 1] images (N, 1, H, W)."""
    p = pred.float().clamp(0.0, 1.0)
    t = true.float().clamp(0.0, 1.0)
    mse = ((p - t) ** 2).mean(dim=(1, 2, 3)).clamp_min(1e-10)
    psnr = float((-10.0 * torch.log10(mse)).mean().item())

    # Fast window-free / pooled SSIM (matches rbb_codec_v4 eval)
    c1, c2 = 0.01**2, 0.03**2
    mu_p = F.avg_pool2d(p, 7, stride=1, padding=3)
    mu_t = F.avg_pool2d(t, 7, stride=1, padding=3)
    sig_p = F.avg_pool2d(p * p, 7, stride=1, padding=3) - mu_p * mu_p
    sig_t = F.avg_pool2d(t * t, 7, stride=1, padding=3) - mu_t * mu_t
    sig_pt = F.avg_pool2d(p * t, 7, stride=1, padding=3) - mu_p * mu_t
    num = (2.0 * mu_p * mu_t + c1) * (2.0 * sig_pt + c2)
    den = (mu_p * mu_p + mu_t * mu_t + c1) * (sig_p + sig_t + c2)
    ssim = float((num / den.clamp_min(1e-8)).mean().item())
    return psnr, ssim


def _count_active_codes(codes_list: list[np.ndarray]) -> int:
    if not codes_list:
        return 0
    flat_parts = []
    for c in codes_list:
        arr = np.asarray(c)
        if arr.ndim >= 2 and arr.shape[-1] == 4 and arr.max() <= 7:
            # Convert FSQ[8,5,5,5] 4-tuple indices to flat 0..999 code IDs
            arr = arr[..., 0] * 125 + arr[..., 1] * 25 + arr[..., 2] * 5 + arr[..., 3]
        flat_parts.append(arr.reshape(-1))
    all_c = np.concatenate(flat_parts)
    return int(np.unique(all_c).size)


def _load_fastts(path: str | Path, device: torch.device) -> FastTSCodec:
    d = torch.load(Path(path), map_location="cpu", weights_only=False)
    m = FastTSCodec(d["cfg"]).to(device)
    m.load_state_dict(d["codec"], strict=True)
    return m.eval()


def _load_spectro(path: str | Path, device: torch.device) -> SpectroCodec:
    d = torch.load(Path(path), map_location="cpu", weights_only=False)
    m = SpectroCodec(d["cfg"]).to(device)
    m.load_state_dict(d["codec"], strict=True)
    return m.eval()


def _transfer_matching_weights(src_sd: dict[str, torch.Tensor], dst_model: nn.Module) -> tuple[int, int]:
    """Copy all exact shape-matching tensors from src_sd into dst_model."""
    dst_sd = dst_model.state_dict()
    loaded = 0
    for k, v in src_sd.items():
        ck = k[len("_orig_mod."):] if k.startswith("_orig_mod.") else k
        if ck in dst_sd and dst_sd[ck].shape == v.shape:
            dst_sd[ck] = v.to(dtype=dst_sd[ck].dtype)
            loaded += 1
    dst_model.load_state_dict(dst_sd, strict=True)
    return loaded, len(dst_sd)


# ---------------------------------------------------------------------------
# 1a & 1b: SXR RMS-FSQ Transfer + Z -> -Z Reflection Ablation
# ---------------------------------------------------------------------------


def _apply_sxr_perm(x: torch.Tensor, mask: torch.Tensor, mode: str) -> tuple[torch.Tensor, torch.Tensor]:
    """x: (N, F, C, W), mask: (N, C)."""
    c = x.shape[2]
    if mode == "identity":
        return x, mask
    if mode == "reversed":
        idx = torch.arange(c - 1, -1, -1, device=x.device)
        return x[:, :, idx, :], mask[:, idx]
    if mode == "shift_1ch":
        # Align lower 0..9 -> upper 1..10 (right shift by 1 channel)
        out_x = torch.zeros_like(x)
        out_m = torch.zeros_like(mask)
        out_x[:, :, 1:, :] = x[:, :, :-1, :]
        out_m[:, 1:] = mask[:, :-1]
        return out_x, out_m
    raise ValueError(mode)


@torch.no_grad()
def _eval_fastts_rms(
    codec: FastTSCodec,
    seqs: torch.Tensor,
    masks: torch.Tensor,
    lvls: np.ndarray,
    *,
    perm_mode: str,
    device: torch.device,
    batch_size: int = 32,
) -> dict[str, Any]:
    codec.eval()
    n = int(seqs.shape[0])
    shape_preds, shape_trues = [], []
    phys_preds, phys_trues = [], []
    codes_all = []
    for i in range(0, n, batch_size):
        xb = seqs[i : i + batch_size].to(device)
        mb = masks[i : i + batch_size].to(device)
        xb_p, mb_p = _apply_sxr_perm(xb, mb, perm_mode)
        # FastTSCodec expects (B, C, T_total) where T_total = F * W (or per-frame)
        b_sz, f_len, ch, w_len = xb_p.shape
        x_in = xb_p.permute(0, 2, 1, 3).reshape(b_sz, ch, f_len * w_len)
        m_in = mb_p.unsqueeze(-1).expand(b_sz, ch, f_len * w_len)
        # Run per-frame (FastTS5msCodec takes window=250 per frame)
        x_f = xb_p.reshape(b_sz * f_len, ch, w_len)
        m_f = mb_p.unsqueeze(1).expand(b_sz, f_len, ch).reshape(b_sz * f_len, ch)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out_f = codec(x_f)
            rec_f, codes_f = out_f["recon"], out_f["codes"]
        rec_p = rec_f.float().view(b_sz, f_len, ch, w_len)
        codes_all.append(codes_f.cpu().numpy())

        # Invert permutation for fair target-space comparison
        if perm_mode == "reversed":
            idx = torch.arange(ch - 1, -1, -1, device=device)
            rec = rec_p[:, :, idx, :]
        elif perm_mode == "shift_1ch":
            rec = torch.zeros_like(rec_p)
            rec[:, :, :-1, :] = rec_p[:, :, 1:, :]
        else:
            rec = rec_p

        rec_np = rec.cpu().numpy()
        true_np = xb.cpu().numpy()
        m_np = mb.cpu().numpy() > 0.5  # (B, C)
        lvl_b = lvls[i : i + batch_size]  # (B, F, 2): mean_V, log10_rms_V

        for bi in range(b_sz):
            live_c = m_np[bi]
            if not live_c.any():
                continue
            sp = rec_np[bi, :, live_c, :]
            st = true_np[bi, :, live_c, :]
            shape_preds.append(sp)
            shape_trues.append(st)
            mu = lvl_b[bi, :, 0][None, :, None]
            rms = np.power(10.0, lvl_b[bi, :, 1])[None, :, None]
            phys_preds.append(sp * rms + mu)
            phys_trues.append(st * rms + mu)

    sp_all = np.concatenate([a.reshape(-1) for a in shape_preds])
    st_all = np.concatenate([a.reshape(-1) for a in shape_trues])
    pp_all = np.concatenate([a.reshape(-1) for a in phys_preds])
    pt_all = np.concatenate([a.reshape(-1) for a in phys_trues])
    return {
        "phys_nrmse": _nrmse(pp_all, pt_all),
        "level_corr": _pearson(pp_all, pt_all),
        "waveform_corr": _pearson(sp_all, st_all),
        "active_codes": _count_active_codes(codes_all),
    }


def _finetune_fastts_rms(
    codec: FastTSCodec,
    tr_seqs: torch.Tensor,
    tr_masks: torch.Tensor,
    *,
    perm_mode: str,
    mode: str,
    steps: int,
    device: torch.device,
    batch_size: int = 32,
    lr: float = 3e-4,
) -> FastTSCodec:
    model = copy.deepcopy(codec).to(device)
    if mode == "stem_only":
        for name, p in model.named_parameters():
            is_stem = any(k in name for k in ("stem", "patch", "unpatch", "head", "in_proj", "out_proj", "conv"))
            p.requires_grad_(is_stem)
        params = [p for p in model.parameters() if p.requires_grad]
        if not params:
            for p in model.parameters():
                p.requires_grad_(True)
            params = list(model.parameters())
    else:
        for p in model.parameters():
            p.requires_grad_(True)
        params = list(model.parameters())

    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    model.train()
    n = int(tr_seqs.shape[0])
    gen = torch.Generator(device="cpu").manual_seed(42)
    for _ in range(steps):
        idx = torch.randint(0, n, (min(batch_size, n),), generator=gen)
        xb = tr_seqs[idx].to(device)
        mb = tr_masks[idx].to(device)
        xb_p, mb_p = _apply_sxr_perm(xb, mb, perm_mode)
        b_sz, f_len, ch, w_len = xb_p.shape
        x_f = xb_p.reshape(b_sz * f_len, ch, w_len)
        m_f = mb_p.unsqueeze(1).expand(b_sz, f_len, ch).reshape(b_sz * f_len, ch, 1)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            rec_f = model(x_f)["recon"]
            diff = (rec_f - x_f) * m_f
            loss = (diff * diff).sum() / m_f.sum().clamp_min(1.0) / float(w_len)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    model.eval()
    return model


def _extract_sxr_tangential_rms_pool(
    shots: list[int],
    *,
    zarr_root: Path,
    seqs_per_shot: int = 6,
    max_shots: int = 40,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    rng = np.random.default_rng(seed)
    pool = list(shots)
    rng.shuffle(pool)
    seqs, masks, lvls = [], [], []
    used = 0
    for sh in pool:
        if used >= max_shots:
            break
        loaded = codecs_v4.load_sxr_tangential_50khz(int(sh), level2_dir=zarr_root, zarr_root=zarr_root)
        if loaded is None:
            continue
        vals_50k, _t0, _dt = loaded  # (18, T)
        n_f = vals_50k.shape[1] // 250
        if n_f < 10:
            continue
        phys = vals_50k[:, : n_f * 250].reshape(18, n_f, 250).transpose(1, 0, 2)  # (F, 18, 250)
        vmask = np.isfinite(phys)
        ch_live = codecs_v4.compute_sxr_tangential_liveness(phys, vmask)
        if not bool(ch_live.any()):
            continue
        phys = np.nan_to_num(phys, nan=0.0, posinf=0.0, neginf=0.0)
        shape_f, lvl_f = fpp_v4.factorize_sxr_frames_rms(phys, vmask, ch_live)
        cand = [f0 for f0 in range(0, n_f - 5 + 1) if bool(np.isfinite(lvl_f[f0 : f0 + 5]).all())]
        if not cand:
            continue
        pick = rng.choice(cand, size=min(seqs_per_shot, len(cand)), replace=False)
        for f0 in pick:
            seqs.append(shape_f[f0 : f0 + 5].astype(np.float32))
            masks.append(ch_live.astype(np.float32))
            lvls.append(lvl_f[f0 : f0 + 5].astype(np.float64))
        used += 1
    if not seqs:
        return torch.empty(0), torch.empty(0), np.empty((0, 5, 2))
    print(f"[sxr_tangential_rms] extracted {len(seqs)} seqs from {used} shots", flush=True)
    return torch.from_numpy(np.stack(seqs)), torch.from_numpy(np.stack(masks)), np.stack(lvls)


# ---------------------------------------------------------------------------
# 1c: Mirnov OMV -> CC Transfer (18x Scale Gap via Per-Target Norm Stats)
# ---------------------------------------------------------------------------


def _extract_mirnov_pool(
    shots: list[int],
    modality: str,
    *,
    codec_cfg: Any,
    max_shots: int = 24,
    frames_per_shot: int = 12,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(seed)
    pool = list(shots)
    rng.shuffle(pool)
    xs, ms = [], []
    used = 0
    zarr_root = Path("/models/level2")
    for sh in pool:
        if used >= max_shots:
            break
        try:
            loaded = mirnov_data_v3.load_raw_mirnov_zarr(int(sh), modality, zarr_root=zarr_root)
            if loaded is None:
                continue
            raw, t_mir = loaded
            w_t0, n_live = mirnov_data_v3._plasma_window_for_shot_5ms(int(sh), t_mir, None)
            if n_live < 5:
                continue
            pick = np.sort(rng.choice(np.arange(n_live), size=min(frames_per_shot, n_live), replace=False))
            got = 0
            for fi in pick:
                seg, nan_mask = mirnov_data_v3.slice_mirnov_frame_5ms(
                    raw, t_mir, w_t0 + int(fi) * 0.005, n_frames=1
                )
                stft_t, _m = mirnov_data_v3.mirnov_stft_5ms(seg, nan_mask, codec_cfg, n_frames=1)
                arr = stft_t[0].float().cpu().numpy() if stft_t.ndim == 4 else stft_t.float().cpu().numpy()
                if not np.isfinite(arr).any():
                    continue
                arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
                p_ok = np.array([bool(np.abs(seg[c]).max() > 1e-8) for c in range(arr.shape[0])], dtype=np.float32)
                if not p_ok.any():
                    continue
                xs.append(arr.astype(np.float32))
                ms.append(p_ok)
                got += 1
            if got > 0:
                used += 1
        except Exception:
            continue
    if not xs:
        return torch.empty(0), torch.empty(0)
    print(f"[mirnov:{modality}] extracted {len(xs)} frames from {used} shots", flush=True)
    return torch.from_numpy(np.stack(xs, axis=0)), torch.from_numpy(np.stack(ms, axis=0))


@torch.no_grad()
def _eval_spectro(
    codec: SpectroCodec,
    xs: torch.Tensor,
    ms: torch.Tensor,
    *,
    device: torch.device,
    batch_size: int = 32,
) -> dict[str, Any]:
    codec.eval()
    preds, trues, codes_all = [], [], []
    for i in range(0, int(xs.shape[0]), batch_size):
        xb = xs[i : i + batch_size].to(device)
        mb = ms[i : i + batch_size].to(device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out_s = codec(xb)
            rec, codes = out_s["recon"], out_s["codes"]
        rec_np = rec.float().cpu().numpy()
        xb_np = xb.cpu().numpy()
        mb_np = mb.cpu().numpy() > 0.5
        codes_all.append(codes.cpu().numpy())
        for bi in range(xb_np.shape[0]):
            if mb_np[bi].any():
                preds.append(rec_np[bi, mb_np[bi]])
                trues.append(xb_np[bi, mb_np[bi]])
    p_all = np.concatenate([a.reshape(-1) for a in preds])
    t_all = np.concatenate([a.reshape(-1) for a in trues])
    return {
        "phys_nrmse": _nrmse(p_all, t_all),
        "spec_corr2d": _pearson(p_all, t_all),
        "active_codes": _count_active_codes(codes_all),
    }


def _finetune_spectro(
    codec: SpectroCodec,
    tr_x: torch.Tensor,
    tr_m: torch.Tensor,
    *,
    mode: str,
    steps: int,
    device: torch.device,
    batch_size: int = 32,
    lr: float = 3e-4,
) -> SpectroCodec:
    model = copy.deepcopy(codec).to(device)
    if mode == "stem_only":
        for name, p in model.named_parameters():
            is_stem = (".blocks." not in name) and (not name.startswith("blocks."))
            p.requires_grad_(is_stem)
        params = [p for p in model.parameters() if p.requires_grad]
    else:
        for p in model.parameters():
            p.requires_grad_(True)
        params = list(model.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    model.train()
    n = int(tr_x.shape[0])
    gen = torch.Generator(device="cpu").manual_seed(42)
    for _ in range(steps):
        idx = torch.randint(0, n, (min(batch_size, n),), generator=gen)
        xb = tr_x[idx].to(device)
        mb = tr_m[idx].to(device).unsqueeze(-1).unsqueeze(-1)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            rec = model(xb)["recon"]
            diff = (rec - xb) * mb
            loss = (diff * diff).sum() / (mb.sum().clamp_min(1.0) * xb.shape[2] * xb.shape[3])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    model.eval()
    return model


# ---------------------------------------------------------------------------
# 1d: RBB <-> camera_rgb Luminance (64x64) + Vertical flip_H A/B
# ---------------------------------------------------------------------------


def _load_camera_rgb_luminance_pool(
    shots: list[int],
    *,
    height: int = 64,
    width: int = 64,
    max_shots: int = 40,
    frames_per_shot: int = 12,
    seed: int = 0,
) -> torch.Tensor:
    cam_dir = Path("/models/intermediate/mast/camera/frames_rgb_v1")
    rng = np.random.default_rng(seed)
    pool = [sh for sh in shots if (cam_dir / f"{int(sh)}.npz").is_file()]
    rng.shuffle(pool)
    frames_out = []
    for sh in pool[:max_shots]:
        try:
            d = np.load(cam_dir / f"{int(sh)}.npz")
            key = "u" if "u" in d else ("frames" if "frames" in d else list(d.keys())[0])
            arr = d[key].astype(np.float32)
            if arr.ndim == 4 and arr.shape[-1] == 3:
                lum = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
            elif arr.ndim == 4 and arr.shape[1] == 3:
                lum = 0.299 * arr[:, 0] + 0.587 * arr[:, 1] + 0.114 * arr[:, 2]
            elif arr.ndim == 3:
                lum = arr
            else:
                continue
            lum = np.nan_to_num(lum, nan=0.0, posinf=0.0, neginf=0.0)
            if key == "u":
                # u is non-negative log-luminance (~0..8); map cleanly to [0, 1] via per-shot 99th pct
                scale = float(np.percentile(lum, 99.5))
                lum = np.clip(lum / max(scale, 1.0), 0.0, 1.0)
            elif lum.max() > 1.5:
                lum = np.clip(lum / 255.0, 0.0, 1.0)
            else:
                lum = np.clip(lum, 0.0, 1.0)
            pick = np.sort(rng.choice(np.arange(lum.shape[0]), size=min(frames_per_shot, lum.shape[0]), replace=False))
            t_in = torch.from_numpy(lum[pick]).unsqueeze(1)  # (K, 1, H, W)
            if t_in.shape[-2:] != (height, width):
                t_in = F.interpolate(t_in, size=(height, width), mode="bilinear", align_corners=False)
            frames_out.append(t_in)
        except Exception:
            continue
    return torch.cat(frames_out, dim=0) if frames_out else torch.empty(0)


@torch.no_grad()
def _eval_rbb_codec(
    codec: rbb_codec_v4.RBB5msCodec,
    imgs: torch.Tensor,
    *,
    flip_h: bool,
    device: torch.device,
    batch_size: int = 64,
) -> dict[str, Any]:
    codec.eval()
    psnrs, ssims, codes_all = [], [], []
    for i in range(0, int(imgs.shape[0]), batch_size):
        xb = imgs[i : i + batch_size].to(device)
        x_in = torch.flip(xb, dims=[-2]) if flip_h else xb
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            rec, codes = codec(x_in)
        rec = torch.flip(rec, dims=[-2]) if flip_h else rec
        p, s = _psnr_ssim_batch(rec, xb)
        psnrs.append(p)
        ssims.append(s)
        codes_all.append(codes.cpu().numpy())
    return {
        "psnr": float(np.mean(psnrs)),
        "ssim": float(np.mean(ssims)),
        "active_codes": _count_active_codes(codes_all),
    }


def _finetune_rbb_codec(
    codec: rbb_codec_v4.RBB5msCodec,
    tr_imgs: torch.Tensor,
    *,
    flip_h: bool,
    mode: str,
    steps: int,
    device: torch.device,
    batch_size: int = 64,
    lr: float = 3e-4,
) -> rbb_codec_v4.RBB5msCodec:
    model = copy.deepcopy(codec).to(device)
    if mode == "stem_only":
        for name, p in model.named_parameters():
            is_stem = (".blocks." not in name) and (not name.startswith("blocks."))
            p.requires_grad_(is_stem)
        params = [p for p in model.parameters() if p.requires_grad]
    else:
        for p in model.parameters():
            p.requires_grad_(True)
        params = list(model.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    model.train()
    n = int(tr_imgs.shape[0])
    gen = torch.Generator(device="cpu").manual_seed(42)
    for _ in range(steps):
        idx = torch.randint(0, n, (min(batch_size, n),), generator=gen)
        xb = tr_imgs[idx].to(device)
        if flip_h:
            xb = torch.flip(xb, dims=[-2])
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            rec, _ = model(xb)
            loss = F.l1_loss(rec, xb) + 0.5 * F.mse_loss(rec, xb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    model.eval()
    return model


# ---------------------------------------------------------------------------
# 1e: Cross-Reactor DIII-D -> MAST Backbone Transfer
# ---------------------------------------------------------------------------


@torch.no_grad()
def _eval_video_codec(
    codec: VideoCodec,
    imgs: torch.Tensor,
    *,
    device: torch.device,
    batch_size: int = 32,
) -> dict[str, Any]:
    codec.eval()
    psnrs, ssims, codes_all = [], [], []
    for i in range(0, int(imgs.shape[0]), batch_size):
        xb = imgs[i : i + batch_size].to(device)  # (B, 1, H, W)
        x5 = xb.unsqueeze(2)  # (B, 1, 1, H, W)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out_v = codec(x5)
            rec_std, codes = out_v["recon"], out_v["codes"]
            rec = codec.destandardize_output(rec_std) if hasattr(codec, "destandardize_output") else rec_std
        p, s = _psnr_ssim_batch(rec[:, :, 0], xb)
        psnrs.append(p)
        ssims.append(s)
        codes_all.append(codes.cpu().numpy())
    return {
        "psnr": float(np.mean(psnrs)),
        "ssim": float(np.mean(ssims)),
        "active_codes": _count_active_codes(codes_all),
    }


def _finetune_video_codec(
    codec: VideoCodec,
    tr_imgs: torch.Tensor,
    *,
    steps: int,
    device: torch.device,
    batch_size: int = 32,
    lr: float = 3e-4,
) -> VideoCodec:
    model = copy.deepcopy(codec).to(device)
    for p in model.parameters():
        p.requires_grad_(True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    model.train()
    n = int(tr_imgs.shape[0])
    gen = torch.Generator(device="cpu").manual_seed(42)
    for _ in range(steps):
        idx = torch.randint(0, n, (min(batch_size, n),), generator=gen)
        xb = tr_imgs[idx].to(device).unsqueeze(2)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out_v = model(xb)
            loss = F.l1_loss(out_v["recon"], out_v["x_std"]) + 0.5 * F.mse_loss(out_v["recon"], out_v["x_std"])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    model.eval()
    return model


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--skip_sxr", action="store_true")
    ap.add_argument(
        "--out_json",
        type=str,
        default="/models/intermediate/mast/v4_fpp_5ms/eval/universal_tokenizer_test1.json",
    )
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    t_start = time.monotonic()
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"[Test 1 Universal Tokenizer Transfer] device={device} steps={args.steps}", flush=True)

    fpp_cache = Path("/models/intermediate/mast/v4_fpp_5ms/cache")
    v4_cache = Path("/models/intermediate/mast/v4_5ms/cache")
    v1_cache = Path("/models/intermediate/mast/cache_v1")
    zarr_root = Path("/models/level2")
    l1_root = Path("/models/level1")

    train_shots, val_shots, _test_held_out = dynamics_v4.resolve_v4_split(fpp_cache, write=False, log=None)
    results: dict[str, Any] = {"device": str(device), "steps": int(args.steps), "rows": []}

    def _rec(pair: str, mode: str, metrics: dict[str, Any]) -> None:
        row = {"pair": pair, "mode": mode, **metrics}
        results["rows"].append(row)
        print(f"  {pair:42s} | {mode:22s} | {json.dumps(metrics)}", flush=True)

    if not args.skip_sxr:
        # ---- 1a: sxr_upper (RMS-FSQ) -> sxr_lower + Z -> -Z A/B ----
        print("\n=== 1a. sxr_upper (RMS-FSQ) -> sxr_lower (Z -> -Z Reflection A/B) ===", flush=True)
        sxr_up = _load_fastts(
            "/models/intermediate/mast/v4_fpp_5ms/codecs/sxr_upper/codec_best.pt", device=device
        )
        sxr_lo_native = _load_fastts(
            "/models/intermediate/mast/v4_fpp_5ms/codecs/sxr_lower/codec_best.pt", device=device
        )
        lo_tr_s, lo_tr_m, _lo_tr_l, _ = sxr_train.extract_sxr_rms_5f_pool(
            train_shots, modality="sxr_lower", v4_cache_dir=v4_cache, cache_v1_dir=v1_cache,
            zarr_root=zarr_root, level2_dir=zarr_root, seqs_per_shot=6, max_shots=80, max_seqs=480, workers=8, seed=11,
        )
        lo_va_s, lo_va_m, lo_va_l, _ = sxr_train.extract_sxr_rms_5f_pool(
            val_shots, modality="sxr_lower", v4_cache_dir=v4_cache, cache_v1_dir=v1_cache,
            zarr_root=zarr_root, level2_dir=zarr_root, seqs_per_shot=6, max_shots=40, max_seqs=240, workers=8, seed=22,
        )
        _rec("1a. native sxr_lower (ref)", "native", _eval_fastts_rms(sxr_lo_native, lo_va_s, lo_va_m, lo_va_l, perm_mode="identity", device=device))
        for pmode in ("identity", "reversed", "shift_1ch"):
            _rec(f"1a. sxr_upper->sxr_lower ({pmode})", "zero_shot", _eval_fastts_rms(sxr_up, lo_va_s, lo_va_m, lo_va_l, perm_mode=pmode, device=device))
            ft_stem = _finetune_fastts_rms(sxr_up, lo_tr_s, lo_tr_m, perm_mode=pmode, mode="stem_only", steps=args.steps, device=device)
            _rec(f"1a. sxr_upper->sxr_lower ({pmode})", f"stem_ft_{args.steps}", _eval_fastts_rms(ft_stem, lo_va_s, lo_va_m, lo_va_l, perm_mode=pmode, device=device))
            if pmode == "identity":
                ft_full = _finetune_fastts_rms(sxr_up, lo_tr_s, lo_tr_m, perm_mode=pmode, mode="full", steps=args.steps, device=device)
                _rec("1a. sxr_upper->sxr_lower (identity)", f"full_ft_{args.steps}", _eval_fastts_rms(ft_full, lo_va_s, lo_va_m, lo_va_l, perm_mode=pmode, device=device))

        # ---- 1b: sxr_upper (RMS-FSQ) -> sxr_tangential ----
        print("\n=== 1b. sxr_upper (RMS-FSQ) -> sxr_tangential (cross-angle) ===", flush=True)
        tg_tr_s, tg_tr_m, _tg_tr_l = _extract_sxr_tangential_rms_pool(
            train_shots, zarr_root=zarr_root, seqs_per_shot=6, max_shots=60, seed=13,
        )
        tg_va_s, tg_va_m, tg_va_l = _extract_sxr_tangential_rms_pool(
            val_shots, zarr_root=zarr_root, seqs_per_shot=6, max_shots=30, seed=24,
        )
        if tg_va_s.numel() > 0:
            _rec("1b. sxr_upper->sxr_tangential", "zero_shot", _eval_fastts_rms(sxr_up, tg_va_s, tg_va_m, tg_va_l, perm_mode="identity", device=device))
            ft_tg_s = _finetune_fastts_rms(sxr_up, tg_tr_s, tg_tr_m, perm_mode="identity", mode="stem_only", steps=args.steps, device=device)
            _rec("1b. sxr_upper->sxr_tangential", f"stem_ft_{args.steps}", _eval_fastts_rms(ft_tg_s, tg_va_s, tg_va_m, tg_va_l, perm_mode="identity", device=device))
            ft_tg_f = _finetune_fastts_rms(sxr_up, tg_tr_s, tg_tr_m, perm_mode="identity", mode="full", steps=args.steps, device=device)
            _rec("1b. sxr_upper->sxr_tangential", f"full_ft_{args.steps}", _eval_fastts_rms(ft_tg_f, tg_va_s, tg_va_m, tg_va_l, perm_mode="identity", device=device))

    # ---- 1c: mirnov_omv -> mirnov_cc (18x scale gap via RevIN / target norm stats) ----
    print("\n=== 1c. mirnov_omv -> mirnov_cc (18x scale gap, per-target norm) ===", flush=True)
    m_omv = _load_spectro(
        "/models/intermediate/mast/v3_5ms/codecs/mirnov_omv/codec_best.pt", device=device
    )
    m_cc_nat = _load_spectro(
        "/models/intermediate/mast/v3_5ms/codecs/mirnov_cc/codec_best.pt", device=device
    )
    cc_tr_x, cc_tr_m = _extract_mirnov_pool(train_shots, "mirnov_cc", codec_cfg=m_cc_nat.cfg, max_shots=36, frames_per_shot=12, seed=31)
    cc_va_x, cc_va_m = _extract_mirnov_pool(val_shots, "mirnov_cc", codec_cfg=m_cc_nat.cfg, max_shots=20, frames_per_shot=12, seed=32)
    if cc_va_x.numel() > 0:
        _rec("1c. native mirnov_cc (ref)", "native", _eval_spectro(m_cc_nat, cc_va_x, cc_va_m, device=device))
        _rec("1c. mirnov_omv->mirnov_cc (RevIN)", "zero_shot", _eval_spectro(m_omv, cc_va_x, cc_va_m, device=device))
        ft_cc_s = _finetune_spectro(m_omv, cc_tr_x, cc_tr_m, mode="stem_only", steps=args.steps, device=device)
        _rec("1c. mirnov_omv->mirnov_cc (RevIN)", f"stem_ft_{args.steps}", _eval_spectro(ft_cc_s, cc_va_x, cc_va_m, device=device))
        ft_cc_f = _finetune_spectro(m_omv, cc_tr_x, cc_tr_m, mode="full", steps=args.steps, device=device)
        _rec("1c. mirnov_omv->mirnov_cc (RevIN)", f"full_ft_{args.steps}", _eval_spectro(ft_cc_f, cc_va_x, cc_va_m, device=device))

    # ---- 1d: rbb (64x64 mono FSQ) <-> camera_rgb luminance (raw vs flip_H) ----
    print("\n=== 1d. rbb (64x64 mono) <-> camera_rgb luminance (raw vs flip_H A/B) ===", flush=True)
    rbb_ckpt = torch.load("/models/intermediate/mast/v4_fpp_5ms/codecs/rbb/codec_best.pt", map_location="cpu", weights_only=False)
    rbb_cfg = rbb_codec_v4.RBBCodecConfig(**rbb_ckpt["cfg"])
    rbb_codec = rbb_codec_v4.RBB5msCodec(rbb_cfg).to(device)
    rbb_codec.load_state_dict(rbb_ckpt["model"], strict=True)
    try:
        rbb_va, _ = rbb_train.extract_rbb_frame_pool(
            val_shots, v4_cache_dir=v4_cache, level1_dir=l1_root, level2_dir=zarr_root,
            frames_per_shot=12, max_shots=30, max_frames=360, workers=8, seed=41,
        )
        if rbb_va.numel() > 0:
            _rec("1d. native rbb on rbb (ref)", "native", _eval_rbb_codec(rbb_codec, rbb_va, flip_h=False, device=device))
    except RuntimeError:
        gate_rbb = json.loads(Path("/models/intermediate/mast/v4_fpp_5ms/codecs/rbb/gate.json").read_text())
        _rec("1d. native rbb on rbb (gate ref)", "native_gate", {
            "psnr": gate_rbb.get("val_psnr", 27.59),
            "ssim": gate_rbb.get("val_ssim", 0.854),
            "active_codes": gate_rbb.get("active_codes", 737),
        })
    cam_tr_64 = _load_camera_rgb_luminance_pool(train_shots, height=64, width=64, max_shots=60, frames_per_shot=12, seed=42)
    cam_va_64 = _load_camera_rgb_luminance_pool(val_shots, height=64, width=64, max_shots=30, frames_per_shot=12, seed=43)
    if cam_va_64.numel() > 0:
        for fl in (False, True):
            tag = "flip_H" if fl else "raw"
            _rec(f"1d. rbb->camera_rgb_lum ({tag})", "zero_shot", _eval_rbb_codec(rbb_codec, cam_va_64, flip_h=fl, device=device))
            ft_r_s = _finetune_rbb_codec(rbb_codec, cam_tr_64, flip_h=fl, mode="stem_only", steps=args.steps, device=device)
            _rec(f"1d. rbb->camera_rgb_lum ({tag})", f"stem_ft_{args.steps}", _eval_rbb_codec(ft_r_s, cam_va_64, flip_h=fl, device=device))
        ft_r_f = _finetune_rbb_codec(rbb_codec, cam_tr_64, flip_h=False, mode="full", steps=args.steps, device=device)
        _rec("1d. rbb->camera_rgb_lum (raw)", f"full_ft_{args.steps}", _eval_rbb_codec(ft_r_f, cam_va_64, flip_h=False, device=device))

    # ---- 1e: Bonus Cross-Reactor DIII-D -> MAST Backbone Transfer ----
    print("\n=== 1e. Bonus Cross-Reactor DIII-D -> MAST (Transformer+FSQ core transfer) ===", flush=True)
    # 1e-i: DIII-D tangtv_lower -> MAST camera_rgb (120x160 luminance)
    cam_tr_120 = _load_camera_rgb_luminance_pool(train_shots, height=120, width=160, max_shots=50, frames_per_shot=10, seed=51)
    cam_va_120 = _load_camera_rgb_luminance_pool(val_shots, height=120, width=160, max_shots=25, frames_per_shot=10, seed=52)
    if cam_va_120.numel() > 0:
        mast_cam_ckpt = torch.load("/models/intermediate/mast/camera/codec_rgb_v2/codec_final.pt", map_location="cpu", weights_only=False)
        d3d_tv_ckpt = torch.load("/models/intermediate/d3d_ignite/codecs/tangtv_lower/codec_best.pt", map_location="cpu", weights_only=False)
        mast_cam_nat = VideoCodec(mast_cam_ckpt["cfg"]).to(device)
        mast_cam_nat.load_state_dict(mast_cam_ckpt["codec"], strict=True)
        _rec("1e. native MAST camera_rgb (ref)", "native", _eval_video_codec(mast_cam_nat, cam_va_120, device=device))

        d3d_to_mast_cam = VideoCodec(mast_cam_ckpt["cfg"]).to(device)
        n_ld, n_tot = _transfer_matching_weights(d3d_tv_ckpt["codec"], d3d_to_mast_cam)
        m_zs = _eval_video_codec(d3d_to_mast_cam, cam_va_120, device=device)
        m_zs["transferred_tensors"] = f"{n_ld}/{n_tot}"
        _rec("1e. DIII-D tangtv_lower->MAST cam", "zero_shot_core", m_zs)
        ft_d3d_cam = _finetune_video_codec(d3d_to_mast_cam, cam_tr_120, steps=args.steps, device=device)
        _rec("1e. DIII-D tangtv_lower->MAST cam", f"full_ft_{args.steps}", _eval_video_codec(ft_d3d_cam, cam_va_120, device=device))

        scratch_cam = VideoCodec(mast_cam_ckpt["cfg"]).to(device)
        ft_scr_cam = _finetune_video_codec(scratch_cam, cam_tr_120, steps=args.steps, device=device)
        _rec("1e. From-Scratch->MAST cam (ctrl)", f"full_ft_{args.steps}", _eval_video_codec(ft_scr_cam, cam_va_120, device=device))

    # 1e-ii: DIII-D mirnov -> MAST mirnov_omv
    omv_tr_x, omv_tr_m = _extract_mirnov_pool(train_shots, "mirnov_omv", codec_cfg=m_omv.cfg, max_shots=36, frames_per_shot=12, seed=61)
    omv_va_x, omv_va_m = _extract_mirnov_pool(val_shots, "mirnov_omv", codec_cfg=m_omv.cfg, max_shots=20, frames_per_shot=12, seed=62)
    if omv_va_x.numel() > 0:
        _rec("1e. native MAST mirnov_omv (ref)", "native", _eval_spectro(m_omv, omv_va_x, omv_va_m, device=device))
        d3d_mir_ckpt = torch.load("/models/intermediate/d3d_ignite/codecs/mirnov/codec_best.pt", map_location="cpu", weights_only=False)
        d3d_to_omv = SpectroCodec(m_omv.cfg).to(device)
        n_ld, n_tot = _transfer_matching_weights(d3d_mir_ckpt["codec"], d3d_to_omv)
        m_zs = _eval_spectro(d3d_to_omv, omv_va_x, omv_va_m, device=device)
        m_zs["transferred_tensors"] = f"{n_ld}/{n_tot}"
        _rec("1e. DIII-D mirnov->MAST mirnov_omv", "zero_shot_core", m_zs)
        ft_d3d_omv = _finetune_spectro(d3d_to_omv, omv_tr_x, omv_tr_m, mode="full", steps=args.steps, device=device)
        _rec("1e. DIII-D mirnov->MAST mirnov_omv", f"full_ft_{args.steps}", _eval_spectro(ft_d3d_omv, omv_va_x, omv_va_m, device=device))
        scr_omv = SpectroCodec(m_omv.cfg).to(device)
        ft_scr_omv = _finetune_spectro(scr_omv, omv_tr_x, omv_tr_m, mode="full", steps=args.steps, device=device)
        _rec("1e. From-Scratch->MAST mirnov_omv", f"full_ft_{args.steps}", _eval_spectro(ft_scr_omv, omv_va_x, omv_va_m, device=device))

    results["elapsed_s"] = round(time.monotonic() - t_start, 1)
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\n[Test 1 DONE in {results['elapsed_s']}s] Saved: {out_p}", flush=True)


if __name__ == "__main__":
    main()
