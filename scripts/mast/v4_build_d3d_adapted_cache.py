#!/usr/bin/env python3
"""Adapt DIII-D -> MAST FSQ tokenizers (mirnov_omv, mirnov_cc, camera_rgb) on N=100 train shots
and build /models/intermediate/mast/v4_5ms/cache_d3d_adapted without modifying frozen v4_5ms/cache.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import math
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_REPO_ROOT / "src"), str(_REPO_ROOT / "scripts" / "mast")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tokamak_foundation_model.ignite import train_dynamics as td
from tokamak_foundation_model.ignite.losses import ms_ssim_loss
from tokamak_foundation_model.ignite.mast.v2 import camera_align
from tokamak_foundation_model.ignite.mast.v3 import frame_cache as fc3
from tokamak_foundation_model.ignite.mast.v3 import mirnov_data_v3, phase_a_codecs as pa3
from tokamak_foundation_model.ignite.mast.v4 import dynamics_v4
from tokamak_foundation_model.ignite.video_codec import VideoCodec

import v4_d3d_transfer_experiment as exp_g


def transfer_matching_weights(src_sd: dict[str, torch.Tensor], dst_model: nn.Module) -> tuple[int, int]:
    """Copy all shape-matching tensors from a pretrained DIII-D codec state_dict into ``dst_model``."""
    dst_sd = dst_model.state_dict()
    loaded = 0
    new_sd: dict[str, torch.Tensor] = {}
    for k, v in dst_sd.items():
        sv = src_sd.get(k)
        if sv is None and k.startswith("_orig_mod."):
            sv = src_sd.get(k[len("_orig_mod.") :])
        if sv is None:
            sv = src_sd.get(f"_orig_mod.{k}")
        if sv is not None and tuple(sv.shape) == tuple(v.shape):
            new_sd[k] = sv.detach().clone().to(dtype=v.dtype)
            loaded += 1
        else:
            new_sd[k] = v
    dst_model.load_state_dict(new_sd, strict=True)
    return loaded, len(dst_sd)


def _count_active_codes(code_arrays: list[np.ndarray], codebook_size: int = 1000) -> int:
    if not code_arrays:
        return 0
    flat = np.concatenate([a.reshape(-1) for a in code_arrays])
    flat = flat[(flat >= 0) & (flat < codebook_size)]
    return int(np.unique(flat).size)


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).reshape(-1)
    bf = b.astype(np.float64).reshape(-1)
    if af.size < 2:
        return 0.0
    ac = af - af.mean()
    bc = bf - bf.mean()
    denom = math.sqrt(float((ac * ac).sum()) * float((bc * bc).sum()))
    return float((ac * bc).sum() / max(denom, 1e-12))


def _nrmse(pred: np.ndarray, true: np.ndarray) -> float:
    pf = pred.astype(np.float64).reshape(-1)
    tf = true.astype(np.float64).reshape(-1)
    mse = float(np.mean((pf - tf) ** 2))
    std = float(np.std(tf))
    return float(math.sqrt(mse) / max(std, 1e-8))


# ---------------------------------------------------------------------------
# Mirnov Extraction (exact frame_cache.py pipeline) & DIII-D Adaptation
# ---------------------------------------------------------------------------


def _prepare_mirnov_shot_stft(
    shot_id: int,
    modality: str,
    window_t0: float,
    n_live: int,
    cfg: Any,
    norm_stats: dict[str, Any],
    tokeye_audit: dict[str, dict[int, dict[str, Any]]],
    zarr_root: Path,
    device: torch.device,
) -> tuple[torch.Tensor, np.ndarray, np.ndarray] | None:
    """Exact replica of ``v3/frame_cache._encode_mirnov_shot_5ms`` STFT preparation."""
    loaded = mirnov_data_v3.load_raw_mirnov_zarr(int(shot_id), modality, zarr_root=zarr_root)
    if loaded is None:
        return None
    raw, t_mir = loaded
    audit_info = tokeye_audit.get(modality, {}).get(int(shot_id))
    _, probe_ok = mirnov_data_v3.select_clean_probe_mask(modality, audit_info)
    fill_ok = modality == "mirnov_cc"
    norm_st = norm_stats.get(modality)

    seg_all, nm_all = mirnov_data_v3.slice_mirnov_frame_5ms(
        raw, t_mir, float(window_t0), n_frames=int(n_live)
    )
    seg_f, _nm_f, true_nm = mirnov_data_v3.prepare_mirnov_raw_frame(
        seg_all,
        nm_all,
        probe_ok,
        shot_id=int(shot_id),
        modality=modality,
        norm_stats=norm_st,
        fill_unhealthy_with_ok=fill_ok,
    )
    if not bool(np.any(true_nm < 0.5)):
        return None

    with torch.no_grad():
        seg_t = torch.from_numpy(seg_f[None]).to(device, dtype=torch.float32)
        sp_full = mirnov_data_v3.causal_log_power_stft_5ms(seg_t, cfg, n_frames=int(n_live))[0]
        fm_full = mirnov_data_v3.causal_spectro_frame_mask_5ms(seg_f, true_nm, cfg, n_frames=int(n_live))
        sp_frames = sp_full.reshape(3, 256, int(n_live), 20).permute(2, 0, 1, 3).contiguous()
        fm_frames = fm_full.reshape(3, int(n_live), 20).permute(1, 0, 2)
        frame_valid = (fm_frames.sum(dim=(1, 2)) > 0.0).numpy()
        if not bool(frame_valid.any()):
            return None
        ch_ok = np.ones(3, dtype=np.float32)
        for ch in range(3):
            if (not fill_ok and not probe_ok[ch]) or float(np.abs(seg_f[ch]).max()) == 0.0:
                sp_frames[:, ch].zero_()
                ch_ok[ch] = 0.0
    return sp_frames.cpu(), frame_valid, ch_ok


def extract_mirnov_training_pool(
    shots: list[str],
    modality: str,
    *,
    src_cache_dir: Path,
    cfg: Any,
    norm_stats: dict[str, Any],
    tokeye_audit: dict[str, dict[int, dict[str, Any]]],
    zarr_root: Path,
    device: torch.device,
    frames_per_shot: int = 24,
    max_shots: int = 100,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(seed)
    xs: list[torch.Tensor] = []
    ms: list[np.ndarray] = []
    used = 0
    for s in shots[:max_shots]:
        pt_p = src_cache_dir / f"{int(s)}.pt"
        if not pt_p.is_file():
            continue
        meta = torch.load(pt_p, map_location="cpu", weights_only=False)
        if not meta["present"].get(modality, False):
            continue
        n_live = int(meta["n_live"])
        if n_live < 5:
            continue
        prep = _prepare_mirnov_shot_stft(
            int(s), modality, float(meta["t0_s"]), n_live, cfg, norm_stats, tokeye_audit, zarr_root, device
        )
        if prep is None:
            continue
        sp_frames, frame_valid, ch_ok = prep
        vidx = np.flatnonzero(frame_valid)
        if vidx.size == 0 or float(ch_ok.sum()) <= 0.0:
            continue
        pick = np.sort(rng.choice(vidx, size=min(frames_per_shot, vidx.size), replace=False))
        xs.append(sp_frames[torch.from_numpy(pick)].to(torch.float32))
        ms.append(np.repeat(ch_ok[None, :], pick.size, axis=0))
        used += 1
    if not xs:
        raise RuntimeError(f"No valid {modality} frames extracted from {len(shots)} shots")
    x_cat = torch.cat(xs, dim=0)
    m_cat = torch.from_numpy(np.concatenate(ms, axis=0).astype(np.float32))
    print(f"[pool:{modality}] extracted {int(x_cat.shape[0])} frames from {used} shots", flush=True)
    return x_cat, m_cat


@torch.no_grad()
def eval_mirnov_codec(
    codec: pa3.Mirnov5msSpectroCodec,
    xs: torch.Tensor,
    ms: torch.Tensor,
    *,
    device: torch.device,
    batch_size: int = 48,
) -> dict[str, Any]:
    codec.eval()
    preds, trues, codes_all = [], [], []
    for i in range(0, int(xs.shape[0]), batch_size):
        xb = xs[i : i + batch_size].to(device)
        mb = ms[i : i + batch_size].numpy() > 0.5
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = codec(xb)
            rec = out["recon"].float().cpu().numpy()
            flat_c = td.encode_flat(codec, xb).cpu().numpy()
        xb_np = xb.cpu().numpy()
        codes_all.append(flat_c)
        for bi in range(xb_np.shape[0]):
            if mb[bi].any():
                preds.append(rec[bi, mb[bi]])
                trues.append(xb_np[bi, mb[bi]])
    p_all = np.concatenate([a.reshape(-1) for a in preds])
    t_all = np.concatenate([a.reshape(-1) for a in trues])
    return {
        "phys_nrmse": round(_nrmse(p_all, t_all), 4),
        "spec_corr2d": round(_pearson(p_all, t_all), 4),
        "active_codes": _count_active_codes(codes_all, 1000),
    }


def adapt_d3d_mirnov_codec(
    modality: str,
    *,
    d3d_ckpt_path: Path,
    native_mast_ckpt_path: Path,
    tr_x: torch.Tensor,
    tr_m: torch.Tensor,
    va_x: torch.Tensor,
    va_m: torch.Tensor,
    steps: int,
    device: torch.device,
    out_ckpt_path: Path,
    batch_size: int = 64,
    lr: float = 3e-4,
) -> tuple[pa3.Mirnov5msSpectroCodec, dict[str, Any]]:
    t0 = time.monotonic()
    nat_codec, cfg, _ = pa3.load_spectro_v3_checkpoint(native_mast_ckpt_path, device=device)
    nat_eval = eval_mirnov_codec(nat_codec, va_x, va_m, device=device)
    del nat_codec

    d3d_raw = torch.load(d3d_ckpt_path, map_location="cpu", weights_only=False)
    d3d_sd = d3d_raw.get("codec") or d3d_raw.get("model") or d3d_raw
    model = pa3.Mirnov5msSpectroCodec(cfg).to(device)
    n_ld, n_tot = transfer_matching_weights(d3d_sd, model)
    zs_eval = eval_mirnov_codec(model, va_x, va_m, device=device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=3e-5)
    n = int(tr_x.shape[0])
    gen = torch.Generator(device="cpu").manual_seed(42)

    model.train()
    for step in range(1, steps + 1):
        idx = torch.randint(0, n, (min(batch_size, n),), generator=gen)
        xb = tr_x[idx].to(device)
        mb = tr_m[idx].to(device).unsqueeze(-1).unsqueeze(-1)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model(xb)
        with torch.amp.autocast(device_type=device.type, enabled=False):
            rec = out["recon"].float()
            xbf = xb.float()
            mbf = mb.float()
            denom = mbf.sum().clamp_min(1.0) * float(xbf.shape[2] * xbf.shape[3])
            l_mse = (((rec - xbf) ** 2) * mbf).sum() / denom
            l_l1 = ((rec - xbf).abs() * mbf).sum() / denom
            # Only compute MS-SSIM over active, non-constant (sample, channel) slices in FP32
            b_sz, c_sz, h_sz, w_sz = xbf.shape
            r_flat = rec.reshape(b_sz * c_sz, 1, h_sz, w_sz)
            t_flat = xbf.reshape(b_sz * c_sz, 1, h_sz, w_sz)
            m_flat = mbf.reshape(b_sz * c_sz) > 0.5
            rng_flat = (t_flat.amax(dim=(-2, -1)).squeeze(1) - t_flat.amin(dim=(-2, -1)).squeeze(1)) > 1e-3
            sel = m_flat & rng_flat
            if bool(sel.any()):
                l_ssim = ms_ssim_loss(r_flat[sel], t_flat[sel], win=7, scales=(1, 2))
            else:
                l_ssim = rec.new_zeros(())
            l_ent = model.quantizer.entropy_loss(out["feats"].float(), step=step)
            loss = l_l1 + 0.5 * l_mse + 2.0 * l_ssim + 0.05 * l_ent
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at step {step} for {modality}: l1={l_l1.item()} mse={l_mse.item()} ssim={l_ssim.item()} ent={l_ent.item()}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 500 == 0 or step == steps:
            print(
                f"  [adapt:{modality} {step:4d}/{steps}] loss={loss.item():.4f} "
                f"(l1={l_l1.item():.3f} ssim={l_ssim.item():.3f} ent={l_ent.item():.3f}) "
                f"elapsed={time.monotonic()-t0:.1f}s",
                flush=True,
            )

    model.eval()
    ft_eval = eval_mirnov_codec(model, va_x, va_m, device=device)
    out_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "codec": {k: v.cpu() for k, v in model.state_dict().items()},
            "cfg": cfg,
            "step": int(steps),
            "source_d3d_ckpt": str(d3d_ckpt_path),
            "transferred_tensors": f"{n_ld}/{n_tot}",
            "val_metrics": ft_eval,
        },
        out_ckpt_path,
    )
    rep = {
        "modality": modality,
        "source_d3d_ckpt": str(d3d_ckpt_path),
        "out_ckpt": str(out_ckpt_path),
        "transferred_tensors": f"{n_ld}/{n_tot}",
        "steps": int(steps),
        "native_val": nat_eval,
        "zero_shot_val": zs_eval,
        "adapted_val": ft_eval,
        "elapsed_s": round(time.monotonic() - t0, 1),
    }
    print(f"[adapt:{modality} DONE] native={nat_eval} | zs={zs_eval} | adapted={ft_eval}", flush=True)
    return model, rep


# ---------------------------------------------------------------------------
# Camera Extraction (exact frame_cache.py standardized z space) & DIII-D Adaptation
# ---------------------------------------------------------------------------


def extract_camera_z_pool(
    shots: list[str],
    *,
    camera_fit: Any,
    frames_dir: Path,
    height: int = 120,
    width: int = 160,
    frames_per_shot: int = 40,
    max_shots: int = 100,
    seed: int = 0,
) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    z_list: list[torch.Tensor] = []
    used = 0
    for s in shots:
        if used >= max_shots:
            break
        npz_p = frames_dir / f"{int(s)}.npz"
        if not npz_p.is_file():
            continue
        try:
            with np.load(npz_p, allow_pickle=False) as d:
                u_arr = np.asarray(d["u"], dtype=np.float32)
                m_arr = np.asarray(d["m"], dtype=np.float32)
                s_arr = np.asarray(d["s"], dtype=np.float32)
            if u_arr.shape[0] == 0:
                continue
            pick = np.sort(rng.choice(np.arange(u_arr.shape[0]), size=min(frames_per_shot, u_arr.shape[0]), replace=False))
            u_sel = u_arr[pick]
            m_sel = m_arr[pick][:, None, None]
            s_sel = np.maximum(s_arr[pick], float(camera_fit.s_floor))[:, None, None]
            z_np = np.nan_to_num((u_sel - m_sel) / s_sel, nan=0.0, posinf=0.0, neginf=0.0)
            z_t = torch.from_numpy(z_np[:, None, None, :, :].astype(np.float32))
            if (z_t.shape[-2], z_t.shape[-1]) != (height, width):
                k = z_t.shape[0]
                z_t = F.interpolate(
                    z_t.reshape(k, 1, z_t.shape[-2], z_t.shape[-1]),
                    size=(height, width),
                    mode="bilinear",
                    align_corners=False,
                ).reshape(k, 1, 1, height, width)
            z_list.append(z_t)
            used += 1
        except Exception:
            continue
    if not z_list:
        raise RuntimeError(f"No camera frames extracted from {len(shots)} shots")
    z_cat = torch.cat(z_list, dim=0)
    print(f"[pool:camera_rgb] extracted {int(z_cat.shape[0])} standardized z-frames from {used} shots", flush=True)
    return z_cat


@torch.no_grad()
def eval_camera_codec(
    codec: VideoCodec,
    z_frames: torch.Tensor,
    *,
    device: torch.device,
    batch_size: int = 48,
) -> dict[str, Any]:
    codec.eval()
    mses, l1s, ssims, codes_all = [], [], [], []
    for i in range(0, int(z_frames.shape[0]), batch_size):
        xb = z_frames[i : i + batch_size].to(device)  # (B, 1, 1, H, W)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = codec(xb)
            rec = out["recon"].float()
            tgt = out["x_std"].float()
            flat_c = td.encode_flat(codec, xb).cpu().numpy()
        mses.append(float(F.mse_loss(rec, tgt).item()))
        l1s.append(float(F.l1_loss(rec, tgt).item()))
        # MS-SSIM on (B, 1, H, W)
        r2 = rec[:, :, 0]
        t2 = tgt[:, :, 0]
        ssims.append(float(1.0 - ms_ssim_loss(r2, t2, win=7, scales=(1, 2, 4)).item()))
        codes_all.append(flat_c)
    mean_mse = float(np.mean(mses))
    # Range of standardized z is typically ~[-3, 6] (~9); also report direct z-RMSE and MS-SSIM
    return {
        "z_rmse": round(math.sqrt(max(mean_mse, 0.0)), 4),
        "z_l1": round(float(np.mean(l1s)), 4),
        "ms_ssim": round(float(np.mean(ssims)), 4),
        "active_codes": _count_active_codes(codes_all, 1000),
    }


def adapt_d3d_camera_codec(
    *,
    d3d_ckpt_path: Path,
    native_mast_ckpt_path: Path,
    tr_z: torch.Tensor,
    va_z: torch.Tensor,
    steps: int,
    device: torch.device,
    out_ckpt_path: Path,
    batch_size: int = 64,
    lr: float = 3e-4,
) -> tuple[VideoCodec, dict[str, Any]]:
    t0 = time.monotonic()
    nat_codec, nat_cfg = camera_align.load_camera_codec(native_mast_ckpt_path, device=device)
    nat_eval = eval_camera_codec(nat_codec, va_z, device=device)
    del nat_codec

    # Enable refine_depth=4 (matching DIII-D tangtv_lower!) to transfer CNN refiner & remove 20x20 patch seams!
    adapted_cfg = dataclasses.replace(nat_cfg, refine_depth=4, refine_hidden=64, refine_dilated=False)
    d3d_raw = torch.load(d3d_ckpt_path, map_location="cpu", weights_only=False)
    d3d_sd = d3d_raw.get("codec") or d3d_raw.get("model") or d3d_raw

    model = VideoCodec(adapted_cfg).to(device)
    n_ld, n_tot = transfer_matching_weights(d3d_sd, model)
    zs_eval = eval_camera_codec(model, va_z, device=device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=3e-5)
    n = int(tr_z.shape[0])
    gen = torch.Generator(device="cpu").manual_seed(42)

    model.train()
    for step in range(1, steps + 1):
        idx = torch.randint(0, n, (min(batch_size, n),), generator=gen)
        xb = tr_z[idx].to(device)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model(xb)
        with torch.amp.autocast(device_type=device.type, enabled=False):
            rec = out["recon"].float()
            tgt = out["x_std"].float()
            l_l1 = F.l1_loss(rec, tgt)
            l_mse = F.mse_loss(rec, tgt)
            r2 = rec[:, :, 0]
            t2 = tgt[:, :, 0]
            rng_ok = (t2.amax(dim=(-2, -1)).squeeze(1) - t2.amin(dim=(-2, -1)).squeeze(1)) > 1e-3
            l_ssim = ms_ssim_loss(r2[rng_ok], t2[rng_ok], win=7, scales=(1, 2, 4)) if bool(rng_ok.any()) else rec.new_zeros(())
            gx_r = r2[:, :, :, 1:] - r2[:, :, :, :-1]
            gx_t = t2[:, :, :, 1:] - t2[:, :, :, :-1]
            gy_r = r2[:, :, 1:, :] - r2[:, :, :-1, :]
            gy_t = t2[:, :, 1:, :] - t2[:, :, :-1, :]
            l_grad = F.l1_loss(gx_r, gx_t) + F.l1_loss(gy_r, gy_t)
            l_ent = model.quantizer.entropy_loss(out["feats"].float(), step=step)
            loss = l_l1 + 0.5 * l_mse + 2.5 * l_ssim + 0.25 * l_grad + 0.05 * l_ent
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at step {step} for camera_rgb")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 500 == 0 or step == steps:
            print(
                f"  [adapt:camera_rgb {step:4d}/{steps}] loss={loss.item():.4f} "
                f"(l1={l_l1.item():.3f} ssim={l_ssim.item():.3f} ent={l_ent.item():.3f}) "
                f"elapsed={time.monotonic()-t0:.1f}s",
                flush=True,
            )

    model.eval()
    ft_eval = eval_camera_codec(model, va_z, device=device)
    out_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "codec": {k: v.cpu() for k, v in model.state_dict().items()},
            "cfg": adapted_cfg,
            "step": int(steps),
            "source_d3d_ckpt": str(d3d_ckpt_path),
            "transferred_tensors": f"{n_ld}/{n_tot}",
            "val_metrics": ft_eval,
        },
        out_ckpt_path,
    )
    rep = {
        "modality": "camera_rgb",
        "source_d3d_ckpt": str(d3d_ckpt_path),
        "out_ckpt": str(out_ckpt_path),
        "transferred_tensors": f"{n_ld}/{n_tot}",
        "refine_depth": int(adapted_cfg.refine_depth),
        "steps": int(steps),
        "native_val": nat_eval,
        "zero_shot_val": zs_eval,
        "adapted_val": ft_eval,
        "elapsed_s": round(time.monotonic() - t0, 1),
    }
    print(f"[adapt:camera_rgb DONE] native={nat_eval} | zs={zs_eval} | adapted={ft_eval}", flush=True)
    return model, rep


# ---------------------------------------------------------------------------
# Re-Encode Separate Cache Directory
# ---------------------------------------------------------------------------


def build_adapted_cache(
    shots: list[str],
    *,
    src_cache_dir: Path,
    dst_cache_dir: Path,
    omv_codec: pa3.Mirnov5msSpectroCodec,
    cc_codec: pa3.Mirnov5msSpectroCodec,
    cam_codec: VideoCodec,
    omv_ckpt: Path,
    cc_ckpt: Path,
    cam_ckpt: Path,
    camera_fit: Any,
    camera_frames_dir: Path,
    norm_stats: dict[str, Any],
    tokeye_audit: dict[str, dict[int, dict[str, Any]]],
    zarr_root: Path,
    device: torch.device,
    train100_set: set[str],
    val_report_set: set[str],
) -> dict[str, Any]:
    dst_cache_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    # Copy metadata files verbatim (never modifying src_cache_dir)
    for fn in ("splits.json", "presence.json", "live_end.json"):
        sp = src_cache_dir / fn
        if sp.is_file():
            shutil.copy2(sp, dst_cache_dir / fn)

    # Update _codec_manifest.json AND codec_manifest.json with adapted codec paths
    manifest = json.loads((src_cache_dir / "_codec_manifest.json").read_text(encoding="utf-8"))
    manifest["d3d_adapted_codecs"] = {
        "mirnov_omv": str(omv_ckpt),
        "mirnov_cc": str(cc_ckpt),
        "camera_rgb": str(cam_ckpt),
    }
    manifest["camera_codec_path"] = str(cam_ckpt)
    for mod, cp in (("mirnov_omv", omv_ckpt), ("mirnov_cc", cc_ckpt), ("camera_rgb", cam_ckpt)):
        if mod in manifest.get("modalities", {}):
            manifest["modalities"][mod]["ckpt"] = str(cp)
            manifest["modalities"][mod]["ckpt_path"] = str(cp)
            manifest["modalities"][mod]["source"] = "d3d_adapted_n100_s0"
    manifest_txt = json.dumps(manifest, indent=2) + "\n"
    (dst_cache_dir / "_codec_manifest.json").write_text(manifest_txt, encoding="utf-8")
    (dst_cache_dir / "codec_manifest.json").write_text(manifest_txt, encoding="utf-8")

    # Helper to load raw shot data on CPU threads while GPU encodes
    def _load_shot_raw(s: str) -> dict[str, Any] | None:
        pt_p = src_cache_dir / f"{int(s)}.pt"
        if not pt_p.is_file():
            return None
        doc = torch.load(pt_p, map_location="cpu", weights_only=False)
        out: dict[str, Any] = {"shot": s, "doc": doc}
        t0_s = float(doc["t0_s"])
        n_live = int(doc["n_live"])
        n_frames = int(doc["n_frames"])
        for mod, codec_obj in (("mirnov_omv", omv_codec), ("mirnov_cc", cc_codec)):
            if doc["present"].get(mod, False) and n_live > 0:
                loaded = mirnov_data_v3.load_raw_mirnov_zarr(int(s), mod, zarr_root=zarr_root)
                if loaded is not None:
                    raw, t_mir = loaded
                    audit_info = tokeye_audit.get(mod, {}).get(int(s))
                    _, probe_ok = mirnov_data_v3.select_clean_probe_mask(mod, audit_info)
                    fill_ok = mod == "mirnov_cc"
                    seg_all, nm_all = mirnov_data_v3.slice_mirnov_frame_5ms(raw, t_mir, t0_s, n_frames=n_live)
                    seg_f, _nm_f, true_nm = mirnov_data_v3.prepare_mirnov_raw_frame(
                        seg_all, nm_all, probe_ok,
                        shot_id=int(s), modality=mod,
                        norm_stats=norm_stats.get(mod), fill_unhealthy_with_ok=fill_ok,
                    )
                    if bool(np.any(true_nm < 0.5)):
                        out[mod] = (seg_f, true_nm, probe_ok, fill_ok)
        if doc["present"].get("camera_rgb", False):
            npz_p = camera_frames_dir / f"{int(s)}.npz"
            if npz_p.is_file():
                with np.load(npz_p, allow_pickle=False) as z:
                    times = np.asarray(z["time"], dtype=np.float64)
                    exp_s = float(np.asarray(z["exposure_s"], dtype=np.float64).reshape(()))
                    u_arr = np.asarray(z["u"], dtype=np.float16)
                    m_arr = np.asarray(z["m"], dtype=np.float32)
                    s_arr = np.asarray(z["s"], dtype=np.float32)
                mapping = camera_align.align_exposures_25ms(
                    times, exp_s, t0_s, n_frames,
                    dt_frame=fc3.DT_FRAME_S,
                    convention=str(camera_fit.time_convention),
                    min_overlap_s=fc3.CAMERA_MIN_OVERLAP_5MS_S,
                )
                valid = mapping >= 0
                if bool(valid.any()):
                    uniq_exp, inv = np.unique(mapping[valid], return_inverse=True)
                    u_sel = u_arr[uniq_exp].astype(np.float32)
                    m_sel = m_arr[uniq_exp].astype(np.float32)[:, None, None]
                    s_sel = np.maximum(s_arr[uniq_exp].astype(np.float32), float(camera_fit.s_floor))[:, None, None]
                    z_np = np.nan_to_num((u_sel - m_sel) / s_sel, nan=0.0, posinf=0.0, neginf=0.0)
                    out["camera_rgb"] = (z_np.astype(np.float32), inv.astype(np.int64), np.flatnonzero(valid).astype(np.int64))
        return out

    uniq_tr = {m: set() for m in ("mirnov_omv", "mirnov_cc", "camera_rgb")}
    uniq_va = {m: set() for m in ("mirnov_omv", "mirnov_cc", "camera_rgb")}
    uniq_vr = {m: set() for m in ("mirnov_omv", "mirnov_cc", "camera_rgb")}
    reencoded_counts = {m: 0 for m in ("mirnov_omv", "mirnov_cc", "camera_rgb")}
    done_n = 0

    omv_codec.eval()
    cc_codec.eval()
    cam_codec.eval()

    with ThreadPoolExecutor(max_workers=8) as ex:
        for item in ex.map(_load_shot_raw, shots):
            if item is None:
                continue
            s = item["shot"]
            doc = item["doc"]
            n_live = int(doc["n_live"])
            n_frames = int(doc["n_frames"])

            with torch.no_grad():
                for mod, codec_obj in (("mirnov_omv", omv_codec), ("mirnov_cc", cc_codec)):
                    if mod in item:
                        seg_f, true_nm, probe_ok, fill_ok = item[mod]
                        cfg_m = codec_obj.cfg
                        seg_t = torch.from_numpy(seg_f[None]).to(device, dtype=torch.float32)
                        sp_full = mirnov_data_v3.causal_log_power_stft_5ms(seg_t, cfg_m, n_frames=n_live)[0]
                        fm_full = mirnov_data_v3.causal_spectro_frame_mask_5ms(seg_f, true_nm, cfg_m, n_frames=n_live)
                        sp_frames = sp_full.reshape(3, 256, n_live, 20).permute(2, 0, 1, 3).contiguous()
                        fm_frames = fm_full.reshape(3, n_live, 20).permute(1, 0, 2)
                        frame_valid = (fm_frames.sum(dim=(1, 2)) > 0.0).numpy()
                        for ch in range(3):
                            if (not fill_ok and not probe_ok[ch]) or float(np.abs(seg_f[ch]).max()) == 0.0:
                                sp_frames[:, ch].zero_()
                        live_codes = torch.full((n_live, int(cfg_m.n_tok)), fc3.PLACEHOLDER_CODE, dtype=torch.int16)
                        vidx = np.flatnonzero(frame_valid)
                        for lo in range(0, vidx.size, 128):
                            f_idx = vidx[lo : lo + 128]
                            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                                flat = td.encode_flat(codec_obj, sp_frames[f_idx]).to(torch.int16).cpu()
                            live_codes[torch.from_numpy(f_idx)] = flat
                        doc["codes"][mod] = fc3._pad_codes_i16(live_codes, n_frames)
                        reencoded_counts[mod] += 1

                if "camera_rgb" in item:
                    z_np, inv, valid_idx = item["camera_rgb"]
                    z_all = torch.from_numpy(z_np[:, None, None, :, :])
                    cfg_c = cam_codec.cfg
                    if (z_all.shape[-2], z_all.shape[-1]) != (cfg_c.height, cfg_c.width):
                        k = z_all.shape[0]
                        z_all = F.interpolate(
                            z_all.reshape(k, cfg_c.channels, z_all.shape[-2], z_all.shape[-1]),
                            size=(cfg_c.height, cfg_c.width),
                            mode="bilinear",
                            align_corners=False,
                        ).reshape(k, cfg_c.channels, cfg_c.frames, cfg_c.height, cfg_c.width)
                    chunks = []
                    for lo in range(0, z_all.shape[0], 64):
                        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                            chunks.append(td.encode_flat(cam_codec, z_all[lo : lo + 64].to(device)).to(torch.int16).cpu())
                    uniq_codes = torch.cat(chunks, dim=0)
                    codes_cam = torch.full((n_frames, int(cfg_c.n_tok)), int(cam_codec.codebook_size), dtype=torch.int16)
                    codes_cam[torch.from_numpy(valid_idx)] = uniq_codes[torch.from_numpy(inv)]
                    doc["codes"]["camera_rgb"] = codes_cam
                    reencoded_counts["camera_rgb"] += 1

            # Track active codes across splits
            for mod in ("mirnov_omv", "mirnov_cc", "camera_rgb"):
                if doc["present"].get(mod, False):
                    arr = doc["codes"][mod][:n_live].numpy().reshape(-1)
                    arr = arr[(arr >= 0) & (arr < 1000)]
                    u = arr.tolist()
                    if s in train100_set:
                        uniq_tr[mod].update(u)
                    else:
                        uniq_va[mod].update(u)
                        if s in val_report_set:
                            uniq_vr[mod].update(u)

            torch.save(doc, dst_cache_dir / f"{int(s)}.pt")
            done_n += 1
            if done_n % 200 == 0 or done_n == len(shots):
                dt = time.monotonic() - t0
                print(
                    f"  [cache_d3d_adapted] {done_n:4d}/{len(shots)} shots ({done_n/max(dt,1e-3):.1f} shots/s) "
                    f"reencoded={reencoded_counts}",
                    flush=True,
                )

    summary = {
        "n_shots_written": done_n,
        "reencoded_counts": reencoded_counts,
        "active_codes_train100": {m: len(v) for m, v in uniq_tr.items()},
        "active_codes_val_all": {m: len(v) for m, v in uniq_va.items()},
        "active_codes_val_report_100": {m: len(v) for m, v in uniq_vr.items()},
        "elapsed_s": round(time.monotonic() - t0, 1),
    }
    (dst_cache_dir / "adapt_cache_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[cache_d3d_adapted DONE] {json.dumps(summary)}", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train_shots", type=int, default=100)
    ap.add_argument("--src_cache_dir", type=str, default="/models/intermediate/mast/v4_5ms/cache")
    ap.add_argument("--dst_cache_dir", type=str, default="/models/intermediate/mast/v4_5ms/cache_d3d_adapted")
    ap.add_argument("--out_codecs_dir", type=str, default="/models/intermediate/mast/v4_5ms/codecs_d3d_adapted")
    ap.add_argument("--val_report_cohort", type=str, default="/models/intermediate/mast/v4_5ms/eval/rigor_val_report_100/val_report_cohort.json")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    t_all = time.monotonic()
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    src_cache = Path(args.src_cache_dir)
    dst_cache = Path(args.dst_cache_dir)
    out_codecs = Path(args.out_codecs_dir)
    out_codecs.mkdir(parents=True, exist_ok=True)

    train_all, val_all, _test_held_out = dynamics_v4.resolve_v4_split(src_cache, write=False, log=None)
    train100 = exp_g.subsample_train_shots(train_all, int(args.train_shots), seed=int(args.seed))
    vr_doc = json.loads(Path(args.val_report_cohort).read_text(encoding="utf-8"))
    val_report_shots = [str(int(s)) for s in (vr_doc.get("shots", vr_doc) if isinstance(vr_doc, dict) else vr_doc)]
    val_all_set = set(val_all)
    missing_vr = [s for s in val_report_shots if s not in val_all_set]
    if missing_vr:
        print(f"[warn] {len(missing_vr)} val_report shots not in val_all; appending to cache list", flush=True)
    all_target_shots = sorted(set(train100) | val_all_set | set(val_report_shots), key=int)
    print(
        f"[v4_build_d3d_adapted_cache] device={device} steps={args.steps} "
        f"train100={len(train100)} val={len(val_all)} total_cache_shots={len(all_target_shots)}",
        flush=True,
    )

    zarr_root = Path("/models/level2")
    v3_codecs = Path("/models/intermediate/mast/v3_5ms/codecs")
    norm_stats = mirnov_data_v3.load_mirnov_norm_stats(v3_codecs)
    tokeye_audit = pa3.load_tokeye_audit(pa3.DEFAULT_TOKEYE_SCORES_DIR)
    camera_fit = camera_align.load_camera_fit(camera_align.CAMERA_FIT_DIR_DEFAULT)
    camera_frames_dir = camera_align.CAMERA_FRAMES_DIR_DEFAULT

    # Pick stratified val sample (across campaigns so camera shots are well-represented!) for codec eval
    val_perm = exp_g.permute_val_shots(val_all, seed=int(args.seed))

    # 1. Adapt DIII-D mirnov -> MAST mirnov_omv
    _, cfg_omv, _ = pa3.load_spectro_v3_checkpoint(v3_codecs / "mirnov_omv" / "best.pt", device="cpu")
    omv_tr_x, omv_tr_m = extract_mirnov_training_pool(
        train100, "mirnov_omv", src_cache_dir=src_cache, cfg=cfg_omv,
        norm_stats=norm_stats, tokeye_audit=tokeye_audit, zarr_root=zarr_root,
        device=device, frames_per_shot=24, max_shots=100, seed=11,
    )
    omv_va_x, omv_va_m = extract_mirnov_training_pool(
        val_perm, "mirnov_omv", src_cache_dir=src_cache, cfg=cfg_omv,
        norm_stats=norm_stats, tokeye_audit=tokeye_audit, zarr_root=zarr_root,
        device=device, frames_per_shot=12, max_shots=30, seed=12,
    )
    omv_ckpt = out_codecs / "mirnov_omv" / "codec_best.pt"
    omv_codec, rep_omv = adapt_d3d_mirnov_codec(
        "mirnov_omv",
        d3d_ckpt_path=Path("/models/intermediate/d3d_ignite/codecs/mirnov/codec_best.pt"),
        native_mast_ckpt_path=v3_codecs / "mirnov_omv" / "best.pt",
        tr_x=omv_tr_x, tr_m=omv_tr_m, va_x=omv_va_x, va_m=omv_va_m,
        steps=int(args.steps), device=device, out_ckpt_path=omv_ckpt,
    )

    # 2. Adapt DIII-D mirnov -> MAST mirnov_cc
    _, cfg_cc, _ = pa3.load_spectro_v3_checkpoint(v3_codecs / "mirnov_cc" / "best.pt", device="cpu")
    cc_tr_x, cc_tr_m = extract_mirnov_training_pool(
        train100, "mirnov_cc", src_cache_dir=src_cache, cfg=cfg_cc,
        norm_stats=norm_stats, tokeye_audit=tokeye_audit, zarr_root=zarr_root,
        device=device, frames_per_shot=24, max_shots=100, seed=21,
    )
    cc_va_x, cc_va_m = extract_mirnov_training_pool(
        val_perm, "mirnov_cc", src_cache_dir=src_cache, cfg=cfg_cc,
        norm_stats=norm_stats, tokeye_audit=tokeye_audit, zarr_root=zarr_root,
        device=device, frames_per_shot=12, max_shots=30, seed=22,
    )
    cc_ckpt = out_codecs / "mirnov_cc" / "codec_best.pt"
    cc_codec, rep_cc = adapt_d3d_mirnov_codec(
        "mirnov_cc",
        d3d_ckpt_path=Path("/models/intermediate/d3d_ignite/codecs/mirnov/codec_best.pt"),
        native_mast_ckpt_path=v3_codecs / "mirnov_cc" / "best.pt",
        tr_x=cc_tr_x, tr_m=cc_tr_m, va_x=cc_va_x, va_m=cc_va_m,
        steps=int(args.steps), device=device, out_ckpt_path=cc_ckpt,
    )

    # 3. Adapt DIII-D tangtv_lower -> MAST camera_rgb (with refine_depth=4 in exact standardized z space!)
    cam_tr_z = extract_camera_z_pool(
        train100, camera_fit=camera_fit, frames_dir=camera_frames_dir,
        frames_per_shot=50, max_shots=100, seed=31,
    )
    cam_va_z = extract_camera_z_pool(
        val_perm, camera_fit=camera_fit, frames_dir=camera_frames_dir,
        frames_per_shot=16, max_shots=35, seed=32,
    )
    cam_ckpt = out_codecs / "camera_rgb" / "codec_final.pt"
    cam_codec, rep_cam = adapt_d3d_camera_codec(
        d3d_ckpt_path=Path("/models/intermediate/d3d_ignite/codecs/tangtv_lower/codec_best.pt"),
        native_mast_ckpt_path=camera_align.CAMERA_CODEC_CKPT_DEFAULT,
        tr_z=cam_tr_z, va_z=cam_va_z,
        steps=int(args.steps), device=device, out_ckpt_path=cam_ckpt,
    )

    # 4. Build separate cache_d3d_adapted
    cache_summary = build_adapted_cache(
        all_target_shots,
        src_cache_dir=src_cache,
        dst_cache_dir=dst_cache,
        omv_codec=omv_codec,
        cc_codec=cc_codec,
        cam_codec=cam_codec,
        omv_ckpt=omv_ckpt,
        cc_ckpt=cc_ckpt,
        cam_ckpt=cam_ckpt,
        camera_fit=camera_fit,
        camera_frames_dir=camera_frames_dir,
        norm_stats=norm_stats,
        tokeye_audit=tokeye_audit,
        zarr_root=zarr_root,
        device=device,
        train100_set=set(train100),
        val_report_set=set(val_report_shots),
    )

    full_report = {
        "codecs": {"mirnov_omv": rep_omv, "mirnov_cc": rep_cc, "camera_rgb": rep_cam},
        "cache": cache_summary,
        "total_elapsed_s": round(time.monotonic() - t_all, 1),
    }
    (out_codecs / "adapt_report.json").write_text(json.dumps(full_report, indent=2) + "\n", encoding="utf-8")
    print(f"\n[ALL DONE in {full_report['total_elapsed_s']}s] Report -> {out_codecs / 'adapt_report.json'}", flush=True)


if __name__ == "__main__":
    main()
