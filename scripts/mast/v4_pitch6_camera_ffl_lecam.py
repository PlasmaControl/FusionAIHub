#!/usr/bin/env python3
"""Pitch #6 (Round 4 Gate): Focal Frequency Loss (FFL) + LeCam-PatchGAN for 56-shot DIII-D -> MAST Camera Adaptation.

Directly tests whether adding:
  - Arm A (`ffl_only`): Focal Frequency Loss (Jiang et al., ICCV 2021; alpha=1.0, weight=1.0, Blackwell-safe FP32 rfft2)
  - Arm B (`ffl_lecam_gan`): Arm A + tiny 3-layer spectral-norm PatchGAN (~148K params, exact 15x15 RF < 20x20 patch)
    with LeCam EMA regularization (Tseng et al., CVPR 2021; decay=0.99, lambda_lecam=0.3, lambda_adv=0.05 from step 200)
recovers high-frequency texture (HF Sharp >= 0.55) while preserving PSNR >= 17.0 dB and zero 20x20 patch-boundary seams
strictly from the 56 MAST camera shots inside the N=100 seed-0 train split (zero 9k-shot leakage).

Writes all outputs strictly to a dedicated eval directory without modifying frozen caches or codecs_d3d_adapted.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import spectral_norm

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_REPO_ROOT / "src"), str(_REPO_ROOT / "scripts" / "mast")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tokamak_foundation_model.ignite import train_dynamics as td
from tokamak_foundation_model.ignite.losses import discriminator_loss, ms_ssim_loss
from tokamak_foundation_model.ignite.mast.v2 import camera_align
from tokamak_foundation_model.ignite.mast.v4 import dynamics_v4
from tokamak_foundation_model.ignite.video_codec import VideoCodec
from tokamak_foundation_model.ignite.video_discriminator import FramePatchGAN

import v4_build_d3d_adapted_cache as adapt_mod
import v4_d3d_transfer_experiment as exp_g


# ---------------------------------------------------------------------------
# Pitch #6 Losses & Tiny 15x15 Spectral-Norm PatchGAN with LeCam EMA
# ---------------------------------------------------------------------------


def focal_frequency_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    *,
    alpha: float = 1.0,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Focal Frequency Loss (Jiang et al., ICCV 2021) in FP32 without complex `.abs()` (Blackwell-safe)."""
    pf = torch.fft.rfft2(pred.float(), norm="ortho")
    tf = torch.fft.rfft2(target.float(), norm="ortho")
    dr = pf.real - tf.real
    di = pf.imag - tf.imag
    dist_sq = dr * dr + di * di
    dist = torch.sqrt(dist_sq + eps)
    w = dist.pow(alpha).detach()
    w_max = w.amax(dim=(-2, -1), keepdim=True).clamp_min(eps)
    w = w / w_max
    return (w * dist_sq).mean()


class TinyPatchDiscriminator15(nn.Module):
    """3-layer spectral-norm PatchGAN (~148.4K params, exact 15x15 receptive field < 20x20 ViT patch)."""

    def __init__(self, in_ch: int = 1) -> None:
        super().__init__()
        # RF calc:
        # L1: k=3, s=2 -> RF=3, j=2  (640 params)
        # L2: k=3, s=2 -> RF=7, j=4  (73,856 params)
        # L3: k=3, s=1 -> RF=15, j=4 (73,792 params)
        # Out: k=1, s=1 -> RF=15     (65 params) -> total = 148,353 params (~150K)
        self.b1 = nn.Sequential(
            spectral_norm(nn.Conv2d(in_ch, 64, kernel_size=3, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.b2 = nn.Sequential(
            spectral_norm(nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.b3 = nn.Sequential(
            spectral_norm(nn.Conv2d(128, 64, kernel_size=3, stride=1, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.head = spectral_norm(nn.Conv2d(64, 1, kernel_size=1, stride=1, padding=0))

    def forward_features(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        f1 = self.b1(x)
        f2 = self.b2(f1)
        f3 = self.b3(f2)
        out = self.head(f3)
        return out, [f1, f2, f3]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.forward_features(x)
        return out


# ---------------------------------------------------------------------------
# Held-Out Camera Evaluation Suite (z-space + u-space PSNR + HF Sharp + 20x20 Seam Ratio)
# ---------------------------------------------------------------------------


def extract_camera_eval_bundle(
    shots: list[str | int],
    *,
    camera_fit: Any,
    frames_dir: Path,
    frames_per_shot: int = 16,
    max_shots: int = 35,
    seed: int = 32,
    height: int = 120,
    width: int = 160,
) -> dict[str, Any]:
    """Extract matched ``(z, u, m, s, shot_ids, frame_idx)`` frames for apples-to-apples evaluation."""
    rng = np.random.default_rng(int(seed))
    z_list, u_list, m_list, s_list, meta = [], [], [], [], []
    used = 0
    for sh in shots:
        if used >= max_shots:
            break
        npz_p = frames_dir / f"{int(sh)}.npz"
        if not npz_p.is_file():
            continue
        with np.load(npz_p, allow_pickle=False) as d:
            u_arr = np.asarray(d["u"], dtype=np.float32)
            m_arr = np.asarray(d["m"], dtype=np.float32)
            s_arr = np.asarray(d["s"], dtype=np.float32)
        if u_arr.shape[0] == 0:
            continue
        pick = np.sort(rng.choice(np.arange(u_arr.shape[0]), size=min(frames_per_shot, u_arr.shape[0]), replace=False))
        u_sel = u_arr[pick]
        m_sel = m_arr[pick]
        s_sel = np.maximum(s_arr[pick], float(camera_fit.s_floor))
        u_t = torch.from_numpy(u_sel[:, None, :, :])
        if (u_t.shape[-2], u_t.shape[-1]) != (height, width):
            u_t = F.interpolate(u_t, size=(height, width), mode="bilinear", align_corners=False)
        u_np = u_t[:, 0].numpy().astype(np.float32)
        z_np = np.nan_to_num((u_np - m_sel[:, None, None]) / s_sel[:, None, None], nan=0.0, posinf=0.0, neginf=0.0)
        z_list.append(torch.from_numpy(z_np[:, None, None, :, :].astype(np.float32)))
        u_list.append(u_np)
        m_list.append(m_sel.astype(np.float32))
        s_list.append(s_sel.astype(np.float32))
        for fi in pick:
            meta.append((int(sh), int(fi)))
        used += 1
    if not z_list:
        raise RuntimeError("No camera eval frames found")
    return {
        "z": torch.cat(z_list, dim=0),
        "u": np.concatenate(u_list, axis=0),
        "m": np.concatenate(m_list, axis=0),
        "s": np.concatenate(s_list, axis=0),
        "meta": meta,
        "n_shots": used,
    }


def _lap_rms(a: np.ndarray) -> float:
    lap = a[:, 2:, 1:-1] + a[:, :-2, 1:-1] + a[:, 1:-1, 2:] + a[:, 1:-1, :-2] - 4.0 * a[:, 1:-1, 1:-1]
    return float(math.sqrt(float(np.mean(lap * lap))))


def _patch_seam_ratio(a: np.ndarray, patch: int = 20) -> float:
    """Ratio of mean |gradient| across ``patch x patch`` grid boundaries vs interior adjacent pixels.

    Natural seam-free images score ~1.00; decoders with 20x20 patch seams score >1.15.
    """
    H, W = a.shape[-2], a.shape[-1]
    dx = np.abs(np.diff(a, axis=-1))  # (N, H, W-1), boundary col x -> index x-1
    dy = np.abs(np.diff(a, axis=-2))  # (N, H-1, W), boundary row y -> index y-1
    xb = np.arange(patch - 1, W - 1, patch)
    yb = np.arange(patch - 1, H - 1, patch)
    xi_mask = np.ones(W - 1, dtype=bool)
    xi_mask[xb] = False
    yi_mask = np.ones(H - 1, dtype=bool)
    yi_mask[yb] = False
    rx = float(dx[:, :, xb].mean()) / max(float(dx[:, :, xi_mask].mean()), 1e-8)
    ry = float(dy[:, yb, :].mean()) / max(float(dy[:, yi_mask, :].mean()), 1e-8)
    return 0.5 * (rx + ry)


@torch.no_grad()
def evaluate_camera_bundle(
    codec: VideoCodec,
    bundle: dict[str, Any],
    *,
    device: torch.device,
    batch_size: int = 48,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Return ``(metrics_dict, pred_z_all, pred_u_all)``."""
    codec.eval()
    z_all: torch.Tensor = bundle["z"]
    u_gt: np.ndarray = bundle["u"]
    m_arr: np.ndarray = bundle["m"]
    s_arr: np.ndarray = bundle["s"]
    z_gt = z_all[:, 0, 0].numpy()

    rec_list, ssims, codes_all = [], [], []
    for i in range(0, int(z_all.shape[0]), batch_size):
        xb = z_all[i : i + batch_size].to(device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = codec(xb)
            rec = out["recon"].float()
            tgt = out["x_std"].float()
            flat_c = td.encode_flat(codec, xb).cpu().numpy()
        rec_list.append(rec[:, 0, 0].cpu().numpy())
        ssims.append(float(1.0 - ms_ssim_loss(rec[:, :, 0], tgt[:, :, 0], win=7, scales=(1, 2, 4)).item()))
        codes_all.append(flat_c)

    pred_z = np.concatenate(rec_list, axis=0)
    pred_u = pred_z * s_arr[:, None, None] + m_arr[:, None, None]

    z_rmse = float(math.sqrt(float(np.mean((pred_z - z_gt) ** 2))))
    z_l1 = float(np.mean(np.abs(pred_z - z_gt)))
    dr = max(float(np.percentile(u_gt, 99.5) - np.percentile(u_gt, 0.5)), 1.0)
    u_rmse = float(math.sqrt(float(np.mean((pred_u - u_gt) ** 2))))
    u_psnr = float(20.0 * math.log10(dr / max(u_rmse, 1e-8)))

    hf_sharp = _lap_rms(pred_z) / max(_lap_rms(z_gt), 1e-8)
    seam_pred = _patch_seam_ratio(pred_z, patch=20)
    seam_gt = _patch_seam_ratio(z_gt, patch=20)
    seam_excess = seam_pred - seam_gt

    # Also compute high-frequency FFT radial energy ratio (upper half of spatial frequencies)
    f_gt = np.fft.rfft2(z_gt, norm="ortho")
    f_pr = np.fft.rfft2(pred_z, norm="ortho")
    fy = np.fft.fftfreq(z_gt.shape[-2])[:, None]
    fx = np.fft.rfftfreq(z_gt.shape[-1])[None, :]
    hf_mask = (fx * fx + fy * fy) >= (0.15 * 0.15)
    hf_fft_ratio = float(
        math.sqrt(float(np.mean((f_pr.real[:, hf_mask] ** 2 + f_pr.imag[:, hf_mask] ** 2))))
        / max(math.sqrt(float(np.mean((f_gt.real[:, hf_mask] ** 2 + f_gt.imag[:, hf_mask] ** 2)))), 1e-8)
    )

    metrics = {
        "z_rmse": round(z_rmse, 4),
        "z_l1": round(z_l1, 4),
        "u_psnr": round(u_psnr, 2),
        "ms_ssim": round(float(np.mean(ssims)), 4),
        "hf_sharp": round(hf_sharp, 4),
        "hf_fft_ratio": round(hf_fft_ratio, 4),
        "seam_ratio": round(seam_pred, 4),
        "seam_gt": round(seam_gt, 4),
        "seam_excess": round(seam_excess, 4),
        "active_codes": adapt_mod._count_active_codes(codes_all, 1000),
    }
    return metrics, pred_z, pred_u


# ---------------------------------------------------------------------------
# Arm Trainer (Arm A: FFL-Only | Arm B: FFL + LeCam-PatchGAN)
# ---------------------------------------------------------------------------


def train_pitch6_arm(
    arm_name: str,
    *,
    d3d_ckpt_path: Path,
    native_mast_ckpt_path: Path,
    tr_z: torch.Tensor,
    steps: int,
    device: torch.device,
    out_ckpt_path: Path,
    mse_weight: float = 0.5,
    ssim_weight: float = 2.5,
    grad_weight: float = 0.25,
    ffl_weight: float = 1.0,
    ffl_alpha: float = 1.0,
    use_gan: bool = False,
    gan_start_step: int = 200,
    lambda_adv: float = 0.05,
    adaptive_adv: bool = False,
    adaptive_adv_clamp: float = 10.0,
    fm_weight: float = 0.0,
    lambda_lecam: float = 0.3,
    lecam_decay: float = 0.99,
    refine_dilated: bool = False,
    batch_size: int = 64,
    lr_g: float = 3e-4,
    lr_d: float = 2e-4,
) -> tuple[VideoCodec, dict[str, Any]]:
    t0 = time.monotonic()
    nat_codec, nat_cfg = camera_align.load_camera_codec(native_mast_ckpt_path, device="cpu")
    del nat_codec
    adapted_cfg = dataclasses.replace(nat_cfg, refine_depth=4, refine_hidden=64, refine_dilated=bool(refine_dilated))
    d3d_raw = torch.load(d3d_ckpt_path, map_location="cpu", weights_only=False)
    d3d_sd = d3d_raw.get("codec") or d3d_raw.get("model") or d3d_raw

    torch.manual_seed(42)
    model = VideoCodec(adapted_cfg).to(device)
    n_ld, n_tot = adapt_mod.transfer_matching_weights(d3d_sd, model)

    opt_g = torch.optim.AdamW(model.parameters(), lr=lr_g, weight_decay=1e-4)
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=steps, eta_min=3e-5)

    disc: TinyPatchDiscriminator15 | None = None
    opt_d: torch.optim.AdamW | None = None
    d_params = 0
    ema_real: torch.Tensor | None = None
    ema_fake: torch.Tensor | None = None
    if use_gan:
        disc = TinyPatchDiscriminator15(in_ch=1).to(device)
        d_params = sum(p.numel() for p in disc.parameters())
        opt_d = torch.optim.AdamW(disc.parameters(), lr=lr_d, betas=(0.5, 0.999), weight_decay=1e-4)
        print(
            f"[{arm_name}] Initialized TinyPatchDiscriminator15: {d_params:,} params (RF=15x15) "
            f"| adaptive_adv={adaptive_adv} fm_weight={fm_weight} lambda_adv={lambda_adv}",
            flush=True,
        )

    n = int(tr_z.shape[0])
    gen = torch.Generator(device="cpu").manual_seed(42)
    model.train()
    if disc is not None:
        disc.train()

    last_d_loss = 0.0
    last_lecam = 0.0
    last_g_adv = 0.0
    last_lam_adapt = 1.0
    last_fm = 0.0

    for step in range(1, steps + 1):
        idx = torch.randint(0, n, (min(batch_size, n),), generator=gen)
        xb = tr_z[idx].to(device)
        gan_active = bool(use_gan and disc is not None and opt_d is not None and step >= gan_start_step)

        # ---- Generator forward ----
        opt_g.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model(xb)
        with torch.amp.autocast(device_type=device.type, enabled=False):
            rec = out["recon"].float()
            tgt = out["x_std"].float()
            r2 = rec[:, :, 0]  # (B, 1, H, W)
            t2 = tgt[:, :, 0]

            l_l1 = F.l1_loss(rec, tgt)
            l_mse = F.mse_loss(rec, tgt)
            rng_ok = (t2.amax(dim=(-2, -1)).squeeze(1) - t2.amin(dim=(-2, -1)).squeeze(1)) > 1e-3
            l_ssim = (
                ms_ssim_loss(r2[rng_ok], t2[rng_ok], win=7, scales=(1, 2, 4))
                if bool(rng_ok.any())
                else rec.new_zeros(())
            )
            gx_r = r2[:, :, :, 1:] - r2[:, :, :, :-1]
            gx_t = t2[:, :, :, 1:] - t2[:, :, :, :-1]
            gy_r = r2[:, :, 1:, :] - r2[:, :, :-1, :]
            gy_t = t2[:, :, 1:, :] - t2[:, :, :-1, :]
            l_grad = F.l1_loss(gx_r, gx_t) + F.l1_loss(gy_r, gy_t)
            l_ent = model.quantizer.entropy_loss(out["feats"].float(), step=step)
            l_ffl = focal_frequency_loss(r2, t2, alpha=ffl_alpha)

            l_ref = l_l1 + mse_weight * l_mse + ssim_weight * l_ssim + grad_weight * l_grad + ffl_weight * l_ffl
            loss_g = l_ref + 0.05 * l_ent

            if gan_active:
                assert disc is not None
                disc.eval()
                for p in disc.parameters():
                    p.requires_grad_(False)
                d_fake_for_g, feats_fake = disc.forward_features(r2)
                l_g_adv = -d_fake_for_g.mean()
                if fm_weight > 0.0:
                    with torch.no_grad():
                        _, feats_real = disc.forward_features(t2.detach())
                    l_fm = sum(F.l1_loss(ff, fr) for ff, fr in zip(feats_fake, feats_real)) / float(len(feats_fake))
                    l_ref = l_ref + fm_weight * l_fm
                    loss_g = l_ref + 0.05 * l_ent
                    last_fm = float(l_fm.item())
                if adaptive_adv:
                    last_w = model.decoder.last_layer
                    g_ref = torch.autograd.grad(l_ref, last_w, retain_graph=True)[0]
                    g_adv = torch.autograd.grad(l_g_adv, last_w, retain_graph=True)[0]
                    lam_adapt = (g_ref.norm() / (g_adv.norm() + 1e-4)).clamp(0.0, adaptive_adv_clamp).detach()
                    last_lam_adapt = float(lam_adapt.item())
                    loss_g = loss_g + (lambda_adv * lam_adapt) * l_g_adv
                else:
                    loss_g = loss_g + lambda_adv * l_g_adv
                last_g_adv = float(l_g_adv.item())
                for p in disc.parameters():
                    p.requires_grad_(True)
                disc.train()

        if not torch.isfinite(loss_g):
            raise RuntimeError(f"[{arm_name}] Non-finite generator loss at step {step}")
        loss_g.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt_g.step()
        sched_g.step()

        # ---- Discriminator + LeCam EMA update ----
        if gan_active:
            assert disc is not None and opt_d is not None
            opt_d.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=False):
                d_real = disc(t2.detach())
                d_fake = disc(r2.detach())
                l_d_hinge = F.relu(1.0 - d_real).mean() + F.relu(1.0 + d_fake).mean()

                cur_real = d_real.detach().mean()
                cur_fake = d_fake.detach().mean()
                if ema_real is None or ema_fake is None:
                    ema_real = cur_real.clone()
                    ema_fake = cur_fake.clone()
                else:
                    ema_real.mul_(lecam_decay).add_(cur_real, alpha=1.0 - lecam_decay)
                    ema_fake.mul_(lecam_decay).add_(cur_fake, alpha=1.0 - lecam_decay)

                l_lecam = F.mse_loss(d_real, ema_fake.expand_as(d_real)) + F.mse_loss(d_fake, ema_real.expand_as(d_fake))
                loss_d = l_d_hinge + lambda_lecam * l_lecam
                last_d_loss = float(loss_d.item())
                last_lecam = float(l_lecam.item())
            if not torch.isfinite(loss_d):
                raise RuntimeError(f"[{arm_name}] Non-finite discriminator loss at step {step}")
            loss_d.backward()
            torch.nn.utils.clip_grad_norm_(disc.parameters(), 1.0)
            opt_d.step()

        if step % 400 == 0 or step == steps:
            gan_str = (
                f" d={last_d_loss:.3f} lecam={last_lecam:.3f} fm={last_fm:.3f} lam={last_lam_adapt:.2f} g_adv={last_g_adv:+.3f}"
                if gan_active
                else ""
            )
            print(
                f"  [{arm_name} {step:4d}/{steps}] g_loss={loss_g.item():.4f} "
                f"(l1={l_l1.item():.3f} ssim={l_ssim.item():.3f} ffl={l_ffl.item():.3f} ent={l_ent.item():.3f}{gan_str}) "
                f"elapsed={time.monotonic()-t0:.1f}s",
                flush=True,
            )

    model.eval()
    out_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "codec": {k: v.cpu() for k, v in model.state_dict().items()},
            "cfg": adapted_cfg,
            "step": int(steps),
            "arm": arm_name,
            "source_d3d_ckpt": str(d3d_ckpt_path),
            "transferred_tensors": f"{n_ld}/{n_tot}",
            "disc_params": int(d_params),
        },
        out_ckpt_path,
    )
    info = {
        "arm": arm_name,
        "steps": int(steps),
        "transferred_tensors": f"{n_ld}/{n_tot}",
        "disc_params": int(d_params),
        "elapsed_s": round(time.monotonic() - t0, 1),
        "ckpt": str(out_ckpt_path),
    }
    return model, info


def train_pitch6_arm_e_builtin_gan(
    arm_name: str,
    *,
    d3d_ckpt_path: Path,
    native_mast_ckpt_path: Path,
    tr_z: torch.Tensor,
    steps: int,
    device: torch.device,
    out_ckpt_path: Path,
    batch_size: int = 64,
    lr_g: float = 3e-4,
    lr_d: float = 2e-4,
    adv_weight: float = 1.0,
    adv_warmup: int = 200,
    ffl_weight: float = 0.0,
    lambda_lecam: float = 0.0,
    lecam_decay: float = 0.99,
    refine_dilated: bool = True,
) -> tuple[VideoCodec, dict[str, Any]]:
    """Train DIII-D->MAST 56-shot camera adaptation using IGNITE's built-in FramePatchGAN + VideoCodec.generator_losses."""
    t0 = time.monotonic()
    nat_codec, nat_cfg = camera_align.load_camera_codec(native_mast_ckpt_path, device="cpu")
    del nat_codec
    adapted_cfg = dataclasses.replace(
        nat_cfg,
        refine_depth=4,
        refine_hidden=64,
        refine_dilated=bool(refine_dilated),
        adversarial_weight=float(adv_weight),
        pixel_anchor_weight=1.0,
        fm_weight=1.0,
        adaptive_adv_weight=True,
        adaptive_adv_clamp=50.0,
        adv_warmup_steps=int(adv_warmup),
        entropy_weight=0.25,
    )
    d3d_raw = torch.load(d3d_ckpt_path, map_location="cpu", weights_only=False)
    d3d_sd = d3d_raw.get("codec") or d3d_raw.get("model") or d3d_raw

    torch.manual_seed(42)
    model = VideoCodec(adapted_cfg).to(device)
    n_ld, n_tot = adapt_mod.transfer_matching_weights(d3d_sd, model)
    disc = FramePatchGAN(adapted_cfg, base=32, scales=2).to(device)
    d_params = sum(p.numel() for p in disc.parameters())
    print(
        f"[{arm_name}] Initialized built-in FramePatchGAN: {d_params:,} params | "
        f"refine_dilated={refine_dilated} adv_weight={adv_weight} ffl={ffl_weight} lecam={lambda_lecam} steps={steps}",
        flush=True,
    )

    opt_g = torch.optim.AdamW(model.parameters(), lr=lr_g, weight_decay=1e-4)
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=steps, eta_min=3e-5)
    opt_d = torch.optim.AdamW(disc.parameters(), lr=lr_d, betas=(0.5, 0.999), weight_decay=1e-4)

    n = int(tr_z.shape[0])
    gen = torch.Generator(device="cpu").manual_seed(42)
    model.train()
    disc.train()

    ema_reals: list[torch.Tensor | None] = [None, None]
    ema_fakes: list[torch.Tensor | None] = [None, None]
    last_d = 0.0
    for step in range(1, steps + 1):
        idx = torch.randint(0, n, (min(batch_size, n),), generator=gen)
        xb = tr_z[idx].to(device)

        # Generator step
        opt_g.zero_grad(set_to_none=True)
        for p in disc.parameters():
            p.requires_grad_(False)
        with torch.amp.autocast(device_type=device.type, enabled=False):
            losses = model.generator_losses(xb, disc, adapted_cfg, step=step)
            loss_g = losses["total"]
            if ffl_weight > 0.0:
                x_std_g = model.standardize_input(xb)
                l_ffl = focal_frequency_loss(losses["recon"][:, :, 0], x_std_g[:, :, 0], alpha=1.0)
                loss_g = loss_g + ffl_weight * l_ffl
        for p in disc.parameters():
            p.requires_grad_(True)
        if not torch.isfinite(loss_g):
            raise RuntimeError(f"[{arm_name}] Non-finite generator loss at step {step}")
        loss_g.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt_g.step()
        sched_g.step()

        # Discriminator step (+ optional light LeCam EMA per scale!)
        if step >= adv_warmup:
            opt_d.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=False):
                x_std = model.standardize_input(xb).detach()
                rec_det = losses["recon"].detach()
                d_real = disc(x_std)
                d_fake = disc(rec_det)
                loss_d = sum(
                    F.relu(1.0 - dr).mean() + F.relu(1.0 + df).mean()
                    for dr, df in zip(d_real, d_fake)
                ) / float(len(d_real))
                if lambda_lecam > 0.0:
                    lc_terms = []
                    for si, (dr, df) in enumerate(zip(d_real, d_fake)):
                        cr = dr.detach().mean()
                        cf = df.detach().mean()
                        if ema_reals[si] is None or ema_fakes[si] is None:
                            ema_reals[si] = cr.clone()
                            ema_fakes[si] = cf.clone()
                        else:
                            ema_reals[si].mul_(lecam_decay).add_(cr, alpha=1.0 - lecam_decay)
                            ema_fakes[si].mul_(lecam_decay).add_(cf, alpha=1.0 - lecam_decay)
                        lc_terms.append(
                            F.mse_loss(dr, ema_fakes[si].expand_as(dr))
                            + F.mse_loss(df, ema_reals[si].expand_as(df))
                        )
                    loss_d = loss_d + lambda_lecam * (sum(lc_terms) / float(len(lc_terms)))
                last_d = float(loss_d.item())
            if not torch.isfinite(loss_d):
                raise RuntimeError(f"[{arm_name}] Non-finite discriminator loss at step {step}")
            loss_d.backward()
            torch.nn.utils.clip_grad_norm_(disc.parameters(), 1.0)
            opt_d.step()

        if step % 500 == 0 or step == steps:
            print(
                f"  [{arm_name} {step:4d}/{steps}] tot={loss_g.item():.3f} "
                f"(pix={losses['pixel'].item():.3f} fm={losses['feature_matching'].item():.3f} "
                f"adv={losses['adversarial'].item():+.3f} lam={float(losses['adaptive_weight']):.2f} d={last_d:.3f}) "
                f"elapsed={time.monotonic()-t0:.1f}s",
                flush=True,
            )

    model.eval()
    out_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "codec": {k: v.cpu() for k, v in model.state_dict().items()},
            "cfg": adapted_cfg,
            "step": int(steps),
            "arm": arm_name,
            "source_d3d_ckpt": str(d3d_ckpt_path),
            "transferred_tensors": f"{n_ld}/{n_tot}",
            "disc_params": int(d_params),
        },
        out_ckpt_path,
    )
    return model, {
        "arm": arm_name,
        "steps": int(steps),
        "transferred_tensors": f"{n_ld}/{n_tot}",
        "disc_params": int(d_params),
        "elapsed_s": round(time.monotonic() - t0, 1),
        "ckpt": str(out_ckpt_path),
    }


# ---------------------------------------------------------------------------
# Side-by-Side Full-Frame + 20x20 Seam Zoom Crop Figure
# ---------------------------------------------------------------------------


def render_camera_comparison_png(
    *,
    out_png: Path,
    eval_bundle: dict[str, Any],
    preds_u: dict[str, np.ndarray],
    metrics_vr: dict[str, dict[str, Any]],
    hero_shot: int = 28308,
) -> None:
    """Render 2-row x 5-col comparison (Full frame + zoomed 60x60 crop across 20x20 patch boundaries)."""
    meta = eval_bundle["meta"]
    hero_idxs = [i for i, (sh, _fi) in enumerate(meta) if sh == hero_shot]
    if hero_idxs:
        # Pick bright plasma frame near mid-discharge
        bright = [float(eval_bundle["u"][i].mean()) for i in hero_idxs]
        fi_sel = hero_idxs[int(np.argmax(bright))]
    else:
        fi_sel = 0
    sh_id, exp_idx = meta[fi_sel]
    gt_u = eval_bundle["u"][fi_sel]
    c_lo = float(np.percentile(gt_u, 1.0))
    c_hi = float(np.percentile(gt_u, 99.5))

    # Zoom box: 60x60 region spanning vertical seams x=80,100 and horizontal seams y=40,60 (plasma core + column!)
    y0, y1 = 25, 85
    x0, x1 = 55, 115

    cols = [
        ("gt", "Ground Truth\n(MAST Visible Camera)", gt_u),
        ("native_9k", "Native MAST (9k, refine=0, GAN)", preds_u["native_9k"][fi_sel]),
        ("d3d_nogan", "DIII-D Adapted (56-sh, no-GAN)", preds_u["d3d_nogan"][fi_sel]),
        ("arm_a_ffl", "Arm A: 56-sh + FFL-Only", preds_u["arm_a_ffl"][fi_sel]),
        ("arm_b_ffl_lecam", "Arm B: 56-sh + FFL + Fixed LeCam", preds_u["arm_b_ffl_lecam"][fi_sel]),
    ]
    if "arm_f_framegan_lecam" in preds_u:
        cols.append(("arm_f_framegan_lecam", "Arm F: FrameGAN + LeCam + FFL (RF=31)", preds_u["arm_f_framegan_lecam"][fi_sel]))
    elif "arm_e_frame_patchgan" in preds_u:
        cols.append(("arm_e_frame_patchgan", "Arm E: FramePatchGAN (RF=31)", preds_u["arm_e_frame_patchgan"][fi_sel]))
    elif "arm_d_vqgan_lecam" in preds_u:
        cols.append(("arm_d_vqgan_lecam", "Arm D: L1+FFL + Adapt-LeCam (RF=31)", preds_u["arm_d_vqgan_lecam"][fi_sel]))
    elif "arm_c_adapt_lecam_fm" in preds_u:
        cols.append(("arm_c_adapt_lecam_fm", "Arm C: FFL + Adapt-LeCam + FM", preds_u["arm_c_adapt_lecam_fm"][fi_sel]))

    n_cols = len(cols)
    fig = plt.figure(figsize=(4.2 * n_cols, 8.8), dpi=180, facecolor="white")
    gs = fig.add_gridspec(2, n_cols, height_ratios=[1.0, 1.0], hspace=0.28, wspace=0.10, left=0.035, right=0.985, top=0.86, bottom=0.05)

    fig.suptitle(
        f"56-Shot DIII-D -> MAST 2D Camera Codec Adaptation: Focal Frequency Loss + LeCam-PatchGAN (15x15 RF)\n"
        f"Held-Out MAST Shot #{sh_id} (Exposure #{exp_idx}) — Full Frame (Top) & 60x60 Seam-Boundary Zoom (Bottom; dashed = 20x20 ViT patch edges)",
        fontsize=12.5, fontweight="bold", y=0.96,
    )

    for ci, (key, label, img) in enumerate(cols):
        ax0 = fig.add_subplot(gs[0, ci])
        ax0.imshow(img, cmap="inferno", vmin=c_lo, vmax=c_hi, aspect="equal")
        rect = plt.Rectangle((x0, y0), x1 - x0, y1 - y0, linewidth=1.4, edgecolor="#00E5FF", facecolor="none", linestyle="--")
        ax0.add_patch(rect)
        if key == "gt":
            gt_seam = metrics_vr["d3d_nogan"]["seam_gt"]
            title_top = f"{label}\nSeam Ratio = {gt_seam:.2f} (ideal 1.00)"
        else:
            m = metrics_vr[key]
            title_top = (
                f"{label}\n"
                f"PSNR={m['u_psnr']:.1f} dB | HF={m['hf_sharp']:.2f} | Seam={m['seam_ratio']:.2f} | z={m['z_rmse']:.3f}"
            )
        ax0.set_title(title_top, fontsize=8.8, fontweight="bold")
        ax0.set_xticks([])
        ax0.set_yticks([])
        if ci == 0:
            ax0.set_ylabel("Full Frame\n(120 x 160)", fontsize=9.5, fontweight="bold")

        ax1 = fig.add_subplot(gs[1, ci])
        crop = img[y0:y1, x0:x1]
        ax1.imshow(crop, cmap="inferno", vmin=c_lo, vmax=c_hi, aspect="equal")
        # Draw subtle cyan ticks/lines at the exact 20x20 patch boundaries inside the crop
        for gx in (60, 80, 100):
            if x0 < gx < x1:
                ax1.axvline(gx - x0 - 0.5, color="#00E5FF", linestyle=":", linewidth=0.9, alpha=0.65)
        for gy in (40, 60, 80):
            if y0 < gy < y1:
                ax1.axhline(gy - y0 - 0.5, color="#00E5FF", linestyle=":", linewidth=0.9, alpha=0.65)
        if key == "gt":
            ax1.set_title("60x60 Core Crop (Ground Truth)", fontsize=8.6)
        else:
            m = metrics_vr[key]
            ax1.set_title(
                f"HF Sharp={m['hf_sharp']:.2f} | FFT-HF={m['hf_fft_ratio']:.2f} | Active={m['active_codes']}/1000",
                fontsize=8.4,
            )
        ax1.set_xticks([])
        ax1.set_yticks([])
        if ci == 0:
            ax1.set_ylabel("60 x 60 Zoom\n(Across 20px Seams)", fontsize=9.5, fontweight="bold")

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180, facecolor="white")
    plt.close(fig)
    print(f"[DONE] Saved Pitch #6 camera comparison PNG -> {out_png}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--src_cache_dir", default="/models/intermediate/mast/v4_5ms/cache")
    ap.add_argument("--d3d_cam_ckpt", default="/models/intermediate/d3d_ignite/codecs/tangtv_lower/codec_best.pt")
    ap.add_argument("--native_cam_ckpt", default=str(camera_align.CAMERA_CODEC_CKPT_DEFAULT))
    ap.add_argument("--nogan_cam_ckpt", default="/models/intermediate/mast/v4_5ms/codecs_d3d_adapted/camera_rgb/codec_final.pt")
    ap.add_argument("--out_dir", default="/models/intermediate/mast/v4_5ms/eval/pitch6_camera_ffl_lecam")
    ap.add_argument("--hero_shot", type=int, default=28308)
    ap.add_argument("--reuse_ab", action="store_true", help="Reuse existing Arm A/B/C checkpoints in out_dir.")
    ap.add_argument("--run_arm_c", action="store_true", help="Also run Arm C (VQGAN-adaptive LeCam-PatchGAN + FM + dilated refiner).")
    ap.add_argument("--run_arm_d", action="store_true", help="Also run Arm D (L1-only + FFL + VQGAN-adaptive LeCam-PatchGAN + FM + dilated refiner).")
    ap.add_argument("--run_arm_e", action="store_true", help="Also run Arm E (IGNITE built-in FramePatchGAN + VideoCodec.generator_losses + dilated RF=31).")
    ap.add_argument("--run_arm_f", action="store_true", help="Also run Arm F (IGNITE built-in FramePatchGAN + light LeCam 0.05 + FFL 0.5 + dilated RF=31).")
    args = ap.parse_args()

    t_all = time.monotonic()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Exact N=100 seed-0 train split + val split (ZERO 9k-shot or test leakage!)
    src_cache = Path(args.src_cache_dir)
    train_all, val_all, _test_held_out = dynamics_v4.resolve_v4_split(src_cache, write=False, log=None)
    train100 = exp_g.subsample_train_shots(train_all, 100, seed=0)
    val_perm = exp_g.permute_val_shots(val_all, seed=0)

    camera_fit = camera_align.load_camera_fit(camera_align.CAMERA_FIT_DIR_DEFAULT)
    frames_dir = camera_align.CAMERA_FRAMES_DIR_DEFAULT

    print(f"[Pitch #6] device={device} steps={args.steps} out_dir={out_dir}", flush=True)
    tr_z = adapt_mod.extract_camera_z_pool(
        train100, camera_fit=camera_fit, frames_dir=frames_dir,
        frames_per_shot=50, max_shots=100, seed=31,
    )
    val35_bundle = extract_camera_eval_bundle(
        val_perm, camera_fit=camera_fit, frames_dir=frames_dir,
        frames_per_shot=16, max_shots=35, seed=32,
    )
    vr7_shots = [28308, 19388, 20254, 21797, 23857, 26366, 26759]
    vr7_bundle = extract_camera_eval_bundle(
        vr7_shots, camera_fit=camera_fit, frames_dir=frames_dir,
        frames_per_shot=24, max_shots=10, seed=33,
    )
    print(
        f"[Pitch #6] Pools ready: train={tuple(tr_z.shape)} | val35={tuple(val35_bundle['z'].shape)} ({val35_bundle['n_shots']} sh) | "
        f"vr7={tuple(vr7_bundle['z'].shape)} ({vr7_bundle['n_shots']} sh)",
        flush=True,
    )

    # Evaluate baselines on identical bundles
    metrics_val35: dict[str, dict[str, Any]] = {}
    metrics_vr7: dict[str, dict[str, Any]] = {}
    preds_vr7_u: dict[str, np.ndarray] = {}

    for tag, ckpt_p in (
        ("native_9k", Path(args.native_cam_ckpt)),
        ("d3d_nogan", Path(args.nogan_cam_ckpt)),
    ):
        codec, _cfg = camera_align.load_camera_codec(ckpt_p, device=device)
        m35, _, _ = evaluate_camera_bundle(codec, val35_bundle, device=device)
        m7, _, u7 = evaluate_camera_bundle(codec, vr7_bundle, device=device)
        metrics_val35[tag] = m35
        metrics_vr7[tag] = m7
        preds_vr7_u[tag] = u7
        del codec
        print(f"  [baseline:{tag}] val35={m35} | vr7={m7}", flush=True)

    arms_info: dict[str, Any] = {}
    arm_a_ckpt = out_dir / "arm_a_ffl_codec.pt"
    if args.reuse_ab and arm_a_ckpt.is_file():
        arm_a_codec, _ = camera_align.load_camera_codec(arm_a_ckpt, device=device)
        arms_info["arm_a_ffl"] = {"arm": "arm_a_ffl", "reused": True, "ckpt": str(arm_a_ckpt)}
    else:
        arm_a_codec, arms_info["arm_a_ffl"] = train_pitch6_arm(
            "arm_a_ffl",
            d3d_ckpt_path=Path(args.d3d_cam_ckpt),
            native_mast_ckpt_path=Path(args.native_cam_ckpt),
            tr_z=tr_z,
            steps=int(args.steps),
            device=device,
            out_ckpt_path=arm_a_ckpt,
            ffl_weight=1.0,
            ffl_alpha=1.0,
            use_gan=False,
            batch_size=int(args.batch_size),
        )
    m35_a, _, _ = evaluate_camera_bundle(arm_a_codec, val35_bundle, device=device)
    m7_a, _, u7_a = evaluate_camera_bundle(arm_a_codec, vr7_bundle, device=device)
    metrics_val35["arm_a_ffl"] = m35_a
    metrics_vr7["arm_a_ffl"] = m7_a
    preds_vr7_u["arm_a_ffl"] = u7_a
    del arm_a_codec
    print(f"  [arm_a_ffl DONE] val35={m35_a} | vr7={m7_a}", flush=True)

    arm_b_ckpt = out_dir / "arm_b_ffl_lecam_codec.pt"
    if args.reuse_ab and arm_b_ckpt.is_file():
        arm_b_codec, _ = camera_align.load_camera_codec(arm_b_ckpt, device=device)
        arms_info["arm_b_ffl_lecam"] = {"arm": "arm_b_ffl_lecam", "reused": True, "ckpt": str(arm_b_ckpt)}
    else:
        arm_b_codec, arms_info["arm_b_ffl_lecam"] = train_pitch6_arm(
            "arm_b_ffl_lecam",
            d3d_ckpt_path=Path(args.d3d_cam_ckpt),
            native_mast_ckpt_path=Path(args.native_cam_ckpt),
            tr_z=tr_z,
            steps=int(args.steps),
            device=device,
            out_ckpt_path=arm_b_ckpt,
            ffl_weight=1.0,
            ffl_alpha=1.0,
            use_gan=True,
            gan_start_step=200,
            lambda_adv=0.05,
            lambda_lecam=0.3,
            lecam_decay=0.99,
            batch_size=int(args.batch_size),
        )
    m35_b, _, _ = evaluate_camera_bundle(arm_b_codec, val35_bundle, device=device)
    m7_b, _, u7_b = evaluate_camera_bundle(arm_b_codec, vr7_bundle, device=device)
    metrics_val35["arm_b_ffl_lecam"] = m35_b
    metrics_vr7["arm_b_ffl_lecam"] = m7_b
    preds_vr7_u["arm_b_ffl_lecam"] = u7_b
    del arm_b_codec
    print(f"  [arm_b_ffl_lecam DONE] val35={m35_b} | vr7={m7_b}", flush=True)

    arm_keys = ["arm_a_ffl", "arm_b_ffl_lecam"]
    if args.run_arm_c or args.run_arm_d or args.run_arm_e or args.run_arm_f:
        arm_c_ckpt = out_dir / "arm_c_adapt_lecam_fm_codec.pt"
        if args.reuse_ab and arm_c_ckpt.is_file():
            arm_c_codec, _ = camera_align.load_camera_codec(arm_c_ckpt, device=device)
            arms_info["arm_c_adapt_lecam_fm"] = {"arm": "arm_c_adapt_lecam_fm", "reused": True, "ckpt": str(arm_c_ckpt)}
        else:
            arm_c_codec, arms_info["arm_c_adapt_lecam_fm"] = train_pitch6_arm(
                "arm_c_adapt_lecam_fm",
                d3d_ckpt_path=Path(args.d3d_cam_ckpt),
                native_mast_ckpt_path=Path(args.native_cam_ckpt),
                tr_z=tr_z,
                steps=int(args.steps),
                device=device,
                out_ckpt_path=arm_c_ckpt,
                ffl_weight=1.0,
                ffl_alpha=1.0,
                use_gan=True,
                gan_start_step=200,
                lambda_adv=0.35,
                adaptive_adv=True,
                adaptive_adv_clamp=10.0,
                fm_weight=1.0,
                lambda_lecam=0.3,
                lecam_decay=0.99,
                refine_dilated=True,
                batch_size=int(args.batch_size),
            )
        m35_c, _, _ = evaluate_camera_bundle(arm_c_codec, val35_bundle, device=device)
        m7_c, _, u7_c = evaluate_camera_bundle(arm_c_codec, vr7_bundle, device=device)
        metrics_val35["arm_c_adapt_lecam_fm"] = m35_c
        metrics_vr7["arm_c_adapt_lecam_fm"] = m7_c
        preds_vr7_u["arm_c_adapt_lecam_fm"] = u7_c
        del arm_c_codec
        arm_keys.append("arm_c_adapt_lecam_fm")
        print(f"  [arm_c_adapt_lecam_fm DONE] val35={m35_c} | vr7={m7_c}", flush=True)

    if args.run_arm_d or args.run_arm_e or args.run_arm_f:
        arm_d_ckpt = out_dir / "arm_d_vqgan_lecam_codec.pt"
        if args.reuse_ab and arm_d_ckpt.is_file():
            arm_d_codec, _ = camera_align.load_camera_codec(arm_d_ckpt, device=device)
            arms_info["arm_d_vqgan_lecam"] = {"arm": "arm_d_vqgan_lecam", "reused": True, "ckpt": str(arm_d_ckpt)}
        else:
            arm_d_codec, arms_info["arm_d_vqgan_lecam"] = train_pitch6_arm(
                "arm_d_vqgan_lecam",
                d3d_ckpt_path=Path(args.d3d_cam_ckpt),
                native_mast_ckpt_path=Path(args.native_cam_ckpt),
                tr_z=tr_z,
                steps=int(args.steps),
                device=device,
                out_ckpt_path=arm_d_ckpt,
                mse_weight=0.0,
                ssim_weight=0.0,
                grad_weight=0.0,
                ffl_weight=0.5,
                ffl_alpha=1.0,
                use_gan=True,
                gan_start_step=200,
                lambda_adv=1.0,
                adaptive_adv=True,
                adaptive_adv_clamp=20.0,
                fm_weight=1.0,
                lambda_lecam=0.3,
                lecam_decay=0.99,
                refine_dilated=True,
                batch_size=int(args.batch_size),
            )
        m35_d, _, _ = evaluate_camera_bundle(arm_d_codec, val35_bundle, device=device)
        m7_d, _, u7_d = evaluate_camera_bundle(arm_d_codec, vr7_bundle, device=device)
        metrics_val35["arm_d_vqgan_lecam"] = m35_d
        metrics_vr7["arm_d_vqgan_lecam"] = m7_d
        preds_vr7_u["arm_d_vqgan_lecam"] = u7_d
        del arm_d_codec
        arm_keys.append("arm_d_vqgan_lecam")
        print(f"  [arm_d_vqgan_lecam DONE] val35={m35_d} | vr7={m7_d}", flush=True)

    if args.run_arm_e or args.run_arm_f:
        arm_e_ckpt = out_dir / "arm_e_frame_patchgan_codec.pt"
        if args.reuse_ab and arm_e_ckpt.is_file():
            arm_e_codec, _ = camera_align.load_camera_codec(arm_e_ckpt, device=device)
            arms_info["arm_e_frame_patchgan"] = {"arm": "arm_e_frame_patchgan", "reused": True, "ckpt": str(arm_e_ckpt)}
        else:
            arm_e_codec, arms_info["arm_e_frame_patchgan"] = train_pitch6_arm_e_builtin_gan(
                "arm_e_frame_patchgan",
                d3d_ckpt_path=Path(args.d3d_cam_ckpt),
                native_mast_ckpt_path=Path(args.native_cam_ckpt),
                tr_z=tr_z,
                steps=int(args.steps),
                device=device,
                out_ckpt_path=arm_e_ckpt,
                batch_size=int(args.batch_size),
                adv_weight=1.0,
                adv_warmup=200,
                refine_dilated=True,
            )
        m35_e, _, _ = evaluate_camera_bundle(arm_e_codec, val35_bundle, device=device)
        m7_e, _, u7_e = evaluate_camera_bundle(arm_e_codec, vr7_bundle, device=device)
        metrics_val35["arm_e_frame_patchgan"] = m35_e
        metrics_vr7["arm_e_frame_patchgan"] = m7_e
        preds_vr7_u["arm_e_frame_patchgan"] = u7_e
        del arm_e_codec
        arm_keys.append("arm_e_frame_patchgan")
        print(f"  [arm_e_frame_patchgan DONE] val35={m35_e} | vr7={m7_e}", flush=True)

    if args.run_arm_f:
        arm_f_ckpt = out_dir / "arm_f_framegan_lecam_codec.pt"
        arm_f_codec, arms_info["arm_f_framegan_lecam"] = train_pitch6_arm_e_builtin_gan(
            "arm_f_framegan_lecam",
            d3d_ckpt_path=Path(args.d3d_cam_ckpt),
            native_mast_ckpt_path=Path(args.native_cam_ckpt),
            tr_z=tr_z,
            steps=int(args.steps),
            device=device,
            out_ckpt_path=arm_f_ckpt,
            batch_size=int(args.batch_size),
            lr_g=3e-4,
            lr_d=2e-4,
            adv_weight=1.2,
            adv_warmup=200,
            ffl_weight=0.5,
            lambda_lecam=0.05,
            lecam_decay=0.99,
            refine_dilated=True,
        )
        m35_f, _, _ = evaluate_camera_bundle(arm_f_codec, val35_bundle, device=device)
        m7_f, _, u7_f = evaluate_camera_bundle(arm_f_codec, vr7_bundle, device=device)
        metrics_val35["arm_f_framegan_lecam"] = m35_f
        metrics_vr7["arm_f_framegan_lecam"] = m7_f
        preds_vr7_u["arm_f_framegan_lecam"] = u7_f
        del arm_f_codec
        arm_keys.append("arm_f_framegan_lecam")
        print(f"  [arm_f_framegan_lecam DONE] val35={m35_f} | vr7={m7_f}", flush=True)

    # Gate checks (against #482 criteria: HF Sharp >= 0.55, PSNR >= 17.0 dB, seam_ratio <= d3d_nogan baseline)
    base_seam_35 = metrics_val35["d3d_nogan"]["seam_ratio"]
    base_seam_7 = metrics_vr7["d3d_nogan"]["seam_ratio"]
    verdicts = {}
    for arm_key in arm_keys:
        m35 = metrics_val35[arm_key]
        m7 = metrics_vr7[arm_key]
        verdicts[arm_key] = {
            "val35_hf_pass": bool(m35["hf_sharp"] >= 0.55),
            "val35_psnr_pass": bool(m35["u_psnr"] >= 17.0),
            "val35_seam_pass": bool(m35["seam_ratio"] <= base_seam_35 + 0.02),
            "val35_all_pass": bool(m35["hf_sharp"] >= 0.55 and m35["u_psnr"] >= 17.0 and m35["seam_ratio"] <= base_seam_35 + 0.02),
            "vr7_hf_pass": bool(m7["hf_sharp"] >= 0.55),
            "vr7_psnr_pass": bool(m7["u_psnr"] >= 17.0),
            "vr7_seam_pass": bool(m7["seam_ratio"] <= base_seam_7 + 0.02),
            "vr7_all_pass": bool(m7["hf_sharp"] >= 0.55 and m7["u_psnr"] >= 17.0 and m7["seam_ratio"] <= base_seam_7 + 0.02),
        }

    out_png = out_dir / "pitch6_camera_ffl_lecam_compare.png"
    render_camera_comparison_png(
        out_png=out_png,
        eval_bundle=vr7_bundle,
        preds_u=preds_vr7_u,
        metrics_vr=metrics_vr7,
        hero_shot=int(args.hero_shot),
    )

    report = {
        "steps": int(args.steps),
        "train_frames": int(tr_z.shape[0]),
        "val35_frames": int(val35_bundle["z"].shape[0]),
        "vr7_frames": int(vr7_bundle["z"].shape[0]),
        "vr7_shots": vr7_shots,
        "arms": arms_info,
        "metrics_val35": metrics_val35,
        "metrics_vr7": metrics_vr7,
        "verdicts": verdicts,
        "out_png": str(out_png),
        "total_elapsed_s": round(time.monotonic() - t_all, 1),
    }
    out_json = out_dir / "pitch6_report.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("[Pitch #6 SUMMARY]", json.dumps({"val35": metrics_val35, "vr7": metrics_vr7, "verdicts": verdicts}, indent=2), flush=True)


if __name__ == "__main__":
    main()
