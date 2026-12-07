"""Phase-A 5 ms learned codecs (Mirnov5msSpectroCodec & FastTS5msCodec) with 5-frame (25 ms) multi-frame training."""

from __future__ import annotations

import copy
import json
import math
import multiprocessing as mp
import shutil
import time
import warnings
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

with warnings.catch_warnings():
    warnings.filterwarnings("ignore", message=r".*torch\.jit\.script.*is deprecated.*", category=FutureWarning)
    from ... import data as ignite_data
    from ... import gate as ignite_gate, spike
    from ...codec import SpectroCodec
    from ...config import FastTSCodecConfig, SpectroCodecConfig
    from ...discriminator import MultiScaleSpectroGAN
    from ...fastts_codec import FastTSCodec, _FASTTS_LIVE_VAR_EPS
    from ...fastts_discriminator import Env1DPatchGAN
    from ...losses import (
        _as_score_list,
        _hinge_fake,
        _hinge_real,
        _mean_over_maps,
        feature_matching_loss,
        ms_ssim_loss,
        multiscale_recon_loss,
    )
    from .. import cache, transform
    from ..v2 import impulse_metrics, phase_a_codecs as v2_phase_a, spectral_metrics
from . import fastts_data_v3, mirnov_data_v3, timebase

DEFAULT_V3_ROOT: Path = timebase.DEFAULT_V3_ROOT
DEFAULT_TOKEYE_SCORES_DIR: Path = v2_phase_a.DEFAULT_TOKEYE_SCORES_DIR
DEFAULT_TOKEYE_CKPT: Path = v2_phase_a.DEFAULT_TOKEYE_CKPT
SEQ_FRAMES_25MS: int = 5


# ---------------------------------------------------------------------------
# 1. Config Builders with Strict v3 / v4 Closed-Negative Invariant Guards
# ---------------------------------------------------------------------------


def build_mirnov_v3_config(
    modality: str,
    norm_stats: Mapping[str, Any] | None = None,
    **overrides: Any,
) -> SpectroCodecConfig:
    """Build 5 ms ``SpectroCodecConfig`` enforcing all 7 v4 closed negatives + 64 tok/frame."""
    cfg = mirnov_data_v3.default_mirnov_spectro_config_5ms(modality, **overrides)
    if norm_stats is not None:
        st = (
            norm_stats[modality]
            if modality in norm_stats and isinstance(norm_stats[modality], Mapping)
            else norm_stats
        )
        mirnov_data_v3.apply_mirnov_norm_stats(cfg, st)

    violations: list[str] = []
    if (
        cfg.channels != mirnov_data_v3.MIRNOV_CHANNELS
        or cfg.freq_bins != mirnov_data_v3.MIRNOV_FREQ_BINS
        or cfg.time_frames != mirnov_data_v3.MIRNOV_TIME_FRAMES_5MS
    ):
        violations.append(
            f"expected (3, 256, 20), got ({cfg.channels}, {cfg.freq_bins}, {cfg.time_frames})"
        )
    if cfg.band_pool != 0 or cfg.patch_f != 4 or cfg.patch_t != 20:
        violations.append(
            f"expected band_pool=0, patch_f=4, patch_t=20 (64 tok/f); "
            f"got {cfg.band_pool}, {cfg.patch_f}, {cfg.patch_t}"
        )
    if int(cfg.stft_n_fft) != 512 or int(cfg.stft_hop) != 125:
        violations.append(f"expected stft_n_fft=512, stft_hop=125; got {cfg.stft_n_fft}, {cfg.stft_hop}")
    if list(cfg.fsq_levels) != [8, 5, 5, 5]:
        violations.append(f"expected fsq_levels=[8,5,5,5], got {cfg.fsq_levels}")
    if cfg.gain_shape:
        violations.append("gain_shape must be False (closed negative)")
    if float(cfg.consistency_weight) != 0.0:
        violations.append("consistency_weight must be 0.0 (closed negative)")
    if int(cfg.target_time_smooth) != 0:
        violations.append("target_time_smooth must be 0 (closed negative)")
    if float(cfg.peak_weight) != 0.0:
        violations.append("peak_weight must be 0.0 (closed negative)")
    if float(cfg.freq_grad_weight) != 0.0:
        violations.append("freq_grad_weight must be 0.0 (closed negative)")
    if cfg.input_instance_norm:
        violations.append("input_instance_norm must be False (closed negative)")
    if cfg.discriminator != "multiscale":
        violations.append(f"discriminator must be 'multiscale', got {cfg.discriminator!r}")
    if int(cfg.refine_depth) != 6 or not bool(cfg.refine_dilated):
        violations.append("refine_depth=6 and refine_dilated=True required")
    if violations:
        raise ValueError("Mirnov v3 5ms config invariant violation: " + "; ".join(violations))
    return cfg


def build_fastts_v3_config(
    modality: str,
    **overrides: Any,
) -> FastTSCodecConfig:
    """Build 5 ms Arm-B ``FastTSCodecConfig`` (``window=250, patch_w=25 -> 10 tok/f``)."""
    cfg = fastts_data_v3.default_fastts_config_5ms(modality, **overrides)
    violations: list[str] = []
    if not cfg.is_raw:
        violations.append(f"Arm B requires target='raw', got {cfg.target!r}")
    if int(cfg.window_samples) != fastts_data_v3.FASTTS_SAMPLES_PER_5MS:
        violations.append(f"expected window=250, got {cfg.window_samples}")
    if int(cfg.patch_w) != fastts_data_v3.FASTTS_PATCH_W or int(cfg.n_tok) != 10:
        violations.append(f"expected patch_w=25 -> 10 tok/f, got patch_w={cfg.patch_w}, n_tok={cfg.n_tok}")
    if list(cfg.fsq_levels) != [8, 5, 5, 5]:
        violations.append(f"expected fsq_levels=[8,5,5,5], got {cfg.fsq_levels}")
    if float(cfg.ssim_weight) <= 0.0:
        violations.append("ssim_weight must be > 0")
    if float(cfg.adversarial_weight) <= 0.0:
        violations.append("adversarial_weight must be > 0")
    if violations:
        raise ValueError("FastTS v3 5ms config invariant violation: " + "; ".join(violations))
    return cfg


def make_fastts_25ms_disc_config(cfg_5ms: FastTSCodecConfig, seq_frames: int = SEQ_FRAMES_25MS) -> FastTSCodecConfig:
    """Clone ``cfg_5ms`` with ``window = seq_frames * 250`` (1,250 samples) for ``Env1DPatchGAN``."""
    d_cfg = copy.deepcopy(cfg_5ms)
    d_cfg.window = int(cfg_5ms.window_samples) * int(seq_frames)
    return d_cfg


# ---------------------------------------------------------------------------
# 2. 5 ms Codec Subclasses with 5-Frame (25 ms) Concatenated Adversarial Training
# ---------------------------------------------------------------------------


class Mirnov5msSpectroCodec(SpectroCodec):
    """Per-5ms-frame ``SpectroCodec`` (64 tok/f) trained with 5-frame (25 ms) concatenated critic/MS-SSIM.

    Because this directly subclasses :class:`SpectroCodec` without adding extra parameters, its
    ``state_dict`` and single-frame ``forward((B, 3, 256, 20))`` are 100% compatible with
    ``ignite.train_dynamics.encode_flat`` and ``ignite.eval_dynamics.decode_flat``.
    """

    def forward_multiframe(
        self,
        x_seq: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Encode & decode ``K`` consecutive 5 ms frames independently and concatenate along time.

        ``x_seq`` has shape ``(B, K, 3, 256, 20)`` -> returns dict with:
          - ``recon_frames``: ``(B, K, 3, 256, 20)``
          - ``recon_cat``: ``(B, 3, 256, K*20)`` (``(B, 3, 256, 100)`` for ``K=5``)
          - ``feats``: ``(B*K, 64, d_model)``
          - ``codes``: ``(B, K, 64, 4)``
        """
        if x_seq.dim() != 5:
            raise ValueError(f"Expected x_seq (B, K, C, F, T), got {tuple(x_seq.shape)}")
        b, k, c, f_bins, t_f = x_seq.shape
        out = self.forward(x_seq.reshape(b * k, c, f_bins, t_f))
        recon_f = out["recon"].reshape(b, k, c, f_bins, t_f)
        recon_cat = recon_f.permute(0, 2, 3, 1, 4).reshape(b, c, f_bins, k * t_f)
        codes_seq = out["codes"].reshape(b, k, -1, out["codes"].shape[-1])
        return {
            "recon_frames": recon_f,
            "recon_cat": recon_cat,
            "feats": out["feats"],
            "codes": codes_seq,
        }

    def generator_losses_multiframe(
        self,
        x_seq: torch.Tensor,
        disc: nn.Module,
        cfg: SpectroCodecConfig,
        *,
        step: int = 0,
        frame_mask_seq: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute 5-frame (25 ms, ``(B, 3, 256, 100)``) multi-scale GAN + MS-SSIM + recon + entropy loss."""
        b, k, c, f_bins, t_f = x_seq.shape
        out = self.forward_multiframe(x_seq)
        recon_cat = out["recon_cat"]                                     # (B, 3, 256, K*20)
        target_cat = x_seq.permute(0, 2, 3, 1, 4).reshape(b, c, f_bins, k * t_f)
        feats_flat = out["feats"]                                        # (B*K, 64, d_model)

        mask_cat: torch.Tensor | None = None
        if frame_mask_seq is not None:
            mask_cat = frame_mask_seq.permute(0, 2, 1, 3).reshape(b, c, k * t_f)

        win = self._valid_windows(mask_cat, recon_cat.shape)
        r_sel = recon_cat if win is None else recon_cat[win]
        x_sel = target_cat if win is None else target_cat[win]

        fake_scores, fake_feats = disc(r_sel, return_features=True)
        adversarial = -_mean_over_maps(_as_score_list(fake_scores))

        pixel = self._masked_pixel_mae(recon_cat, target_cat, mask_cat)
        multiscale = (
            multiscale_recon_loss(
                r_sel,
                x_sel,
                scales=tuple(getattr(cfg, "multiscale_recon_scales", (1, 2, 4))),
            )
            if float(cfg.multiscale_recon_weight) > 0.0
            else recon_cat.new_zeros(())
        )
        ms_ssim_t = (
            ms_ssim_loss(
                r_sel,
                x_sel,
                win=int(getattr(cfg, "ms_ssim_win", 7)),
                scales=tuple(getattr(cfg, "ms_ssim_scales", (1, 2, 4))),
            )
            if float(getattr(cfg, "ms_ssim_weight", 0.0)) > 0.0
            else recon_cat.new_zeros(())
        )
        with torch.no_grad():
            _, real_feats = disc(x_sel, return_features=True)
        fm = feature_matching_loss(real_feats, fake_feats)

        # Entropy over valid windows (flattened across K frames)
        if win is not None:
            f_valid = feats_flat.reshape(b, k, -1, feats_flat.shape[-1])[win].reshape(
                -1, feats_flat.shape[-2], feats_flat.shape[-1]
            )
        else:
            f_valid = feats_flat
        entropy = self.quantizer.entropy_loss(f_valid, step=step)

        recon_ref = (
            float(cfg.pixel_anchor_weight) * pixel
            + float(cfg.fm_weight) * fm
            + float(cfg.multiscale_recon_weight) * multiscale
            + float(getattr(cfg, "ms_ssim_weight", 0.0)) * ms_ssim_t
        )
        non_adv = recon_ref + float(cfg.entropy_weight) * entropy

        if cfg.adaptive_adv_weight and float(cfg.adversarial_weight) > 0.0:
            last_w = self.decoder.last_layer
            g_ref = torch.autograd.grad(recon_ref, last_w, retain_graph=True, allow_unused=True)[0]
            g_adv = torch.autograd.grad(adversarial, last_w, retain_graph=True, allow_unused=True)[0]
            if g_ref is not None and g_adv is not None:
                lam = (g_ref.norm() / (g_adv.norm() + 1e-4)).clamp(
                    0.0, float(cfg.adaptive_adv_clamp)
                ).detach()
            else:
                lam = recon_cat.new_ones(())
            adv_coeff = (
                recon_cat.new_zeros(())
                if int(step) < int(cfg.adv_warmup_steps)
                else float(cfg.adversarial_weight) * lam
            )
            total = non_adv + adv_coeff * adversarial
            adaptive_weight = float(lam)
        else:
            adv_coeff_f = 0.0 if int(step) < int(cfg.adv_warmup_steps) else float(cfg.adversarial_weight)
            total = non_adv + adv_coeff_f * adversarial
            adaptive_weight = 1.0

        return {
            "total": total,
            "adversarial": adversarial,
            "pixel": pixel,
            "multiscale": multiscale,
            "ms_ssim": ms_ssim_t,
            "feature_matching": fm,
            "entropy": entropy,
            "adaptive_weight": torch.tensor(adaptive_weight, device=recon_cat.device),
            "recon_cat": recon_cat,
            "target_cat": target_cat,
            "valid_win": win if win is not None else torch.ones(b, dtype=torch.bool, device=recon_cat.device),
            "codes": out["codes"],
        }


class FastTS5msCodec(FastTSCodec):
    """Per-5ms-frame Arm-B ``FastTSCodec`` (10 tok/f) with 5-frame (25 ms) SSIM + PatchGAN + per-shot channel mask."""

    def forward_multiframe(
        self,
        x_seq: torch.Tensor,
        channel_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Encode & decode ``K`` consecutive 5 ms frames independently and concatenate along time.

        ``x_seq`` has shape ``(B, K, C, 250)`` -> ``recon_cat`` has shape ``(B, C, K*250)``.
        """
        if x_seq.dim() != 4:
            raise ValueError(f"Expected x_seq (B, K, C, W), got {tuple(x_seq.shape)}")
        b, k, c, w = x_seq.shape
        x_in = x_seq
        if channel_mask is not None:
            cm = channel_mask.to(device=x_seq.device, dtype=x_seq.dtype)
            if cm.dim() == 1:
                cm = cm.unsqueeze(0).expand(b, -1)
            x_in = x_seq * cm[:, None, :, None]
        out = self.forward(x_in.reshape(b * k, c, w))
        recon_f = out["recon"].reshape(b, k, c, w)
        if channel_mask is not None:
            cm = channel_mask.to(device=x_seq.device, dtype=recon_f.dtype)
            if cm.dim() == 1:
                cm = cm.unsqueeze(0).expand(b, -1)
            recon_f = recon_f * cm[:, None, :, None]
        recon_cat = recon_f.permute(0, 2, 1, 3).reshape(b, c, k * w)
        target_cat = x_in.permute(0, 2, 1, 3).reshape(b, c, k * w)
        codes_seq = out["codes"].reshape(b, k, -1, out["codes"].shape[-1])
        return {
            "recon_frames": recon_f,
            "recon_cat": recon_cat,
            "target_cat": target_cat,
            "feats": out["feats"],
            "codes": codes_seq,
        }

    @staticmethod
    def _masked_recon_loss(
        recon: torch.Tensor,
        target: torch.Tensor,
        cfg: FastTSCodecConfig,
        channel_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        b, c, _ = target.shape
        var = target.var(dim=-1, unbiased=False)  # (B, C)
        live = var > _FASTTS_LIVE_VAR_EPS
        if channel_mask is not None:
            cm = channel_mask.to(device=target.device) > 0.5
            if cm.dim() == 1:
                cm = cm.unsqueeze(0).expand(b, -1)
            live = live & cm
        if not bool(live.any()):
            return recon.new_zeros(())
        if str(getattr(cfg, "recon_loss", "nrmse")) == "mse":
            mse = ((recon - target) ** 2).mean(dim=-1)
            return mse[live].mean()
        # Hybrid: lock down BOTH global amplitude/level (raw MSE) AND intra-window burst shape (per-window NRMSE)
        mse = ((recon - target) ** 2).mean(dim=-1)
        sd = torch.sqrt(var.clamp_min(_FASTTS_LIVE_VAR_EPS))
        nrmse = torch.sqrt(mse + 1e-12) / sd
        return 1.5 * mse[live].mean() + 0.5 * nrmse[live].mean()

    @staticmethod
    def _masked_ssim_loss_1d(
        recon: torch.Tensor,
        target: torch.Tensor,
        cfg: FastTSCodecConfig,
        channel_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        win = int(getattr(cfg, "ssim_win", fastts_data_v3.FASTTS_SSIM_WIN_50KHZ))
        b, c, w = target.shape
        if w <= win:
            return recon.new_zeros(())
        var = target.var(dim=-1, unbiased=False)
        live = var > _FASTTS_LIVE_VAR_EPS
        if channel_mask is not None:
            cm = channel_mask.to(device=target.device) > 0.5
            if cm.dim() == 1:
                cm = cm.unsqueeze(0).expand(b, -1)
            live = live & cm
        live_flat = live.reshape(b * c)
        if not bool(live_flat.any()):
            return recon.new_zeros(())

        r = recon.reshape(b * c, 1, w)[live_flat]
        t = target.reshape(b * c, 1, w)[live_flat]
        L = t.squeeze(1).std(dim=-1, keepdim=True).clamp_min(1e-12).unsqueeze(-1)
        c2 = (0.03 * L) ** 2
        mu_r = F.avg_pool1d(r, kernel_size=win, stride=1)
        mu_t = F.avg_pool1d(t, kernel_size=win, stride=1)
        var_r = (F.avg_pool1d(r * r, kernel_size=win, stride=1) - mu_r * mu_r).clamp_min(0.0)
        var_t = (F.avg_pool1d(t * t, kernel_size=win, stride=1) - mu_t * mu_t).clamp_min(0.0)
        cov = F.avg_pool1d(r * t, kernel_size=win, stride=1) - mu_r * mu_t
        sd_r = torch.sqrt(var_r + 1e-24)
        sd_t = torch.sqrt(var_t + 1e-24)
        contrast = (2.0 * sd_r * sd_t + c2) / (var_r + var_t + c2)
        structure = (cov + 0.5 * c2) / (sd_r * sd_t + 0.5 * c2)
        return 1.0 - (contrast * structure).mean()

    def generator_losses_multiframe(
        self,
        x_seq: torch.Tensor,
        disc: nn.Module,
        cfg: FastTSCodecConfig,
        *,
        step: int = 0,
        channel_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute 5-frame (25 ms, ``(B, C, 1250)``) 1D SSIM (win=85) + Env1DPatchGAN + recon + entropy loss."""
        out = self.forward_multiframe(x_seq, channel_mask=channel_mask)
        recon_cat = out["recon_cat"]
        target_cat = out["target_cat"]
        feats_flat = out["feats"]
        zero = recon_cat.new_zeros(())

        pixel = self._masked_recon_loss(recon_cat, target_cat, cfg, channel_mask)
        ssim = (
            self._masked_ssim_loss_1d(recon_cat, target_cat, cfg, channel_mask)
            if float(getattr(cfg, "ssim_weight", 0.0)) > 0.0
            else zero
        )

        want_adv = float(cfg.adversarial_weight) > 0.0
        want_fm = float(cfg.fm_weight) > 0.0
        if want_adv or want_fm:
            fake_scores, fake_feats = disc(recon_cat, return_features=True)
            adversarial = -_mean_over_maps(_as_score_list(fake_scores))
            if want_fm:
                with torch.no_grad():
                    _, real_feats = disc(target_cat, return_features=True)
                fm = feature_matching_loss(real_feats, fake_feats)
            else:
                fm = zero
        else:
            adversarial = zero
            fm = zero

        entropy = self.quantizer.entropy_loss(feats_flat)
        recon_ref = (
            float(cfg.pixel_anchor_weight) * pixel
            + float(getattr(cfg, "ssim_weight", 0.0)) * ssim
            + float(cfg.fm_weight) * fm
        )
        non_adv = recon_ref + float(cfg.entropy_weight) * entropy

        if not want_adv:
            total = non_adv
            adaptive_weight = 0.0
        elif cfg.adaptive_adv_weight:
            last_w = self.decoder.last_layer
            g_ref = torch.autograd.grad(recon_ref, last_w, retain_graph=True, allow_unused=True)[0]
            g_adv = torch.autograd.grad(adversarial, last_w, retain_graph=True, allow_unused=True)[0]
            if g_ref is not None and g_adv is not None:
                lam = (g_ref.norm() / (g_adv.norm() + 1e-4)).clamp(
                    0.0, float(cfg.adaptive_adv_clamp)
                ).detach()
            else:
                lam = recon_cat.new_ones(())
            adv_coeff = (
                zero if int(step) < int(cfg.adv_warmup_steps) else float(cfg.adversarial_weight) * lam
            )
            total = non_adv + adv_coeff * adversarial
            adaptive_weight = float(lam)
        else:
            adv_coeff_f = 0.0 if int(step) < int(cfg.adv_warmup_steps) else float(cfg.adversarial_weight)
            total = non_adv + adv_coeff_f * adversarial
            adaptive_weight = 1.0

        return {
            "total": total,
            "adversarial": adversarial,
            "pixel": pixel,
            "ssim": ssim,
            "feature_matching": fm,
            "entropy": entropy,
            "adaptive_weight": torch.tensor(adaptive_weight, device=recon_cat.device),
            "recon_cat": recon_cat,
            "target_cat": target_cat,
            "codes": out["codes"],
        }


# ---------------------------------------------------------------------------
# 3. 5-Frame (25 ms) Sequence Datasets & Parallel Pool Extraction
# ---------------------------------------------------------------------------


class Mirnov5msSeqDataset(Dataset):
    """5-frame (25 ms) Mirnov spectrogram sequence dataset ``(N, 5, 3, 256, 20)`` + masks ``(N, 5, 3, 20)``."""

    def __init__(self, specs_seq: torch.Tensor, masks_seq: torch.Tensor) -> None:
        if specs_seq.dim() != 5 or specs_seq.shape[1:] != (5, 3, 256, 20):
            raise ValueError(f"Expected specs_seq (N, 5, 3, 256, 20), got {tuple(specs_seq.shape)}")
        if masks_seq.shape != (specs_seq.shape[0], 5, 3, 20):
            raise ValueError(f"Expected masks_seq (N, 5, 3, 20), got {tuple(masks_seq.shape)}")
        self.specs_seq = specs_seq
        self.masks_seq = masks_seq

    def __len__(self) -> int:
        return int(self.specs_seq.shape[0])

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.specs_seq[idx], self.masks_seq[idx]


class FastTS5msSeqDataset(Dataset):
    """5-frame (25 ms) FastTS sequence dataset ``(N, 5, C, 250)`` + per-window ``channel_mask (N, C)``."""

    def __init__(self, raw_seq: torch.Tensor, channel_masks: torch.Tensor) -> None:
        if raw_seq.dim() != 4 or raw_seq.shape[1] != 5 or raw_seq.shape[3] != 250:
            raise ValueError(f"Expected raw_seq (N, 5, C, 250), got {tuple(raw_seq.shape)}")
        if channel_masks.shape != (raw_seq.shape[0], raw_seq.shape[2]):
            raise ValueError(
                f"Expected channel_masks {(raw_seq.shape[0], raw_seq.shape[2])}, got {tuple(channel_masks.shape)}"
            )
        self.raw_seq = raw_seq
        self.channel_masks = channel_masks

    def __len__(self) -> int:
        return int(self.raw_seq.shape[0])

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.raw_seq[idx], self.channel_masks[idx]


def _shot_span_5ms(
    shot_id: int, cache_v1_dir: Path, ip_stats: transform.ChannelStats | None
) -> tuple[float, int] | None:
    if ip_stats is None:
        return None
    h5_path = cache_v1_dir / "shots" / f"{int(shot_id)}.h5"
    if not h5_path.is_file():
        return None
    try:
        sd = cache.read_shot(h5_path, [timebase.PLASMA_IP_SIGNAL])
        grid, _ = timebase.shot_window_span(sd, ip_stats)
    except Exception:
        return None
    if grid is None:
        return None
    return float(grid["window_t0"]), int(grid["n_live_frames"])


def _extract_mirnov_5f_worker(
    task: tuple[Any, ...],
) -> tuple[int, list[tuple[np.ndarray, np.ndarray, np.ndarray, list[bool]]]]:
    (
        shot_id,
        modality,
        zarr_root_str,
        cache_v1_str,
        ip_stats,
        probe_ok,
        seqs_per_shot,
        seed,
        norm_stats,
        fill_unhealthy,
    ) = task
    loaded = mirnov_data_v3.load_raw_mirnov_zarr(shot_id, modality, zarr_root=zarr_root_str)
    if loaded is None:
        return int(shot_id), []
    raw, t_mir = loaded
    pr = _shot_span_5ms(int(shot_id), Path(cache_v1_str), ip_stats)
    if pr is not None:
        w_t0, n_live = pr
    else:
        w_t0, n_live = mirnov_data_v3._plasma_window_for_shot_5ms(int(shot_id), t_mir, None)

    n_starts = n_live - SEQ_FRAMES_25MS + 1
    if n_starts <= 0:
        return int(shot_id), []

    rng = np.random.default_rng(int(seed) + int(shot_id) * 19)
    n_req = int(seqs_per_shot)
    if n_starts <= n_req:
        starts = list(range(0, n_starts, max(1, SEQ_FRAMES_25MS // 2)))
    else:
        starts = sorted(int(f) for f in rng.choice(n_starts, size=n_req, replace=False))

    p_ok = [bool(b) for b in probe_ok]
    out: list[tuple[np.ndarray, np.ndarray, np.ndarray, list[bool]]] = []
    for f0 in starts:
        seg, nm = mirnov_data_v3.slice_mirnov_frame_5ms(
            raw, t_mir, w_t0 + f0 * timebase.DT_FRAME_S, n_frames=SEQ_FRAMES_25MS
        )
        seg_f, nm_f, true_nm = mirnov_data_v3.prepare_mirnov_raw_frame(
            seg,
            nm,
            p_ok,
            shot_id=int(shot_id),
            modality=modality,
            norm_stats=norm_stats,
            fill_unhealthy_with_ok=bool(fill_unhealthy),
        )
        if not np.any(true_nm < 0.5):
            continue
        out.append(
            (seg_f.astype(np.float32), nm_f.astype(np.float32), true_nm.astype(np.float32), p_ok)
        )
    return int(shot_id), out


def extract_mirnov_5f_pool_v3(
    shots: Sequence[int],
    modality: str,
    cfg: SpectroCodecConfig,
    *,
    tokeye_audit: Mapping[int, Mapping[str, Any]] | None = None,
    norm_stats: Mapping[str, Any] | None = None,
    cc_max_pickup_frac: float = mirnov_data_v3.MIRNOV_CC_MAX_PICKUP_FRAC_V3,
    fill_unhealthy_with_ok: bool | None = None,
    eval_true_probe_mask: bool = False,
    zarr_root: Path | str = mirnov_data_v3.DEFAULT_ZARR_ROOT,
    cache_v1_dir: Path | str = timebase.CACHE_V1_DEFAULT,
    seqs_per_shot: int = 8,
    max_shots: int = 0,
    max_seqs: int = 40_000,
    workers: int = 32,
    seed: int = 0,
    stft_device: str | torch.device = "cpu",
) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    """Extract 5-frame (25 ms) causal STFT pools ``(N, 5, 3, 256, 20)`` + masks ``(N, 5, 3, 20)``."""
    cache_dir = Path(cache_v1_dir)
    stats_path = cache_dir / "stats.npz"
    ip_stats = (
        transform.load_stats(stats_path)[timebase.PLASMA_IP_SIGNAL]
        if stats_path.is_file()
        else None
    )
    fill_flag = (
        (modality == "mirnov_cc") if fill_unhealthy_with_ok is None else bool(fill_unhealthy_with_ok)
    )

    worker_norm: dict[str, Any] | None = None
    if norm_stats is not None:
        st_mod = (
            norm_stats[modality]
            if modality in norm_stats and isinstance(norm_stats[modality], Mapping)
            else norm_stats
        )
        if isinstance(st_mod, Mapping) and (
            "campaign_gain" in st_mod or "campaign_gain_shot_lt" in st_mod
        ):
            worker_norm = {
                k: st_mod[k] for k in ("campaign_gain", "campaign_gain_shot_lt") if k in st_mod
            }

    has_audit = tokeye_audit is not None and len(tokeye_audit) > 0
    filtered: list[tuple[int, list[bool], int]] = []
    for s in sorted(int(x) for x in shots):
        info = tokeye_audit.get(s) if tokeye_audit is not None else None
        if has_audit and modality == "mirnov_cc" and info is None:
            continue
        keep, p_ok = mirnov_data_v3.select_clean_probe_mask(
            modality, info, cc_max_pickup_frac=cc_max_pickup_frac
        )
        if not keep:
            continue
        m_frac = float(info.get("mode_frac", 0.0)) if info is not None else 0.0
        n_ok = sum(int(bool(b)) for b in p_ok)
        if modality == "mirnov_cc":
            n_w = int(seqs_per_shot) * (2 if n_ok == 3 else 1) * (2 if m_frac >= 0.15 else 1)
        else:
            n_w = int(round(seqs_per_shot * (1.5 if m_frac >= 0.15 else 1.0)))
        filtered.append((s, p_ok, max(1, n_w)))

    if max_shots > 0 and len(filtered) > max_shots:
        rng_s = np.random.default_rng(seed + 53)
        idx = sorted(int(i) for i in rng_s.choice(len(filtered), size=max_shots, replace=False))
        filtered = [filtered[i] for i in idx]

    tasks_list = [
        (
            s,
            modality,
            str(zarr_root),
            str(cache_dir),
            ip_stats,
            p_ok,
            n_w,
            seed,
            worker_norm,
            fill_flag,
        )
        for s, p_ok, n_w in filtered
    ]

    raw_segs: list[np.ndarray] = []
    raw_nans: list[np.ndarray] = []
    raw_true_nans: list[np.ndarray] = []
    raw_p_ok: list[list[bool]] = []
    shots_used: list[int] = []
    if workers > 1 and len(tasks_list) > 8:
        with ProcessPoolExecutor(
            max_workers=int(workers), mp_context=mp.get_context("fork")
        ) as ex:
            for sid, wins in ex.map(_extract_mirnov_5f_worker, tasks_list, chunksize=8):
                if wins:
                    shots_used.append(sid)
                    for seg, nm, tnm, p_ok in wins:
                        raw_segs.append(seg)
                        raw_nans.append(nm)
                        raw_true_nans.append(tnm)
                        raw_p_ok.append(p_ok)
    else:
        for t in tasks_list:
            sid, wins = _extract_mirnov_5f_worker(t)
            if wins:
                shots_used.append(sid)
                for seg, nm, tnm, p_ok in wins:
                    raw_segs.append(seg)
                    raw_nans.append(nm)
                    raw_true_nans.append(tnm)
                    raw_p_ok.append(p_ok)

    if not raw_segs:
        raise RuntimeError(f"extract_mirnov_5f_pool_v3({modality}): extracted 0 sequences")

    if max_seqs > 0 and len(raw_segs) > max_seqs:
        rng = np.random.default_rng(seed + 101)
        sel = sorted(int(i) for i in rng.choice(len(raw_segs), size=max_seqs, replace=False))
        raw_segs = [raw_segs[i] for i in sel]
        raw_nans = [raw_nans[i] for i in sel]
        raw_true_nans = [raw_true_nans[i] for i in sel]
        raw_p_ok = [raw_p_ok[i] for i in sel]

    dev_stft = torch.device(stft_device)
    specs_chunks: list[torch.Tensor] = []
    masks_chunks: list[torch.Tensor] = []
    use_true = bool(eval_true_probe_mask) or (not fill_flag)
    bs = 256
    for lo in range(0, len(raw_segs), bs):
        hi = min(len(raw_segs), lo + bs)
        seg_b = torch.from_numpy(np.stack(raw_segs[lo:hi], axis=0))
        nan_b = torch.from_numpy(
            np.stack((raw_true_nans if use_true else raw_nans)[lo:hi], axis=0)
        )
        with torch.no_grad():
            sp_cat = mirnov_data_v3.causal_log_power_stft_5ms(
                seg_b.to(dev_stft), cfg, n_frames=SEQ_FRAMES_25MS
            ).cpu()  # (B, 3, 256, 100)
            fm_cat = mirnov_data_v3.causal_spectro_frame_mask_5ms(
                seg_b, nan_b, cfg, n_frames=SEQ_FRAMES_25MS
            )        # (B, 3, 100)
        for j, p_ok in enumerate(raw_p_ok[lo:hi]):
            for ch in range(3):
                if use_true and (not p_ok[ch] or float(seg_b[j, ch].abs().max()) == 0.0):
                    fm_cat[j, ch, :] = 0.0
                    if not fill_flag:
                        sp_cat[j, ch, :, :] = 0.0
                elif not use_true and float(seg_b[j, ch].abs().max()) == 0.0:
                    sp_cat[j, ch, :, :] = 0.0
                    fm_cat[j, ch, :] = 0.0
        keep_row = (fm_cat.mean(dim=(1, 2)) >= 0.80) & torch.isfinite(sp_cat).all(dim=(1, 2, 3))
        if bool(keep_row.any()):
            sp_k = sp_cat[keep_row].reshape(-1, 3, 256, SEQ_FRAMES_25MS, 20).permute(0, 3, 1, 2, 4)
            fm_k = fm_cat[keep_row].reshape(-1, 3, SEQ_FRAMES_25MS, 20).permute(0, 2, 1, 3)
            specs_chunks.append(sp_k.contiguous().to(torch.float32))
            masks_chunks.append(fm_k.contiguous().to(torch.float32))

    if not specs_chunks:
        raise RuntimeError(f"extract_mirnov_5f_pool_v3({modality}): 0 finite STFT sequences")
    return torch.cat(specs_chunks, dim=0), torch.cat(masks_chunks, dim=0), sorted(set(shots_used))


def _extract_fastts_5f_worker(
    task: tuple[Any, ...],
) -> tuple[int, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    shot_id, modality, cache_v1_str, ip_stats, seqs_per_shot, seed, perm_dead = task
    cache_dir = Path(cache_v1_str)
    loaded = fastts_data_v3.load_fastts_shot(
        shot_id, modality, cache_v1_root=cache_dir, physical=False
    )
    if loaded is None:
        return int(shot_id), None, None, None
    vals, sig_t0, sig_dt = loaded
    pr = _shot_span_5ms(int(shot_id), cache_dir, ip_stats)
    if pr is None:
        return int(shot_id), None, None, None
    w_t0, n_live = pr
    if n_live < SEQ_FRAMES_25MS:
        return int(shot_id), None, None, None

    frames, vmask = fastts_data_v3.extract_fastts_frames_5ms(
        vals, sig_t0, sig_dt, w_t0, n_live
    )
    ch_live = fastts_data_v3.compute_shot_channel_liveness(
        frames, vmask, modality, permanent_dead=perm_dead
    )
    if not bool(ch_live.any()):
        return int(shot_id), None, None, None

    frames = fastts_data_v3.apply_dynamic_channel_mask(frames, ch_live)  # type: ignore[assignment]
    live_idx = np.flatnonzero(ch_live)

    valid_starts: list[int] = []
    act_scores: list[float] = []
    for f0 in range(0, n_live - SEQ_FRAMES_25MS + 1, SEQ_FRAMES_25MS):
        sl = slice(f0, f0 + SEQ_FRAMES_25MS)
        if not bool(vmask[sl][:, live_idx, :].all()):
            continue
        seg_cat = frames[sl][:, live_idx, :].transpose(1, 0, 2).reshape(live_idx.size, -1)
        stds = seg_cat.std(axis=-1)
        if float(stds.max()) <= 1e-4:
            continue
        prom = float(
            (np.percentile(seg_cat, 99.5, axis=-1) - np.median(seg_cat, axis=-1)).max()
        )
        valid_starts.append(f0)
        act_scores.append(float(stds.mean()) + prom)

    if not valid_starts:
        return int(shot_id), None, None, None

    scores_arr = np.asarray(act_scores, dtype=np.float32)
    if seqs_per_shot > 0 and len(valid_starts) > seqs_per_shot:
        rng = np.random.default_rng(int(seed) + int(shot_id) * 31)
        n_top = min(len(valid_starts), max(1, (2 * seqs_per_shot) // 3))
        top_pos = np.argsort(scores_arr)[-n_top:].tolist()
        rem_pos = [i for i in range(len(valid_starts)) if i not in set(top_pos)]
        n_rand = min(len(rem_pos), seqs_per_shot - len(top_pos))
        rand_pos = list(rng.choice(rem_pos, size=n_rand, replace=False)) if n_rand > 0 else []
        sel_pos = sorted(set(top_pos + rand_pos))
    else:
        sel_pos = list(range(len(valid_starts)))

    seqs = np.stack(
        [frames[valid_starts[p] : valid_starts[p] + SEQ_FRAMES_25MS] for p in sel_pos], axis=0
    )  # (M, 5, C, 250)
    masks = np.broadcast_to(ch_live.astype(np.float32)[None, :], (len(sel_pos), ch_live.size)).copy()
    return int(shot_id), seqs.astype(np.float32), masks, scores_arr[sel_pos]


def extract_fastts_5f_pool_v3(
    shots: Sequence[int],
    modality: str,
    *,
    cache_v1_dir: Path | str = timebase.CACHE_V1_DEFAULT,
    sxr_liveness_path: Path | str = fastts_data_v3.DEFAULT_SXR_LIVENESS_PATH,
    seqs_per_shot: int = 8,
    max_shots: int = 0,
    max_seqs: int = 35_000,
    workers: int = 32,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    """Extract 5-frame (25 ms) FastTS pools ``(N, 5, C, 250)`` + dynamic per-shot ``channel_mask (N, C)``."""
    cache_dir = Path(cache_v1_dir)
    stats_path = cache_dir / "stats.npz"
    ip_stats = (
        transform.load_stats(stats_path)[timebase.PLASMA_IP_SIGNAL]
        if stats_path.is_file()
        else None
    )
    perm_dead = fastts_data_v3.permanently_dead_channels_from_audit(modality, sxr_liveness_path)
    shots_sorted = sorted(int(s) for s in shots)
    if max_shots > 0 and len(shots_sorted) > max_shots:
        rng_s = np.random.default_rng(seed + 53)
        idx = sorted(int(i) for i in rng_s.choice(len(shots_sorted), size=max_shots, replace=False))
        shots_sorted = [shots_sorted[i] for i in idx]

    tasks_list = [
        (s, modality, str(cache_dir), ip_stats, int(seqs_per_shot), int(seed), perm_dead)
        for s in shots_sorted
    ]
    seq_chunks: list[np.ndarray] = []
    mask_chunks: list[np.ndarray] = []
    score_chunks: list[np.ndarray] = []
    shots_used: list[int] = []
    if workers > 1 and len(tasks_list) > 8:
        with ProcessPoolExecutor(
            max_workers=int(workers), mp_context=mp.get_context("fork")
        ) as ex:
            for sid, arr, cm, sc in ex.map(_extract_fastts_5f_worker, tasks_list, chunksize=32):
                if arr is not None and arr.shape[0] > 0:
                    seq_chunks.append(arr)
                    mask_chunks.append(cm)
                    score_chunks.append(sc)
                    shots_used.append(sid)
    else:
        for t in tasks_list:
            sid, arr, cm, sc = _extract_fastts_5f_worker(t)
            if arr is not None and arr.shape[0] > 0:
                seq_chunks.append(arr)
                mask_chunks.append(cm)
                score_chunks.append(sc)
                shots_used.append(sid)

    if not seq_chunks:
        raise RuntimeError(f"extract_fastts_5f_pool_v3({modality}): extracted 0 valid sequences")

    all_seqs = np.concatenate(seq_chunks, axis=0)
    all_masks = np.concatenate(mask_chunks, axis=0)
    all_scores = np.concatenate(score_chunks, axis=0)
    if max_seqs > 0 and all_seqs.shape[0] > max_seqs:
        rng = np.random.default_rng(seed + 202)
        n_keep_top = min(max_seqs, int(round(0.6 * max_seqs)))
        order_desc = np.argsort(all_scores, kind="mergesort")[::-1]
        top_sel = order_desc[:n_keep_top]
        rem_pool = order_desc[n_keep_top:]
        n_rand = max_seqs - n_keep_top
        rand_sel = (
            rng.choice(rem_pool, size=n_rand, replace=False)
            if n_rand > 0 and rem_pool.size > 0
            else np.empty(0, dtype=np.int64)
        )
        sel = np.sort(np.concatenate([top_sel, rand_sel]))
        all_seqs = all_seqs[sel]
        all_masks = all_masks[sel]
    return torch.from_numpy(all_seqs), torch.from_numpy(all_masks), sorted(shots_used)


# ---------------------------------------------------------------------------
# 4. Training & Evaluation Loops for 5 ms Codecs
# ---------------------------------------------------------------------------


def _save_v3_codec_checkpoint(
    out_path: Path,
    name: str,
    codec: nn.Module,
    disc: nn.Module,
    cfg: Any,
    step: int,
    score: float,
    metrics: Mapping[str, Any],
) -> Path:
    payload = {
        "codec": codec.state_dict(),
        "disc": disc.state_dict(),
        "step": int(step),
        "score": float(score) if math.isfinite(score) else 0.0,
        "gate": spectral_metrics.sanitize_json(dict(metrics)),
        "cfg": cfg,
        "schema_version": "mast_v3_5ms_codec_v1",
    }
    dst = out_path / name
    torch.save(payload, dst)
    return dst


@torch.no_grad()
def evaluate_mirnov_codec_5ms(
    codec: Mirnov5msSpectroCodec,
    cfg: SpectroCodecConfig,
    val_specs_seq: torch.Tensor,
    val_masks_seq: torch.Tensor,
    *,
    modality: str,
    train_specs_ref_25ms: np.ndarray | None = None,
    train_masks_ref_25ms: np.ndarray | None = None,
    tokeye_model: Any | None = None,
    device: torch.device | str = "cpu",
    batch_size: int = 16,
) -> dict[str, Any]:
    """Evaluate 5 ms ``Mirnov5msSpectroCodec`` on 5-frame (25 ms) concatenated val sequences."""
    dev = torch.device(device)
    codec.eval().to(dev)
    recons_25: list[np.ndarray] = []
    truths_25: list[np.ndarray] = []
    masks_25: list[np.ndarray] = []
    codes_all: list[torch.Tensor] = []

    n = int(val_specs_seq.shape[0])
    for lo in range(0, n, max(1, int(batch_size))):
        xb = val_specs_seq[lo : lo + max(1, int(batch_size))].to(dev)
        mb = val_masks_seq[lo : lo + max(1, int(batch_size))]
        out = codec.forward_multiframe(xb)
        b, k, c, f_b, t_f = xb.shape
        t_cat = xb.permute(0, 2, 3, 1, 4).reshape(b, c, f_b, k * t_f).cpu().numpy()
        m_cat = mb.permute(0, 2, 1, 3).reshape(b, c, k * t_f).numpy()
        recons_25.append(out["recon_cat"].cpu().numpy())
        truths_25.append(t_cat)
        masks_25.append(m_cat)
        codes_all.append(out["codes"].cpu())

    recons = np.concatenate(recons_25, axis=0)
    truths = np.concatenate(truths_25, axis=0)
    masks = np.concatenate(masks_25, axis=0)
    codes_cat = torch.cat(codes_all, dim=0)  # (N, 5, 64, 4)

    ut = ignite_gate.utilization(codes_cat, cfg=cfg)
    persist = float(ignite_gate.persistence(codes_cat[:, :-1], codes_cat[:, 1:]))
    diff = recons - truths
    m_4d = np.broadcast_to(masks[:, :, None, :] > 0.5, truths.shape)
    if bool(m_4d.any()):
        t_v = truths[m_4d]
        r_v = recons[m_4d]
        nrmse = float(np.sqrt(np.mean((r_v - t_v) ** 2)) / max(float(np.std(t_v)), 1e-8))
        corr2d = float(np.corrcoef(r_v, t_v)[0, 1]) if np.std(r_v) > 1e-12 else 0.0
        mae = float(np.mean(np.abs(r_v - t_v)))
    else:
        nrmse, corr2d, mae = float("nan"), 0.0, float("nan")

    # Time-collapsed envelope correlation
    t_env = truths.mean(axis=-1).ravel()
    r_env = recons.mean(axis=-1).ravel()
    env_corr = (
        float(np.corrcoef(r_env, t_env)[0, 1])
        if np.std(r_env) > 1e-12 and np.std(t_env) > 1e-12
        else 0.0
    )
    # 2D sharpness ratio (HF_syn / HF_obs > 0.125 Nyquist)
    sharp = float(
        spectral_metrics.sharpness_2d_ratio(truths, recons, mask_obs=masks, mask_syn=masks)
    ) if hasattr(spectral_metrics, "sharpness_2d_ratio") else float(
        np.std(recons) / max(float(np.std(truths)), 1e-8)
    )

    out_doc: dict[str, Any] = {
        "modality": modality,
        "n_eval_seqs_25ms": n,
        "n_distinct_codes": int(ut.get("n_distinct_codes", 0)),
        "codebook_size": int(ut.get("codebook_size", 1000)),
        "frac_codes_used": float(ut.get("frac_codes_used", 0.0)),
        "effective_codes": float(ut.get("effective_codes", 0.0)),
        "min_dim_entropy": float(ut.get("min_dim_entropy", 0.0)),
        "collapsed": bool(ut.get("collapsed", True)),
        "persistence": persist,
        "envelope_corr": env_corr,
        "spec_nrmse": nrmse,
        "spec_corr2d": corr2d,
        "spec_mae": mae,
        "sharpness_2d_ratio": sharp,
    }
    if train_specs_ref_25ms is not None:
        fd_res = spectral_metrics.compute_diag_fd_with_lower_bound(
            recons,
            truths,
            train_specs_ref_25ms,
            mask_pred=masks,
            mask_val=masks,
            mask_train=train_masks_ref_25ms,
        )
        out_doc.update(fd_res)

    if tokeye_model is not None:
        from ..v2 import tokeye25

        t_lp = mirnov_data_v3._destandardize_v3_log10(truths, cfg).astype(np.float32)
        r_lp = mirnov_data_v3._destandardize_v3_log10(recons, cfg).astype(np.float32)
        per_win: list[dict[str, float]] = []
        for i in range(t_lp.shape[0]):
            ok_ch = masks[i].mean(axis=-1) > 0.5
            if not ok_ch.any():
                continue
            agree = tokeye25.mode_agreement_25ms(
                tokeye_model, t_lp[i][ok_ch], r_lp[i][ok_ch], is_log10=True, has_dc=False, device=str(dev)
            )
            if math.isfinite(float(agree.get("f1", float("nan")))):
                per_win.append(agree)
        if per_win:
            for k_m in ("f1", "recall", "precision", "lit_ratio", "truth_peak_db", "other_peak_db"):
                vals = [float(d[k_m]) for d in per_win if math.isfinite(float(d.get(k_m, float("nan"))))]
                if vals:
                    out_doc[f"tokeye_{k_m}"] = float(np.mean(vals))
    return spectral_metrics.sanitize_json(out_doc)


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None:
        return float(default)
    try:
        out = float(val)
    except (TypeError, ValueError):
        return float(default)
    return out if math.isfinite(out) else float(default)


def _score_mirnov_5ms(metrics: Mapping[str, Any], *, hard_min_codes: int = 8) -> float:
    if int(metrics.get("n_distinct_codes", 0) or 0) < int(hard_min_codes):
        return float("-inf")
    ec = _safe_float(metrics.get("envelope_corr"), float("nan"))
    c2 = _safe_float(metrics.get("spec_corr2d"), 0.0)
    if not math.isfinite(ec) or ec < 0.2:
        return float("-inf")
    nrmse = _safe_float(metrics.get("spec_nrmse"), 2.0)
    util = _safe_float(metrics.get("frac_codes_used"), 0.0)
    tf1 = _safe_float(metrics.get("tokeye_f1"), 0.0)
    return (
        ec
        + 1.5 * c2
        + 0.5 * tf1
        - 0.75 * min(2.0, nrmse)
        + 0.5 * min(1.0, util * 2.0)
    )


def train_mirnov_spectro_v3(
    cfg: SpectroCodecConfig,
    train_dataset: Dataset,
    val_specs_seq: torch.Tensor,
    val_masks_seq: torch.Tensor,
    *,
    modality: str,
    out_dir: Path | str,
    steps: int = 18_000,
    batch_size: int = 32,
    eval_every: int = 1000,
    lr: float = 1e-3,
    disc_lr: float | None = None,
    seed: int = 0,
    device: str | torch.device = "cuda:0",
    log_fn: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Train 5 ms ``Mirnov5msSpectroCodec`` with 5-frame (25 ms) concatenated ``MultiScaleSpectroGAN``."""
    if steps < 1:
        raise ValueError("steps must be >= 1")
    dev = torch.device(device)
    torch.manual_seed(seed)
    np.random.seed(seed)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    codec = Mirnov5msSpectroCodec(cfg).to(dev)
    disc = MultiScaleSpectroGAN(cfg).to(dev)
    betas = (float(getattr(cfg, "adam_beta1", 0.9)), float(getattr(cfg, "adam_beta2", 0.999)))
    d_lr_eff = float(disc_lr) if disc_lr is not None else 0.4 * float(lr)
    opt_g = torch.optim.Adam(codec.parameters(), lr=lr, betas=betas)
    opt_d = torch.optim.Adam(disc.parameters(), lr=d_lr_eff, betas=betas)
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=max(1, int(steps)), eta_min=0.1 * float(lr))
    sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=max(1, int(steps)), eta_min=0.1 * d_lr_eff)

    direct_in_mem = isinstance(train_dataset, Mirnov5msSeqDataset) and dev.type == "cuda"
    if direct_in_mem:
        pool_x = train_dataset.specs_seq.to(dev)
        pool_m = train_dataset.masks_seq.to(dev)
        n_pool = int(pool_x.shape[0])
    else:
        loader = DataLoader(
            train_dataset,
            batch_size=min(batch_size, max(1, len(train_dataset))),
            shuffle=True,
            drop_last=len(train_dataset) >= batch_size,
        )
        it = iter(loader)

    best_score = float("-inf")
    best_step = 0
    best_metrics: dict[str, Any] = {}
    disc_every = max(1, int(getattr(cfg, "disc_update_every", 2)))
    t0 = time.time()

    for step in range(steps):
        codec.train()
        disc.train()
        if direct_in_mem:
            idx = torch.randint(0, n_pool, (batch_size,), device=dev)
            x_seq, m_seq = pool_x[idx], pool_m[idx]
        else:
            try:
                x_seq, m_seq = next(it)
            except StopIteration:
                it = iter(loader)
                x_seq, m_seq = next(it)
            x_seq = x_seq.to(dev, non_blocking=True)
            m_seq = m_seq.to(dev, non_blocking=True)

        # Generator step
        for p in disc.parameters():
            p.requires_grad_(False)
        opt_g.zero_grad(set_to_none=True)
        g_terms = codec.generator_losses_multiframe(
            x_seq, disc, cfg, step=step, frame_mask_seq=m_seq
        )
        g_loss = g_terms["total"]
        if torch.isfinite(g_loss):
            g_loss.backward()
            torch.nn.utils.clip_grad_norm_(codec.parameters(), 1.0)
            opt_g.step()

        # Discriminator step
        d_loss_val = 0.0
        for p in disc.parameters():
            p.requires_grad_(True)
        if step % disc_every == 0:
            opt_d.zero_grad(set_to_none=True)
            valid_win = g_terms["valid_win"]
            if bool(valid_win.any()):
                real_in = g_terms["target_cat"][valid_win].detach()
                fake_in = g_terms["recon_cat"][valid_win].detach()
                d_loss = _hinge_real(_as_score_list(disc(real_in))) + _hinge_fake(
                    _as_score_list(disc(fake_in))
                )
                if torch.isfinite(d_loss):
                    d_loss.backward()
                    torch.nn.utils.clip_grad_norm_(disc.parameters(), 1.0)
                    opt_d.step()
                    d_loss_val = float(d_loss.detach())
        sched_g.step()
        sched_d.step()

        if (step % eval_every == 0) or (step == steps - 1):
            ev_m = evaluate_mirnov_codec_5ms(
                codec, cfg, val_specs_seq, val_masks_seq, modality=modality, device=dev
            )
            ev_m["step"] = int(step)
            ev_m["g_total"] = float(g_loss.detach())
            ev_m["d_loss"] = float(d_loss_val)
            score = _score_mirnov_5ms(ev_m, hard_min_codes=int(getattr(cfg, "gate_hard_min_codes", 8)))
            ev_m["score"] = float(score) if math.isfinite(score) else None
            elapsed = time.time() - t0
            log_fn(
                f"[{modality}/5ms step={step:5d} {elapsed:5.1f}s] "
                f"ncode={ev_m['n_distinct_codes']}/{ev_m['codebook_size']} "
                f"env={ev_m['envelope_corr']:.3f} c2d={ev_m['spec_corr2d']:.3f} "
                f"nrmse={ev_m['spec_nrmse']:.3f} g={ev_m['g_total']:.3f} d={d_loss_val:.3f}"
            )
            if score > best_score or not best_metrics:
                if score > best_score:
                    best_score = float(score)
                    best_step = int(step)
                best_metrics = dict(ev_m)
                _save_v3_codec_checkpoint(
                    out_path, "codec_best.pt", codec, disc, cfg, step, best_score, ev_m
                )

    best_pt = out_path / "codec_best.pt"
    if best_pt.is_file():
        shutil.copy2(best_pt, out_path / "best.pt")
        shutil.copy2(best_pt, out_path / "codec_final.pt")
    else:
        _save_v3_codec_checkpoint(out_path, "best.pt", codec, disc, cfg, best_step, best_score, best_metrics)
        shutil.copy2(out_path / "best.pt", out_path / "codec_final.pt")

    best_metrics["steps"] = int(steps)
    best_metrics["best_step"] = int(best_step)
    (out_path / "gate.json").write_text(
        json.dumps(spectral_metrics.sanitize_json(best_metrics), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return best_metrics


@torch.no_grad()
def evaluate_fastts_codec_5ms(
    codec: FastTS5msCodec,
    cfg: FastTSCodecConfig,
    val_raw_seq: torch.Tensor,
    val_ch_masks: torch.Tensor,
    *,
    modality: str,
    device: torch.device | str = "cpu",
    batch_size: int = 32,
) -> dict[str, Any]:
    """Evaluate 5 ms ``FastTS5msCodec`` on 5-frame (25 ms, 1,250-sample) sequences with per-shot masks."""
    dev = torch.device(device)
    codec.eval().to(dev)
    recons_25: list[np.ndarray] = []
    truths_25: list[np.ndarray] = []
    cm_list: list[np.ndarray] = []
    codes_all: list[torch.Tensor] = []

    n = int(val_raw_seq.shape[0])
    for lo in range(0, n, max(1, int(batch_size))):
        xb = val_raw_seq[lo : lo + max(1, int(batch_size))].to(dev)
        cmb = val_ch_masks[lo : lo + max(1, int(batch_size))].to(dev)
        out = codec.forward_multiframe(xb, channel_mask=cmb)
        recons_25.append(out["recon_cat"].cpu().numpy())
        truths_25.append(out["target_cat"].cpu().numpy())
        cm_list.append(cmb.cpu().numpy())
        codes_all.append(out["codes"].cpu())

    recons = np.concatenate(recons_25, axis=0)   # (N, C, 1250)
    truths = np.concatenate(truths_25, axis=0)
    c_masks = np.concatenate(cm_list, axis=0) > 0.5
    codes_cat = torch.cat(codes_all, dim=0)      # (N, 5, 10, 4)

    ut = ignite_gate.utilization(codes_cat, cfg=cfg)
    persist = float(ignite_gate.persistence(codes_cat[:, :-1], codes_cat[:, 1:]))

    nrmse_vals: list[float] = []
    corr_vals: list[float] = []
    live_pairs_r: list[np.ndarray] = []
    live_pairs_t: list[np.ndarray] = []
    for i in range(recons.shape[0]):
        for ch in range(recons.shape[1]):
            if not c_masks[i, ch]:
                continue
            t_row = truths[i, ch]
            r_row = recons[i, ch]
            if not (np.isfinite(t_row).all() and np.isfinite(r_row).all()):
                continue
            t64 = t_row.astype(np.float64)
            r64 = r_row.astype(np.float64)
            sd = float(t64.std())
            if not math.isfinite(sd) or sd <= 1e-6:
                continue
            v_nrmse = float(np.sqrt(np.mean((r64 - t64) ** 2)) / sd)
            if math.isfinite(v_nrmse):
                nrmse_vals.append(v_nrmse)
            rsd = float(r64.std())
            if math.isfinite(rsd) and rsd > 1e-6:
                c_val = float(np.corrcoef(r64, t64)[0, 1])
                if math.isfinite(c_val):
                    corr_vals.append(c_val)
            live_pairs_r.append(r_row)
            live_pairs_t.append(t_row)

    imp_metrics: dict[str, Any] = {}
    if live_pairs_r:
        r_stack = np.stack(live_pairs_r, axis=0)[:, None, :]  # (M, 1, 1250)
        t_stack = np.stack(live_pairs_t, axis=0)[:, None, :]
        imp_metrics = impulse_metrics.evaluate_impulse_suite(r_stack, t_stack)

    m3 = np.broadcast_to(c_masks[:, :, None], truths.shape)
    if bool(m3.any()):
        t_all = truths[m3].astype(np.float64)
        r_all = recons[m3].astype(np.float64)
        fin_all = np.isfinite(t_all) & np.isfinite(r_all)
        t_all, r_all = t_all[fin_all], r_all[fin_all]
        g_sd = float(t_all.std()) if t_all.size > 0 else 0.0
        global_nrmse = float(np.sqrt(np.mean((r_all - t_all) ** 2)) / max(g_sd, 1e-8)) if t_all.size > 0 else float("nan")
        global_corr = float(np.corrcoef(r_all, t_all)[0, 1]) if t_all.size > 4 and float(r_all.std()) > 1e-8 and g_sd > 1e-8 else 0.0
        r_lvl = recons.mean(axis=-1)[c_masks].astype(np.float64)
        t_lvl = truths.mean(axis=-1)[c_masks].astype(np.float64)
        fin_lvl = np.isfinite(r_lvl) & np.isfinite(t_lvl)
        r_lvl, t_lvl = r_lvl[fin_lvl], t_lvl[fin_lvl]
        level_corr = float(np.corrcoef(r_lvl, t_lvl)[0, 1]) if r_lvl.size > 4 and float(r_lvl.std()) > 1e-8 and float(t_lvl.std()) > 1e-8 else 0.0
    else:
        global_nrmse, global_corr, level_corr = float("nan"), 0.0, 0.0

    return spectral_metrics.sanitize_json(
        {
            "modality": modality,
            "n_eval_seqs_25ms": n,
            "n_tok": int(cfg.n_tok),
            "n_distinct_codes": int(ut.get("n_distinct_codes", 0)),
            "codebook_size": int(ut.get("codebook_size", 1000)),
            "frac_codes_used": float(ut.get("frac_codes_used", 0.0)),
            "effective_codes": float(ut.get("effective_codes", 0.0)),
            "min_dim_entropy": float(ut.get("min_dim_entropy", 0.0)),
            "collapsed": bool(ut.get("collapsed", True)),
            "persistence": persist,
            "fastts_nrmse": float(np.mean(nrmse_vals)) if nrmse_vals else float("nan"),
            "global_nrmse": global_nrmse,
            "global_corr": global_corr,
            "level_corr": level_corr,
            "waveform_corr": float(np.mean(corr_vals)) if corr_vals else 0.0,
            "impulse_metrics": imp_metrics,
        }
    )


def _score_fastts_5ms(metrics: Mapping[str, Any], *, hard_min_codes: int = 8) -> float:
    if int(metrics.get("n_distinct_codes", 0) or 0) < int(hard_min_codes):
        return float("-inf")
    imp = metrics.get("impulse_metrics", {}) or {}
    nrmse = _safe_float(metrics.get("fastts_nrmse"), float("nan"))
    if not math.isfinite(nrmse):
        return float("-inf")
    g_nrmse = _safe_float(metrics.get("global_nrmse"), nrmse)
    tf1 = _safe_float(imp.get("burst_timing_f1"), 0.0)
    ssim_c = _safe_float(imp.get("fastts_ssim_contrast"), 0.0)
    util = _safe_float(metrics.get("frac_codes_used"), 0.0)
    corr = _safe_float(metrics.get("waveform_corr"), 0.0)
    lcorr = _safe_float(metrics.get("level_corr"), 0.0)
    return (
        1.5 * tf1
        + 1.5 * ssim_c
        + 1.0 * corr
        + 1.0 * lcorr
        + 0.5 * min(1.0, util * 2.0)
        - 1.5 * min(2.0, g_nrmse)
        - 0.25 * min(3.0, nrmse)
    )


def train_fastts_v3(
    cfg: FastTSCodecConfig,
    train_dataset: Dataset,
    val_raw_seq: torch.Tensor,
    val_ch_masks: torch.Tensor,
    *,
    modality: str,
    out_dir: Path | str,
    steps: int = 10_000,
    batch_size: int = 64,
    eval_every: int = 1000,
    lr: float = 1e-3,
    disc_lr: float | None = None,
    seed: int = 0,
    device: str | torch.device = "cuda:0",
    log_fn: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Train 5 ms Arm-B ``FastTS5msCodec`` with 5-frame (25 ms, 1,250-sample) SSIM + Env1DPatchGAN."""
    if steps < 1:
        raise ValueError("steps must be >= 1")
    dev = torch.device(device)
    torch.manual_seed(seed)
    np.random.seed(seed)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    codec = FastTS5msCodec(cfg).to(dev)
    disc_cfg = make_fastts_25ms_disc_config(cfg, seq_frames=SEQ_FRAMES_25MS)
    disc = Env1DPatchGAN(disc_cfg).to(dev)
    opt_g = torch.optim.Adam(codec.parameters(), lr=lr)
    opt_d = torch.optim.Adam(disc.parameters(), lr=disc_lr if disc_lr is not None else lr)
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=max(1, int(steps)), eta_min=0.1 * lr)
    sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt_d, T_max=max(1, int(steps)), eta_min=0.1 * (disc_lr if disc_lr is not None else lr)
    )

    direct_in_mem = isinstance(train_dataset, FastTS5msSeqDataset) and dev.type == "cuda"
    if direct_in_mem:
        pool_x = train_dataset.raw_seq.to(dev)
        pool_cm = train_dataset.channel_masks.to(dev)
        n_pool = int(pool_x.shape[0])
    else:
        loader = DataLoader(
            train_dataset,
            batch_size=min(batch_size, max(1, len(train_dataset))),
            shuffle=True,
            drop_last=len(train_dataset) >= batch_size,
        )
        it = iter(loader)

    best_score = float("-inf")
    best_step = 0
    best_metrics: dict[str, Any] = {}
    t0 = time.time()

    for step in range(steps):
        codec.train()
        disc.train()
        if direct_in_mem:
            idx = torch.randint(0, n_pool, (batch_size,), device=dev)
            x_seq, cm = pool_x[idx], pool_cm[idx]
        else:
            try:
                x_seq, cm = next(it)
            except StopIteration:
                it = iter(loader)
                x_seq, cm = next(it)
            x_seq = x_seq.to(dev, non_blocking=True)
            cm = cm.to(dev, non_blocking=True)

        # Generator step
        for p in disc.parameters():
            p.requires_grad_(False)
        opt_g.zero_grad(set_to_none=True)
        g_terms = codec.generator_losses_multiframe(x_seq, disc, cfg, step=step, channel_mask=cm)
        g_loss = g_terms["total"]
        if torch.isfinite(g_loss):
            g_loss.backward()
            torch.nn.utils.clip_grad_norm_(codec.parameters(), 1.0)
            opt_g.step()

        # Discriminator step
        d_loss_val = 0.0
        for p in disc.parameters():
            p.requires_grad_(True)
        opt_d.zero_grad(set_to_none=True)
        d_loss = _hinge_real(_as_score_list(disc(g_terms["target_cat"].detach()))) + _hinge_fake(
            _as_score_list(disc(g_terms["recon_cat"].detach()))
        )
        if torch.isfinite(d_loss):
            d_loss.backward()
            torch.nn.utils.clip_grad_norm_(disc.parameters(), 1.0)
            opt_d.step()
            d_loss_val = float(d_loss.detach())
        sched_g.step()
        sched_d.step()

        if (step % eval_every == 0) or (step == steps - 1):
            ev_m = evaluate_fastts_codec_5ms(
                codec, cfg, val_raw_seq, val_ch_masks, modality=modality, device=dev
            )
            ev_m["step"] = int(step)
            ev_m["g_total"] = float(g_loss.detach())
            ev_m["d_loss"] = float(d_loss_val)
            score = _score_fastts_5ms(ev_m, hard_min_codes=int(getattr(cfg, "gate_hard_min_codes", 8)))
            ev_m["score"] = float(score) if math.isfinite(score) else None
            elapsed = time.time() - t0
            log_fn(
                f"[{modality}/5ms step={step:5d} {elapsed:5.1f}s] "
                f"ncode={ev_m['n_distinct_codes']}/{ev_m['codebook_size']} "
                f"nrmse={ev_m['fastts_nrmse']:.3f} corr={ev_m['waveform_corr']:.3f} "
                f"g={ev_m['g_total']:.3f} d={d_loss_val:.3f}"
            )
            if score > best_score or not best_metrics:
                if score > best_score:
                    best_score = float(score)
                    best_step = int(step)
                best_metrics = dict(ev_m)
                _save_v3_codec_checkpoint(
                    out_path, "codec_best.pt", codec, disc, cfg, step, best_score, ev_m
                )

    best_pt = out_path / "codec_best.pt"
    if best_pt.is_file():
        shutil.copy2(best_pt, out_path / "best.pt")
        shutil.copy2(best_pt, out_path / "codec_final.pt")
    else:
        _save_v3_codec_checkpoint(out_path, "best.pt", codec, disc, cfg, best_step, best_score, best_metrics)
        shutil.copy2(out_path / "best.pt", out_path / "codec_final.pt")

    best_metrics["steps"] = int(steps)
    best_metrics["best_step"] = int(best_step)
    (out_path / "gate.json").write_text(
        json.dumps(spectral_metrics.sanitize_json(best_metrics), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return best_metrics


# ---------------------------------------------------------------------------
# 5. Checkpoint Loaders (v3 5 ms codecs)
# ---------------------------------------------------------------------------


def load_spectro_v3_checkpoint(
    ckpt_path: Path | str,
    device: torch.device | str = "cpu",
) -> tuple[Mirnov5msSpectroCodec, SpectroCodecConfig, dict[str, Any]]:
    ckpt = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
    cfg = ckpt.get("cfg") or ckpt.get("config")
    if isinstance(cfg, dict):
        cfg = SpectroCodecConfig(
            **{k: v for k, v in cfg.items() if k in SpectroCodecConfig.__dataclass_fields__}
        )
    codec = Mirnov5msSpectroCodec(cfg)
    state = ckpt.get("codec") or ckpt.get("model") or ckpt.get("state_dict")
    codec.load_state_dict(state, strict=True)
    codec.eval().to(device)
    return codec, cfg, ckpt


def load_fastts_v3_checkpoint(
    ckpt_path: Path | str,
    device: torch.device | str = "cpu",
) -> tuple[FastTS5msCodec, FastTSCodecConfig, dict[str, Any]]:
    ckpt = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
    cfg = ckpt.get("cfg") or ckpt.get("config")
    if isinstance(cfg, dict):
        cfg = FastTSCodecConfig(
            **{k: v for k, v in cfg.items() if k in FastTSCodecConfig.__dataclass_fields__}
        )
    codec = FastTS5msCodec(cfg)
    state = ckpt.get("codec") or ckpt.get("model") or ckpt.get("state_dict")
    codec.load_state_dict(state, strict=True)
    codec.eval().to(device)
    return codec, cfg, ckpt


load_tokeye_audit = v2_phase_a.load_tokeye_audit
