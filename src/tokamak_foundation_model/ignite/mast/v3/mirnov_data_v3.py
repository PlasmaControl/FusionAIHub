"""5 ms raw 500 kHz Mirnov causal left-context STFT, stricter CC curation, and TokaMark 4-5 converter."""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from ...config import SpectroCodecConfig
from . import timebase

MIRNOV_FS: float = 500_000.0
MIRNOV_DT: float = 2e-6
MIRNOV_N_FFT: int = 512
MIRNOV_HOP: int = 125                  # 2500 / 125 = 20 exact STFT cols per 5 ms frame!
MIRNOV_FREQ_BINS: int = 256            # DC dropped -> FFT bins 1..256 (976.56 Hz .. 250 kHz)
MIRNOV_TIME_FRAMES_5MS: int = 20       # exact 20 columns / 5 ms (dt_col = 0.25 ms)
MIRNOV_SAMPLES_PER_5MS: int = 2500     # 0.005 * 500_000
MIRNOV_LEFT_CONTEXT: int = MIRNOV_N_FFT - MIRNOV_HOP  # 387 samples (0.774 ms causal left context)
MIRNOV_EXT_SAMPLES_5MS: int = MIRNOV_LEFT_CONTEXT + MIRNOV_SAMPLES_PER_5MS  # 2887
MIRNOV_SEQ_FRAMES_25MS: int = 5        # 5 consecutive 5 ms frames = 25 ms (100 STFT cols)
MIRNOV_TIME_FRAMES_25MS: int = MIRNOV_TIME_FRAMES_5MS * MIRNOV_SEQ_FRAMES_25MS  # 100

MIRNOV_CHANNELS: int = 3
MIRNOV_TIME_KEY: str = "time_mirnov"
MIRNOV_ZARR_KEYS: dict[str, str] = {
    "mirnov_omv": "b_field_pol_probe_omv_voltage",
    "mirnov_cc": "b_field_tor_probe_cc_field",
}
DEFAULT_ZARR_ROOT: Path = Path("/models/mast/tokamark/v1")

_RAW_SENTINEL: float = 1e20
_LOG_EPS: float = 1e-10
_LOG_FLOOR: float = float(np.log10(_LOG_EPS))  # -10.0
_LOG_CEIL: float = 20.0

MIRNOV_CC_CAMPAIGN_SHOT_LT: int = 20_000
MIRNOV_CC_DEFAULT_CAMPAIGN_GAIN: float = 42.12
# Stricter v3 CC curation (fixes v2's 0.158 2D sharpness caused by pickup probes)
MIRNOV_CC_MAX_PICKUP_FRAC_V3: float = 0.05

# TokaMark task_4-5 STFTTransform(support_n=512) constants
TOKAMARK_4_5_SUPPORT_N: int = 512
TOKAMARK_4_5_DT: float = TOKAMARK_4_5_SUPPORT_N / MIRNOV_FS  # 0.001024 s (1.024 ms)
TOKAMARK_4_5_TIME_FRAMES_100MS: int = 98
# Ratio of TokaMark symmetric Hann window energy to PyTorch periodic Hann window energy:
# sum(((1 - cos(linspace(0, 2*pi, 512))) / 2)^2) / sum(hann_window(512, periodic=True)^2)
_XX_TM = np.linspace(0.0, 2.0 * np.pi, TOKAMARK_4_5_SUPPORT_N, dtype=np.float64)
_W_TM = 0.5 * (1.0 - np.cos(_XX_TM))
_W_PT = 0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(MIRNOV_N_FFT, dtype=np.float64) / MIRNOV_N_FFT))
TOKAMARK_HANN_ENERGY_SCALE: float = float(np.sum(_W_TM ** 2) / np.sum(_W_PT ** 2))  # ~0.998047
TOKAMARK_HANN_SUM: float = float(np.sum(_W_TM))  # 255.5


def resolve_mirnov_campaign_gain(
    modality: str,
    shot_id: int | str,
    norm_stats: Mapping[str, Any] | None = None,
) -> float:
    """Return static causal campaign gain multiplier for ``shot_id`` and ``modality``."""
    if modality != "mirnov_cc":
        return 1.0
    st: Mapping[str, Any] | None = norm_stats
    if isinstance(norm_stats, Mapping) and "mirnov_cc" in norm_stats and isinstance(
        norm_stats["mirnov_cc"], Mapping
    ):
        st = norm_stats["mirnov_cc"]
    gain = (
        float(st.get("campaign_gain", MIRNOV_CC_DEFAULT_CAMPAIGN_GAIN))
        if st is not None
        else MIRNOV_CC_DEFAULT_CAMPAIGN_GAIN
    )
    shot_lt = (
        int(st.get("campaign_gain_shot_lt", MIRNOV_CC_CAMPAIGN_SHOT_LT))
        if st is not None
        else MIRNOV_CC_CAMPAIGN_SHOT_LT
    )
    return gain if int(shot_id) < shot_lt else 1.0


def apply_mirnov_campaign_gain(
    raw: np.ndarray,
    shot_id: int | str,
    modality: str,
    *,
    norm_stats: Mapping[str, Any] | None = None,
) -> np.ndarray:
    """Apply static campaign gain to finite raw Mirnov samples (float32 copy)."""
    arr = np.array(raw, dtype=np.float32, copy=True)
    gain = resolve_mirnov_campaign_gain(modality, shot_id, norm_stats=norm_stats)
    if gain == 1.0:
        return arr
    valid = np.isfinite(arr) & (np.abs(arr) < _RAW_SENTINEL)
    return np.where(valid, arr * np.float32(gain), arr).astype(np.float32)


def select_clean_probe_mask(
    modality: str,
    audit_info: Mapping[str, Any] | None,
    *,
    cc_max_pickup_frac: float = MIRNOV_CC_MAX_PICKUP_FRAC_V3,
) -> tuple[bool, list[bool]]:
    """Return ``(keep_shot, probe_ok[3])`` applying stricter v3 CC pickup curation."""
    if audit_info is None:
        return True, [True, True, True]
    if not bool(audit_info.get("keep", True)):
        return False, [False, False, False]
    p_ok = [bool(b) for b in audit_info.get("probe_ok", [True, True, True])]
    if len(p_ok) < 3:
        p_ok = (p_ok + [False, False, False])[:3]
    if modality == "mirnov_cc":
        pfs = audit_info.get("probe_pickup_frac")
        if isinstance(pfs, Sequence) and len(pfs) >= 3:
            for ch in range(3):
                if p_ok[ch]:
                    pf = float(pfs[ch])
                    if not math.isfinite(pf) or pf >= float(cc_max_pickup_frac):
                        p_ok[ch] = False
        elif "max_ok_probe_pickup_frac" in audit_info:
            pf_max = float(audit_info["max_ok_probe_pickup_frac"])
            if not math.isfinite(pf_max) or pf_max >= float(cc_max_pickup_frac):
                return False, [False, False, False]
    if not any(p_ok):
        return False, [False, False, False]
    return True, p_ok


def prepare_mirnov_raw_frame(
    seg: np.ndarray,
    nan_mask: np.ndarray,
    probe_ok: Sequence[bool],
    *,
    shot_id: int | str,
    modality: str,
    norm_stats: Mapping[str, Any] | None = None,
    fill_unhealthy_with_ok: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply campaign gain and optionally fill absent/pickup probes with a healthy ``ok`` probe.

    Returns ``(seg_filled, nan_mask_filled, true_nan_mask)`` where ``true_nan_mask``
    preserves ``1.0`` on ``not probe_ok[ch]`` for symmetric evaluation masking.
    """
    seg_g = apply_mirnov_campaign_gain(seg, shot_id, modality, norm_stats=norm_stats)
    nm = np.array(nan_mask, dtype=np.float32, copy=True)
    p_ok = [bool(b) for b in probe_ok]
    true_nm = nm.copy()
    n_ch = int(seg_g.shape[0])
    for ch in range(n_ch):
        if not p_ok[ch]:
            seg_g[ch, :] = 0.0
            nm[ch, :] = 1.0
            true_nm[ch, :] = 1.0

    if fill_unhealthy_with_ok:
        src_ch: int | None = None
        for ch in range(n_ch):
            if p_ok[ch] and bool(np.any((nm[ch] < 0.5) & (seg_g[ch] != 0.0))):
                src_ch = ch
                break
        if src_ch is not None:
            for ch in range(n_ch):
                if (not p_ok[ch]) or (
                    not bool(np.any((nm[ch] < 0.5) & (seg_g[ch] != 0.0)))
                ):
                    seg_g[ch, :] = seg_g[src_ch, :]
                    nm[ch, :] = nm[src_ch, :]
    return seg_g, nm, true_nm


def default_mirnov_spectro_config_5ms(
    modality: str, **overrides: Any
) -> SpectroCodecConfig:
    """Return 5 ms MAST v3 ``SpectroCodecConfig`` (64 tok/frame, enforcing all 7 v4 closed negatives)."""
    if modality not in MIRNOV_ZARR_KEYS:
        raise ValueError(
            f"unknown mirnov modality {modality!r}; expected one of {tuple(MIRNOV_ZARR_KEYS)}"
        )
    params: dict[str, Any] = dict(
        channels=MIRNOV_CHANNELS,
        freq_bins=MIRNOV_FREQ_BINS,
        time_frames=MIRNOV_TIME_FRAMES_5MS,  # 20 cols / 5 ms
        band_pool=0,
        patch_f=4,                           # 256 / 4 = 64 freq patches
        patch_t=20,                          # 20 / 20 = 1 time patch -> 64 tok/frame!
        channel_groups=1,
        stft_n_fft=MIRNOV_N_FFT,
        stft_hop=MIRNOV_HOP,
        fsq_levels=[8, 5, 5, 5],
        d_model=256,
        enc_depth=6,
        dec_depth=6,
        heads=8,
        refine_depth=6,
        refine_hidden=64,
        refine_dilated=True,
        logpow_standardize=True,
        logpow_std_floor=0.25,
        input_instance_norm=False,
        consistency_delta_ms=(0.1, 2.0),
        consistency_weight=0.0,
        target_time_smooth=0,
        peak_weight=0.0,
        freq_grad_weight=0.0,
        gain_shape=False,
        pixel_anchor_weight=5.0,
        multiscale_recon_weight=2.0,
        multiscale_recon_scales=(1, 2, 4),
        ms_ssim_weight=20.0,
        ms_ssim_scales=(1, 2, 4),
        discriminator="multiscale",
        adversarial_weight=0.2,
        fm_weight=1.0,
        adv_warmup_steps=1500,
        disc_update_every=2,
        entropy_weight=1.0,
        joint_entropy_weight=1.0,
        mask_missing=True,
    )
    params.update(overrides)
    return SpectroCodecConfig(**params)


def load_raw_mirnov_zarr(
    shot_id: int | str,
    modality: str,
    zarr_root: Path | str = DEFAULT_ZARR_ROOT,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Load raw 500 kHz Mirnov waveform ``(3, T_raw)`` and ``time_mirnov (T_raw,)``."""
    if modality not in MIRNOV_ZARR_KEYS:
        raise ValueError(
            f"unknown mirnov modality {modality!r}; expected one of {tuple(MIRNOV_ZARR_KEYS)}"
        )
    import zarr

    key = MIRNOV_ZARR_KEYS[modality]
    mag_dir = Path(zarr_root) / f"{int(shot_id)}.zarr" / "magnetics"
    if not mag_dir.is_dir():
        return None
    try:
        grp = zarr.open_group(str(mag_dir), mode="r")
        if key not in grp or MIRNOV_TIME_KEY not in grp:
            return None
        raw = np.asarray(grp[key][:], dtype=np.float32)
        t = np.asarray(grp[MIRNOV_TIME_KEY][:], dtype=np.float64)
    except Exception:
        return None

    if raw.ndim != 2 or raw.shape[0] != MIRNOV_CHANNELS or t.ndim != 1 or t.size != raw.shape[1]:
        return None
    if t.size < 2 or not np.isfinite(t[:2]).all():
        return None
    dt = float(np.median(np.diff(t[: min(1024, t.size)])))
    if not np.isfinite(dt) or abs(dt - MIRNOV_DT) > 1e-3 * MIRNOV_DT:
        return None
    return raw, t


def slice_mirnov_frame_5ms(
    raw: np.ndarray,
    time_mirnov: np.ndarray,
    t0: float,
    *,
    n_frames: int = 1,
    samples_per_frame: int = MIRNOV_SAMPLES_PER_5MS,
    left_context: int = MIRNOV_LEFT_CONTEXT,
    fs: float = MIRNOV_FS,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract causal left-context raw slice ``(3, left_context + n_frames * 2500)`` starting at ``t0``.

    The slice covers samples ``[start - left_context, start + n_frames * samples_per_frame)``,
    so running causal STFT (``n_fft=512, hop=125, center=False``) produces exact
    ``20 * n_frames`` columns with ZERO future leakage and exact frame-boundary seam identity.
    Out-of-bounds, non-finite, or sentinel (``|x| >= 1e20``) samples are zero-filled in ``seg``
    and marked ``1.0`` in ``nan_mask``.
    """
    arr = np.asarray(raw, dtype=np.float32)
    t = np.asarray(time_mirnov, dtype=np.float64)
    if arr.ndim != 2 or t.ndim != 1 or arr.shape[1] != t.size:
        raise ValueError(f"raw {arr.shape} and time_mirnov {t.shape} mismatch")
    c = arr.shape[0]
    lc = int(left_context)
    w = lc + int(n_frames) * int(samples_per_frame)
    seg = np.zeros((c, w), dtype=np.float32)
    nan_mask = np.ones((c, w), dtype=np.float32)

    start_frame = int(round((float(t0) - float(t[0])) * float(fs)))
    start = start_frame - lc
    end = start + w
    src_lo = max(0, start)
    src_hi = min(arr.shape[1], end)
    if src_hi > src_lo:
        dst_lo = src_lo - start
        dst_hi = dst_lo + (src_hi - src_lo)
        chunk = arr[:, src_lo:src_hi]
        valid = np.isfinite(chunk) & (np.abs(chunk) < _RAW_SENTINEL)
        seg[:, dst_lo:dst_hi] = np.where(valid, chunk, 0.0)
        nan_mask[:, dst_lo:dst_hi] = (~valid).astype(np.float32)
    return seg, nan_mask


def causal_log_power_stft_5ms(
    raw_ext: np.ndarray | torch.Tensor,
    cfg: SpectroCodecConfig,
    *,
    n_frames: int | None = None,
) -> torch.Tensor:
    """Causal left-context Hann STFT (``n_fft=512, hop=125, center=False``) -> ``(B, C, 256, 20*K)``.

    Accepts ``(C, L)`` or ``(B, C, L)`` where ``L = 387 + K * 2500`` (or if ``L == K * 2500``
    without left context, zero-left-pads by ``387`` samples). Drops DC bin 0 -> 256 bins.
    """
    x = torch.as_tensor(raw_ext, dtype=torch.float32)
    single = x.dim() == 2
    if single:
        x = x.unsqueeze(0)
    if x.dim() != 3:
        raise ValueError(f"raw_ext must be (C, L) or (B, C, L); got {tuple(x.shape)}")

    n_fft = int(getattr(cfg, "stft_n_fft", MIRNOV_N_FFT))
    hop = int(getattr(cfg, "stft_hop", MIRNOV_HOP))
    left_ctx = n_fft - hop

    # If caller passed exact K*2500 samples without left context, zero-left-pad cleanly
    L = int(x.shape[-1])
    if n_frames is not None:
        expected_ext = left_ctx + int(n_frames) * MIRNOV_SAMPLES_PER_5MS
        if L == int(n_frames) * MIRNOV_SAMPLES_PER_5MS:
            x = F.pad(x, (left_ctx, 0), mode="constant", value=0.0)
        elif L < expected_ext:
            x = F.pad(x, (0, expected_ext - L), mode="constant", value=0.0)
        elif L > expected_ext:
            x = x[..., :expected_ext]
        target_cols = int(n_frames) * MIRNOV_TIME_FRAMES_5MS
    else:
        if L < n_fft:
            x = F.pad(x, (left_ctx, max(0, n_fft - L - left_ctx)), mode="constant", value=0.0)
        elif L % MIRNOV_SAMPLES_PER_5MS == 0 and (L - n_fft) % hop != 0:
            x = F.pad(x, (left_ctx, 0), mode="constant", value=0.0)
        target_cols = (int(x.shape[-1]) - n_fft) // hop + 1

    # Sanitize sentinels
    x = torch.where(torch.isfinite(x) & (x.abs() < _RAW_SENTINEL), x, torch.zeros_like(x))

    # Per-channel raw standardization before STFT
    if getattr(cfg, "input_standardize", False) and getattr(cfg, "raw_mean", None) is not None:
        rm = torch.as_tensor(cfg.raw_mean, dtype=x.dtype, device=x.device)
        rs = torch.as_tensor(cfg.raw_std, dtype=x.dtype, device=x.device)
        x = (x - rm[None, :, None]) / rs[None, :, None]

    B, C, W = x.shape
    window = torch.hann_window(n_fft, dtype=x.dtype, device=x.device)
    sp = torch.stft(
        x.reshape(B * C, W),
        n_fft=n_fft,
        hop_length=hop,
        window=window,
        center=False,
        return_complex=True,
    )
    mag = torch.abs(sp)[:, 1 : 1 + int(cfg.freq_bins), :target_cols]  # drop DC -> (B*C, 256, T)
    lp = torch.log10(mag.pow(2) + _LOG_EPS)
    lp = torch.nan_to_num(lp, nan=_LOG_FLOOR, posinf=_LOG_CEIL, neginf=_LOG_FLOOR)
    lp = lp.clamp(_LOG_FLOOR, _LOG_CEIL)
    spec = lp.reshape(B, C, int(cfg.freq_bins), -1)

    if (
        getattr(cfg, "logpow_standardize", False)
        and getattr(cfg, "logpow_freq_mean", None) is not None
    ):
        fm = torch.as_tensor(cfg.logpow_freq_mean, dtype=spec.dtype, device=spec.device)
        fs = torch.as_tensor(cfg.logpow_freq_std, dtype=spec.dtype, device=spec.device)
        fs = fs.clamp_min(float(getattr(cfg, "logpow_std_floor", 0.25)))
        spec = (spec - fm[..., None]) / fs[..., None]

    return spec[0] if single else spec


def causal_spectro_frame_mask_5ms(
    raw_ext: np.ndarray | torch.Tensor,
    nan_mask_ext: np.ndarray | torch.Tensor | None,
    cfg: SpectroCodecConfig,
    *,
    n_frames: int | None = None,
) -> torch.Tensor:
    """Causal STFT column validity mask ``(C, 20*K)`` or ``(B, C, 20*K)`` (``center=False``)."""
    x = torch.as_tensor(raw_ext, dtype=torch.float32)
    single = x.dim() == 2
    if single:
        x = x.unsqueeze(0)
    if nan_mask_ext is None:
        m = (~(torch.isfinite(x) & (x.abs() < _RAW_SENTINEL))).to(torch.float32)
    else:
        m = torch.as_tensor(nan_mask_ext, dtype=torch.float32)
        if m.dim() == 2:
            m = m.unsqueeze(0)
    if m.shape != x.shape:
        raise ValueError(f"nan_mask_ext shape {tuple(m.shape)} != raw_ext shape {tuple(x.shape)}")

    n_fft = int(getattr(cfg, "stft_n_fft", MIRNOV_N_FFT))
    hop = int(getattr(cfg, "stft_hop", MIRNOV_HOP))
    left_ctx = n_fft - hop
    L = int(x.shape[-1])
    if n_frames is not None:
        expected_ext = left_ctx + int(n_frames) * MIRNOV_SAMPLES_PER_5MS
        if L == int(n_frames) * MIRNOV_SAMPLES_PER_5MS:
            x = F.pad(x, (left_ctx, 0), mode="constant", value=0.0)
            m = F.pad(m, (left_ctx, 0), mode="constant", value=1.0)
        elif L < expected_ext:
            x = F.pad(x, (0, expected_ext - L), mode="constant", value=0.0)
            m = F.pad(m, (0, expected_ext - L), mode="constant", value=1.0)
        elif L > expected_ext:
            x = x[..., :expected_ext]
            m = m[..., :expected_ext]
        target_cols = int(n_frames) * MIRNOV_TIME_FRAMES_5MS
    else:
        if L % MIRNOV_SAMPLES_PER_5MS == 0 and (L - n_fft) % hop != 0:
            x = F.pad(x, (left_ctx, 0), mode="constant", value=0.0)
            m = F.pad(m, (left_ctx, 0), mode="constant", value=1.0)
        target_cols = (int(x.shape[-1]) - n_fft) // hop + 1

    invalid = ((m >= 0.5) | ~torch.isfinite(x)).to(torch.float32)
    inv_f = F.max_pool1d(invalid, kernel_size=n_fft, stride=hop, padding=0)
    absx = torch.nan_to_num(x.abs(), nan=0.0, posinf=0.0, neginf=0.0)
    max_f = F.max_pool1d(absx, kernel_size=n_fft, stride=hop, padding=0)
    valid = ((inv_f < 0.5) & (max_f > 0.0)).to(torch.float32)[..., :target_cols]
    return valid[0] if single else valid


def mirnov_stft_5ms(
    raw_ext: np.ndarray | torch.Tensor,
    nan_mask_ext: np.ndarray | torch.Tensor | None,
    cfg: SpectroCodecConfig,
    *,
    n_frames: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute causal 5 ms ``log_power_stft`` and column validity mask."""
    spec = causal_log_power_stft_5ms(raw_ext, cfg, n_frames=n_frames)
    mask = causal_spectro_frame_mask_5ms(raw_ext, nan_mask_ext, cfg, n_frames=n_frames)
    return spec, mask


# ---------------------------------------------------------------------------
# Bidirectional Converter: IGNITE v3 Causal STFT <-> TokaMark task_4-5 STFT
# ---------------------------------------------------------------------------


def _destandardize_v3_log10(
    spec_v3: np.ndarray, cfg: SpectroCodecConfig
) -> np.ndarray:
    arr = np.asarray(spec_v3, dtype=np.float64)
    if (
        getattr(cfg, "logpow_standardize", False)
        and getattr(cfg, "logpow_freq_mean", None) is not None
    ):
        fm = np.asarray(cfg.logpow_freq_mean, dtype=np.float64)
        fs = np.maximum(
            np.asarray(cfg.logpow_freq_std, dtype=np.float64),
            float(getattr(cfg, "logpow_std_floor", 0.25)),
        )
        return arr * fs[..., None] + fm[..., None]
    return arr


def _standardize_v3_log10(
    lp_v3: np.ndarray, cfg: SpectroCodecConfig
) -> np.ndarray:
    arr = np.asarray(lp_v3, dtype=np.float64)
    if (
        getattr(cfg, "logpow_standardize", False)
        and getattr(cfg, "logpow_freq_mean", None) is not None
    ):
        fm = np.asarray(cfg.logpow_freq_mean, dtype=np.float64)
        fs = np.maximum(
            np.asarray(cfg.logpow_freq_std, dtype=np.float64),
            float(getattr(cfg, "logpow_std_floor", 0.25)),
        )
        return (arr - fm[..., None]) / fs[..., None]
    return arr


def v3_stft_to_tokamark_4_5(
    spec_v3: np.ndarray | torch.Tensor,
    cfg: SpectroCodecConfig,
    *,
    modality: str,
    shot_id: int | str = 25_000,
    norm_stats: Mapping[str, Any] | None = None,
    n_tm_frames: int = TOKAMARK_4_5_TIME_FRAMES_100MS,
    dc_power: np.ndarray | float | None = None,
    dc_from_bin1_ratio: float = 1.0,
) -> np.ndarray:
    """Convert v3 normalized causal STFT ``(..., 3, 256, T_v3)`` -> TokaMark ``task_4-5`` linear power ``(..., 3, 256, n_tm_frames)``.

    Exact inverse physics mapping:
      1. Destandardize per-``(C, F)`` log-power back to ``log10(power_std + eps)``.
      2. Exponentiate: ``pow_std = max(10**lp - eps, 0.0)``.
      3. Invert raw standardization (``* raw_std^2``), campaign gain (``/ gain^2``), and
         Hann window energy ratio (``* TOKAMARK_HANN_ENERGY_SCALE``).
      4. Map v3 frequency bins ``0..254`` (FFT bins ``1..255``) to TokaMark bins ``1..255``.
      5. Fill TokaMark DC bin ``0`` from ``dc_power`` if supplied, else
         ``(raw_mean * 255.5 / gain)^2 + dc_from_bin1_ratio * bin_1``.
      6. Linearly interpolate causal column end-times ``t_v3 = ((j+1)*125 - 1)/fs`` onto
         TokaMark non-overlapping block end-times ``t_tm = ((m+1)*512 - 1)/fs``.
    """
    arr = (
        spec_v3.detach().cpu().numpy()
        if isinstance(spec_v3, torch.Tensor)
        else np.asarray(spec_v3)
    ).astype(np.float64)
    if arr.ndim < 3 or arr.shape[-3] != MIRNOV_CHANNELS or arr.shape[-2] != MIRNOV_FREQ_BINS:
        raise ValueError(
            f"Expected spec_v3 (..., {MIRNOV_CHANNELS}, {MIRNOV_FREQ_BINS}, T_v3), got {arr.shape}"
        )
    lead = arr.shape[:-3]
    t_v3_len = arr.shape[-1]
    flat = arr.reshape(-1, MIRNOV_CHANNELS, MIRNOV_FREQ_BINS, t_v3_len)
    n_batch = flat.shape[0]

    lp = _destandardize_v3_log10(flat, cfg)
    pow_std = np.maximum(np.power(10.0, lp) - _LOG_EPS, 0.0)

    if getattr(cfg, "input_standardize", False) and getattr(cfg, "raw_std", None) is not None:
        raw_std = np.asarray(cfg.raw_std, dtype=np.float64).reshape(1, MIRNOV_CHANNELS, 1, 1)
        raw_mean = np.asarray(
            cfg.raw_mean if getattr(cfg, "raw_mean", None) is not None else [0.0, 0.0, 0.0],
            dtype=np.float64,
        ).reshape(1, MIRNOV_CHANNELS, 1)
    else:
        raw_std = np.ones((1, MIRNOV_CHANNELS, 1, 1), dtype=np.float64)
        raw_mean = np.zeros((1, MIRNOV_CHANNELS, 1), dtype=np.float64)

    gain = resolve_mirnov_campaign_gain(modality, shot_id, norm_stats=norm_stats)
    scale = ((raw_std / float(gain)) ** 2) * TOKAMARK_HANN_ENERGY_SCALE
    pow_raw = pow_std * scale  # (B, 3, 256, T_v3), bins 1..256

    # Time interpolation: exact causal end-times
    t_v3 = ((np.arange(t_v3_len, dtype=np.float64) + 1.0) * MIRNOV_HOP - 1.0) / MIRNOV_FS
    t_tm = ((np.arange(int(n_tm_frames), dtype=np.float64) + 1.0) * TOKAMARK_4_5_SUPPORT_N - 1.0) / MIRNOV_FS

    # Vectorized linear interpolation along the time axis
    pos = np.interp(t_tm, t_v3, np.arange(t_v3_len, dtype=np.float64))
    idx0 = np.floor(pos).astype(np.int64)
    idx1 = np.minimum(idx0 + 1, t_v3_len - 1)
    alpha = (pos - idx0).reshape(1, 1, 1, -1)

    pow_tm_ac = (1.0 - alpha) * pow_raw[:, :, :255, idx0] + alpha * pow_raw[:, :, :255, idx1]

    out = np.zeros((n_batch, MIRNOV_CHANNELS, 256, int(n_tm_frames)), dtype=np.float64)
    out[:, :, 1:256, :] = pow_tm_ac

    if dc_power is not None:
        dc_arr = np.asarray(dc_power, dtype=np.float64)
        if dc_arr.ndim == 0:
            out[:, :, 0, :] = float(dc_arr)
        else:
            out[:, :, 0, :] = np.broadcast_to(
                dc_arr.reshape(-1, MIRNOV_CHANNELS, int(n_tm_frames))
                if dc_arr.size == n_batch * MIRNOV_CHANNELS * int(n_tm_frames)
                else dc_arr,
                (n_batch, MIRNOV_CHANNELS, int(n_tm_frames)),
            )
    else:
        dc_mean_pow = ((raw_mean * TOKAMARK_HANN_SUM) / float(gain)) ** 2
        out[:, :, 0, :] = dc_mean_pow + float(dc_from_bin1_ratio) * out[:, :, 1, :]

    return out.reshape(*lead, MIRNOV_CHANNELS, 256, int(n_tm_frames))


def tokamark_4_5_to_v3_stft(
    tm_power: np.ndarray | torch.Tensor,
    cfg: SpectroCodecConfig,
    *,
    modality: str,
    shot_id: int | str = 25_000,
    norm_stats: Mapping[str, Any] | None = None,
    n_v3_frames: int | None = None,
) -> np.ndarray:
    """Convert TokaMark ``task_4-5`` linear power ``(..., 3, 256, T_tm)`` -> v3 normalized log-power ``(..., 3, 256, T_v3)``."""
    arr = (
        tm_power.detach().cpu().numpy()
        if isinstance(tm_power, torch.Tensor)
        else np.asarray(tm_power)
    ).astype(np.float64)
    if arr.ndim < 3 or arr.shape[-3] != MIRNOV_CHANNELS or arr.shape[-2] != 256:
        raise ValueError(
            f"Expected tm_power (..., {MIRNOV_CHANNELS}, 256, T_tm), got {arr.shape}"
        )
    lead = arr.shape[:-3]
    t_tm_len = arr.shape[-1]
    if n_v3_frames is None:
        # 98 TokaMark frames -> 400 v3 columns (100 ms = 20 x 5 ms frames)
        n_5ms = max(1, int(round((t_tm_len * TOKAMARK_4_5_DT) / timebase.DT_FRAME_S)))
        n_v3_frames = n_5ms * MIRNOV_TIME_FRAMES_5MS
    n_v3 = int(n_v3_frames)

    flat = arr.reshape(-1, MIRNOV_CHANNELS, 256, t_tm_len)
    n_batch = flat.shape[0]

    if getattr(cfg, "input_standardize", False) and getattr(cfg, "raw_std", None) is not None:
        raw_std = np.asarray(cfg.raw_std, dtype=np.float64).reshape(1, MIRNOV_CHANNELS, 1, 1)
    else:
        raw_std = np.ones((1, MIRNOV_CHANNELS, 1, 1), dtype=np.float64)

    gain = resolve_mirnov_campaign_gain(modality, shot_id, norm_stats=norm_stats)
    inv_scale = ((float(gain) / raw_std) ** 2) / TOKAMARK_HANN_ENERGY_SCALE

    # Drop TokaMark DC bin 0; bins 1..255 -> v3 0..254; Nyquist 255 copied from bin 255
    ac_pow = np.maximum(np.nan_to_num(flat[:, :, 1:256, :], nan=0.0), 0.0) * inv_scale
    nyq_pow = ac_pow[:, :, -1:, :]
    pow_v3_tmgrid = np.concatenate([ac_pow, nyq_pow], axis=2)  # (B, 3, 256, T_tm)

    t_tm = ((np.arange(t_tm_len, dtype=np.float64) + 1.0) * TOKAMARK_4_5_SUPPORT_N - 1.0) / MIRNOV_FS
    t_v3 = ((np.arange(n_v3, dtype=np.float64) + 1.0) * MIRNOV_HOP - 1.0) / MIRNOV_FS

    pos = np.interp(t_v3, t_tm, np.arange(t_tm_len, dtype=np.float64))
    idx0 = np.floor(pos).astype(np.int64)
    idx1 = np.minimum(idx0 + 1, t_tm_len - 1)
    alpha = (pos - idx0).reshape(1, 1, 1, -1)

    pow_v3 = (1.0 - alpha) * pow_v3_tmgrid[:, :, :, idx0] + alpha * pow_v3_tmgrid[:, :, :, idx1]
    lp = np.clip(np.log10(np.maximum(pow_v3, 0.0) + _LOG_EPS), _LOG_FLOOR, _LOG_CEIL)
    spec_norm = _standardize_v3_log10(lp, cfg)
    return spec_norm.reshape(*lead, MIRNOV_CHANNELS, MIRNOV_FREQ_BINS, n_v3)


# ---------------------------------------------------------------------------
# Normalization Fitting & Atomic Serialization (5 ms causal STFT, train-only!)
# ---------------------------------------------------------------------------


def _plasma_window_for_shot_5ms(
    shot_id: int,
    t_mirnov: np.ndarray,
    plasma_ranges: Mapping[int, tuple[float, int]] | Mapping[str, tuple[float, int]] | None,
) -> tuple[float, int]:
    if plasma_ranges is not None:
        hit = plasma_ranges.get(shot_id)  # type: ignore[arg-type]
        if hit is None:
            hit = plasma_ranges.get(str(shot_id))  # type: ignore[arg-type]
        if hit is not None:
            return float(hit[0]), int(hit[1])
    t0 = max(float(t_mirnov[0]) + MIRNOV_LEFT_CONTEXT * MIRNOV_DT, 0.0)
    dur = max(timebase.DT_FRAME_S, float(t_mirnov[-1]) - t0)
    return t0, max(1, int(dur / timebase.DT_FRAME_S))


def fit_mirnov_cc_campaign_gain_v3(
    train_shots: Sequence[int | str],
    tokeye_audit: Mapping[int, Mapping[str, Any]] | None = None,
    *,
    zarr_root: Path | str = DEFAULT_ZARR_ROOT,
    plasma_ranges: Mapping[int, tuple[float, int]] | Mapping[str, tuple[float, int]] | None = None,
    shot_lt: int = MIRNOV_CC_CAMPAIGN_SHOT_LT,
    ref_ge: int = 25_000,
    cc_max_pickup_frac: float = MIRNOV_CC_MAX_PICKUP_FRAC_V3,
    max_shots_per_group: int = 400,
    windows_per_shot: int = 8,
    seed: int = 0,
) -> float:
    """Compute causal train-only static campaign gain for ``mirnov_cc`` (<20k vs >=25k) at 5 ms."""
    early_all: list[int] = []
    late_all: list[int] = []
    for s in sorted(int(x) for x in train_shots):
        if tokeye_audit is not None:
            keep, p_ok = select_clean_probe_mask(
                "mirnov_cc", tokeye_audit.get(s), cc_max_pickup_frac=cc_max_pickup_frac
            )
            if not keep or not p_ok[1]:
                continue
        if s < int(shot_lt):
            early_all.append(s)
        elif s >= int(ref_ge):
            late_all.append(s)

    if not early_all or not late_all:
        return MIRNOV_CC_DEFAULT_CAMPAIGN_GAIN

    def _sample(pool: list[int]) -> list[int]:
        if max_shots_per_group > 0 and len(pool) > max_shots_per_group:
            idx = np.unique(
                np.round(np.linspace(0, len(pool) - 1, max_shots_per_group)).astype(int)
            )
            return [pool[i] for i in idx]
        return pool

    rng = np.random.default_rng(seed)

    def _group_med_std(group_shots: list[int]) -> float | None:
        stds: list[float] = []
        for shot in _sample(group_shots):
            loaded = load_raw_mirnov_zarr(shot, "mirnov_cc", zarr_root=zarr_root)
            if loaded is None:
                continue
            raw, t_mir = loaded
            w_t0, n_live = _plasma_window_for_shot_5ms(shot, t_mir, plasma_ranges)
            if n_live <= 0:
                continue
            f_sel = (
                list(range(n_live))
                if n_live <= windows_per_shot
                else sorted(int(f) for f in rng.choice(n_live, size=windows_per_shot, replace=False))
            )
            for f in f_sel:
                seg, nan_mask = slice_mirnov_frame_5ms(
                    raw, t_mir, w_t0 + f * timebase.DT_FRAME_S, n_frames=1
                )
                v1 = seg[1, MIRNOV_LEFT_CONTEXT:][nan_mask[1, MIRNOV_LEFT_CONTEXT:] < 0.5]
                if v1.size > 0 and bool(np.any(v1 != 0.0)):
                    sd = float(np.std(v1.astype(np.float64)))
                    if np.isfinite(sd) and sd > 0.0:
                        stds.append(sd)
        return float(np.median(np.asarray(stds, dtype=np.float64))) if stds else None

    med_early = _group_med_std(early_all)
    med_late = _group_med_std(late_all)
    if med_early is None or med_late is None or med_early <= 0.0:
        return MIRNOV_CC_DEFAULT_CAMPAIGN_GAIN
    gain = float(med_late / med_early)
    return gain if np.isfinite(gain) and gain > 0.0 else MIRNOV_CC_DEFAULT_CAMPAIGN_GAIN


def fit_mirnov_norm_stats_v3(
    train_shots: Sequence[int | str],
    modality: str,
    *,
    val_shots: Sequence[int | str] = (),
    test_shots: Sequence[int | str] = (),
    zarr_root: Path | str = DEFAULT_ZARR_ROOT,
    plasma_ranges: Mapping[int, tuple[float, int]] | Mapping[str, tuple[float, int]] | None = None,
    max_shots: int = 400,
    windows_per_shot: int = 12,
    std_floor: float = 0.25,
    seed: int = 0,
    tokeye_audit: Mapping[int, Mapping[str, Any]] | None = None,
    cc_max_pickup_frac: float = MIRNOV_CC_MAX_PICKUP_FRAC_V3,
    campaign_gain: float | None = None,
    campaign_shot_lt: int = MIRNOV_CC_CAMPAIGN_SHOT_LT,
) -> dict[str, Any]:
    """Fit two-pass 5 ms causal STFT ``raw_*`` and ``logpow_freq_*`` stats strictly on ``train_shots``."""
    if modality not in MIRNOV_ZARR_KEYS:
        raise ValueError(f"unknown mirnov modality {modality!r}")
    shots_sorted = sorted({int(s) for s in train_shots})
    forbidden = {int(s) for s in val_shots} | {int(s) for s in test_shots}
    if set(shots_sorted) & forbidden:
        raise ValueError("fit_mirnov_norm_stats_v3: train_shots overlaps val/test")

    if tokeye_audit is not None and modality == "mirnov_cc":
        shots_sorted = [
            s
            for s in shots_sorted
            if s in tokeye_audit
            and select_clean_probe_mask(
                modality, tokeye_audit[s], cc_max_pickup_frac=cc_max_pickup_frac
            )[0]
        ]

    eff_gain = 1.0
    if modality == "mirnov_cc":
        if campaign_gain is not None:
            eff_gain = float(campaign_gain)
        elif tokeye_audit is not None and len(tokeye_audit) > 0:
            has_early = any(s < int(campaign_shot_lt) for s in shots_sorted)
            has_late = any(s >= 25_000 for s in shots_sorted)
            if has_early and has_late:
                eff_gain = fit_mirnov_cc_campaign_gain_v3(
                    shots_sorted,
                    tokeye_audit,
                    zarr_root=zarr_root,
                    plasma_ranges=plasma_ranges,
                    shot_lt=int(campaign_shot_lt),
                    cc_max_pickup_frac=cc_max_pickup_frac,
                    seed=seed,
                )
            else:
                eff_gain = MIRNOV_CC_DEFAULT_CAMPAIGN_GAIN
        else:
            eff_gain = MIRNOV_CC_DEFAULT_CAMPAIGN_GAIN

    if max_shots > 0 and len(shots_sorted) > max_shots:
        idx = np.unique(np.round(np.linspace(0, len(shots_sorted) - 1, max_shots)).astype(int))
        shots_sel = [shots_sorted[i] for i in idx]
    else:
        shots_sel = shots_sorted

    rng = np.random.default_rng(seed)
    c = MIRNOV_CHANNELS
    raw_count = np.zeros(c, dtype=np.int64)
    raw_sum = np.zeros(c, dtype=np.float64)
    raw_sq = np.zeros(c, dtype=np.float64)

    cached_windows: list[tuple[np.ndarray, np.ndarray]] = []
    shots_used = 0
    for shot in shots_sel:
        if tokeye_audit is not None and modality == "mirnov_cc":
            keep, p_ok = select_clean_probe_mask(
                modality, tokeye_audit.get(shot), cc_max_pickup_frac=cc_max_pickup_frac
            )
            if not keep:
                continue
        else:
            p_ok = [True, True, True]

        loaded = load_raw_mirnov_zarr(shot, modality, zarr_root=zarr_root)
        if loaded is None:
            continue
        raw, t_mir = loaded
        w_t0, n_live = _plasma_window_for_shot_5ms(shot, t_mir, plasma_ranges)
        f_sel = (
            list(range(n_live))
            if n_live <= windows_per_shot
            else sorted(int(f) for f in rng.choice(n_live, size=windows_per_shot, replace=False))
        )
        shot_gain = eff_gain if (modality == "mirnov_cc" and int(shot) < int(campaign_shot_lt)) else 1.0
        shot_had_win = False
        for f in f_sel:
            seg, nan_mask = slice_mirnov_frame_5ms(
                raw, t_mir, w_t0 + f * timebase.DT_FRAME_S, n_frames=1
            )
            if modality == "mirnov_cc":
                for ch in range(c):
                    if not p_ok[ch]:
                        seg[ch, :] = 0.0
                        nan_mask[ch, :] = 1.0
                if shot_gain != 1.0:
                    v_m = (nan_mask < 0.5) & np.isfinite(seg)
                    seg = np.where(v_m, seg * np.float32(shot_gain), seg).astype(np.float32)

            valid = nan_mask < 0.5
            has_data = valid & (np.abs(seg) > 0.0).any(axis=1, keepdims=True)
            if not has_data.any():
                continue
            win_has_ok = False
            for ch in range(c):
                if not p_ok[ch]:
                    continue
                v_ch = seg[ch, MIRNOV_LEFT_CONTEXT:][valid[ch, MIRNOV_LEFT_CONTEXT:]]
                if v_ch.size == 0 or not np.any(v_ch != 0.0):
                    continue
                v64 = v_ch.astype(np.float64)
                raw_count[ch] += v64.size
                raw_sum[ch] += float(v64.sum())
                raw_sq[ch] += float((v64 * v64).sum())
                win_has_ok = True
            if win_has_ok:
                cached_windows.append((seg, nan_mask))
                shot_had_win = True
        if shot_had_win:
            shots_used += 1

    if shots_used == 0 or not np.all(raw_count > 0):
        raise RuntimeError(
            f"fit_mirnov_norm_stats_v3({modality}): insufficient valid data "
            f"(shots_used={shots_used}, raw_count={raw_count.tolist()})"
        )

    raw_mean = raw_sum / raw_count
    raw_var = np.maximum(raw_sq / raw_count - raw_mean * raw_mean, 0.0)
    raw_std = np.maximum(np.sqrt(raw_var), 1e-12)

    tmp_cfg = SpectroCodecConfig(
        channels=c,
        freq_bins=MIRNOV_FREQ_BINS,
        time_frames=MIRNOV_TIME_FRAMES_5MS,
        patch_f=4,
        patch_t=20,
        stft_n_fft=MIRNOV_N_FFT,
        stft_hop=MIRNOV_HOP,
        input_standardize=True,
        raw_mean=raw_mean.tolist(),
        raw_std=raw_std.tolist(),
        logpow_standardize=False,
    )

    spec_count = np.zeros((c, MIRNOV_FREQ_BINS), dtype=np.int64)
    spec_sum = np.zeros((c, MIRNOV_FREQ_BINS), dtype=np.float64)
    spec_sq = np.zeros((c, MIRNOV_FREQ_BINS), dtype=np.float64)
    total_valid_bins = 0
    clipped_floor_bins = 0

    batch_size = 128
    for lo in range(0, len(cached_windows), batch_size):
        chunk = cached_windows[lo : lo + batch_size]
        raw_b = torch.from_numpy(np.stack([w[0] for w in chunk], axis=0))
        nan_b = torch.from_numpy(np.stack([w[1] for w in chunk], axis=0))
        spec_b, mask_b = mirnov_stft_5ms(raw_b, nan_b, tmp_cfg, n_frames=1)
        spec_np = spec_b.numpy().astype(np.float64)
        mask_np = mask_b.numpy() > 0.5
        for ch in range(c):
            m_ch = mask_np[:, ch, :]
            n_col = int(m_ch.sum())
            if n_col == 0:
                continue
            vals = spec_np[:, ch, :, :].transpose(1, 0, 2)[:, m_ch]
            spec_count[ch] += n_col
            spec_sum[ch] += vals.sum(axis=1)
            spec_sq[ch] += (vals * vals).sum(axis=1)
            total_valid_bins += vals.size
            clipped_floor_bins += int((vals <= -9.99).sum())

    if not np.all(spec_count > 0):
        raise RuntimeError(
            f"fit_mirnov_norm_stats_v3({modality}): no valid STFT columns for some channels"
        )

    lp_mean = spec_sum / spec_count
    lp_var = np.maximum(spec_sq / spec_count - lp_mean * lp_mean, 0.0)
    lp_std = np.sqrt(lp_var)
    lp_std_floored = np.maximum(lp_std, float(std_floor))
    clipped_frac = float(clipped_floor_bins / total_valid_bins) if total_valid_bins > 0 else 0.0

    out_stats: dict[str, Any] = {
        "modality": modality,
        "dt_frame": timebase.DT_FRAME_S,
        "stft_n_fft": MIRNOV_N_FFT,
        "stft_hop": MIRNOV_HOP,
        "time_frames_5ms": MIRNOV_TIME_FRAMES_5MS,
        "raw_mean": raw_mean.tolist(),
        "raw_std": raw_std.tolist(),
        "logpow_freq_mean": lp_mean.tolist(),
        "logpow_freq_std": lp_std_floored.tolist(),
        "logpow_freq_std_unfloored": lp_std.tolist(),
        "logpow_std_floor": float(std_floor),
        "clipped_floor_frac": clipped_frac,
        "n_shots_used": int(shots_used),
        "n_windows_used": int(len(cached_windows)),
        "n_valid_stft_bins": int(total_valid_bins),
    }
    if modality == "mirnov_cc":
        out_stats["campaign_gain"] = float(eff_gain)
        out_stats["campaign_gain_shot_lt"] = int(campaign_shot_lt)
        out_stats["cc_max_pickup_frac"] = float(cc_max_pickup_frac)
    return out_stats


def apply_mirnov_norm_stats(
    cfg: SpectroCodecConfig, norm_stats: Mapping[str, Any]
) -> SpectroCodecConfig:
    """Attach fitted ``raw_*`` and ``logpow_*`` stats onto a ``SpectroCodecConfig``."""
    cfg.input_standardize = True
    cfg.raw_mean = [float(v) for v in norm_stats["raw_mean"]]
    cfg.raw_std = [float(v) for v in norm_stats["raw_std"]]
    cfg.logpow_standardize = True
    cfg.logpow_freq_mean = [[float(x) for x in row] for row in norm_stats["logpow_freq_mean"]]
    cfg.logpow_freq_std = [[float(x) for x in row] for row in norm_stats["logpow_freq_std"]]
    if "logpow_std_floor" in norm_stats:
        cfg.logpow_std_floor = float(norm_stats["logpow_std_floor"])
    return cfg


def save_mirnov_norm_stats(
    stats_by_modality: Mapping[str, Mapping[str, Any]],
    out_dir: Path | str,
    *,
    stem: str = "mirnov_norm_stats_v3",
) -> tuple[Path, Path]:
    """Save v3 Mirnov normalization stats atomically as ``<stem>.npz`` and ``<stem>.json``."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    npz_path = out_path / f"{stem}.npz"
    json_path = out_path / f"{stem}.json"

    arrays: dict[str, np.ndarray] = {}
    meta: dict[str, Any] = {}
    for mod, st in sorted(stats_by_modality.items()):
        arrays[f"{mod}::raw_mean"] = np.asarray(st["raw_mean"], dtype=np.float64)
        arrays[f"{mod}::raw_std"] = np.asarray(st["raw_std"], dtype=np.float64)
        arrays[f"{mod}::logpow_freq_mean"] = np.asarray(st["logpow_freq_mean"], dtype=np.float64)
        arrays[f"{mod}::logpow_freq_std"] = np.asarray(st["logpow_freq_std"], dtype=np.float64)
        if "campaign_gain" in st:
            arrays[f"{mod}::campaign_gain"] = np.asarray([float(st["campaign_gain"])], dtype=np.float64)
            arrays[f"{mod}::campaign_gain_shot_lt"] = np.asarray(
                [int(st.get("campaign_gain_shot_lt", MIRNOV_CC_CAMPAIGN_SHOT_LT))], dtype=np.int64
            )
        meta[mod] = {
            k: v
            for k, v in st.items()
            if k not in ("logpow_freq_mean", "logpow_freq_std", "logpow_freq_std_unfloored")
        }

    tmp_npz = npz_path.with_name(f"{npz_path.name}.{os.getpid()}.tmp.npz")
    tmp_json = json_path.with_name(f"{json_path.name}.{os.getpid()}.tmp")
    try:
        np.savez(tmp_npz, **arrays)
        os.replace(tmp_npz, npz_path)
        tmp_json.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp_json, json_path)
    finally:
        tmp_npz.unlink(missing_ok=True)
        tmp_json.unlink(missing_ok=True)
    return npz_path, json_path


def load_mirnov_norm_stats(
    path_or_dir: Path | str, *, stem: str = "mirnov_norm_stats_v3"
) -> dict[str, dict[str, Any]]:
    """Load saved v3 Mirnov normalization stats from directory or ``.npz``/``.json`` path."""
    p = Path(path_or_dir)
    if p.is_dir():
        npz_path = p / f"{stem}.npz"
        json_path = p / f"{stem}.json"
    elif p.suffix == ".npz":
        npz_path = p
        json_path = p.with_suffix(".json")
    else:
        json_path = p
        npz_path = p.with_suffix(".npz")

    meta = json.loads(json_path.read_text(encoding="utf-8")) if json_path.is_file() else {}
    out: dict[str, dict[str, Any]] = {}
    with np.load(npz_path, allow_pickle=False) as z:
        mods = sorted({k.split("::", 1)[0] for k in z.files})
        for mod in mods:
            rec: dict[str, Any] = dict(meta.get(mod, {}))
            rec["modality"] = mod
            rec["raw_mean"] = z[f"{mod}::raw_mean"].tolist()
            rec["raw_std"] = z[f"{mod}::raw_std"].tolist()
            rec["logpow_freq_mean"] = z[f"{mod}::logpow_freq_mean"].tolist()
            rec["logpow_freq_std"] = z[f"{mod}::logpow_freq_std"].tolist()
            if f"{mod}::campaign_gain" in z.files:
                rec["campaign_gain"] = float(np.asarray(z[f"{mod}::campaign_gain"]).item())
            if f"{mod}::campaign_gain_shot_lt" in z.files:
                rec["campaign_gain_shot_lt"] = int(
                    np.asarray(z[f"{mod}::campaign_gain_shot_lt"]).item()
                )
            out[mod] = rec
    return out
