"""25 ms raw 500 kHz Mirnov waveform loading, STFT, delta-shift pairs, and normalization."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ... import data as ignite_data
from ...config import SpectroCodecConfig

MIRNOV_FS: float = 500_000.0
MIRNOV_DT: float = 2e-6
MIRNOV_N_FFT: int = 512
MIRNOV_HOP: int = 128
MIRNOV_FREQ_BINS: int = 256
MIRNOV_TIME_FRAMES: int = 96
MIRNOV_SAMPLES_PER_FRAME: int = 12_500  # 0.025 * 500_000
MIRNOV_CHANNELS: int = 3
MIRNOV_TIME_KEY: str = "time_mirnov"
MIRNOV_ZARR_KEYS: dict[str, str] = {
    "mirnov_omv": "b_field_pol_probe_omv_voltage",
    "mirnov_cc": "b_field_tor_probe_cc_field",
}
DEFAULT_ZARR_ROOT: Path = Path("/models/mast/tokamark/v1")
_RAW_SENTINEL: float = 1e20
MIRNOV_CC_CAMPAIGN_SHOT_LT: int = 20_000
MIRNOV_CC_DEFAULT_CAMPAIGN_GAIN: float = 42.12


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
    """Apply campaign gain and optionally fill absent/noise probes with a healthy ``ok`` probe.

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
                if (not p_ok[ch]) or (not bool(np.any((nm[ch] < 0.5) & (seg_g[ch] != 0.0)))):
                    seg_g[ch, :] = seg_g[src_ch, :]
                    nm[ch, :] = nm[src_ch, :]
    return seg_g, nm, true_nm


def default_mirnov_spectro_config(
    modality: str, **overrides: Any
) -> SpectroCodecConfig:
    """Return Section 5.1 shipped DIII-D v4 ``SpectroCodecConfig`` adapted to MAST 25 ms.

    MAST ``(3, 256, 96)`` geometry (``n_fft=512, hop=128, band_pool=0``),
    ``patch_f=4, patch_t=32`` -> 192 tokens, ``fsq_levels=[8, 5, 5, 5]``,
    ``d_model=256, enc_depth=6, dec_depth=6, heads=8``, 6-conv dilated refinement head
    (``refine_depth=6, refine_hidden=64, refine_dilated=True``),
    ``logpow_standardize=True, logpow_std_floor=0.25, input_instance_norm=False``,
    closed negatives disabled (``gain_shape=False, consistency_weight=0.0,
    target_time_smooth=0, peak_weight=0.0, freq_grad_weight=0.0``),
    ``pixel_anchor_weight=5.0, multiscale_recon_weight=2.0, ms_ssim_weight=20.0``,
    ``discriminator="multiscale"``, ``adversarial_weight=0.2, fm_weight=1.0,
    adv_warmup_steps=1500, disc_update_every=2``, ``entropy_weight=1.0,
    joint_entropy_weight=1.0, mask_missing=True``.
    """
    if modality not in MIRNOV_ZARR_KEYS:
        raise ValueError(
            f"unknown mirnov modality {modality!r}; expected one of {tuple(MIRNOV_ZARR_KEYS)}"
        )
    params: dict[str, Any] = dict(
        channels=MIRNOV_CHANNELS,
        freq_bins=MIRNOV_FREQ_BINS,
        time_frames=MIRNOV_TIME_FRAMES,
        band_pool=0,
        patch_f=4,
        patch_t=32,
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
    """Load raw 500 kHz Mirnov waveform ``(3, T_raw)`` and ``time_mirnov (T_raw,)``.

    Lazy-imports ``zarr``. Returns ``None`` if the zarr store, ``magnetics`` group,
    or target array is absent or malformed.
    """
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


def slice_mirnov_frame(
    raw: np.ndarray,
    time_mirnov: np.ndarray,
    t0: float,
    *,
    n_samples: int = MIRNOV_SAMPLES_PER_FRAME,
    fs: float = MIRNOV_FS,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract a single 25 ms raw window ``(3, n_samples)`` starting at ``t0``.

    Samples outside ``[0, T_raw)``, non-finite samples, or sentinels ``|x| >= 1e20``
    are zero-filled in ``seg`` and marked ``1.0`` in ``nan_mask``.
    """
    arr = np.asarray(raw, dtype=np.float32)
    t = np.asarray(time_mirnov, dtype=np.float64)
    if arr.ndim != 2 or t.ndim != 1 or arr.shape[1] != t.size:
        raise ValueError(f"raw {arr.shape} and time_mirnov {t.shape} mismatch")
    c = arr.shape[0]
    w = int(n_samples)
    seg = np.zeros((c, w), dtype=np.float32)
    nan_mask = np.ones((c, w), dtype=np.float32)

    start = int(round((float(t0) - float(t[0])) * float(fs)))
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


def raw_pair_windows_25ms(
    raw_shot: np.ndarray | torch.Tensor,
    t0: float,
    delta_ms: float,
    *,
    n_samples: int = MIRNOV_SAMPLES_PER_FRAME,
    fs: float = MIRNOV_FS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """25 ms counterpart of ``ignite.data.raw_pair_windows`` at 500 kHz.

    ``t0`` is seconds from the start of ``raw_shot`` (``(C, W_full)``).
    """
    if delta_ms < 0.0:
        raise ValueError(f"delta_ms must be >= 0, got {delta_ms}")
    x = torch.as_tensor(raw_shot, dtype=torch.float32)
    if x.dim() != 2:
        raise ValueError(f"raw_shot must be (C, W_full); got shape {tuple(x.shape)}")

    w = int(n_samples)
    start_a = round(float(t0) * float(fs))
    shift = round(float(delta_ms) * float(fs) / 1000.0)
    start_b = start_a + shift
    total = int(x.shape[-1])
    if start_a < 0:
        raise ValueError(f"t0={t0}s maps to negative sample index {start_a}")
    if start_b + w > total:
        raise ValueError(
            f"shifted window [start={start_b}, end={start_b + w}) overruns shot of "
            f"{total} samples (t0={t0}s, delta_ms={delta_ms}, W={w})"
        )
    return x[..., start_a : start_a + w], x[..., start_b : start_b + w]


def shift_pair_windows_25ms(
    raw_shot: np.ndarray | torch.Tensor,
    t0: float,
    cfg: SpectroCodecConfig,
    delta_ms: float | None = None,
    *,
    n_samples: int = MIRNOV_SAMPLES_PER_FRAME,
    fs: float = MIRNOV_FS,
    return_delta: bool = False,
    seed: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, float]:
    """Build a 25 ms delta-shift consistency pair of log-power spectrograms ``(C, 256, 96)``."""
    if delta_ms is None:
        lo, hi = cfg.consistency_delta_ms
        gen = np.random.default_rng(seed)
        delta_ms = float(gen.uniform(lo, hi))
    win_a, win_b = raw_pair_windows_25ms(
        raw_shot, t0=t0, delta_ms=delta_ms, n_samples=n_samples, fs=fs
    )
    spec_a = ignite_data.log_power_stft(win_a.unsqueeze(0), cfg)[0]
    spec_b = ignite_data.log_power_stft(win_b.unsqueeze(0), cfg)[0]
    if return_delta:
        return spec_a, spec_b, float(delta_ms)
    return spec_a, spec_b


def mirnov_stft_25ms(
    raw_win: np.ndarray | torch.Tensor,
    nan_mask: np.ndarray | torch.Tensor | None,
    cfg: SpectroCodecConfig,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute ``log_power_stft`` ``(B, C, 256, 96)`` and ``spectro_frame_mask`` ``(B, C, 96)``."""
    x = torch.as_tensor(raw_win, dtype=torch.float32)
    single = x.dim() == 2
    if single:
        x = x.unsqueeze(0)
    if x.dim() != 3:
        raise ValueError(f"raw_win must be (C, W) or (B, C, W), got {tuple(x.shape)}")
    spec = ignite_data.log_power_stft(x, cfg)

    if nan_mask is None:
        m = (~(torch.isfinite(x) & (x.abs() < _RAW_SENTINEL))).to(torch.float32)
    else:
        m = torch.as_tensor(nan_mask, dtype=torch.float32)
        if m.dim() == 2:
            m = m.unsqueeze(0)
    if m.shape != x.shape:
        raise ValueError(f"nan_mask shape {tuple(m.shape)} != raw_win shape {tuple(x.shape)}")

    masks = torch.stack(
        [ignite_data.spectro_frame_mask(x[b], m[b], cfg) for b in range(x.shape[0])],
        dim=0,
    )
    if single:
        return spec[0], masks[0]
    return spec, masks


def _plasma_window_for_shot(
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
    t0 = max(float(t_mirnov[0]), 0.0)
    dur = max(0.025, float(t_mirnov[-1]) - t0)
    return t0, max(1, int(dur / 0.025))


def fit_mirnov_cc_campaign_gain(
    train_shots: Sequence[int | str],
    tokeye_audit: Mapping[int, Mapping[str, Any]] | None = None,
    *,
    zarr_root: Path | str = DEFAULT_ZARR_ROOT,
    plasma_ranges: Mapping[int, tuple[float, int]] | Mapping[str, tuple[float, int]] | None = None,
    shot_lt: int = MIRNOV_CC_CAMPAIGN_SHOT_LT,
    ref_ge: int = 25_000,
    max_shots_per_group: int = 400,
    windows_per_shot: int = 4,
    seed: int = 0,
) -> float:
    """Compute causal train-only static campaign gain for ``mirnov_cc`` (<20000 vs >=25000).

    Uses median per-window ``raw_std`` on ``cls == 'ok'`` probe 1 (the common probe
    present across both early 1-probe and late 3-probe campaigns). Falls back to
    ``MIRNOV_CC_DEFAULT_CAMPAIGN_GAIN`` if either campaign group lacks valid frames.
    """
    early_all: list[int] = []
    late_all: list[int] = []
    for s in sorted(int(x) for x in train_shots):
        if tokeye_audit is not None:
            info = tokeye_audit.get(s)
            if info is None:
                continue
            p_ok = list(info.get("probe_ok", [True, True, True]))
            if len(p_ok) < 2 or not bool(p_ok[1]):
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
            w_t0, n_live = _plasma_window_for_shot(shot, t_mir, plasma_ranges)
            if n_live <= 0:
                continue
            if n_live <= windows_per_shot:
                f_sel = list(range(n_live))
            else:
                f_sel = sorted(
                    int(f) for f in rng.choice(n_live, size=windows_per_shot, replace=False)
                )
            for f in f_sel:
                seg, nan_mask = slice_mirnov_frame(raw, t_mir, w_t0 + f * 0.025)
                v1 = seg[1][nan_mask[1] < 0.5]
                if v1.size > 0 and bool(np.any(v1 != 0.0)):
                    sd = float(np.std(v1.astype(np.float64)))
                    if np.isfinite(sd) and sd > 0.0:
                        stds.append(sd)
        if not stds:
            return None
        return float(np.median(np.asarray(stds, dtype=np.float64)))

    med_early = _group_med_std(early_all)
    med_late = _group_med_std(late_all)
    if med_early is None or med_late is None or med_early <= 0.0:
        return MIRNOV_CC_DEFAULT_CAMPAIGN_GAIN
    gain = float(med_late / med_early)
    return gain if np.isfinite(gain) and gain > 0.0 else MIRNOV_CC_DEFAULT_CAMPAIGN_GAIN


def fit_mirnov_norm_stats(
    train_shots: Sequence[int | str],
    modality: str,
    *,
    zarr_root: Path | str = DEFAULT_ZARR_ROOT,
    plasma_ranges: Mapping[int, tuple[float, int]] | Mapping[str, tuple[float, int]] | None = None,
    max_shots: int = 400,
    windows_per_shot: int = 8,
    std_floor: float = 0.25,
    seed: int = 0,
    n_fft: int = MIRNOV_N_FFT,
    hop: int = MIRNOV_HOP,
    freq_bins: int = MIRNOV_FREQ_BINS,
    time_frames: int = MIRNOV_TIME_FRAMES,
    tokeye_audit: Mapping[int, Mapping[str, Any]] | None = None,
    campaign_gain: float | None = None,
    campaign_shot_lt: int = MIRNOV_CC_CAMPAIGN_SHOT_LT,
) -> dict[str, Any]:
    """Fit two-pass ``raw_mean``/``raw_std`` and post-raw-std ``logpow_freq_mean``/``logpow_freq_std``.

    Pass 1 accumulates per-channel raw mean/std across valid plasma samples.
    Pass 2 applies ``input_standardize=True`` before ``log_power_stft`` and accumulates
    per-``(C, F)`` log-power mean/std over valid STFT columns, verifying that
    ``_LOG_FLOOR`` (``<= -9.99``) clipping is eliminated.

    For ``mirnov_cc``, when ``tokeye_audit`` is provided, only ``probes.parquet``
    ``cls == 'ok'`` probes are accumulated and the causal campaign gain is applied to
    ``shot < campaign_shot_lt`` prior to both passes.
    """
    if modality not in MIRNOV_ZARR_KEYS:
        raise ValueError(f"unknown mirnov modality {modality!r}")
    shots_sorted = sorted(int(s) for s in train_shots)
    if tokeye_audit is not None and modality == "mirnov_cc":
        shots_sorted = [
            s
            for s in shots_sorted
            if (s in tokeye_audit)
            and any(bool(b) for b in tokeye_audit[s].get("probe_ok", [True, True, True]))
        ]

    eff_gain = 1.0
    if modality == "mirnov_cc":
        if campaign_gain is not None:
            eff_gain = float(campaign_gain)
        elif tokeye_audit is not None and len(tokeye_audit) > 0:
            has_early = any(s < int(campaign_shot_lt) for s in shots_sorted)
            has_late = any(s >= 25_000 for s in shots_sorted)
            if has_early and has_late:
                eff_gain = fit_mirnov_cc_campaign_gain(
                    shots_sorted,
                    tokeye_audit,
                    zarr_root=zarr_root,
                    plasma_ranges=plasma_ranges,
                    shot_lt=int(campaign_shot_lt),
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
        p_ok = [True, True, True]
        if tokeye_audit is not None and modality == "mirnov_cc":
            info = tokeye_audit.get(shot)
            if info is None:
                continue
            p_ok = [bool(b) for b in info.get("probe_ok", [True, True, True])]
            if not any(p_ok):
                continue

        loaded = load_raw_mirnov_zarr(shot, modality, zarr_root=zarr_root)
        if loaded is None:
            continue
        raw, t_mir = loaded
        w_t0, n_live = _plasma_window_for_shot(shot, t_mir, plasma_ranges)
        if n_live <= windows_per_shot:
            f_sel = list(range(n_live))
        else:
            f_sel = sorted(
                int(f) for f in rng.choice(n_live, size=windows_per_shot, replace=False)
            )
        shot_gain = eff_gain if (modality == "mirnov_cc" and int(shot) < int(campaign_shot_lt)) else 1.0
        shot_had_win = False
        for f in f_sel:
            seg, nan_mask = slice_mirnov_frame(raw, t_mir, w_t0 + f * 0.025)
            if modality == "mirnov_cc":
                for ch in range(c):
                    if not p_ok[ch]:
                        seg[ch, :] = 0.0
                        nan_mask[ch, :] = 1.0
                if shot_gain != 1.0:
                    v_m = (nan_mask < 0.5) & np.isfinite(seg)
                    seg = np.where(v_m, seg * np.float32(shot_gain), seg).astype(np.float32)

            valid = nan_mask < 0.5
            # Skip completely silent/dead segments in raw pass
            has_data = valid & (np.abs(seg) > 0.0).any(axis=1, keepdims=True)
            if not has_data.any():
                continue
            win_has_ok = False
            for ch in range(c):
                if not p_ok[ch]:
                    continue
                v_ch = seg[ch][valid[ch]]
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
            f"fit_mirnov_norm_stats({modality}): insufficient valid data "
            f"(shots_used={shots_used}, raw_count={raw_count.tolist()})"
        )

    raw_mean = raw_sum / raw_count
    raw_var = np.maximum(raw_sq / raw_count - raw_mean * raw_mean, 0.0)
    raw_std = np.maximum(np.sqrt(raw_var), 1e-12)

    tmp_cfg = SpectroCodecConfig(
        channels=c,
        freq_bins=freq_bins,
        time_frames=time_frames,
        patch_f=16,
        patch_t=8,
        stft_n_fft=n_fft,
        stft_hop=hop,
        input_standardize=True,
        raw_mean=raw_mean.tolist(),
        raw_std=raw_std.tolist(),
        logpow_standardize=False,
    )

    spec_count = np.zeros((c, freq_bins), dtype=np.int64)
    spec_sum = np.zeros((c, freq_bins), dtype=np.float64)
    spec_sq = np.zeros((c, freq_bins), dtype=np.float64)
    total_valid_bins = 0
    clipped_floor_bins = 0

    batch_size = 64
    for lo in range(0, len(cached_windows), batch_size):
        chunk = cached_windows[lo : lo + batch_size]
        raw_b = torch.from_numpy(np.stack([w[0] for w in chunk], axis=0))
        nan_b = torch.from_numpy(np.stack([w[1] for w in chunk], axis=0))
        spec_b, mask_b = mirnov_stft_25ms(raw_b, nan_b, tmp_cfg)  # (B, C, F, T), (B, C, T)
        spec_np = spec_b.numpy().astype(np.float64)
        mask_np = mask_b.numpy() > 0.5  # (B, C, T)
        for ch in range(c):
            m_ch = mask_np[:, ch, :]  # (B, T)
            n_col = int(m_ch.sum())
            if n_col == 0:
                continue
            vals = spec_np[:, ch, :, :].transpose(1, 0, 2)[:, m_ch]  # (F, n_col)
            spec_count[ch] += n_col
            spec_sum[ch] += vals.sum(axis=1)
            spec_sq[ch] += (vals * vals).sum(axis=1)
            total_valid_bins += vals.size
            clipped_floor_bins += int((vals <= -9.99).sum())

    if not np.all(spec_count > 0):
        raise RuntimeError(
            f"fit_mirnov_norm_stats({modality}): no valid STFT columns for some channels"
        )

    lp_mean = spec_sum / spec_count
    lp_var = np.maximum(spec_sq / spec_count - lp_mean * lp_mean, 0.0)
    lp_std = np.sqrt(lp_var)
    lp_std_floored = np.maximum(lp_std, float(std_floor))
    clipped_frac = (
        float(clipped_floor_bins / total_valid_bins) if total_valid_bins > 0 else 0.0
    )

    out_stats: dict[str, Any] = {
        "modality": modality,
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
    return out_stats


def apply_mirnov_norm_stats(
    cfg: SpectroCodecConfig, norm_stats: Mapping[str, Any]
) -> SpectroCodecConfig:
    """Attach fitted ``raw_*`` and ``logpow_*`` stats onto a ``SpectroCodecConfig``."""
    cfg.input_standardize = True
    cfg.raw_mean = [float(v) for v in norm_stats["raw_mean"]]
    cfg.raw_std = [float(v) for v in norm_stats["raw_std"]]
    cfg.logpow_standardize = True
    cfg.logpow_freq_mean = [
        [float(x) for x in row] for row in norm_stats["logpow_freq_mean"]
    ]
    cfg.logpow_freq_std = [
        [float(x) for x in row] for row in norm_stats["logpow_freq_std"]
    ]
    if "logpow_std_floor" in norm_stats:
        cfg.logpow_std_floor = float(norm_stats["logpow_std_floor"])
    return cfg


def save_mirnov_norm_stats(
    stats_by_modality: Mapping[str, Mapping[str, Any]],
    out_dir: Path | str,
    *,
    stem: str = "mirnov_norm_stats",
) -> tuple[Path, Path]:
    """Save Mirnov normalization stats atomically as ``<stem>.npz`` and ``<stem>.json``."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    npz_path = out_path / f"{stem}.npz"
    json_path = out_path / f"{stem}.json"

    arrays: dict[str, np.ndarray] = {}
    meta: dict[str, Any] = {}
    for mod, st in sorted(stats_by_modality.items()):
        arrays[f"{mod}::raw_mean"] = np.asarray(st["raw_mean"], dtype=np.float64)
        arrays[f"{mod}::raw_std"] = np.asarray(st["raw_std"], dtype=np.float64)
        arrays[f"{mod}::logpow_freq_mean"] = np.asarray(
            st["logpow_freq_mean"], dtype=np.float64
        )
        arrays[f"{mod}::logpow_freq_std"] = np.asarray(
            st["logpow_freq_std"], dtype=np.float64
        )
        if "campaign_gain" in st:
            arrays[f"{mod}::campaign_gain"] = np.asarray(
                [float(st["campaign_gain"])], dtype=np.float64
            )
            arrays[f"{mod}::campaign_gain_shot_lt"] = np.asarray(
                [int(st.get("campaign_gain_shot_lt", MIRNOV_CC_CAMPAIGN_SHOT_LT))],
                dtype=np.int64,
            )
        meta[mod] = {
            k: v
            for k, v in st.items()
            if k not in ("logpow_freq_mean", "logpow_freq_std", "logpow_freq_std_unfloored")
        }

    tmp_npz = npz_path.with_name(f"{npz_path.name}.{os.getpid()}.tmp.npz")
    np.savez(tmp_npz, **arrays)
    os.replace(tmp_npz, npz_path)

    tmp_json = json_path.with_name(f"{json_path.name}.{os.getpid()}.tmp")
    tmp_json.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    os.replace(tmp_json, json_path)
    return npz_path, json_path


def load_mirnov_norm_stats(
    path_or_dir: Path | str, *, stem: str = "mirnov_norm_stats"
) -> dict[str, dict[str, Any]]:
    """Load saved Mirnov normalization stats from directory or ``.npz``/``.json`` path."""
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

    meta = json.loads(json_path.read_text()) if json_path.is_file() else {}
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
