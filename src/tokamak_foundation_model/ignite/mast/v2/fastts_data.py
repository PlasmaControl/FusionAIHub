"""25 ms 50 kHz FastTS (D-alpha, SXR upper/lower) loaders, framers, and configs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from ... import data as ignite_data
from ...config import FastTSCodecConfig, fastts_raw_config
from .. import cache, transform
from . import impulse_metrics, timebase

MAST_FASTTS_FS: float = 50_000.0
MAST_FASTTS_DT: float = 2e-5
FASTTS_SAMPLES_PER_FRAME: int = 1250  # 0.025 * 50_000

FASTTS_SIGNALS: dict[str, tuple[str, int]] = {
    "dalpha": ("spectrometer_visible-filter_spectrometer_dalpha_voltage", 3),
    "sxr_upper": ("soft_x_rays-horizontal_cam_upper", 18),
    "sxr_lower": ("soft_x_rays-horizontal_cam_lower", 18),
}

# Train-split autocorrelation-derived pure white-noise channels (zeroed consistently
# across training, evaluation, and M3 frame caching so 100% of codec capacity serves
# real plasma chords without distorting nRMSE/envelope metrics).
FASTTS_DEAD_CHANNELS: dict[str, tuple[int, ...]] = {
    "dalpha": (),
    "sxr_upper": (0, 9, 10, 11, 12, 13, 14, 15, 16, 17),
    "sxr_lower": (9, 10, 11, 12, 13, 14, 15, 16, 17),
}

FASTTS_CORE_CHANNELS: dict[str, tuple[int, ...]] = {
    "dalpha": (0, 1, 2),
    "sxr_upper": (1, 2, 3, 4, 5, 6),
    "sxr_lower": (0, 1, 2, 3, 4, 5),
}


def fastts_healthy_channel_mask(modality: str) -> np.ndarray:
    """Return boolean ``(C,)`` mask where ``True`` indicates a live physical plasma chord."""
    if modality not in FASTTS_SIGNALS:
        raise ValueError(f"unknown FastTS modality {modality!r}")
    _, n_ch = FASTTS_SIGNALS[modality]
    mask = np.ones(n_ch, dtype=bool)
    dead = FASTTS_DEAD_CHANNELS.get(modality, ())
    if dead:
        mask[list(dead)] = False
    return mask


def fastts_healthy_channel_indices(modality: str) -> np.ndarray:
    """Return int64 indices of healthy plasma chords for ``modality``."""
    return np.flatnonzero(fastts_healthy_channel_mask(modality))


def apply_fastts_channel_mask(
    arr: np.ndarray | torch.Tensor, modality: str
) -> np.ndarray | torch.Tensor:
    """Zero out dead white-noise channels along axis ``-2`` of ``(..., C, T)`` without mutating ``arr``."""
    if modality not in FASTTS_SIGNALS:
        raise ValueError(f"unknown FastTS modality {modality!r}")
    _, n_ch = FASTTS_SIGNALS[modality]
    dead = FASTTS_DEAD_CHANNELS.get(modality, ())
    if isinstance(arr, torch.Tensor):
        if arr.ndim < 2 or int(arr.shape[-2]) != n_ch:
            raise ValueError(
                f"expected (..., {n_ch}, T) tensor for {modality}, got {tuple(arr.shape)}"
            )
        out = arr.clone()
        if dead:
            out[..., list(dead), :] = 0.0
        return out
    np_arr = np.array(arr, copy=True)
    if np_arr.ndim < 2 or int(np_arr.shape[-2]) != n_ch:
        raise ValueError(
            f"expected (..., {n_ch}, T) array for {modality}, got {np_arr.shape}"
        )
    if dead:
        np_arr[..., list(dead), :] = 0
    return np_arr


def default_fastts_config_25ms(
    modality: str, mode: str = "raw", **overrides: Any
) -> FastTSCodecConfig:
    """Return 25 ms ``FastTSCodecConfig`` for Mode A (``envelope``) or Mode B (``raw``)."""
    if modality not in FASTTS_SIGNALS:
        raise ValueError(
            f"unknown FastTS modality {modality!r}; expected one of {tuple(FASTTS_SIGNALS)}"
        )
    _, n_ch = FASTTS_SIGNALS[modality]
    if mode == "envelope":
        params: dict[str, Any] = dict(
            target="envelope",
            channels=n_ch,
            env_bins=10,
            patch_e=1,
            pool=125,          # 2.5 ms bins -> 10 tokens per 25 ms frame
            baseline_win=100,  # 2.0 ms moving baseline at 50 kHz
            window=FASTTS_SAMPLES_PER_FRAME,
            fsq_levels=[8, 5, 5, 5],
            gain_shape=True,
            gain_tokens=1,
            gain_scale=True,
            gain_weight=1.0,
            consistency_delta_ms=(0.1, 2.0),
            consistency_weight=1.0,
            adversarial_weight=1.0,
            fm_weight=1.0,
            ssim_win=impulse_metrics.SSIM_WIN_50KHZ,
        )
        params.update(overrides)
        return FastTSCodecConfig(**params)
    if mode == "raw":
        params = dict(
            channels=n_ch,
            window=FASTTS_SAMPLES_PER_FRAME,
            patch_w=50,        # 1250 // 50 = 25 tokens per 25 ms frame
            stem_channels=64,
            stem_kernel=15,
            stem_layers=2,
            fsq_levels=[8, 5, 5, 5],
            recon_loss="nrmse",
            ssim_win=impulse_metrics.SSIM_WIN_50KHZ,
            ssim_weight=0.5,
            adversarial_weight=0.1,
            fm_weight=1.0,
            consistency_weight=0.0,
        )
        params.update(overrides)
        return fastts_raw_config(**params)
    raise ValueError(f"unknown mode {mode!r}; expected 'envelope' or 'raw'")


def load_fastts_shot(
    shot_id: int | str,
    modality: str,
    cache_v1_root: Path | str = timebase.CACHE_V1_DEFAULT,
    *,
    physical: bool = False,
    stats_sha256: str | None = None,
) -> tuple[np.ndarray, float, float] | None:
    """Load a 50 kHz FastTS signal from ``cache/v1/shots/<shot>.h5``.

    Returns ``(values (C, T), t0, dt)`` or ``None`` if the file/signal is absent.
    """
    if modality not in FASTTS_SIGNALS:
        raise ValueError(f"unknown FastTS modality {modality!r}")
    sig_name, _ = FASTTS_SIGNALS[modality]
    root = Path(cache_v1_root)
    shot_path = root / "shots" / f"{int(shot_id)}.h5"
    if not shot_path.is_file():
        return None
    sd = cache.read_shot(shot_path, [sig_name], stats_sha256=stats_sha256)
    cs = sd.get(sig_name)
    if cs is None or cs.values.shape[-1] == 0:
        return None
    vals = cs.values
    if physical:
        stats = transform.load_stats(root / "stats.npz")[sig_name]
        vals = transform.to_physical(vals, stats).astype(np.float32)
    return vals, float(cs.t0), float(cs.dt)


def extract_fastts_frames(
    values: np.ndarray,
    sig_t0: float,
    sig_dt: float,
    window_t0: float,
    n_frames: int,
    *,
    dt_frame: float = timebase.DT_FRAME_S,
    samples_per_frame: int = FASTTS_SAMPLES_PER_FRAME,
) -> tuple[np.ndarray, np.ndarray]:
    """Slice ``(C, T)`` 50 kHz values onto ``(n_frames, C, samples_per_frame)`` frames.

    Samples are placed by sample-centre timestamp relative to ``window_t0``. Non-finite
    or out-of-range samples are zero-filled in ``frames`` and marked ``False`` in
    ``valid_mask``.
    """
    arr = np.asarray(values, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"expected (C, T) values, got {arr.shape}")
    c, t_len = arr.shape
    n_f = int(n_frames)
    spf = int(samples_per_frame)
    frames = np.zeros((n_f, c, spf), dtype=np.float32)
    valid_mask = np.zeros((n_f, c, spf), dtype=bool)
    if n_f <= 0 or t_len == 0:
        return frames, valid_mask

    ts = timebase.sample_times(t_len, sig_t0, sig_dt)
    fi = timebase.map_timestamps_to_frames(ts, window_t0, dt_frame=dt_frame)
    keep = (fi >= 0) & (fi < n_f)
    if not keep.any():
        return frames, valid_mask

    idx = np.flatnonzero(keep)
    fi_k = fi[idx]
    offset_s = ts[idx] - (float(window_t0) + fi_k.astype(np.float64) * float(dt_frame))
    sub = np.clip(np.floor(offset_s / float(sig_dt)).astype(np.int64), 0, spf - 1)

    vals_k = arr[:, idx]  # (C, K)
    fin_k = np.isfinite(vals_k)
    frames[fi_k, :, sub] = np.where(fin_k, vals_k, 0.0).T
    valid_mask[fi_k, :, sub] = fin_k.T
    return frames, valid_mask


def fastts_raw_pair_windows_25ms(
    raw_shot: np.ndarray | torch.Tensor,
    t0: float,
    delta_ms: float,
    *,
    window: int = FASTTS_SAMPLES_PER_FRAME,
    fs: float = MAST_FASTTS_FS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """25 ms / 50 kHz counterpart of ``ignite.data.fastts_raw_pair_windows``."""
    if delta_ms < 0.0:
        raise ValueError(f"delta_ms must be >= 0, got {delta_ms}")
    x = torch.as_tensor(raw_shot, dtype=torch.float32)
    if x.dim() != 2:
        raise ValueError(f"raw_shot must be (C, W_full); got shape {tuple(x.shape)}")
    w = int(window)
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


def fastts_shift_pair_windows_25ms(
    raw_shot: np.ndarray | torch.Tensor,
    t0: float,
    cfg: FastTSCodecConfig,
    delta_ms: float | None = None,
    *,
    fs: float = MAST_FASTTS_FS,
    return_delta: bool = False,
    seed: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, float]:
    """Build a 25 ms / 50 kHz delta-shift pair (envelope or raw per ``cfg``)."""
    if delta_ms is None:
        lo, hi = cfg.consistency_delta_ms
        gen = np.random.default_rng(seed)
        delta_ms = float(gen.uniform(lo, hi))
    win_a, win_b = fastts_raw_pair_windows_25ms(
        raw_shot, t0=t0, delta_ms=delta_ms, window=cfg.window_samples, fs=fs
    )
    fn = ignite_data.fastts_raw_window if cfg.is_raw else ignite_data.elm_envelope
    out_a = fn(win_a.unsqueeze(0), cfg)[0]
    out_b = fn(win_b.unsqueeze(0), cfg)[0]
    if return_delta:
        return out_a, out_b, float(delta_ms)
    return out_a, out_b


@torch.no_grad()
def encode_fastts_frames_25ms(
    codec: torch.nn.Module,
    cfg: FastTSCodecConfig,
    frames_nct: np.ndarray | torch.Tensor,
    modality: str,
    *,
    device: torch.device | str | None = None,
    batch_size: int = 64,
) -> torch.LongTensor:
    """Apply healthy-channel mask and encode ``(N, C, 1250)`` or ``(C, 1250)`` frames to FSQ codes."""
    x = torch.as_tensor(frames_nct, dtype=torch.float32)
    single = x.dim() == 2
    if single:
        x = x.unsqueeze(0)
    if x.dim() != 3:
        raise ValueError(f"expected (C, W) or (N, C, W), got {tuple(x.shape)}")
    x_masked = apply_fastts_channel_mask(x, modality)
    assert isinstance(x_masked, torch.Tensor)
    w = int(cfg.window_samples)
    if int(x_masked.shape[-1]) > w:
        x_masked = x_masked[..., :w]
    dev = torch.device(device) if device is not None else next(codec.parameters()).device
    fn = ignite_data.fastts_raw_window if cfg.is_raw else ignite_data.elm_envelope
    chunks: list[torch.Tensor] = []
    for lo in range(0, int(x_masked.shape[0]), int(batch_size)):
        x_in = fn(x_masked[lo : lo + int(batch_size)], cfg).to(dev)
        _, codes = codec.quantize(codec.encode(x_in))  # type: ignore[operator]
        chunks.append(codes.to(torch.int64).cpu())
    out = torch.cat(chunks, dim=0)
    return out[0] if single else out  # type: ignore[return-value]
