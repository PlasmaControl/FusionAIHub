"""5 ms 50 kHz FastTS (D-alpha, SXR upper/lower) loaders, Arm-B configs, and dynamic per-shot channel liveness."""

from __future__ import annotations

import json
import math
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ... import data as ignite_data
from ...config import FastTSCodecConfig, fastts_raw_config
from .. import cache, transform

with warnings.catch_warnings():
    warnings.filterwarnings("ignore", message=r".*torch\.jit\.script.*is deprecated.*", category=FutureWarning)
    from ..v2 import impulse_metrics
from . import timebase

MAST_FASTTS_FS: float = 50_000.0
MAST_FASTTS_DT: float = 2e-5
FASTTS_SAMPLES_PER_5MS: int = 250       # 0.005 * 50_000
FASTTS_PATCH_W: int = 25                # 250 // 25 = 10 tok/frame (0.5 ms/tok)
FASTTS_N_TOK_5MS: int = 10
FASTTS_SEQ_FRAMES_25MS: int = 5         # 5 consecutive 5 ms frames = 25 ms = 1,250 samples
FASTTS_SAMPLES_PER_25MS: int = FASTTS_SAMPLES_PER_5MS * FASTTS_SEQ_FRAMES_25MS  # 1250
FASTTS_SSIM_WIN_50KHZ: int = impulse_metrics.SSIM_WIN_50KHZ  # 85 (1.7 ms at 50 kHz)

FASTTS_SIGNALS: dict[str, tuple[str, int]] = {
    "dalpha": ("spectrometer_visible-filter_spectrometer_dalpha_voltage", 3),
    "sxr_upper": ("soft_x_rays-horizontal_cam_upper", 18),
    "sxr_lower": ("soft_x_rays-horizontal_cam_lower", 18),
}

# Core channels used for activity-ranked window selection (all live channels are still preserved!)
FASTTS_CORE_CHANNELS: dict[str, tuple[int, ...]] = {
    "dalpha": (0, 1, 2),
    "sxr_upper": (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 13),
    "sxr_lower": (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10),
}

DEFAULT_SXR_LIVENESS_PATH: Path = timebase.DEFAULT_V3_ROOT / "phase0" / "sxr_liveness.json"


def load_sxr_liveness_audit(
    path: Path | str = DEFAULT_SXR_LIVENESS_PATH,
) -> dict[str, dict[str, Any]]:
    """Load Phase-0 SXR liveness audit JSON if present, else return an empty dict."""
    p = Path(path)
    if not p.is_file():
        return {}
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not isinstance(doc, dict):
        return {}
    signals = doc.get("signals")
    return dict(signals) if isinstance(signals, dict) else {}


def permanently_dead_channels_from_audit(
    modality: str,
    audit_path: Path | str = DEFAULT_SXR_LIVENESS_PATH,
    *,
    p90_ac1_floor: float = 0.30,
) -> tuple[int, ...]:
    """Return channels empirically dead in >90% of shots (e.g. ch17 in Phase-0 SXR audit).

    Unlike v2's hardcoded ``[0, 9..17]``, channels 9..16 have high plasma autocorrelation
    (up to 0.994 on ch13 and 0.972 on ch9) and are NOT excluded here; instead they are
    handled dynamically per shot by :func:`compute_shot_channel_liveness`.
    """
    if modality == "dalpha":
        return ()
    sig_name, _ = FASTTS_SIGNALS[modality]
    audit = load_sxr_liveness_audit(audit_path)
    sec = audit.get(sig_name, {}).get("combined_train_val", {})
    per_ch = sec.get("per_channel", [])
    if not per_ch:
        return ()
    dead: list[int] = []
    for row in per_ch:
        ch = int(row["channel"])
        p90_ac1 = float(row.get("p90_lag1_autocorr", 1.0))
        if math.isfinite(p90_ac1) and p90_ac1 < float(p90_ac1_floor):
            dead.append(ch)
    return tuple(sorted(dead))


def _channel_lag1_autocorr(x_1d: np.ndarray) -> float:
    if x_1d.size < 4:
        return 0.0
    x0 = x_1d[:-1].astype(np.float64)
    x1 = x_1d[1:].astype(np.float64)
    s0 = float(x0.std())
    s1 = float(x1.std())
    if s0 <= 1e-12 or s1 <= 1e-12:
        return 0.0
    r = float(np.mean((x0 - x0.mean()) * (x1 - x1.mean())) / (s0 * s1))
    return r if math.isfinite(r) else 0.0


def compute_shot_channel_liveness(
    frames_nct: np.ndarray,
    valid_mask_nct: np.ndarray | None,
    modality: str,
    *,
    std_min: float = 1e-4,
    ac1_min: float | None = None,
    finite_frac_min: float = 0.5,
    permanent_dead: tuple[int, ...] | None = None,
) -> np.ndarray:
    """Compute dynamic per-shot boolean channel liveness mask ``(C,)`` for a FastTS shot/window.

    Handles per-shot NaN, flat/dead, and uncorrelated white-noise SXR chords dynamically
    without hardcoding channels 9..16 dead.
    """
    if modality not in FASTTS_SIGNALS:
        raise ValueError(f"unknown FastTS modality {modality!r}")
    _, n_ch = FASTTS_SIGNALS[modality]
    arr = np.asarray(frames_nct, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[None, :, :]
    if arr.ndim != 3 or arr.shape[1] != n_ch:
        raise ValueError(f"Expected (N, {n_ch}, W) or ({n_ch}, W), got {arr.shape}")

    if valid_mask_nct is None:
        vm = np.isfinite(arr)
    else:
        vm = np.asarray(valid_mask_nct, dtype=bool)
        if vm.ndim == 2:
            vm = vm[None, :, :]
        vm = vm & np.isfinite(arr)

    min_ac = (0.15 if modality != "dalpha" else 0.0) if ac1_min is None else float(ac1_min)
    perm_set = set(permanent_dead) if permanent_dead is not None else set()

    live = np.zeros(n_ch, dtype=bool)
    for ch in range(n_ch):
        if ch in perm_set:
            continue
        m_ch = vm[:, ch, :]
        frac_fin = float(m_ch.mean()) if m_ch.size > 0 else 0.0
        if frac_fin < float(finite_frac_min):
            continue
        vals = arr[:, ch, :][m_ch]
        if vals.size < 4:
            continue
        sd = float(vals.astype(np.float64).std())
        if not math.isfinite(sd) or sd <= float(std_min):
            continue
        if min_ac > 0.0:
            # Evaluate lag-1 autocorr within each frame and take median (avoids frame-seam artifacts)
            ac_list = [
                _channel_lag1_autocorr(arr[f, ch, m_ch[f]])
                for f in range(arr.shape[0])
                if int(m_ch[f].sum()) >= 8
            ]
            if not ac_list or float(np.median(ac_list)) < min_ac:
                continue
        live[ch] = True
    return live


def apply_dynamic_channel_mask(
    arr: np.ndarray | torch.Tensor,
    channel_mask: np.ndarray | torch.Tensor,
) -> np.ndarray | torch.Tensor:
    """Zero out channels where ``channel_mask`` is False/0 along axis ``-2`` of ``(..., C, T)``."""
    if isinstance(arr, torch.Tensor):
        m = torch.as_tensor(channel_mask, device=arr.device, dtype=arr.dtype)
        while m.ndim < arr.ndim - 1:
            m = m.unsqueeze(0)
        return arr * m.unsqueeze(-1)
    np_arr = np.asarray(arr)
    m_np = np.asarray(channel_mask, dtype=np_arr.dtype)
    while m_np.ndim < np_arr.ndim - 1:
        m_np = np.expand_dims(m_np, axis=0)
    return np_arr * np.expand_dims(m_np, axis=-1)


def default_fastts_config_5ms(
    modality: str, **overrides: Any
) -> FastTSCodecConfig:
    """Return 5 ms MAST v3 Arm-B ``FastTSCodecConfig`` (``window=250, patch_w=25 -> 10 tok/f``)."""
    if modality not in FASTTS_SIGNALS:
        raise ValueError(
            f"unknown FastTS modality {modality!r}; expected one of {tuple(FASTTS_SIGNALS)}"
        )
    _, n_ch = FASTTS_SIGNALS[modality]
    high_ch = n_ch > 4
    params: dict[str, Any] = dict(
        channels=n_ch,
        window=FASTTS_SAMPLES_PER_5MS,  # 250 samples (5 ms at 50 kHz)
        patch_w=FASTTS_PATCH_W,         # 25 samples -> 10 tokens/frame (0.5 ms/tok)
        stem_channels=128 if high_ch else 64,
        stem_kernel=7,
        stem_layers=2,
        d_model=256,
        enc_depth=6,
        dec_depth=6,
        heads=8,
        fsq_levels=[8, 5, 5, 5],
        recon_loss="nrmse" if high_ch else "mse",
        pixel_anchor_weight=1.5 if high_ch else 3.0,
        ssim_win=FASTTS_SSIM_WIN_50KHZ,  # 85 (applied on 5-frame = 1250-sample sequences!)
        ssim_weight=3.0,
        adversarial_weight=0.15,
        fm_weight=1.0,
        entropy_weight=1.0,
        joint_entropy_weight=1.5 if high_ch else 2.0,
        adv_warmup_steps=1500,
        consistency_weight=0.0,
        gate_recon_floor=0.02,
    )
    params.update(overrides)
    return fastts_raw_config(**params)


def load_fastts_shot(
    shot_id: int | str,
    modality: str,
    cache_v1_root: Path | str = timebase.CACHE_V1_DEFAULT,
    *,
    physical: bool = False,
    stats_sha256: str | None = None,
) -> tuple[np.ndarray, float, float] | None:
    """Load a 50 kHz FastTS signal from ``cache/v1/shots/<shot>.h5`` -> ``(values (C, T), t0, dt)``."""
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


def extract_fastts_frames_5ms(
    values: np.ndarray,
    sig_t0: float,
    sig_dt: float,
    window_t0: float,
    n_frames: int,
    *,
    dt_frame: float = timebase.DT_FRAME_S,
    samples_per_frame: int = FASTTS_SAMPLES_PER_5MS,
) -> tuple[np.ndarray, np.ndarray]:
    """Slice ``(C, T)`` 50 kHz values onto ``(n_frames, C, 250)`` 5 ms frames + bool ``valid_mask``."""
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

    vals_k = arr[:, idx]
    fin_k = np.isfinite(vals_k)
    frames[fi_k, :, sub] = np.where(fin_k, vals_k, 0.0).T
    valid_mask[fi_k, :, sub] = fin_k.T
    return frames, valid_mask


@torch.no_grad()
def encode_fastts_frames_5ms(
    codec: torch.nn.Module,
    cfg: FastTSCodecConfig,
    frames_nct: np.ndarray | torch.Tensor,
    modality: str,
    *,
    channel_mask: np.ndarray | torch.Tensor | None = None,
    device: torch.device | str | None = None,
    batch_size: int = 256,
) -> torch.LongTensor:
    """Apply optional per-shot dynamic channel mask and encode ``(N, C, 250)`` -> FSQ codes ``(N, 10, 4)``."""
    del modality  # kept for symmetric API with v2
    x = torch.as_tensor(frames_nct, dtype=torch.float32)
    single = x.dim() == 2
    if single:
        x = x.unsqueeze(0)
    if x.dim() != 3:
        raise ValueError(f"expected (C, W) or (N, C, W), got {tuple(x.shape)}")
    if channel_mask is not None:
        x = apply_dynamic_channel_mask(x, channel_mask)  # type: ignore[assignment]
    w = int(cfg.window_samples)
    if int(x.shape[-1]) > w:
        x = x[..., :w]
    dev = torch.device(device) if device is not None else next(codec.parameters()).device
    chunks: list[torch.Tensor] = []
    for lo in range(0, int(x.shape[0]), max(1, int(batch_size))):
        x_in = ignite_data.fastts_raw_window(x[lo : lo + max(1, int(batch_size))], cfg).to(dev)
        _, codes = codec.quantize(codec.encode(x_in))  # type: ignore[operator]
        chunks.append(codes.to(torch.int64).cpu())
    out = torch.cat(chunks, dim=0)
    return out[0] if single else out  # type: ignore[return-value]
