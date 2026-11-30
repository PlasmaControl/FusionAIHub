"""25 ms camera exposure alignment and VideoCodec bridge (zarr-lazy)."""

from __future__ import annotations

import bisect
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ...config import VideoCodecConfig
from ...video_codec import VideoCodec
from . import timebase

CAMERA_FRAMES_DIR_DEFAULT: Path = Path("/models/intermediate/mast/camera/frames_rgb_v1")
CAMERA_CODEC_CKPT_DEFAULT: Path = Path(
    "/models/intermediate/mast/camera/codec_rgb_v2/codec_final.pt"
)
CAMERA_FIT_DIR_DEFAULT: Path = Path("/models/intermediate/mast/camera/camera_fit_v1")

CAMERA_MIN_OVERLAP_S: float = 0.0025
CAMERA_DEFAULT_CONVENTION: str = "centre"
CAMERA_MISSING_CODE: int = 1000
CAMERA_STATS_MISSING_CODE: int = 64
PLACEHOLDER_CODE: int = 0


def exposure_intervals(
    times: np.ndarray,
    exposure_s: float,
    convention: str = CAMERA_DEFAULT_CONVENTION,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(lo, hi)`` exposure intervals in seconds for ``start``, ``centre``, or ``end``."""
    t = np.asarray(times, dtype=np.float64)
    e = float(exposure_s)
    if convention == "start":
        return t, t + e
    if convention == "centre":
        return t - 0.5 * e, t + 0.5 * e
    if convention == "end":
        return t - e, t
    raise ValueError(
        f"unknown time convention {convention!r}; expected 'start', 'centre', or 'end'"
    )


def valid_exposure_indices(times: np.ndarray) -> np.ndarray:
    """Indices of the longest strictly increasing subsequence of finite timestamps."""
    t = np.asarray(times, dtype=np.float64).reshape(-1)
    n = t.size
    if n == 0:
        return np.empty(0, dtype=np.int64)
    if np.isfinite(t).all() and (n == 1 or bool((np.diff(t) > 0.0).all())):
        return np.arange(n, dtype=np.int64)

    tails_val: list[float] = []
    tails_idx: list[int] = []
    prev = np.full(n, -1, dtype=np.int64)
    for i in range(n):
        v = float(t[i])
        if not math.isfinite(v):
            continue
        pos = bisect.bisect_left(tails_val, v)
        if pos == len(tails_val):
            tails_val.append(v)
            tails_idx.append(i)
            if pos > 0:
                prev[i] = tails_idx[pos - 1]
        elif v < tails_val[pos]:
            tails_val[pos] = v
            tails_idx[pos] = i
            if pos > 0:
                prev[i] = tails_idx[pos - 1]
    if not tails_idx:
        return np.empty(0, dtype=np.int64)
    out: list[int] = []
    cur = tails_idx[-1]
    while cur != -1:
        out.append(cur)
        cur = int(prev[cur])
    out.reverse()
    return np.asarray(out, dtype=np.int64)


def align_exposures_25ms(
    times: np.ndarray,
    exposure_s: float,
    window_t0: float,
    n_frames: int,
    *,
    dt_frame: float = timebase.DT_FRAME_S,
    convention: str = CAMERA_DEFAULT_CONVENTION,
    min_overlap_s: float = CAMERA_MIN_OVERLAP_S,
) -> np.ndarray:
    """Map each 25 ms frame ``[0, n_frames)`` to its best-overlapping valid exposure, or ``-1``."""
    n_f = int(n_frames)
    out = np.full(n_f, -1, dtype=np.int64)
    t = np.asarray(times, dtype=np.float64).reshape(-1)
    exp_s = float(exposure_s)
    t0_f = float(window_t0)
    dt_f = float(dt_frame)
    if (
        n_f <= 0
        or t.size == 0
        or not (math.isfinite(exp_s) and exp_s > 0.0)
        or not (math.isfinite(t0_f) and math.isfinite(dt_f) and dt_f > 0.0)
    ):
        return out
    valid_idx = valid_exposure_indices(t)
    if valid_idx.size == 0:
        return out
    exp_lo, exp_hi = exposure_intervals(t[valid_idx], exp_s, convention)
    f_lo = t0_f + np.arange(n_f, dtype=np.float64) * dt_f
    f_hi = f_lo + dt_f
    ov = np.minimum(f_hi[:, None], exp_hi[None, :]) - np.maximum(f_lo[:, None], exp_lo[None, :])
    ov = np.where(np.isfinite(ov), ov, -np.inf)
    best_pos = np.argmax(ov, axis=1)
    best_ov = ov[np.arange(n_f), best_pos]
    ok = np.isfinite(best_ov) & (best_ov >= float(min_overlap_s) - 1e-12)
    out[ok] = valid_idx[best_pos[ok]]
    return out


def default_video_codec_config() -> VideoCodecConfig:
    """Default MAST ``rgb`` ``VideoCodecConfig`` (1x1x120x160, 20x20 patches -> 48 tokens)."""
    return VideoCodecConfig(
        channels=1,
        frames=1,
        height=120,
        width=160,
        patch_t=1,
        patch_h=20,
        patch_w=20,
        d_model=256,
        enc_depth=6,
        dec_depth=6,
        heads=8,
    )


def load_camera_codec(
    ckpt_path: Path | str = CAMERA_CODEC_CKPT_DEFAULT,
    device: torch.device | str = "cpu",
) -> tuple[VideoCodec, VideoCodecConfig]:
    """Load trained ``VideoCodec`` checkpoint (default: ``codec_rgb_v2/codec_final.pt``)."""
    ckpt = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
    cfg = ckpt.get("cfg") or default_video_codec_config()
    codec = VideoCodec(cfg)
    codec.load_state_dict(ckpt["codec"], strict=True)
    codec.eval()
    codec.to(device)
    return codec, cfg


def load_camera_fit(fit_dir: Path | str = CAMERA_FIT_DIR_DEFAULT) -> Any:
    """Lazy-import ``port.camera.load_camera_fit`` (which imports ``zarr``)."""
    from ..port import camera as port_camera

    return port_camera.load_camera_fit(fit_dir)


@torch.no_grad()
def encode_camera_25ms(
    codec: VideoCodec,
    camera_fit: Any,
    frame_npz_path: Path | str | None,
    *,
    window_t0: float,
    n_frames: int,
    dt_frame: float = timebase.DT_FRAME_S,
    convention: str | None = None,
    min_overlap_s: float = CAMERA_MIN_OVERLAP_S,
    batch_size: int = 32,
) -> tuple[torch.Tensor, torch.Tensor, bool]:
    """Encode one shot's preprocessed camera exposures onto the 25 ms frame grid.

    Uses explicit ``convention`` if given (e.g., ``"centre"`` or ``"end"``), falling
    back to ``camera_fit.time_convention`` (``"end"`` in ``camera_fit_v1``) when ``None``.
    """
    import torch.nn.functional as F
    from ... import train_dynamics as td

    n_f = int(n_frames)
    n_tok = int(codec.cfg.n_tok)
    if frame_npz_path is None or not Path(frame_npz_path).exists():
        return (
            torch.full((n_f, n_tok), PLACEHOLDER_CODE, dtype=torch.int64),
            torch.full((n_f, 2), PLACEHOLDER_CODE, dtype=torch.int64),
            False,
        )

    conv = convention if convention is not None else str(camera_fit.time_convention)
    with np.load(Path(frame_npz_path), allow_pickle=False) as z:
        times = np.asarray(z["time"], dtype=np.float64)
        exp_s = float(np.asarray(z["exposure_s"], dtype=np.float64).reshape(()))
        u_arr = np.asarray(z["u"], dtype=np.float16)
        m_arr = np.asarray(z["m"], dtype=np.float32)
        s_arr = np.asarray(z["s"], dtype=np.float32)

    mapping = align_exposures_25ms(
        times,
        exp_s,
        window_t0,
        n_f,
        dt_frame=dt_frame,
        convention=conv,
        min_overlap_s=min_overlap_s,
    )
    valid = mapping >= 0
    if not valid.any():
        return (
            torch.full((n_f, n_tok), PLACEHOLDER_CODE, dtype=torch.int64),
            torch.full((n_f, 2), PLACEHOLDER_CODE, dtype=torch.int64),
            False,
        )

    uniq_exp, inv = np.unique(mapping[valid], return_inverse=True)
    u_sel = u_arr[uniq_exp].astype(np.float32)
    m_sel = m_arr[uniq_exp].astype(np.float32)[:, None, None]
    s_sel = np.maximum(s_arr[uniq_exp].astype(np.float32), float(camera_fit.s_floor))[:, None, None]
    z_np = ((u_sel - m_sel) / s_sel)[:, None, None, :, :]  # (K, 1, 1, H, W)
    z_all = torch.from_numpy(z_np)

    cfg = codec.cfg
    if (z_all.shape[-2], z_all.shape[-1]) != (cfg.height, cfg.width):
        b_cnt = z_all.shape[0]
        z_all = F.interpolate(
            z_all.reshape(b_cnt, cfg.channels, z_all.shape[-2], z_all.shape[-1]),
            size=(cfg.height, cfg.width),
            mode="bilinear",
            align_corners=False,
        ).reshape(b_cnt, cfg.channels, cfg.frames, cfg.height, cfg.width)

    dev = next(codec.parameters()).device
    code_chunks: list[torch.Tensor] = []
    bs = max(1, int(batch_size))
    for start in range(0, z_all.shape[0], bs):
        code_chunks.append(td.encode_flat(codec, z_all[start : start + bs].to(dev)).cpu())
    uniq_codes = torch.cat(code_chunks, dim=0).to(torch.int64)
    uniq_stats = camera_fit.stats_codec.encode(m_arr[uniq_exp], s_arr[uniq_exp])

    cam_missing_code = int(codec.codebook_size)
    stats_missing_code = int(camera_fit.stats_codec.missing_code)
    codes = torch.full((n_f, n_tok), cam_missing_code, dtype=torch.int64)
    stats_codes = torch.full((n_f, 2), stats_missing_code, dtype=torch.int64)
    inv_t = torch.from_numpy(inv.astype(np.int64))
    valid_idx = torch.from_numpy(np.flatnonzero(valid).astype(np.int64))
    codes[valid_idx] = uniq_codes[inv_t]
    stats_codes[valid_idx] = torch.from_numpy(uniq_stats[inv])
    return codes, stats_codes, True
