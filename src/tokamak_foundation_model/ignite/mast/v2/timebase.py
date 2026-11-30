"""25 ms world-model time base, frozen splits, windowing, and live masking for MAST v2."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from .. import cache, tasks, transform

DT_FRAME_S: float = 0.025
MAX_FRAMES: int = 24
K0_SEED: int = 4
N_PREDICT: int = 20
PLASMA_IP_THRESHOLD_A: float = 50_000.0
PLASMA_IP_SIGNAL: str = "summary-ip"

CACHE_V1_DEFAULT: Path = Path("/models/intermediate/mast/cache/v1")
DEFAULT_SPLITS_FALLBACK: Path = Path(
    "/models/intermediate/mast/stage2r/frame_codes_v1b/splits.json"
)


def load_splits(cache_v1_dir: Path | str | None = None) -> dict[str, list[int]]:
    """Load frozen train/val/test shot splits without downloading anything.

    Resolution order:
      1. If ``cache_v1_dir`` is given: if it is a ``.json`` file, read it directly;
         otherwise check ``Path(cache_v1_dir) / "splits.json"``.
      2. Fall back to :data:`DEFAULT_SPLITS_FALLBACK` (``stage2r/frame_codes_v1b/splits.json``).
      3. Fall back to ``tasks.split_shots`` (offline TokaMark random-split file).

    Asserts pairwise disjointness between ``train``, ``val``, and ``test``.
    """
    candidates: list[Path] = []
    if cache_v1_dir is not None:
        p = Path(cache_v1_dir)
        candidates.append(p if p.suffix == ".json" else p / "splits.json")
    candidates.append(DEFAULT_SPLITS_FALLBACK)

    raw: dict[str, Any] | None = None
    for cand in candidates:
        if cand.is_file():
            raw = json.loads(cand.read_text())
            break

    if raw is not None:
        splits = {
            split: sorted(int(s) for s in raw[split])
            for split in ("train", "val", "test")
        }
    else:
        splits = {
            split: sorted(int(s) for s in tasks.split_shots(split))
            for split in ("train", "val", "test")
        }

    s_train = set(splits["train"])
    s_val = set(splits["val"])
    s_test = set(splits["test"])
    if s_train & s_val:
        raise ValueError(f"splits overlap between train and val: {len(s_train & s_val)}")
    if s_test & (s_train | s_val):
        raise ValueError(
            f"splits overlap test with train/val: {len(s_test & (s_train | s_val))}"
        )
    return splits


def sample_times(t_len: int, t0: float, dt: float) -> np.ndarray:
    """Sample centre times ``t0 + (i + 0.5) * dt`` in seconds."""
    return float(t0) + (np.arange(int(t_len), dtype=np.float64) + 0.5) * float(dt)


def map_timestamps_to_frames(
    ts: np.ndarray,
    window_t0: float,
    dt_frame: float = DT_FRAME_S,
) -> np.ndarray:
    """Map timestamps (seconds) to 0-based frame indices relative to ``window_t0``.

    Non-finite timestamps map to ``-1`` without emitting cast warnings.
    """
    arr = np.asarray(ts, dtype=np.float64)
    fin = np.isfinite(arr)
    if fin.all():
        return np.floor((arr - float(window_t0)) / float(dt_frame)).astype(np.int64)
    out = np.full(arr.shape, -1, dtype=np.int64)
    if fin.any():
        out[fin] = np.floor((arr[fin] - float(window_t0)) / float(dt_frame)).astype(
            np.int64
        )
    return out


def sample_frame_index(
    t_len: int,
    sig_t0: float,
    sig_dt: float,
    window_t0: float,
    dt_frame: float = DT_FRAME_S,
) -> np.ndarray:
    """Frame index of each uniformly sampled point relative to ``window_t0``."""
    ts = sample_times(t_len, sig_t0, sig_dt)
    return map_timestamps_to_frames(ts, window_t0, dt_frame=dt_frame)


def compute_window_grid(
    t0: float,
    n_live_frames: int,
    *,
    max_frames: int = MAX_FRAMES,
    dt_frame: float = DT_FRAME_S,
    t0_ref: float | None = None,
    f_start: int | None = None,
    f_end: int | None = None,
) -> dict[str, Any]:
    """Build 25 ms padded window metadata and ``live_mask`` for a shot.

    Shots with ``n_live_frames < max_frames`` are padded to ``max_frames`` with
    ``live_mask[n_live_frames:] = 0.0``. ``live_end_s = (n_live - 0.5) * dt_frame``
    matches ``train_dynamics._n_live_frames`` when ``t0_start = 0.0``.
    """
    n_live = int(n_live_frames)
    if n_live < 1:
        raise ValueError(f"n_live_frames must be >= 1, got {n_live_frames}")
    dt_f = float(dt_frame)
    if dt_f <= 0.0:
        raise ValueError(f"dt_frame must be > 0, got {dt_frame}")
    padded_frames = max(int(max_frames), n_live)
    live_mask = np.zeros(padded_frames, dtype=np.float32)
    live_mask[:n_live] = 1.0
    out: dict[str, Any] = {
        "window_t0": float(t0),
        "dt_frame": dt_f,
        "n_live_frames": n_live,
        "padded_frames": padded_frames,
        "live_mask": live_mask,
        "live_end_s": (n_live - 0.5) * dt_f,
    }
    if t0_ref is not None:
        out["t0_ref"] = float(t0_ref)
    if f_start is not None:
        out["f_start"] = int(f_start)
    if f_end is not None:
        out["f_end"] = int(f_end)
    return out


def plasma_frame_range_25ms(
    shot_data: Mapping[str, cache.CachedSignal | None],
    ip_stats: transform.ChannelStats,
    *,
    ip_threshold_a: float = PLASMA_IP_THRESHOLD_A,
    dt_frame: float = DT_FRAME_S,
    max_frames: int = MAX_FRAMES,
) -> tuple[dict[str, Any] | None, str]:
    """Compute the 25 ms plasma window grid where ``|frame_mean(summary-ip)| >= ip_threshold_a``.

    Returns ``(grid_dict, "ok")`` or ``(None, reason)`` where ``reason`` is
    ``"no_summary_ip"`` or ``"no_plasma_above_ip_threshold"``.
    """
    cs_ip = shot_data.get(PLASMA_IP_SIGNAL)
    if cs_ip is None or cs_ip.values.shape[-1] == 0:
        return None, "no_summary_ip"
    t_len = int(cs_ip.values.shape[-1])
    ip_phys = transform.to_physical(cs_ip.values, ip_stats).reshape(-1, t_len)
    ip_1d = ip_phys[0]
    ok = np.isfinite(ip_1d)
    if not ok.any():
        return None, "no_summary_ip"

    t0_ref = float(cs_ip.t0)
    fi = sample_frame_index(t_len, cs_ip.t0, cs_ip.dt, t0_ref, dt_frame=dt_frame)
    valid_fi = (fi >= 0) & ok
    if not valid_fi.any():
        return None, "no_summary_ip"
    n_total = int(fi[valid_fi].max()) + 1
    sums = np.zeros(n_total, dtype=np.float64)
    counts = np.zeros(n_total, dtype=np.int64)
    np.add.at(sums, fi[valid_fi], ip_1d[valid_fi])
    np.add.at(counts, fi[valid_fi], 1)
    has = counts > 0
    means = np.divide(
        sums, counts, out=np.full(n_total, np.nan, dtype=np.float64), where=has
    )
    active = np.flatnonzero(has & (np.abs(means) >= float(ip_threshold_a)))
    if active.size == 0:
        return None, "no_plasma_above_ip_threshold"
    f_start = int(active[0])
    f_end = int(active[-1])
    n_live = f_end - f_start + 1
    window_t0 = t0_ref + f_start * float(dt_frame)
    grid = compute_window_grid(
        window_t0,
        n_live,
        max_frames=max_frames,
        dt_frame=dt_frame,
        t0_ref=t0_ref,
        f_start=f_start,
        f_end=f_end,
    )
    return grid, "ok"
