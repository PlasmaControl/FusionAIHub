"""5 ms world-model timebase, canonical 13-modality layout, frozen splits, and benchmark windows for MAST v3."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ...dynamics_config import ModalitySpec
from .. import cache, tasks, transform

# ---------------------------------------------------------------------------
# Core 5 ms timebase & path constants (shared across all v3 components)
# ---------------------------------------------------------------------------

DT_FRAME_S: float = 0.005          # 5 ms native frame cadence (exact for EFIT/Thomson/TokaMark)
TRAIN_FRAMES: int = 80             # 400 ms training window
EVAL_ROLLOUT_FRAMES: int = 100     # 500 ms world-model rollout horizon
MAX_EVAL_FRAMES: int = 240         # 1.2 s full-shot evaluation / RoPE cache budget
K0_SEED_DEFAULT: int = 20          # 100 ms default rollout seed (matches v2's 4 x 25 ms)
N_PREDICT_DEFAULT: int = EVAL_ROLLOUT_FRAMES
MIN_PADDED_FRAMES: int = TRAIN_FRAMES

PLASMA_IP_THRESHOLD_A: float = 50_000.0
PLASMA_IP_SIGNAL: str = "summary-ip"
SPAN_MARGIN_S: float = 0.050       # 50 ms pre- and post-50 kA ramp/disruption margin

CACHE_V1_DEFAULT: Path = Path("/models/intermediate/mast/cache/v1")
DEFAULT_SPLITS_FALLBACK: Path = Path(
    "/models/intermediate/mast/stage2r/frame_codes_v1b/splits.json"
)
DEFAULT_V3_ROOT: Path = Path("/models/intermediate/mast/v3_5ms")
DEFAULT_CACHE_DIR: Path = DEFAULT_V3_ROOT / "cache"
DEFAULT_CODECS_DIR: Path = DEFAULT_V3_ROOT / "codecs"

# ---------------------------------------------------------------------------
# Canonical 13-modality v3 contract (527 tokens/frame, exact order)
# ---------------------------------------------------------------------------

ORDERED_N_BINS: int = 256
ORDERED_MISSING_CODE: int = 256
ORDERED_VOCAB_SIZE: int = 257
CAMERA_MISSING_CODE: int = 1000
PLACEHOLDER_CODE: int = 0

ORDERED_SOFT_MODALITIES: tuple[str, ...] = (
    "camera_rgb_stats",
    "efit_scalars",
    "efit_shape_psi",
    "thomson_te",
    "thomson_ne",
    "magnetics_slow",
    "actuators_out",
)
MIRNOV_MODALITIES: tuple[str, ...] = ("mirnov_omv", "mirnov_cc")
FASTTS_MODALITIES: tuple[str, ...] = ("dalpha", "sxr_upper", "sxr_lower")


@dataclass(frozen=True)
class ModalitySpecV3(ModalitySpec):
    """Frozen modality descriptor extending :class:`ModalitySpec` with v3 missing/soft flags."""

    missing_code: int | None = None
    ordered_soft: bool = False


CANONICAL_MODALITIES_V3: tuple[ModalitySpecV3, ...] = (
    ModalitySpecV3("mirnov_omv", "spectro", 64, 1000, missing_code=None, ordered_soft=False),
    ModalitySpecV3("mirnov_cc", "spectro", 64, 1000, missing_code=None, ordered_soft=False),
    ModalitySpecV3("dalpha", "fastts", 10, 1000, missing_code=None, ordered_soft=False),
    ModalitySpecV3("sxr_upper", "fastts", 10, 1000, missing_code=None, ordered_soft=False),
    ModalitySpecV3("sxr_lower", "fastts", 10, 1000, missing_code=None, ordered_soft=False),
    ModalitySpecV3(
        "camera_rgb",
        "video",
        48,
        1001,
        missing_code=CAMERA_MISSING_CODE,
        ordered_soft=False,
    ),
    ModalitySpecV3(
        "camera_rgb_stats",
        "slowts",
        2,
        ORDERED_VOCAB_SIZE,
        missing_code=ORDERED_MISSING_CODE,
        ordered_soft=True,
    ),
    ModalitySpecV3(
        "efit_scalars",
        "slowts",
        17,
        ORDERED_VOCAB_SIZE,
        missing_code=ORDERED_MISSING_CODE,
        ordered_soft=True,
    ),
    ModalitySpecV3(
        "efit_shape_psi",
        "slowts",
        80,
        ORDERED_VOCAB_SIZE,
        missing_code=ORDERED_MISSING_CODE,
        ordered_soft=True,
    ),
    ModalitySpecV3(
        "thomson_te",
        "slowts",
        32,
        ORDERED_VOCAB_SIZE,
        missing_code=ORDERED_MISSING_CODE,
        ordered_soft=True,
    ),
    ModalitySpecV3(
        "thomson_ne",
        "slowts",
        32,
        ORDERED_VOCAB_SIZE,
        missing_code=ORDERED_MISSING_CODE,
        ordered_soft=True,
    ),
    ModalitySpecV3(
        "magnetics_slow",
        "slowts",
        140,
        ORDERED_VOCAB_SIZE,
        missing_code=ORDERED_MISSING_CODE,
        ordered_soft=True,
    ),
    ModalitySpecV3(
        "actuators_out",
        "slowts",
        18,
        ORDERED_VOCAB_SIZE,
        missing_code=ORDERED_MISSING_CODE,
        ordered_soft=True,
    ),
)

TOTAL_TOKENS_PER_FRAME_V3: int = sum(m.n_tok for m in CANONICAL_MODALITIES_V3)  # 527
MODALITY_SPEC_MAP_V3: dict[str, ModalitySpecV3] = {m.name: m for m in CANONICAL_MODALITIES_V3}
MODALITY_MISSING_CODES_V3: dict[str, int | None] = {
    m.name: m.missing_code for m in CANONICAL_MODALITIES_V3
}

# ---------------------------------------------------------------------------
# Exact 5 ms integer frame map for all 14 TokaMark G1-G4 + 3 GenToka G5 tasks
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BenchmarkWindowSpec:
    """Exact 5 ms frame window contract for a TokaMark (G1-G4) or GenToka (G5) task."""

    task: str
    group: int
    markovian: bool
    input_s: float
    output_s: float
    delta_s: float
    input_frames: int
    output_frames: int
    delta_frames: int
    default_history_frames: int
    total_frames: int
    inverse: bool = False
    thomson_history_frames: int | None = None

    @property
    def in_frame_only(self) -> bool:
        """True for Group 1 co-temporal reconstruction (delta_frames == -input_frames)."""
        return self.delta_frames == -self.input_frames and self.output_frames == self.input_frames


def _bw(
    task: str,
    group: int,
    *,
    markovian: bool,
    input_s: float,
    output_s: float,
    delta_s: float = 0.0,
    default_history_s: float | None = None,
    inverse: bool = False,
    thomson_history_s: float | None = None,
) -> BenchmarkWindowSpec:
    def _exact_frames(sec: float) -> int:
        val = sec / DT_FRAME_S
        rounded = int(round(val))
        if not math.isclose(val, rounded, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError(f"{task}: duration {sec}s is not an exact integer multiple of {DT_FRAME_S}s")
        return rounded

    in_f = _exact_frames(input_s)
    out_f = _exact_frames(output_s)
    delta_f = _exact_frames(delta_s)
    hist_f = _exact_frames(default_history_s) if default_history_s is not None else in_f
    tot_f = max(hist_f, hist_f + delta_f + out_f)
    ts_hist_f = _exact_frames(thomson_history_s) if thomson_history_s is not None else None
    return BenchmarkWindowSpec(
        task=task,
        group=group,
        markovian=markovian,
        input_s=float(input_s),
        output_s=float(output_s),
        delta_s=float(delta_s),
        input_frames=in_f,
        output_frames=out_f,
        delta_frames=delta_f,
        default_history_frames=hist_f,
        total_frames=tot_f,
        inverse=inverse,
        thomson_history_frames=ts_hist_f,
    )


BENCHMARK_WINDOWS: dict[str, BenchmarkWindowSpec] = {
    # Group 1: Equilibrium Reconstruction (5 ms -> same 5 ms, delta = -5 ms)
    "task_1-1": _bw("task_1-1", 1, markovian=True, input_s=0.005, output_s=0.005, delta_s=-0.005),
    "task_1-2": _bw("task_1-2", 1, markovian=True, input_s=0.005, output_s=0.005, delta_s=-0.005),
    "task_1-3": _bw("task_1-3", 1, markovian=True, input_s=0.005, output_s=0.005, delta_s=-0.005),
    # Group 2: Magnetic & Equilibrium Forecasting (5 ms -> 25 ms)
    "task_2-1": _bw("task_2-1", 2, markovian=True, input_s=0.005, output_s=0.025),
    "task_2-2": _bw("task_2-2", 2, markovian=True, input_s=0.005, output_s=0.025),
    "task_2-3": _bw("task_2-3", 2, markovian=True, input_s=0.005, output_s=0.025),
    # Group 3: Profile & Edge Diagnostic Dynamics (5 ms -> 50 ms; 3-3: >=150 ms -> 5 ms)
    "task_3-1": _bw("task_3-1", 3, markovian=True, input_s=0.005, output_s=0.050),
    "task_3-2": _bw("task_3-2", 3, markovian=True, input_s=0.005, output_s=0.050),
    "task_3-3": _bw(
        "task_3-3", 3, markovian=False, input_s=0.150, output_s=0.005, default_history_s=0.200
    ),
    # Group 4: Long-Horizon MHD & Disruption Precursors (>=150 ms -> 100 ms; default 200 ms hist)
    "task_4-1": _bw(
        "task_4-1", 4, markovian=False, input_s=0.150, output_s=0.100, default_history_s=0.200
    ),
    "task_4-2": _bw(
        "task_4-2", 4, markovian=False, input_s=0.150, output_s=0.100, default_history_s=0.200
    ),
    "task_4-3": _bw(
        "task_4-3", 4, markovian=False, input_s=0.150, output_s=0.100, default_history_s=0.200
    ),
    "task_4-4": _bw(
        "task_4-4", 4, markovian=False, input_s=0.150, output_s=0.100, default_history_s=0.200
    ),
    "task_4-5": _bw(
        "task_4-5", 4, markovian=False, input_s=0.150, output_s=0.100, default_history_s=0.200
    ),
    # Group 5: GenToka Actuator Action Inversion (arXiv:2611.08153 Table 4)
    "task_5-1": _bw(
        "task_5-1", 5, markovian=True, input_s=0.005, output_s=0.025, inverse=True
    ),
    "task_5-2": _bw(
        "task_5-2",
        5,
        markovian=False,
        input_s=0.150,
        output_s=0.050,
        default_history_s=0.150,
        inverse=True,
        thomson_history_s=0.005,
    ),
    "task_5-3": _bw(
        "task_5-3", 5, markovian=True, input_s=0.005, output_s=0.050, inverse=True
    ),
}

ALL_BENCHMARK_TASKS_V3: tuple[str, ...] = tuple(BENCHMARK_WINDOWS.keys())

# ---------------------------------------------------------------------------
# Splits, timestamp mapping, and full plasma+ramp 5 ms shot span
# ---------------------------------------------------------------------------


def load_splits(cache_dir_or_json: Path | str | None = None) -> dict[str, list[int]]:
    """Load frozen train/val/test shot splits (8963/1115/1110) without downloading.

    Resolution order:
      1. ``cache_dir_or_json`` directly (if ``.json``) or ``Path(cache_dir_or_json) / "splits.json"``.
      2. :data:`DEFAULT_SPLITS_FALLBACK`.
      3. ``tasks.split_shots`` (offline TokaMark random-split file).
    """
    candidates: list[Path] = []
    if cache_dir_or_json is not None:
        p = Path(cache_dir_or_json)
        candidates.append(p if p.suffix == ".json" else p / "splits.json")
    candidates.append(DEFAULT_SPLITS_FALLBACK)

    raw: dict[str, Any] | None = None
    for cand in candidates:
        if cand.is_file():
            raw = json.loads(cand.read_text(encoding="utf-8"))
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

    Non-finite timestamps map to ``-1`` without emitting RuntimeWarnings.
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
    min_frames: int = MIN_PADDED_FRAMES,
    dt_frame: float = DT_FRAME_S,
    t0_ref: float | None = None,
    f_start: int | None = None,
    f_end: int | None = None,
    t_ip_start_s: float | None = None,
    t_ip_end_s: float | None = None,
) -> dict[str, Any]:
    """Build 5 ms padded window metadata, float32 ``live_mask``, and bool ``live``."""
    n_live = int(n_live_frames)
    if n_live < 1:
        raise ValueError(f"n_live_frames must be >= 1, got {n_live_frames}")
    dt_f = float(dt_frame)
    if dt_f <= 0.0:
        raise ValueError(f"dt_frame must be > 0, got {dt_frame}")
    padded_frames = max(int(min_frames), n_live)
    live_bool = np.zeros(padded_frames, dtype=bool)
    live_bool[:n_live] = True
    live_mask = live_bool.astype(np.float32)
    out: dict[str, Any] = {
        "window_t0": float(t0),
        "window_t1": float(t0) + n_live * dt_f,
        "dt_frame": dt_f,
        "n_live_frames": n_live,
        "padded_frames": padded_frames,
        "live": live_bool,
        "live_mask": live_mask,
        "live_end_s": (n_live - 0.5) * dt_f,
    }
    if t0_ref is not None:
        out["t0_ref"] = float(t0_ref)
    if f_start is not None:
        out["f_start"] = int(f_start)
    if f_end is not None:
        out["f_end"] = int(f_end)
    if t_ip_start_s is not None:
        out["t_ip_start_s"] = float(t_ip_start_s)
    if t_ip_end_s is not None:
        out["t_ip_end_s"] = float(t_ip_end_s)
    return out


def shot_window_span(
    shot_data: Mapping[str, cache.CachedSignal | None],
    ip_stats: transform.ChannelStats,
    *,
    ip_threshold_a: float = PLASMA_IP_THRESHOLD_A,
    margin_s: float = SPAN_MARGIN_S,
    dt_frame: float = DT_FRAME_S,
    min_frames: int = MIN_PADDED_FRAMES,
) -> tuple[dict[str, Any] | None, str]:
    """Compute the full 5 ms plasma+ramp span for a shot.

    Anchors at::

        [max(t_first_finite, t_ip_50kA - margin_s),
         min(t_last_finite,  t_ip_end_50kA + margin_s)]

    snapped to the shot's 5 ms grid from ``summary-ip.t0`` so pre-50 kA ramp-up and
    post-50 kA ramp-down / disruption frames are included without exceeding the finite
    recording span.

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

    dt_f = float(dt_frame)
    t0_ref = float(cs_ip.t0)
    fi = sample_frame_index(t_len, cs_ip.t0, cs_ip.dt, t0_ref, dt_frame=dt_f)
    valid_fi = (fi >= 0) & ok
    if not valid_fi.any():
        return None, "no_summary_ip"

    f_first_finite = int(fi[valid_fi].min())
    f_last_finite = int(fi[valid_fi].max())
    n_total = f_last_finite + 1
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

    f_ip_start = int(active[0])
    f_ip_end = int(active[-1])
    margin_frames = max(0, int(round(float(margin_s) / dt_f)))

    f_start = max(f_first_finite, f_ip_start - margin_frames)
    f_end = min(f_last_finite, f_ip_end + margin_frames)
    n_live = f_end - f_start + 1
    window_t0 = t0_ref + f_start * dt_f

    grid = compute_window_grid(
        window_t0,
        n_live,
        min_frames=min_frames,
        dt_frame=dt_f,
        t0_ref=t0_ref,
        f_start=f_start,
        f_end=f_end,
        t_ip_start_s=t0_ref + f_ip_start * dt_f,
        t_ip_end_s=t0_ref + (f_ip_end + 1) * dt_f,
    )
    grid["f_ip_start"] = f_ip_start
    grid["f_ip_end"] = f_ip_end
    grid["f_first_finite"] = f_first_finite
    grid["f_last_finite"] = f_last_finite
    return grid, "ok"


plasma_frame_range_5ms = shot_window_span
