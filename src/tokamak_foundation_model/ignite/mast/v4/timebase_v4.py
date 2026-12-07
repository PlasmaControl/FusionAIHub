"""5 ms FAIR-MAST v4 timebase, 19-modality layout (596 tok/f), full L2 splits, and <EOS>/phase labeler."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .. import cache, transform
from ..v3 import timebase as timebase_v3

# ---------------------------------------------------------------------------
# Core 5 ms timebase & path constants
# ---------------------------------------------------------------------------

DT_FRAME_S: float = timebase_v3.DT_FRAME_S                 # 0.005 s (5 ms)
TRAIN_FRAMES: int = timebase_v3.TRAIN_FRAMES               # 80 (400 ms)
EVAL_ROLLOUT_FRAMES: int = timebase_v3.EVAL_ROLLOUT_FRAMES # 100 (500 ms)
MAX_EVAL_FRAMES: int = timebase_v3.MAX_EVAL_FRAMES         # 240 (1.2 s)
K0_SEED_DEFAULT: int = timebase_v3.K0_SEED_DEFAULT         # 20 (100 ms)
N_PREDICT_DEFAULT: int = timebase_v3.N_PREDICT_DEFAULT
MIN_PADDED_FRAMES: int = timebase_v3.MIN_PADDED_FRAMES     # 80

PLASMA_IP_THRESHOLD_A: float = timebase_v3.PLASMA_IP_THRESHOLD_A  # 50 kA
PLASMA_IP_SIGNAL: str = timebase_v3.PLASMA_IP_SIGNAL              # "summary-ip"
SPAN_MARGIN_S: float = timebase_v3.SPAN_MARGIN_S                  # 0.050 s

CACHE_V1_DEFAULT: Path = timebase_v3.CACHE_V1_DEFAULT
TOKAMARK_ZARR_DEFAULT: Path = Path("/models/mast/tokamark/v1")
LEVEL1_DEFAULT: Path = Path("/models/mast/fairmast/level1")
LEVEL1_ACT_DEFAULT: Path = Path("/models/mast/fairmast/level1_act")
LEVEL2_DEFAULT: Path = Path("/models/mast/fairmast/level2")

DEFAULT_V3_CODECS_DIR: Path = timebase_v3.DEFAULT_CODECS_DIR
DEFAULT_V4_ROOT: Path = Path("/models/intermediate/mast/v4_5ms")
DEFAULT_V4_CACHE_DIR: Path = DEFAULT_V4_ROOT / "cache"
DEFAULT_V4_CODECS_DIR: Path = DEFAULT_V4_ROOT / "codecs"

ORDERED_N_BINS: int = timebase_v3.ORDERED_N_BINS            # 256
ORDERED_MISSING_CODE: int = timebase_v3.ORDERED_MISSING_CODE  # 256
ORDERED_VOCAB_SIZE: int = timebase_v3.ORDERED_VOCAB_SIZE    # 257
CAMERA_MISSING_CODE: int = timebase_v3.CAMERA_MISSING_CODE  # 1000
PLACEHOLDER_CODE: int = timebase_v3.PLACEHOLDER_CODE        # 0

# Re-export v3 grid & benchmark helpers
ModalitySpecV4 = timebase_v3.ModalitySpecV3
BenchmarkWindowSpec = timebase_v3.BenchmarkWindowSpec
BENCHMARK_WINDOWS = timebase_v3.BENCHMARK_WINDOWS
ALL_BENCHMARK_TASKS_V4 = timebase_v3.ALL_BENCHMARK_TASKS_V3
sample_times = timebase_v3.sample_times
map_timestamps_to_frames = timebase_v3.map_timestamps_to_frames
sample_frame_index = timebase_v3.sample_frame_index
compute_window_grid = timebase_v3.compute_window_grid

# ---------------------------------------------------------------------------
# Canonical 19-modality FAIR-MAST v4 contract (596 tokens/frame, exact order)
# ---------------------------------------------------------------------------

V3_REUSED_FASTTS_MODALITIES: tuple[str, ...] = ("dalpha", "sxr_upper", "sxr_lower")
V4_NEW_FASTTS_MODALITIES: tuple[str, ...] = ("sxr_tangential",)
MIRNOV_MODALITIES_V4: tuple[str, ...] = ("mirnov_omv", "mirnov_cc")
FASTTS_MODALITIES_V4: tuple[str, ...] = V3_REUSED_FASTTS_MODALITIES + V4_NEW_FASTTS_MODALITIES

V4_TIER1_FIXED_MODALITIES: tuple[str, ...] = (
    "sxr_level_stats",
    "bolometer",
    "summary_extra",
    "eq_profiles",
    "cxrs",
)

ORDERED_SOFT_MODALITIES_V4: tuple[str, ...] = (
    *timebase_v3.ORDERED_SOFT_MODALITIES,
    *V4_TIER1_FIXED_MODALITIES,
)

CANONICAL_MODALITIES_V4: tuple[ModalitySpecV4, ...] = (
    # --- 13 v3 modalities (527 tok/f, exact same order & shapes) ---
    *timebase_v3.CANONICAL_MODALITIES_V3,
    # --- 6 new Tier-1 FAIR-MAST v4 modalities (+69 tok/f -> 596 tok/f) ---
    ModalitySpecV4("sxr_tangential", "fastts", 10, 1000, missing_code=None, ordered_soft=False),
    ModalitySpecV4(
        "sxr_level_stats",
        "slowts",
        4,
        ORDERED_VOCAB_SIZE,
        missing_code=ORDERED_MISSING_CODE,
        ordered_soft=True,
    ),
    ModalitySpecV4(
        "bolometer",
        "slowts",
        9,
        ORDERED_VOCAB_SIZE,
        missing_code=ORDERED_MISSING_CODE,
        ordered_soft=True,
    ),
    ModalitySpecV4(
        "summary_extra",
        "slowts",
        10,
        ORDERED_VOCAB_SIZE,
        missing_code=ORDERED_MISSING_CODE,
        ordered_soft=True,
    ),
    ModalitySpecV4(
        "eq_profiles",
        "slowts",
        20,
        ORDERED_VOCAB_SIZE,
        missing_code=ORDERED_MISSING_CODE,
        ordered_soft=True,
    ),
    ModalitySpecV4(
        "cxrs",
        "slowts",
        16,
        ORDERED_VOCAB_SIZE,
        missing_code=ORDERED_MISSING_CODE,
        ordered_soft=True,
    ),
)

TOTAL_TOKENS_PER_FRAME_V4: int = sum(m.n_tok for m in CANONICAL_MODALITIES_V4)  # 596
MODALITY_SPEC_MAP_V4: dict[str, ModalitySpecV4] = {m.name: m for m in CANONICAL_MODALITIES_V4}
MODALITY_MISSING_CODES_V4: dict[str, int | None] = {
    m.name: m.missing_code for m in CANONICAL_MODALITIES_V4
}

# ---------------------------------------------------------------------------
# Shot <EOS> & 7-class plasma phase constants (shot_eos_termination_design.md)
# ---------------------------------------------------------------------------

PHASE_PRE_BREAKDOWN: int = 0
PHASE_RAMPUP: int = 1
PHASE_FLATTOP: int = 2
PHASE_RAMPDOWN: int = 3
PHASE_QUENCH: int = 4
PHASE_POST_SHOT_BUFFER: int = 5
PHASE_EOS: int = 6
NUM_PHASES_V4: int = 7

PHASE_NAMES_V4: tuple[str, ...] = (
    "PRE_BREAKDOWN",
    "RAMPUP",
    "FLATTOP",
    "RAMPDOWN",
    "QUENCH",
    "POST_SHOT_BUFFER",
    "EOS",
)

HAZARD_ALIVE: int = 0
HAZARD_NORMAL_EOS: int = 1
HAZARD_DISRUPT_EOS: int = 2
NUM_HAZARD_CLASSES_V4: int = 3

TTD_HORIZONS_MS_V4: tuple[int, ...] = (25, 50, 100)
TTD_HORIZONS_FRAMES_V4: tuple[int, ...] = (5, 10, 20)

MAST_I_MIN_ZERO_A: float = 20_000.0        # 20 kA floor for plasma-end zero crossing
MAST_I_ZERO_FRAC: float = 0.05             # max(20 kA, 0.05 * Ip_peak)
MAST_ZERO_HOLD_FRAMES: int = 2             # >= 10 ms (2 frames) below I_zero
MAST_POST_QUENCH_BUFFER_S: float = 0.030   # +30 ms (6 frames) post-zero buffer before EOS
MAST_POST_QUENCH_BUFFER_FRAMES: int = 6
MAST_MIN_POST_ZERO_CONFIRM_S: float = 0.015  # < 15 ms after t_zero -> truncated_record
MAST_DISRUPT_DIP_DT_MA_S: float = 15.0     # 15 MA/s current-quench rate threshold
MAST_DISRUPT_PRE_CQ_FRAC: float = 0.65     # Ip_pre_cq / Ip_peak >= 0.65 -> disruption_cq
MAST_EOS_ABSORB_SUPERVISED_FRAMES: int = 2  # Cap hazard loss to first 2 EOS frames


# ---------------------------------------------------------------------------
# Full FAIR-MAST L2 Cohort Splits (11,573 shots; exact TokaMark val & test!)
# ---------------------------------------------------------------------------


def discover_level2_shots(level2_dir: Path | str = LEVEL2_DEFAULT) -> list[int]:
    """Return sorted integer shot IDs present as ``<shot>.zarr`` under ``level2_dir``."""
    root = Path(level2_dir)
    if not root.is_dir():
        return []
    shots: list[int] = []
    for p in root.iterdir():
        if p.suffix == ".zarr" and p.stem.isdigit() and p.is_dir():
            shots.append(int(p.stem))
    return sorted(shots)


def load_splits_v4(
    cache_dir_or_json: Path | str | None = None,
    *,
    level2_dir: Path | str | None = LEVEL2_DEFAULT,
    include_extra_l2: bool = True,
) -> dict[str, list[int]]:
    """Load v4 train/val/test splits: exact TokaMark val/test + extra FAIR-MAST L2 in train.

    Guarantees:
      - ``val`` and ``test`` are 100% identical to TokaMark's frozen splits (1,115 / 1,110).
      - All extra FAIR-MAST L2 shots (``L2 \\ (tm_train | tm_val | tm_test)``, +385 shots)
        are added strictly to ``train`` (8,963 + 385 = 9,348; total = 11,573).
      - Hard assertions enforce zero overlap across train/val/test.
    """
    # If caller explicitly passed a v4 splits.json file, load it directly (still verify disjointness)
    if cache_dir_or_json is not None:
        p = Path(cache_dir_or_json)
        cand = p if p.suffix == ".json" else p / "splits.json"
        if cand.is_file() and not include_extra_l2:
            return timebase_v3.load_splits(cand)

    base = timebase_v3.load_splits(cache_dir_or_json)
    tm_train = set(base["train"])
    tm_val = set(base["val"])
    tm_test = set(base["test"])

    if include_extra_l2 and level2_dir is not None:
        l2_shots = set(discover_level2_shots(level2_dir))
        extra_l2 = l2_shots - (tm_train | tm_val | tm_test)
        train_all = sorted(tm_train | extra_l2)
    else:
        train_all = sorted(tm_train)

    splits = {
        "train": train_all,
        "val": sorted(tm_val),
        "test": sorted(tm_test),
    }

    s_tr = set(splits["train"])
    s_va = set(splits["val"])
    s_te = set(splits["test"])
    if s_tr & s_va:
        raise ValueError(f"v4 splits overlap train & val: {len(s_tr & s_va)}")
    if s_te & (s_tr | s_va):
        raise ValueError(f"v4 splits overlap test with train/val: {len(s_te & (s_tr | s_va))}")
    return splits


# ---------------------------------------------------------------------------
# 5 ms shot window span (supports both cache/v1 H5 and L2/TokaMark Zarr)
# ---------------------------------------------------------------------------


def _bin_1d_to_frames(
    ts: np.ndarray,
    vals: np.ndarray,
    t0_ref: float,
    dt_frame: float,
) -> tuple[np.ndarray, np.ndarray, int, int] | None:
    """Bin 1D physical series onto 5 ms frames relative to ``t0_ref``."""
    t = np.asarray(ts, dtype=np.float64).reshape(-1)
    v = np.asarray(vals, dtype=np.float64).reshape(-1)
    if t.size == 0 or t.size != v.size:
        return None
    fi = map_timestamps_to_frames(t, t0_ref, dt_frame=dt_frame)
    ok = np.isfinite(t) & np.isfinite(v) & (fi >= 0)
    if not ok.any():
        return None
    f_first = int(fi[ok].min())
    f_last = int(fi[ok].max())
    n_total = f_last + 1
    sums = np.zeros(n_total, dtype=np.float64)
    counts = np.zeros(n_total, dtype=np.int64)
    np.add.at(sums, fi[ok], v[ok])
    np.add.at(counts, fi[ok], 1)
    has = counts > 0
    means = np.divide(sums, counts, out=np.full(n_total, np.nan, dtype=np.float64), where=has)
    return means, has, f_first, f_last


def shot_window_span_from_ip_series(
    ip_times_s: np.ndarray,
    ip_phys_a: np.ndarray,
    *,
    ip_threshold_a: float = PLASMA_IP_THRESHOLD_A,
    margin_s: float = SPAN_MARGIN_S,
    dt_frame: float = DT_FRAME_S,
    min_frames: int = MIN_PADDED_FRAMES,
) -> tuple[dict[str, Any] | None, str]:
    """Compute the 5 ms plasma+ramp span directly from explicit ``(time_s, ip_phys_a)`` arrays.

    Also attaches ``ip_frame_means`` (``(n_live,)`` float64, A) and ``t_last_finite_s``
    so :func:`label_shot_termination_v4` can label the exact same trace.
    """
    t = np.asarray(ip_times_s, dtype=np.float64).reshape(-1)
    v = np.asarray(ip_phys_a, dtype=np.float64).reshape(-1)
    if t.size == 0 or t.size != v.size:
        return None, "no_summary_ip"
    fin = np.isfinite(t) & np.isfinite(v)
    if not fin.any():
        return None, "no_summary_ip"

    dt_f = float(dt_frame)
    t0_ref = float(t[fin][0])
    # Snap t0_ref to match v3's convention when uniform dt is used
    binned = _bin_1d_to_frames(t, v, t0_ref, dt_f)
    if binned is None:
        return None, "no_summary_ip"
    means, has, f_first_finite, f_last_finite = binned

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
    grid["ip_frame_means"] = means[f_start : f_end + 1].copy()
    grid["t_last_finite_s"] = float(t[fin][-1])
    return grid, "ok"


def shot_window_span_v4(
    shot_data: Mapping[str, cache.CachedSignal | None],
    ip_stats: transform.ChannelStats | None,
    *,
    ip_threshold_a: float = PLASMA_IP_THRESHOLD_A,
    margin_s: float = SPAN_MARGIN_S,
    dt_frame: float = DT_FRAME_S,
    min_frames: int = MIN_PADDED_FRAMES,
) -> tuple[dict[str, Any] | None, str]:
    """Compute the 5 ms plasma+ramp span for a v4 shot (exact match with v3 + ``ip_frame_means``)."""
    cs_ip = shot_data.get(PLASMA_IP_SIGNAL)
    if cs_ip is None or cs_ip.values.shape[-1] == 0:
        return None, "no_summary_ip"
    t_len = int(cs_ip.values.shape[-1])
    if ip_stats is not None:
        ip_phys = transform.to_physical(cs_ip.values, ip_stats).reshape(-1, t_len)[0]
    else:
        ip_phys = np.asarray(cs_ip.values, dtype=np.float64).reshape(-1, t_len)[0]

    ok = np.isfinite(ip_phys)
    if not ok.any():
        return None, "no_summary_ip"

    # Match v3's exact t0_ref = cs_ip.t0 and sample_times convention
    dt_f = float(dt_frame)
    t0_ref = float(cs_ip.t0)
    ts = sample_times(t_len, cs_ip.t0, cs_ip.dt)
    binned = _bin_1d_to_frames(ts, ip_phys, t0_ref, dt_f)
    if binned is None:
        return None, "no_summary_ip"
    means, has, f_first_finite, f_last_finite = binned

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
    grid["ip_frame_means"] = means[f_start : f_end + 1].copy()
    grid["t_last_finite_s"] = float(ts[ok][-1])
    return grid, "ok"


# ---------------------------------------------------------------------------
# Deterministic Ground-Truth Shot <EOS> & 7-Class Phase Labeler
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ShotTerminationLabels:
    """Per-frame 7-class plasma phase, competing-risk <EOS> hazard, and 3-horizon TTD labels."""

    phase_id: torch.Tensor       # int8 (F_pad,) in [0, 6]
    hazard_target: torch.Tensor  # int8 (F_pad,) in {0: alive, 1: normal_eos, 2: disrupt_eos}
    hazard_mask: torch.Tensor    # bool (F_pad,) True where hazard loss applies
    ttd_targets: torch.Tensor    # int8 (F_pad, 3) for H in (25, 50, 100) ms
    metadata: dict[str, Any]     # JSON-serializable shot-level summary


def label_shot_termination_v4(
    ip_frame_means: np.ndarray,
    *,
    window_t0: float,
    n_live: int,
    padded_frames: int,
    dt_frame: float = DT_FRAME_S,
    ip_active_a: float = PLASMA_IP_THRESHOLD_A,
    ip_min_zero_a: float = MAST_I_MIN_ZERO_A,
    ip_zero_frac: float = MAST_I_ZERO_FRAC,
    zero_hold_frames: int = MAST_ZERO_HOLD_FRAMES,
    post_quench_buffer_s: float = MAST_POST_QUENCH_BUFFER_S,
    min_post_zero_confirm_s: float = MAST_MIN_POST_ZERO_CONFIRM_S,
    disrupt_dip_dt_ma_s: float = MAST_DISRUPT_DIP_DT_MA_S,
    disrupt_pre_cq_frac: float = MAST_DISRUPT_PRE_CQ_FRAC,
    eos_absorb_frames: int = MAST_EOS_ABSORB_SUPERVISED_FRAMES,
) -> ShotTerminationLabels:
    """Compute 7-class ``phase_id``, competing-risk ``<EOS>`` hazard, and 3-horizon TTD labels.

    Implements ``shot_eos_termination_design.md`` Section 3.1:
      - ``I_zero = max(20 kA, 0.05 * Ip_peak)``
      - ``f_zero``: first frame after ``f_peak`` where ``|Ip| < I_zero`` for ``>= 2`` consecutive frames.
      - ``post_quench_buffer``: ``+30 ms`` (6 frames) after ``f_zero`` before ``EOS``.
      - ``truncated_record`` (``censored = True``): recording ends while ``|Ip| >= I_zero``
        OR ``(n_live - 1 - f_zero) * dt_frame < 15 ms`` -> right-censored (no EOS label!).
      - ``disruption_cq`` (``event_type = 2``): non-truncated AND ``max(|dIp/dt|_5ms) >= 15 MA/s``
        during terminal collapse AND ``Ip_pre_cq / Ip_peak >= 0.65``.
      - ``normal_termination`` (``event_type = 1``): non-truncated otherwise (smooth rampdown or
        rampdown below ``0.65 * Ip_peak`` before terminal quench).
    """
    n_l = int(n_live)
    f_pad = max(int(padded_frames), n_l)
    dt_f = float(dt_frame)
    ip_raw = np.asarray(ip_frame_means, dtype=np.float64).reshape(-1)
    if ip_raw.size < n_l:
        pad_tail = np.full(n_l - ip_raw.size, np.nan, dtype=np.float64)
        ip_raw = np.concatenate([ip_raw, pad_tail])
    else:
        ip_raw = ip_raw[:n_l]

    abs_ip = np.abs(ip_raw)
    fin = np.isfinite(abs_ip)

    phase = np.zeros(f_pad, dtype=np.int8)
    haz_tgt = np.zeros(f_pad, dtype=np.int8)
    haz_mask = np.zeros(f_pad, dtype=bool)
    ttd = np.zeros((f_pad, len(TTD_HORIZONS_FRAMES_V4)), dtype=np.int8)

    if not fin.any():
        meta = {
            "regime": "truncated_record",
            "event_type": HAZARD_ALIVE,
            "censored": True,
            "t_zero_s": None,
            "t_eos_s": None,
            "t_cq_s": None,
            "f_zero": None,
            "f_eos": None,
            "f_cq": None,
            "ip_peak_a": 0.0,
            "max_dip_dt_ma_s": 0.0,
            "ip_pre_cq_frac": 0.0,
        }
        return ShotTerminationLabels(
            phase_id=torch.from_numpy(phase),
            hazard_target=torch.from_numpy(haz_tgt),
            hazard_mask=torch.from_numpy(haz_mask),
            ttd_targets=torch.from_numpy(ttd),
            metadata=meta,
        )

    # Interpolate tiny internal NaNs linearly for monotonic phase/derivative detection
    idx_all = np.arange(n_l, dtype=np.float64)
    abs_ip_interp = np.interp(idx_all, idx_all[fin], abs_ip[fin])

    f_peak = int(np.argmax(abs_ip_interp))
    ip_peak = float(abs_ip_interp[f_peak])
    i_zero = max(float(ip_min_zero_a), float(ip_zero_frac) * ip_peak)

    # Active 50 kA bounds
    active_idx = np.flatnonzero(abs_ip_interp >= float(ip_active_a))
    f_active_start = int(active_idx[0]) if active_idx.size > 0 else 0

    # Flattop bounds: >= 0.85 * Ip_peak
    ft_idx = np.flatnonzero(abs_ip_interp >= 0.85 * ip_peak)
    if ft_idx.size > 0:
        f_ft_start = int(ft_idx[0])
        f_ft_end = int(ft_idx[-1])
    else:
        f_ft_start = f_peak
        f_ft_end = f_peak

    # Find f_zero: first frame > f_peak where |Ip| < i_zero for >= zero_hold_frames consecutive frames
    hold = max(1, int(zero_hold_frames))
    f_zero: int | None = None
    below = abs_ip_interp < i_zero
    for f in range(f_peak + 1, n_l):
        end_h = min(n_l, f + hold)
        if end_h - f >= hold and bool(below[f:end_h].all()):
            f_zero = f
            break

    # Right-censoring check (truncated_record)
    buf_frames = max(1, int(round(float(post_quench_buffer_s) / dt_f)))
    min_confirm_frames = max(1, int(round(float(min_post_zero_confirm_s) / dt_f)))

    if (
        f_zero is None
        or float(abs_ip_interp[n_l - 1]) >= i_zero
        or (n_l - 1 - f_zero) < min_confirm_frames
    ):
        censored = True
        regime = "truncated_record"
        event_type = HAZARD_ALIVE
        f_eos: int | None = None
        f_cq: int | None = None
        max_dip_dt_ma_s = 0.0
        ip_pre_cq_frac = 0.0
    else:
        censored = False
        f_eos = min(n_l, f_zero + buf_frames)
        # Inspect 5 ms downward d|Ip|/dt between f_ft_end (or f_peak) and f_zero
        dip_dt_ma_s = np.zeros(n_l, dtype=np.float64)
        if n_l > 1:
            # Positive values mean |Ip| is dropping
            dip_dt_ma_s[1:] = -(abs_ip_interp[1:] - abs_ip_interp[:-1]) / (dt_f * 1e6)

        # Look for terminal quench window in [max(f_peak, f_zero - 20), f_zero]
        search_lo = max(f_peak, f_zero - 20)
        seg_dip = dip_dt_ma_s[search_lo : f_zero + 1]
        if seg_dip.size > 0:
            rel_max = int(np.argmax(seg_dip))
            max_dip_dt_ma_s = float(seg_dip[rel_max])
        else:
            max_dip_dt_ma_s = 0.0

        # Find first frame in terminal window where drop rate >= threshold
        cq_candidates = np.flatnonzero(dip_dt_ma_s[search_lo : f_zero + 1] >= float(disrupt_dip_dt_ma_s))
        if cq_candidates.size > 0:
            f_cq_cand = int(search_lo + cq_candidates[0])
            # Pre-CQ current is |Ip| at the frame immediately before CQ onset
            f_pre = max(f_peak, f_cq_cand - 1)
            ip_pre_cq_frac = float(abs_ip_interp[f_pre]) / max(ip_peak, 1.0)
            f_cq = f_cq_cand
        else:
            ip_pre_cq_frac = 0.0
            f_cq = None

        if (
            f_cq is not None
            and max_dip_dt_ma_s >= float(disrupt_dip_dt_ma_s)
            and ip_pre_cq_frac >= float(disrupt_pre_cq_frac)
        ):
            regime = "disruption_cq"
            event_type = HAZARD_DISRUPT_EOS
        else:
            regime = "normal_termination"
            event_type = HAZARD_NORMAL_EOS

    # Assign 7-class phase_id on [0, n_live)
    for f in range(n_l):
        if f < f_active_start:
            phase[f] = PHASE_PRE_BREAKDOWN
        elif f < f_ft_start:
            phase[f] = PHASE_RAMPUP
        elif f <= f_ft_end:
            phase[f] = PHASE_FLATTOP
        elif f_zero is not None and f >= f_zero:
            if not censored and f_eos is not None and f >= f_eos:
                phase[f] = PHASE_EOS
            else:
                phase[f] = PHASE_POST_SHOT_BUFFER
        elif f_cq is not None and f >= f_cq:
            phase[f] = PHASE_QUENCH
        else:
            phase[f] = PHASE_RAMPDOWN

    # Padded tail frames stay in valid [0, 6] range (masked out by `live` during training)
    if n_l < f_pad:
        phase[n_l:] = PHASE_EOS if not censored else phase[n_l - 1]

    # Competing-risk hazard target & mask
    if censored:
        # Exact right-censoring: all live frames survived (0), no EOS penalty past t_last
        haz_tgt[:n_l] = HAZARD_ALIVE
        haz_mask[:n_l] = True
    else:
        assert f_eos is not None
        # Frames < f_eos: alive (0), supervised
        f_eos_clamped = min(n_l, f_eos)
        haz_tgt[:f_eos_clamped] = HAZARD_ALIVE
        haz_mask[:f_eos_clamped] = True
        # Frames >= f_eos: event_type (1 or 2), supervise first eos_absorb_frames frames only
        if f_eos_clamped < n_l:
            haz_tgt[f_eos_clamped:n_l] = int(event_type)
            sup_end = min(n_l, f_eos_clamped + max(1, int(eos_absorb_frames)))
            haz_mask[f_eos_clamped:sup_end] = True

    # 3-horizon disruption warning targets: I[disruption_cq and t_cq in (t, t + H]]
    if regime == "disruption_cq" and f_cq is not None:
        for h_idx, h_frames in enumerate(TTD_HORIZONS_FRAMES_V4):
            lo_f = max(0, f_cq - h_frames)
            hi_f = min(n_l, f_cq)
            if lo_f < hi_f:
                ttd[lo_f:hi_f, h_idx] = 1

    meta = {
        "regime": regime,
        "event_type": int(event_type),
        "censored": bool(censored),
        "t_zero_s": (float(window_t0) + f_zero * dt_f) if f_zero is not None else None,
        "t_eos_s": (float(window_t0) + f_eos * dt_f) if f_eos is not None else None,
        "t_cq_s": (float(window_t0) + f_cq * dt_f) if f_cq is not None else None,
        "f_zero": f_zero,
        "f_eos": f_eos,
        "f_cq": f_cq,
        "ip_peak_a": float(ip_peak),
        "max_dip_dt_ma_s": float(max_dip_dt_ma_s),
        "ip_pre_cq_frac": float(ip_pre_cq_frac),
    }
    return ShotTerminationLabels(
        phase_id=torch.from_numpy(phase),
        hazard_target=torch.from_numpy(haz_tgt),
        hazard_mask=torch.from_numpy(haz_mask),
        ttd_targets=torch.from_numpy(ttd),
        metadata=meta,
    )
