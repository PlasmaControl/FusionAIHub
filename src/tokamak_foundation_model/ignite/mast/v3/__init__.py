"""IGNITE MAST v3 (5 ms native cadence, Ordered-256 soft two-bin, 527 tokens/frame, 13 modalities)."""

from __future__ import annotations

import importlib
from types import ModuleType

from . import timebase
from .timebase import (
    BENCHMARK_WINDOWS,
    CANONICAL_MODALITIES_V3,
    DEFAULT_CACHE_DIR,
    DEFAULT_CODECS_DIR,
    DEFAULT_V3_ROOT,
    DT_FRAME_S,
    EVAL_ROLLOUT_FRAMES,
    MAX_EVAL_FRAMES,
    ORDERED_MISSING_CODE,
    ORDERED_N_BINS,
    ORDERED_SOFT_MODALITIES,
    ORDERED_VOCAB_SIZE,
    TOTAL_TOKENS_PER_FRAME_V3,
    TRAIN_FRAMES,
)

_LAZY_SUBMODULES: frozenset[str] = frozenset(
    {
        "actuators",
        "benchmark_v3",
        "camera_metrics",
        "curate_v3",
        "dynamics_v3",
        "eval_v3",
        "fastts_data_v3",
        "fixed_codecs",
        "frame_cache",
        "group5_tasks",
        "mirnov_data_v3",
        "mse_critique_metrics",
        "phase_a_codecs",
    }
)


def __getattr__(name: str) -> ModuleType:
    if name in _LAZY_SUBMODULES:
        mod = importlib.import_module(f".{name}", __name__)
        globals()[name] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "BENCHMARK_WINDOWS",
    "CANONICAL_MODALITIES_V3",
    "DEFAULT_CACHE_DIR",
    "DEFAULT_CODECS_DIR",
    "DEFAULT_V3_ROOT",
    "DT_FRAME_S",
    "EVAL_ROLLOUT_FRAMES",
    "MAX_EVAL_FRAMES",
    "ORDERED_MISSING_CODE",
    "ORDERED_N_BINS",
    "ORDERED_SOFT_MODALITIES",
    "ORDERED_VOCAB_SIZE",
    "TOTAL_TOKENS_PER_FRAME_V3",
    "TRAIN_FRAMES",
    "actuators",
    "curate_v3",
    "fastts_data_v3",
    "fixed_codecs",
    "frame_cache",
    "group5_tasks",
    "mirnov_data_v3",
    "phase_a_codecs",
    "timebase",
]
