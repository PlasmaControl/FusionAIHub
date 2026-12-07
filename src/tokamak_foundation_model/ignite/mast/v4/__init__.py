"""FAIR-MAST v4 (5 ms, 19 modalities / 596 tok/f, 64-ch actuators, <EOS> termination) package."""

from __future__ import annotations

from . import actuators_v4, codecs_v4, frame_cache_v4, timebase_v4
from .actuators_v4 import D_ACT_PACKED_V4, D_ACT_V4
from .timebase_v4 import (
    CANONICAL_MODALITIES_V4,
    DT_FRAME_S,
    ORDERED_SOFT_MODALITIES_V4,
    TOTAL_TOKENS_PER_FRAME_V4,
)

__all__ = [
    "timebase_v4",
    "actuators_v4",
    "codecs_v4",
    "frame_cache_v4",
    "CANONICAL_MODALITIES_V4",
    "ORDERED_SOFT_MODALITIES_V4",
    "TOTAL_TOKENS_PER_FRAME_V4",
    "DT_FRAME_S",
    "D_ACT_V4",
    "D_ACT_PACKED_V4",
]
