"""Standalone 25 ms grouped output codec for the 5 TokaMark actuator signals (32 tok/frame, vocab 65)."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .. import cache, registry, tasks, transform
from ..tokenizers.grid import GridSet, fit_ranges
from . import fixed_codecs, frame_cache, timebase

ACTUATORS_OUT_NAME: str = "actuators_out"
ACTUATORS_OUT_KT: int = 4
ACTUATORS_OUT_N_CHANNELS: int = 8
ACTUATORS_OUT_N_TOK: int = 32
ACTUATORS_OUT_VOCAB_SIZE: int = fixed_codecs.FIXED_VOCAB_SIZE
ACTUATORS_OUT_N_BINS: int = fixed_codecs.FIXED_N_BINS
ACTUATORS_OUT_MISSING_CODE: int = fixed_codecs.FIXED_MISSING_CODE

ACTUATORS_OUT_SIGNALS: tuple[str, ...] = (
    "gas_injection-total_injected",
    "pf_active-coil_voltage",
    "pulse_schedule-i_plasma",
    "pulse_schedule-n_e_line",
    "summary-power_nbi",
)

DEFAULT_CODEC_NPZ: Path = frame_cache.DEFAULT_CODECS_DIR / "actuators_out_codec.npz"
DEFAULT_CODEC_JSON: Path = frame_cache.DEFAULT_CODECS_DIR / "actuators_out_codec.json"

_ACTUATOR_OUT_FALLBACK_SPECS_RAW: tuple[tuple[str, float, tuple[int, ...], float, float], ...] = (
    ("gas_injection-total_injected", 0.00025, (1,), 2.5557462531166133e21, 2.4589860072127123e21),
    ("pf_active-coil_voltage", 0.00025, (4,), -6.899173983623492, 3117.527841332377),
    ("pulse_schedule-i_plasma", 0.00025, (1,), 449782.83710457315, 278745.78066207125),
    ("pulse_schedule-n_e_line", 0.00025, (1,), 5.323589359075329e19, 5.5043363108862304e19),
    ("summary-power_nbi", 0.00025, (1,), 742919.45701256, 1122127.9659464937),
)


def _actuator_signal_specs_map() -> dict[str, tasks.SignalSpec]:
    try:
        all_map = {s.name: s for s in registry.all_signals()}
        if all(sig in all_map for sig in ACTUATORS_OUT_SIGNALS):
            return {sig: all_map[sig] for sig in ACTUATORS_OUT_SIGNALS}
    except ImportError:
        pass
    return {
        name: tasks.SignalSpec(name, dt, shape, mean, std)
        for name, dt, shape, mean, std in _ACTUATOR_OUT_FALLBACK_SPECS_RAW
    }


def _resolve_codec_paths(path_or_dir: Path | str) -> tuple[Path, Path]:
    p = Path(path_or_dir)
    if p.suffix in (".npz", ".json"):
        return p.with_suffix(".npz"), p.with_suffix(".json")
    return p / "actuators_out_codec.npz", p / "actuators_out_codec.json"


def fit_actuators_out_codec(
    train_shots: Sequence[int | str],
    *,
    val_shots: Sequence[int | str] = (),
    test_shots: Sequence[int | str] = (),
    cache_v1_dir: Path | str = timebase.CACHE_V1_DEFAULT,
    max_shots: int = 2500,
    seed: int = 0,
    k_t: int = ACTUATORS_OUT_KT,
    n_bins: int = ACTUATORS_OUT_N_BINS,
    margin: float = 0.05,
    asinh_domain: str = "compressed",
) -> fixed_codecs.GroupedFrameDCTCodec:
    """Fit the 32-token ``actuators_out`` grouped 25 ms DCT codec causally on ``train_shots``.

    Uses a uniformly seeded random subset across all ``train_shots`` (avoiding early-shot bias
    where ``gas_injection-total_injected`` is absent) and enforces zero overlap with
    ``val_shots`` / ``test_shots``.
    """
    train_sorted = sorted({int(s) for s in train_shots})
    forbidden = {int(s) for s in val_shots} | {int(s) for s in test_shots}
    overlap = set(train_sorted) & forbidden
    if overlap:
        raise ValueError(
            f"fit_actuators_out_codec: train_shots overlaps val/test on {len(overlap)} shots"
        )
    if not train_sorted:
        raise ValueError("fit_actuators_out_codec: train_shots cannot be empty")

    if max_shots > 0 and len(train_sorted) > int(max_shots):
        rng = np.random.default_rng(int(seed))
        shots_sel = sorted(
            int(s) for s in rng.choice(train_sorted, size=int(max_shots), replace=False)
        )
    else:
        shots_sel = train_sorted

    v1_root = Path(cache_v1_dir)
    all_stats = transform.load_stats(v1_root / "stats.npz")
    specs_map = _actuator_signal_specs_map()
    ip_stats = all_stats[timebase.PLASMA_IP_SIGNAL]

    sig_specs = tuple(specs_map[s] for s in ACTUATORS_OUT_SIGNALS)
    k_per_signal = {s: int(k_t) for s in ACTUATORS_OUT_SIGNALS}
    domains = {
        s: fixed_codecs._resolve_signal_domain(all_stats[s], asinh_domain)
        for s in ACTUATORS_OUT_SIGNALS
    }
    n_tok = sum(int(np.prod(sp.values_shape)) * int(k_t) for sp in sig_specs)

    read_names = list(ACTUATORS_OUT_SIGNALS)
    if timebase.PLASMA_IP_SIGNAL not in read_names:
        read_names.append(timebase.PLASMA_IP_SIGNAL)

    dct_samples: list[np.ndarray] = []
    n_shots_used = 0
    for shot in shots_sel:
        h5_path = v1_root / "shots" / f"{shot}.h5"
        if not h5_path.is_file():
            continue
        sd = cache.read_shot(h5_path, read_names)
        grid, _ = timebase.plasma_frame_range_25ms(sd, ip_stats)
        if grid is None:
            continue
        w_t0 = float(grid["window_t0"])
        n_live = int(grid["n_live_frames"])
        mat = np.full((n_live, n_tok), np.nan, dtype=np.float64)
        off = 0
        for sp in sig_specs:
            n_ch = int(np.prod(sp.values_shape))
            n_t = n_ch * int(k_t)
            cs = sd.get(sp.name)
            if cs is not None and cs.values.shape[-1] > 0:
                u = fixed_codecs._domain_from_model(
                    cs.values, all_stats[sp.name], sp, domains[sp.name]
                ).reshape(n_ch, -1)
                fi = timebase.sample_frame_index(u.shape[1], cs.t0, cs.dt, w_t0)
                mat[:, off : off + n_t] = fixed_codecs._dct_25ms(u, fi, n_live, int(k_t)).reshape(
                    n_live, n_t
                )
            off += n_t
        if np.isfinite(mat).any():
            dct_samples.append(mat)
            n_shots_used += 1

    if not dct_samples:
        raise RuntimeError("fit_actuators_out_codec: no valid training plasma windows loaded")

    stacked = np.concatenate(dct_samples, axis=0)
    lo, hi, width = fit_ranges(stacked[:, :, None], margin=float(margin))
    if not (np.isfinite(lo).all() and np.isfinite(hi).all() and np.isfinite(width).all()):
        raise RuntimeError("fit_actuators_out_codec: some token positions had zero finite samples")
    grids = GridSet(lo, hi, width, n_bins=int(n_bins))

    return fixed_codecs.GroupedFrameDCTCodec(
        name=ACTUATORS_OUT_NAME,
        signals=sig_specs,
        stats={s: all_stats[s] for s in ACTUATORS_OUT_SIGNALS},
        k_per_signal=k_per_signal,
        domains=domains,
        grids=grids,
    )


def save_actuators_out_codec(
    codec: fixed_codecs.GroupedFrameDCTCodec,
    out_path_or_dir: Path | str = DEFAULT_CODEC_NPZ,
    *,
    metadata: Mapping[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Save ``actuators_out_codec.{npz,json}`` atomically via PID-tagged temp files + ``os.replace``."""
    npz_path, json_path = _resolve_codec_paths(out_path_or_dir)
    npz_path.parent.mkdir(parents=True, exist_ok=True)

    arrays: dict[str, np.ndarray] = {
        "grid_lo": np.asarray(codec.grids.lo, dtype=np.float64),
        "grid_hi": np.asarray(codec.grids.hi, dtype=np.float64),
        "grid_width": np.asarray(codec.grids.width, dtype=np.float64),
    }
    for s in codec.signals:
        st = codec.stats[s.name]
        arrays[f"st::{s.name}::compress"] = np.array(st.compress)
        arrays[f"st::{s.name}::scale"] = np.asarray(st.scale, dtype=np.float64)
        arrays[f"st::{s.name}::mean"] = np.asarray(st.mean, dtype=np.float64)
        arrays[f"st::{s.name}::std"] = np.asarray(st.std, dtype=np.float64)

    meta: dict[str, Any] = {
        "group": codec.name,
        "kind": "frame_dct",
        "vocab_size": int(codec.codebook_size),
        "n_bins": int(codec.grids.n_bins),
        "missing_code": int(codec.missing_code),
        "n_tok": int(codec.n_tok),
        "signals": [s.name for s in codec.signals],
        "k_per_signal": {str(k): int(v) for k, v in codec.k_per_signal.items()},
        "domains": dict(codec.domains),
    }
    if metadata:
        meta.update({str(k): v for k, v in metadata.items()})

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


def load_actuators_out_codec(
    path_or_dir: Path | str = DEFAULT_CODEC_NPZ,
) -> fixed_codecs.GroupedFrameDCTCodec:
    """Load saved ``actuators_out`` :class:`GroupedFrameDCTCodec` from ``actuators_out_codec.{npz,json}``."""
    npz_path, json_path = _resolve_codec_paths(path_or_dir)
    if not json_path.is_file():
        raise FileNotFoundError(f"actuators_out metadata not found: {json_path}")
    if not npz_path.is_file():
        raise FileNotFoundError(f"actuators_out weights not found: {npz_path}")

    meta = json.loads(json_path.read_text(encoding="utf-8"))
    n_bins = int(meta.get("n_bins", ACTUATORS_OUT_N_BINS))
    specs_map = _actuator_signal_specs_map()
    sigs = tuple(specs_map[str(sn)] for sn in meta["signals"])

    with np.load(npz_path, allow_pickle=False) as z:
        grids = GridSet(
            np.asarray(z["grid_lo"], dtype=np.float64),
            np.asarray(z["grid_hi"], dtype=np.float64),
            np.asarray(z["grid_width"], dtype=np.float64),
            n_bins=n_bins,
        )
        stats_map = {
            s.name: transform.ChannelStats(
                str(z[f"st::{s.name}::compress"]),
                np.asarray(z[f"st::{s.name}::scale"], dtype=np.float64),
                np.asarray(z[f"st::{s.name}::mean"], dtype=np.float64),
                np.asarray(z[f"st::{s.name}::std"], dtype=np.float64),
            )
            for s in sigs
        }

    return fixed_codecs.GroupedFrameDCTCodec(
        name=str(meta.get("group", ACTUATORS_OUT_NAME)),
        signals=sigs,
        stats=stats_map,
        k_per_signal={str(k): int(v) for k, v in meta["k_per_signal"].items()},
        domains={str(k): str(v) for k, v in meta["domains"].items()},
        grids=grids,
    )


def encode_actuators_out_shot(
    codec: fixed_codecs.GroupedFrameDCTCodec,
    h5_path: Path | str,
    window_t0: float,
    n_live_frames: int,
    *,
    padded_frames: int = timebase.MAX_FRAMES,
    dt_frame: float = timebase.DT_FRAME_S,
) -> tuple[torch.Tensor, bool]:
    """Encode one shot's ``actuators_out`` codes ``int32 (padded_frames, 32)`` from ``cache/v1`` H5."""
    p = Path(h5_path)
    if not p.is_file():
        f_pad = max(int(padded_frames), int(n_live_frames))
        codes = torch.full(
            (f_pad, codec.n_tok), fixed_codecs.PLACEHOLDER_CODE, dtype=torch.int32
        )
        codes[: int(n_live_frames)] = codec.missing_code
        return codes, False

    sd = cache.read_shot(p, [s.name for s in codec.signals])
    codes_i64, present = codec.encode_codes(
        sd,
        float(window_t0),
        int(n_live_frames),
        padded_frames=int(padded_frames),
        dt_frame=float(dt_frame),
    )
    return codes_i64.to(dtype=torch.int32).cpu(), bool(present)
