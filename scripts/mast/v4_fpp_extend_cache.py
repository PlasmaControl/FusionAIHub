#!/usr/bin/env python3
"""Fast Delta Cache Builder for FPP-Relevant FAIR-MAST v4 (``v4_fpp_5ms/cache``, 23 modalities / 634 tok/f).

Copies all 16 unchanged modalities + termination labels directly from ``v4_5ms/cache/<shot>.pt``
(NEVER mutating ``v4_5ms/cache``!) and writes ONLY the updated/additive FPP channels into
``/models/intermediate/mast/v4_fpp_5ms/cache``:
  - Updated: ``sxr_upper`` (10 tok, physical RMS-factorized FSQ), ``sxr_lower`` (10 tok, physical RMS-factorized FSQ),
             ``sxr_level_stats`` (4 tok, physical Volt ``[mean_V, log10_rms_V]``)
  - Added:   ``rbb_camera`` (16 tok, 64x64 5 ms monochrome FSQ), ``hxr_disruption`` (8 tok),
             ``divertor_ir`` (6 tok), ``pf_passive`` (8 tok)
  - Extended: ``actuators`` ``(F, 128) -> (F, 152)`` (exact 0..63 preserved + 10 ``aga`` + 2 ``amc`` EFCC/RMP)

Example:
    CUDA_VISIBLE_DEVICES=0 bash scripts/mast/py.sh scripts/mast/v4_fpp_extend_cache.py --workers 16
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import importlib.util
import json
import multiprocessing
import os
import shutil
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tokamak_foundation_model.ignite.mast import transform
from tokamak_foundation_model.ignite.mast.v3 import phase_a_codecs
from tokamak_foundation_model.ignite.mast.v4 import (
    actuators_v4,
    fpp_v4,
    rbb_codec_v4,
    timebase_v4,
)


_EXT_WORKER_STATE: dict[str, Any] = {}


def _init_extend_worker(cfg: Mapping[str, Any]) -> None:
    """Initialize read-only per-process FPP codec/stats tables for multi-core Zarr I/O."""
    stats_npz = Path(cfg["cache_v1"]) / "stats.npz"
    all_stats = transform.load_stats(stats_npz) if stats_npz.is_file() else {}
    _EXT_WORKER_STATE.clear()
    _EXT_WORKER_STATE.update(
        {
            "src_dir": Path(cfg["src_dir"]),
            "cache_v1": Path(cfg["cache_v1"]),
            "zarr_root": Path(cfg["zarr_root"]),
            "level1": Path(cfg["level1"]),
            "level1_act": Path(cfg["level1_act"]) if cfg["level1_act"] else None,
            "level2": Path(cfg["level2"]),
            "fpp_fixed": fpp_v4.FPPFixedCodecsV4.load(Path(cfg["fixed_dir"])),
            "act_stats_fpp": fpp_v4.ActuatorStatsV4FPP.load(Path(cfg["act_stats_path"])),
            "all_stats": all_stats,
            "has_rbb": bool(cfg["has_rbb"]),
            "rbb_h": int(cfg["rbb_h"]),
            "rbb_w": int(cfg["rbb_w"]),
        }
    )


def _load_shot_raw_io_worker(sh: int) -> dict[str, Any] | None:
    """Top-level ProcessPool worker: pure-NumPy Zarr/SXR/RBB/actuator loading (zero IPC Tensor leaks!)."""
    st = _EXT_WORKER_STATE
    src_pt = st["src_dir"] / f"{int(sh)}.pt"
    if not src_pt.is_file():
        return None
    entry = torch.load(src_pt, map_location="cpu", weights_only=False)
    t0_s = float(entry["t0_s"])
    dt_s = float(entry.get("dt_s", timebase_v4.DT_FRAME_S))
    n_frames = int(entry["n_frames"])
    n_live = int(entry.get("n_live", n_frames))

    sxr_lvl_phys = np.full((n_live, 4), np.nan, dtype=np.float64)
    sxr_shapes: dict[str, tuple[np.ndarray, bool]] = {}
    for off, mod in ((0, "sxr_upper"), (2, "sxr_lower")):
        loaded = fpp_v4.load_sxr_physical_50khz_frames(
            sh, mod, t0_s, n_live,
            cache_v1_dir=st["cache_v1"], zarr_root=st["zarr_root"],
            level2_dir=st["level2"], all_stats=st["all_stats"], dt_frame=dt_s,
        )
        if loaded is not None:
            shape_fr, st2 = fpp_v4.factorize_sxr_frames_rms(*loaded)
            sxr_lvl_phys[:, off : off + 2] = st2
            sxr_shapes[mod] = (shape_fr, bool(np.isfinite(st2).any()))

    rbb_loaded = None
    if st["has_rbb"]:
        rbb_loaded = rbb_codec_v4.load_rbb_frames_5ms(
            sh, t0_s, n_live,
            level1_dir=st["level1"],
            level1_act_dir=st["level1_act"],
            height=st["rbb_h"], width=st["rbb_w"], dt_frame=dt_s,
        )

    fpp_c, fpp_w, fpp_p = st["fpp_fixed"].encode_shot_soft(
        sh, t0_s, n_live,
        padded_frames=n_frames,
        level1_dir=st["level1"],
        level1_act_dir=st["level1_act"],
        level2_dir=st["level2"],
        sxr_level_stats_phys=sxr_lvl_phys,
        dt_frame=dt_s,
    )
    act_152 = fpp_v4.extend_shot_actuators_v4_to_fpp(
        entry["actuators"], sh, t0_s, n_live, st["act_stats_fpp"],
        level1_dir=st["level1"],
        level1_act_dir=st["level1_act"],
        dt_frame=dt_s,
    )
    # Convert torch tensors to NumPy before IPC return to prevent /dev/shm FD exhaustion across 11.5k shots
    return {
        "shot": int(sh),
        "n_frames": n_frames,
        "n_live": n_live,
        "sxr_shapes": sxr_shapes,
        "rbb_loaded": rbb_loaded,
        "fpp_c": {k: v.numpy() for k, v in fpp_c.items()},
        "fpp_w": {k: v.numpy() for k, v in fpp_w.items()},
        "fpp_p": fpp_p,
        "act_152": act_152.numpy(),
    }


def _atomic_torch_save(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        torch.save(obj, tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _atomic_write_json(doc: Mapping[str, Any], path: Path, *, sort_keys: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(json.dumps(doc, indent=2, sort_keys=sort_keys) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


@torch.no_grad()
def _encode_sxr_shape_frames(
    codec: Any,
    shape_frames: np.ndarray,
    device: torch.device,
    *,
    batch_size: int = 64,
) -> np.ndarray:
    """Encode ``(F, 18, 250)`` float32 RMS-normalized SXR frames -> ``(F, 10)`` int16 scalar FSQ codes."""
    n_f = int(shape_frames.shape[0])
    out: list[np.ndarray] = []
    for i in range(0, n_f, int(batch_size)):
        xb = torch.from_numpy(shape_frames[i : i + batch_size]).to(device=device, dtype=torch.float32)
        if hasattr(codec, "encode_codes"):
            codes = codec.encode_codes(xb)
        elif hasattr(codec, "quantize") and hasattr(codec, "encode"):
            _, codes = codec.quantize(codec.encode(xb))
        else:
            res = codec(xb)
            codes = res["codes"] if isinstance(res, dict) else res[1]
        # FastTS5msCodec returns (B, n_tok, 4) level indices -> pack to scalar [0..999] using exact FSQ basis!
        if codes.ndim == 3:
            if hasattr(codec, "quantizer") and hasattr(codec.quantizer, "fsq"):
                basis = codec.quantizer.fsq._basis.to(device=codes.device, dtype=torch.int64)
            else:
                basis = torch.tensor([1, 8, 40, 200], device=codes.device, dtype=torch.int64)
            codes = (codes.long() * basis).sum(dim=-1)
        out.append(codes.detach().cpu().numpy().astype(np.int16))
    return np.concatenate(out, axis=0) if out else np.zeros((0, 10), dtype=np.int16)


@torch.no_grad()
def _encode_rbb_frames(
    codec: rbb_codec_v4.RBB5msCodec,
    frames_f1hw: np.ndarray,
    valid: np.ndarray,
    device: torch.device,
    *,
    batch_size: int = 64,
) -> np.ndarray:
    """Encode ``(F, 1, 64, 64)`` valid ``rbb`` frames -> ``(F, 16)`` int16 codes (missing -> 1000)."""
    n_f = int(frames_f1hw.shape[0])
    n_tok = int(codec.cfg.n_tok)
    codes_all = np.full((n_f, n_tok), rbb_codec_v4.RBB_MISSING_CODE, dtype=np.int16)
    v_idx = np.flatnonzero(valid)
    if v_idx.size == 0:
        return codes_all
    for i in range(0, int(v_idx.size), int(batch_size)):
        sub = v_idx[i : i + batch_size]
        xb = torch.from_numpy(frames_f1hw[sub]).to(device=device, dtype=torch.float32)
        c = codec.encode_codes(xb).detach().cpu().numpy().astype(np.int16)
        codes_all[sub] = c
    return codes_all


def extend_single_shot_v4_to_fpp(
    shot_id: int,
    *,
    src_v4_cache_dir: Path,
    dst_fpp_cache_dir: Path,
    fpp_fixed: fpp_v4.FPPFixedCodecsV4,
    act_stats_fpp: fpp_v4.ActuatorStatsV4FPP,
    sxr_upper_codec: Any | None,
    sxr_lower_codec: Any | None,
    rbb_codec: rbb_codec_v4.RBB5msCodec | None,
    cache_v1_dir: Path,
    zarr_root: Path,
    level1_dir: Path,
    level1_act_dir: Path | None,
    level2_dir: Path,
    all_stats: Mapping[str, transform.ChannelStats],
    device: torch.device,
) -> dict[str, Any] | None:
    """Delta-extend one cached v4 shot -> ``dst_fpp_cache_dir/<shot>.pt`` without mutating ``src``."""
    src_pt = src_v4_cache_dir / f"{int(shot_id)}.pt"
    if not src_pt.is_file():
        return None
    entry = torch.load(src_pt, map_location="cpu", weights_only=False)

    t0_s = float(entry["t0_s"])
    dt_s = float(entry.get("dt_s", timebase_v4.DT_FRAME_S))
    n_frames = int(entry["n_frames"])
    n_live = int(entry.get("n_live", n_frames))

    # Shallow-copy mutable dicts so source entry is never mutated
    codes: dict[str, torch.Tensor] = dict(entry["codes"])
    soft_w: dict[str, torch.Tensor] = dict(entry.get("soft_hi_weight") or {})
    present: dict[str, bool] = dict(entry.get("present") or {})

    # 1. Level-normalized physical-Volt sxr_upper & sxr_lower + physical sxr_level_stats
    sxr_lvl_phys = np.full((n_live, 4), np.nan, dtype=np.float64)
    for off, mod, codec_m in (
        (0, "sxr_upper", sxr_upper_codec),
        (2, "sxr_lower", sxr_lower_codec),
    ):
        loaded = fpp_v4.load_sxr_physical_50khz_frames(
            shot_id,
            mod,
            t0_s,
            n_live,
            cache_v1_dir=cache_v1_dir,
            zarr_root=zarr_root,
            level2_dir=level2_dir,
            all_stats=all_stats,
            dt_frame=dt_s,
        )
        if loaded is not None:
            phys_fr, vmask, ch_live = loaded
            shape_fr, st2 = fpp_v4.factorize_sxr_frames_rms(phys_fr, vmask, ch_live)
            sxr_lvl_phys[:, off : off + 2] = st2
            if codec_m is not None:
                c_live = _encode_sxr_shape_frames(codec_m, shape_fr, device)
                c_full = np.full((n_frames, c_live.shape[1]), fpp_v4.PLACEHOLDER_CODE, dtype=np.int16)
                c_full[:n_live] = c_live
                codes[mod] = torch.from_numpy(c_full)
                present[mod] = bool(np.isfinite(st2).any())

    # 2. Monochrome 5 ms rbb (16 tok/f, missing_code = 1000)
    rbb_c_full = np.full((n_frames, fpp_v4.RBB_N_TOK), fpp_v4.CAMERA_MISSING_CODE, dtype=np.int16)
    rbb_pres = False
    if rbb_codec is not None:
        rbb_loaded = rbb_codec_v4.load_rbb_frames_5ms(
            shot_id,
            t0_s,
            n_live,
            level1_dir=level1_dir,
            level1_act_dir=level1_act_dir,
            height=rbb_codec.cfg.height,
            width=rbb_codec.cfg.width,
            dt_frame=dt_s,
        )
        if rbb_loaded is not None:
            rbb_fr, rbb_val = rbb_loaded
            if bool(rbb_val.any()):
                rbb_c_live = _encode_rbb_frames(rbb_codec, rbb_fr, rbb_val, device)
                rbb_c_full[:n_live] = rbb_c_live
                rbb_pres = True
    codes["rbb"] = torch.from_numpy(rbb_c_full)
    present["rbb"] = rbb_pres

    # 3. FPP Ordered-256 soft two-bin modalities (sxr_level_stats, hxr_disruption, divertor_ir, pf_passive)
    fpp_c, fpp_w, fpp_p = fpp_fixed.encode_shot_soft(
        shot_id,
        t0_s,
        n_live,
        padded_frames=n_frames,
        level1_dir=level1_dir,
        level1_act_dir=level1_act_dir,
        level2_dir=level2_dir,
        sxr_level_stats_phys=sxr_lvl_phys,
        dt_frame=dt_s,
    )
    codes.update(fpp_c)
    soft_w.update(fpp_w)
    present.update(fpp_p)

    # 4. Delta-extend actuators (F, 128) -> (F, 152) preserving 0..63 bit-for-bit
    act_152 = fpp_v4.extend_shot_actuators_v4_to_fpp(
        entry["actuators"],
        shot_id,
        t0_s,
        n_live,
        act_stats_fpp,
        level1_dir=level1_dir,
        level1_act_dir=level1_act_dir,
        dt_frame=dt_s,
    )

    out_entry = dict(entry)
    out_entry["codes"] = codes
    out_entry["soft_hi_weight"] = soft_w
    out_entry["present"] = present
    out_entry["actuators"] = act_152
    out_entry["schema_version"] = "ignite_mast_v4_fpp_5ms"

    _atomic_torch_save(out_entry, dst_fpp_cache_dir / f"{int(shot_id)}.pt")
    return {"shot": int(shot_id), "n_frames": n_frames, "n_live": n_live, "present": present}


def _find_codec_ckpt(directory: Path) -> Path | None:
    for name in ("codec_best.pt", "best.pt"):
        p = directory / name
        if p.is_file():
            return p
    return None


def build_fpp_codec_manifest(
    *,
    src_v4_cache_dir: Path,
    fpp_codecs_dir: Path,
    act_stats_fpp: fpp_v4.ActuatorStatsV4FPP,
    sxr_upper_ckpt: Path | None,
    sxr_lower_ckpt: Path | None,
    rbb_ckpt: Path | None,
) -> dict[str, Any]:
    """Build ``_codec_manifest.json`` for ``v4_fpp_5ms/cache`` extending ``v4_5ms`` cleanly."""
    src_mf_p = src_v4_cache_dir / "_codec_manifest.json"
    base_mf = json.loads(src_mf_p.read_text(encoding="utf-8")) if src_mf_p.is_file() else {}
    mods: dict[str, Any] = dict(base_mf.get("modalities") or {})

    # Ensure all 23 canonical FPP modalities are declared with exact shapes & sources
    for m in fpp_v4.CANONICAL_MODALITIES_V4_FPP:
        if m.name not in mods:
            mods[m.name] = {
                "family": m.family,
                "n_tok": int(m.n_tok),
                "codebook_size": int(m.codebook_size),
                "vocab_size": int(m.codebook_size),
                "ordered_soft": bool(m.ordered_soft),
                "missing_code": m.missing_code,
            }

    mods["sxr_upper"] = {
        **mods["sxr_upper"],
        "source": "v4_fpp_rms_level_norm" if sxr_upper_ckpt else "reused_v4_fallback",
        "ckpt": str(sxr_upper_ckpt) if sxr_upper_ckpt else mods["sxr_upper"].get("ckpt"),
    }
    mods["sxr_lower"] = {
        **mods["sxr_lower"],
        "source": "v4_fpp_rms_level_norm" if sxr_lower_ckpt else "reused_v4_fallback",
        "ckpt": str(sxr_lower_ckpt) if sxr_lower_ckpt else mods["sxr_lower"].get("ckpt"),
    }
    mods["sxr_level_stats"] = {
        **mods["sxr_level_stats"],
        "source": "v4_fpp_physical_volt_rms",
        "path": str(fpp_codecs_dir / "fpp_fixed_codecs"),
    }
    mods["rbb"] = {
        "family": "video",
        "n_tok": fpp_v4.RBB_N_TOK,
        "codebook_size": 1001,
        "vocab_size": 1001,
        "ordered_soft": False,
        "missing_code": fpp_v4.CAMERA_MISSING_CODE,
        "source": "v4_fpp_rbb_5ms" if rbb_ckpt else "unpopulated_missing",
        "ckpt": str(rbb_ckpt) if rbb_ckpt else None,
    }
    for name in fpp_v4.FPP_NEW_ORDERED_MODALITIES:
        spec = fpp_v4.MODALITY_SPEC_MAP_V4_FPP[name]
        mods[name] = {
            "family": spec.family,
            "n_tok": int(spec.n_tok),
            "codebook_size": int(spec.codebook_size),
            "vocab_size": int(spec.codebook_size),
            "ordered_soft": True,
            "missing_code": int(spec.missing_code or fpp_v4.ORDERED_MISSING_CODE),
            "source": "v4_fpp_fixed_codecs",
            "path": str(fpp_codecs_dir / "fpp_fixed_codecs"),
        }

    # Preserve exact canonical 23-modality insertion order for modality_specs_from_v4_manifest!
    mods_ordered = {m.name: mods[m.name] for m in fpp_v4.CANONICAL_MODALITIES_V4_FPP}

    doc: dict[str, Any] = {
        **base_mf,
        "schema_version": "ignite_mast_v4_fpp_5ms",
        "n_modalities": len(fpp_v4.CANONICAL_MODALITIES_V4_FPP),
        "total_tokens_per_frame": fpp_v4.TOTAL_TOKENS_PER_FRAME_V4_FPP,
        "modality_order": [m.name for m in fpp_v4.CANONICAL_MODALITIES_V4_FPP],
        "modalities": mods_ordered,
        "actuators": act_stats_fpp.to_manifest_dict(),
        "source_v4_cache_dir": str(src_v4_cache_dir),
        "v4_fpp_codecs_dir": str(fpp_codecs_dir),
    }
    doc.pop("manifest_sha256", None)
    doc["manifest_sha256"] = hashlib.sha256(
        json.dumps(doc, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return doc


def run_extend_cache(args: argparse.Namespace) -> dict[str, Any]:
    src_dir = Path(args.src_v4_cache)
    dst_dir = Path(args.dst_fpp_cache)
    codecs_dir = Path(args.fpp_codecs_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    codecs_dir.mkdir(parents=True, exist_ok=True)

    # 1. Preserve exact frozen v4 splits.json (zero val/test drift!)
    src_splits_p = src_dir / "splits.json"
    if not src_splits_p.is_file():
        raise FileNotFoundError(f"Missing source splits.json at {src_splits_p}")
    splits = json.loads(src_splits_p.read_text(encoding="utf-8"))
    train_shots = [int(s) for s in splits["train"]]
    val_shots = [int(s) for s in splits["val"]]
    test_shots = [int(s) for s in splits["test"]]
    assert set(train_shots).isdisjoint(set(val_shots) | set(test_shots))
    _atomic_write_json(splits, dst_dir / "splits.json")

    # Symlink unchanged oversample parquet if present
    src_os = src_dir / "tokeye_elm_oversample.parquet"
    dst_os = dst_dir / "tokeye_elm_oversample.parquet"
    if src_os.is_file() and not dst_os.exists():
        try:
            dst_os.symlink_to(src_os)
        except OSError:
            shutil.copy2(src_os, dst_os)

    # 2. Fit or load train-only FPPFixedCodecsV4 & ActuatorStatsV4FPP
    fixed_dir = codecs_dir / "fpp_fixed_codecs"
    if (fixed_dir / "fpp_fixed_codecs_v4.npz").is_file() and not args.refit_fixed:
        fpp_fixed = fpp_v4.FPPFixedCodecsV4.load(fixed_dir)
    else:
        print(f"[v4_fpp_extend_cache] fitting FPPFixedCodecsV4 on train split (max_shots={args.fit_max_shots})...", flush=True)
        fpp_fixed = fpp_v4.fit_fpp_fixed_codecs_v4(
            train_shots,
            val_shots=val_shots,
            test_shots=test_shots,
            v4_cache_dir=src_dir,
            cache_v1_dir=args.cache_v1,
            zarr_root=args.zarr_root,
            level1_dir=args.level1,
            level1_act_dir=args.level1_act,
            level2_dir=args.level2,
            max_shots=int(args.fit_max_shots),
            seed=int(args.seed),
        )
        fpp_fixed.save(fixed_dir)

    act_stats_path = codecs_dir / "actuator_stats_v4_fpp.json"
    if act_stats_path.is_file() and not args.refit_fixed:
        act_stats_fpp = fpp_v4.ActuatorStatsV4FPP.load(act_stats_path)
    else:
        v4_act_dir = Path(args.v4_codecs_dir)
        base_act_stats = actuators_v4.ActuatorStatsV4.load(v4_act_dir)
        print(f"[v4_fpp_extend_cache] fitting 12-ch FPP actuator delta stats on train split...", flush=True)
        act_stats_fpp = fpp_v4.fit_actuator_stats_v4_fpp_delta(
            base_act_stats,
            train_shots,
            val_shots=val_shots,
            test_shots=test_shots,
            v4_cache_dir=src_dir,
            level1_dir=args.level1,
            level1_act_dir=args.level1_act,
            level2_dir=args.level2,
            max_shots=int(args.fit_max_shots),
            seed=int(args.seed),
        )
        act_stats_fpp.save(codecs_dir)

    # 3. Load frozen learned FPP codecs (sxr_upper, sxr_lower, rbb_camera)
    dev = torch.device(args.device)
    sxr_u_ckpt = _find_codec_ckpt(codecs_dir / "sxr_upper")
    sxr_l_ckpt = _find_codec_ckpt(codecs_dir / "sxr_lower")
    rbb_ckpt = _find_codec_ckpt(codecs_dir / "rbb") or _find_codec_ckpt(codecs_dir / "rbb_camera")

    if not args.allow_missing_codecs:
        missing = [
            name for name, p in (("sxr_upper", sxr_u_ckpt), ("sxr_lower", sxr_l_ckpt), ("rbb", rbb_ckpt)) if p is None
        ]
        if missing:
            raise FileNotFoundError(
                f"Missing trained v4_fpp codecs in {codecs_dir}: {missing}. "
                "Train them via v4_fpp_train_sxr_codecs.py & v4_fpp_train_rbb_codec.py (or pass --allow-missing-codecs)."
            )

    sxr_u_codec = phase_a_codecs.load_fastts_v3_checkpoint(sxr_u_ckpt, device=dev)[0].eval() if sxr_u_ckpt else None
    sxr_l_codec = phase_a_codecs.load_fastts_v3_checkpoint(sxr_l_ckpt, device=dev)[0].eval() if sxr_l_ckpt else None
    rbb_codec = rbb_codec_v4.load_rbb_codec(rbb_ckpt, device=dev)[0].eval() if rbb_ckpt else None

    # 4. Write manifest
    manifest = build_fpp_codec_manifest(
        src_v4_cache_dir=src_dir,
        fpp_codecs_dir=codecs_dir,
        act_stats_fpp=act_stats_fpp,
        sxr_upper_ckpt=sxr_u_ckpt,
        sxr_lower_ckpt=sxr_l_ckpt,
        rbb_ckpt=rbb_ckpt,
    )
    _atomic_write_json(manifest, dst_dir / "_codec_manifest.json", sort_keys=False)
    _atomic_write_json(fpp_v4.DEFAULT_V4_FPP_MOD_WEIGHTS, dst_dir / "mod_weights_fpp.json", sort_keys=False)

    # 5. Select shots to delta-extend
    if args.shots:
        target_shots = [int(x.strip()) for x in str(args.shots).split(",") if x.strip()]
    else:
        all_shots = sorted(set(train_shots + val_shots + test_shots))
        target_shots = [s for s in all_shots if (src_dir / f"{s}.pt").is_file()]
    if int(args.max_shots) > 0:
        target_shots = target_shots[: int(args.max_shots)]

    stats_npz = Path(args.cache_v1) / "stats.npz"
    all_stats = transform.load_stats(stats_npz) if stats_npz.is_file() else {}

    presence_map: dict[str, dict[str, bool]] = {}
    live_end_map: dict[str, int] = {}
    n_done = 0
    n_skipped = 0
    t0 = time.time()

    todo_shots: list[int] = []
    for sh in target_shots:
        dst_pt = dst_dir / f"{sh}.pt"
        if args.resume and dst_pt.is_file():
            try:
                ex = torch.load(dst_pt, map_location="cpu", weights_only=False)
                if ex.get("schema_version") == "ignite_mast_v4_fpp_5ms" and ex["actuators"].shape[-1] == fpp_v4.D_ACT_PACKED_V4_FPP:
                    presence_map[str(sh)] = dict(ex["present"])
                    live_end_map[str(sh)] = int(ex.get("n_live", ex["n_frames"]))
                    n_skipped += 1
                    continue
            except Exception:
                pass
        todo_shots.append(sh)

    def _load_shot_raw_io(sh: int) -> dict[str, Any] | None:
        src_pt = src_dir / f"{int(sh)}.pt"
        if not src_pt.is_file():
            return None
        entry = torch.load(src_pt, map_location="cpu", weights_only=False)
        t0_s = float(entry["t0_s"])
        dt_s = float(entry.get("dt_s", timebase_v4.DT_FRAME_S))
        n_frames = int(entry["n_frames"])
        n_live = int(entry.get("n_live", n_frames))

        sxr_lvl_phys = np.full((n_live, 4), np.nan, dtype=np.float64)
        sxr_shapes: dict[str, tuple[np.ndarray, bool]] = {}
        for off, mod in ((0, "sxr_upper"), (2, "sxr_lower")):
            loaded = fpp_v4.load_sxr_physical_50khz_frames(
                sh, mod, t0_s, n_live,
                cache_v1_dir=Path(args.cache_v1), zarr_root=Path(args.zarr_root),
                level2_dir=Path(args.level2), all_stats=all_stats, dt_frame=dt_s,
            )
            if loaded is not None:
                shape_fr, st2 = fpp_v4.factorize_sxr_frames_rms(*loaded)
                sxr_lvl_phys[:, off : off + 2] = st2
                sxr_shapes[mod] = (shape_fr, bool(np.isfinite(st2).any()))

        rbb_loaded = None
        if rbb_codec is not None:
            rbb_loaded = rbb_codec_v4.load_rbb_frames_5ms(
                sh, t0_s, n_live,
                level1_dir=Path(args.level1),
                level1_act_dir=Path(args.level1_act) if args.level1_act else None,
                height=rbb_codec.cfg.height, width=rbb_codec.cfg.width, dt_frame=dt_s,
            )

        fpp_c, fpp_w, fpp_p = fpp_fixed.encode_shot_soft(
            sh, t0_s, n_live,
            padded_frames=n_frames,
            level1_dir=Path(args.level1),
            level1_act_dir=Path(args.level1_act) if args.level1_act else None,
            level2_dir=Path(args.level2),
            sxr_level_stats_phys=sxr_lvl_phys,
            dt_frame=dt_s,
        )
        act_152 = fpp_v4.extend_shot_actuators_v4_to_fpp(
            entry["actuators"], sh, t0_s, n_live, act_stats_fpp,
            level1_dir=Path(args.level1),
            level1_act_dir=Path(args.level1_act) if args.level1_act else None,
            dt_frame=dt_s,
        )
        return {
            "shot": int(sh),
            "entry": entry,
            "n_frames": n_frames,
            "n_live": n_live,
            "sxr_shapes": sxr_shapes,
            "rbb_loaded": rbb_loaded,
            "fpp_c": fpp_c,
            "fpp_w": fpp_w,
            "fpp_p": fpp_p,
            "act_152": act_152,
        }

    def _finish_shot_encode(pkg: dict[str, Any] | None) -> dict[str, Any] | None:
        if pkg is None:
            return None
        sh = pkg["shot"]
        entry = pkg.get("entry")
        if entry is None:
            entry = torch.load(src_dir / f"{int(sh)}.pt", map_location="cpu", weights_only=False)
        n_frames = pkg["n_frames"]
        n_live = pkg["n_live"]
        codes: dict[str, torch.Tensor] = dict(entry["codes"])
        soft_w: dict[str, torch.Tensor] = dict(entry.get("soft_hi_weight") or {})
        present: dict[str, bool] = dict(entry.get("present") or {})

        for mod, codec_m in (("sxr_upper", sxr_u_codec), ("sxr_lower", sxr_l_codec)):
            if codec_m is not None and mod in pkg["sxr_shapes"]:
                shape_fr, has_fin = pkg["sxr_shapes"][mod]
                c_live = _encode_sxr_shape_frames(codec_m, shape_fr, dev)
                c_full = np.full((n_frames, c_live.shape[1]), fpp_v4.PLACEHOLDER_CODE, dtype=np.int16)
                c_full[:n_live] = c_live
                codes[mod] = torch.from_numpy(c_full)
                present[mod] = has_fin

        rbb_c_full = np.full((n_frames, fpp_v4.RBB_N_TOK), fpp_v4.CAMERA_MISSING_CODE, dtype=np.int16)
        rbb_pres = False
        if rbb_codec is not None and pkg["rbb_loaded"] is not None:
            rbb_fr, rbb_val = pkg["rbb_loaded"]
            if bool(rbb_val.any()):
                rbb_c_full[:n_live] = _encode_rbb_frames(rbb_codec, rbb_fr, rbb_val, dev)
                rbb_pres = True
        codes["rbb"] = torch.from_numpy(rbb_c_full)
        present["rbb"] = rbb_pres

        for k, v in pkg["fpp_c"].items():
            codes[k] = v if isinstance(v, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(v))
        for k, v in pkg["fpp_w"].items():
            soft_w[k] = v if isinstance(v, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(v))
        present.update(pkg["fpp_p"])

        out_entry = dict(entry)
        out_entry["codes"] = codes
        out_entry["soft_hi_weight"] = soft_w
        out_entry["present"] = present
        act_v = pkg["act_152"]
        out_entry["actuators"] = act_v if isinstance(act_v, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(act_v))
        out_entry["schema_version"] = "ignite_mast_v4_fpp_5ms"
        _atomic_torch_save(out_entry, dst_dir / f"{sh}.pt")
        return {"shot": sh, "n_frames": n_frames, "n_live": n_live, "present": present}

    nw = max(0, int(args.workers))
    if nw <= 1 or len(todo_shots) <= 1:
        iterator = (_load_shot_raw_io(sh) for sh in todo_shots)
        for idx, pkg in enumerate(iterator, 1):
            res = _finish_shot_encode(pkg)
            if res is not None:
                presence_map[str(res["shot"])] = res["present"]
                live_end_map[str(res["shot"])] = int(res["n_live"])
                n_done += 1
            if idx % max(1, int(args.log_every)) == 0 or idx == len(todo_shots):
                dt = max(time.time() - t0, 1e-6)
                print(
                    f"[v4_fpp_extend_cache] {idx + n_skipped}/{len(target_shots)} "
                    f"(built={n_done}, resumed={n_skipped}, {idx / dt:.1f} shots/s)",
                    flush=True,
                )
    else:
        # True multi-process Zarr/SXR/RBB I/O bypasses Python GIL while feeding GPU encoding!
        # Falls back to ThreadPoolExecutor only if dynamically loaded under a non-importable test alias.
        can_spawn = (__name__ == "__main__")
        if not can_spawn:
            win = max(nw * 2, 16)
            with concurrent.futures.ThreadPoolExecutor(max_workers=nw) as ex:
                it_shots = iter(todo_shots)
                pending_t: set[concurrent.futures.Future[dict[str, Any] | None]] = set()
                for _ in range(min(win, len(todo_shots))):
                    pending_t.add(ex.submit(_load_shot_raw_io, next(it_shots)))
                idx = 0
                while pending_t:
                    done_set, pending_t = concurrent.futures.wait(
                        pending_t, return_when=concurrent.futures.FIRST_COMPLETED
                    )
                    for fut in done_set:
                        try:
                            nxt = next(it_shots)
                            pending_t.add(ex.submit(_load_shot_raw_io, nxt))
                        except StopIteration:
                            pass
                        res = _finish_shot_encode(fut.result())
                        idx += 1
                        if res is not None:
                            presence_map[str(res["shot"])] = res["present"]
                            live_end_map[str(res["shot"])] = int(res["n_live"])
                            n_done += 1
                        if idx % max(1, int(args.log_every)) == 0 or idx == len(todo_shots):
                            dt = max(time.time() - t0, 1e-6)
                            print(
                                f"[v4_fpp_extend_cache] {idx + n_skipped}/{len(target_shots)} "
                                f"(built={n_done}, resumed={n_skipped}, {idx / dt:.1f} shots/s)",
                                flush=True,
                            )
        else:
            worker_cfg = {
                "src_dir": str(src_dir),
                "cache_v1": str(args.cache_v1),
                "zarr_root": str(args.zarr_root),
                "level1": str(args.level1),
                "level1_act": str(args.level1_act) if args.level1_act else "",
                "level2": str(args.level2),
                "fixed_dir": str(fixed_dir),
                "act_stats_path": str(act_stats_path),
                "has_rbb": rbb_codec is not None,
                "rbb_h": int(rbb_codec.cfg.height) if rbb_codec is not None else rbb_codec_v4.RBB_HEIGHT,
                "rbb_w": int(rbb_codec.cfg.width) if rbb_codec is not None else rbb_codec_v4.RBB_WIDTH,
            }
            win = max(nw * 2, 32)
            ctx = multiprocessing.get_context("spawn")
            with concurrent.futures.ProcessPoolExecutor(
                max_workers=nw,
                mp_context=ctx,
                initializer=_init_extend_worker,
                initargs=(worker_cfg,),
            ) as ex:
                it_shots = iter(todo_shots)
                pending: set[concurrent.futures.Future[dict[str, Any] | None]] = set()
                for _ in range(min(win, len(todo_shots))):
                    pending.add(ex.submit(_load_shot_raw_io_worker, next(it_shots)))
                idx = 0
                while pending:
                    done_set, pending = concurrent.futures.wait(
                        pending, return_when=concurrent.futures.FIRST_COMPLETED
                    )
                    for fut in done_set:
                        try:
                            nxt = next(it_shots)
                            pending.add(ex.submit(_load_shot_raw_io_worker, nxt))
                        except StopIteration:
                            pass
                        res = _finish_shot_encode(fut.result())
                        idx += 1
                        if res is not None:
                            presence_map[str(res["shot"])] = res["present"]
                            live_end_map[str(res["shot"])] = int(res["n_live"])
                            n_done += 1
                        if idx % max(1, int(args.log_every)) == 0 or idx == len(todo_shots):
                            dt = max(time.time() - t0, 1e-6)
                            print(
                                f"[v4_fpp_extend_cache] {idx + n_skipped}/{len(target_shots)} "
                                f"(built={n_done}, resumed={n_skipped}, {idx / dt:.1f} shots/s)",
                                flush=True,
                            )

    _atomic_write_json(presence_map, dst_dir / "presence.json")
    _atomic_write_json(live_end_map, dst_dir / "live_end.json")
    return {
        "n_target": len(target_shots),
        "n_built": n_done,
        "n_resumed": n_skipped,
        "n_modalities": len(fpp_v4.CANONICAL_MODALITIES_V4_FPP),
        "tokens_per_frame": fpp_v4.TOTAL_TOKENS_PER_FRAME_V4_FPP,
        "actuator_dim": fpp_v4.D_ACT_PACKED_V4_FPP,
        "dst_cache": str(dst_dir),
    }


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src-v4-cache", type=Path, default=timebase_v4.DEFAULT_V4_CACHE_DIR)
    ap.add_argument("--dst-fpp-cache", type=Path, default=fpp_v4.DEFAULT_V4_FPP_CACHE_DIR)
    ap.add_argument("--v4-codecs-dir", type=Path, default=timebase_v4.DEFAULT_V4_CODECS_DIR)
    ap.add_argument("--fpp-codecs-dir", type=Path, default=fpp_v4.DEFAULT_V4_FPP_CODECS_DIR)
    ap.add_argument("--cache-v1", type=Path, default=timebase_v4.CACHE_V1_DEFAULT)
    ap.add_argument("--zarr-root", type=Path, default=timebase_v4.TOKAMARK_ZARR_DEFAULT)
    ap.add_argument("--level1", type=Path, default=timebase_v4.LEVEL1_DEFAULT)
    ap.add_argument("--level1-act", type=Path, default=timebase_v4.LEVEL1_ACT_DEFAULT)
    ap.add_argument("--level2", type=Path, default=timebase_v4.LEVEL2_DEFAULT)
    ap.add_argument("--fit-max-shots", type=int, default=800)
    ap.add_argument("--refit-fixed", action="store_true")
    ap.add_argument("--allow-missing-codecs", action="store_true")
    ap.add_argument("--shots", default="", help="Optional comma-separated shot IDs")
    ap.add_argument("--max-shots", type=int, default=0)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--resume", type=int, default=1)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    return ap


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    args = build_parser().parse_args(argv)
    summary = run_extend_cache(args)
    print(f"[v4_fpp_extend_cache] DONE: {json.dumps(summary)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
