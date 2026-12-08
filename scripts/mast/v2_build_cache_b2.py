#!/usr/bin/env python3
"""Fit ``actuators_out_codec`` (train-only) and build 13-modality ``cache_b2/`` from ``cache/``."""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import datetime as dt
import json
import multiprocessing
import os
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tokamak_foundation_model.ignite.mast.v2 import (
    actuators_out,
    fixed_codecs,
    frame_cache,
    timebase,
)

_WORKER_SRC_CACHE: Path | None = None
_WORKER_OUT_CACHE: Path | None = None
_WORKER_CACHE_V1: Path | None = None
_WORKER_CODEC: fixed_codecs.GroupedFrameDCTCodec | None = None
_WORKER_FORCE: bool = False


def _init_b2_worker(
    src_cache_str: str,
    out_cache_str: str,
    cache_v1_str: str,
    codec_npz_str: str,
    force: bool,
) -> None:
    global _WORKER_SRC_CACHE, _WORKER_OUT_CACHE, _WORKER_CACHE_V1, _WORKER_CODEC, _WORKER_FORCE
    torch.set_num_threads(1)
    _WORKER_SRC_CACHE = Path(src_cache_str)
    _WORKER_OUT_CACHE = Path(out_cache_str)
    _WORKER_CACHE_V1 = Path(cache_v1_str)
    _WORKER_CODEC = actuators_out.load_actuators_out_codec(codec_npz_str)
    _WORKER_FORCE = bool(force)


def _build_b2_shot_worker(shot_id: int) -> dict[str, Any]:
    assert (
        _WORKER_SRC_CACHE is not None
        and _WORKER_OUT_CACHE is not None
        and _WORKER_CACHE_V1 is not None
        and _WORKER_CODEC is not None
    )
    shot = int(shot_id)
    src_pt = _WORKER_SRC_CACHE / f"{shot}.pt"
    out_pt = _WORKER_OUT_CACHE / f"{shot}.pt"

    if out_pt.is_file() and not _WORKER_FORCE:
        try:
            existing = frame_cache.load_cached_shot_25ms(_WORKER_OUT_CACHE, shot)
            n_f = int(existing["n_frames"])
            n_live = int(existing["n_live_frames"])
            c_act = existing["codes"].get(actuators_out.ACTUATORS_OUT_NAME)
            if (
                c_act is not None
                and c_act.dtype == torch.int32
                and tuple(c_act.shape) == (n_f, _WORKER_CODEC.n_tok)
                and (n_live >= n_f or bool((c_act[n_live:] == 0).all()))
            ):
                return {
                    "shot": shot,
                    "status": "reused",
                    "present": {str(k): bool(v) for k, v in existing["present"].items()},
                }
        except Exception:
            pass

    entry = torch.load(src_pt, map_location="cpu", weights_only=False)
    window_t0 = float(entry.get("t0", 0.0))
    n_live = int(entry["n_live_frames"])
    n_frames = int(entry["n_frames"])

    h5_path = _WORKER_CACHE_V1 / "shots" / f"{shot}.h5"
    act_codes, act_present = actuators_out.encode_actuators_out_shot(
        _WORKER_CODEC,
        h5_path,
        window_t0,
        n_live,
        padded_frames=n_frames,
        dt_frame=timebase.DT_FRAME_S,
    )
    if n_live < n_frames:
        act_codes[n_live:] = fixed_codecs.PLACEHOLDER_CODE

    new_codes = dict(entry["codes"])
    new_codes[actuators_out.ACTUATORS_OUT_NAME] = act_codes.to(dtype=torch.int32).cpu()

    new_present = {str(k): bool(v) for k, v in entry["present"].items()}
    new_present[actuators_out.ACTUATORS_OUT_NAME] = bool(act_present)

    new_vocabs = {str(k): int(v) for k, v in entry["vocabs"].items()}
    new_vocabs[actuators_out.ACTUATORS_OUT_NAME] = int(_WORKER_CODEC.codebook_size)

    new_entry = dict(entry)
    new_entry["codes"] = new_codes
    new_entry["present"] = new_present
    new_entry["vocabs"] = new_vocabs

    frame_cache.save_pt_atomic(new_entry, out_pt)
    return {"shot": shot, "status": "written", "present": new_present}


def _copy_file_atomic(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.name}.{os.getpid()}.tmp")
    try:
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)
    finally:
        tmp.unlink(missing_ok=True)


def build_cache_b2(
    *,
    src_cache: Path | str = frame_cache.DEFAULT_CACHE_DIR,
    out_cache: Path | str = frame_cache.DEFAULT_V2_ROOT / "cache_b2",
    codecs_dir: Path | str = frame_cache.DEFAULT_CODECS_DIR,
    cache_v1_dir: Path | str = timebase.CACHE_V1_DEFAULT,
    gate_status: Path | str = frame_cache.DEFAULT_GATE_STATUS_PATH,
    max_fit_shots: int = 2500,
    fit_seed: int = 0,
    workers: int = 32,
    force: bool = False,
    force_fit: bool = False,
) -> dict[str, Any]:
    """Fit ``actuators_out_codec`` (if needed/forced) and write 13-modality ``cache_b2/``."""
    t_start = time.time()
    frame_cache.validate_gate_status(gate_status)

    src_dir = Path(src_cache)
    out_dir = Path(out_cache)
    cdir = Path(codecs_dir)
    v1_dir = Path(cache_v1_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    splits_path = src_dir / "splits.json"
    if not splits_path.is_file():
        raise FileNotFoundError(f"Missing splits.json in {src_dir}")
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    train_set = {int(s) for s in splits["train"]}
    val_set = {int(s) for s in splits["val"]}
    test_set = {int(s) for s in splits["test"]}
    if train_set & (val_set | test_set) or val_set & test_set:
        raise ValueError("splits.json has overlapping train/val/test shots")

    codec_npz = cdir / "actuators_out_codec.npz"
    codec_json = cdir / "actuators_out_codec.json"
    if force_fit or not (codec_npz.is_file() and codec_json.is_file()):
        print(
            f"[v2_build_cache_b2] fitting actuators_out_codec on <= {max_fit_shots} "
            f"uniformly sampled train shots (seed={fit_seed})...",
            flush=True,
        )
        codec = actuators_out.fit_actuators_out_codec(
            splits["train"],
            val_shots=splits["val"],
            test_shots=splits["test"],
            cache_v1_dir=v1_dir,
            max_shots=int(max_fit_shots),
            seed=int(fit_seed),
        )
        actuators_out.save_actuators_out_codec(
            codec,
            codec_npz,
            metadata={
                "fit_seed": int(fit_seed),
                "max_fit_shots": int(max_fit_shots),
                "train_split_only": True,
            },
        )
    else:
        codec = actuators_out.load_actuators_out_codec(codec_npz)

    assert codec.n_tok == actuators_out.ACTUATORS_OUT_N_TOK
    assert codec.codebook_size == actuators_out.ACTUATORS_OUT_VOCAB_SIZE

    # Copy train-only metadata files atomically (never mutate cache/ in place)
    for fname in (
        "splits.json",
        "live_end.json",
        "tokeye_elm_oversample.parquet",
        "oversample_stats.json",
    ):
        src_f = src_dir / fname
        if not src_f.is_file():
            raise FileNotFoundError(f"Missing required metadata file in source cache: {src_f}")
        _copy_file_atomic(src_f, out_dir / fname)

    # Assert oversample parquet has zero test leakage
    import pandas as pd

    os_df = pd.read_parquet(out_dir / "tokeye_elm_oversample.parquet")
    if "shot" in os_df.columns and len(os_df) > 0:
        os_shots = {int(s) for s in os_df["shot"].tolist()}
        if os_shots & test_set:
            raise ValueError("tokeye_elm_oversample.parquet contains test shots!")
        if os_shots & val_set:
            raise ValueError("tokeye_elm_oversample.parquet contains val shots!")

    shots = sorted(int(p.stem) for p in src_dir.glob("*.pt") if p.stem.isdigit())
    if not shots:
        raise RuntimeError(f"No cached .pt files found in {src_dir}")

    print(
        f"[v2_build_cache_b2] updating {len(shots)} shots from {src_dir} -> {out_dir} "
        f"(workers={workers})",
        flush=True,
    )

    presence_map: dict[str, dict[str, bool]] = {}
    n_written = 0
    n_reused = 0
    n_act_out_present = 0

    if workers <= 1 or len(shots) <= 1:
        _init_b2_worker(str(src_dir), str(out_dir), str(v1_dir), str(codec_npz), force)
        for idx, sh in enumerate(shots, 1):
            res = _build_b2_shot_worker(sh)
            presence_map[str(res["shot"])] = dict(res["present"])
            if res["present"].get(actuators_out.ACTUATORS_OUT_NAME):
                n_act_out_present += 1
            if res["status"] == "written":
                n_written += 1
            else:
                n_reused += 1
            if idx % 2000 == 0 or idx == len(shots):
                print(f"[v2_build_cache_b2] {idx}/{len(shots)} ({time.time() - t_start:.1f}s)", flush=True)
    else:
        ctx = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=min(int(workers), len(shots)),
            mp_context=ctx,
            initializer=_init_b2_worker,
            initargs=(str(src_dir), str(out_dir), str(v1_dir), str(codec_npz), force),
        ) as ex:
            for idx, res in enumerate(ex.map(_build_b2_shot_worker, shots, chunksize=32), 1):
                presence_map[str(res["shot"])] = dict(res["present"])
                if res["present"].get(actuators_out.ACTUATORS_OUT_NAME):
                    n_act_out_present += 1
                if res["status"] == "written":
                    n_written += 1
                else:
                    n_reused += 1
                if idx % 2000 == 0 or idx == len(shots):
                    print(f"[v2_build_cache_b2] {idx}/{len(shots)} ({time.time() - t_start:.1f}s)", flush=True)

    frame_cache.write_presence_json(presence_map, out_dir)

    # Regenerate 13-modality _codec_manifest.json
    src_manifest = json.loads((src_dir / "_codec_manifest.json").read_text(encoding="utf-8"))
    b2_manifest = copy.deepcopy(src_manifest)
    b2_manifest["modalities"][actuators_out.ACTUATORS_OUT_NAME] = {
        "family": "slowts",
        "n_tok": int(codec.n_tok),
        "codebook_size": int(codec.codebook_size),
        "n_bins": int(codec.grids.n_bins),
        "missing_code": int(codec.missing_code),
    }
    b2_manifest["total_tokens_per_frame"] = int(
        sum(int(m["n_tok"]) for m in b2_manifest["modalities"].values())
    )
    b2_manifest["artifacts"]["actuators_out_codec"] = {
        "path": str(codec_npz),
        "sha256": frame_cache.bundle_sha256([codec_npz, codec_json]),
    }
    b2_manifest["manifest_sha256"] = frame_cache.compute_manifest_sha256(b2_manifest)
    manifest_out = frame_cache.save_json_atomic(
        b2_manifest, out_dir / "_codec_manifest.json", indent=2
    )
    frame_cache.validate_cache_manifest(manifest_out, check_files=True)

    # Spot check canonical non-test shots
    spot_checked: list[int] = []
    for sh in (23403, 23503, 11766, 11789, 11806, 12285, 19385, 14540, 28017):
        if sh in test_set or not (out_dir / f"{sh}.pt").is_file():
            continue
        ent = frame_cache.load_cached_shot_25ms(out_dir, sh)
        n_f = int(ent["n_frames"])
        n_live = int(ent["n_live_frames"])
        c_act = ent["codes"][actuators_out.ACTUATORS_OUT_NAME]
        assert c_act.dtype == torch.int32
        assert tuple(c_act.shape) == (n_f, codec.n_tok)
        assert len(ent["codes"]) == 13
        if n_live < n_f:
            assert bool((c_act[n_live:] == 0).all())
        dec = codec.decode_to_signals(c_act[:n_live], n_frames=n_live)
        assert set(dec.keys()) == set(actuators_out.ACTUATORS_OUT_SIGNALS)
        spot_checked.append(sh)

    summary = {
        "completed_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_s": float(time.time() - t_start),
        "src_cache": str(src_dir),
        "out_cache": str(out_dir),
        "n_shots": len(shots),
        "n_written": n_written,
        "n_reused": n_reused,
        "n_actuators_out_present": n_act_out_present,
        "n_modalities": len(b2_manifest["modalities"]),
        "total_tokens_per_frame": b2_manifest["total_tokens_per_frame"],
        "actuators_out_codec": str(codec_npz),
        "spot_checked": spot_checked,
    }
    frame_cache.save_json_atomic(summary, out_dir / "_build_summary.json", indent=2)
    print(
        f"[v2_build_cache_b2] DONE shots={len(shots)} n_modalities={summary['n_modalities']} "
        f"tok/f={summary['total_tokens_per_frame']} act_out_present={n_act_out_present} "
        f"elapsed={summary['elapsed_s']:.1f}s",
        flush=True,
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Build 13-modality cache_b2/ with actuators_out")
    p.add_argument("--src-cache", default=str(frame_cache.DEFAULT_CACHE_DIR))
    p.add_argument("--out-cache", default=str(frame_cache.DEFAULT_V2_ROOT / "cache_b2"))
    p.add_argument("--codecs-dir", default=str(frame_cache.DEFAULT_CODECS_DIR))
    p.add_argument("--cache-v1", default=str(timebase.CACHE_V1_DEFAULT))
    p.add_argument("--gate-status", default=str(frame_cache.DEFAULT_GATE_STATUS_PATH))
    p.add_argument("--max-fit-shots", type=int, default=2500)
    p.add_argument("--fit-seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--force", action="store_true")
    p.add_argument("--force-fit", action="store_true")
    args = p.parse_args(argv)

    build_cache_b2(
        src_cache=args.src_cache,
        out_cache=args.out_cache,
        codecs_dir=args.codecs_dir,
        cache_v1_dir=args.cache_v1,
        gate_status=args.gate_status,
        max_fit_shots=int(args.max_fit_shots),
        fit_seed=int(args.fit_seed),
        workers=int(args.workers),
        force=bool(args.force),
        force_fit=bool(args.force_fit),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
