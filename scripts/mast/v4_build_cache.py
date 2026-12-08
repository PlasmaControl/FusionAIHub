"""Build the 5 ms FAIR-MAST v4 frame cache (19 modalities, 596 tok/f, 11,573 L2 shots, <EOS> labels)."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing
import subprocess
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import torch

with warnings.catch_warnings():
    warnings.filterwarnings(
        "ignore", message=r".*torch\.jit\.script.*is deprecated.*", category=FutureWarning
    )
    from tokamak_foundation_model.ignite.mast.v2 import camera_align
from tokamak_foundation_model.ignite.mast.v3 import fastts_data_v3, phase_a_codecs
from tokamak_foundation_model.ignite.mast.v4 import frame_cache_v4, timebase_v4

_WORKER_ENCODERS: frame_cache_v4.LoadedV4Encoders | None = None
_WORKER_OUT_DIR: Path | None = None
_WORKER_FORCE: bool = False


def _init_encode_worker(
    device_str: str,
    out_dir_str: str,
    force: bool,
    cfg_paths: dict[str, str],
) -> None:
    global _WORKER_ENCODERS, _WORKER_OUT_DIR, _WORKER_FORCE
    torch.set_num_threads(1)
    _WORKER_OUT_DIR = Path(out_dir_str)
    _WORKER_FORCE = bool(force)
    _WORKER_ENCODERS = frame_cache_v4.load_v4_encoders(
        device=device_str,
        v3_codecs_dir=cfg_paths["v3_codecs_dir"],
        v4_codecs_dir=cfg_paths["v4_codecs_dir"],
        cache_v1_dir=cfg_paths["cache_v1_dir"],
        zarr_root=cfg_paths["zarr_root"],
        level1_dir=cfg_paths["level1_dir"],
        level1_act_dir=cfg_paths["level1_act_dir"],
        level2_dir=cfg_paths["level2_dir"],
        tokeye_scores_dir=cfg_paths["tokeye_scores_dir"],
        sxr_liveness_path=cfg_paths["sxr_liveness_path"],
        camera_codec_path=cfg_paths["camera_codec_path"],
        camera_fit_dir=cfg_paths["camera_fit_dir"],
        camera_frames_dir=cfg_paths["camera_frames_dir"],
    )


def _encode_shot_worker(shot_id: int) -> dict[str, Any]:
    assert _WORKER_ENCODERS is not None and _WORKER_OUT_DIR is not None
    shot = int(shot_id)
    pt_path = _WORKER_OUT_DIR / f"{shot}.pt"
    if pt_path.is_file() and not _WORKER_FORCE:
        try:
            entry = frame_cache_v4.load_cached_shot_v4_5ms(_WORKER_OUT_DIR, shot)
            n_live = int(entry["n_live"])
            return {
                "shot": shot,
                "status": "cached",
                "reason": "existing",
                "n_live": n_live,
                "n_frames": int(entry["n_frames"]),
                "live_end_s": (n_live - 0.5) * float(entry["dt_s"]),
                "present": {str(k): bool(v) for k, v in entry["present"].items()},
                "termination": dict(entry["termination"]),
            }
        except Exception:
            pass

    entry, reason = frame_cache_v4.encode_shot_v4_5ms(shot, _WORKER_ENCODERS)
    if entry is None:
        return {"shot": shot, "status": "skipped", "reason": reason}

    frame_cache_v4.validate_cached_shot_v4(entry, label=f"shot_{shot}")
    frame_cache_v4.save_pt_atomic(entry, pt_path)
    n_live = int(entry["n_live"])
    return {
        "shot": shot,
        "status": "encoded",
        "reason": "ok",
        "n_live": n_live,
        "n_frames": int(entry["n_frames"]),
        "live_end_s": (n_live - 0.5) * float(entry["dt_s"]),
        "present": {str(k): bool(v) for k, v in entry["present"].items()},
        "termination": dict(entry["termination"]),
    }


def _run_shard(
    shots: list[int],
    device_str: str,
    out_dir: Path,
    shard_json_path: Path,
    workers: int,
    force: bool,
    cfg_paths: dict[str, str],
) -> dict[str, Any]:
    t0 = time.time()
    results: list[dict[str, Any]] = []
    if workers <= 1 or len(shots) <= 1:
        _init_encode_worker(device_str, str(out_dir), force, cfg_paths)
        for idx, s in enumerate(shots, 1):
            results.append(_encode_shot_worker(s))
            if idx % 200 == 0 or idx == len(shots):
                print(
                    f"[v4_cache {device_str}] {idx}/{len(shots)} ({time.time() - t0:.1f}s)",
                    flush=True,
                )
    else:
        ctx = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=min(int(workers), len(shots)),
            mp_context=ctx,
            initializer=_init_encode_worker,
            initargs=(device_str, str(out_dir), force, cfg_paths),
        ) as ex:
            for idx, res in enumerate(ex.map(_encode_shot_worker, shots, chunksize=8), 1):
                results.append(res)
                if idx % 250 == 0 or idx == len(shots):
                    print(
                        f"[v4_cache {device_str}] {idx}/{len(shots)} ({time.time() - t0:.1f}s)",
                        flush=True,
                    )

    payload = {
        "device": device_str,
        "n_shots": len(shots),
        "elapsed_s": float(time.time() - t0),
        "results": results,
    }
    frame_cache_v4.save_json_atomic(payload, shard_json_path, indent=None)
    return payload


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--v3-codecs-dir", type=Path, default=timebase_v4.DEFAULT_V3_CODECS_DIR)
    ap.add_argument("--v4-codecs-dir", type=Path, default=timebase_v4.DEFAULT_V4_CODECS_DIR)
    ap.add_argument("--out", type=Path, default=timebase_v4.DEFAULT_V4_CACHE_DIR)
    ap.add_argument("--cache-v1", type=Path, default=timebase_v4.CACHE_V1_DEFAULT)
    ap.add_argument("--zarr-root", type=Path, default=timebase_v4.TOKAMARK_ZARR_DEFAULT)
    ap.add_argument("--level1", type=Path, default=timebase_v4.LEVEL1_DEFAULT)
    ap.add_argument("--level1-act", type=Path, default=timebase_v4.LEVEL1_ACT_DEFAULT)
    ap.add_argument("--level2", type=Path, default=timebase_v4.LEVEL2_DEFAULT)
    ap.add_argument("--tokeye-scores", type=Path, default=phase_a_codecs.DEFAULT_TOKEYE_SCORES_DIR)
    ap.add_argument("--sxr-liveness", type=Path, default=fastts_data_v3.DEFAULT_SXR_LIVENESS_PATH)
    ap.add_argument("--camera-codec", type=Path, default=camera_align.CAMERA_CODEC_CKPT_DEFAULT)
    ap.add_argument("--camera-fit", type=Path, default=camera_align.CAMERA_FIT_DIR_DEFAULT)
    ap.add_argument("--camera-frames", type=Path, default=camera_align.CAMERA_FRAMES_DIR_DEFAULT)
    ap.add_argument("--devices", default="cuda:0,cuda:1,cuda:2,cuda:3")
    ap.add_argument("--workers-per-gpu", type=int, default=4)
    ap.add_argument("--max-shots", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--no-extra-l2", action="store_true")
    # Internal shard mode
    ap.add_argument("--shard-index", type=int, default=-1)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--shard-device", default="cuda:0")
    ap.add_argument("--shard-out-json", type=Path, default=None)
    args = ap.parse_args(argv)

    splits = timebase_v4.load_splits_v4(
        args.cache_v1, level2_dir=args.level2, include_extra_l2=not args.no_extra_l2
    )
    all_shots = sorted(set(splits["train"]) | set(splits["val"]) | set(splits["test"]))
    if args.max_shots > 0:
        all_shots = all_shots[: args.max_shots]

    cfg_paths = {
        "v3_codecs_dir": str(args.v3_codecs_dir),
        "v4_codecs_dir": str(args.v4_codecs_dir),
        "cache_v1_dir": str(args.cache_v1),
        "zarr_root": str(args.zarr_root),
        "level1_dir": str(args.level1),
        "level1_act_dir": str(args.level1_act),
        "level2_dir": str(args.level2),
        "tokeye_scores_dir": str(args.tokeye_scores),
        "sxr_liveness_path": str(args.sxr_liveness),
        "camera_codec_path": str(args.camera_codec),
        "camera_fit_dir": str(args.camera_fit),
        "camera_frames_dir": str(args.camera_frames),
    }

    if args.shard_index >= 0:
        shard_shots = all_shots[args.shard_index :: args.num_shards]
        assert args.shard_out_json is not None
        _run_shard(
            shard_shots,
            args.shard_device,
            args.out,
            args.shard_out_json,
            args.workers_per_gpu,
            args.force,
            cfg_paths,
        )
        return 0

    args.out.mkdir(parents=True, exist_ok=True)
    devices = [d.strip() for d in args.devices.split(",") if d.strip()]
    if not torch.cuda.is_available():
        devices = ["cpu"]

    # 1. Write & validate manifest + v4 splits up front
    manifest = frame_cache_v4.build_cache_manifest_v4(
        v3_codecs_dir=args.v3_codecs_dir,
        v4_codecs_dir=args.v4_codecs_dir,
        cache_v1_dir=args.cache_v1,
        camera_codec_path=args.camera_codec,
    )
    manifest_path = frame_cache_v4.save_json_atomic(
        manifest, args.out / "_codec_manifest.json", indent=2
    )
    frame_cache_v4.validate_cache_manifest_v4(manifest_path)
    frame_cache_v4.write_splits_json(splits, args.out)
    print(
        f"[v4_build_cache] total_shots={len(all_shots)} "
        f"(train={len(splits['train'])}, val={len(splits['val'])}, test={len(splits['test'])}), "
        f"S={timebase_v4.TOTAL_TOKENS_PER_FRAME_V4} tok/f, devices={devices}",
        flush=True,
    )

    # 2. Run shards
    t_start = time.time()
    shard_jsons: list[Path] = []
    if len(devices) == 1:
        sj = args.out / "_shard_0.json"
        _run_shard(all_shots, devices[0], args.out, sj, args.workers_per_gpu, args.force, cfg_paths)
        shard_jsons.append(sj)
    else:
        procs: list[subprocess.Popen[Any]] = []
        for idx, dev_s in enumerate(devices):
            sj = args.out / f"_shard_{idx}.json"
            shard_jsons.append(sj)
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--v3-codecs-dir", str(args.v3_codecs_dir),
                "--v4-codecs-dir", str(args.v4_codecs_dir),
                "--out", str(args.out),
                "--cache-v1", str(args.cache_v1),
                "--zarr-root", str(args.zarr_root),
                "--level1", str(args.level1),
                "--level1-act", str(args.level1_act),
                "--level2", str(args.level2),
                "--tokeye-scores", str(args.tokeye_scores),
                "--sxr-liveness", str(args.sxr_liveness),
                "--camera-codec", str(args.camera_codec),
                "--camera-fit", str(args.camera_fit),
                "--camera-frames", str(args.camera_frames),
                "--workers-per-gpu", str(args.workers_per_gpu),
                "--max-shots", str(args.max_shots),
                "--shard-index", str(idx),
                "--num-shards", str(len(devices)),
                "--shard-device", dev_s,
                "--shard-out-json", str(sj),
            ]
            if args.force:
                cmd.append("--force")
            if args.no_extra_l2:
                cmd.append("--no-extra-l2")
            procs.append(subprocess.Popen(cmd))
        rcs = [p.wait() for p in procs]
        if any(rc != 0 for rc in rcs):
            raise RuntimeError(f"v4 cache shard failed with exit codes {rcs}")

    # 3. Aggregate presence, live_end, and termination_labels.json
    presence_by_shot: dict[str, dict[str, bool]] = {}
    live_end_by_shot: dict[str, float] = {}
    termination_by_shot: dict[str, dict[str, Any]] = {}
    n_encoded = 0
    n_cached = 0
    n_skipped = 0
    skip_reasons: dict[str, int] = {}

    for sj in shard_jsons:
        doc = json.loads(sj.read_text(encoding="utf-8"))
        for r in doc["results"]:
            st = r["status"]
            if st == "skipped":
                n_skipped += 1
                rsn = str(r.get("reason", "unknown"))
                skip_reasons[rsn] = skip_reasons.get(rsn, 0) + 1
                continue
            if st == "encoded":
                n_encoded += 1
            else:
                n_cached += 1
            sid = str(r["shot"])
            presence_by_shot[sid] = r["present"]
            live_end_by_shot[sid] = float(r["live_end_s"])
            termination_by_shot[sid] = r["termination"]
        sj.unlink(missing_ok=True)

    frame_cache_v4.write_presence_json(presence_by_shot, args.out)
    frame_cache_v4.write_live_end_json(live_end_by_shot, args.out)
    frame_cache_v4.write_termination_labels_json(termination_by_shot, args.out)

    summary = {
        "n_total": len(all_shots),
        "n_encoded": n_encoded,
        "n_cached": n_cached,
        "n_skipped": n_skipped,
        "skip_reasons": skip_reasons,
        "elapsed_s": float(time.time() - t_start),
        "total_tokens_per_frame_v4": timebase_v4.TOTAL_TOKENS_PER_FRAME_V4,
    }
    frame_cache_v4.save_json_atomic(summary, args.out / "build_summary.json", indent=2)
    print(
        f"[v4_build_cache] DONE in {summary['elapsed_s']:.1f}s: "
        f"encoded={n_encoded}, cached={n_cached}, skipped={n_skipped}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
