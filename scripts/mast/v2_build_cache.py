"""Build the 25 ms MAST v2 frame cache across 4 GPUs + combined TokEye/ELM oversampling."""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import json
import multiprocessing
import os
import shutil
import subprocess
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tokamak_foundation_model.ignite.mast.v2 import (
    actuators,
    camera_align,
    curate_v2,
    fastts_data,
    frame_cache,
    mirnov_data,
    phase_a_codecs,
    timebase,
)

# Worker-local state for spawned GPU cache encoders.
_WORKER_ENCODERS: frame_cache.LoadedV2Encoders | None = None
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
    _WORKER_ENCODERS = frame_cache.load_v2_encoders(
        device=device_str,
        codecs_dir=cfg_paths["codecs_dir"],
        cache_v1_dir=cfg_paths["cache_v1_dir"],
        zarr_root=cfg_paths["zarr_root"],
        level1_act_dir=cfg_paths["level1_act_dir"],
        level2_dir=cfg_paths["level2_dir"],
        tokeye_scores_dir=cfg_paths["tokeye_scores_dir"],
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
            entry = frame_cache.load_cached_shot_25ms(_WORKER_OUT_DIR, shot)
            return {
                "shot": shot,
                "status": "cached",
                "reason": "existing",
                "n_live_frames": int(entry["n_live_frames"]),
                "n_frames": int(entry["n_frames"]),
                "live_end_s": float(entry["live_end_s"]),
                "present": {str(k): bool(v) for k, v in entry["present"].items()},
            }
        except Exception:
            pass

    entry, reason = frame_cache.encode_shot_25ms(shot, _WORKER_ENCODERS)
    if entry is None:
        return {"shot": shot, "status": "skipped", "reason": reason}

    frame_cache.save_pt_atomic(entry, pt_path)
    return {
        "shot": shot,
        "status": "encoded",
        "reason": "ok",
        "n_live_frames": int(entry["n_live_frames"]),
        "n_frames": int(entry["n_frames"]),
        "live_end_s": float(entry["live_end_s"]),
        "present": {str(k): bool(v) for k, v in entry["present"].items()},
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
                elapsed = time.time() - t0
                print(
                    f"[shard {device_str}] {idx}/{len(shots)} ({elapsed:.1f}s)",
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
                    elapsed = time.time() - t0
                    print(
                        f"[shard {device_str}] {idx}/{len(shots)} ({elapsed:.1f}s)",
                        flush=True,
                    )

    payload = {
        "device": device_str,
        "n_shots": len(shots),
        "elapsed_s": float(time.time() - t0),
        "results": results,
    }
    frame_cache.save_json_atomic(payload, shard_json_path, indent=None)
    return payload


def verify_roundtrip(
    cache_dir: Path,
    encoders: frame_cache.LoadedV2Encoders,
    splits: dict[str, list[int]],
    *,
    spot_shots: tuple[int, ...] = (23403, 23503, 11766, 11789, 11806, 12285, 19385, 14540, 28017),
) -> dict[str, Any]:
    """Verify decoded cached tokens against Phase-A encoders on held-out train/val shots."""
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r".*torch\.jit\.script.*is deprecated.*",
            category=FutureWarning,
        )
        from tokamak_foundation_model.ignite import eval_dynamics as ev
    from tokamak_foundation_model.ignite import data as ignite_data
    from tokamak_foundation_model.ignite.mast.port import camera as port_camera

    test_set = set(int(s) for s in splits["test"])
    train_val_shots = [int(s) for s in spot_shots if int(s) not in test_set]
    report: dict[str, Any] = {"shots_checked": [], "checks": {}}

    for shot in train_val_shots:
        pt_path = cache_dir / f"{shot}.pt"
        if not pt_path.is_file():
            continue
        entry = frame_cache.load_cached_shot_25ms(cache_dir, shot)
        n_live = int(entry["n_live_frames"])
        n_frames = int(entry["n_frames"])
        present = entry["present"]
        shot_rec: dict[str, Any] = {
            "n_live_frames": n_live,
            "n_frames": n_frames,
            "present": dict(present),
        }

        # Check padded tail zeroed
        for mod, c in entry["codes"].items():
            assert c.dtype == torch.int32, f"{shot}.{mod} dtype={c.dtype} != int32"
            assert c.shape[0] == n_frames and n_frames >= 24
            if n_live < n_frames:
                assert bool((c[n_live:] == 0).all()), f"{shot}.{mod} non-zero padded tail"

        # Canonical shot invariants
        if shot == 11766:
            assert present["mirnov_omv"] is False
            assert present["mirnov_cc"] is False
            assert present["camera_rgb"] is False
        elif shot == 11806:
            assert n_live == 14 and n_frames == 24
        elif shot == 12285:
            assert n_live == 7 and n_frames == 24

        # Mirnov decode roundtrip + Phase-A match
        mirnov_rec: dict[str, Any] = {}
        for mod in frame_cache.MIRNOV_MODALITIES:
            if not present.get(mod, False):
                continue
            codec, cfg = encoders.spectro_codecs[mod]
            codes_live = entry["codes"][mod][:n_live].long().to(encoders.device)
            assert int(codes_live.min()) >= 0 and int(codes_live.max()) < 1000
            with torch.no_grad():
                dec = ev.decode_flat(codec, codes_live).cpu()
            assert dec.shape == (n_live, 3, 256, 96) and bool(torch.isfinite(dec).all())
            # Compare against direct encode+decode on middle live frame
            f_mid = n_live // 2
            raw, t_mir = mirnov_data.load_raw_mirnov_zarr(
                shot, mod, zarr_root=encoders.zarr_root
            )
            seg, nm = mirnov_data.slice_mirnov_frame(
                raw, t_mir, float(entry["t0"]) + f_mid * frame_cache.DT_FRAME_S
            )
            p_ok = encoders.tokeye_audit.get(mod, {}).get(shot, {}).get("probe_ok", [True, True, True])
            seg_f, _, _ = mirnov_data.prepare_mirnov_raw_frame(
                seg,
                nm,
                p_ok,
                shot_id=shot,
                modality=mod,
                norm_stats=encoders.mirnov_norm_stats.get(mod),
                fill_unhealthy_with_ok=(mod == "mirnov_cc"),
            )
            sp_mid = ignite_data.log_power_stft(
                torch.from_numpy(seg_f[None]).to(encoders.device, dtype=torch.float32),
                cfg,
            )
            for ch in range(3):
                if (mod != "mirnov_cc" and not p_ok[ch]) or float(np.abs(seg_f[ch]).max()) == 0.0:
                    sp_mid[0, ch].zero_()
            with torch.no_grad():
                direct_out = codec(sp_mid)
                direct_flat = frame_cache.flatten_fsq_codes(direct_out["codes"], codec).cpu()
                single_dec = ev.decode_flat(codec, direct_flat.long().to(encoders.device)).cpu()
            assert torch.equal(entry["codes"][mod][f_mid : f_mid + 1], direct_flat), (
                f"{shot}.{mod} mid-frame codes differ from direct Phase-A encode"
            )
            single_err = float((single_dec - direct_out["recon"].cpu()).abs().max())
            batch_err = float((dec[f_mid : f_mid + 1] - direct_out["recon"].cpu()).abs().max())
            assert single_err < 1e-5, f"{shot}.{mod} single-frame decode diff {single_err}"
            assert batch_err < 1e-2, f"{shot}.{mod} batched recon diff {batch_err}"
            mirnov_rec[mod] = {
                "n_unique_codes": int(codes_live.unique().numel()),
                "single_recon_max_diff": single_err,
                "batch_recon_max_diff": batch_err,
            }
        shot_rec["mirnov"] = mirnov_rec

        # FastTS decode roundtrip + Phase-A match
        fastts_rec: dict[str, Any] = {}
        for mod in frame_cache.FASTTS_MODALITIES:
            if not present.get(mod, False):
                continue
            codec, cfg = encoders.fastts_codecs[mod]
            codes_live = entry["codes"][mod][:n_live].long().to(encoders.device)
            assert int(codes_live.min()) >= 0 and int(codes_live.max()) < 1000
            with torch.no_grad():
                dec = ev.decode_flat(codec, codes_live).cpu()
            _, n_ch = fastts_data.FASTTS_SIGNALS[mod]
            assert dec.shape == (n_live, n_ch, 1250) and bool(torch.isfinite(dec).all())
            # Compare against direct encode_fastts_frames_25ms on middle frame
            loaded_f = fastts_data.load_fastts_shot(
                shot, mod, cache_v1_root=encoders.cache_v1_dir, physical=False
            )
            assert loaded_f is not None
            vals_f, t0_f, dt_f = loaded_f
            frames_f, vmask_f = fastts_data.extract_fastts_frames(
                vals_f, t0_f, dt_f, float(entry["t0"]), n_live
            )
            f_mid = n_live // 2
            healthy_idx = fastts_data.fastts_healthy_channel_indices(mod)
            valid_idx_f = np.flatnonzero(vmask_f[:, healthy_idx, :].any(axis=(1, 2)))
            if valid_idx_f.size > 0:
                d4 = fastts_data.encode_fastts_frames_25ms(
                    codec, cfg, frames_f[valid_idx_f], mod, device=encoders.device
                )
                d_flat = frame_cache.flatten_fsq_codes(d4, codec).cpu()
                assert torch.equal(
                    entry["codes"][mod][torch.from_numpy(valid_idx_f)], d_flat
                ), f"{shot}.{mod} codes differ from Phase-A encode_fastts_frames_25ms"
            # Verify decoded dead channels stay near zero compared to active core chords
            dead_idx = fastts_data.FASTTS_DEAD_CHANNELS.get(mod, ())
            dead_max = float(dec[:, list(dead_idx), :].abs().max()) if dead_idx else 0.0
            fastts_rec[mod] = {
                "n_unique_codes": int(codes_live.unique().numel()),
                "dec_std": float(dec.std()),
                "dead_ch_abs_max": dead_max,
            }
        shot_rec["fastts"] = fastts_rec

        # Fixed codecs decode roundtrip
        fc_slice = {
            g: entry["codes"][g][:n_live]
            for g in ("efit_scalars", "efit_shape_psi", "thomson_te", "thomson_ne", "magnetics_slow")
        }
        decoded_sig = encoders.fixed_bundle.decode_to_signals(fc_slice, n_frames=n_live)
        assert "summary-ip" in decoded_sig
        assert decoded_sig["summary-ip"].shape[-1] == n_live * 100
        shot_rec["fixed_n_signals"] = len(decoded_sig)

        # Camera decode roundtrip
        if present.get("camera_rgb", False):
            cam_counts = port_camera.decode_camera(
                encoders.camera_codec,
                encoders.camera_fit,
                entry["codes"]["camera_rgb"][:n_live],
                entry["codes"]["camera_rgb_stats"][:n_live],
                device=encoders.device,
            )
            assert cam_counts.shape == (n_live, 120, 160)
            valid_cam = np.isfinite(cam_counts)
            assert bool(valid_cam.any())
            shot_rec["camera_valid_frames"] = int(valid_cam.any(axis=(1, 2)).sum())

        report["shots_checked"].append(shot)
        report["checks"][str(shot)] = shot_rec

    return report


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Build 25 ms MAST v2 frame cache and combined TokEye/ELM oversampling index."
    )
    p.add_argument(
        "--gate-status",
        "--gate_status",
        dest="gate_status",
        type=Path,
        default=frame_cache.DEFAULT_GATE_STATUS_PATH,
    )
    p.add_argument("--out", type=Path, default=frame_cache.DEFAULT_CACHE_DIR)
    p.add_argument(
        "--cache-v1",
        "--cache_v1",
        dest="cache_v1",
        type=Path,
        default=timebase.CACHE_V1_DEFAULT,
    )
    p.add_argument(
        "--zarr-root",
        "--zarr_root",
        dest="zarr_root",
        type=Path,
        default=mirnov_data.DEFAULT_ZARR_ROOT,
    )
    p.add_argument(
        "--level1-act",
        "--level1_act",
        dest="level1_act",
        type=Path,
        default=actuators.LEVEL1_ACT_DEFAULT,
    )
    p.add_argument("--level2", type=Path, default=actuators.LEVEL2_DEFAULT)
    p.add_argument(
        "--codecs-dir",
        "--codecs_dir",
        dest="codecs_dir",
        type=Path,
        default=frame_cache.DEFAULT_CODECS_DIR,
    )
    p.add_argument(
        "--tokeye-scores",
        "--tokeye_scores",
        dest="tokeye_scores",
        type=Path,
        default=phase_a_codecs.DEFAULT_TOKEYE_SCORES_DIR,
    )
    p.add_argument(
        "--camera-codec",
        "--camera_codec",
        dest="camera_codec",
        type=Path,
        default=camera_align.CAMERA_CODEC_CKPT_DEFAULT,
    )
    p.add_argument(
        "--camera-fit",
        "--camera_fit",
        dest="camera_fit",
        type=Path,
        default=camera_align.CAMERA_FIT_DIR_DEFAULT,
    )
    p.add_argument(
        "--camera-frames",
        "--camera_frames",
        dest="camera_frames",
        type=Path,
        default=camera_align.CAMERA_FRAMES_DIR_DEFAULT,
    )
    p.add_argument("--gpus", type=str, default="auto")
    p.add_argument("--workers-per-gpu", "--workers_per_gpu", dest="workers_per_gpu", type=int, default=8)
    p.add_argument(
        "--oversample-workers",
        "--oversample_workers",
        dest="oversample_workers",
        type=int,
        default=32,
    )
    p.add_argument("--max-shots", "--max_shots", dest="max_shots", type=int, default=0)
    p.add_argument("--force", action="store_true")
    p.add_argument("--verify-roundtrip", "--verify_roundtrip", dest="verify_roundtrip", action="store_true")
    p.add_argument("--skip-oversample", "--skip_oversample", dest="skip_oversample", action="store_true")
    # Internal shard execution mode
    p.add_argument("--internal-shard-id", type=int, default=-1)
    p.add_argument("--internal-total-shards", type=int, default=1)
    p.add_argument("--internal-shard-json", type=Path, default=None)
    return p.parse_args(argv)


def _cfg_paths_dict(args: argparse.Namespace) -> dict[str, str]:
    return {
        "codecs_dir": str(args.codecs_dir),
        "cache_v1_dir": str(args.cache_v1),
        "zarr_root": str(args.zarr_root),
        "level1_act_dir": str(args.level1_act),
        "level2_dir": str(args.level2),
        "tokeye_scores_dir": str(args.tokeye_scores),
        "camera_codec_path": str(args.camera_codec),
        "camera_fit_dir": str(args.camera_fit),
        "camera_frames_dir": str(args.camera_frames),
    }


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    # 1. Enforce Phase-A human gate approval BEFORE creating or modifying cache outputs
    try:
        frame_cache.validate_gate_status(args.gate_status)
    except Exception as exc:
        print(f"ERROR: Phase-A gate check failed: {exc}", file=sys.stderr)
        return 1

    splits = timebase.load_splits(args.cache_v1)
    all_shots = sorted(
        int(s) for s in (splits["train"] + splits["val"] + splits["test"])
    )
    if int(args.max_shots) > 0:
        all_shots = all_shots[: int(args.max_shots)]

    out_dir = Path(args.out)
    cfg_paths = _cfg_paths_dict(args)

    # Internal single-GPU shard mode (spawned with CUDA_VISIBLE_DEVICES=<gpu>)
    if int(args.internal_shard_id) >= 0:
        shard_id = int(args.internal_shard_id)
        n_shards = int(args.internal_total_shards)
        shard_shots = all_shots[shard_id::n_shards]
        device_str = "cuda:0" if torch.cuda.is_available() else "cpu"
        assert args.internal_shard_json is not None
        _run_shard(
            shard_shots,
            device_str,
            out_dir,
            args.internal_shard_json,
            workers=int(args.workers_per_gpu),
            force=bool(args.force),
            cfg_paths=cfg_paths,
        )
        return 0

    t_build_start = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    shards_dir = out_dir / "_shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    # Write splits.json and _codec_manifest.json upfront
    frame_cache.write_splits_json(splits, out_dir)
    manifest = frame_cache.build_cache_manifest(
        codecs_dir=args.codecs_dir,
        cache_v1_dir=args.cache_v1,
        camera_codec_path=args.camera_codec,
        camera_fit_dir=args.camera_fit,
        camera_frames_dir=args.camera_frames,
    )
    manifest_path = frame_cache.save_json_atomic(
        manifest, out_dir / "_codec_manifest.json", indent=2
    )
    frame_cache.validate_cache_manifest(manifest_path, check_files=True)

    # Resolve GPU list via torch.cuda (never nvidia-smi)
    if args.gpus.strip().lower() == "cpu":
        gpu_ids: list[str] = []
    elif args.gpus.strip().lower() == "auto":
        n_gpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
        gpu_ids = [str(i) for i in range(n_gpu)]
    else:
        gpu_ids = [g.strip() for g in args.gpus.split(",") if g.strip()]

    print(
        f"[v2_build_cache] start UTC={dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')} "
        f"shots={len(all_shots)} gpus={gpu_ids or ['cpu']} workers_per_gpu={args.workers_per_gpu}",
        flush=True,
    )

    shard_jsons: list[Path] = []
    if len(gpu_ids) <= 1:
        dev_str = f"cuda:{gpu_ids[0]}" if len(gpu_ids) == 1 and torch.cuda.is_available() else "cpu"
        sj = shards_dir / "shard_0.json"
        _run_shard(
            all_shots,
            dev_str,
            out_dir,
            sj,
            workers=int(args.workers_per_gpu),
            force=bool(args.force),
            cfg_paths=cfg_paths,
        )
        shard_jsons.append(sj)
    else:
        procs: list[tuple[str, subprocess.Popen[bytes]]] = []
        n_shards = len(gpu_ids)
        for shard_id, gid in enumerate(gpu_ids):
            sj = shards_dir / f"shard_{shard_id}.json"
            shard_jsons.append(sj)
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = gid
            cmd = [
                sys.executable,
                "-I",
                str(Path(__file__).resolve()),
                "--gate-status",
                str(args.gate_status),
                "--out",
                str(out_dir),
                "--cache-v1",
                str(args.cache_v1),
                "--zarr-root",
                str(args.zarr_root),
                "--level1-act",
                str(args.level1_act),
                "--level2",
                str(args.level2),
                "--codecs-dir",
                str(args.codecs_dir),
                "--tokeye-scores",
                str(args.tokeye_scores),
                "--camera-codec",
                str(args.camera_codec),
                "--camera-fit",
                str(args.camera_fit),
                "--camera-frames",
                str(args.camera_frames),
                "--workers-per-gpu",
                str(args.workers_per_gpu),
                "--max-shots",
                str(args.max_shots),
                "--internal-shard-id",
                str(shard_id),
                "--internal-total-shards",
                str(n_shards),
                "--internal-shard-json",
                str(sj),
            ]
            if args.force:
                cmd.append("--force")
            procs.append((gid, subprocess.Popen(cmd, env=env)))

        failed = []
        for gid, proc in procs:
            rc = proc.wait()
            if rc != 0:
                failed.append((gid, rc))
        if failed:
            raise RuntimeError(f"GPU shard subprocesses failed: {failed}")

    # Merge shard results into _presence.json, live_end.json, and _build_summary.json
    presence_map: dict[str, dict[str, bool]] = {}
    live_end_map: dict[str, float] = {}
    skip_reasons: dict[str, int] = {}
    n_encoded = 0
    n_cached = 0
    n_live_list: list[int] = []
    for sj in shard_jsons:
        doc = json.loads(sj.read_text(encoding="utf-8"))
        for rec in doc["results"]:
            sh_str = str(rec["shot"])
            st = rec["status"]
            if st in ("encoded", "cached"):
                if st == "encoded":
                    n_encoded += 1
                else:
                    n_cached += 1
                presence_map[sh_str] = dict(rec["present"])
                live_end_map[sh_str] = float(rec["live_end_s"])
                n_live_list.append(int(rec["n_live_frames"]))
            else:
                reason = str(rec.get("reason", "unknown"))
                skip_reasons[reason] = skip_reasons.get(reason, 0) + 1

    shutil.rmtree(shards_dir, ignore_errors=True)
    frame_cache.write_presence_json(presence_map, out_dir)
    frame_cache.write_live_end_json(live_end_map, out_dir)

    oversample_stats: dict[str, Any] = {}
    if not args.skip_oversample:
        train_cached = [
            int(s) for s in splits["train"] if str(int(s)) in presence_map
        ]
        _, oversample_stats = curate_v2.build_oversample_index(
            out_dir,
            splits=splits,
            train_shots=train_cached,
            cache_v1_dir=args.cache_v1,
            tokeye_scores_dir=args.tokeye_scores,
            workers=int(args.oversample_workers),
            write_outputs=True,
        )

    roundtrip_report: dict[str, Any] = {}
    if args.verify_roundtrip:
        rt_dev = f"cuda:{gpu_ids[0]}" if gpu_ids and torch.cuda.is_available() else "cpu"
        encoders = frame_cache.load_v2_encoders(
            device=rt_dev,
            codecs_dir=args.codecs_dir,
            cache_v1_dir=args.cache_v1,
            zarr_root=args.zarr_root,
            level1_act_dir=args.level1_act,
            level2_dir=args.level2,
            tokeye_scores_dir=args.tokeye_scores,
            camera_codec_path=args.camera_codec,
            camera_fit_dir=args.camera_fit,
            camera_frames_dir=args.camera_frames,
        )
        roundtrip_report = verify_roundtrip(out_dir, encoders, splits)

    # Final manifest integrity check
    frame_cache.validate_cache_manifest(out_dir / "_codec_manifest.json", check_files=True)

    summary = {
        "completed_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_s": float(time.time() - t_build_start),
        "n_requested": len(all_shots),
        "n_cached_total": len(presence_map),
        "n_newly_encoded": n_encoded,
        "n_reused": n_cached,
        "skip_reasons": skip_reasons,
        "n_live_quantiles": (
            {
                "min": int(np.min(n_live_list)),
                "p50": float(np.percentile(n_live_list, 50)),
                "p90": float(np.percentile(n_live_list, 90)),
                "max": int(np.max(n_live_list)),
            }
            if n_live_list
            else {}
        ),
        "oversample_stats": oversample_stats,
        "roundtrip_shots_checked": roundtrip_report.get("shots_checked", []),
    }
    frame_cache.save_json_atomic(summary, out_dir / "_build_summary.json", indent=2)
    if roundtrip_report:
        frame_cache.save_json_atomic(roundtrip_report, out_dir / "_roundtrip_report.json", indent=2)
    print(
        f"[v2_build_cache] DONE cached={len(presence_map)}/{len(all_shots)} "
        f"elapsed={summary['elapsed_s']:.1f}s skipped={skip_reasons}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
