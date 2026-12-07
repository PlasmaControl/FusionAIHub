"""5 ms MAST v3 frame-code cache builder, manifest validator, camera 5 ms bridge, and shot loader."""

from __future__ import annotations

import hashlib
import json
import math
import os
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from ...config import FastTSCodecConfig, SpectroCodecConfig, VideoCodecConfig

with warnings.catch_warnings():
    warnings.filterwarnings("ignore", message=r".*torch\.jit\.script.*is deprecated.*", category=FutureWarning)
    from ...video_codec import VideoCodec
    from .. import cache, transform
    from ..v2 import camera_align
from . import (
    actuators,
    fastts_data_v3,
    fixed_codecs,
    group5_tasks,
    mirnov_data_v3,
    phase_a_codecs,
    timebase,
)

DT_FRAME_S: float = timebase.DT_FRAME_S
TRAIN_FRAMES: int = timebase.TRAIN_FRAMES
EVAL_ROLLOUT_FRAMES: int = timebase.EVAL_ROLLOUT_FRAMES
MAX_EVAL_FRAMES: int = timebase.MAX_EVAL_FRAMES
MIN_PADDED_FRAMES: int = timebase.MIN_PADDED_FRAMES
PLACEHOLDER_CODE: int = timebase.PLACEHOLDER_CODE
CAMERA_MIN_OVERLAP_5MS_S: float = 0.0005  # 0.5 ms = 10% of 5 ms frame

DEFAULT_V3_ROOT: Path = timebase.DEFAULT_V3_ROOT
DEFAULT_CACHE_DIR: Path = timebase.DEFAULT_CACHE_DIR
DEFAULT_CODECS_DIR: Path = timebase.DEFAULT_CODECS_DIR
DEFAULT_GATE_STATUS_PATH: Path = DEFAULT_V3_ROOT / "gate_status.json"

CANONICAL_MODALITIES_V3 = timebase.CANONICAL_MODALITIES_V3
ORDERED_SOFT_MODALITIES = timebase.ORDERED_SOFT_MODALITIES
MIRNOV_MODALITIES = timebase.MIRNOV_MODALITIES
FASTTS_MODALITIES = timebase.FASTTS_MODALITIES
MODALITY_MISSING_CODES_V3 = timebase.MODALITY_MISSING_CODES_V3
TOTAL_TOKENS_PER_FRAME_V3 = timebase.TOTAL_TOKENS_PER_FRAME_V3


def _encode_flat_td(codec: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r".*torch\.jit\.script.*is deprecated.*",
            category=FutureWarning,
        )
        from ... import train_dynamics as td

    return td.encode_flat(codec, x)


def file_sha256(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(Path(path), "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def bundle_sha256(paths: Sequence[Path | str]) -> str:
    h = hashlib.sha256()
    for p in paths:
        path = Path(p)
        h.update(path.name.encode("utf-8"))
        h.update(b"\0")
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
    return h.hexdigest()


def save_json_atomic(
    obj: Any, path: Path | str, *, indent: int | None = 2, sort_keys: bool = False
) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f"{out.name}.{os.getpid()}.tmp")
    try:
        text = (
            json.dumps(obj, indent=indent, sort_keys=sort_keys) + "\n"
            if indent is not None
            else json.dumps(obj, separators=(",", ":"), sort_keys=sort_keys) + "\n"
        )
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, out)
    finally:
        tmp.unlink(missing_ok=True)
    return out


def save_pt_atomic(obj: Any, path: Path | str) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f"{out.name}.{os.getpid()}.tmp")
    try:
        torch.save(obj, tmp)
        os.replace(tmp, out)
    finally:
        tmp.unlink(missing_ok=True)
    return out


def flatten_fsq_codes(
    codes: torch.Tensor | np.ndarray,
    codec_or_levels: Any,
) -> torch.Tensor:
    """Convert FSQ digit indices ``(..., D)`` into flat ``int16`` token IDs ``[0, prod(levels))``."""
    c = torch.as_tensor(codes, dtype=torch.int64)
    if hasattr(codec_or_levels, "quantizer") and hasattr(codec_or_levels.quantizer, "fsq"):
        basis = codec_or_levels.quantizer.fsq._basis.to(device=c.device, dtype=torch.int64)
        levels = torch.as_tensor(
            codec_or_levels.quantizer.fsq._levels, device=c.device, dtype=torch.int64
        )
    else:
        lvl_seq = [int(v) for v in codec_or_levels]
        radix = []
        acc = 1
        for n in lvl_seq:
            radix.append(acc)
            acc *= n
        basis = torch.tensor(radix, device=c.device, dtype=torch.int64)
        levels = torch.tensor(lvl_seq, device=c.device, dtype=torch.int64)

    if c.ndim < 1 or c.shape[-1] != basis.numel():
        raise ValueError(f"Expected last dim {basis.numel()} for FSQ codes, got {tuple(c.shape)}")
    if bool((c < 0).any()) or bool((c >= levels).any()):
        raise ValueError(f"FSQ digit codes out of bounds for levels {levels.tolist()}")
    return (c * basis).sum(dim=-1).to(torch.int16)


def compute_manifest_sha256(manifest_doc: Mapping[str, Any]) -> str:
    payload = {k: v for k, v in manifest_doc.items() if k != "manifest_sha256"}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _resolve_best_ckpt(mod_dir: Path) -> Path:
    for cand in (
        mod_dir / "best.pt",
        mod_dir / "codec_final.pt",
        mod_dir / "codec_best.pt",
    ):
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"No best/final checkpoint found under {mod_dir}")


# ---------------------------------------------------------------------------
# Camera 5 ms alignment + Ordered-256 soft stats encoding
# ---------------------------------------------------------------------------


@torch.no_grad()
def encode_camera_5ms(
    codec: VideoCodec,
    camera_fit: Any,
    camera_stats_codec_v3: fixed_codecs.CameraStatsCodecV3,
    frame_npz_path: Path | str | None,
    *,
    window_t0: float,
    n_frames: int,
    dt_frame: float = DT_FRAME_S,
    convention: str | None = None,
    min_overlap_s: float = CAMERA_MIN_OVERLAP_5MS_S,
    batch_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool]:
    """Encode camera frames onto 5 ms grid -> ``(cam_i16 (F,48), stats_lo_i16 (F,2), stats_w_f16 (F,2), present)``."""
    n_f = int(n_frames)
    n_tok = int(codec.cfg.n_tok)
    if frame_npz_path is None or not Path(frame_npz_path).exists():
        return (
            torch.full((n_f, n_tok), PLACEHOLDER_CODE, dtype=torch.int16),
            torch.full((n_f, 2), PLACEHOLDER_CODE, dtype=torch.int16),
            torch.zeros((n_f, 2), dtype=torch.float16),
            False,
        )

    conv = convention if convention is not None else str(camera_fit.time_convention)
    with np.load(Path(frame_npz_path), allow_pickle=False) as z:
        times = np.asarray(z["time"], dtype=np.float64)
        exp_s = float(np.asarray(z["exposure_s"], dtype=np.float64).reshape(()))
        u_arr = np.asarray(z["u"], dtype=np.float16)
        m_arr = np.asarray(z["m"], dtype=np.float32)
        s_arr = np.asarray(z["s"], dtype=np.float32)

    mapping = camera_align.align_exposures_25ms(
        times,
        exp_s,
        window_t0,
        n_f,
        dt_frame=dt_frame,
        convention=conv,
        min_overlap_s=min_overlap_s,
    )
    valid = mapping >= 0
    if not valid.any():
        return (
            torch.full((n_f, n_tok), PLACEHOLDER_CODE, dtype=torch.int16),
            torch.full((n_f, 2), PLACEHOLDER_CODE, dtype=torch.int16),
            torch.zeros((n_f, 2), dtype=torch.float16),
            False,
        )

    uniq_exp, inv = np.unique(mapping[valid], return_inverse=True)
    u_sel = u_arr[uniq_exp].astype(np.float32)
    m_sel = m_arr[uniq_exp].astype(np.float32)[:, None, None]
    s_sel = np.maximum(s_arr[uniq_exp].astype(np.float32), float(camera_fit.s_floor))[:, None, None]
    z_all = torch.from_numpy(((u_sel - m_sel) / s_sel)[:, None, None, :, :])

    cfg = codec.cfg
    if (z_all.shape[-2], z_all.shape[-1]) != (cfg.height, cfg.width):
        b_cnt = z_all.shape[0]
        z_all = F.interpolate(
            z_all.reshape(b_cnt, cfg.channels, z_all.shape[-2], z_all.shape[-1]),
            size=(cfg.height, cfg.width),
            mode="bilinear",
            align_corners=False,
        ).reshape(b_cnt, cfg.channels, cfg.frames, cfg.height, cfg.width)

    dev = next(codec.parameters()).device
    code_chunks: list[torch.Tensor] = []
    bs = max(1, int(batch_size))
    for start in range(0, z_all.shape[0], bs):
        code_chunks.append(_encode_flat_td(codec, z_all[start : start + bs].to(dev)).cpu())
    uniq_codes = torch.cat(code_chunks, dim=0).to(torch.int16)

    uniq_stats_lo, uniq_stats_w = camera_stats_codec_v3.encode_soft(
        m_arr[uniq_exp], s_arr[uniq_exp], weight_dtype=np.float16
    )

    cam_missing = int(codec.codebook_size)  # 1000
    stats_missing = int(camera_stats_codec_v3.missing_code)  # 256
    codes = torch.full((n_f, n_tok), cam_missing, dtype=torch.int16)
    stats_lo = torch.full((n_f, 2), stats_missing, dtype=torch.int16)
    stats_w = torch.zeros((n_f, 2), dtype=torch.float16)

    inv_t = torch.from_numpy(inv.astype(np.int64))
    valid_idx = torch.from_numpy(np.flatnonzero(valid).astype(np.int64))
    codes[valid_idx] = uniq_codes[inv_t]
    stats_lo[valid_idx] = torch.from_numpy(uniq_stats_lo[inv])
    stats_w[valid_idx] = torch.from_numpy(uniq_stats_w[inv])
    return codes, stats_lo, stats_w, True


# ---------------------------------------------------------------------------
# Manifest Construction & Validation
# ---------------------------------------------------------------------------


def build_cache_manifest_v3(
    *,
    codecs_dir: Path | str = DEFAULT_CODECS_DIR,
    cache_v1_dir: Path | str = timebase.CACHE_V1_DEFAULT,
    camera_codec_path: Path | str = camera_align.CAMERA_CODEC_CKPT_DEFAULT,
    camera_fit_dir: Path | str = camera_align.CAMERA_FIT_DIR_DEFAULT,
    camera_frames_dir: Path | str = camera_align.CAMERA_FRAMES_DIR_DEFAULT,
    act_stats: actuators.ActuatorStatsV3 | None = None,
    fixed_bundle: fixed_codecs.FixedCodecBundleV3 | None = None,
    dt_s: float = DT_FRAME_S,
    train_frames: int = TRAIN_FRAMES,
    eval_rollout_frames: int = EVAL_ROLLOUT_FRAMES,
    max_eval_frames: int = MAX_EVAL_FRAMES,
) -> dict[str, Any]:
    """Construct canonical ``_codec_manifest.json`` for the 5 ms MAST v3 cache (13 modalities, 527 tok/f)."""
    cdir = Path(codecs_dir)
    v1_dir = Path(cache_v1_dir)
    cam_ckpt = Path(camera_codec_path)
    cam_fit = Path(camera_fit_dir)
    cam_frames = Path(camera_frames_dir)

    if act_stats is None:
        act_stats = actuators.ActuatorStatsV3.load(cdir)
    if fixed_bundle is None:
        fixed_bundle = fixed_codecs.FixedCodecBundleV3.load(cdir / "fixed_codecs")

    mirnov_ckpts = {mod: _resolve_best_ckpt(cdir / mod) for mod in MIRNOV_MODALITIES}
    fastts_ckpts = {mod: _resolve_best_ckpt(cdir / mod) for mod in FASTTS_MODALITIES}

    # Build modalities in exact canonical order
    modalities: dict[str, dict[str, Any]] = {}
    for spec in CANONICAL_MODALITIES_V3:
        entry: dict[str, Any] = {
            "family": spec.family,
            "n_tok": int(spec.n_tok),
            "codebook_size": int(spec.codebook_size),
            "missing_code": spec.missing_code,
            "ordered_soft": bool(spec.ordered_soft),
        }
        if spec.name in mirnov_ckpts:
            entry["ckpt_path"] = str(mirnov_ckpts[spec.name])
            entry["ckpt_sha256"] = file_sha256(mirnov_ckpts[spec.name])
        elif spec.name in fastts_ckpts:
            entry["ckpt_path"] = str(fastts_ckpts[spec.name])
            entry["ckpt_sha256"] = file_sha256(fastts_ckpts[spec.name])
        elif spec.name == "camera_rgb":
            entry["n_codes"] = 1000
            entry["ckpt_path"] = str(cam_ckpt)
            entry["ckpt_sha256"] = file_sha256(cam_ckpt)
        elif spec.ordered_soft:
            entry["n_bins"] = fixed_codecs.ORDERED_N_BINS
        modalities[spec.name] = entry

    act_manifest = act_stats.to_manifest_dict()
    act_manifest["mu"] = [float(x) for x in act_stats.mu]
    act_manifest["sd"] = [float(x) for x in act_stats.sd]
    act_manifest["n_train_shots"] = int(act_stats.n_train_shots)
    act_manifest["n_valid_frames"] = [int(x) for x in act_stats.n_valid_frames]

    artifacts: dict[str, dict[str, str]] = {
        "cache_v1_stats": {
            "path": str(v1_dir / "stats.npz"),
            "sha256": file_sha256(v1_dir / "stats.npz"),
        },
        "mirnov_norm_stats_v3": {
            "path": str(cdir / "mirnov_norm_stats_v3.npz"),
            "sha256": bundle_sha256(
                [cdir / "mirnov_norm_stats_v3.npz", cdir / "mirnov_norm_stats_v3.json"]
            ),
        },
        "fixed_codecs_v3": {
            "path": str(cdir / "fixed_codecs" / "fixed_codecs_v3.npz"),
            "sha256": bundle_sha256(
                [
                    cdir / "fixed_codecs" / "fixed_codecs_v3.npz",
                    cdir / "fixed_codecs" / "fixed_codecs_v3.json",
                ]
            ),
        },
        "actuator_stats_v3": {
            "path": str(cdir / "actuator_stats_v3.npz"),
            "sha256": bundle_sha256(
                [cdir / "actuator_stats_v3.npz", cdir / "actuator_stats_v3.json"]
            ),
        },
        "camera_codec": {
            "path": str(cam_ckpt),
            "sha256": file_sha256(cam_ckpt),
        },
        "camera_fit": {
            "path": str(cam_fit / "camera_fit.npz"),
            "sha256": bundle_sha256([cam_fit / "camera_fit.npz", cam_fit / "camera_fit.json"]),
        },
    }
    cam_idx_path = cam_frames / "index.json"
    if cam_idx_path.is_file():
        artifacts["camera_frames_index"] = {
            "path": str(cam_idx_path),
            "sha256": file_sha256(cam_idx_path),
        }
    for mod in MIRNOV_MODALITIES:
        artifacts[mod] = {"path": str(mirnov_ckpts[mod]), "sha256": file_sha256(mirnov_ckpts[mod])}
    for mod in FASTTS_MODALITIES:
        artifacts[mod] = {"path": str(fastts_ckpts[mod]), "sha256": file_sha256(fastts_ckpts[mod])}

    doc: dict[str, Any] = {
        "schema_version": "mast_v3_5ms_cache_v1",
        "dt_s": float(dt_s),
        "dt_frame": float(dt_s),
        "train_frames": int(train_frames),
        "eval_rollout_frames": int(eval_rollout_frames),
        "max_eval_frames": int(max_eval_frames),
        "plasma_ip_threshold_A": float(timebase.PLASMA_IP_THRESHOLD_A),
        "span_margin_s": float(timebase.SPAN_MARGIN_S),
        "total_tokens_per_frame": int(sum(int(m["n_tok"]) for m in modalities.values())),
        "ordered_soft_modalities": list(ORDERED_SOFT_MODALITIES),
        "modalities": modalities,
        "actuators": act_manifest,
        "cache_v1_root": str(v1_dir),
        "codecs_dir": str(cdir),
        "camera_codec_path": str(cam_ckpt),
        "camera_fit_path": str(cam_fit),
        "camera_frames_dir": str(cam_frames),
        "artifacts": artifacts,
    }
    doc["manifest_sha256"] = compute_manifest_sha256(doc)
    return doc


def validate_cache_manifest_v3(
    manifest_path: Path | str,
    *,
    check_files: bool = False,
) -> dict[str, Any]:
    """Validate a 5 ms v3 cache ``_codec_manifest.json`` schema and SHA-256 integrity."""
    p = Path(manifest_path)
    if p.is_dir():
        p = p / "_codec_manifest.json"
    if not p.is_file():
        raise FileNotFoundError(f"v3 cache manifest not found: {p}")
    doc = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        raise ValueError(f"v3 cache manifest {p} must be a JSON object")

    dt_val = float(doc.get("dt_s", doc.get("dt_frame", -1.0)))
    if not math.isclose(dt_val, DT_FRAME_S, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError(f"Invalid dt_s={dt_val}; expected {DT_FRAME_S}")
    if int(doc.get("train_frames", -1)) != TRAIN_FRAMES:
        raise ValueError(f"Invalid train_frames={doc.get('train_frames')}; expected {TRAIN_FRAMES}")

    mods = doc.get("modalities")
    expected_order = [m.name for m in CANONICAL_MODALITIES_V3]
    if not isinstance(mods, dict) or list(mods.keys()) != expected_order:
        raise ValueError(f"Invalid canonical modality order in {p}: {list(mods) if isinstance(mods, dict) else mods}")
    total_tok = sum(int(mods[m.name]["n_tok"]) for m in CANONICAL_MODALITIES_V3)
    if total_tok != TOTAL_TOKENS_PER_FRAME_V3:
        raise ValueError(f"Total tokens/frame {total_tok} != {TOTAL_TOKENS_PER_FRAME_V3}")

    recorded_sha = doc.get("manifest_sha256")
    if not isinstance(recorded_sha, str) or len(recorded_sha) != 64:
        raise ValueError(f"Missing/malformed manifest_sha256 in {p}")
    expected_sha = compute_manifest_sha256(doc)
    if recorded_sha != expected_sha:
        raise ValueError(f"manifest_sha256 mismatch: recorded={recorded_sha}, computed={expected_sha}")

    if check_files:
        for art_name, art_meta in doc.get("artifacts", {}).items():
            ap = Path(art_meta["path"])
            if not ap.is_file():
                raise FileNotFoundError(f"Artifact {art_name!r} missing: {ap}")
            if art_name in (
                "mirnov_norm_stats_v3",
                "fixed_codecs_v3",
                "actuator_stats_v3",
                "camera_fit",
            ):
                actual = bundle_sha256([ap, ap.with_suffix(".json")])
            else:
                actual = file_sha256(ap)
            if actual != art_meta["sha256"]:
                raise ValueError(f"Artifact {art_name!r} SHA-256 mismatch")
    return doc


# ---------------------------------------------------------------------------
# Shot Encoder & Loader (Exact v3 .pt Contract)
# ---------------------------------------------------------------------------


@dataclass
class LoadedV3Encoders:
    """Loaded 5 ms Phase-A codecs, Ordered-256 fixed bundle, actuators, and camera bridge."""

    device: torch.device
    spectro_codecs: dict[str, tuple[phase_a_codecs.Mirnov5msSpectroCodec, SpectroCodecConfig]]
    fastts_codecs: dict[str, tuple[phase_a_codecs.FastTS5msCodec, FastTSCodecConfig]]
    camera_codec: VideoCodec
    camera_cfg: VideoCodecConfig
    camera_fit: Any
    camera_stats_codec_v3: fixed_codecs.CameraStatsCodecV3
    camera_frames_dir: Path
    camera_shots_index: dict[str, Any]
    fixed_bundle: fixed_codecs.FixedCodecBundleV3
    act_stats: actuators.ActuatorStatsV3
    mirnov_norm_stats: dict[str, dict[str, Any]]
    tokeye_audit: dict[str, dict[int, dict[str, Any]]]
    fastts_perm_dead: dict[str, tuple[int, ...]]
    ip_stats: transform.ChannelStats
    power_nbi_stats: transform.ChannelStats | None
    cache_v1_dir: Path
    zarr_root: Path
    level1_act_dir: Path
    level2_dir: Path


def load_v3_encoders(
    *,
    device: str | torch.device = "cuda:0",
    codecs_dir: Path | str = DEFAULT_CODECS_DIR,
    cache_v1_dir: Path | str = timebase.CACHE_V1_DEFAULT,
    zarr_root: Path | str = mirnov_data_v3.DEFAULT_ZARR_ROOT,
    level1_act_dir: Path | str = actuators.LEVEL1_ACT_DEFAULT,
    level2_dir: Path | str = actuators.LEVEL2_DEFAULT,
    tokeye_scores_dir: Path | str = phase_a_codecs.DEFAULT_TOKEYE_SCORES_DIR,
    sxr_liveness_path: Path | str = fastts_data_v3.DEFAULT_SXR_LIVENESS_PATH,
    camera_codec_path: Path | str = camera_align.CAMERA_CODEC_CKPT_DEFAULT,
    camera_fit_dir: Path | str = camera_align.CAMERA_FIT_DIR_DEFAULT,
    camera_frames_dir: Path | str = camera_align.CAMERA_FRAMES_DIR_DEFAULT,
) -> LoadedV3Encoders:
    dev = torch.device(device)
    cdir = Path(codecs_dir)
    v1_dir = Path(cache_v1_dir)

    spectro_codecs = {
        mod: phase_a_codecs.load_spectro_v3_checkpoint(_resolve_best_ckpt(cdir / mod), device=dev)[:2]
        for mod in MIRNOV_MODALITIES
    }
    fastts_codecs = {
        mod: phase_a_codecs.load_fastts_v3_checkpoint(_resolve_best_ckpt(cdir / mod), device=dev)[:2]
        for mod in FASTTS_MODALITIES
    }
    cam_codec, cam_cfg = camera_align.load_camera_codec(camera_codec_path, device=dev)
    cam_fit = camera_align.load_camera_fit(camera_fit_dir)
    cam_stats_v3 = fixed_codecs.CameraStatsCodecV3.from_camera_fit(cam_fit)

    cam_frames_path = Path(camera_frames_dir)
    idx_file = cam_frames_path / "index.json"
    cam_idx = (
        json.loads(idx_file.read_text(encoding="utf-8")).get("shots", {})
        if idx_file.is_file()
        else {}
    )

    fixed_bundle = fixed_codecs.FixedCodecBundleV3.load(cdir / "fixed_codecs")
    act_stats = actuators.ActuatorStatsV3.load(cdir)
    mirnov_norm = mirnov_data_v3.load_mirnov_norm_stats(cdir)
    tokeye_audit = phase_a_codecs.load_tokeye_audit(tokeye_scores_dir)
    perm_dead = {
        mod: fastts_data_v3.permanently_dead_channels_from_audit(mod, sxr_liveness_path)
        for mod in FASTTS_MODALITIES
    }

    v1_stats = transform.load_stats(v1_dir / "stats.npz")
    ip_stats = v1_stats[timebase.PLASMA_IP_SIGNAL]
    nbi_stats = v1_stats.get("summary-power_nbi")

    return LoadedV3Encoders(
        device=dev,
        spectro_codecs=spectro_codecs,
        fastts_codecs=fastts_codecs,
        camera_codec=cam_codec,
        camera_cfg=cam_cfg,
        camera_fit=cam_fit,
        camera_stats_codec_v3=cam_stats_v3,
        camera_frames_dir=cam_frames_path,
        camera_shots_index=cam_idx,
        fixed_bundle=fixed_bundle,
        act_stats=act_stats,
        mirnov_norm_stats=mirnov_norm,
        tokeye_audit=tokeye_audit,
        fastts_perm_dead=perm_dead,
        ip_stats=ip_stats,
        power_nbi_stats=nbi_stats,
        cache_v1_dir=v1_dir,
        zarr_root=Path(zarr_root),
        level1_act_dir=Path(level1_act_dir),
        level2_dir=Path(level2_dir),
    )


def _pad_codes_i16(codes_live: torch.Tensor, f_pad: int) -> torch.Tensor:
    c = codes_live.to(dtype=torch.int16).cpu()
    n_live, n_tok = int(c.shape[0]), int(c.shape[1])
    if n_live >= f_pad:
        return c[:f_pad]
    out = torch.full((f_pad, n_tok), PLACEHOLDER_CODE, dtype=torch.int16)
    out[:n_live] = c
    return out


def _pad_weights_f16(w_live: torch.Tensor, f_pad: int) -> torch.Tensor:
    w = w_live.to(dtype=torch.float16).cpu()
    n_live, n_tok = int(w.shape[0]), int(w.shape[1])
    if n_live >= f_pad:
        return w[:f_pad]
    out = torch.zeros((f_pad, n_tok), dtype=torch.float16)
    out[:n_live] = w
    return out


def _encode_mirnov_shot_5ms(
    shot_id: int,
    modality: str,
    window_t0: float,
    n_live: int,
    f_pad: int,
    encoders: LoadedV3Encoders,
    *,
    batch_size: int = 128,
) -> tuple[torch.Tensor, bool]:
    codec, cfg = encoders.spectro_codecs[modality]
    n_tok = int(cfg.n_tok)
    loaded = mirnov_data_v3.load_raw_mirnov_zarr(
        shot_id, modality, zarr_root=encoders.zarr_root
    )
    if loaded is None:
        return torch.full((f_pad, n_tok), PLACEHOLDER_CODE, dtype=torch.int16), False

    raw, t_mir = loaded
    audit_info = encoders.tokeye_audit.get(modality, {}).get(int(shot_id))
    _, probe_ok = mirnov_data_v3.select_clean_probe_mask(modality, audit_info)
    fill_ok = modality == "mirnov_cc"
    norm_st = encoders.mirnov_norm_stats.get(modality)

    # Slice the full contiguous live span once with left context -> zero seams!
    seg_all, nm_all = mirnov_data_v3.slice_mirnov_frame_5ms(
        raw, t_mir, float(window_t0), n_frames=n_live
    )
    seg_f, nm_f, true_nm = mirnov_data_v3.prepare_mirnov_raw_frame(
        seg_all,
        nm_all,
        probe_ok,
        shot_id=shot_id,
        modality=modality,
        norm_stats=norm_st,
        fill_unhealthy_with_ok=fill_ok,
    )
    if not bool(np.any(true_nm < 0.5)):
        return torch.full((f_pad, n_tok), PLACEHOLDER_CODE, dtype=torch.int16), False

    with torch.no_grad():
        seg_t = torch.from_numpy(seg_f[None]).to(encoders.device, dtype=torch.float32)
        sp_full = mirnov_data_v3.causal_log_power_stft_5ms(seg_t, cfg, n_frames=n_live)[0]  # (3, 256, n_live*20)
        fm_full = mirnov_data_v3.causal_spectro_frame_mask_5ms(
            seg_f, true_nm, cfg, n_frames=n_live
        )  # (3, n_live*20)
        sp_frames = sp_full.reshape(3, 256, n_live, 20).permute(2, 0, 1, 3).contiguous()  # (n_live, 3, 256, 20)
        fm_frames = fm_full.reshape(3, n_live, 20).permute(1, 0, 2)  # (n_live, 3, 20)
        frame_valid = (fm_frames.sum(dim=(1, 2)) > 0.0).numpy()
        if not bool(frame_valid.any()):
            return torch.full((f_pad, n_tok), PLACEHOLDER_CODE, dtype=torch.int16), False

        for ch in range(3):
            if (not fill_ok and not probe_ok[ch]) or float(np.abs(seg_f[ch]).max()) == 0.0:
                sp_frames[:, ch].zero_()

        live_codes = torch.full((n_live, n_tok), PLACEHOLDER_CODE, dtype=torch.int16)
        valid_idx = np.flatnonzero(frame_valid)
        for lo in range(0, valid_idx.size, max(1, int(batch_size))):
            f_idx = valid_idx[lo : lo + max(1, int(batch_size))]
            flat = _encode_flat_td(codec, sp_frames[f_idx]).to(torch.int16).cpu()
            live_codes[torch.from_numpy(f_idx)] = flat
    return _pad_codes_i16(live_codes, f_pad), True


def _encode_fastts_shot_5ms(
    shot_data_map: Mapping[str, cache.CachedSignal | None],
    modality: str,
    window_t0: float,
    n_live: int,
    f_pad: int,
    encoders: LoadedV3Encoders,
    *,
    batch_size: int = 256,
) -> tuple[torch.Tensor, bool]:
    codec, cfg = encoders.fastts_codecs[modality]
    n_tok = int(cfg.n_tok)
    sig_name, _ = fastts_data_v3.FASTTS_SIGNALS[modality]
    cs = shot_data_map.get(sig_name)
    if cs is None or cs.values.shape[-1] == 0:
        return torch.full((f_pad, n_tok), PLACEHOLDER_CODE, dtype=torch.int16), False

    frames, vmask = fastts_data_v3.extract_fastts_frames_5ms(
        cs.values, float(cs.t0), float(cs.dt), float(window_t0), n_live
    )
    ch_live = fastts_data_v3.compute_shot_channel_liveness(
        frames, vmask, modality, permanent_dead=encoders.fastts_perm_dead.get(modality)
    )
    if not bool(ch_live.any()):
        return torch.full((f_pad, n_tok), PLACEHOLDER_CODE, dtype=torch.int16), False

    live_idx = np.flatnonzero(ch_live)
    frame_valid = vmask[:, live_idx, :].any(axis=(1, 2))
    if not bool(frame_valid.any()):
        return torch.full((f_pad, n_tok), PLACEHOLDER_CODE, dtype=torch.int16), False

    valid_idx = np.flatnonzero(frame_valid)
    codes_4d = fastts_data_v3.encode_fastts_frames_5ms(
        codec,
        cfg,
        frames[valid_idx],
        modality,
        channel_mask=ch_live,
        device=encoders.device,
        batch_size=batch_size,
    )
    flat_valid = flatten_fsq_codes(codes_4d, codec).cpu()
    live_codes = torch.full((n_live, n_tok), PLACEHOLDER_CODE, dtype=torch.int16)
    live_codes[torch.from_numpy(valid_idx)] = flat_valid
    return _pad_codes_i16(live_codes, f_pad), True


def encode_shot_5ms(
    shot_id: int | str,
    encoders: LoadedV3Encoders,
) -> tuple[dict[str, Any] | None, str]:
    """Encode one MAST shot onto the canonical 5 ms v3 frame-cache ``.pt`` entry dict."""
    shot = int(shot_id)
    h5_path = encoders.cache_v1_dir / "shots" / f"{shot}.h5"
    if not h5_path.is_file():
        return None, "missing_h5"

    h5_signals = sorted(
        {
            s
            for s in (
                *fixed_codecs.ALL_FIXED_V3_SIGNALS,
                timebase.PLASMA_IP_SIGNAL,
                *(sig for sig, _ in fastts_data_v3.FASTTS_SIGNALS.values()),
            )
            if s != group5_tasks.GAS_VALVE_G5_SIGNAL
        }
    )
    sd = cache.read_shot(h5_path, h5_signals)
    grid, reason = timebase.shot_window_span(sd, encoders.ip_stats)
    if grid is None:
        return None, reason

    n_live = int(grid["n_live_frames"])
    f_pad = int(grid["padded_frames"])
    window_t0 = float(grid["window_t0"])
    live_bool_t = torch.from_numpy(np.asarray(grid["live"], dtype=bool))

    # Attach G5 gas valves for actuators_out
    sd_full = dict(sd)
    sd_full[group5_tasks.GAS_VALVE_G5_SIGNAL] = group5_tasks.load_g5_gas_valves_cached_signal(
        shot, zarr_root=encoders.zarr_root, level2_dir=encoders.level2_dir
    )

    codes: dict[str, torch.Tensor] = {}
    soft_hi_weight: dict[str, torch.Tensor] = {}
    present: dict[str, bool] = {}

    # 1. Mirnov 5 ms causal SpectroCodecs
    for mod in MIRNOV_MODALITIES:
        c_mod, p_mod = _encode_mirnov_shot_5ms(shot, mod, window_t0, n_live, f_pad, encoders)
        codes[mod] = c_mod
        present[mod] = bool(p_mod)

    # 2. FastTS 5 ms codecs (D-alpha, SXR upper/lower) with dynamic per-shot channel mask
    for mod in FASTTS_MODALITIES:
        c_mod, p_mod = _encode_fastts_shot_5ms(sd_full, mod, window_t0, n_live, f_pad, encoders)
        codes[mod] = c_mod
        present[mod] = bool(p_mod)

    # 3. Camera RGB (frozen v2 VideoCodec) + Ordered-256 soft camera_rgb_stats
    cam_info = encoders.camera_shots_index.get(str(shot))
    if encoders.camera_shots_index and (cam_info is None or cam_info.get("status") != "ok"):
        cam_npz: Path | None = None
    else:
        cand = encoders.camera_frames_dir / f"{shot}.npz"
        cam_npz = cand if cand.is_file() else None
    cam_live, stats_lo_live, stats_w_live, cam_present = encode_camera_5ms(
        encoders.camera_codec,
        encoders.camera_fit,
        encoders.camera_stats_codec_v3,
        cam_npz,
        window_t0=window_t0,
        n_frames=n_live,
        dt_frame=DT_FRAME_S,
        convention=None,
    )
    codes["camera_rgb"] = _pad_codes_i16(cam_live, f_pad)
    codes["camera_rgb_stats"] = _pad_codes_i16(stats_lo_live, f_pad)
    soft_hi_weight["camera_rgb_stats"] = _pad_weights_f16(stats_w_live, f_pad)
    present["camera_rgb"] = bool(cam_present)
    present["camera_rgb_stats"] = bool(cam_present)

    # 4. 6 Grouped Ordered-256 soft fixed codecs (efit_scalars..actuators_out)
    fc_codes, fc_w, fc_present = encoders.fixed_bundle.encode_frame_soft(
        sd_full,
        window_t0,
        n_live,
        padded_frames=f_pad,
        dt_frame=DT_FRAME_S,
        weight_dtype=np.float16,
    )
    for grp in fixed_codecs.GROUP_NAMES:
        codes[grp] = fc_codes[grp].to(dtype=torch.int16).cpu()
        soft_hi_weight[grp] = fc_w[grp].to(dtype=torch.float16).cpu()
        present[grp] = bool(fc_present[grp])

    # 5. Actuators v3 (54 standardized + 54 validity -> float16 (F_pad, 108))
    act_norm, act_valid = actuators.load_actuator_frame_tensor(
        shot,
        window_t0,
        n_live,
        encoders.act_stats,
        padded_frames=f_pad,
        level1_act_dir=encoders.level1_act_dir,
        level2_dir=encoders.level2_dir,
        cache_v1_dir=encoders.cache_v1_dir,
        power_nbi_stats=encoders.power_nbi_stats,
        dt_frame=DT_FRAME_S,
    )
    act_packed = actuators.pack_actuator_tensor(act_norm, act_valid)
    if not bool(torch.isfinite(act_packed).all()):
        raise ValueError(f"Non-finite packed actuators before float16 cast on shot {shot}")
    act_f16 = act_packed.to(torch.float16).cpu()
    if not bool(torch.isfinite(act_f16.float()).all()):
        raise ValueError(f"Float16 overflow in packed actuators on shot {shot}")

    entry: dict[str, Any] = {
        "shot": int(shot),
        "t0_s": float(window_t0),
        "dt_s": float(DT_FRAME_S),
        "n_frames": int(f_pad),
        "n_live": int(n_live),
        "live": live_bool_t,
        "present": present,
        "codes": codes,
        "soft_hi_weight": soft_hi_weight,
        "actuators": act_f16,
    }
    return entry, "ok"


def validate_cached_shot_v3(entry: Mapping[str, Any], *, label: str = "<entry>") -> None:
    """Validate all exact v3 cache ``.pt`` contract invariants (keys, dtypes, shapes, ranges)."""
    req_keys = (
        "shot",
        "t0_s",
        "dt_s",
        "n_frames",
        "n_live",
        "live",
        "present",
        "codes",
        "soft_hi_weight",
        "actuators",
    )
    for k in req_keys:
        if k not in entry:
            raise KeyError(f"{label}: missing required key {k!r}")
    if not math.isclose(float(entry["dt_s"]), DT_FRAME_S, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError(f"{label}: dt_s={entry['dt_s']} != {DT_FRAME_S}")

    n_frames = int(entry["n_frames"])
    n_live = int(entry["n_live"])
    if n_frames < TRAIN_FRAMES or n_live < 1 or n_live > n_frames:
        raise ValueError(f"{label}: invalid n_live={n_live}, n_frames={n_frames}")

    live = entry["live"]
    if not isinstance(live, torch.Tensor) or live.dtype != torch.bool or live.shape != (n_frames,):
        raise ValueError(f"{label}: live must be BoolTensor ({n_frames},), got {type(live)} {getattr(live, 'dtype', None)} {getattr(live, 'shape', None)}")
    if not bool(live[:n_live].all()):
        raise ValueError(f"{label}: live[:{n_live}] not all True")
    if n_live < n_frames and bool(live[n_live:].any()):
        raise ValueError(f"{label}: live[{n_live}:] not all False")

    codes = entry["codes"]
    soft_w = entry["soft_hi_weight"]
    present = entry["present"]
    if set(soft_w.keys()) != set(ORDERED_SOFT_MODALITIES):
        raise ValueError(
            f"{label}: soft_hi_weight keys {sorted(soft_w.keys())} != {sorted(ORDERED_SOFT_MODALITIES)}"
        )

    for spec in CANONICAL_MODALITIES_V3:
        m = spec.name
        if m not in codes or m not in present:
            raise KeyError(f"{label}: missing modality {m!r}")
        c = codes[m]
        if c.dtype != torch.int16 or c.shape != (n_frames, spec.n_tok):
            raise ValueError(
                f"{label}.{m}: expected int16 ({n_frames}, {spec.n_tok}), got {c.dtype} {tuple(c.shape)}"
            )
        if int(c.min()) < 0 or int(c.max()) >= spec.codebook_size:
            raise ValueError(f"{label}.{m}: code out of range [0, {spec.codebook_size})")
        if spec.ordered_soft:
            w = soft_w[m]
            if w.dtype != torch.float16 or w.shape != (n_frames, spec.n_tok):
                raise ValueError(
                    f"{label}.{m}: expected soft_hi_weight float16 ({n_frames}, {spec.n_tok}), "
                    f"got {w.dtype} {tuple(w.shape)}"
                )
            wf = w.float()
            if not bool(torch.isfinite(wf).all()) or float(wf.min()) < 0.0 or float(wf.max()) > 1.0:
                raise ValueError(f"{label}.{m}: soft_hi_weight out of [0, 1]")
            # Valid codes must be in [0..254] (never 255!) so lo+1 <= 255 always
            if bool((c[:n_live] == fixed_codecs.ORDERED_N_BINS - 1).any()):
                raise ValueError(f"{label}.{m}: found invalid lo_idx == 255 (must be <= 254 or 256)")
            miss = c[:n_live] == fixed_codecs.ORDERED_MISSING_CODE
            if bool(miss.any()) and bool((wf[:n_live][miss] != 0.0).any()):
                raise ValueError(f"{label}.{m}: non-zero soft_hi_weight on missing code 256")

    act = entry["actuators"]
    if act.dtype != torch.float16 or act.shape != (n_frames, actuators.D_ACT_PACKED):
        raise ValueError(
            f"{label}: expected actuators float16 ({n_frames}, {actuators.D_ACT_PACKED}), "
            f"got {act.dtype} {tuple(act.shape)}"
        )
    if not bool(torch.isfinite(act.float()).all()):
        raise ValueError(f"{label}: non-finite actuators")


def load_cached_shot_5ms(cache_dir: Path | str, shot_id: int | str) -> dict[str, Any]:
    """Load and validate a cached 5 ms v3 shot ``{shot_id}.pt`` entry."""
    pt_path = Path(cache_dir) / f"{int(shot_id)}.pt"
    if not pt_path.is_file():
        raise FileNotFoundError(f"Cached v3 shot not found: {pt_path}")
    entry = torch.load(pt_path, map_location="cpu", weights_only=False)
    if not isinstance(entry, dict):
        raise ValueError(f"Cached v3 shot {pt_path} must be a dict")
    validate_cached_shot_v3(entry, label=str(pt_path))
    return entry


def write_presence_json(
    presence_by_shot: Mapping[str, Mapping[str, bool]],
    cache_dir: Path | str,
) -> Path:
    cdir = Path(cache_dir)
    norm_map: dict[str, dict[str, bool]] = {
        str(k): {str(m): bool(v) for m, v in sorted(flags.items())}
        for k, flags in sorted(presence_by_shot.items(), key=lambda kv: int(kv[0]))
    }
    payload: dict[str, Any] = {"cache_dir": str(cdir), "presence": norm_map}
    payload.update(norm_map)
    return save_json_atomic(payload, cdir / "presence.json", indent=None)


def write_live_end_json(
    live_end_by_shot: Mapping[str, float],
    cache_dir: Path | str,
) -> Path:
    cdir = Path(cache_dir)
    payload = {
        str(k): float(v)
        for k, v in sorted(live_end_by_shot.items(), key=lambda kv: int(kv[0]))
    }
    return save_json_atomic(payload, cdir / "live_end.json", indent=None)


def write_splits_json(
    splits: Mapping[str, Sequence[int]],
    cache_dir: Path | str,
) -> Path:
    cdir = Path(cache_dir)
    payload = {
        split: [int(s) for s in splits[split]]
        for split in ("train", "val", "test")
    }
    return save_json_atomic(payload, cdir / "splits.json", indent=2)
