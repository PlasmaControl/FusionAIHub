"""25 ms MAST v2 frame-code cache builder, manifest validator, and shot loader (zarr-lazy)."""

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

from ... import data as ignite_data
from ...config import FastTSCodecConfig, SpectroCodecConfig, VideoCodecConfig
from ...dynamics_config import ModalitySpec
from .. import cache, transform
from . import (
    actuators,
    camera_align,
    fastts_data,
    fixed_codecs,
    mirnov_data,
    phase_a_codecs,
    timebase,
)

DT_FRAME_S: float = timebase.DT_FRAME_S
MAX_FRAMES: int = timebase.MAX_FRAMES
K0_SEED: int = timebase.K0_SEED
N_PREDICT: int = timebase.N_PREDICT
PLACEHOLDER_CODE: int = 0
PLASMA_IP_THRESHOLD_A: float = timebase.PLASMA_IP_THRESHOLD_A

DEFAULT_V2_ROOT: Path = Path("/models/intermediate/mast/v2_25ms")
DEFAULT_CACHE_DIR: Path = DEFAULT_V2_ROOT / "cache"
DEFAULT_CODECS_DIR: Path = DEFAULT_V2_ROOT / "codecs"
DEFAULT_GATE_STATUS_PATH: Path = DEFAULT_V2_ROOT / "gate_status.json"

# Canonical 12-modality layout for IGNITE on MAST v2 (25 ms, 1,108 tokens/frame).
CANONICAL_MODALITIES: tuple[ModalitySpec, ...] = (
    ModalitySpec("mirnov_omv", "spectro", 192, 1000),
    ModalitySpec("mirnov_cc", "spectro", 192, 1000),
    ModalitySpec("dalpha", "fastts", 50, 1000),
    ModalitySpec("sxr_upper", "fastts", 50, 1000),
    ModalitySpec("sxr_lower", "fastts", 50, 1000),
    ModalitySpec("camera_rgb", "video", 48, 1001),
    ModalitySpec("camera_rgb_stats", "slowts", 2, 65),
    ModalitySpec("efit_scalars", "slowts", 34, 65),
    ModalitySpec("efit_shape_psi", "slowts", 96, 65),
    ModalitySpec("thomson_te", "slowts", 96, 65),
    ModalitySpec("thomson_ne", "slowts", 96, 65),
    ModalitySpec("magnetics_slow", "slowts", 202, 65),
)

MODALITY_MISSING_CODES: dict[str, int | None] = {
    "mirnov_omv": None,
    "mirnov_cc": None,
    "dalpha": None,
    "sxr_upper": None,
    "sxr_lower": None,
    "camera_rgb": camera_align.CAMERA_MISSING_CODE,
    "camera_rgb_stats": camera_align.CAMERA_STATS_MISSING_CODE,
    "efit_scalars": fixed_codecs.FIXED_MISSING_CODE,
    "efit_shape_psi": fixed_codecs.FIXED_MISSING_CODE,
    "thomson_te": fixed_codecs.FIXED_MISSING_CODE,
    "thomson_ne": fixed_codecs.FIXED_MISSING_CODE,
    "magnetics_slow": fixed_codecs.FIXED_MISSING_CODE,
}

FASTTS_MODALITIES: tuple[str, ...] = ("dalpha", "sxr_upper", "sxr_lower")
MIRNOV_MODALITIES: tuple[str, ...] = ("mirnov_omv", "mirnov_cc")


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
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(Path(path), "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def bundle_sha256(paths: Sequence[Path | str]) -> str:
    """Compute combined deterministic SHA-256 hex digest over ordered files."""
    h = hashlib.sha256()
    for p in paths:
        path = Path(p)
        h.update(path.name.encode("utf-8"))
        h.update(b"\0")
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
    return h.hexdigest()


def save_json_atomic(obj: Any, path: Path | str, *, indent: int | None = 2) -> Path:
    """Atomically write JSON to ``path`` via PID-tagged temp file + ``os.replace``."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f"{out.name}.{os.getpid()}.tmp")
    try:
        text = (
            json.dumps(obj, indent=indent, sort_keys=True) + "\n"
            if indent is not None
            else json.dumps(obj, separators=(",", ":"), sort_keys=True) + "\n"
        )
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, out)
    finally:
        tmp.unlink(missing_ok=True)
    return out


def save_pt_atomic(obj: Any, path: Path | str) -> Path:
    """Atomically write a PyTorch serialized object to ``path``."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f"{out.name}.{os.getpid()}.tmp")
    try:
        torch.save(obj, tmp)
        os.replace(tmp, out)
    finally:
        tmp.unlink(missing_ok=True)
    return out


def validate_gate_status(gate_status_path: Path | str) -> dict[str, Any]:
    """Require Phase-A visual gate status file to exist with ``status == 'APPROVED'``."""
    p = Path(gate_status_path)
    if not p.is_file():
        raise FileNotFoundError(f"Phase-A gate status file not found: {p}")
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Failed to parse Phase-A gate status JSON {p}: {exc}") from exc
    if not isinstance(doc, dict):
        raise ValueError(f"Phase-A gate status {p} must be a JSON object")
    status = str(doc.get("status", "")).strip().upper()
    if status != "APPROVED":
        raise RuntimeError(
            f"Phase-A gate status at {p} is {status!r}; expected 'APPROVED' before building cache"
        )
    return doc


def flatten_fsq_codes(
    codes: torch.Tensor | np.ndarray,
    codec_or_levels: Any,
) -> torch.Tensor:
    """Convert FSQ multi-dim digit indices ``(..., D)`` into flat token IDs ``int32`` ``[0, prod(levels))``.

    Matches ``train_dynamics.encode_flat`` and ``eval_dynamics.decode_flat``.
    """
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
        raise ValueError(
            f"Expected last dimension {basis.numel()} for FSQ codes, got {tuple(c.shape)}"
        )
    if bool((c < 0).any()) or bool((c >= levels).any()):
        raise ValueError(
            f"FSQ digit codes out of bounds for levels {levels.tolist()}: "
            f"min={int(c.min())}, max={int(c.max())}"
        )
    flat = (c * basis).sum(dim=-1)
    return flat.to(torch.int32)


def compute_manifest_sha256(manifest_doc: Mapping[str, Any]) -> str:
    """Compute canonical SHA-256 over manifest payload excluding ``manifest_sha256``."""
    payload = {k: v for k, v in manifest_doc.items() if k != "manifest_sha256"}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def build_cache_manifest(
    *,
    codecs_dir: Path | str = DEFAULT_CODECS_DIR,
    cache_v1_dir: Path | str = timebase.CACHE_V1_DEFAULT,
    camera_codec_path: Path | str = camera_align.CAMERA_CODEC_CKPT_DEFAULT,
    camera_fit_dir: Path | str = camera_align.CAMERA_FIT_DIR_DEFAULT,
    camera_frames_dir: Path | str = camera_align.CAMERA_FRAMES_DIR_DEFAULT,
    act_stats: actuators.ActuatorStatsV2 | None = None,
    fixed_bundle: fixed_codecs.FixedCodecBundle | None = None,
    spectro_cfgs: Mapping[str, SpectroCodecConfig] | None = None,
    fastts_cfgs: Mapping[str, FastTSCodecConfig] | None = None,
    camera_cfg: VideoCodecConfig | None = None,
    dt_frame: float = DT_FRAME_S,
    max_frames: int = MAX_FRAMES,
    k0_seed: int = K0_SEED,
    n_predict: int = N_PREDICT,
    t0_start: float = 0.0,
) -> dict[str, Any]:
    """Construct the canonical ``_codec_manifest.json`` payload with artifact SHA-256 provenance."""
    cdir = Path(codecs_dir)
    v1_dir = Path(cache_v1_dir)
    cam_ckpt = Path(camera_codec_path)
    cam_fit = Path(camera_fit_dir)
    cam_frames = Path(camera_frames_dir)

    if act_stats is None:
        act_stats = actuators.ActuatorStatsV2.load(cdir)
    if fixed_bundle is None:
        fixed_bundle = fixed_codecs.FixedCodecBundle.load(cdir / "fixed_codecs")

    # Resolve checkpoint paths & artifact SHA-256s
    mirnov_ckpts = {
        mod: _resolve_best_ckpt(cdir / mod) for mod in MIRNOV_MODALITIES
    }
    fastts_ckpts = {
        mod: _resolve_best_ckpt(cdir / mod) for mod in FASTTS_MODALITIES
    }

    modalities: dict[str, dict[str, Any]] = {}
    for mod in MIRNOV_MODALITIES:
        cfg_s = spectro_cfgs[mod] if spectro_cfgs and mod in spectro_cfgs else None
        n_tok = int(cfg_s.n_tok) if cfg_s is not None else 192
        vocab = int(cfg_s.codebook_size) if cfg_s is not None else 1000
        modalities[mod] = {
            "family": "spectro",
            "n_tok": n_tok,
            "codebook_size": vocab,
            "missing_code": None,
            "ckpt_path": str(mirnov_ckpts[mod]),
            "ckpt_sha256": file_sha256(mirnov_ckpts[mod]),
        }

    for mod in FASTTS_MODALITIES:
        cfg_f = fastts_cfgs[mod] if fastts_cfgs and mod in fastts_cfgs else None
        if cfg_f is None:
            ckpt_meta = torch.load(fastts_ckpts[mod], map_location="cpu", weights_only=False)
            raw_cfg = ckpt_meta.get("cfg") or ckpt_meta.get("config")
            n_tok = (
                int(raw_cfg["n_tok"])
                if isinstance(raw_cfg, Mapping) and "n_tok" in raw_cfg
                else int(raw_cfg.n_tok)
            )
            vocab = (
                int(raw_cfg["codebook_size"])
                if isinstance(raw_cfg, Mapping) and "codebook_size" in raw_cfg
                else int(raw_cfg.codebook_size)
            )
        else:
            n_tok = int(cfg_f.n_tok)
            vocab = int(cfg_f.codebook_size)
        modalities[mod] = {
            "family": "fastts",
            "n_tok": n_tok,
            "codebook_size": vocab,
            "missing_code": None,
            "dead_channels": list(fastts_data.FASTTS_DEAD_CHANNELS.get(mod, ())),
            "ckpt_path": str(fastts_ckpts[mod]),
            "ckpt_sha256": file_sha256(fastts_ckpts[mod]),
        }

    cam_n_tok = int(camera_cfg.n_tok) if camera_cfg is not None else 48
    cam_n_codes = int(camera_cfg.codebook_size) if camera_cfg is not None else 1000
    modalities["camera_rgb"] = {
        "family": "video",
        "n_tok": cam_n_tok,
        "codebook_size": cam_n_codes + 1,
        "n_codes": cam_n_codes,
        "missing_code": cam_n_codes,
        "ckpt_path": str(cam_ckpt),
        "ckpt_sha256": file_sha256(cam_ckpt),
    }
    modalities["camera_rgb_stats"] = {
        "family": "slowts",
        "n_tok": 2,
        "codebook_size": camera_align.CAMERA_STATS_MISSING_CODE + 1,
        "n_bins": camera_align.CAMERA_STATS_MISSING_CODE,
        "missing_code": camera_align.CAMERA_STATS_MISSING_CODE,
    }

    for grp in fixed_codecs.GROUP_NAMES:
        fc = fixed_bundle.codecs[grp]
        modalities[grp] = {
            "family": "slowts",
            "n_tok": int(fc.n_tok),
            "codebook_size": int(fc.codebook_size),
            "n_bins": int(fc.grids.n_bins),
            "missing_code": int(fc.missing_code),
        }

    act_manifest = act_stats.to_manifest_dict()
    act_manifest["total_dim"] = int(sum(act_manifest["channels"]))
    act_manifest["mu"] = [float(x) for x in act_stats.mu]
    act_manifest["sd"] = [float(x) for x in act_stats.sd]
    act_manifest["n_train_shots"] = int(act_stats.n_train_shots)
    act_manifest["n_valid_frames"] = [int(x) for x in act_stats.n_valid_frames]

    artifacts: dict[str, dict[str, str]] = {
        "cache_v1_stats": {
            "path": str(v1_dir / "stats.npz"),
            "sha256": file_sha256(v1_dir / "stats.npz"),
        },
        "mirnov_norm_stats": {
            "path": str(cdir / "mirnov_norm_stats.npz"),
            "sha256": bundle_sha256(
                [cdir / "mirnov_norm_stats.npz", cdir / "mirnov_norm_stats.json"]
            ),
        },
        "fixed_codecs": {
            "path": str(cdir / "fixed_codecs" / "fixed_codecs.npz"),
            "sha256": bundle_sha256(
                [
                    cdir / "fixed_codecs" / "fixed_codecs.npz",
                    cdir / "fixed_codecs" / "fixed_codecs.json",
                ]
            ),
        },
        "actuator_stats_v2": {
            "path": str(cdir / "actuator_stats_v2.npz"),
            "sha256": bundle_sha256(
                [cdir / "actuator_stats_v2.npz", cdir / "actuator_stats_v2.json"]
            ),
        },
        "camera_codec": {
            "path": str(cam_ckpt),
            "sha256": file_sha256(cam_ckpt),
        },
        "camera_fit": {
            "path": str(cam_fit / "camera_fit.npz"),
            "sha256": bundle_sha256(
                [cam_fit / "camera_fit.npz", cam_fit / "camera_fit.json"]
            ),
        },
        "camera_frames_index": {
            "path": str(cam_frames / "index.json"),
            "sha256": file_sha256(cam_frames / "index.json"),
        },
    }
    for mod in MIRNOV_MODALITIES:
        artifacts[mod] = {
            "path": str(mirnov_ckpts[mod]),
            "sha256": file_sha256(mirnov_ckpts[mod]),
        }
    for mod in FASTTS_MODALITIES:
        artifacts[mod] = {
            "path": str(fastts_ckpts[mod]),
            "sha256": file_sha256(fastts_ckpts[mod]),
        }

    doc: dict[str, Any] = {
        "schema_version": "mast_v2_25ms_cache_v1",
        "dt_frame": float(dt_frame),
        "dt_frame_s": float(dt_frame),
        "max_frames": int(max_frames),
        "k0_seed": int(k0_seed),
        "n_predict": int(n_predict),
        "t0_start": float(t0_start),
        "plasma_ip_threshold_A": float(PLASMA_IP_THRESHOLD_A),
        "total_tokens_per_frame": int(sum(int(m["n_tok"]) for m in modalities.values())),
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


def validate_cache_manifest(
    manifest_path: Path | str,
    *,
    check_files: bool = False,
) -> dict[str, Any]:
    """Validate a 25 ms cache ``_codec_manifest.json`` integrity and schema.

    Raises ``ValueError`` / ``KeyError`` / ``FileNotFoundError`` on any missing
    required field, unknown/tampered key, SHA-256 mismatch, or invalid geometry.
    """
    p = Path(manifest_path)
    if p.is_dir():
        p = p / "_codec_manifest.json"
    if not p.is_file():
        raise FileNotFoundError(f"Cache manifest not found: {p}")
    doc = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        raise ValueError(f"Cache manifest {p} must be a JSON object")

    dt_val = float(doc.get("dt_frame", doc.get("dt_frame_s", -1.0)))
    if not math.isclose(dt_val, DT_FRAME_S, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError(f"Invalid dt_frame={dt_val}; expected {DT_FRAME_S}")
    if int(doc.get("max_frames", -1)) != MAX_FRAMES:
        raise ValueError(
            f"Invalid max_frames={doc.get('max_frames')}; expected {MAX_FRAMES}"
        )
    if float(doc.get("t0_start", -1.0)) != 0.0:
        raise ValueError(f"Invalid t0_start={doc.get('t0_start')}; expected 0.0")

    mods = doc.get("modalities")
    if not isinstance(mods, dict) or not (10 <= len(mods) <= 13):
        raise ValueError(f"Invalid modalities map in {p}")
    for m_name, m_info in mods.items():
        if not isinstance(m_info, dict):
            raise ValueError(f"Modality entry {m_name!r} must be a dict")
        if int(m_info.get("n_tok", 0)) <= 0 or int(m_info.get("codebook_size", 0)) <= 0:
            raise ValueError(f"Modality {m_name!r} has invalid n_tok/codebook_size")

    act = doc.get("actuators")
    if not isinstance(act, dict):
        raise ValueError(f"Missing actuators section in {p}")
    if int(act.get("total_dim", -1)) != 2 * actuators.D_ACT:
        raise ValueError(
            f"Invalid actuators.total_dim={act.get('total_dim')}; expected {2 * actuators.D_ACT}"
        )

    recorded_sha = doc.get("manifest_sha256")
    if not isinstance(recorded_sha, str) or len(recorded_sha) != 64:
        raise ValueError(f"Missing or malformed manifest_sha256 in {p}")
    expected_sha = compute_manifest_sha256(doc)
    if recorded_sha != expected_sha:
        raise ValueError(
            f"Cache manifest SHA-256 mismatch in {p}: recorded={recorded_sha}, computed={expected_sha}"
        )

    # Guard against unhashed or malformed top-level sha fields even if recomputed.
    for key, val in doc.items():
        if "sha" in str(key).lower() and key != "manifest_sha256":
            raise ValueError(f"Unexpected SHA field {key!r}={val!r} in manifest {p}")

    artifacts = doc.get("artifacts", {})
    if not isinstance(artifacts, dict) or not artifacts:
        raise ValueError(f"Missing artifacts SHA-256 table in {p}")
    for art_name, art_meta in artifacts.items():
        if not isinstance(art_meta, dict) or "sha256" not in art_meta or "path" not in art_meta:
            raise ValueError(f"Malformed artifact entry {art_name!r} in {p}")
        sha_s = str(art_meta["sha256"])
        if len(sha_s) != 64:
            raise ValueError(f"Malformed sha256 for artifact {art_name!r}: {sha_s!r}")
        if check_files:
            ap = Path(art_meta["path"])
            if not ap.is_file():
                raise FileNotFoundError(f"Manifest artifact {art_name!r} missing: {ap}")
            if art_name == "mirnov_norm_stats":
                actual = bundle_sha256([ap, ap.with_suffix(".json")])
            elif art_name == "fixed_codecs":
                actual = bundle_sha256([ap, ap.with_suffix(".json")])
            elif art_name == "actuator_stats_v2":
                actual = bundle_sha256([ap, ap.with_suffix(".json")])
            elif art_name == "camera_fit":
                actual = bundle_sha256([ap, ap.with_suffix(".json")])
            elif art_name == "actuators_out_codec":
                actual = bundle_sha256([ap, ap.with_suffix(".json")])
            else:
                actual = file_sha256(ap)
            if actual != sha_s:
                raise ValueError(
                    f"Artifact {art_name!r} SHA-256 mismatch: manifest={sha_s}, disk={actual}"
                )
    return doc


def _resolve_best_ckpt(mod_dir: Path) -> Path:
    for cand in (
        mod_dir / "best.pt",
        mod_dir / "codec_final.pt",
        mod_dir / "arm_b" / "best.pt",
        mod_dir / "arm_b" / "codec_final.pt",
    ):
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"No best/final checkpoint found under {mod_dir}")


@dataclass
class LoadedV2Encoders:
    """Loaded Phase-A codecs, normalization stats, fixed bundle, and lookup tables."""

    device: torch.device
    spectro_codecs: dict[str, tuple[torch.nn.Module, SpectroCodecConfig]]
    fastts_codecs: dict[str, tuple[torch.nn.Module, FastTSCodecConfig]]
    camera_codec: torch.nn.Module
    camera_cfg: VideoCodecConfig
    camera_fit: Any
    camera_frames_dir: Path
    camera_shots_index: dict[str, Any]
    fixed_bundle: fixed_codecs.FixedCodecBundle
    act_stats: actuators.ActuatorStatsV2
    mirnov_norm_stats: dict[str, dict[str, Any]]
    tokeye_audit: dict[str, dict[int, dict[str, Any]]]
    ip_stats: transform.ChannelStats
    power_nbi_stats: transform.ChannelStats | None
    cache_v1_dir: Path
    zarr_root: Path
    level1_act_dir: Path
    level2_dir: Path


def load_v2_encoders(
    *,
    device: str | torch.device = "cuda:0",
    codecs_dir: Path | str = DEFAULT_CODECS_DIR,
    cache_v1_dir: Path | str = timebase.CACHE_V1_DEFAULT,
    zarr_root: Path | str = mirnov_data.DEFAULT_ZARR_ROOT,
    level1_act_dir: Path | str = actuators.LEVEL1_ACT_DEFAULT,
    level2_dir: Path | str = actuators.LEVEL2_DEFAULT,
    tokeye_scores_dir: Path | str = phase_a_codecs.DEFAULT_TOKEYE_SCORES_DIR,
    camera_codec_path: Path | str = camera_align.CAMERA_CODEC_CKPT_DEFAULT,
    camera_fit_dir: Path | str = camera_align.CAMERA_FIT_DIR_DEFAULT,
    camera_frames_dir: Path | str = camera_align.CAMERA_FRAMES_DIR_DEFAULT,
) -> LoadedV2Encoders:
    """Load all Phase-A learned/fixed codecs and lookup tables onto ``device``."""
    dev = torch.device(device)
    cdir = Path(codecs_dir)
    v1_dir = Path(cache_v1_dir)

    spectro_codecs: dict[str, tuple[torch.nn.Module, SpectroCodecConfig]] = {}
    for mod in MIRNOV_MODALITIES:
        ckpt_p = _resolve_best_ckpt(cdir / mod)
        codec, cfg, _ = phase_a_codecs.load_spectro_checkpoint(ckpt_p, device=dev)
        spectro_codecs[mod] = (codec, cfg)

    fastts_codecs: dict[str, tuple[torch.nn.Module, FastTSCodecConfig]] = {}
    for mod in FASTTS_MODALITIES:
        ckpt_p = _resolve_best_ckpt(cdir / mod)
        codec, cfg, _ = phase_a_codecs.load_fastts_checkpoint(ckpt_p, device=dev)
        fastts_codecs[mod] = (codec, cfg)

    cam_codec, cam_cfg = camera_align.load_camera_codec(camera_codec_path, device=dev)
    cam_fit = camera_align.load_camera_fit(camera_fit_dir)
    cam_frames_path = Path(camera_frames_dir)
    idx_file = cam_frames_path / "index.json"
    cam_idx: dict[str, Any] = {}
    if idx_file.is_file():
        cam_idx = json.loads(idx_file.read_text(encoding="utf-8")).get("shots", {})

    fixed_bundle = fixed_codecs.FixedCodecBundle.load(cdir / "fixed_codecs")
    act_stats = actuators.ActuatorStatsV2.load(cdir)
    mirnov_norm = mirnov_data.load_mirnov_norm_stats(cdir)
    tokeye_audit = phase_a_codecs.load_tokeye_audit(tokeye_scores_dir)

    v1_stats = transform.load_stats(v1_dir / "stats.npz")
    ip_stats = v1_stats[timebase.PLASMA_IP_SIGNAL]
    nbi_stats = v1_stats.get("summary-power_nbi")

    return LoadedV2Encoders(
        device=dev,
        spectro_codecs=spectro_codecs,
        fastts_codecs=fastts_codecs,
        camera_codec=cam_codec,
        camera_cfg=cam_cfg,
        camera_fit=cam_fit,
        camera_frames_dir=cam_frames_path,
        camera_shots_index=cam_idx,
        fixed_bundle=fixed_bundle,
        act_stats=act_stats,
        mirnov_norm_stats=mirnov_norm,
        tokeye_audit=tokeye_audit,
        ip_stats=ip_stats,
        power_nbi_stats=nbi_stats,
        cache_v1_dir=v1_dir,
        zarr_root=Path(zarr_root),
        level1_act_dir=Path(level1_act_dir),
        level2_dir=Path(level2_dir),
    )


def _pad_codes_int32(codes_live: torch.Tensor, f_pad: int) -> torch.Tensor:
    c = codes_live.to(dtype=torch.int32).cpu()
    n_live, n_tok = int(c.shape[0]), int(c.shape[1])
    if n_live >= f_pad:
        return c[:f_pad]
    out = torch.full((f_pad, n_tok), PLACEHOLDER_CODE, dtype=torch.int32)
    out[:n_live] = c
    return out


def _encode_mirnov_shot(
    shot_id: int,
    modality: str,
    window_t0: float,
    n_live: int,
    f_pad: int,
    encoders: LoadedV2Encoders,
    *,
    batch_size: int = 64,
) -> tuple[torch.Tensor, bool]:
    codec, cfg = encoders.spectro_codecs[modality]
    n_tok = int(cfg.n_tok)
    loaded = mirnov_data.load_raw_mirnov_zarr(
        shot_id, modality, zarr_root=encoders.zarr_root
    )
    if loaded is None:
        return torch.full((f_pad, n_tok), PLACEHOLDER_CODE, dtype=torch.int32), False

    raw, t_mir = loaded
    audit_info = encoders.tokeye_audit.get(modality, {}).get(int(shot_id))
    probe_ok = (
        [bool(b) for b in audit_info.get("probe_ok", [True, True, True])]
        if audit_info is not None
        else [True, True, True]
    )
    fill_ok = modality == "mirnov_cc"
    norm_st = encoders.mirnov_norm_stats.get(modality)

    segs: list[np.ndarray] = []
    frame_has_valid = np.zeros(n_live, dtype=bool)
    for f in range(n_live):
        seg, nan_mask = mirnov_data.slice_mirnov_frame(
            raw, t_mir, float(window_t0) + f * DT_FRAME_S
        )
        seg_f, _, true_nm = mirnov_data.prepare_mirnov_raw_frame(
            seg,
            nan_mask,
            probe_ok,
            shot_id=shot_id,
            modality=modality,
            norm_stats=norm_st,
            fill_unhealthy_with_ok=fill_ok,
        )
        frame_has_valid[f] = bool(np.any(true_nm < 0.5))
        segs.append(seg_f)

    if not bool(frame_has_valid.any()):
        return torch.full((f_pad, n_tok), PLACEHOLDER_CODE, dtype=torch.int32), False

    seg_all = np.stack(segs, axis=0)  # (n_live, 3, 12500)
    live_codes = torch.full((n_live, n_tok), PLACEHOLDER_CODE, dtype=torch.int32)
    valid_frames = np.flatnonzero(frame_has_valid)
    with torch.no_grad():
        for lo in range(0, valid_frames.size, max(1, int(batch_size))):
            f_idx = valid_frames[lo : lo + max(1, int(batch_size))]
            seg_t = torch.from_numpy(seg_all[f_idx]).to(encoders.device, dtype=torch.float32)
            sp = ignite_data.log_power_stft(seg_t, cfg)
            for b_i in range(sp.shape[0]):
                for ch in range(3):
                    is_zero = float(seg_t[b_i, ch].abs().max().item()) == 0.0
                    if (not fill_ok and not probe_ok[ch]) or is_zero:
                        sp[b_i, ch].zero_()
            flat = _encode_flat_td(codec, sp).to(torch.int32).cpu()
            live_codes[torch.from_numpy(f_idx)] = flat

    return _pad_codes_int32(live_codes, f_pad), True


def _encode_fastts_shot(
    shot_data_map: Mapping[str, cache.CachedSignal | None],
    modality: str,
    window_t0: float,
    n_live: int,
    f_pad: int,
    encoders: LoadedV2Encoders,
    *,
    batch_size: int = 64,
) -> tuple[torch.Tensor, bool]:
    codec, cfg = encoders.fastts_codecs[modality]
    n_tok = int(cfg.n_tok)
    sig_name, _ = fastts_data.FASTTS_SIGNALS[modality]
    cs = shot_data_map.get(sig_name)
    if cs is None or cs.values.shape[-1] == 0:
        return torch.full((f_pad, n_tok), PLACEHOLDER_CODE, dtype=torch.int32), False

    frames, valid_mask = fastts_data.extract_fastts_frames(
        cs.values,
        float(cs.t0),
        float(cs.dt),
        float(window_t0),
        n_live,
    )
    healthy_idx = fastts_data.fastts_healthy_channel_indices(modality)
    frame_valid = valid_mask[:, healthy_idx, :].any(axis=(1, 2))
    if not bool(frame_valid.any()):
        return torch.full((f_pad, n_tok), PLACEHOLDER_CODE, dtype=torch.int32), False

    valid_idx = np.flatnonzero(frame_valid)
    codes_4d = fastts_data.encode_fastts_frames_25ms(
        codec,
        cfg,
        frames[valid_idx],
        modality,
        device=encoders.device,
        batch_size=batch_size,
    )
    flat_valid = flatten_fsq_codes(codes_4d, codec).cpu()
    live_codes = torch.full((n_live, n_tok), PLACEHOLDER_CODE, dtype=torch.int32)
    live_codes[torch.from_numpy(valid_idx)] = flat_valid
    return _pad_codes_int32(live_codes, f_pad), True


def encode_shot_25ms(
    shot_id: int | str,
    encoders: LoadedV2Encoders,
) -> tuple[dict[str, Any] | None, str]:
    """Encode one MAST shot onto the 25 ms padded frame-cache entry dict.

    Returns ``(entry_dict, "ok")`` or ``(None, reason)`` when the shot has no
    plasma window above ``PLASMA_IP_THRESHOLD_A``.
    """
    shot = int(shot_id)
    h5_path = encoders.cache_v1_dir / "shots" / f"{shot}.h5"
    if not h5_path.is_file():
        return None, "missing_h5"

    h5_signals = (
        list(fixed_codecs.ALL_FIXED_SIGNALS)
        + [timebase.PLASMA_IP_SIGNAL]
        + [sig for sig, _ in fastts_data.FASTTS_SIGNALS.values()]
    )
    # Deduplicate while preserving order (`summary-ip` is in BOTH)
    seen: set[str] = set()
    uniq_signals: list[str] = []
    for s in h5_signals:
        if s not in seen:
            seen.add(s)
            uniq_signals.append(s)

    sd = cache.read_shot(h5_path, uniq_signals)
    grid, reason = timebase.plasma_frame_range_25ms(sd, encoders.ip_stats)
    if grid is None:
        return None, reason

    n_live = int(grid["n_live_frames"])
    f_pad = int(grid["padded_frames"])
    window_t0 = float(grid["window_t0"])
    live_end_s = float(grid["live_end_s"])
    live_mask_t = torch.from_numpy(np.asarray(grid["live_mask"], dtype=np.float32))

    codes: dict[str, torch.Tensor] = {}
    present: dict[str, bool] = {}

    # 1. Mirnov 500 kHz SpectroCodecs
    for mod in MIRNOV_MODALITIES:
        c_mod, p_mod = _encode_mirnov_shot(shot, mod, window_t0, n_live, f_pad, encoders)
        codes[mod] = c_mod
        present[mod] = bool(p_mod)

    # 2. FastTS 50 kHz codecs (D-alpha, SXR upper/lower)
    for mod in FASTTS_MODALITIES:
        c_mod, p_mod = _encode_fastts_shot(sd, mod, window_t0, n_live, f_pad, encoders)
        codes[mod] = c_mod
        present[mod] = bool(p_mod)

    # 3. Camera RGB + stats (use camera_fit's empirical convention when convention=None)
    cam_info = encoders.camera_shots_index.get(str(shot))
    if encoders.camera_shots_index and (cam_info is None or cam_info.get("status") != "ok"):
        cam_npz: Path | None = None
    else:
        cand = encoders.camera_frames_dir / f"{shot}.npz"
        cam_npz = cand if cand.is_file() else None
    cam_live, stats_live, cam_present = camera_align.encode_camera_25ms(
        encoders.camera_codec,
        encoders.camera_fit,
        cam_npz,
        window_t0=window_t0,
        n_frames=n_live,
        dt_frame=DT_FRAME_S,
        convention=None,
    )
    codes["camera_rgb"] = _pad_codes_int32(cam_live, f_pad)
    codes["camera_rgb_stats"] = _pad_codes_int32(stats_live, f_pad)
    present["camera_rgb"] = bool(cam_present)
    present["camera_rgb_stats"] = bool(cam_present)

    # 4. Grouped 25 ms fixed codecs (vocab 65)
    fc_codes, fc_present = encoders.fixed_bundle.encode_frame(
        sd,
        window_t0,
        n_live,
        padded_frames=f_pad,
        dt_frame=DT_FRAME_S,
    )
    for grp in fixed_codecs.GROUP_NAMES:
        codes[grp] = fc_codes[grp].to(dtype=torch.int32).cpu()
        present[grp] = bool(fc_present[grp])

    # 5. Actuators v2 (standardized + validity flags -> float16 (F_pad, 108))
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

    vocabs = {m.name: int(m.codebook_size) for m in CANONICAL_MODALITIES}
    entry: dict[str, Any] = {
        "codes": codes,
        "actuators": act_f16,
        "actuator_valid": act_valid.to(torch.bool).cpu(),
        "n_live_frames": int(n_live),
        "n_frames": int(f_pad),
        "live_mask": live_mask_t,
        "live": live_mask_t,
        "t0": float(window_t0),
        "live_end_s": float(live_end_s),
        "vocabs": vocabs,
        "present": present,
    }
    return entry, "ok"


def load_cached_shot_25ms(cache_dir: Path | str, shot_id: int | str) -> dict[str, Any]:
    """Load and validate a cached 25 ms shot ``{shot_id}.pt`` entry."""
    cdir = Path(cache_dir)
    pt_path = cdir / f"{int(shot_id)}.pt"
    if not pt_path.is_file():
        raise FileNotFoundError(f"Cached shot not found: {pt_path}")
    entry = torch.load(pt_path, map_location="cpu", weights_only=False)
    if not isinstance(entry, dict):
        raise ValueError(f"Cached shot {pt_path} must be a dict")
    for req in ("codes", "actuators", "actuator_valid"):
        if req not in entry:
            raise KeyError(f"Cached shot {pt_path} missing required key {req!r}")
    live = entry.get("live_mask")
    if live is None:
        live = entry.get("live")
    if live is None:
        raise KeyError(f"Cached shot {pt_path} missing 'live_mask'/'live'")
    n_live = int(entry.get("n_live_frames", entry.get("n_frames")))
    live_t = torch.as_tensor(live, dtype=torch.float32)
    if live_t.shape[0] < MAX_FRAMES:
        raise ValueError(f"Cached shot {pt_path} live_mask length {live_t.shape[0]} < {MAX_FRAMES}")
    if not bool((live_t[:n_live] == 1.0).all()):
        raise ValueError(f"Cached shot {pt_path} live_mask[:{n_live}] not all 1.0")
    if n_live < live_t.shape[0] and not bool((live_t[n_live:] == 0.0).all()):
        raise ValueError(f"Cached shot {pt_path} padded tail live_mask[{n_live}:] not all 0.0")
    if not bool(torch.isfinite(entry["actuators"].float()).all()):
        raise ValueError(f"Cached shot {pt_path} has non-finite actuators")
    return entry


def write_presence_json(
    presence_by_shot: Mapping[str, Mapping[str, bool]],
    cache_dir: Path | str,
) -> Path:
    """Write ``_presence.json`` supporting both ``doc['presence'][shot]`` and ``doc[shot]``."""
    cdir = Path(cache_dir)
    norm_map: dict[str, dict[str, bool]] = {
        str(k): {str(m): bool(v) for m, v in sorted(flags.items())}
        for k, flags in sorted(presence_by_shot.items(), key=lambda kv: int(kv[0]))
    }
    payload: dict[str, Any] = {
        "cache_dir": str(cdir),
        "presence": norm_map,
    }
    payload.update(norm_map)
    return save_json_atomic(payload, cdir / "_presence.json", indent=None)


def write_live_end_json(
    live_end_by_shot: Mapping[str, float],
    cache_dir: Path | str,
) -> Path:
    """Write ``live_end.json`` mapping ``shot_str -> (n_live - 0.5) * 0.025``."""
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
    """Write frozen ``splits.json`` into ``cache_dir``."""
    cdir = Path(cache_dir)
    payload = {
        split: [int(s) for s in splits[split]]
        for split in ("train", "val", "test")
    }
    return save_json_atomic(payload, cdir / "splits.json", indent=2)
