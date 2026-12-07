"""5 ms FAIR-MAST v4 frame-code cache builder (19 modalities, 596 tok/f, 128-D actuators, <EOS>/phase labels)."""

from __future__ import annotations

import json
import math
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ...config import FastTSCodecConfig, SpectroCodecConfig, VideoCodecConfig

with warnings.catch_warnings():
    warnings.filterwarnings(
        "ignore", message=r".*torch\.jit\.script.*is deprecated.*", category=FutureWarning
    )
    from ...video_codec import VideoCodec
    from .. import transform
    from ..v2 import camera_align
from ..v3 import (
    fastts_data_v3,
    fixed_codecs,
    frame_cache as frame_cache_v3,
    group5_tasks,
    mirnov_data_v3,
    phase_a_codecs,
)
from . import actuators_v4, codecs_v4, timebase_v4

DT_FRAME_S: float = timebase_v4.DT_FRAME_S
TRAIN_FRAMES: int = timebase_v4.TRAIN_FRAMES
EVAL_ROLLOUT_FRAMES: int = timebase_v4.EVAL_ROLLOUT_FRAMES
MAX_EVAL_FRAMES: int = timebase_v4.MAX_EVAL_FRAMES
MIN_PADDED_FRAMES: int = timebase_v4.MIN_PADDED_FRAMES
PLACEHOLDER_CODE: int = timebase_v4.PLACEHOLDER_CODE

CANONICAL_MODALITIES_V4 = timebase_v4.CANONICAL_MODALITIES_V4
ORDERED_SOFT_MODALITIES_V4 = timebase_v4.ORDERED_SOFT_MODALITIES_V4
MIRNOV_MODALITIES_V4 = timebase_v4.MIRNOV_MODALITIES_V4
FASTTS_MODALITIES_V4 = timebase_v4.FASTTS_MODALITIES_V4
TOTAL_TOKENS_PER_FRAME_V4 = timebase_v4.TOTAL_TOKENS_PER_FRAME_V4

# Re-export atomic helpers & hashing from v3
file_sha256 = frame_cache_v3.file_sha256
bundle_sha256 = frame_cache_v3.bundle_sha256
save_json_atomic = frame_cache_v3.save_json_atomic
save_pt_atomic = frame_cache_v3.save_pt_atomic
flatten_fsq_codes = frame_cache_v3.flatten_fsq_codes
compute_manifest_sha256 = frame_cache_v3.compute_manifest_sha256
write_presence_json = frame_cache_v3.write_presence_json
write_live_end_json = frame_cache_v3.write_live_end_json
write_splits_json = frame_cache_v3.write_splits_json


def _pad_codes_i16(t: torch.Tensor, f_pad: int) -> torch.Tensor:
    n = int(t.shape[0])
    if n >= f_pad:
        return t[:f_pad].to(torch.int16)
    pad = torch.full((f_pad - n, t.shape[1]), PLACEHOLDER_CODE, dtype=torch.int16)
    return torch.cat([t.to(torch.int16), pad], dim=0)


def _pad_weights_f16(t: torch.Tensor, f_pad: int) -> torch.Tensor:
    n = int(t.shape[0])
    if n >= f_pad:
        return t[:f_pad].to(torch.float16)
    pad = torch.zeros((f_pad - n, t.shape[1]), dtype=torch.float16)
    return torch.cat([t.to(torch.float16), pad], dim=0)


@dataclass
class LoadedV4Encoders:
    """In-memory v4 encoders reusing v3's 5 Phase-A codecs + camera_rgb + v4 Tier-1 codecs."""

    device: torch.device
    v3_codecs_dir: Path
    v4_codecs_dir: Path
    cache_v1_dir: Path
    zarr_root: Path
    level1_dir: Path
    level1_act_dir: Path
    level2_dir: Path
    camera_frames_dir: Path

    # Reused frozen v3/v2 codecs (ZERO retraining!)
    spectro_codecs: dict[str, tuple[torch.nn.Module, SpectroCodecConfig]]
    mirnov_norm_stats: dict[str, dict[str, Any]]
    tokeye_audit: dict[str, dict[int, dict[str, Any]]]
    fastts_codecs: dict[str, tuple[torch.nn.Module, FastTSCodecConfig]]  # dalpha, sxr_upper, sxr_lower + optional sxr_tangential
    fastts_perm_dead: dict[str, tuple[int, ...]]
    camera_codec: VideoCodec
    camera_cfg: VideoCodecConfig
    camera_fit: Any
    camera_stats_codec_v3: fixed_codecs.CameraStatsCodecV3
    camera_shots_index: dict[str, Any]
    fixed_bundle_v3: fixed_codecs.FixedCodecBundleV3
    all_v1_stats: dict[str, transform.ChannelStats]
    ip_stats: transform.ChannelStats
    power_nbi_stats: transform.ChannelStats | None

    # New v4 artifacts
    act_stats_v4: actuators_v4.ActuatorStatsV4
    tier1_fixed_v4: codecs_v4.Tier1FixedCodecsV4
    sxr_tangential_norm_stats: codecs_v4.SxrTangentialNormStats | None


def load_v4_encoders(
    *,
    device: torch.device | str = "cpu",
    v3_codecs_dir: Path | str = timebase_v4.DEFAULT_V3_CODECS_DIR,
    v4_codecs_dir: Path | str = timebase_v4.DEFAULT_V4_CODECS_DIR,
    cache_v1_dir: Path | str = timebase_v4.CACHE_V1_DEFAULT,
    zarr_root: Path | str = timebase_v4.TOKAMARK_ZARR_DEFAULT,
    level1_dir: Path | str = timebase_v4.LEVEL1_DEFAULT,
    level1_act_dir: Path | str = timebase_v4.LEVEL1_ACT_DEFAULT,
    level2_dir: Path | str = timebase_v4.LEVEL2_DEFAULT,
    tokeye_scores_dir: Path | str = phase_a_codecs.DEFAULT_TOKEYE_SCORES_DIR,
    sxr_liveness_path: Path | str = fastts_data_v3.DEFAULT_SXR_LIVENESS_PATH,
    camera_codec_path: Path | str = camera_align.CAMERA_CODEC_CKPT_DEFAULT,
    camera_fit_dir: Path | str = camera_align.CAMERA_FIT_DIR_DEFAULT,
    camera_frames_dir: Path | str = camera_align.CAMERA_FRAMES_DIR_DEFAULT,
) -> LoadedV4Encoders:
    """Load all v3 reused codecs + v4 Tier-1 codecs onto ``device``."""
    dev = torch.device(device)
    v3_cdir = Path(v3_codecs_dir)
    v4_cdir = Path(v4_codecs_dir)
    v1_dir = Path(cache_v1_dir)

    spectro_codecs = {
        mod: phase_a_codecs.load_spectro_v3_checkpoint(
            frame_cache_v3._resolve_best_ckpt(v3_cdir / mod), device=dev
        )[:2]
        for mod in MIRNOV_MODALITIES_V4
    }
    mirnov_norm_stats = mirnov_data_v3.load_mirnov_norm_stats(v3_cdir)
    tokeye_audit = phase_a_codecs.load_tokeye_audit(tokeye_scores_dir)

    fastts_codecs: dict[str, tuple[torch.nn.Module, FastTSCodecConfig]] = {
        mod: phase_a_codecs.load_fastts_v3_checkpoint(
            frame_cache_v3._resolve_best_ckpt(v3_cdir / mod), device=dev
        )[:2]
        for mod in timebase_v4.V3_REUSED_FASTTS_MODALITIES
    }
    # Load v4 sxr_tangential FastTS5msCodec if trained & present
    sxr_t_dir = v4_cdir / "sxr_tangential"
    if sxr_t_dir.is_dir():
        try:
            fastts_codecs["sxr_tangential"] = phase_a_codecs.load_fastts_v3_checkpoint(
                frame_cache_v3._resolve_best_ckpt(sxr_t_dir), device=dev
            )[:2]
        except FileNotFoundError:
            pass

    fastts_perm_dead = {
        mod: fastts_data_v3.permanently_dead_channels_from_audit(mod, sxr_liveness_path)
        for mod in timebase_v4.V3_REUSED_FASTTS_MODALITIES
    }

    camera_codec, camera_cfg = camera_align.load_camera_codec(camera_codec_path, device=dev)
    camera_fit = camera_align.load_camera_fit(Path(camera_fit_dir))
    camera_stats_codec_v3 = fixed_codecs.CameraStatsCodecV3.from_camera_fit(camera_fit)
    cam_idx_path = Path(camera_frames_dir) / "index.json"
    camera_shots_index = (
        json.loads(cam_idx_path.read_text(encoding="utf-8")).get("shots", {})
        if cam_idx_path.is_file()
        else {}
    )

    fixed_bundle_v3 = fixed_codecs.FixedCodecBundleV3.load(v3_cdir / "fixed_codecs")
    all_v1_stats = transform.load_stats(v1_dir / "stats.npz")
    ip_stats = all_v1_stats[timebase_v4.PLASMA_IP_SIGNAL]
    power_nbi_stats = all_v1_stats.get("summary-power_nbi")

    act_stats_v4 = actuators_v4.ActuatorStatsV4.load(v4_cdir)
    tier1_fixed_v4 = codecs_v4.Tier1FixedCodecsV4.load(v4_cdir / "tier1_fixed_codecs")
    sxr_t_stats_path = v4_cdir / "sxr_tangential_stats.json"
    sxr_t_stats = (
        codecs_v4.SxrTangentialNormStats.load(sxr_t_stats_path)
        if sxr_t_stats_path.is_file()
        else None
    )

    return LoadedV4Encoders(
        device=dev,
        v3_codecs_dir=v3_cdir,
        v4_codecs_dir=v4_cdir,
        cache_v1_dir=v1_dir,
        zarr_root=Path(zarr_root),
        level1_dir=Path(level1_dir),
        level1_act_dir=Path(level1_act_dir),
        level2_dir=Path(level2_dir),
        camera_frames_dir=Path(camera_frames_dir),
        spectro_codecs=spectro_codecs,
        mirnov_norm_stats=mirnov_norm_stats,
        tokeye_audit=tokeye_audit,
        fastts_codecs=fastts_codecs,
        fastts_perm_dead=fastts_perm_dead,
        camera_codec=camera_codec,
        camera_cfg=camera_cfg,
        camera_fit=camera_fit,
        camera_stats_codec_v3=camera_stats_codec_v3,
        camera_shots_index=camera_shots_index,
        fixed_bundle_v3=fixed_bundle_v3,
        all_v1_stats=all_v1_stats,
        ip_stats=ip_stats,
        power_nbi_stats=power_nbi_stats,
        act_stats_v4=act_stats_v4,
        tier1_fixed_v4=tier1_fixed_v4,
        sxr_tangential_norm_stats=sxr_t_stats,
    )


def _encode_sxr_tangential_shot_5ms(
    shot_id: int,
    window_t0: float,
    n_live: int,
    f_pad: int,
    encoders: LoadedV4Encoders,
    *,
    batch_size: int = 256,
) -> tuple[torch.Tensor, bool]:
    n_tok = codecs_v4.SXR_TANGENTIAL_N_TOK
    if "sxr_tangential" not in encoders.fastts_codecs:
        return torch.full((f_pad, n_tok), PLACEHOLDER_CODE, dtype=torch.int16), False
    loaded = codecs_v4.load_sxr_tangential_50khz(
        shot_id,
        level2_dir=encoders.level2_dir,
        zarr_root=encoders.zarr_root,
        norm_stats=encoders.sxr_tangential_norm_stats,
    )
    if loaded is None:
        return torch.full((f_pad, n_tok), PLACEHOLDER_CODE, dtype=torch.int16), False
    vals_50k, sig_t0, sig_dt = loaded
    frames, vmask = fastts_data_v3.extract_fastts_frames_5ms(
        vals_50k, sig_t0, sig_dt, float(window_t0), n_live
    )
    ch_live = codecs_v4.compute_sxr_tangential_liveness(frames, vmask)
    if not bool(ch_live.any()):
        return torch.full((f_pad, n_tok), PLACEHOLDER_CODE, dtype=torch.int16), False
    live_idx = np.flatnonzero(ch_live)
    frame_valid = vmask[:, live_idx, :].any(axis=(1, 2))
    if not bool(frame_valid.any()):
        return torch.full((f_pad, n_tok), PLACEHOLDER_CODE, dtype=torch.int16), False

    codec, cfg = encoders.fastts_codecs["sxr_tangential"]
    valid_idx = np.flatnonzero(frame_valid)
    codes_4d = fastts_data_v3.encode_fastts_frames_5ms(
        codec,
        cfg,
        frames[valid_idx],
        "sxr_tangential",
        channel_mask=ch_live,
        device=encoders.device,
        batch_size=batch_size,
    )
    flat_valid = flatten_fsq_codes(codes_4d, codec).cpu()
    live_codes = torch.full((n_live, n_tok), PLACEHOLDER_CODE, dtype=torch.int16)
    live_codes[torch.from_numpy(valid_idx)] = flat_valid
    return _pad_codes_i16(live_codes, f_pad), True


def encode_shot_v4_5ms(
    shot_id: int | str,
    encoders: LoadedV4Encoders,
) -> tuple[dict[str, Any] | None, str]:
    """Encode one FAIR-MAST shot onto the canonical 5 ms v4 frame-cache ``.pt`` entry dict."""
    shot = int(shot_id)
    v3_signals = sorted(
        {
            s
            for s in (
                *fixed_codecs.ALL_FIXED_V3_SIGNALS,
                timebase_v4.PLASMA_IP_SIGNAL,
                *(sig for sig, _ in fastts_data_v3.FASTTS_SIGNALS.values()),
            )
            if s != group5_tasks.GAS_VALVE_G5_SIGNAL
        }
    )
    sd = codecs_v4.load_v3_signals_for_shot(
        shot,
        v3_signals,
        cache_v1_dir=encoders.cache_v1_dir,
        zarr_root=encoders.zarr_root,
        level2_dir=encoders.level2_dir,
        all_stats=encoders.all_v1_stats,
    )
    grid, reason = timebase_v4.shot_window_span_v4(sd, encoders.ip_stats)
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

    # 1. Mirnov 5 ms causal SpectroCodecs (reused frozen v3)
    for mod in MIRNOV_MODALITIES_V4:
        c_mod, p_mod = frame_cache_v3._encode_mirnov_shot_5ms(
            shot, mod, window_t0, n_live, f_pad, encoders  # type: ignore[arg-type]
        )
        codes[mod] = c_mod
        present[mod] = bool(p_mod)

    # 2. FastTS 5 ms codecs (reused v3: dalpha, sxr_upper, sxr_lower) + capture SXR level stats
    sxr_raw_cache: dict[str, tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]] = {
        "sxr_upper": (None, None, None),
        "sxr_lower": (None, None, None),
    }
    for mod in timebase_v4.V3_REUSED_FASTTS_MODALITIES:
        c_mod, p_mod = frame_cache_v3._encode_fastts_shot_5ms(
            sd_full, mod, window_t0, n_live, f_pad, encoders  # type: ignore[arg-type]
        )
        codes[mod] = c_mod
        present[mod] = bool(p_mod)
        if mod in sxr_raw_cache:
            sig_name, _ = fastts_data_v3.FASTTS_SIGNALS[mod]
            cs = sd_full.get(sig_name)
            if cs is not None and cs.values.shape[-1] > 0:
                fr, vm = fastts_data_v3.extract_fastts_frames_5ms(
                    cs.values, float(cs.t0), float(cs.dt), window_t0, n_live
                )
                ch_live = fastts_data_v3.compute_shot_channel_liveness(
                    fr, vm, mod, permanent_dead=encoders.fastts_perm_dead.get(mod)
                )
                sxr_raw_cache[mod] = (fr, vm, ch_live)

    # 3. Camera RGB (reused frozen v2 VideoCodec) + Ordered-256 soft camera_rgb_stats
    cam_info = encoders.camera_shots_index.get(str(shot))
    if encoders.camera_shots_index and (cam_info is None or cam_info.get("status") != "ok"):
        cam_npz: Path | None = None
    else:
        cand = encoders.camera_frames_dir / f"{shot}.npz"
        cam_npz = cand if cand.is_file() else None
    cam_live, stats_lo_live, stats_w_live, cam_present = frame_cache_v3.encode_camera_5ms(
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

    # 4. 6 v3 Grouped Ordered-256 soft fixed codecs
    fc_codes, fc_w, fc_present = encoders.fixed_bundle_v3.encode_frame_soft(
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

    # 5. New v4 FastTS: sxr_tangential (500 kHz -> 50 kHz boxcar -> FastTS5msCodec)
    c_sxrt, p_sxrt = _encode_sxr_tangential_shot_5ms(shot, window_t0, n_live, f_pad, encoders)
    codes["sxr_tangential"] = c_sxrt
    present["sxr_tangential"] = bool(p_sxrt)

    # 6. 5 New Tier-1 v4 Ordered-256 soft fixed codecs (sxr_level_stats, bolometer, summary_extra, eq_profiles, cxrs)
    sls_raw = codecs_v4.compute_sxr_level_stats_frames(
        *sxr_raw_cache["sxr_upper"], *sxr_raw_cache["sxr_lower"], n_frames=n_live
    )
    t1_codes, t1_w, t1_present = encoders.tier1_fixed_v4.encode_shot_soft(
        shot,
        window_t0,
        n_live,
        padded_frames=f_pad,
        level2_dir=encoders.level2_dir,
        sxr_level_stats_raw=sls_raw,
        dt_frame=DT_FRAME_S,
        weight_dtype=np.float16,
    )
    for mod in timebase_v4.V4_TIER1_FIXED_MODALITIES:
        codes[mod] = t1_codes[mod].to(dtype=torch.int16).cpu()
        soft_hi_weight[mod] = t1_w[mod].to(dtype=torch.float16).cpu()
        present[mod] = bool(t1_present[mod])

    # 7. Actuators v4 (64 standardized + 64 validity -> float16 (F_pad, 128))
    act_norm, act_valid = actuators_v4.load_actuator_frame_tensor_v4(
        shot,
        window_t0,
        n_live,
        encoders.act_stats_v4,
        padded_frames=f_pad,
        level1_dir=encoders.level1_dir,
        level1_act_dir=encoders.level1_act_dir,
        level2_dir=encoders.level2_dir,
        cache_v1_dir=encoders.cache_v1_dir,
        power_nbi_stats=encoders.power_nbi_stats,
        dt_frame=DT_FRAME_S,
    )
    act_packed = actuators_v4.pack_actuator_tensor_v4(act_norm, act_valid)
    # Clamp standardized extremes gently to avoid float16 overflow (>65504)
    act_packed = torch.clamp(act_packed, -1e4, 1e4)
    act_f16 = act_packed.to(torch.float16).cpu()
    if not bool(torch.isfinite(act_f16.float()).all()):
        raise ValueError(f"Non-finite packed v4 actuators on shot {shot}")

    # 8. Shot <EOS> & 7-class plasma phase + competing-risk hazard + TTD labels
    term = timebase_v4.label_shot_termination_v4(
        grid["ip_frame_means"],
        window_t0=window_t0,
        n_live=n_live,
        padded_frames=f_pad,
        dt_frame=DT_FRAME_S,
    )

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
        "phase_id": term.phase_id,
        "hazard_target": term.hazard_target,
        "hazard_mask": term.hazard_mask,
        "ttd_targets": term.ttd_targets,
        "termination": term.metadata,
    }
    return entry, "ok"


def validate_cached_shot_v4(entry: Mapping[str, Any], *, label: str = "<entry>") -> None:
    """Validate all exact v4 cache ``.pt`` contract invariants (19 mods, 596 tok/f, 128-D act, <EOS>)."""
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
        "phase_id",
        "hazard_target",
        "hazard_mask",
        "ttd_targets",
        "termination",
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
        raise ValueError(f"{label}: live must be BoolTensor ({n_frames},)")
    if not bool(live[:n_live].all()):
        raise ValueError(f"{label}: live[:{n_live}] not all True")
    if n_live < n_frames and bool(live[n_live:].any()):
        raise ValueError(f"{label}: live[{n_live}:] not all False")

    codes = entry["codes"]
    soft_w = entry["soft_hi_weight"]
    present = entry["present"]
    if set(soft_w.keys()) != set(ORDERED_SOFT_MODALITIES_V4):
        raise ValueError(
            f"{label}: soft_hi_weight keys {sorted(soft_w.keys())} != {sorted(ORDERED_SOFT_MODALITIES_V4)}"
        )

    for spec in CANONICAL_MODALITIES_V4:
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
                raise ValueError(f"{label}.{m}: invalid soft_hi_weight shape/dtype")
            wf = w.float()
            if not bool(torch.isfinite(wf).all()) or float(wf.min()) < 0.0 or float(wf.max()) > 1.0:
                raise ValueError(f"{label}.{m}: soft_hi_weight out of [0, 1]")
            if bool((c[:n_live] == timebase_v4.ORDERED_N_BINS - 1).any()):
                raise ValueError(f"{label}.{m}: invalid lo_idx == 255")
            miss = c[:n_live] == timebase_v4.ORDERED_MISSING_CODE
            if bool(miss.any()) and bool((wf[:n_live][miss] != 0.0).any()):
                raise ValueError(f"{label}.{m}: non-zero soft_hi_weight on missing code 256")

    act = entry["actuators"]
    if act.dtype != torch.float16 or act.shape != (n_frames, actuators_v4.D_ACT_PACKED_V4):
        raise ValueError(
            f"{label}: expected actuators float16 ({n_frames}, {actuators_v4.D_ACT_PACKED_V4}), "
            f"got {act.dtype} {tuple(act.shape)}"
        )
    if not bool(torch.isfinite(act.float()).all()):
        raise ValueError(f"{label}: non-finite actuators")

    phase_id = entry["phase_id"]
    if phase_id.dtype != torch.int8 or phase_id.shape != (n_frames,):
        raise ValueError(f"{label}: phase_id must be int8 ({n_frames},)")
    if int(phase_id.min()) < 0 or int(phase_id.max()) >= timebase_v4.NUM_PHASES_V4:
        raise ValueError(f"{label}: phase_id out of [0, {timebase_v4.NUM_PHASES_V4})")

    haz_t = entry["hazard_target"]
    if haz_t.dtype != torch.int8 or haz_t.shape != (n_frames,):
        raise ValueError(f"{label}: hazard_target must be int8 ({n_frames},)")
    if int(haz_t.min()) < 0 or int(haz_t.max()) >= timebase_v4.NUM_HAZARD_CLASSES_V4:
        raise ValueError(f"{label}: hazard_target out of [0, {timebase_v4.NUM_HAZARD_CLASSES_V4})")

    haz_m = entry["hazard_mask"]
    if haz_m.dtype != torch.bool or haz_m.shape != (n_frames,):
        raise ValueError(f"{label}: hazard_mask must be bool ({n_frames},)")

    ttd = entry["ttd_targets"]
    if ttd.dtype != torch.int8 or ttd.shape != (n_frames, len(timebase_v4.TTD_HORIZONS_FRAMES_V4)):
        raise ValueError(f"{label}: ttd_targets invalid shape/dtype")


def load_cached_shot_v4_5ms(cache_dir: Path | str, shot_id: int | str) -> dict[str, Any]:
    """Load and validate a cached 5 ms v4 shot ``{shot_id}.pt`` entry."""
    pt_path = Path(cache_dir) / f"{int(shot_id)}.pt"
    if not pt_path.is_file():
        raise FileNotFoundError(f"Cached v4 shot not found: {pt_path}")
    entry = torch.load(pt_path, map_location="cpu", weights_only=False)
    if not isinstance(entry, dict):
        raise ValueError(f"Cached v4 shot {pt_path} must be a dict")
    validate_cached_shot_v4(entry, label=str(pt_path))
    return entry


def build_cache_manifest_v4(
    *,
    v3_codecs_dir: Path | str = timebase_v4.DEFAULT_V3_CODECS_DIR,
    v4_codecs_dir: Path | str = timebase_v4.DEFAULT_V4_CODECS_DIR,
    cache_v1_dir: Path | str = timebase_v4.CACHE_V1_DEFAULT,
    camera_codec_path: Path | str = camera_align.CAMERA_CODEC_CKPT_DEFAULT,
    act_stats_v4: actuators_v4.ActuatorStatsV4 | None = None,
    dt_s: float = DT_FRAME_S,
) -> dict[str, Any]:
    """Construct canonical ``_codec_manifest.json`` for the 5 ms FAIR-MAST v4 cache (19 mods, 596 tok/f)."""
    v3_cdir = Path(v3_codecs_dir)
    v4_cdir = Path(v4_codecs_dir)
    if act_stats_v4 is None:
        act_stats_v4 = actuators_v4.ActuatorStatsV4.load(v4_cdir)

    modalities: dict[str, dict[str, Any]] = {}
    for spec in CANONICAL_MODALITIES_V4:
        entry: dict[str, Any] = {
            "family": spec.family,
            "n_tok": int(spec.n_tok),
            "codebook_size": int(spec.codebook_size),
            "vocab_size": int(spec.codebook_size),
            "ordered_soft": bool(spec.ordered_soft),
            "missing_code": spec.missing_code,
        }
        if spec.name in MIRNOV_MODALITIES_V4 or spec.name in timebase_v4.V3_REUSED_FASTTS_MODALITIES:
            ckpt = v3_cdir / spec.name / "best.pt"
            entry["source"] = "reused_v3"
            entry["ckpt"] = str(ckpt)
        elif spec.name == "sxr_tangential":
            ckpt = v4_cdir / "sxr_tangential" / "best.pt"
            entry["source"] = "v4_fastts"
            entry["ckpt"] = str(ckpt)
        elif spec.name == "camera_rgb":
            entry["source"] = "reused_v2"
            entry["ckpt"] = str(camera_codec_path)
        elif spec.name in timebase_v4.V4_TIER1_FIXED_MODALITIES:
            entry["source"] = "v4_tier1_fixed"
            entry["ckpt"] = str(v4_cdir / "tier1_fixed_codecs" / "tier1_fixed_codecs_v4.npz")
        else:
            entry["source"] = "reused_v3_fixed"
            entry["ckpt"] = str(v3_cdir / "fixed_codecs")
        modalities[spec.name] = entry

    doc: dict[str, Any] = {
        "schema_version": "ignite_mast_v4_5ms",
        "dt_s": float(dt_s),
        "train_frames": int(TRAIN_FRAMES),
        "eval_rollout_frames": int(EVAL_ROLLOUT_FRAMES),
        "max_eval_frames": int(MAX_EVAL_FRAMES),
        "total_tokens_per_frame": int(TOTAL_TOKENS_PER_FRAME_V4),
        "n_modalities": len(CANONICAL_MODALITIES_V4),
        "modality_order": [m.name for m in CANONICAL_MODALITIES_V4],
        "modalities": modalities,
        "actuators": act_stats_v4.to_manifest_dict(),
        "termination": {
            "num_phases": timebase_v4.NUM_PHASES_V4,
            "phase_names": list(timebase_v4.PHASE_NAMES_V4),
            "num_hazard_classes": timebase_v4.NUM_HAZARD_CLASSES_V4,
            "post_quench_buffer_s": timebase_v4.MAST_POST_QUENCH_BUFFER_S,
            "ttd_horizons_ms": list(timebase_v4.TTD_HORIZONS_MS_V4),
        },
        "v3_codecs_dir": str(v3_cdir),
        "v4_codecs_dir": str(v4_cdir),
        "cache_v1_dir": str(cache_v1_dir),
    }
    doc["manifest_sha256"] = compute_manifest_sha256(doc)
    return doc


def validate_cache_manifest_v4(manifest_or_path: Mapping[str, Any] | Path | str) -> dict[str, Any]:
    """Validate a v4 ``_codec_manifest.json`` dict or file path."""
    if isinstance(manifest_or_path, (Path, str)):
        doc = json.loads(Path(manifest_or_path).read_text(encoding="utf-8"))
    else:
        doc = dict(manifest_or_path)
    if doc.get("schema_version") != "ignite_mast_v4_5ms":
        raise ValueError(f"Unexpected schema_version: {doc.get('schema_version')!r}")
    if int(doc["total_tokens_per_frame"]) != TOTAL_TOKENS_PER_FRAME_V4:
        raise ValueError(
            f"total_tokens_per_frame={doc['total_tokens_per_frame']} != {TOTAL_TOKENS_PER_FRAME_V4}"
        )
    expected_order = [m.name for m in CANONICAL_MODALITIES_V4]
    if list(doc["modality_order"]) != expected_order:
        raise ValueError("modality_order mismatch with CANONICAL_MODALITIES_V4")
    if int(doc["actuators"]["total_dim"]) != actuators_v4.D_ACT_PACKED_V4:
        raise ValueError(
            f"actuators.total_dim={doc['actuators']['total_dim']} != {actuators_v4.D_ACT_PACKED_V4}"
        )
    expected_sha = compute_manifest_sha256(doc)
    if doc.get("manifest_sha256") != expected_sha:
        raise ValueError("manifest_sha256 mismatch")
    return doc


def write_termination_labels_json(
    termination_by_shot: Mapping[str, Mapping[str, Any]],
    cache_dir: Path | str,
) -> Path:
    cdir = Path(cache_dir)
    payload = {
        str(k): dict(v)
        for k, v in sorted(termination_by_shot.items(), key=lambda kv: int(kv[0]))
    }
    return save_json_atomic(payload, cdir / "termination_labels.json", indent=None)
