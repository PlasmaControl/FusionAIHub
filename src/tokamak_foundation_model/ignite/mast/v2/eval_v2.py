"""MAST v2 (25 ms) rollout inference, 12-modality physical decode, physical ckpt selection, and scorecard."""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from . import (
    actuators,
    camera_align,
    fastts_data,
    fixed_codecs,
    frame_cache,
    gumbel as gumbel_mod,
    impulse_metrics,
    mirnov_data,
    phase_a_codecs,
    spectral_metrics,
    timebase,
    tokeye25,
)

DEFAULT_CACHE_DIR: Path = frame_cache.DEFAULT_CACHE_DIR
DEFAULT_CODECS_DIR: Path = frame_cache.DEFAULT_CODECS_DIR
DEFAULT_V2_ROOT: Path = frame_cache.DEFAULT_V2_ROOT

HERO_VAL_SHOTS: tuple[int, ...] = (
    23503,
    24649,
    24623,
    27318,
    28017,
    14540,
    12422,
    12597,
)

STAGE2R_REFERENCE: dict[str, dict[str, Any]] = {
    "r8": {
        "omv_f1": 0.1216358,
        "cc_f1": 0.1083236,
        "med_nrmse": 0.057,
        "omv_peak_db": 4.495,
        "cc_peak_db": 4.284,
        "note": "stage2r Run 8 (5 ms, 100 ms horizon, d512x12)",
    },
    "r9": {
        "omv_f1": 0.2074259,
        "omv_f1_s11500": 0.1837965,
        "cc_f1": 0.1388027,
        "cc_f1_s11500": 0.1413381,
        "med_nrmse": 0.061,
        "note": "stage2r Run 9 (5 ms, 100 ms horizon, d1024x16)",
    },
    "persistence_stage2r": {
        "omv_f1": 0.1888410,
        "cc_f1": 0.1397047,
        "omv_peak_db": 5.955,
        "cc_peak_db": 4.878,
    },
}

DEFAULT_PER_MODALITY_GUMBEL: dict[str, float] = {
    "mirnov_omv": 3.0,
    "mirnov_cc": 3.0,
    "dalpha": 3.0,
    "sxr_upper": 3.0,
    "sxr_lower": 3.0,
    "camera_rgb": 3.0,
    "camera_rgb_stats": 1.0,
    "efit_scalars": 1.0,
    "efit_shape_psi": 1.0,
    "thomson_te": 1.0,
    "thomson_ne": 1.0,
    "magnetics_slow": 1.0,
    "actuators_out": 1.0,
}

_SLOW_MODALITIES: tuple[str, ...] = fixed_codecs.GROUP_NAMES


def _import_ev_and_td():
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r".*torch\.jit\.script.*is deprecated.*",
            category=FutureWarning,
        )
        from ... import eval_dynamics as ev
        from ... import train_dynamics as td

    return ev, td


def _default_signal_stds() -> dict[str, float]:
    from . import actuators_out

    stds: dict[str, float] = {
        spec[0]: float(spec[4])
        for spec in (*fixed_codecs._FALLBACK_SPECS_RAW, *actuators_out._ACTUATOR_OUT_FALLBACK_SPECS_RAW)
        if len(spec) >= 5 and math.isfinite(float(spec[4])) and float(spec[4]) > 0.0
    }
    try:
        from .. import registry

        for spec in registry.all_signals():
            if spec.std is not None and math.isfinite(float(spec.std)) and float(spec.std) > 0.0:
                stds[spec.name] = float(spec.std)
    except Exception:
        pass
    return stds


@dataclass
class V2EvalBundle:
    """Loaded v2 dynamics model, codecs, stats, splits, and optional TokEye/camera."""

    ckpt_path: Path
    cache_dir: Path
    codecs_dir: Path
    cache_v1_dir: Path
    device: torch.device
    model: Any
    cfg: Any
    step: int
    manifest: dict[str, Any]
    splits: dict[str, list[int]]
    presence: dict[str, dict[str, bool]]
    spectro_codecs: dict[str, tuple[Any, ...]]
    fastts_codecs: dict[str, tuple[Any, ...]]
    fixed_bundle: fixed_codecs.FixedCodecBundle
    mirnov_norm_stats: dict[str, dict[str, Any]]
    tokeye_audit: dict[str, dict[int, dict[str, Any]]]
    v1_stats: dict[str, Any]
    signal_stds: dict[str, float]
    camera_codec: Any | None = None
    camera_fit: Any | None = None
    camera_frames_dir: Path | None = None
    tokeye_model: Any | None = None
    zarr_root: Path = mirnov_data.DEFAULT_ZARR_ROOT
    actuators_out_codec: Any | None = None


def resolve_eval_cache_dir(
    ckpt_path: Path | str,
    cache_dir: Path | str | None = DEFAULT_CACHE_DIR,
    *,
    modalities: Sequence[Any] = (),
) -> Path:
    """Resolve ``cache_dir`` automatically to ``cache_b2`` when ckpt uses ``actuators_out``."""
    req = Path(cache_dir) if cache_dir is not None else DEFAULT_CACHE_DIR
    if cache_dir is not None and req != DEFAULT_CACHE_DIR:
        return req

    ckpt = Path(ckpt_path)
    mod_names = {str(getattr(m, "name", m)) for m in modalities}
    has_act_out = "actuators_out" in mod_names

    cfg_path = ckpt.parent / "config.json"
    if cfg_path.is_file():
        try:
            cfg_doc = json.loads(cfg_path.read_text(encoding="utf-8"))
            cfg_cdir = cfg_doc.get("cache_dir")
            if cfg_cdir:
                cand = Path(str(cfg_cdir))
                manifest_p = cand / "_codec_manifest.json"
                if cand.is_dir() and manifest_p.is_file():
                    if not has_act_out:
                        return cand
                    m_doc = json.loads(manifest_p.read_text(encoding="utf-8"))
                    if "actuators_out" in m_doc.get("modalities", {}):
                        return cand
        except Exception:
            pass

    if has_act_out:
        b2_cand = DEFAULT_V2_ROOT / "cache_b2"
        if (b2_cand / "_codec_manifest.json").is_file():
            return b2_cand
    return req


def _resolve_device(spec: str | torch.device | None) -> torch.device:
    if isinstance(spec, torch.device):
        return spec
    if spec is None or str(spec) == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return torch.device(spec)


def load_v2_model_and_codecs(
    ckpt_path: Path | str,
    *,
    cache_dir: Path | str | None = DEFAULT_CACHE_DIR,
    codecs_dir: Path | str = DEFAULT_CODECS_DIR,
    cache_v1_dir: Path | str = timebase.CACHE_V1_DEFAULT,
    device: str | torch.device | None = "auto",
    load_tokeye: bool = True,
    load_camera: bool = True,
    zarr_root: Path | str = mirnov_data.DEFAULT_ZARR_ROOT,
) -> V2EvalBundle:
    """Load MaskGITDynamics checkpoint (enforcing IGNITE_ACT_GLOBAL compat) & all v2 decoders."""
    kdir = Path(codecs_dir)
    v1_dir = Path(cache_v1_dir)
    ckpt = Path(ckpt_path)
    dev = _resolve_device(device)

    actuators.check_ignite_act_global_compat(ckpt)

    ev, _ = _import_ev_and_td()
    from . import actuators_out, dynamics_v2

    ev.FRAME_S = timebase.DT_FRAME_S
    model, cfg, step = ev.load_model(ckpt, dev)
    cdir = resolve_eval_cache_dir(ckpt, cache_dir, modalities=getattr(cfg, "modalities", ()))

    stats_pair = dynamics_v2.load_v2_actuator_stats(codecs_dir=kdir, cache_dir=cdir)
    if stats_pair is not None:
        ev._global_actuator_stats = lambda _s=stats_pair: _s

    manifest = dynamics_v2.load_manifest(cdir)
    splits_doc = json.loads((cdir / "splits.json").read_text(encoding="utf-8"))
    splits = {k: [int(s) for s in v] for k, v in splits_doc.items()}

    pres_doc = json.loads((cdir / "_presence.json").read_text(encoding="utf-8"))
    presence = pres_doc.get("presence", pres_doc)

    spectro_codecs: dict[str, tuple[Any, ...]] = {}
    for mod in frame_cache.MIRNOV_MODALITIES:
        c_path = manifest["modalities"][mod]["ckpt_path"]
        spectro_codecs[mod] = phase_a_codecs.load_spectro_checkpoint(c_path, device=dev)

    fastts_codecs: dict[str, tuple[Any, ...]] = {}
    for mod in frame_cache.FASTTS_MODALITIES:
        c_path = manifest["modalities"][mod]["ckpt_path"]
        fastts_codecs[mod] = phase_a_codecs.load_fastts_checkpoint(c_path, device=dev)

    fixed_bundle = fixed_codecs.FixedCodecBundle.load(kdir / "fixed_codecs")
    act_out_codec = None
    if "actuators_out" in manifest.get("modalities", {}):
        art_p = manifest.get("artifacts", {}).get("actuators_out_codec", {}).get("path")
        for cand_p in (
            Path(art_p) if art_p else None,
            kdir / "actuators_out_codec.npz",
            kdir / "actuators_out" / "actuators_out_codec.npz",
        ):
            if cand_p is not None and cand_p.is_file():
                act_out_codec = actuators_out.load_actuators_out_codec(cand_p)
                break
    mirnov_norm = mirnov_data.load_mirnov_norm_stats(kdir / "mirnov_norm_stats.npz")
    tokeye_audit = phase_a_codecs.load_tokeye_audit(phase_a_codecs.DEFAULT_TOKEYE_SCORES_DIR)

    from .. import transform

    v1_stats = transform.load_stats(v1_dir / "stats.npz") if (v1_dir / "stats.npz").is_file() else {}
    signal_stds = _default_signal_stds()

    cam_codec = cam_fit = cam_frames_dir = None
    if load_camera:
        from ..port import camera as port_camera

        cam_ckpt = Path(manifest.get("camera_codec_path", camera_align.CAMERA_CODEC_CKPT_DEFAULT))
        cam_fit_dir = Path(manifest.get("camera_fit_path", camera_align.CAMERA_FIT_DIR_DEFAULT))
        cam_frames_dir = Path(manifest.get("camera_frames_dir", camera_align.CAMERA_FRAMES_DIR_DEFAULT))
        if cam_ckpt.is_file() and cam_fit_dir.is_dir():
            cam_codec, _ = camera_align.load_camera_codec(cam_ckpt, device=dev)
            cam_fit = port_camera.load_camera_fit(cam_fit_dir)

    tokeye_model = None
    if load_tokeye and phase_a_codecs.DEFAULT_TOKEYE_CKPT.is_file():
        from labeler.events.unet import load_unet

        tokeye_model = load_unet(
            str(phase_a_codecs.DEFAULT_TOKEYE_CKPT), device=str(dev)
        ).eval()

    return V2EvalBundle(
        ckpt_path=ckpt,
        cache_dir=cdir,
        codecs_dir=kdir,
        cache_v1_dir=v1_dir,
        device=dev,
        model=model,
        cfg=cfg,
        step=int(step),
        manifest=manifest,
        splits=splits,
        presence=presence,
        spectro_codecs=spectro_codecs,
        fastts_codecs=fastts_codecs,
        fixed_bundle=fixed_bundle,
        mirnov_norm_stats=mirnov_norm,
        tokeye_audit=tokeye_audit,
        v1_stats=v1_stats,
        signal_stds=signal_stds,
        camera_codec=cam_codec,
        camera_fit=cam_fit,
        camera_frames_dir=cam_frames_dir,
        tokeye_model=tokeye_model,
        zarr_root=Path(zarr_root),
        actuators_out_codec=act_out_codec,
    )


def _check_split_guard(splits: Mapping[str, Sequence[int]], shot: int, *, allow_test: bool) -> None:
    if not allow_test and int(shot) in set(int(s) for s in splits.get("test", ())):
        raise ValueError(
            f"Shot {shot} belongs to strictly held-out splits['test']; "
            "pass allow_test=True only for final M6 test evaluation."
        )


def rollout_val_shot(
    ckpt_path: Path | str,
    shot: int | str,
    *,
    k0: int = timebase.K0_SEED,
    horizon: int = timebase.N_PREDICT,
    cache_dir: Path | str | None = DEFAULT_CACHE_DIR,
    codecs_dir: Path | str = DEFAULT_CODECS_DIR,
    temperature: float = 1.0,
    gumbel: float = 3.0,
    per_modality_gumbel: Mapping[str, float] | None = None,
    gate: float = 0.0,
    consensus_n: int = 1,
    seed: int = 0,
    actuator_mode: str = "real",
    mask_absent: bool = True,
    allow_test: bool = False,
    device: str | torch.device | None = "auto",
    bundle: V2EvalBundle | None = None,
) -> dict[str, Any]:
    """Run autoregressive discrete rollout on a cached v2 shot (never return_mean=True)."""
    shot_id = int(shot)
    if bundle is None:
        bundle = load_v2_model_and_codecs(
            ckpt_path,
            cache_dir=cache_dir,
            codecs_dir=codecs_dir,
            device=device,
            load_tokeye=False,
            load_camera=False,
        )
    else:
        actuators.check_ignite_act_global_compat(ckpt_path)

    _check_split_guard(bundle.splits, shot_id, allow_test=allow_test)
    entry = frame_cache.load_cached_shot_25ms(bundle.cache_dir, shot_id)
    n_k0 = int(k0)
    max_avail = int(entry["n_frames"])
    n_frames = min(n_k0 + int(horizon), max_avail, int(bundle.cfg.max_frames))
    if n_frames <= n_k0:
        raise ValueError(f"Shot {shot_id} has n_frames={n_frames} <= k0={n_k0}")

    ev, _ = _import_ev_and_td()
    dev = bundle.device
    gt_codes = {
        m.name: entry["codes"][m.name][:n_frames].long().cpu()
        for m in bundle.cfg.modalities
    }
    seed_codes = {
        m_name: c[:n_k0].unsqueeze(0).to(dev)
        for m_name, c in gt_codes.items()
    }
    raw_acts = entry["actuators"][:n_frames].float()
    if actuator_mode != "real":
        edited_acts = ev.apply_actuator_mode(
            raw_acts, actuator_mode, n_k0, cache_dir=bundle.cache_dir, F=n_frames
        )
    else:
        edited_acts = raw_acts
    acts_t = edited_acts.unsqueeze(0).to(dev)

    n_pred = n_frames - n_k0
    gen = torch.Generator(device=dev).manual_seed(int(seed))

    with torch.no_grad():
        if per_modality_gumbel is not None:
            with gumbel_mod.per_modality_gumbel(per_modality_gumbel, default_g=float(gumbel)):
                out = bundle.model.rollout(
                    seed_codes,
                    acts_t,
                    n_predict=n_pred,
                    temperature=float(temperature),
                    gate=float(gate),
                    consensus_n=int(consensus_n),
                    return_mean=False,
                    generator=gen,
                )
        else:
            out = bundle.model.rollout(
                seed_codes,
                acts_t,
                n_predict=n_pred,
                temperature=float(temperature),
                gate=float(gate),
                consensus_n=int(consensus_n),
                return_mean=False,
                gumbel=float(gumbel),
                generator=gen,
            )

    pred_codes = {
        m_name: out[m_name][0, :n_frames].long().cpu()
        for m_name in gt_codes
    }
    seed_match = all(
        torch.equal(pred_codes[m_name][:n_k0], gt_codes[m_name][:n_k0])
        for m_name in gt_codes
    )

    present = dict(entry.get("present", {}))
    if not present and str(shot_id) in bundle.presence:
        present = {str(k): bool(v) for k, v in bundle.presence[str(shot_id)].items()}

    return {
        "shot": shot_id,
        "seed_match": bool(seed_match),
        "n_frames": int(n_frames),
        "n_live_frames": int(entry.get("n_live_frames", n_frames)),
        "k0": n_k0,
        "horizon": int(n_pred),
        "temperature": float(temperature),
        "gate": float(gate),
        "consensus_n": int(consensus_n),
        "gumbel": float(gumbel),
        "per_modality_gumbel": (
            {str(k): float(v) for k, v in per_modality_gumbel.items()}
            if per_modality_gumbel is not None
            else None
        ),
        "used_mean_coords": False,
        "averaged_spectrogram_seeds": False,
        "mask_absent": bool(mask_absent),
        "gt_codes": gt_codes,
        "pred_codes": pred_codes,
        "present": present,
        "t0": float(entry.get("t0", 0.0)),
        "step": int(bundle.step),
        "actuators_edited": edited_acts,
    }


def rollout_one_step_shot(
    bundle: V2EvalBundle,
    shot: int | str,
    *,
    k0: int = timebase.K0_SEED,
    horizon: int = timebase.N_PREDICT,
    temperature: float = 1.0,
    gumbel: float = 3.0,
    per_modality_gumbel: Mapping[str, float] | None = None,
    gate: float = 0.0,
    seed: int = 0,
    allow_test: bool = False,
) -> dict[str, torch.Tensor]:
    """Teacher-forced 1-step rollout: predict each frame ``t in [k0, n_frames)`` from GT prefix."""
    shot_id = int(shot)
    _check_split_guard(bundle.splits, shot_id, allow_test=allow_test)
    entry = frame_cache.load_cached_shot_25ms(bundle.cache_dir, shot_id)
    n_k0 = int(k0)
    n_frames = min(n_k0 + int(horizon), int(entry["n_frames"]), int(bundle.cfg.max_frames))
    gt_codes = {m.name: entry["codes"][m.name][:n_frames].long().cpu() for m in bundle.cfg.modalities}
    acts_t = entry["actuators"][:n_frames].float().unsqueeze(0).to(bundle.device)
    pred_codes = {m_name: c.clone() for m_name, c in gt_codes.items()}
    gen = torch.Generator(device=bundle.device).manual_seed(int(seed))

    with torch.no_grad():
        for t in range(n_k0, n_frames):
            prefix = {m_name: c[:t].unsqueeze(0).to(bundle.device) for m_name, c in gt_codes.items()}
            if per_modality_gumbel is not None:
                with gumbel_mod.per_modality_gumbel(per_modality_gumbel, default_g=float(gumbel)):
                    out = bundle.model.rollout(
                        prefix,
                        acts_t[:, : t + 1],
                        n_predict=1,
                        temperature=float(temperature),
                        gate=float(gate),
                        consensus_n=1,
                        return_mean=False,
                        generator=gen,
                    )
            else:
                out = bundle.model.rollout(
                    prefix,
                    acts_t[:, : t + 1],
                    n_predict=1,
                    temperature=float(temperature),
                    gate=float(gate),
                    consensus_n=1,
                    return_mean=False,
                    gumbel=float(gumbel),
                    generator=gen,
                )
            for m_name in pred_codes:
                pred_codes[m_name][t] = out[m_name][0, t].long().cpu()
    return pred_codes


def _decode_mirnov_codes_to_log10(
    codec: Any,
    cfg: Any,
    codes: torch.Tensor,
    device: torch.device,
    *,
    chunk: int = 24,
) -> np.ndarray:
    """Decode ``(F, 192)`` flat codes -> ``(F, 3, 256, 96)`` log10 power."""
    ev, _ = _import_ev_and_td()
    dec_norm = ev.decode_flat_chunked(codec, codes.long(), device, chunk=chunk)
    return phase_a_codecs.destandardize_mirnov_to_log10(dec_norm, cfg)


def _decode_fastts_codes_to_phys(
    codec: Any,
    modality: str,
    codes: torch.Tensor,
    stats_entry: Any,
    device: torch.device,
    *,
    chunk: int = 24,
) -> np.ndarray:
    """Decode ``(F, 50)`` flat codes -> ``(F, C, 1250)`` physical Volts (dead channels zeroed)."""
    ev, _ = _import_ev_and_td()
    from .. import transform

    dec_std = ev.decode_flat_chunked(codec, codes.long(), device, chunk=chunk)
    dec_masked = fastts_data.apply_fastts_channel_mask(dec_std, modality)
    n_f, n_c, n_t = dec_masked.shape
    if stats_entry is None:
        return dec_masked
    flat = dec_masked.transpose(1, 0, 2).reshape(n_c, n_f * n_t)
    phys = transform.to_physical(flat, stats_entry)
    out = phys.reshape(n_c, n_f, n_t).transpose(1, 0, 2)
    return fastts_data.apply_fastts_channel_mask(out, modality)


def _load_raw_mirnov_frames_log10(
    shot_id: int,
    modality: str,
    window_t0: float,
    n_live: int,
    bundle: V2EvalBundle,
) -> tuple[np.ndarray | None, np.ndarray]:
    """Load raw Zarr 500 kHz STFT ``(n_live, 3, 256, 96)`` in log10 power and ``probe_ok (3,)``."""
    audit_info = bundle.tokeye_audit.get(modality, {}).get(int(shot_id))
    probe_ok = np.array(
        audit_info.get("probe_ok", [True, True, True]) if audit_info else [True, True, True],
        dtype=bool,
    )
    loaded = mirnov_data.load_raw_mirnov_zarr(shot_id, modality, zarr_root=bundle.zarr_root)
    if loaded is None:
        return None, probe_ok
    raw, t_mir = loaded
    from ... import data as ignite_data

    cfg = bundle.spectro_codecs[modality][1]
    norm_st = bundle.mirnov_norm_stats.get(modality)
    fill_ok = modality == "mirnov_cc"
    segs: list[np.ndarray] = []
    for f in range(n_live):
        seg, nan_mask = mirnov_data.slice_mirnov_frame(
            raw, t_mir, float(window_t0) + f * timebase.DT_FRAME_S
        )
        seg_f, _, _ = mirnov_data.prepare_mirnov_raw_frame(
            seg,
            nan_mask,
            probe_ok.tolist(),
            shot_id=shot_id,
            modality=modality,
            norm_stats=norm_st,
            fill_unhealthy_with_ok=fill_ok,
        )
        segs.append(seg_f)
    seg_t = torch.from_numpy(np.stack(segs, axis=0)).float()
    with torch.no_grad():
        sp_norm = ignite_data.log_power_stft(seg_t, cfg).numpy()
    return phase_a_codecs.destandardize_mirnov_to_log10(sp_norm, cfg), probe_ok


def _load_raw_h5_for_shot(
    shot_id: int,
    window_t0: float,
    n_live: int,
    bundle: V2EvalBundle,
) -> tuple[
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    dict[str, np.ndarray],
]:
    """Load raw physical 50 kHz FastTS frames and native-rate slow signals from ``cache/v1``."""
    from .. import cache, transform

    h5_path = bundle.cache_v1_dir / "shots" / f"{int(shot_id)}.h5"
    fastts_raw: dict[str, np.ndarray] = {}
    slow_raw: dict[str, np.ndarray] = {}
    slow_frame_idx: dict[str, np.ndarray] = {}
    slow_times_s: dict[str, np.ndarray] = {}
    if not h5_path.is_file():
        return fastts_raw, slow_raw, slow_frame_idx, slow_times_s

    sigs = list(fixed_codecs.ALL_FIXED_SIGNALS) + [sig for sig, _ in fastts_data.FASTTS_SIGNALS.values()]
    if bundle.actuators_out_codec is not None:
        sigs.extend(s.name for s in bundle.actuators_out_codec.signals)
    uniq = list(dict.fromkeys(sigs))
    sd = cache.read_shot(h5_path, uniq)

    for mod, (sig_name, _) in fastts_data.FASTTS_SIGNALS.items():
        cs = sd.get(sig_name)
        if cs is None or cs.values.shape[-1] == 0:
            continue
        frames, valid = fastts_data.extract_fastts_frames(
            cs.values, float(cs.t0), float(cs.dt), float(window_t0), n_live
        )
        st = bundle.v1_stats.get(sig_name)
        if st is not None:
            n_f, n_c, n_t = frames.shape
            phys = transform.to_physical(frames.transpose(1, 0, 2).reshape(n_c, n_f * n_t), st)
            frames = phys.reshape(n_c, n_f, n_t).transpose(1, 0, 2)
        frames = np.where(valid, frames, np.nan)
        fastts_raw[mod] = fastts_data.apply_fastts_channel_mask(frames, mod)

    # Native-rate slow signals (200 Hz, 4 kHz, 5 kHz, etc.) sliced strictly to live frames [0, n_live)
    slow_sig_names = list(fixed_codecs.ALL_FIXED_SIGNALS)
    if bundle.actuators_out_codec is not None:
        slow_sig_names.extend(
            s.name for s in bundle.actuators_out_codec.signals if s.name not in slow_sig_names
        )
    for sig_name in slow_sig_names:
        cs = sd.get(sig_name)
        if cs is None or cs.values.shape[-1] == 0:
            continue
        st = bundle.v1_stats.get(sig_name)
        phys = transform.to_physical(cs.values, st) if st is not None else np.asarray(cs.values, dtype=np.float64)
        ts = timebase.sample_times(phys.shape[-1], float(cs.t0), float(cs.dt))
        fi = timebase.map_timestamps_to_frames(ts, float(window_t0), dt_frame=timebase.DT_FRAME_S)
        keep = (fi >= 0) & (fi < int(n_live))
        if keep.any():
            slow_raw[sig_name] = phys[..., keep].astype(np.float32)
            slow_frame_idx[sig_name] = fi[keep].astype(np.int64)
            slow_times_s[sig_name] = ts[keep].astype(np.float64)
    return fastts_raw, slow_raw, slow_frame_idx, slow_times_s


def decode_rollout_to_physical(
    rollout_res: Mapping[str, Any],
    bundle: V2EvalBundle,
    *,
    load_raw_truth: bool = True,
    load_camera: bool = False,
) -> dict[str, Any]:
    """Decode all 12 modalities of a rollout (truth/ceiling/rollout/persistence) to physical units."""
    shot_id = int(rollout_res["shot"])
    k0 = int(rollout_res["k0"])
    n_live = int(rollout_res["n_live_frames"])
    n_frames = min(int(rollout_res["n_frames"]), n_live)
    if n_frames <= k0:
        raise ValueError(f"Shot {shot_id} has n_live={n_frames} <= k0={k0}")
    t0 = float(rollout_res.get("t0", 0.0))
    present = dict(rollout_res.get("present", {}))

    gt_codes = {m: c[:n_frames] for m, c in rollout_res["gt_codes"].items()}
    pred_codes = {m: c[:n_frames] for m, c in rollout_res["pred_codes"].items()}
    pers_codes = {
        m: torch.cat([c[:k0], c[k0 - 1 : k0].expand(n_frames - k0, -1)], dim=0)
        for m, c in gt_codes.items()
    }

    fastts_raw, slow_raw, slow_frame_idx, slow_times_s = (
        _load_raw_h5_for_shot(shot_id, t0, n_frames, bundle)
        if load_raw_truth
        else ({}, {}, {}, {})
    )

    mirnov_out: dict[str, dict[str, Any]] = {}
    for mod in frame_cache.MIRNOV_MODALITIES:
        if mod not in gt_codes or not bool(present.get(mod, True)):
            continue
        codec, cfg = bundle.spectro_codecs[mod][:2]
        ceil_lp = _decode_mirnov_codes_to_log10(codec, cfg, gt_codes[mod], bundle.device)
        roll_lp = _decode_mirnov_codes_to_log10(codec, cfg, pred_codes[mod], bundle.device)
        pers_lp = _decode_mirnov_codes_to_log10(codec, cfg, pers_codes[mod], bundle.device)
        raw_lp, probe_ok = (
            _load_raw_mirnov_frames_log10(shot_id, mod, t0, n_frames, bundle)
            if load_raw_truth
            else (None, np.array([True, True, True]))
        )
        truth_lp = raw_lp if raw_lp is not None else ceil_lp
        mirnov_out[mod] = {
            "truth": truth_lp,
            "ceiling": ceil_lp,
            "rollout": roll_lp,
            "persistence": pers_lp,
            "probe_ok": probe_ok,
        }

    fastts_out: dict[str, dict[str, Any]] = {}
    for mod in frame_cache.FASTTS_MODALITIES:
        if mod not in gt_codes or not bool(present.get(mod, True)):
            continue
        codec, _ = bundle.fastts_codecs[mod][:2]
        sig_name, _ = fastts_data.FASTTS_SIGNALS[mod]
        st = bundle.v1_stats.get(sig_name)
        ceil_phys = _decode_fastts_codes_to_phys(codec, mod, gt_codes[mod], st, bundle.device)
        roll_phys = _decode_fastts_codes_to_phys(codec, mod, pred_codes[mod], st, bundle.device)
        pers_phys = _decode_fastts_codes_to_phys(codec, mod, pers_codes[mod], st, bundle.device)
        truth_phys = fastts_raw.get(mod, ceil_phys)
        healthy_idx = fastts_data.fastts_healthy_channel_indices(mod)
        fastts_out[mod] = {
            "truth": truth_phys,
            "ceiling": ceil_phys,
            "rollout": roll_phys,
            "persistence": pers_phys,
            "healthy_idx": healthy_idx,
        }

    sf_arg = slow_frame_idx if slow_frame_idx else None
    slow_ceil = bundle.fixed_bundle.decode_to_signals(
        {g: gt_codes[g] for g in _SLOW_MODALITIES if g in gt_codes},
        sample_frames_by_signal=sf_arg,
        n_frames=n_frames,
    )
    slow_roll = bundle.fixed_bundle.decode_to_signals(
        {g: pred_codes[g] for g in _SLOW_MODALITIES if g in pred_codes},
        sample_frames_by_signal=sf_arg,
        n_frames=n_frames,
    )
    slow_pers = bundle.fixed_bundle.decode_to_signals(
        {g: pers_codes[g] for g in _SLOW_MODALITIES if g in pers_codes},
        sample_frames_by_signal=sf_arg,
        n_frames=n_frames,
    )
    for codec in getattr(bundle.fixed_bundle, "codecs", {}).values():
        for spec in getattr(codec, "signals", ()):
            sig = spec.name
            if sig not in slow_frame_idx:
                spf = max(1, int(round(timebase.DT_FRAME_S / float(spec.dt))))
                slow_frame_idx[sig] = np.repeat(np.arange(n_frames, dtype=np.int64), spf)
                dt_sub = timebase.DT_FRAME_S / float(spf)
                slow_times_s[sig] = t0 + (np.arange(n_frames * spf, dtype=np.float64) + 0.5) * dt_sub
    slow_truth = {
        sig: slow_raw.get(sig, slow_ceil[sig])
        for sig in slow_ceil
    }

    act_out_block: dict[str, Any] | None = None
    if (
        bundle.actuators_out_codec is not None
        and "actuators_out" in gt_codes
        and "actuators_out" in pred_codes
        and bool(present.get("actuators_out", True))
    ):
        act_sf = {
            s.name: slow_frame_idx[s.name]
            for s in bundle.actuators_out_codec.signals
            if s.name in slow_frame_idx
        } or None
        act_ceil = bundle.actuators_out_codec.decode_to_signals(
            gt_codes["actuators_out"], sample_frames_by_signal=act_sf, n_frames=n_frames
        )
        act_roll = bundle.actuators_out_codec.decode_to_signals(
            pred_codes["actuators_out"], sample_frames_by_signal=act_sf, n_frames=n_frames
        )
        act_pers = bundle.actuators_out_codec.decode_to_signals(
            pers_codes["actuators_out"], sample_frames_by_signal=act_sf, n_frames=n_frames
        )
        act_fi: dict[str, np.ndarray] = {}
        act_ts: dict[str, np.ndarray] = {}
        for spec in bundle.actuators_out_codec.signals:
            sig = spec.name
            if sig in slow_frame_idx:
                act_fi[sig] = slow_frame_idx[sig]
                act_ts[sig] = slow_times_s[sig]
            else:
                spf = max(1, int(round(timebase.DT_FRAME_S / float(spec.dt))))
                act_fi[sig] = np.repeat(np.arange(n_frames, dtype=np.int64), spf)
                dt_sub = timebase.DT_FRAME_S / float(spf)
                act_ts[sig] = t0 + (np.arange(n_frames * spf, dtype=np.float64) + 0.5) * dt_sub
        act_truth = {sig: slow_raw.get(sig, act_ceil[sig]) for sig in act_ceil}
        act_out_block = {
            "truth": act_truth,
            "ceiling": act_ceil,
            "rollout": act_roll,
            "persistence": act_pers,
            "frame_idx": act_fi,
            "times_s": act_ts,
        }

    cam_out: dict[str, Any] | None = None
    if (
        load_camera
        and bundle.camera_codec is not None
        and bundle.camera_fit is not None
        and bool(present.get("camera_rgb", False))
        and "camera_rgb" in gt_codes
        and "camera_rgb_stats" in gt_codes
    ):
        from ..port import camera as port_camera

        c_ceil, u_ceil = port_camera.decode_camera(
            bundle.camera_codec, bundle.camera_fit,
            gt_codes["camera_rgb"], gt_codes["camera_rgb_stats"],
            device=bundle.device, return_u=True,
        )
        c_roll, u_roll = port_camera.decode_camera(
            bundle.camera_codec, bundle.camera_fit,
            pred_codes["camera_rgb"], pred_codes["camera_rgb_stats"],
            device=bundle.device, return_u=True,
        )
        c_truth, u_truth = c_ceil, u_ceil
        if bundle.camera_frames_dir is not None:
            cam_npz = bundle.camera_frames_dir / f"{shot_id}.npz"
            if cam_npz.is_file():
                try:
                    with np.load(cam_npz, allow_pickle=False) as fr:
                        times = np.asarray(fr["time"], dtype=np.float64)
                        exp_s = float(fr["exposure_s"])
                        conv = str(
                            getattr(bundle.camera_fit, "time_convention", None)
                            or getattr(bundle.camera_fit, "convention", "end")
                            or "end"
                        )
                        idx = camera_align.align_exposures_25ms(
                            times, exp_s, t0, n_frames, convention=conv
                        )
                        if (idx >= 0).any():
                            u_arr = np.full_like(u_ceil, np.nan)
                            c_arr = np.full_like(c_ceil, np.nan)
                            key_img = "frames" if "frames" in fr else ("u" if "u" in fr else None)
                            if key_img is not None:
                                raw_imgs = np.asarray(fr[key_img], dtype=np.float32)
                                for fi_i, ei in enumerate(idx):
                                    if ei >= 0:
                                        if key_img == "u":
                                            u_arr[fi_i] = raw_imgs[ei]
                                            c_arr[fi_i] = np.expm1(raw_imgs[ei])
                                        else:
                                            c_arr[fi_i] = raw_imgs[ei]
                                            u_arr[fi_i] = np.log1p(np.maximum(raw_imgs[ei], 0.0))
                                c_truth, u_truth = c_arr, u_arr
                except Exception:
                    pass
        cam_out = {
            "present": True,
            "truth": c_truth,
            "ceiling": c_ceil,
            "rollout": c_roll,
            "truth_u": u_truth,
            "ceiling_u": u_ceil,
            "rollout_u": u_roll,
            "frame_valid": np.isfinite(c_truth).any(axis=(1, 2)),
            "times_s": t0 + (np.arange(n_frames, dtype=np.float64) + 0.5) * timebase.DT_FRAME_S,
        }

    return {
        "shot": shot_id,
        "k0": k0,
        "n_frames": n_frames,
        "t0": t0,
        "present": present,
        "mirnov": mirnov_out,
        "fastts": fastts_out,
        "slow": {
            "truth": slow_truth,
            "ceiling": slow_ceil,
            "rollout": slow_roll,
            "persistence": slow_pers,
            "frame_idx": slow_frame_idx,
            "times_s": slow_times_s,
        },
        "actuators_out": act_out_block,
        "camera": cam_out,
    }


def score_slow_signals(
    pred: Mapping[str, np.ndarray],
    truth: Mapping[str, np.ndarray],
    *,
    present: Mapping[str, bool] | None = None,
    signal_stds: Mapping[str, float] | None = None,
) -> dict[str, float]:
    """Compute normalized RMSE per slow signal, strictly returning ``NaN`` for absent diagnostics."""
    stds = dict(_default_signal_stds())
    if signal_stds is not None:
        for k, v in signal_stds.items():
            if v is not None and math.isfinite(float(v)) and float(v) > 0.0:
                stds[str(k)] = float(v)

    all_keys = sorted(set(truth.keys()) | set(pred.keys()))
    scores: dict[str, float] = {}
    for sig in all_keys:
        if present is not None and not bool(present.get(sig, True)):
            scores[sig] = float("nan")
            continue
        if sig not in truth or sig not in pred:
            scores[sig] = float("nan")
            continue
        t_arr = np.asarray(truth[sig], dtype=np.float64)
        p_arr = np.asarray(pred[sig], dtype=np.float64)
        if t_arr.shape != p_arr.shape:
            scores[sig] = float("nan")
            continue
        fin = np.isfinite(t_arr) & np.isfinite(p_arr)
        if not fin.any():
            scores[sig] = float("nan")
            continue
        denom = stds.get(sig, float("nan"))
        if not (math.isfinite(denom) and denom > 0.0):
            denom = float(np.std(t_arr[fin]))
        if not (math.isfinite(denom) and denom > 0.0):
            scores[sig] = float("nan")
            continue
        err = p_arr[fin] - t_arr[fin]
        scores[sig] = float(math.sqrt(float(np.mean(err * err))) / denom)
    return scores


def compute_repeat_rates(
    gt_codes: Mapping[str, torch.Tensor | np.ndarray],
    pred_codes: Mapping[str, torch.Tensor | np.ndarray],
    *,
    k0: int = timebase.K0_SEED,
    n_live_frames: int | None = None,
    modalities: Sequence[str] | None = None,
    present: Mapping[str, bool] | None = None,
) -> dict[str, Any]:
    """Compute frame-level and position-level consecutive code repeat rates on predicted frames."""
    mods = tuple(modalities) if modalities is not None else _SLOW_MODALITIES
    pred_fr: list[float] = []
    gt_fr: list[float] = []
    pred_pos: list[float] = []
    gt_pos: list[float] = []
    per_mod: dict[str, dict[str, float]] = {}

    for m in mods:
        if m not in gt_codes or m not in pred_codes:
            continue
        if present is not None and not bool(present.get(m, True)):
            continue
        g = np.asarray(gt_codes[m])
        p = np.asarray(pred_codes[m])
        n_f = min(g.shape[0], p.shape[0])
        if n_live_frames is not None:
            n_f = min(n_f, int(n_live_frames))
        if n_f - int(k0) < 2:
            continue
        gp = g[int(k0) : n_f]
        pp = p[int(k0) : n_f]
        g_eq = gp[1:] == gp[:-1]
        p_eq = pp[1:] == pp[:-1]
        gf_rate = float(np.mean(np.all(g_eq, axis=-1)))
        pf_rate = float(np.mean(np.all(p_eq, axis=-1)))
        gp_rate = float(np.mean(g_eq))
        pp_rate = float(np.mean(p_eq))
        gt_fr.append(gf_rate)
        pred_fr.append(pf_rate)
        gt_pos.append(gp_rate)
        pred_pos.append(pp_rate)
        per_mod[m] = {
            "repeat_rate": pf_rate,
            "truth_repeat_rate": gf_rate,
            "position_repeat_rate": pp_rate,
            "truth_position_repeat_rate": gp_rate,
        }

    return {
        "repeat_rate": float(np.mean(pred_fr)) if pred_fr else float("nan"),
        "truth_repeat_rate": float(np.mean(gt_fr)) if gt_fr else float("nan"),
        "position_repeat_rate": float(np.mean(pred_pos)) if pred_pos else float("nan"),
        "truth_position_repeat_rate": float(np.mean(gt_pos)) if gt_pos else float("nan"),
        "per_modality": per_mod,
    }


def select_medoid_seed(seed_specs: np.ndarray) -> int:
    """Return single-seed medoid index from ``(M, ...)`` decoded spectrograms (never average!)."""
    arr = np.asarray(seed_specs, dtype=np.float64)
    if arr.shape[0] <= 1:
        return 0
    m = arr.shape[0]
    flat = arr.reshape(m, -1)
    fin = np.isfinite(flat).all(axis=0)
    if not fin.any():
        return 0
    flat = flat[:, fin]
    dists = np.zeros((m, m), dtype=np.float64)
    for i in range(m):
        for j in range(i + 1, m):
            d = float(np.linalg.norm(flat[i] - flat[j]))
            dists[i, j] = d
            dists[j, i] = d
    medians = [
        float(np.median([dists[i, j] for j in range(m) if j != i]))
        for i in range(m)
    ]
    return int(np.argmin(medians))


def curate_eval_val_cohort(
    cache_dir: Path | str = DEFAULT_CACHE_DIR,
    *,
    n_shots: int = 24,
    min_live: int = 12,
    seed: int = 0,
    prefer_hero: bool = True,
) -> list[int]:
    """Select a diverse held-out ``val`` cohort (strictly disjoint from ``splits['test']``)."""
    cdir = Path(cache_dir)
    splits = json.loads((cdir / "splits.json").read_text(encoding="utf-8"))
    val_set = {int(s) for s in splits["val"]}
    test_set = {int(s) for s in splits["test"]}
    assert val_set.isdisjoint(test_set)

    live_end_path = cdir / "live_end.json"
    live_end = json.loads(live_end_path.read_text(encoding="utf-8")) if live_end_path.is_file() else {}
    pres_path = cdir / "_presence.json"
    pres_doc = json.loads(pres_path.read_text(encoding="utf-8")) if pres_path.is_file() else {}
    pres = pres_doc.get("presence", pres_doc)

    cached_val = sorted(
        s for s in val_set if (cdir / f"{s}.pt").is_file()
    )
    selected: list[int] = []
    if prefer_hero:
        for h in HERO_VAL_SHOTS:
            if h in val_set and (cdir / f"{h}.pt").is_file() and h not in selected:
                selected.append(h)

    candidates: list[int] = []
    for s in cached_val:
        if s in selected:
            continue
        p_info = pres.get(str(s), {})
        t_end = live_end.get(str(s))
        n_live = (math.floor(float(t_end) / timebase.DT_FRAME_S + 1e-9) + 1) if t_end is not None else 24
        if n_live >= int(min_live) and bool(p_info.get("mirnov_omv", False)) and bool(p_info.get("dalpha", False)):
            candidates.append(s)

    rng = np.random.default_rng(int(seed))
    rng.shuffle(candidates)
    # Prioritize shots that also have mirnov_cc and camera_rgb
    with_cc = [s for s in candidates if bool(pres.get(str(s), {}).get("mirnov_cc", False))]
    without_cc = [s for s in candidates if not bool(pres.get(str(s), {}).get("mirnov_cc", False))]
    ordered = with_cc + without_cc
    for s in ordered:
        if len(selected) >= int(n_shots):
            break
        selected.append(s)

    if len(selected) < int(n_shots):
        for s in cached_val:
            if s not in selected:
                selected.append(s)
            if len(selected) >= int(n_shots):
                break

    assert set(selected).isdisjoint(test_set)
    return selected[: int(n_shots)]


def _score_mirnov_probe_cohort(
    bundle: V2EvalBundle,
    modality: str,
    shot_records: Sequence[dict[str, Any]],
    *,
    train_ref_specs: np.ndarray | None = None,
    train_ref_masks: np.ndarray | None = None,
    run_sanity: bool = True,
) -> dict[str, Any]:
    """Compute 6-metric minimal spectrogram dashboard + TokEye F1 + lead-time curves for one probe."""
    truth_frames_list: list[np.ndarray] = []
    roll_frames_list: list[np.ndarray] = []
    pers_frames_list: list[np.ndarray] = []
    onestep_frames_list: list[np.ndarray] = []
    ens_frames_list: list[np.ndarray] = []  # (N, M, F_pred, 3, 256, 96)
    mask_frames_list: list[np.ndarray] = []  # (N, F_pred, 3)

    # Full-horizon sequences per shot (varying lengths -> pad/collect per shot)
    tokeye_roll_list: list[dict[str, float]] = []
    tokeye_pers_list: list[dict[str, float]] = []
    tokeye_1step_list: list[dict[str, float]] = []
    tokeye_ceil_list: list[dict[str, float]] = []

    min_f_pred = min(int(r["n_frames"]) - int(r["k0"]) for r in shot_records) if shot_records else 0

    for rec in shot_records:
        dec0 = rec["decoded_seeds"][0]
        if modality not in dec0["mirnov"]:
            continue
        k0 = int(rec["k0"])
        n_f = int(dec0["n_frames"])
        f_pred = n_f - k0
        if f_pred < 2:
            continue

        m0 = dec0["mirnov"][modality]
        probe_ok = np.asarray(m0["probe_ok"], dtype=bool)
        if not probe_ok.any():
            continue

        truth_pred = m0["truth"][k0:n_f]  # (f_pred, 3, 256, 96)
        pers_pred = m0["persistence"][k0:n_f]
        ceil_pred = m0["ceiling"][k0:n_f]

        # Multi-seed rollouts (M seeds): select single-seed medoid on valid probes
        seed_preds = np.stack(
            [d["mirnov"][modality]["rollout"][k0:n_f] for d in rec["decoded_seeds"]],
            axis=0,
        )  # (M, f_pred, 3, 256, 96)
        med_idx = select_medoid_seed(seed_preds[:, :, probe_ok])
        roll_pred = seed_preds[med_idx]

        # TokEye F1 per shot on healthy probes concatenated across predicted frames [k0:n_f]
        if bundle.tokeye_model is not None:
            ok_idx = np.flatnonzero(probe_ok)
            def _cat_probes(arr_f3: np.ndarray) -> np.ndarray:
                # (f_pred, P_ok, 256, 96) -> (P_ok, 256, f_pred*96)
                sub = arr_f3[:, ok_idx, :, :]
                return np.transpose(sub, (1, 2, 0, 3)).reshape(ok_idx.size, 256, -1)

            t_cat = _cat_probes(truth_pred)
            c_cat = _cat_probes(ceil_pred)
            r_cat = _cat_probes(roll_pred)
            p_cat = _cat_probes(pers_pred)
            tokeye_roll_list.append(
                tokeye25.mode_agreement_25ms(
                    bundle.tokeye_model, t_cat, r_cat, is_log10=True, has_dc=False, device=str(bundle.device)
                )
            )
            tokeye_pers_list.append(
                tokeye25.mode_agreement_25ms(
                    bundle.tokeye_model, t_cat, p_cat, is_log10=True, has_dc=False, device=str(bundle.device)
                )
            )
            tokeye_ceil_list.append(
                tokeye25.mode_agreement_25ms(
                    bundle.tokeye_model, t_cat, c_cat, is_log10=True, has_dc=False, device=str(bundle.device)
                )
            )
            if rec.get("onestep_mirnov") and modality in rec["onestep_mirnov"]:
                os_pred = rec["onestep_mirnov"][modality][k0:n_f]
                os_cat = _cat_probes(os_pred)
                tokeye_1step_list.append(
                    tokeye25.mode_agreement_25ms(
                        bundle.tokeye_model, t_cat, os_cat, is_log10=True, has_dc=False, device=str(bundle.device)
                    )
                )

        # Truncate to common lead horizon for batched lead-time/variogram tensors
        L = min(min_f_pred, f_pred) if min_f_pred >= 2 else f_pred
        truth_frames_list.append(truth_pred[:L])
        roll_frames_list.append(roll_pred[:L])
        pers_frames_list.append(pers_pred[:L])
        ens_frames_list.append(seed_preds[:, :L])
        mask_frames_list.append(np.broadcast_to(probe_ok[None, :], (L, 3)).copy())
        if rec.get("onestep_mirnov") and modality in rec["onestep_mirnov"]:
            onestep_frames_list.append(rec["onestep_mirnov"][modality][k0 : k0 + L])

    def _agg_tokeye(rows: Sequence[Mapping[str, float]]) -> dict[str, float]:
        out: dict[str, float] = {}
        for k in ("f1", "recall", "precision", "lit_ratio", "truth_peak_db", "other_peak_db"):
            vals = [float(r[k]) for r in rows if k in r and math.isfinite(float(r[k]))]
            out[k] = float(np.mean(vals)) if vals else float("nan")
        if "other_peak_db" in out:
            out["rollout_peak_db"] = out["other_peak_db"]
        return out

    if not truth_frames_list:
        return {"n_shots": 0, "rollout": _agg_tokeye([]), "persistence": _agg_tokeye([])}

    L_common = min(x.shape[0] for x in truth_frames_list)
    gt_5d = np.stack([x[:L_common] for x in truth_frames_list], axis=0)      # (N, L, 3, 256, 96)
    roll_5d = np.stack([x[:L_common] for x in roll_frames_list], axis=0)     # (N, L, 3, 256, 96)
    pers_5d = np.stack([x[:L_common] for x in pers_frames_list], axis=0)     # (N, L, 3, 256, 96)
    ens_6d = np.stack([x[:, :L_common] for x in ens_frames_list], axis=0)    # (N, M, L, 3, 256, 96)
    mask_3d = np.stack([x[:L_common] for x in mask_frames_list], axis=0)     # (N, L, 3)

    # Flatten (N, L) -> (N*L, 3, 256, 96) for frame-level spectral metrics
    n_sh = gt_5d.shape[0]
    gt_4d = gt_5d.reshape(n_sh * L_common, 3, 256, 96)
    roll_4d = roll_5d.reshape(n_sh * L_common, 3, 256, 96)
    pers_4d = pers_5d.reshape(n_sh * L_common, 3, 256, 96)
    ens_5d = np.transpose(ens_6d, (0, 2, 1, 3, 4, 5)).reshape(n_sh * L_common, ens_6d.shape[1], 3, 256, 96)
    mask_2d = mask_3d.reshape(n_sh * L_common, 3)

    if train_ref_specs is None:
        # Fallback: split val GT into two halves for lower bound if train ref not passed
        half = max(1, gt_4d.shape[0] // 2)
        train_ref_specs = gt_4d[:half]
        train_ref_masks = mask_2d[:half]

    gt_jtfs = spectral_metrics.extract_jtfs_features(gt_4d, mask=mask_2d, device=bundle.device)
    roll_jtfs = spectral_metrics.extract_jtfs_features(roll_4d, mask=mask_2d, device=bundle.device)
    pers_jtfs = spectral_metrics.extract_jtfs_features(pers_4d, mask=mask_2d, device=bundle.device)

    def _compute_spec_block(
        syn_5d: np.ndarray,
        syn_4d: np.ndarray,
        syn_ens_5d: np.ndarray | None,
        syn_ens_6d: np.ndarray | None,
        syn_jtfs_feats: np.ndarray,
        tokeye_rows: Sequence[Mapping[str, float]],
    ) -> dict[str, Any]:
        fd = spectral_metrics.compute_diag_fd_with_lower_bound(
            syn_4d, gt_4d, train_ref_specs,
            mask_pred=mask_2d, mask_val=mask_2d, mask_train=train_ref_masks,
        )
        amp_spread = spectral_metrics.amplitude_spread_ratio(gt_4d, syn_4d, mask_obs=mask_2d, mask_syn=mask_2d)
        sharp_2d = spectral_metrics.sharpness_2d_ratio(gt_4d, syn_4d, mask_obs=mask_2d, mask_syn=mask_2d)
        t_act = spectral_metrics.temporal_activity_ratio(gt_5d, syn_5d, frame_axis=1, mask=mask_3d)
        crps = spectral_metrics.multiscale_pooled_crps_and_spread_skill(
            syn_ens_5d if syn_ens_5d is not None else syn_4d, gt_4d, pool_hw=(16, 16), mask=mask_2d
        )
        vs = spectral_metrics.variogram_scores(
            syn_ens_6d if syn_ens_6d is not None else syn_5d, gt_5d, p=0.5, freq_bands=16, mask=mask_3d[:, 0, :]
        )
        kad_prdc = spectral_metrics.jtfs_kad_and_prdc(gt_jtfs, syn_jtfs_feats, alpha=100.0, k=5)
        lead = spectral_metrics.lead_time_curves(syn_5d, gt_5d, mask=mask_3d[:, 0, :])
        tok = _agg_tokeye(tokeye_rows)
        return {
            **tok,
            **fd,
            "amplitude_spread_ratio": amp_spread,
            "sharpness_2d_ratio": sharp_2d,
            "temporal_activity": t_act,
            **crps,
            **vs,
            **kad_prdc,
            **lead,
        }

    roll_sec = _compute_spec_block(roll_5d, roll_4d, ens_5d, ens_6d, roll_jtfs, tokeye_roll_list)
    pers_sec = _compute_spec_block(pers_5d, pers_4d, None, None, pers_jtfs, tokeye_pers_list)

    out_doc: dict[str, Any] = {
        "n_shots": int(n_sh),
        "n_frames_eval": int(L_common),
        "diag_fd_lower_bound": roll_sec["diag_fd_lower_bound"],
        "rollout": roll_sec,
        "persistence": pers_sec,
        "ceiling": _agg_tokeye(tokeye_ceil_list),
    }

    if onestep_frames_list and len(onestep_frames_list) == n_sh:
        os_5d = np.stack([x[:L_common] for x in onestep_frames_list], axis=0)
        os_4d = os_5d.reshape(n_sh * L_common, 3, 256, 96)
        os_jtfs = spectral_metrics.extract_jtfs_features(os_4d, mask=mask_2d, device=bundle.device)
        out_doc["onestep"] = _compute_spec_block(os_5d, os_4d, None, None, os_jtfs, tokeye_1step_list)

    if run_sanity:
        # 1. Real Split-A vs Split-B floor
        if n_sh >= 2:
            split_idx = n_sh // 2
            a_4d = gt_5d[:split_idx].reshape(-1, 3, 256, 96)
            b_4d = gt_5d[split_idx:].reshape(-1, 3, 256, 96)
            ma = mask_3d[:split_idx].reshape(-1, 3)
            mb = mask_3d[split_idx:].reshape(-1, 3)
            fa = spectral_metrics.extract_jtfs_features(a_4d, mask=ma, device=bundle.device)
            fb = spectral_metrics.extract_jtfs_features(b_4d, mask=mb, device=bundle.device)
            rs_kad = spectral_metrics.jtfs_kad_and_prdc(fa, fb, alpha=100.0, k=5)
            out_doc["real_split_ab"] = {
                "diag_fd": spectral_metrics.diag_log_fas_fd(a_4d, b_4d, mask_obs=ma, mask_syn=mb),
                "amplitude_spread_ratio": spectral_metrics.amplitude_spread_ratio(a_4d, b_4d, mask_obs=ma, mask_syn=mb),
                "sharpness_2d_ratio": spectral_metrics.sharpness_2d_ratio(a_4d, b_4d, mask_obs=ma, mask_syn=mb),
                "temporal_activity": spectral_metrics.temporal_activity_ratio(gt_5d[:split_idx], gt_5d[split_idx:split_idx * 2], frame_axis=1) if n_sh >= 2 else 1.0,
                **rs_kad,
            }
        else:
            out_doc["real_split_ab"] = {"diag_fd": 0.0, "jtfs_kad": 0.0}

        # 2. Blurred GT
        blur_5d = spectral_metrics.blur_gt_2d(gt_5d, ksize=9, passes=2)
        blur_4d = blur_5d.reshape(n_sh * L_common, 3, 256, 96)
        blur_jtfs = spectral_metrics.extract_jtfs_features(blur_4d, mask=mask_2d, device=bundle.device)
        out_doc["blurred_gt"] = _compute_spec_block(blur_5d, blur_4d, None, None, blur_jtfs, [])

        # 3. Time-Shuffled GT
        shuf_5d = spectral_metrics.time_shuffle_gt(gt_5d, frame_axis=1, seed=0)
        shuf_4d = shuf_5d.reshape(n_sh * L_common, 3, 256, 96)
        shuf_jtfs = spectral_metrics.extract_jtfs_features(shuf_4d, mask=mask_2d, device=bundle.device)
        out_doc["time_shuffled_gt"] = _compute_spec_block(shuf_5d, shuf_4d, None, None, shuf_jtfs, [])

    return out_doc


def _score_impulse_cohort(
    shot_records: Sequence[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Evaluate D-alpha and SXR upper/lower impulse suite + intermittency vs persistence."""
    out: dict[str, dict[str, Any]] = {}
    for mod in frame_cache.FASTTS_MODALITIES:
        gt_wins: list[np.ndarray] = []
        v2_wins: list[np.ndarray] = []
        pers_wins: list[np.ndarray] = []
        healthy_idx = fastts_data.fastts_healthy_channel_indices(mod)

        for rec in shot_records:
            dec0 = rec["decoded_seeds"][0]
            if mod not in dec0["fastts"]:
                continue
            k0 = int(rec["k0"])
            n_f = int(dec0["n_frames"])
            if n_f <= k0:
                continue
            f_ent = dec0["fastts"][mod]
            # (f_pred, C, 1250) -> healthy channels -> (C_h, f_pred * 1250)
            gt_sub = f_ent["truth"][k0:n_f, healthy_idx, :]
            v2_sub = f_ent["rollout"][k0:n_f, healthy_idx, :]
            pe_sub = f_ent["persistence"][k0:n_f, healthy_idx, :]
            if not (np.isfinite(gt_sub).all() and np.isfinite(v2_sub).all()):
                # Fill occasional NaN in raw truth with median so spike detector stays clean
                gt_sub = np.where(np.isfinite(gt_sub), gt_sub, np.nanmedian(gt_sub))
                v2_sub = np.where(np.isfinite(v2_sub), v2_sub, np.nanmedian(v2_sub))
                pe_sub = np.where(np.isfinite(pe_sub), pe_sub, np.nanmedian(pe_sub))
            gt_cat = np.transpose(gt_sub, (1, 0, 2)).reshape(healthy_idx.size, -1)
            v2_cat = np.transpose(v2_sub, (1, 0, 2)).reshape(healthy_idx.size, -1)
            pe_cat = np.transpose(pe_sub, (1, 0, 2)).reshape(healthy_idx.size, -1)
            gt_wins.append(gt_cat)
            v2_wins.append(v2_cat)
            pers_wins.append(pe_cat)

        if not gt_wins:
            out[mod] = {"n_shots": 0, "v2": {}, "persistence": {}}
            continue

        min_len = min(x.shape[-1] for x in gt_wins)
        gt_3d = np.stack([x[:, :min_len] for x in gt_wins], axis=0)
        v2_3d = np.stack([x[:, :min_len] for x in v2_wins], axis=0)
        pe_3d = np.stack([x[:, :min_len] for x in pers_wins], axis=0)

        imp_v2 = impulse_metrics.evaluate_impulse_suite(v2_3d, gt_3d)
        imp_pe = impulse_metrics.evaluate_impulse_suite(pe_3d, gt_3d)
        int_v2 = impulse_metrics.intermittency_agreement(v2_3d, gt_3d)
        int_pe = impulse_metrics.intermittency_agreement(pe_3d, gt_3d)

        out[mod] = {
            "n_shots": len(gt_wins),
            "v2": {**imp_v2, "intermittency": int_v2},
            "persistence": {**imp_pe, "intermittency": int_pe},
        }
    return out


def compute_physical_selection_score(scorecard: Mapping[str, Any]) -> float:
    """Compute composite physical rollout score S_phys (higher is better, never uses val_loss)."""
    mirnov = scorecard.get("mirnov", {})
    omv_r = mirnov.get("omv", {}).get("rollout", {})
    cc_r = mirnov.get("cc", {}).get("rollout", {})

    f1_vals = [
        float(r[k])
        for r in (omv_r, cc_r)
        for k in ("f1",)
        if k in r and r[k] is not None and math.isfinite(float(r[k]))
    ]
    mirnov_f1 = float(np.mean(f1_vals)) if f1_vals else 0.0

    kad_vals = [
        float(r["jtfs_kad"])
        for r in (omv_r, cc_r)
        if "jtfs_kad" in r and r["jtfs_kad"] is not None and math.isfinite(float(r["jtfs_kad"]))
    ]
    kad_mean = float(np.mean(kad_vals)) if kad_vals else 50.0
    kad_score = 1.0 / (1.0 + max(0.0, kad_mean) / 10.0)

    sharp_vals = [
        float(r["sharpness_2d_ratio"])
        for r in (omv_r, cc_r)
        if "sharpness_2d_ratio" in r and r["sharpness_2d_ratio"] is not None and math.isfinite(float(r["sharpness_2d_ratio"]))
    ]
    sharp_score = float(np.mean([math.exp(-abs(s - 1.0)) for s in sharp_vals])) if sharp_vals else 0.5

    imp = scorecard.get("impulse", {})
    imp_f1s = [
        float(imp[m].get("v2", {}).get("burst_timing_f1", float("nan")))
        for m in frame_cache.FASTTS_MODALITIES
        if m in imp
    ]
    imp_f1s = [v for v in imp_f1s if math.isfinite(v)]
    impulse_f1 = float(np.mean(imp_f1s)) if imp_f1s else 0.0

    slow_med = float(scorecard.get("slow", {}).get("median_nrmse", 0.20))
    if not math.isfinite(slow_med):
        slow_med = 0.20
    slow_score = max(0.0, 1.0 - slow_med / 0.10)

    return float(
        0.30 * mirnov_f1
        + 0.20 * kad_score
        + 0.15 * sharp_score
        + 0.20 * impulse_f1
        + 0.15 * slow_score
    )


def evaluate_rollout_cohort(
    ckpt_path: Path | str,
    *,
    val_shots: Sequence[int] | None = None,
    cache_dir: Path | str | None = DEFAULT_CACHE_DIR,
    codecs_dir: Path | str = DEFAULT_CODECS_DIR,
    cache_v1_dir: Path | str = timebase.CACHE_V1_DEFAULT,
    seeds: Sequence[int] = (0, 1, 2, 3),
    k0: int = timebase.K0_SEED,
    horizon: int = timebase.N_PREDICT,
    temperature: float = 1.0,
    gumbel: float = 3.0,
    per_modality_gumbel: Mapping[str, float] | None = None,
    gate: float = 0.0,
    consensus_n: int = 1,
    n_shots: int = 24,
    include_onestep: bool = True,
    include_sanity: bool = True,
    allow_test: bool = False,
    device: str | torch.device | None = "auto",
    bundle: V2EvalBundle | None = None,
) -> dict[str, Any]:
    """Evaluate checkpoint over held-out cohort and return full Section 5.3 / F14 scorecard."""
    if bundle is None:
        bundle = load_v2_model_and_codecs(
            ckpt_path,
            cache_dir=cache_dir,
            codecs_dir=codecs_dir,
            cache_v1_dir=cache_v1_dir,
            device=device,
            load_tokeye=True,
            load_camera=False,
        )

    if val_shots is None:
        shots = curate_eval_val_cohort(bundle.cache_dir, n_shots=n_shots)
    else:
        shots = [int(s) for s in val_shots]
    for sh in shots:
        _check_split_guard(bundle.splits, sh, allow_test=allow_test)

    seed_list = [int(s) for s in seeds] if seeds else [0]
    shot_records: list[dict[str, Any]] = []
    slow_per_signal_vals: dict[str, list[float]] = {}
    act_out_per_signal_vals: dict[str, list[float]] = {}
    repeat_rates: list[float] = []
    truth_repeat_rates: list[float] = []
    pos_repeat_rates: list[float] = []
    truth_pos_repeat_rates: list[float] = []
    act_out_repeat_rates: list[float] = []
    act_out_truth_repeat_rates: list[float] = []
    act_out_pos_repeat_rates: list[float] = []
    act_out_truth_pos_repeat_rates: list[float] = []

    for sh in shots:
        decoded_seeds: list[dict[str, Any]] = []
        r0: dict[str, Any] | None = None
        for sd in seed_list:
            r = rollout_val_shot(
                ckpt_path,
                sh,
                k0=k0,
                horizon=horizon,
                temperature=temperature,
                gumbel=gumbel,
                per_modality_gumbel=per_modality_gumbel,
                gate=gate,
                consensus_n=consensus_n,
                seed=sd,
                allow_test=allow_test,
                bundle=bundle,
            )
            if r0 is None:
                r0 = r
            dec = decode_rollout_to_physical(
                r, bundle, load_raw_truth=(sd == seed_list[0]), load_camera=False
            )
            decoded_seeds.append(dec)

        assert r0 is not None
        onestep_mirnov: dict[str, np.ndarray] = {}
        if include_onestep:
            os_codes = rollout_one_step_shot(
                bundle,
                sh,
                k0=k0,
                horizon=horizon,
                temperature=temperature,
                gumbel=gumbel,
                per_modality_gumbel=per_modality_gumbel,
                gate=gate,
                seed=seed_list[0],
                allow_test=allow_test,
            )
            n_live_f = int(decoded_seeds[0]["n_frames"])
            for mod in frame_cache.MIRNOV_MODALITIES:
                if mod in os_codes and bool(r0["present"].get(mod, True)):
                    codec, cfg = bundle.spectro_codecs[mod][:2]
                    onestep_mirnov[mod] = _decode_mirnov_codes_to_log10(
                        codec, cfg, os_codes[mod][:n_live_f], bundle.device
                    )

        # Score slow signals on predicted horizon frames [k0, n_live) at each signal's native sample rate
        dec0 = decoded_seeds[0]
        n_f = int(dec0["n_frames"])
        sl_frame_idx = dec0["slow"].get("frame_idx", {})
        sl_pred: dict[str, np.ndarray] = {}
        sl_truth: dict[str, np.ndarray] = {}
        for sig, p_arr in dec0["slow"]["rollout"].items():
            if sig not in dec0["slow"]["truth"]:
                continue
            t_arr = dec0["slow"]["truth"][sig]
            fi_sig = sl_frame_idx.get(sig)
            if fi_sig is not None and len(fi_sig) == p_arr.shape[-1] and len(fi_sig) == t_arr.shape[-1]:
                m_pred = (fi_sig >= int(k0)) & (fi_sig < n_f)
                sl_pred[sig] = p_arr[..., m_pred]
                sl_truth[sig] = t_arr[..., m_pred]
            else:
                lo_p = int(round(int(k0) * (p_arr.shape[-1] / max(n_f, 1))))
                lo_t = int(round(int(k0) * (t_arr.shape[-1] / max(n_f, 1))))
                sl_pred[sig] = p_arr[..., lo_p:]
                sl_truth[sig] = t_arr[..., lo_t:]
        # Build per-signal presence from modality presence
        sig_present: dict[str, bool] = {}
        for sig in fixed_codecs.EFIT_SCALAR_SIGNALS:
            sig_present[sig] = bool(r0["present"].get("efit_scalars", True))
        for sig in fixed_codecs.EFIT_SHAPE_SIGNALS:
            sig_present[sig] = bool(r0["present"].get("efit_shape_psi", True))
        sig_present[fixed_codecs.THOMSON_TE_SIGNAL] = bool(r0["present"].get("thomson_te", True))
        sig_present[fixed_codecs.THOMSON_NE_SIGNAL] = bool(r0["present"].get("thomson_ne", True))
        for sig in fixed_codecs.MAGNETICS_SLOW_SIGNALS:
            sig_present[sig] = bool(r0["present"].get("magnetics_slow", True))

        sl_scores = score_slow_signals(sl_pred, sl_truth, present=sig_present, signal_stds=bundle.signal_stds)
        for sig, val in sl_scores.items():
            if math.isfinite(val):
                slow_per_signal_vals.setdefault(sig, []).append(val)

        rr = compute_repeat_rates(
            r0["gt_codes"], r0["pred_codes"], k0=k0, n_live_frames=n_f, present=r0["present"]
        )
        if math.isfinite(rr["repeat_rate"]):
            repeat_rates.append(float(rr["repeat_rate"]))
            truth_repeat_rates.append(float(rr["truth_repeat_rate"]))
            pos_repeat_rates.append(float(rr["position_repeat_rate"]))
            truth_pos_repeat_rates.append(float(rr["truth_position_repeat_rate"]))

        act_dec0 = dec0.get("actuators_out")
        if act_dec0 is not None and bool(r0["present"].get("actuators_out", True)):
            act_fi = act_dec0.get("frame_idx", {})
            act_pred: dict[str, np.ndarray] = {}
            act_truth: dict[str, np.ndarray] = {}
            for sig, p_arr in act_dec0["rollout"].items():
                if sig not in act_dec0["truth"]:
                    continue
                t_arr = act_dec0["truth"][sig]
                fi_sig = act_fi.get(sig)
                if fi_sig is not None and len(fi_sig) == p_arr.shape[-1] and len(fi_sig) == t_arr.shape[-1]:
                    m_pred = (fi_sig >= int(k0)) & (fi_sig < n_f)
                    act_pred[sig] = p_arr[..., m_pred]
                    act_truth[sig] = t_arr[..., m_pred]
                else:
                    lo_p = int(round(int(k0) * (p_arr.shape[-1] / max(n_f, 1))))
                    lo_t = int(round(int(k0) * (t_arr.shape[-1] / max(n_f, 1))))
                    act_pred[sig] = p_arr[..., lo_p:]
                    act_truth[sig] = t_arr[..., lo_t:]
            act_present_map = {sig: True for sig in act_pred}
            act_scores = score_slow_signals(
                act_pred, act_truth, present=act_present_map, signal_stds=bundle.signal_stds
            )
            for sig, val in act_scores.items():
                if math.isfinite(val):
                    act_out_per_signal_vals.setdefault(sig, []).append(val)
            act_rr = compute_repeat_rates(
                r0["gt_codes"],
                r0["pred_codes"],
                k0=k0,
                n_live_frames=n_f,
                modalities=("actuators_out",),
                present=r0["present"],
            )
            if math.isfinite(act_rr["repeat_rate"]):
                act_out_repeat_rates.append(float(act_rr["repeat_rate"]))
                act_out_truth_repeat_rates.append(float(act_rr["truth_repeat_rate"]))
                act_out_pos_repeat_rates.append(float(act_rr["position_repeat_rate"]))
                act_out_truth_pos_repeat_rates.append(float(act_rr["truth_position_repeat_rate"]))

        shot_records.append(
            {
                "shot": sh,
                "k0": int(k0),
                "n_frames": n_f,
                "decoded_seeds": decoded_seeds,
                "onestep_mirnov": onestep_mirnov,
            }
        )

    # Train reference frames for DiagFD lower bound (strictly from splits['train'])
    train_ref_by_mod: dict[str, tuple[np.ndarray | None, np.ndarray | None]] = {}
    if include_sanity:
        train_cands = [s for s in bundle.splits["train"][:24] if (bundle.cache_dir / f"{s}.pt").is_file()]
        for mod in frame_cache.MIRNOV_MODALITIES:
            t_specs: list[np.ndarray] = []
            t_masks: list[np.ndarray] = []
            codec, cfg = bundle.spectro_codecs[mod][:2]
            for tr_s in train_cands[:12]:
                tr_e = frame_cache.load_cached_shot_25ms(bundle.cache_dir, tr_s)
                if not bool(tr_e.get("present", {}).get(mod, True)):
                    continue
                nl = min(int(tr_e.get("n_live_frames", 24)), 24)
                if nl <= k0:
                    continue
                sp = _decode_mirnov_codes_to_log10(codec, cfg, tr_e["codes"][mod][k0:nl], bundle.device)
                info = bundle.tokeye_audit.get(mod, {}).get(int(tr_s))
                pok = np.array(info.get("probe_ok", [True, True, True]) if info else [True, True, True], dtype=bool)
                t_specs.append(sp)
                t_masks.append(np.broadcast_to(pok[None, :], (sp.shape[0], 3)).copy())
            if t_specs:
                train_ref_by_mod[mod] = (np.concatenate(t_specs, axis=0), np.concatenate(t_masks, axis=0))
            else:
                train_ref_by_mod[mod] = (None, None)
    else:
        for mod in frame_cache.MIRNOV_MODALITIES:
            train_ref_by_mod[mod] = (None, None)

    omv_doc = _score_mirnov_probe_cohort(
        bundle, "mirnov_omv", shot_records,
        train_ref_specs=train_ref_by_mod["mirnov_omv"][0],
        train_ref_masks=train_ref_by_mod["mirnov_omv"][1],
        run_sanity=include_sanity,
    )
    cc_doc = _score_mirnov_probe_cohort(
        bundle, "mirnov_cc", shot_records,
        train_ref_specs=train_ref_by_mod["mirnov_cc"][0],
        train_ref_masks=train_ref_by_mod["mirnov_cc"][1],
        run_sanity=include_sanity,
    )
    omv_doc["stage2r_r8"] = {"f1": STAGE2R_REFERENCE["r8"]["omv_f1"], "peak_db": STAGE2R_REFERENCE["r8"]["omv_peak_db"]}
    omv_doc["stage2r_r9"] = {"f1": STAGE2R_REFERENCE["r9"]["omv_f1"], "f1_s11500": STAGE2R_REFERENCE["r9"]["omv_f1_s11500"]}
    cc_doc["stage2r_r8"] = {"f1": STAGE2R_REFERENCE["r8"]["cc_f1"], "peak_db": STAGE2R_REFERENCE["r8"]["cc_peak_db"]}
    cc_doc["stage2r_r9"] = {"f1": STAGE2R_REFERENCE["r9"]["cc_f1"], "f1_s11500": STAGE2R_REFERENCE["r9"]["cc_f1_s11500"]}

    imp_doc = _score_impulse_cohort(shot_records)

    per_sig_medians = {
        sig: float(np.median(vals))
        for sig, vals in sorted(slow_per_signal_vals.items())
        if vals
    }
    med_nrmse = (
        float(np.median(list(per_sig_medians.values())))
        if per_sig_medians
        else float("nan")
    )

    act_out_score_sec: dict[str, Any] | None = None
    if act_out_per_signal_vals:
        act_per_sig_medians = {
            sig: float(np.median(vals))
            for sig, vals in sorted(act_out_per_signal_vals.items())
            if vals
        }
        act_med_nrmse = (
            float(np.median(list(act_per_sig_medians.values())))
            if act_per_sig_medians
            else float("nan")
        )
        act_out_score_sec = {
            "median_nrmse": act_med_nrmse,
            "n_signals": len(act_per_sig_medians),
            "per_signal": act_per_sig_medians,
            "repeat_rate": float(np.mean(act_out_repeat_rates)) if act_out_repeat_rates else float("nan"),
            "truth_repeat_rate": float(np.mean(act_out_truth_repeat_rates)) if act_out_truth_repeat_rates else float("nan"),
            "position_repeat_rate": float(np.mean(act_out_pos_repeat_rates)) if act_out_pos_repeat_rates else float("nan"),
            "truth_position_repeat_rate": float(np.mean(act_out_truth_pos_repeat_rates)) if act_out_truth_pos_repeat_rates else float("nan"),
        }

    scorecard = {
        "ckpt": str(Path(ckpt_path).resolve()),
        "step": int(bundle.step),
        "split": "test" if allow_test else "val",
        "tuning_shots": [] if allow_test else [int(s) for s in shots],
        "shots": [int(s) for s in shots],
        "seeds": seed_list,
        "inference": {
            "temperature": float(temperature),
            "gate": float(gate),
            "consensus_n": int(consensus_n),
            "gumbel": float(gumbel),
            "per_modality_gumbel": (
                {str(k): float(v) for k, v in per_modality_gumbel.items()}
                if per_modality_gumbel is not None
                else None
            ),
            "used_mean_coords": False,
            "averaged_spectrogram_seeds": False,
        },
        "mirnov": {
            "omv": omv_doc,
            "cc": cc_doc,
        },
        "impulse": imp_doc,
        "slow": {
            "median_nrmse": med_nrmse,
            "n_signals": len(per_sig_medians),
            "repeat_rate": float(np.mean(repeat_rates)) if repeat_rates else float("nan"),
            "truth_repeat_rate": float(np.mean(truth_repeat_rates)) if truth_repeat_rates else float("nan"),
            "position_repeat_rate": float(np.mean(pos_repeat_rates)) if pos_repeat_rates else float("nan"),
            "truth_position_repeat_rate": float(np.mean(truth_pos_repeat_rates)) if truth_pos_repeat_rates else float("nan"),
            "per_signal": per_sig_medians,
            "stage2r_r8_med_nrmse": STAGE2R_REFERENCE["r8"]["med_nrmse"],
            "stage2r_r9_med_nrmse": STAGE2R_REFERENCE["r9"]["med_nrmse"],
        },
        "actuators_out": act_out_score_sec,
    }
    scorecard["physical_score"] = compute_physical_selection_score(scorecard)
    return spectral_metrics.sanitize_json(scorecard)


def select_best_physical_checkpoint(
    run_dir: Path | str,
    *,
    val_shots: Sequence[int] | None = None,
    cache_dir: Path | str | None = DEFAULT_CACHE_DIR,
    codecs_dir: Path | str = DEFAULT_CODECS_DIR,
    n_shots: int = 12,
    best_alias: str | None = None,
    device: str | torch.device | None = "auto",
) -> dict[str, Any]:
    """Evaluate all ``dynamics_step*.pt`` snapshots on ``val`` and select best physical ckpt."""
    rdir = Path(run_dir)
    step_re = re.compile(r"dynamics_step(\d+)\.pt$")
    snaps: list[tuple[int, Path]] = []
    for p in sorted(rdir.glob("dynamics_step*.pt")):
        m = step_re.search(p.name)
        if m:
            snaps.append((int(m.group(1)), p))
    snaps.sort(key=lambda kv: kv[0])
    if not snaps:
        raise FileNotFoundError(f"No dynamics_step*.pt snapshots found in {rdir}")

    # Parse loss_history.jsonl for val_loss_min_step and per-snapshot val_loss
    val_loss_by_step: dict[int, float] = {}
    gen_loss_by_step: dict[int, float] = {}
    min_val_loss = float("inf")
    val_loss_min_step: int | None = None
    hist_path = rdir / "loss_history.jsonl"
    if hist_path.is_file():
        for line in hist_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if "val_loss" in rec:
                st = int(rec["step"])
                vl = float(rec["val_loss"])
                val_loss_by_step[st] = vl
                if rec.get("gen_loss") is not None:
                    gen_loss_by_step[st] = float(rec["gen_loss"])
                if vl < min_val_loss:
                    min_val_loss = vl
                    val_loss_min_step = st

    # Load codecs once via first snapshot, then swap model weights across snapshots
    bundle = load_v2_model_and_codecs(
        snaps[0][1],
        cache_dir=cache_dir,
        codecs_dir=codecs_dir,
        device=device,
        load_tokeye=True,
        load_camera=False,
    )
    if val_shots is None:
        shots = curate_eval_val_cohort(bundle.cache_dir, n_shots=n_shots)
    else:
        shots = [int(s) for s in val_shots]
    ev, _ = _import_ev_and_td()

    snapshot_rows: list[dict[str, Any]] = []
    best_score = float("-inf")
    best_step = snaps[0][0]
    best_path = snaps[0][1]

    for step_num, ckpt_p in snaps:
        model, cfg, loaded_step = ev.load_model(ckpt_p, bundle.device)
        bundle.model = model
        bundle.cfg = cfg
        bundle.step = int(loaded_step or step_num)
        bundle.ckpt_path = ckpt_p

        sc = evaluate_rollout_cohort(
            ckpt_p,
            val_shots=shots,
            seeds=(0,),
            include_onestep=False,
            include_sanity=False,
            allow_test=False,
            bundle=bundle,
        )
        phys_score = float(sc["physical_score"])
        omv_r = sc["mirnov"]["omv"].get("rollout", {})
        cc_r = sc["mirnov"]["cc"].get("rollout", {})
        row = {
            "step": int(step_num),
            "ckpt": str(ckpt_p),
            "val_loss": val_loss_by_step.get(step_num),
            "gen_loss": gen_loss_by_step.get(step_num),
            "physical_score": phys_score,
            "omv_tokeye_f1": omv_r.get("f1"),
            "cc_tokeye_f1": cc_r.get("f1"),
            "omv_jtfs_kad": omv_r.get("jtfs_kad"),
            "cc_jtfs_kad": cc_r.get("jtfs_kad"),
            "omv_sharpness_2d": omv_r.get("sharpness_2d_ratio"),
            "cc_sharpness_2d": cc_r.get("sharpness_2d_ratio"),
            "dalpha_burst_f1": sc["impulse"].get("dalpha", {}).get("v2", {}).get("burst_timing_f1"),
            "dalpha_ssim": sc["impulse"].get("dalpha", {}).get("v2", {}).get("fastts_ssim_contrast"),
            "slow_median_nrmse": sc["slow"].get("median_nrmse"),
            "repeat_rate": sc["slow"].get("repeat_rate"),
            "actuators_out_median_nrmse": (
                sc["actuators_out"].get("median_nrmse")
                if isinstance(sc.get("actuators_out"), dict)
                else None
            ),
        }
        snapshot_rows.append(row)
        print(
            f"[select_phys] step={step_num:5d} S_phys={phys_score:.4f} "
            f"omv_f1={row['omv_tokeye_f1']} cc_f1={row['cc_tokeye_f1']} "
            f"da_f1={row['dalpha_burst_f1']} slow_nrmse={row['slow_median_nrmse']}",
            flush=True,
        )
        if phys_score > best_score:
            best_score = phys_score
            best_step = int(step_num)
            best_path = ckpt_p

    # Atomic copy to best_physical.pt (+ optional alias e.g. stage_b1_best.pt)
    best_dst = rdir / "best_physical.pt"
    tmp_dst = best_dst.with_name(f"{best_dst.name}.{os.getpid()}.tmp")
    shutil.copy2(best_path, tmp_dst)
    os.replace(tmp_dst, best_dst)
    if best_alias:
        alias_dst = rdir / best_alias
        tmp_al = alias_dst.with_name(f"{alias_dst.name}.{os.getpid()}.tmp")
        shutil.copy2(best_path, tmp_al)
        os.replace(tmp_al, alias_dst)

    sel_doc = spectral_metrics.sanitize_json(
        {
            "run_dir": str(rdir),
            "best_ckpt": str(best_dst),
            "selected_checkpoint": str(best_path),
            "selected_step": int(best_step),
            "best_step": int(best_step),
            "best_physical_score": float(best_score),
            "selection_metric": "physical_rollout_composite",
            "best_metric": "physical_rollout_composite",
            "val_loss_min_step": val_loss_min_step,
            "val_shots": shots,
            "snapshots": snapshot_rows,
        }
    )
    frame_cache.save_json_atomic(sel_doc, rdir / "snapshot_eval.json", indent=2)
    frame_cache.save_json_atomic(sel_doc, rdir / "physical_selection.json", indent=2)
    return sel_doc


def compare_gumbel_configs(
    ckpt_path: Path | str,
    *,
    val_shots: Sequence[int] | None = None,
    per_modality_map: Mapping[str, float] | None = None,
    cache_dir: Path | str | None = DEFAULT_CACHE_DIR,
    codecs_dir: Path | str = DEFAULT_CODECS_DIR,
    seeds: Sequence[int] = (0, 1, 2, 3),
    n_shots: int = 16,
    device: str | torch.device | None = "auto",
    out_path: Path | str | None = None,
    bundle: V2EvalBundle | None = None,
) -> dict[str, Any]:
    """Empirically compare uniform ``gumbel=3.0`` vs ``per_modality_gumbel`` on held-out val."""
    if bundle is None:
        bundle = load_v2_model_and_codecs(
            ckpt_path, cache_dir=cache_dir, codecs_dir=codecs_dir, device=device, load_camera=False
        )
    if val_shots is None:
        shots = curate_eval_val_cohort(bundle.cache_dir, n_shots=n_shots)
    else:
        shots = [int(s) for s in val_shots]
    pmg = dict(per_modality_map) if per_modality_map is not None else dict(DEFAULT_PER_MODALITY_GUMBEL)

    u3 = evaluate_rollout_cohort(
        ckpt_path,
        val_shots=shots,
        seeds=seeds,
        gumbel=3.0,
        per_modality_gumbel=None,
        include_onestep=False,
        include_sanity=False,
        allow_test=False,
        bundle=bundle,
    )
    pm = evaluate_rollout_cohort(
        ckpt_path,
        val_shots=shots,
        seeds=seeds,
        gumbel=3.0,
        per_modality_gumbel=pmg,
        include_onestep=False,
        include_sanity=False,
        allow_test=False,
        bundle=bundle,
    )

    winner = "per_modality" if float(pm["physical_score"]) > float(u3["physical_score"]) else "uniform_g3"
    doc = spectral_metrics.sanitize_json(
        {
            "ckpt": str(ckpt_path),
            "val_shots": shots,
            "seeds": [int(s) for s in seeds],
            "per_modality_map": pmg,
            "uniform_g3": u3,
            "per_modality": pm,
            "winner": winner,
        }
    )
    if out_path is not None:
        frame_cache.save_json_atomic(doc, Path(out_path), indent=2)
    return doc


def format_scorecard_markdown(scorecard: Mapping[str, Any]) -> str:
    """Format a concise human-readable Markdown scorecard with sanity rows & stage2r comparison."""
    lines: list[str] = []
    lines.append(
        f"# IGNITE on MAST v2 (25 ms) Rollout Scorecard — Step {scorecard.get('step')}\n"
    )
    lines.append(
        f"- **Split:** `{scorecard.get('split')}` (`{len(scorecard.get('shots', []))}` shots, "
        f"`k0=4` [100 ms] -> `horizon=20` [500 ms])\n"
        f"- **Inference:** `gumbel={scorecard['inference'].get('gumbel')}`, "
        f"`T={scorecard['inference'].get('temperature')}`, `gate={scorecard['inference'].get('gate')}`, "
        f"`consensus_n={scorecard['inference'].get('consensus_n')}`\n"
        f"- **Composite Physical Score (`S_phys`):** `{scorecard.get('physical_score'):.4f}`\n"
    )

    def _fmt(v: Any, nd: int = 3) -> str:
        if v is None:
            return "n/a"
        try:
            fv = float(v)
            return f"{fv:.{nd}f}" if math.isfinite(fv) else "n/a"
        except Exception:
            return "n/a"

    lines.append("## 1. Mirnov Spectrogram 6-Metric Dashboard & TokEye F1\n")
    lines.append(
        "| Probe / Row | TokEye F1 | DiagFD | 2D Sharp | Amp Spread | Time Act | "
        "CRPS Avg | CRPS Max | Spread-Skill | VS-0.5 | JTFS-KAD | Fidelity | Diversity |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for pkey, label in (("omv", "OMV"), ("cc", "CC")):
        psec = scorecard["mirnov"][pkey]
        for rkey, rname in (
            ("real_split_ab", f"{label} Real Split-A vs B (floor)"),
            ("rollout", f"**{label} v2 Rollout**"),
            ("onestep", f"{label} v2 1-Step"),
            ("persistence", f"{label} Persistence"),
            ("blurred_gt", f"{label} Blurred GT"),
            ("time_shuffled_gt", f"{label} Time-Shuffled GT"),
        ):
            r = psec.get(rkey)
            if not isinstance(r, dict):
                continue
            lines.append(
                f"| {rname} | {_fmt(r.get('f1'))} | {_fmt(r.get('diag_fd'))} | "
                f"{_fmt(r.get('sharpness_2d_ratio'))} | {_fmt(r.get('amplitude_spread_ratio'))} | "
                f"{_fmt(r.get('temporal_activity'))} | {_fmt(r.get('crps_avg'))} | "
                f"{_fmt(r.get('crps_max'))} | {_fmt(r.get('spread_skill_ratio'))} | "
                f"{_fmt(r.get('vs_05'))} | {_fmt(r.get('jtfs_kad'), 2)} | "
                f"{_fmt(r.get('prdc_fidelity'))} | {_fmt(r.get('prdc_diversity'))} |"
            )
        lines.append(
            f"| {label} `stage2r` Run 8 / Run 9 (5ms, 100ms) | "
            f"{_fmt(psec['stage2r_r8']['f1'])} / {_fmt(psec['stage2r_r9']['f1'])} | "
            f"— | — | — | — | — | — | — | — | — | — | — |"
        )

    lines.append("\n## 2. D-alpha & SXR ELM/Impulse Suite + Multiscale Intermittency\n")
    lines.append(
        "| Modality | Count MAE (25ms) v2 / Pers | Burst F1 v2 / Pers | "
        "Amp p95 Ratio v2 / Pers | Amp p99 Ratio v2 / Pers | 1D SSIM Contrast v2 / Pers | "
        "F4 Log10 MAE v2 / Pers |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for mod in frame_cache.FASTTS_MODALITIES:
        im = scorecard["impulse"].get(mod, {})
        v2m = im.get("v2", {})
        pm = im.get("persistence", {})
        lines.append(
            f"| `{mod}` | {_fmt(v2m.get('count_mae_25ms'))} / {_fmt(pm.get('count_mae_25ms'))} | "
            f"{_fmt(v2m.get('burst_timing_f1'))} / {_fmt(pm.get('burst_timing_f1'))} | "
            f"{_fmt(v2m.get('amp_p95_ratio'))} / {_fmt(pm.get('amp_p95_ratio'))} | "
            f"{_fmt(v2m.get('amp_p99_ratio'))} / {_fmt(pm.get('amp_p99_ratio'))} | "
            f"{_fmt(v2m.get('fastts_ssim_contrast'))} / {_fmt(pm.get('fastts_ssim_contrast'))} | "
            f"{_fmt(v2m.get('intermittency', {}).get('flatness_f4_log10_mae'))} / "
            f"{_fmt(pm.get('intermittency', {}).get('flatness_f4_log10_mae'))} |"
        )

    sl = scorecard["slow"]
    lines.append("\n## 3. Slow Physical Signals (29 predicted) & Repeat Rate\n")
    lines.append(
        f"- **Median NRMSE:** `{_fmt(sl.get('median_nrmse'), 4)}` "
        f"(vs `stage2r` Run 8: `{sl.get('stage2r_r8_med_nrmse')}`, Run 9: `{sl.get('stage2r_r9_med_nrmse')}` — "
        f"note v2 covers 500 ms horizon and excludes 5 conditioning actuators)\n"
        f"- **Frame Repeat Rate:** `{_fmt(sl.get('repeat_rate'), 4)}` (Truth: `{_fmt(sl.get('truth_repeat_rate'), 4)}`)\n"
        f"- **Token Position Repeat Rate:** `{_fmt(sl.get('position_repeat_rate'), 4)}` (Truth: `{_fmt(sl.get('truth_position_repeat_rate'), 4)}`)\n"
    )
    act_out = scorecard.get("actuators_out")
    if isinstance(act_out, dict):
        lines.append("\n## 4. Predicted Actuators Output Fidelity (`actuators_out`, 5 signals)\n")
        lines.append(
            f"- **Median NRMSE:** `{_fmt(act_out.get('median_nrmse'), 4)}`\n"
            f"- **Frame Repeat Rate:** `{_fmt(act_out.get('repeat_rate'), 4)}` "
            f"(Truth: `{_fmt(act_out.get('truth_repeat_rate'), 4)}`)\n"
        )
        for sig, val in sorted((act_out.get("per_signal") or {}).items()):
            lines.append(f"  - `{sig}`: `{_fmt(val, 4)}`")
    return "\n".join(lines) + "\n"
