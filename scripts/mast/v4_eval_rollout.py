#!/usr/bin/env python3
"""Evaluate IGNITE FAIR-MAST v4 (5 ms, up to ~1B params) rollouts, S_phys scorecard, <EOS> survival & hero plots.

Features:
- Loads ``IGNITEv4Model`` (with optional EMA weights), ``HistoryCacheV4``, all 13 reused v3 codecs
  (Mirnov OMV/CC, FastTS D-alpha/SXR, Camera RGB + stats, FixedCodecBundleV3), AND all 6 new
  FAIR-MAST v4 Tier-1 codecs (``sxr_tangential``, ``bolometer``, ``summary_extra``, ``eq_profiles``,
  ``cxrs``, ``sxr_level_stats``).
- Runs MaskGIT multi-step autoregressive rollouts with ``HistoryCacheV4``, ``forbid_missing=True``,
  per-modality Gumbel noise annealing, optional CFG, and automatic VRAM-safe seed chunking.
- Computes the exact apples-to-apples IGNITE v3 ``S_phys`` scorecard (via ``v3.eval_v3``) PLUS
  v4 Tier-1 physical NRMSE/impulse metrics AND ``TerminationHeadV4`` ``<EOS>`` / TTD survival metrics.
- Renders publication-grade hero plots matching ``v3_eval_rollout.py`` naming:
    * ``rollout_2d_<shot>.png`` (Mirnov OMV/CC spectrograms + seed / <EOS> markers)
    * ``rollout_camera_<shot>.png`` (Plasma camera 500 ms filmstrip)
    * ``rollout_1d_<shot>.png`` (1D slow + 50 kHz FastTS + v4 SXR-tangential / P_rad / T_i CXRS + <EOS> hazard trace)
    * ``v4_rollout_dashboard.{png,pdf}`` (4-panel cohort summary dashboard)
- Strictly enforces the sealed-test guard (refuses ``--split test`` without ``--allow-sealed-test``).
"""

from __future__ import annotations

import argparse
import json
import math
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

with warnings.catch_warnings():
    warnings.filterwarnings(
        "ignore",
        message=r".*torch\.jit\.script.*is deprecated.*",
        category=FutureWarning,
    )
    from tokamak_foundation_model.ignite.mast.v2 import impulse_metrics, spectral_metrics
from tokamak_foundation_model.ignite.mast.v3 import (
    eval_v3,
    fixed_codecs as fc_v3,
    mse_critique_metrics,
    timebase as tb_v3,
)
from tokamak_foundation_model.ignite.mast.v4 import (
    actuators_v4,
    codecs_v4,
    dynamics_v4,
    timebase_v4,
)

# ---------------------------------------------------------------------------
# Constants & Defaults
# ---------------------------------------------------------------------------

DEFAULT_V4_CACHE_DIR: Path = timebase_v4.DEFAULT_V4_CACHE_DIR
DEFAULT_V4_CODECS_DIR: Path = timebase_v4.DEFAULT_V4_CODECS_DIR
DEFAULT_V3_CODECS_DIR: Path = timebase_v4.DEFAULT_V3_CODECS_DIR
DEFAULT_V4_SEALED_TEST_LOG: Path = timebase_v4.DEFAULT_V4_ROOT / "eval" / "SEALED_TEST_DONE.json"

DEFAULT_PER_MODALITY_GUMBEL_V4: dict[str, float] = {
    "mirnov_omv": 3.0,
    "mirnov_cc": 3.0,
    "dalpha": 3.0,
    "sxr_upper": 1.5,
    "sxr_lower": 1.5,
    "sxr_tangential": 1.5,
    "camera_rgb": 3.0,
    "camera_rgb_stats": 1.0,
    "efit_scalars": 1.0,
    "efit_shape_psi": 1.0,
    "thomson_te": 1.0,
    "thomson_ne": 1.0,
    "magnetics_slow": 1.0,
    "actuators_out": 1.0,
    "sxr_level_stats": 1.0,
    "bolometer": 1.0,
    "summary_extra": 1.0,
    "eq_profiles": 1.0,
    "cxrs": 1.0,
}

PHASE_NAMES_V4: tuple[str, ...] = timebase_v4.PHASE_NAMES_V4
HAZARD_NAMES_V4: tuple[str, ...] = ("alive", "normal_termination", "disruption_cq")
TTD_HORIZONS_MS_V4: tuple[int, ...] = timebase_v4.TTD_HORIZONS_MS_V4


# ---------------------------------------------------------------------------
# Evaluation Bundle Loader (v4 Model + v3/v4 Codecs)
# ---------------------------------------------------------------------------


@dataclass
class V4EvalBundle:
    """Loaded IGNITE FAIR-MAST v4 dynamics model + reused v3 & new v4 Tier-1 codecs.

    Duck-type compatible with :class:`eval_v3.V3EvalBundle` so ``decode_v3_seed_to_physical``
    and ``evaluate_decoded_cohort_v3`` compute 100% apples-to-apples v3 ``S_phys`` metrics.
    """

    ckpt_path: Path
    cache_dir: Path
    v4_codecs_dir: Path
    v3_codecs_dir: Path
    cache_v1_dir: Path
    device: torch.device
    model: dynamics_v4.IGNITEv4Model
    cfg: dynamics_v4.IGNITEv4Config
    step: int
    manifest: dict[str, Any]
    splits: dict[str, list[int]]
    presence: dict[str, dict[str, bool]]
    act_stats: actuators_v4.ActuatorStatsV4 | None
    spectro_codecs: dict[str, Any]
    fastts_codecs: dict[str, Any]
    fixed_bundle: Any | None
    v1_stats: dict[str, Any]
    signal_stds: dict[str, float]
    # New v4 Tier-1 decoders (+ optional FPP fixed codecs for ignite_mast_v4_fpp_5ms)
    tier1_codecs: codecs_v4.Tier1FixedCodecsV4 | None = None
    fpp_fixed_codecs: Any | None = None
    sxr_tangential_codec: Any | None = None
    sxr_tangential_stats: codecs_v4.SxrTangentialNormStats | None = None
    # Camera + TokEye (duck-typed fields expected by eval_v3)
    camera_codec: Any | None = None
    camera_fit: Any | None = None
    camera_frames_dir: Path | None = None
    tokeye_model: Any | None = None
    tokeye_audit: dict[str, dict[int, dict[str, Any]]] | None = None
    zarr_root: Path = timebase_v4.LEVEL2_DEFAULT


def _resolve_device(spec: str | torch.device | None) -> torch.device:
    if isinstance(spec, torch.device):
        return spec
    if spec is None or str(spec).strip().lower() == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return torch.device(spec)


def _find_codec_ckpt(
    manifest: Mapping[str, Any],
    mod_name: str,
    fallback_dirs: Sequence[Path],
    filenames: Sequence[str] = ("best.pt", "codec_best.pt", "codec_final.pt"),
) -> Path | None:
    m_info = manifest.get("modalities", {}).get(mod_name, {})
    for key in ("ckpt", "ckpt_path"):
        cand = m_info.get(key)
        if cand and Path(cand).is_file():
            return Path(cand)
    for root in fallback_dirs:
        for fn in filenames:
            p = Path(root) / mod_name / fn
            if p.is_file():
                return p
    return None


def load_v4_model_and_codecs(
    ckpt_path: Path | str,
    *,
    cache_dir: Path | str = DEFAULT_V4_CACHE_DIR,
    v4_codecs_dir: Path | str = DEFAULT_V4_CODECS_DIR,
    v3_codecs_dir: Path | str = DEFAULT_V3_CODECS_DIR,
    cache_v1_dir: Path | str = tb_v3.CACHE_V1_DEFAULT,
    device: str | torch.device | None = "auto",
    use_ema: bool = True,
    load_tokeye: bool = True,
    load_camera: bool = True,
    model_override: dynamics_v4.IGNITEv4Model | None = None,
    step_override: int | None = None,
) -> V4EvalBundle:
    """Load an ``IGNITEv4Model`` checkpoint + all 13 v3 codecs + all 6 v4 Tier-1 codecs."""
    ckpt = Path(ckpt_path)
    cdir = Path(cache_dir)
    k4dir = Path(v4_codecs_dir)
    k3dir = Path(v3_codecs_dir)
    v1_dir = Path(cache_v1_dir)
    dev = _resolve_device(device)

    if model_override is not None:
        model = model_override.to(dev).eval()
        cfg = model.cfg
        step = int(step_override or 0)
    else:
        model, cfg, ckpt_doc = dynamics_v4.load_v4_checkpoint(
            ckpt, device=dev, dropout=0.0, grad_ckpt_mode="none", use_ema=bool(use_ema)
        )
        model.eval()
        step = int(step_override if step_override is not None else ckpt_doc.get("step", 0))

    manifest_p = cdir / "_codec_manifest.json"
    manifest = json.loads(manifest_p.read_text(encoding="utf-8")) if manifest_p.is_file() else {}

    splits_p = cdir / "splits.json"
    if splits_p.is_file():
        raw_sp = json.loads(splits_p.read_text(encoding="utf-8"))
        splits = {k: [int(s) for s in v] for k, v in raw_sp.items() if isinstance(v, list)}
    else:
        splits = {"train": [], "val": [], "test": []}

    presence: dict[str, dict[str, bool]] = {}
    for pname in ("presence.json", "_presence.json"):
        pp = cdir / pname
        if pp.is_file():
            pdoc = json.loads(pp.read_text(encoding="utf-8"))
            presence = pdoc.get("presence", pdoc) if isinstance(pdoc, dict) else {}
            break

    act_stats = None
    for cand_a in (
        k4dir / "actuator_stats_v4.json",
        k4dir / "actuator_stats_v4.npz",
        cdir / "actuator_stats_v4.json",
    ):
        if cand_a.is_file():
            try:
                act_stats = actuators_v4.ActuatorStatsV4.load(cand_a)
                break
            except Exception:
                pass

    # Reused v3 learned Phase-A codecs + new v4 sxr_tangential FastTS codec
    spectro_codecs: dict[str, Any] = {}
    fastts_codecs: dict[str, Any] = {}
    sxr_tang_codec: Any | None = None
    sxr_tang_stats: codecs_v4.SxrTangentialNormStats | None = None
    try:
        from tokamak_foundation_model.ignite.mast.v3 import phase_a_codecs as v3_pa

        for mod in tb_v3.MIRNOV_MODALITIES:
            cp = _find_codec_ckpt(manifest, mod, (k3dir, k4dir))
            if cp is not None:
                spectro_codecs[mod] = v3_pa.load_spectro_v3_checkpoint(cp, device=dev)
        for mod in tb_v3.FASTTS_MODALITIES:
            cp = _find_codec_ckpt(manifest, mod, (k3dir, k4dir))
            if cp is not None:
                fastts_codecs[mod] = v3_pa.load_fastts_v3_checkpoint(cp, device=dev)
        cp_st = _find_codec_ckpt(manifest, "sxr_tangential", (k4dir,))
        if cp_st is not None:
            sxr_tang_codec = v3_pa.load_fastts_v3_checkpoint(cp_st, device=dev)
    except Exception:
        pass

    for st_cand in (k4dir / "sxr_tangential_stats.json", k4dir / "sxr_tangential" / "sxr_tangential_stats.json"):
        if st_cand.is_file():
            try:
                sxr_tang_stats = codecs_v4.SxrTangentialNormStats.load(st_cand)
                break
            except Exception:
                pass

    # Reused v3 FixedCodecBundleV3 (efit_scalars, efit_shape_psi, thomson_te/ne, magnetics_slow, actuators_out)
    fixed_bundle: Any | None = None
    for fc_cand in (k3dir / "fixed_codecs", k3dir):
        if (fc_cand / "fixed_codecs_v3.json").is_file() and (fc_cand / "fixed_codecs_v3.npz").is_file():
            try:
                fixed_bundle = fc_v3.FixedCodecBundleV3.load(fc_cand)
                break
            except Exception:
                pass

    # New v4 Tier1FixedCodecsV4 (bolometer, summary_extra, eq_profiles, cxrs, sxr_level_stats)
    tier1_codecs: codecs_v4.Tier1FixedCodecsV4 | None = None
    for t1_cand in (k4dir / "tier1_fixed_codecs", k4dir):
        if (t1_cand / "tier1_fixed_codecs_v4.npz").is_file():
            try:
                tier1_codecs = codecs_v4.Tier1FixedCodecsV4.load(t1_cand)
                break
            except Exception:
                pass

    # Optional FPPFixedCodecsV4 when evaluating an ignite_mast_v4_fpp_5ms cache
    fpp_fixed_codecs: Any | None = None
    if str(manifest.get("schema_version", "")) == "ignite_mast_v4_fpp_5ms":
        from tokamak_foundation_model.ignite.mast.v4 import fpp_v4

        for fpp_cand in (
            k4dir / "fpp_fixed_codecs",
            cdir.parent / "codecs" / "fpp_fixed_codecs",
            k4dir,
        ):
            if (fpp_cand / "fpp_fixed_codecs_v4.npz").is_file():
                try:
                    fpp_fixed_codecs = fpp_v4.FPPFixedCodecsV4.load(fpp_cand)
                    break
                except Exception:
                    pass

    from tokamak_foundation_model.ignite.mast import transform

    v1_stats = transform.load_stats(v1_dir / "stats.npz") if (v1_dir / "stats.npz").is_file() else {}
    signal_stds = eval_v3._default_signal_stds()

    # Camera codec + fit
    cam_codec = cam_fit = cam_frames_dir = None
    if load_camera:
        try:
            from tokamak_foundation_model.ignite.mast.port import camera as port_camera
            from tokamak_foundation_model.ignite.mast.v2 import camera_align

            cam_info = manifest.get("modalities", {}).get("camera_rgb", {})
            cam_ckpt = Path(
                cam_info.get("ckpt")
                or manifest.get("camera_codec_path")
                or camera_align.CAMERA_CODEC_CKPT_DEFAULT
            )
            cam_fit_dir = Path(
                manifest.get("camera_fit_path") or camera_align.CAMERA_FIT_DIR_DEFAULT
            )
            cam_frames_dir = Path(
                manifest.get("camera_frames_dir") or camera_align.CAMERA_FRAMES_DIR_DEFAULT
            )
            if cam_ckpt.is_file() and cam_fit_dir.is_dir():
                cam_codec, _ = camera_align.load_camera_codec(cam_ckpt, device=dev)
                cam_fit = port_camera.load_camera_fit(cam_fit_dir)
        except Exception:
            pass

    # TokEye UNet + probe audit
    tokeye_model = None
    tokeye_audit: dict[str, dict[int, dict[str, Any]]] = {}
    try:
        from tokamak_foundation_model.ignite.mast.v2 import phase_a_codecs as v2_pa

        tokeye_audit = v2_pa.load_tokeye_audit(v2_pa.DEFAULT_TOKEYE_SCORES_DIR)
        if load_tokeye and v2_pa.DEFAULT_TOKEYE_CKPT.is_file():
            from labeler.events.unet import load_unet

            tokeye_model = load_unet(str(v2_pa.DEFAULT_TOKEYE_CKPT), device=str(dev)).eval()
    except Exception:
        pass

    return V4EvalBundle(
        ckpt_path=ckpt,
        cache_dir=cdir,
        v4_codecs_dir=k4dir,
        v3_codecs_dir=k3dir,
        cache_v1_dir=v1_dir,
        device=dev,
        model=model,
        cfg=cfg,
        step=step,
        manifest=manifest,
        splits=splits,
        presence=presence,
        act_stats=act_stats,
        spectro_codecs=spectro_codecs,
        fastts_codecs=fastts_codecs,
        fixed_bundle=fixed_bundle,
        v1_stats=v1_stats,
        signal_stds=signal_stds,
        tier1_codecs=tier1_codecs,
        fpp_fixed_codecs=fpp_fixed_codecs,
        sxr_tangential_codec=sxr_tang_codec,
        sxr_tangential_stats=sxr_tang_stats,
        camera_codec=cam_codec,
        camera_fit=cam_fit,
        camera_frames_dir=cam_frames_dir,
        tokeye_model=tokeye_model,
        tokeye_audit=tokeye_audit,
    )


# ---------------------------------------------------------------------------
# MaskGIT Autoregressive Rollout Engine for IGNITEv4Model + HistoryCacheV4
# ---------------------------------------------------------------------------


def _cosine_keep_fractions(steps: int) -> list[float]:
    if steps <= 1:
        return [0.0]
    return [math.cos(0.5 * math.pi * (i + 1) / steps) for i in range(steps)]


def _apply_forbid_v4(
    logits: Mapping[str, Tensor],
    cfg: dynamics_v4.IGNITEv4Config,
    *,
    forbid_missing: bool = True,
) -> dict[str, Tensor]:
    out: dict[str, Tensor] = {}
    for m in cfg.modalities:
        lg = logits[m.name]
        if forbid_missing and m.missing_code is not None and m.missing_code < lg.shape[-1]:
            lg = lg.clone()
            lg[..., m.missing_code] = float("-inf")
        out[m.name] = lg
    return out


def _sample_categorical_v4(
    logits: Tensor,
    *,
    temperature: float = 1.0,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor]:
    """Sample token IDs from ``(..., V)`` logits and return ``(samples, chosen_prob)``."""
    lg = logits.float()
    if temperature <= 0.0:
        probs = lg.softmax(dim=-1)
        samples = probs.argmax(dim=-1)
        conf = probs.gather(-1, samples.unsqueeze(-1)).squeeze(-1)
        return samples, conf
    scaled = lg / float(temperature)
    probs = scaled.softmax(dim=-1)
    flat_p = probs.reshape(-1, probs.shape[-1])
    # Guard against all-zero / NaN rows when all bins were forbidden
    bad = ~torch.isfinite(flat_p).all(dim=-1) | (flat_p.sum(dim=-1) <= 0.0)
    if bool(bad.any()):
        flat_p = flat_p.clone()
        flat_p[bad] = 1.0 / float(probs.shape[-1])
    samples = torch.multinomial(flat_p, 1, generator=generator).reshape(probs.shape[:-1])
    conf = probs.gather(-1, samples.unsqueeze(-1)).squeeze(-1)
    return samples, conf


def resolve_per_modality_gumbel_v4(
    gumbel_scalar: float,
    gumbel_json: str | Path | None = None,
) -> dict[str, float]:
    """Build a 19-modality Gumbel map, gracefully extending v3 JSON configs to v4."""
    base = dict(DEFAULT_PER_MODALITY_GUMBEL_V4)
    if gumbel_json and str(gumbel_json).strip():
        raw = json.loads(Path(gumbel_json).read_text(encoding="utf-8"))
        if isinstance(raw, Mapping):
            # Support nested {"gumbel": {...}} or flat {"mirnov_omv": 3.0, ...}
            src = raw.get("gumbel", raw) if isinstance(raw.get("gumbel"), Mapping) else raw
            for k, v in src.items():
                if k in base:
                    base[k] = float(v)
            # If sxr_upper/lower were customized in a v3 json but sxr_tangential wasn't, mirror sxr_upper
            if "sxr_tangential" not in src and "sxr_upper" in src:
                base["sxr_tangential"] = float(src["sxr_upper"])
            return base
    # Uniformly scale fast/spectro/camera to gumbel_scalar while keeping ordered_soft conservative
    for m in timebase_v4.CANONICAL_MODALITIES_V4:
        if not m.ordered_soft:
            base[m.name] = float(gumbel_scalar)
    return base


def _estimate_seed_chunk_size(cfg: dynamics_v4.IGNITEv4Config, n_frames: int, n_seeds: int, dev: torch.device) -> int:
    if dev.type != "cuda":
        return min(int(n_seeds), 2)
    # KV cache per seed: 2 * depth * (1 + tokens_per_frame) * n_frames * d_model * 2 bytes (bf16)
    bytes_per_seed = (
        2
        * int(cfg.depth)
        * (1 + int(cfg.tokens_per_frame) + int(getattr(cfg, "n_reg_tokens", 0)))
        * int(n_frames)
        * int(cfg.d_model)
        * 2
    )
    budget_bytes = 90 * (1024**3)  # comfortable headroom on 280 GiB HBM (also safe on 140+ GiB)
    max_chunk = max(1, int(budget_bytes // max(1, bytes_per_seed)))
    return max(1, min(int(n_seeds), max_chunk))


@torch.no_grad()
def rollout_v4_samples(
    model: dynamics_v4.IGNITEv4Model,
    seed_codes: Mapping[str, Tensor],
    actuators: Tensor,
    n_predict: int,
    *,
    seed_soft_hi_weight: Mapping[str, Tensor] | None = None,
    n_seeds: int = 4,
    seed_base: int = 0,
    seed_chunk_size: int | None = None,
    temperature: float = 1.0,
    gumbel: float | Mapping[str, float] = 3.0,
    cfg_scale: float = 1.0,
    decode_steps: int = 10,
    forbid_missing: bool = True,
    device_id: int | str = "mast",
    stop_on_eos: bool = True,
    eos_tau: float = 0.50,
    eos_hysteresis: int = 2,
    teacher_forced_codes: Mapping[str, Tensor] | None = None,
    teacher_forced_soft: Mapping[str, Tensor] | None = None,
) -> dict[str, Any]:
    """Run ``K = n_seeds`` independent MaskGIT rollouts using ``HistoryCacheV4`` and capture ``<EOS>`` traces.

    Parameters
    ----------
    seed_codes : dict[str, Tensor]
        Each ``(1, K0, n_tok)`` long tensor on ``device``.
    actuators : Tensor
        ``(1, F_total, D_act_packed)`` float tensor on ``device`` (``F_total >= K0 + n_predict``).

    Returns
    -------
    dict with:
      - ``codes``: ``{mod_name: (K, F_total, n_tok)}`` int64 on CPU
      - ``termination``: ``{phase_logits (K, F, 7), hazard_logits (K, F, 3), ttd_logits (K, F, 3)}`` float32 on CPU (or None)
    """
    cfg = model.cfg
    ref = seed_codes[cfg.modalities[0].name]
    b_in, k0 = int(ref.shape[0]), int(ref.shape[1])
    if b_in != 1:
        raise ValueError(f"rollout_v4_samples expects single-shot batch B=1, got B={b_in}")
    n_pred = int(n_predict)
    n_total = k0 + n_pred
    if int(actuators.shape[1]) < n_total:
        raise ValueError(f"actuators has {actuators.shape[1]} frames; need K0+n_predict={n_total}")

    device = ref.device
    amp_on = device.type == "cuda"
    chunk_sz = (
        int(seed_chunk_size)
        if (seed_chunk_size is not None and int(seed_chunk_size) > 0)
        else _estimate_seed_chunk_size(cfg, n_total, n_seeds, device)
    )
    guided = abs(float(cfg_scale) - 1.0) > 1e-8
    keep_masked = _cosine_keep_fractions(int(decode_steps))

    def _gumbel_for(mod_name: str) -> float:
        if isinstance(gumbel, Mapping):
            return float(gumbel.get(mod_name, 0.0))
        return float(gumbel)

    # Seed-frame termination predictions (computed once on B=1 seed prefix)
    seed_term_single: dict[str, Tensor] | None = None
    with torch.inference_mode(), torch.autocast(
        device_type=device.type, dtype=torch.bfloat16, enabled=amp_on
    ):
        if model.term_head is not None and k0 > 0:
            h_seed = model.encode(
                seed_codes,
                actuators[:, :k0],
                soft_hi_weight=seed_soft_hi_weight,
                device_id=device_id,
            )
            st_raw = model.predict_termination(h_seed)
            if st_raw is not None:
                seed_term_single = {k: v.float().cpu() for k, v in st_raw.items()}

    all_codes_chunks: dict[str, list[Tensor]] = {m.name: [] for m in cfg.modalities}
    all_term_chunks: dict[str, list[Tensor]] = {
        "phase_logits": [],
        "hazard_logits": [],
        "ttd_logits": [],
    }
    all_eos_stop_chunks: list[Tensor] = []
    has_term = model.term_head is not None

    for c_start in range(0, int(n_seeds), chunk_sz):
        c_end = min(int(n_seeds), c_start + chunk_sz)
        kc = c_end - c_start

        gen = torch.Generator(device=device)
        gen.manual_seed(int(seed_base) + c_start * 1009 + 17)

        seed_c_exp = {m.name: seed_codes[m.name].expand(kc, -1, -1).contiguous() for m in cfg.modalities}
        seed_w_exp = (
            {
                m.name: seed_soft_hi_weight[m.name].expand(kc, -1, -1).contiguous()
                for m in cfg.modalities
                if m.ordered_soft and m.name in seed_soft_hi_weight
            }
            if seed_soft_hi_weight is not None
            else {}
        )
        acts_exp = actuators[:, :n_total].expand(kc, -1, -1).contiguous()

        traj_codes: dict[str, list[Tensor]] = {
            m.name: [seed_c_exp[m.name].long().cpu()] for m in cfg.modalities
        }
        term_steps: dict[str, list[Tensor]] = {
            k: ([seed_term_single[k].expand(kc, -1, -1).clone()] if seed_term_single is not None else [])
            for k in ("phase_logits", "hazard_logits", "ttd_logits")
        }
        eos_stop_chunk = torch.full((kc,), -1, dtype=torch.long)
        halted_chunk = torch.zeros(kc, dtype=torch.bool, device=device)
        frozen_frames: dict[str, Tensor] = {
            m.name: seed_c_exp[m.name][:, -1].clone() for m in cfg.modalities
        }
        haz_probs_gen: list[Tensor] = []
        last_term_cpu: dict[str, Tensor] | None = None

        with torch.inference_mode(), torch.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=amp_on
        ):
            if guided:
                seed_c_2 = {m.name: torch.cat([seed_c_exp[m.name], seed_c_exp[m.name]], dim=0) for m in cfg.modalities}
                seed_w_2 = {k: torch.cat([v, v], dim=0) for k, v in seed_w_exp.items()}
                acts_seed_2 = torch.cat([acts_exp[:, :k0], acts_exp[:, :k0]], dim=0)
                act_null_2 = torch.arange(2 * kc, device=device) >= kc
                cache = model.start_history_cache(
                    seed_c_2,
                    acts_seed_2,
                    act_null=act_null_2,
                    soft_hi_weight=seed_w_2 or None,
                    device_id=device_id,
                    max_len=n_total,
                )
            else:
                act_null_2 = None
                cache = model.start_history_cache(
                    seed_c_exp,
                    acts_exp[:, :k0],
                    soft_hi_weight=seed_w_exp or None,
                    device_id=device_id,
                    max_len=n_total,
                )

            for step_f in range(n_pred):
                f_idx = k0 + step_f
                if stop_on_eos and has_term and bool(halted_chunk.all()):
                    # All seeds in this chunk have autonomously halted on <EOS>:
                    # stop running the transformer and pad remaining slots with the halted state.
                    rem = n_pred - step_f
                    for m in cfg.modalities:
                        pad_c = frozen_frames[m.name].unsqueeze(1).expand(kc, rem, -1).long().cpu()
                        traj_codes[m.name].append(pad_c)
                    if last_term_cpu is not None:
                        for tk in ("phase_logits", "hazard_logits", "ttd_logits"):
                            term_steps[tk].append(last_term_cpu[tk].expand(kc, rem, -1).clone())
                    break

                act_f = acts_exp[:, f_idx : f_idx + 1]
                act_f_2 = torch.cat([act_f, act_f], dim=0) if guided else None

                frame: dict[str, Tensor] = {
                    m.name: torch.full((kc, m.n_tok), m.mask_id, device=device, dtype=torch.long)
                    for m in cfg.modalities
                }
                frame_soft: dict[str, Tensor] = {
                    m.name: torch.zeros((kc, m.n_tok), device=device, dtype=torch.float32)
                    for m in cfg.modalities
                    if m.ordered_soft
                }
                revealed: dict[str, Tensor] = {
                    m.name: torch.zeros((kc, m.n_tok), device=device, dtype=torch.bool)
                    for m in cfg.modalities
                }
                fully_revealed: set[str] = set()

                def _next_logits() -> dict[str, Tensor]:
                    f_in = {name: c.unsqueeze(1) for name, c in frame.items()}
                    fs_in = {name: w.unsqueeze(1) for name, w in frame_soft.items()}
                    if not guided:
                        raw = model.next_frame_logits(
                            cache, f_in, act_f, frame_soft_hi_weight=fs_in
                        )
                        assert isinstance(raw, dict)
                        return _apply_forbid_v4(
                            {k: v[:, -1] for k, v in raw.items()}, cfg, forbid_missing=forbid_missing
                        )
                    f_2 = {name: torch.cat([c, c], dim=0) for name, c in f_in.items()}
                    fs_2 = {name: torch.cat([w, w], dim=0) for name, w in fs_in.items()}
                    assert act_f_2 is not None
                    raw = model.next_frame_logits(
                        cache, f_2, act_f_2, act_null=act_null_2, frame_soft_hi_weight=fs_2
                    )
                    assert isinstance(raw, dict)
                    comb = {
                        name: lg[kc:, -1].float() + float(cfg_scale) * (lg[:kc, -1].float() - lg[kc:, -1].float())
                        for name, lg in raw.items()
                    }
                    return _apply_forbid_v4(comb, cfg, forbid_missing=forbid_missing)

                for s_idx, masked_frac in enumerate(keep_masked):
                    step_logits = _next_logits()
                    for m in cfg.modalities:
                        if m.name in fully_revealed:
                            continue
                        n_unrev_target = int(round(masked_frac * m.n_tok))
                        n_reveal = max(0, m.n_tok - n_unrev_target)
                        if n_reveal == 0:
                            continue
                        samples, conf = _sample_categorical_v4(
                            step_logits[m.name], temperature=temperature, generator=gen
                        )
                        if n_reveal >= m.n_tok:
                            take = ~revealed[m.name]
                            frame[m.name] = torch.where(take, samples, frame[m.name])
                            revealed[m.name].fill_(True)
                            fully_revealed.add(m.name)
                            continue
                        g_sc = _gumbel_for(m.name)
                        if g_sc > 0.0:
                            u = torch.rand(conf.shape, generator=gen, device=device).clamp_(1e-9, 1.0 - 1e-9)
                            anneal = g_sc * (1.0 - s_idx / max(1, len(keep_masked)))
                            score = conf.clamp_min(1e-12).log() + anneal * (-torch.log(-torch.log(u)))
                        else:
                            score = conf.clamp_min(1e-12).log()
                        score = score.masked_fill(revealed[m.name], float("inf"))
                        rev_idx = score.argsort(dim=-1, descending=True)[:, :n_reveal]
                        newly = torch.zeros_like(revealed[m.name])
                        newly.scatter_(1, rev_idx, True)
                        take = newly & (~revealed[m.name])
                        frame[m.name] = torch.where(take, samples, frame[m.name])
                        revealed[m.name] = revealed[m.name] | newly

                # Preserve frozen halted frame for any seed that already triggered <EOS>
                if stop_on_eos and bool(halted_chunk.any()):
                    h_view = halted_chunk.view(kc, 1)
                    for m in cfg.modalities:
                        frame[m.name] = torch.where(h_view, frozen_frames[m.name], frame[m.name])

                # Commit frame to HistoryCacheV4 and harvest TerminationHeadV4 logits for free!
                if teacher_forced_codes is not None:
                    commit_c = {
                        name: teacher_forced_codes[name][:, f_idx : f_idx + 1]
                        .to(device=device, dtype=torch.long)
                        .expand(kc, 1, -1)
                        for name in frame
                    }
                    commit_w = {
                        name: (
                            teacher_forced_soft[name][:, f_idx : f_idx + 1]
                            .to(device=device, dtype=torch.float32)
                            .expand(kc, 1, -1)
                            if (teacher_forced_soft is not None and name in teacher_forced_soft)
                            else torch.zeros(
                                (kc, 1, frame[name].shape[-1]), dtype=torch.float32, device=device
                            )
                        )
                        for name in frame_soft
                    }
                else:
                    commit_c = {name: c.unsqueeze(1) for name, c in frame.items()}
                    commit_w = {name: w.unsqueeze(1) for name, w in frame_soft.items()}
                if guided:
                    commit_c_2 = {name: torch.cat([c, c], dim=0) for name, c in commit_c.items()}
                    commit_w_2 = {name: torch.cat([w, w], dim=0) for name, w in commit_w.items()}
                    assert act_f_2 is not None
                    term_f = model.extend_history_cache(
                        cache, commit_c_2, act_f_2, act_null=act_null_2, frame_soft_hi_weight=commit_w_2
                    )
                    if has_term and term_f is not None:
                        last_term_cpu = {
                            tk: term_f[tk][:kc].float().cpu()
                            for tk in ("phase_logits", "hazard_logits", "ttd_logits")
                        }
                        for tk, tv in last_term_cpu.items():
                            term_steps[tk].append(tv)
                else:
                    term_f = model.extend_history_cache(
                        cache, commit_c, act_f, frame_soft_hi_weight=commit_w
                    )
                    if has_term and term_f is not None:
                        last_term_cpu = {
                            tk: term_f[tk].float().cpu()
                            for tk in ("phase_logits", "hazard_logits", "ttd_logits")
                        }
                        for tk, tv in last_term_cpu.items():
                            term_steps[tk].append(tv)

                if stop_on_eos and has_term and last_term_cpu is not None:
                    hz_p_step = torch.softmax(last_term_cpu["hazard_logits"], dim=-1)  # (kc, 1, 3)
                    haz_probs_gen.append(hz_p_step)
                    hz_hist = torch.cat(haz_probs_gen, dim=1)  # (kc, step_f + 1, 3)
                    stop_now = dynamics_v4.TerminationHeadV4.should_stop_eos(
                        hz_hist, tau_eos=float(eos_tau), hysteresis_frames=int(eos_hysteresis)
                    )
                    for ki in range(kc):
                        if bool(stop_now[ki]) and int(eos_stop_chunk[ki]) < 0:
                            eos_stop_chunk[ki] = int(f_idx)
                            halted_chunk[ki] = True
                            for m in cfg.modalities:
                                frozen_frames[m.name][ki] = frame[m.name][ki].clone()

                for m in cfg.modalities:
                    traj_codes[m.name].append(frame[m.name].unsqueeze(1).long().cpu())

        for m in cfg.modalities:
            all_codes_chunks[m.name].append(torch.cat(traj_codes[m.name], dim=1))
        if has_term and term_steps["hazard_logits"]:
            for tk in ("phase_logits", "hazard_logits", "ttd_logits"):
                all_term_chunks[tk].append(torch.cat(term_steps[tk], dim=1))
        all_eos_stop_chunks.append(eos_stop_chunk)

        del cache
        if device.type == "cuda":
            torch.cuda.empty_cache()

    codes_out = {m.name: torch.cat(all_codes_chunks[m.name], dim=0) for m in cfg.modalities}
    term_out = (
        {tk: torch.cat(all_term_chunks[tk], dim=0) for tk in ("phase_logits", "hazard_logits", "ttd_logits")}
        if (has_term and all_term_chunks["hazard_logits"])
        else None
    )
    eos_stop_out = torch.cat(all_eos_stop_chunks, dim=0)
    return {"codes": codes_out, "termination": term_out, "eos_stop_frame": eos_stop_out}


# ---------------------------------------------------------------------------
# Shot Selection, Rollout Execution & Multi-Modality Physical Decoding
# ---------------------------------------------------------------------------


def curate_eval_val_cohort_v4(
    cache_dir: Path | str = DEFAULT_V4_CACHE_DIR,
    *,
    n_shots: int = 24,
    min_live: int = 40,
    seed: int = 0,
    prefer_hero: bool = True,
) -> list[int]:
    """Select a diverse held-out ``val`` cohort strictly disjoint from ``splits['test']``."""
    return eval_v3.curate_eval_val_cohort_v3(
        cache_dir=cache_dir,
        n_shots=n_shots,
        min_live=min_live,
        seed=seed,
        prefer_hero=prefer_hero,
    )


def rollout_v4_shot(
    bundle: V4EvalBundle,
    shot: int | str,
    *,
    k0: int = timebase_v4.K0_SEED_DEFAULT,
    horizon: int = timebase_v4.EVAL_ROLLOUT_FRAMES,
    n_seeds: int = 4,
    seed_base: int = 0,
    seed_chunk_size: int | None = None,
    temperature: float = 1.0,
    gumbel: float | Mapping[str, float] = 3.0,
    cfg_scale: float = 1.0,
    decode_steps: int = 10,
    split: str = "val",
    allow_sealed_test: bool = False,
    sealed_log_path: Path | str = DEFAULT_V4_SEALED_TEST_LOG,
    stop_on_eos: bool = True,
    eos_tau: float = 0.50,
    eos_hysteresis: int = 2,
    teacher_forced: bool = False,
) -> dict[str, Any]:
    """Run K-seed v4 rollout on one cached shot and collect ground-truth + predicted codes & <EOS> traces."""
    shot_id = int(shot)
    if shot_id in set(bundle.splits.get("test", ())):
        eval_v3.check_sealed_test_guard(
            "test",
            allow_sealed_test=allow_sealed_test,
            eval_key=f"rollout_v4_shot_{shot_id}",
            sealed_log_path=sealed_log_path,
        )
    elif str(split).strip().lower() == "test":
        eval_v3.check_sealed_test_guard(
            split,
            allow_sealed_test=allow_sealed_test,
            eval_key="rollout_v4",
            sealed_log_path=sealed_log_path,
        )

    entry = torch.load(bundle.cache_dir / f"{shot_id}.pt", map_location="cpu", weights_only=False)
    n_k0 = int(k0)
    n_avail = int(entry.get("n_frames", entry["actuators"].shape[0]))
    n_live = int(entry.get("n_live", n_avail))
    n_frames = min(n_k0 + int(horizon), n_avail, n_live, timebase_v4.MAX_EVAL_FRAMES)
    if n_frames <= n_k0:
        raise ValueError(f"Shot {shot_id} has n_frames={n_frames} <= k0={n_k0}")

    dev = bundle.device
    gt_codes = {m.name: entry["codes"][m.name][:n_frames].long().cpu() for m in bundle.cfg.modalities}
    raw_soft = entry.get("soft_hi_weight", {}) or {}
    gt_soft = {
        m.name: raw_soft[m.name][:n_frames].float().cpu()
        for m in bundle.cfg.modalities
        if m.ordered_soft and m.name in raw_soft
    }

    seed_codes = {m: c[:n_k0].unsqueeze(0).to(dev) for m, c in gt_codes.items()}
    seed_soft = {m: w[:n_k0].unsqueeze(0).to(dev) for m, w in gt_soft.items()} or None
    acts_cpu = entry["actuators"][:n_frames].float()
    acts_t = acts_cpu.unsqueeze(0).to(dev)
    n_pred = n_frames - n_k0

    tf_codes = {m: c.unsqueeze(0) for m, c in gt_codes.items()} if teacher_forced else None
    tf_soft = ({m: w.unsqueeze(0) for m, w in gt_soft.items()} or None) if teacher_forced else None

    res = rollout_v4_samples(
        bundle.model,
        seed_codes,
        acts_t,
        n_predict=n_pred,
        seed_soft_hi_weight=seed_soft,
        n_seeds=int(n_seeds),
        seed_base=int(seed_base),
        seed_chunk_size=seed_chunk_size,
        temperature=float(temperature),
        gumbel=gumbel,
        cfg_scale=float(cfg_scale),
        decode_steps=int(decode_steps),
        forbid_missing=True,
        stop_on_eos=bool(stop_on_eos),
        eos_tau=float(eos_tau),
        eos_hysteresis=int(eos_hysteresis),
        teacher_forced_codes=tf_codes,
        teacher_forced_soft=tf_soft,
    )

    pred_codes_seeds = [
        {m: res["codes"][m][k, :n_frames].long().cpu() for m in gt_codes}
        for k in range(int(n_seeds))
    ]
    live_mask = (
        entry["live"][:n_frames].bool().cpu().numpy()
        if "live" in entry
        else np.ones(n_frames, dtype=bool)
    )
    present = dict(entry.get("present", {}))
    if not present and str(shot_id) in bundle.presence:
        present = {str(k): bool(v) for k, v in bundle.presence[str(shot_id)].items()}

    # Ground-truth termination metadata (phase_id, hazard_target, hazard_mask, ttd_targets, termination dict)
    gt_term: dict[str, Any] = {
        "phase_id": entry["phase_id"][:n_frames].long().cpu().numpy() if "phase_id" in entry else None,
        "hazard_target": entry["hazard_target"][:n_frames].long().cpu().numpy() if "hazard_target" in entry else None,
        "hazard_mask": entry["hazard_mask"][:n_frames].bool().cpu().numpy() if "hazard_mask" in entry else None,
        "ttd_targets": entry["ttd_targets"][:n_frames].float().cpu().numpy() if "ttd_targets" in entry else None,
        "termination": dict(entry.get("termination") or {}),
    }

    eos_stop_frames = [int(x) for x in res["eos_stop_frame"].tolist()]
    t0_s_val = float(entry.get("t0_s", 0.0))
    dt_s_val = float(entry.get("dt_s", timebase_v4.DT_FRAME_S))
    eos_stop_ms = [
        (t0_s_val + f_s * dt_s_val) * 1e3 if f_s >= 0 else float("nan")
        for f_s in eos_stop_frames
    ]

    return {
        "shot": shot_id,
        "k0": n_k0,
        "n_frames": n_frames,
        "n_live": n_live,
        "horizon": n_pred,
        "requested_horizon": int(horizon),
        "t0_s": t0_s_val,
        "dt_s": dt_s_val,
        "live_mask": live_mask,
        "present": present,
        "gt_codes": gt_codes,
        "gt_soft": gt_soft,
        "pred_codes_seeds": pred_codes_seeds,
        "actuators_edited": acts_cpu,
        "pred_termination": res["termination"],
        "gt_termination": gt_term,
        "stop_on_eos": bool(stop_on_eos),
        "eos_stop_frames": eos_stop_frames,
        "eos_stop_ms": eos_stop_ms,
        "step": int(bundle.step),
    }


def _decode_v4_tier1_seed(
    rollout_res: Mapping[str, Any],
    seed_idx: int,
    bundle: V4EvalBundle,
) -> dict[str, Any]:
    """Decode the 6 new FAIR-MAST v4 Tier-1 modalities for one seed to physical units."""
    k0 = int(rollout_res["k0"])
    n_f = int(rollout_res["n_frames"])
    present = dict(rollout_res.get("present", {}))
    gt_codes = {m: c[:n_f] for m, c in rollout_res["gt_codes"].items()}
    pred_codes = {m: c[:n_f] for m, c in rollout_res["pred_codes_seeds"][seed_idx].items()}
    pers_codes = {
        m: torch.cat([c[:k0], c[k0 - 1 : k0].expand(n_f - k0, -1)], dim=0)
        for m, c in gt_codes.items()
    }
    gt_soft = rollout_res.get("gt_soft") or {}

    out: dict[str, Any] = {}

    # 1. sxr_tangential (50 kHz FastTS5msCodec, 18 ch x 250 samples/frame)
    if (
        bundle.sxr_tangential_codec is not None
        and "sxr_tangential" in gt_codes
        and bool(present.get("sxr_tangential", False))
    ):
        codec_ent = bundle.sxr_tangential_codec
        codec = codec_ent[0] if isinstance(codec_ent, tuple) else codec_ent

        def _dec_st(c_f: Tensor) -> np.ndarray:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message=r".*torch\.jit\.script.*is deprecated.*", category=FutureWarning)
                from tokamak_foundation_model.ignite import eval_dynamics as ev

            arr_std = ev.decode_flat_chunked(codec, c_f.long().clamp(0, 999), bundle.device, chunk=24)
            if bundle.sxr_tangential_stats is not None:
                nf_a, nc_a, nt_a = arr_std.shape
                flat = arr_std.transpose(1, 0, 2).reshape(nc_a, nf_a * nt_a)
                phys = bundle.sxr_tangential_stats.denormalize(flat)
                return phys.reshape(nc_a, nf_a, nt_a).transpose(1, 0, 2)
            return arr_std

        gt_st = _dec_st(gt_codes["sxr_tangential"])
        ro_st = _dec_st(pred_codes["sxr_tangential"])
        pe_st = _dec_st(pers_codes["sxr_tangential"])
        try:
            ch_live = codecs_v4.compute_sxr_tangential_liveness(gt_st, None)
            h_idx = np.flatnonzero(ch_live)
            if h_idx.size == 0:
                h_idx = np.arange(gt_st.shape[1], dtype=np.int64)
        except Exception:
            h_idx = np.arange(gt_st.shape[1], dtype=np.int64)
        out["sxr_tangential"] = {
            "truth": gt_st,
            "rollout": ro_st,
            "persistence": pe_st,
            "healthy_idx": h_idx,
        }

    # 2–6. Tier-1 Ordered-256 soft modalities (bolometer, summary_extra, eq_profiles, cxrs, sxr_level_stats)
    t1 = bundle.tier1_codecs
    if t1 is not None:
        zeros_w = lambda c: torch.zeros(c.shape, dtype=torch.float32)  # noqa: E731

        def _gt_w(mod: str) -> Tensor:
            return gt_soft[mod][:n_f] if mod in gt_soft else zeros_w(gt_codes[mod])

        if "bolometer" in gt_codes and bool(present.get("bolometer", False)):
            bp_gt, bt_gt = t1.decode_bolometer_soft(gt_codes["bolometer"], _gt_w("bolometer"))
            bp_ro, bt_ro = t1.decode_bolometer_soft(pred_codes["bolometer"], zeros_w(pred_codes["bolometer"]))
            bp_pe, bt_pe = t1.decode_bolometer_soft(pers_codes["bolometer"], zeros_w(pers_codes["bolometer"]))
            out["bolometer"] = {
                "truth_power": bp_gt,
                "rollout_power": bp_ro,
                "persistence_power": bp_pe,
                "truth_total": bt_gt,
                "rollout_total": bt_ro,
                "persistence_total": bt_pe,
            }

        if "summary_extra" in gt_codes and bool(present.get("summary_extra", False)):
            out["summary_extra"] = {
                "truth": t1.decode_summary_extra_soft(gt_codes["summary_extra"], _gt_w("summary_extra")),
                "rollout": t1.decode_summary_extra_soft(
                    pred_codes["summary_extra"], zeros_w(pred_codes["summary_extra"])
                ),
                "persistence": t1.decode_summary_extra_soft(
                    pers_codes["summary_extra"], zeros_w(pers_codes["summary_extra"])
                ),
            }

        if "eq_profiles" in gt_codes and bool(present.get("eq_profiles", False)):
            out["eq_profiles"] = {
                "truth": t1.decode_eq_profiles_soft(gt_codes["eq_profiles"], _gt_w("eq_profiles")),
                "rollout": t1.decode_eq_profiles_soft(
                    pred_codes["eq_profiles"], zeros_w(pred_codes["eq_profiles"])
                ),
                "persistence": t1.decode_eq_profiles_soft(
                    pers_codes["eq_profiles"], zeros_w(pers_codes["eq_profiles"])
                ),
            }

        if "cxrs" in gt_codes and bool(present.get("cxrs", False)):
            ti_gt, vi_gt = t1.decode_cxrs_soft(gt_codes["cxrs"], _gt_w("cxrs"))
            ti_ro, vi_ro = t1.decode_cxrs_soft(pred_codes["cxrs"], zeros_w(pred_codes["cxrs"]))
            ti_pe, vi_pe = t1.decode_cxrs_soft(pers_codes["cxrs"], zeros_w(pers_codes["cxrs"]))
            out["cxrs"] = {
                "truth_ti": ti_gt,
                "rollout_ti": ti_ro,
                "persistence_ti": ti_pe,
                "truth_vi": vi_gt,
                "rollout_vi": vi_ro,
                "persistence_vi": vi_pe,
            }

        if "sxr_level_stats" in gt_codes and bool(present.get("sxr_level_stats", False)):
            is_fpp = str((getattr(bundle, "manifest", None) or {}).get("schema_version", "")) == "ignite_mast_v4_fpp_5ms"
            fpp_fc = getattr(bundle, "fpp_fixed_codecs", None)
            if is_fpp and fpp_fc is not None and "sxr_level_stats" in getattr(fpp_fc, "grids", {}):
                g_sls = fpp_fc.grids["sxr_level_stats"]
            else:
                g_sls = t1.grids["sxr_level_stats"]
            out["sxr_level_stats"] = {
                "truth": fc_v3.decode_soft_pair_values(g_sls, gt_codes["sxr_level_stats"], _gt_w("sxr_level_stats")),
                "rollout": fc_v3.decode_soft_pair_values(
                    g_sls, pred_codes["sxr_level_stats"], zeros_w(pred_codes["sxr_level_stats"])
                ),
                "persistence": fc_v3.decode_soft_pair_values(
                    g_sls, pers_codes["sxr_level_stats"], zeros_w(pers_codes["sxr_level_stats"])
                ),
            }

    return out


def calibrate_sxr_waveform_with_level_stats(
    raw_frames: np.ndarray,
    level_stats_2col: np.ndarray,
    healthy_idx: Sequence[int] | np.ndarray | None = None,
    *,
    std_eps: float = 1e-8,
    max_log1p_std: float = 12.0,
) -> np.ndarray:
    """Calibrate per-frame SXR waveform ``(F, C, L)`` using ``sxr_level_stats`` ``(F, 2)``.

    Matches the exact semantics of ``codecs_v4.compute_sxr_level_stats_frames``:
    ``col 0 = frame mean``, ``col 1 = log1p(frame std)`` across live channels, removing
    the v3 ``asinh`` FSQ Jensen amplitude overshoot while preserving high-frequency shape.
    """
    arr = np.asarray(raw_frames, dtype=np.float64)
    stats = np.asarray(level_stats_2col, dtype=np.float64)
    if arr.ndim != 3 or stats.ndim != 2 or stats.shape[1] < 2:
        return arr.astype(raw_frames.dtype, copy=True)

    out = arr.copy()
    n_f = min(arr.shape[0], stats.shape[0])
    if healthy_idx is not None and len(healthy_idx) > 0:
        h_idx = np.asarray(healthy_idx, dtype=np.int64)
    else:
        h_idx = np.arange(arr.shape[1], dtype=np.int64)

    for f in range(n_f):
        t_mean = float(stats[f, 0])
        t_log1p_std = float(stats[f, 1])
        if not (math.isfinite(t_mean) and math.isfinite(t_log1p_std)):
            continue
        t_std = float(np.expm1(np.clip(t_log1p_std, 0.0, float(max_log1p_std))))
        sub = arr[f, h_idx, :]
        fin = np.isfinite(sub)
        if not bool(fin.any()):
            continue
        vals = sub[fin]
        r_mean = float(vals.mean())
        r_std = float(vals.std())
        if r_std > float(std_eps):
            scale = t_std / r_std
            out[f] = (arr[f] - r_mean) * scale + t_mean
        else:
            out[f] = (arr[f] - r_mean) + t_mean
    return out.astype(raw_frames.dtype, copy=False)


def decode_v4_seed_to_physical(
    rollout_res: Mapping[str, Any],
    seed_idx: int,
    bundle: V4EvalBundle,
    *,
    load_camera: bool = True,
    calibrate_sxr_level: bool = True,
) -> dict[str, Any]:
    """Decode all 13 v3 modalities (exact v3 decoder) + all 6 v4 Tier-1 modalities for one seed.

    When ``calibrate_sxr_level=True`` and ``sxr_level_stats`` is available, rescales each
    5 ms frame of ``sxr_upper`` / ``sxr_lower`` to its predicted ``sxr_level_stats``
    ``(mean, expm1(log1p_std))`` envelope (preserving ``*_raw`` copies for raw-vs-calibrated
    scorecard reporting).
    """
    dec = eval_v3.decode_v3_seed_to_physical(
        rollout_res,
        seed_idx,
        bundle,  # type: ignore[arg-type]
        load_camera=load_camera,
    )
    dec["v4_tier1"] = _decode_v4_tier1_seed(rollout_res, seed_idx, bundle)
    dec["sxr_calibrated"] = False

    sls = dec["v4_tier1"].get("sxr_level_stats")
    fastts = dec.get("fastts")
    if isinstance(sls, Mapping) and isinstance(fastts, Mapping):
        for mod, col_off in (("sxr_upper", 0), ("sxr_lower", 2)):
            fe = fastts.get(mod)
            if not isinstance(fe, dict) or "truth" not in fe or "rollout" not in fe:
                continue
            fe["truth_raw"] = np.asarray(fe["truth"]).copy()
            fe["rollout_raw"] = np.asarray(fe["rollout"]).copy()
            if "persistence" in fe:
                fe["persistence_raw"] = np.asarray(fe["persistence"]).copy()
            if calibrate_sxr_level:
                h_idx = fe.get("healthy_idx")
                is_fpp_schema = (
                    str((getattr(bundle, "manifest", None) or {}).get("schema_version", ""))
                    == "ignite_mast_v4_fpp_5ms"
                )
                if is_fpp_schema:
                    from tokamak_foundation_model.ignite.mast.v4 import fpp_v4

                    # Decode FPP RMS-normalized SXR shape directly from codec (bypassing eval_v3's v1_stats sinh!)
                    codec_entry_fpp = bundle.fastts_codecs.get(mod)
                    codec_fpp = (
                        codec_entry_fpp[0]
                        if isinstance(codec_entry_fpp, tuple)
                        else codec_entry_fpp
                    )
                    if codec_fpp is not None and mod in rollout_res["gt_codes"]:
                        n_f_loc = int(rollout_res["n_frames"])
                        k0_loc = int(rollout_res["k0"])
                        gt_c = rollout_res["gt_codes"][mod][:n_f_loc]
                        pr_c = rollout_res["pred_codes_seeds"][seed_idx][mod][:n_f_loc]
                        pe_c = torch.cat([gt_c[:k0_loc], gt_c[k0_loc - 1 : k0_loc].expand(n_f_loc - k0_loc, -1)], dim=0)

                        def _dec_fpp_shape(c_f: Tensor) -> np.ndarray:
                            c_clamped = c_f.long().clamp(0, 999)
                            if hasattr(codec_fpp, "decode_codes"):
                                with torch.no_grad():
                                    return codec_fpp.decode_codes(c_clamped.to(bundle.device)).float().cpu().numpy()
                            with warnings.catch_warnings():
                                warnings.filterwarnings("ignore", message=r".*torch\.jit\.script.*is deprecated.*", category=FutureWarning)
                                from tokamak_foundation_model.ignite import eval_dynamics as ev
                            return ev.decode_flat_chunked(codec_fpp, c_clamped, bundle.device, chunk=24)

                        sh_gt = _dec_fpp_shape(gt_c)
                        sh_pr = _dec_fpp_shape(pr_c)
                        sh_pe = _dec_fpp_shape(pe_c)
                        fe["truth"] = fpp_v4.reconstruct_sxr_frames_from_rms(
                            sh_gt, sls["truth"][:, col_off : col_off + 2]
                        )
                        fe["rollout"] = fpp_v4.reconstruct_sxr_frames_from_rms(
                            sh_pr, sls["rollout"][:, col_off : col_off + 2]
                        )
                        if "persistence" in sls:
                            fe["persistence"] = fpp_v4.reconstruct_sxr_frames_from_rms(
                                sh_pe, sls["persistence"][:, col_off : col_off + 2]
                            )
                    else:
                        fe["truth"] = fpp_v4.reconstruct_sxr_frames_from_rms(
                            fe["truth_raw"], sls["truth"][:, col_off : col_off + 2]
                        )
                        fe["rollout"] = fpp_v4.reconstruct_sxr_frames_from_rms(
                            fe["rollout_raw"], sls["rollout"][:, col_off : col_off + 2]
                        )
                        if "persistence_raw" in fe and "persistence" in sls:
                            fe["persistence"] = fpp_v4.reconstruct_sxr_frames_from_rms(
                                fe["persistence_raw"], sls["persistence"][:, col_off : col_off + 2]
                            )
                else:
                    fe["truth"] = calibrate_sxr_waveform_with_level_stats(
                        fe["truth_raw"], sls["truth"][:, col_off : col_off + 2], h_idx
                    )
                    fe["rollout"] = calibrate_sxr_waveform_with_level_stats(
                        fe["rollout_raw"], sls["rollout"][:, col_off : col_off + 2], h_idx
                    )
                    if "persistence_raw" in fe and "persistence" in sls:
                        fe["persistence"] = calibrate_sxr_waveform_with_level_stats(
                            fe["persistence_raw"], sls["persistence"][:, col_off : col_off + 2], h_idx
                        )
                fe["calibrated"] = True
                dec["sxr_calibrated"] = True
            else:
                fe["calibrated"] = False
    return dec


# ---------------------------------------------------------------------------
# v4 Tier-1 Scoring + TerminationHeadV4 (<EOS> & TTD) Scoring
# ---------------------------------------------------------------------------


def _nrmse_arrays(pred: np.ndarray, truth: np.ndarray) -> float:
    p = np.asarray(pred, dtype=np.float64)
    t = np.asarray(truth, dtype=np.float64)
    fin = np.isfinite(p) & np.isfinite(t)
    if fin.sum() < 2:
        return float("nan")
    sd = float(np.std(t[fin]))
    if not math.isfinite(sd) or sd <= 1e-12:
        return float("nan")
    return float(math.sqrt(float(np.mean((p[fin] - t[fin]) ** 2))) / sd)


def _binary_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=np.float64).reshape(-1)
    ys = np.asarray(y_score, dtype=np.float64).reshape(-1)
    fin = np.isfinite(yt) & np.isfinite(ys)
    yt, ys = yt[fin], ys[fin]
    pos = yt > 0.5
    n_pos = int(pos.sum())
    n_neg = int(yt.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    # Exact rank-based Mann-Whitney U AUROC (average ranks for ties)
    order = np.argsort(ys, kind="mergesort")
    sorted_s = ys[order]
    sorted_p = pos[order]
    ranks = np.empty(ys.size, dtype=np.float64)
    i = 0
    while i < ys.size:
        j = i + 1
        while j < ys.size and sorted_s[j] == sorted_s[i]:
            j += 1
        avg_r = 0.5 * (i + j - 1) + 1.0
        ranks[i:j] = avg_r
        i = j
    rank_sum_pos = float(ranks[sorted_p].sum())
    return float((rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def score_v4_tier1_cohort(shot_records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Score all 6 new FAIR-MAST v4 Tier-1 modalities across rollout frames."""
    bolo_ro: list[float] = []
    bolo_pe: list[float] = []
    se_ro: dict[str, list[float]] = {}
    se_pe: dict[str, list[float]] = {}
    eq_ro: dict[str, list[float]] = {}
    eq_pe: dict[str, list[float]] = {}
    cx_ti_ro: list[float] = []
    cx_ti_pe: list[float] = []
    cx_vi_ro: list[float] = []
    cx_vi_pe: list[float] = []
    sls_ro: list[float] = []
    sls_pe: list[float] = []
    st_f1_ro: list[float] = []
    st_f1_pe: list[float] = []
    st_nrmse_ro: list[float] = []
    st_nrmse_pe: list[float] = []
    sxr_cal_stats: dict[str, dict[str, list[float]]] = {
        mod: {"raw_nrmse": [], "cal_nrmse": [], "raw_p99_ratio": [], "cal_p99_ratio": []}
        for mod in ("sxr_upper", "sxr_lower")
    }

    for rec in shot_records:
        dec_seeds = rec.get("decoded_seeds") or []
        if not dec_seeds:
            continue
        k0 = int(rec["k0"])
        n_f = int(rec["n_frames"])
        lm = np.asarray(rec.get("live_mask", np.ones(n_f, dtype=bool)), dtype=bool)[:n_f]
        pred_idx = np.flatnonzero(lm[k0:n_f]) + k0
        if pred_idx.size < 1:
            continue
        t1_0 = dec_seeds[0].get("v4_tier1") or {}

        # bolometer total power
        if "bolometer" in t1_0:
            bt_gt = t1_0["bolometer"]["truth_total"][pred_idx]
            bt_ro = np.mean([d["v4_tier1"]["bolometer"]["rollout_total"][pred_idx] for d in dec_seeds], axis=0)
            bt_pe = t1_0["bolometer"]["persistence_total"][pred_idx]
            v_r, v_p = _nrmse_arrays(bt_ro, bt_gt), _nrmse_arrays(bt_pe, bt_gt)
            if math.isfinite(v_r):
                bolo_ro.append(v_r)
            if math.isfinite(v_p):
                bolo_pe.append(v_p)

        # summary_extra
        if "summary_extra" in t1_0:
            for name, gt_a in t1_0["summary_extra"]["truth"].items():
                ro_a = np.mean([d["v4_tier1"]["summary_extra"]["rollout"][name][pred_idx] for d in dec_seeds], axis=0)
                pe_a = t1_0["summary_extra"]["persistence"][name][pred_idx]
                v_r, v_p = _nrmse_arrays(ro_a, gt_a[pred_idx]), _nrmse_arrays(pe_a, gt_a[pred_idx])
                if math.isfinite(v_r):
                    se_ro.setdefault(name, []).append(v_r)
                if math.isfinite(v_p):
                    se_pe.setdefault(name, []).append(v_p)

        # eq_profiles
        if "eq_profiles" in t1_0:
            for var, gt_a in t1_0["eq_profiles"]["truth"].items():
                ro_a = np.mean([d["v4_tier1"]["eq_profiles"]["rollout"][var][pred_idx] for d in dec_seeds], axis=0)
                pe_a = t1_0["eq_profiles"]["persistence"][var][pred_idx]
                v_r, v_p = _nrmse_arrays(ro_a, gt_a[pred_idx]), _nrmse_arrays(pe_a, gt_a[pred_idx])
                if math.isfinite(v_r):
                    eq_ro.setdefault(var, []).append(v_r)
                if math.isfinite(v_p):
                    eq_pe.setdefault(var, []).append(v_p)

        # cxrs (t_i, v_i)
        if "cxrs" in t1_0:
            ti_gt = t1_0["cxrs"]["truth_ti"][pred_idx]
            ti_ro = np.mean([d["v4_tier1"]["cxrs"]["rollout_ti"][pred_idx] for d in dec_seeds], axis=0)
            ti_pe = t1_0["cxrs"]["persistence_ti"][pred_idx]
            vi_gt = t1_0["cxrs"]["truth_vi"][pred_idx]
            vi_ro = np.mean([d["v4_tier1"]["cxrs"]["rollout_vi"][pred_idx] for d in dec_seeds], axis=0)
            vi_pe = t1_0["cxrs"]["persistence_vi"][pred_idx]
            for acc, arr_p, arr_t in (
                (cx_ti_ro, ti_ro, ti_gt),
                (cx_ti_pe, ti_pe, ti_gt),
                (cx_vi_ro, vi_ro, vi_gt),
                (cx_vi_pe, vi_pe, vi_gt),
            ):
                v = _nrmse_arrays(arr_p, arr_t)
                if math.isfinite(v):
                    acc.append(v)

        # sxr_level_stats + raw vs calibrated SXR waveform p99_ratio / NRMSE
        if "sxr_level_stats" in t1_0:
            s_gt = t1_0["sxr_level_stats"]["truth"][pred_idx]
            s_ro = np.mean([d["v4_tier1"]["sxr_level_stats"]["rollout"][pred_idx] for d in dec_seeds], axis=0)
            s_pe = t1_0["sxr_level_stats"]["persistence"][pred_idx]
            v_r, v_p = _nrmse_arrays(s_ro, s_gt), _nrmse_arrays(s_pe, s_gt)
            if math.isfinite(v_r):
                sls_ro.append(v_r)
            if math.isfinite(v_p):
                sls_pe.append(v_p)

        fastts_0 = dec_seeds[0].get("fastts") or {}
        for mod in ("sxr_upper", "sxr_lower"):
            fe = fastts_0.get(mod)
            if not isinstance(fe, Mapping) or "truth" not in fe or "rollout" not in fe:
                continue
            h_idx = np.asarray(fe.get("healthy_idx", np.arange(fe["truth"].shape[1])), dtype=np.int64)
            gt_cal = np.asarray(fe["truth"], dtype=np.float64)[pred_idx][:, h_idx, :]
            ro_cal = np.asarray(fe["rollout"], dtype=np.float64)[pred_idx][:, h_idx, :]
            gt_raw = np.asarray(fe.get("truth_raw", fe["truth"]), dtype=np.float64)[pred_idx][:, h_idx, :]
            ro_raw = np.asarray(fe.get("rollout_raw", fe["rollout"]), dtype=np.float64)[pred_idx][:, h_idx, :]
            nr_raw = _nrmse_arrays(ro_raw, gt_raw)
            nr_cal = _nrmse_arrays(ro_cal, gt_cal)
            if math.isfinite(nr_raw):
                sxr_cal_stats[mod]["raw_nrmse"].append(nr_raw)
            if math.isfinite(nr_cal):
                sxr_cal_stats[mod]["cal_nrmse"].append(nr_cal)
            fin_gt_raw = gt_raw[np.isfinite(gt_raw)]
            fin_ro_raw = ro_raw[np.isfinite(ro_raw)]
            if fin_gt_raw.size > 8 and fin_ro_raw.size > 8:
                p99_gt = float(np.percentile(np.abs(fin_gt_raw), 99.0))
                p99_ro = float(np.percentile(np.abs(fin_ro_raw), 99.0))
                if p99_gt > 1e-8:
                    sxr_cal_stats[mod]["raw_p99_ratio"].append(p99_ro / p99_gt)
            fin_gt_cal = gt_cal[np.isfinite(gt_cal)]
            fin_ro_cal = ro_cal[np.isfinite(ro_cal)]
            if fin_gt_cal.size > 8 and fin_ro_cal.size > 8:
                p99_gt = float(np.percentile(np.abs(fin_gt_cal), 99.0))
                p99_ro = float(np.percentile(np.abs(fin_ro_cal), 99.0))
                if p99_gt > 1e-8:
                    sxr_cal_stats[mod]["cal_p99_ratio"].append(p99_ro / p99_gt)

        # sxr_tangential (50 kHz FastTS impulse + NRMSE on seed 0)
        if "sxr_tangential" in t1_0:
            st0 = t1_0["sxr_tangential"]
            h_idx = np.asarray(st0["healthy_idx"], dtype=np.int64)
            gt_cat = np.transpose(st0["truth"][pred_idx][:, h_idx, :], (1, 0, 2)).reshape(h_idx.size, -1)
            ro_cat = np.transpose(st0["rollout"][pred_idx][:, h_idx, :], (1, 0, 2)).reshape(h_idx.size, -1)
            pe_cat = np.transpose(st0["persistence"][pred_idx][:, h_idx, :], (1, 0, 2)).reshape(h_idx.size, -1)
            gt_cat = np.nan_to_num(gt_cat, nan=0.0)
            ro_cat = np.nan_to_num(ro_cat, nan=0.0)
            pe_cat = np.nan_to_num(pe_cat, nan=0.0)
            imp_r = impulse_metrics.evaluate_impulse_suite(ro_cat, gt_cat, fs=impulse_metrics.MAST_FASTTS_FS)
            imp_p = impulse_metrics.evaluate_impulse_suite(pe_cat, gt_cat, fs=impulse_metrics.MAST_FASTTS_FS)
            if math.isfinite(float(imp_r.get("burst_timing_f1", float("nan")))):
                st_f1_ro.append(float(imp_r["burst_timing_f1"]))
            if math.isfinite(float(imp_p.get("burst_timing_f1", float("nan")))):
                st_f1_pe.append(float(imp_p["burst_timing_f1"]))
            nr_r, nr_p = _nrmse_arrays(ro_cat, gt_cat), _nrmse_arrays(pe_cat, gt_cat)
            if math.isfinite(nr_r):
                st_nrmse_ro.append(nr_r)
            if math.isfinite(nr_p):
                st_nrmse_pe.append(nr_p)

    def _mean(xs: Sequence[float]) -> float:
        return float(np.mean(xs)) if xs else float("nan")

    return spectral_metrics.sanitize_json(
        {
            "bolometer": {
                "n_shots": len(bolo_ro),
                "total_nrmse_rollout": _mean(bolo_ro),
                "total_nrmse_persistence": _mean(bolo_pe),
            },
            "summary_extra": {
                "n_signals": len(se_ro),
                "median_nrmse_rollout": float(np.median([_mean(v) for v in se_ro.values()])) if se_ro else float("nan"),
                "median_nrmse_persistence": float(np.median([_mean(v) for v in se_pe.values()])) if se_pe else float("nan"),
                "per_signal_rollout": {k: _mean(v) for k, v in sorted(se_ro.items())},
                "per_signal_persistence": {k: _mean(v) for k, v in sorted(se_pe.items())},
            },
            "eq_profiles": {
                "n_profiles": len(eq_ro),
                "mean_nrmse_rollout": _mean([_mean(v) for v in eq_ro.values()]),
                "mean_nrmse_persistence": _mean([_mean(v) for v in eq_pe.values()]),
                "per_profile_rollout": {k: _mean(v) for k, v in sorted(eq_ro.items())},
            },
            "cxrs": {
                "n_shots": len(cx_ti_ro),
                "ti_nrmse_rollout": _mean(cx_ti_ro),
                "ti_nrmse_persistence": _mean(cx_ti_pe),
                "vi_nrmse_rollout": _mean(cx_vi_ro),
                "vi_nrmse_persistence": _mean(cx_vi_pe),
            },
            "sxr_level_stats": {
                "n_shots": len(sls_ro),
                "nrmse_rollout": _mean(sls_ro),
                "nrmse_persistence": _mean(sls_pe),
            },
            "sxr_level_calibration": {
                mod: {
                    "n_shots": len(vals["cal_nrmse"]),
                    "raw_nrmse": _mean(vals["raw_nrmse"]),
                    "calibrated_nrmse": _mean(vals["cal_nrmse"]),
                    "raw_p99_ratio": _mean(vals["raw_p99_ratio"]),
                    "calibrated_p99_ratio": _mean(vals["cal_p99_ratio"]),
                }
                for mod, vals in sxr_cal_stats.items()
            },
            "sxr_tangential": {
                "n_shots": len(st_nrmse_ro),
                "burst_timing_f1_rollout": _mean(st_f1_ro),
                "burst_timing_f1_persistence": _mean(st_f1_pe),
                "nrmse_rollout": _mean(st_nrmse_ro),
                "nrmse_persistence": _mean(st_nrmse_pe),
            },
        }
    )


def score_termination_cohort_v4(
    shot_records: Sequence[Mapping[str, Any]],
    *,
    tau_eos: float = 0.50,
    hysteresis_frames: int = 2,
) -> dict[str, Any]:
    """Score ``TerminationHeadV4`` (7-class phase, competing-risk ``<EOS>`` hazard, 25/50/100 ms TTD)."""
    phase_correct: list[float] = []
    haz_correct: list[float] = []
    eos_y_true: list[np.ndarray] = []
    eos_y_prob: list[np.ndarray] = []
    ttd_y_true: list[list[np.ndarray]] = [[], [], []]
    ttd_y_prob: list[list[np.ndarray]] = [[], [], []]
    abs_dt_eos_ms: list[float] = []
    premature_flags: list[float] = []
    per_shot_term: list[dict[str, Any]] = []

    for rec in shot_records:
        pt = rec.get("pred_termination")
        gt = rec.get("gt_termination")
        if not isinstance(pt, Mapping) or not isinstance(gt, Mapping):
            continue
        k0 = int(rec["k0"])
        n_f = int(rec["n_frames"])
        dt_ms = float(rec.get("dt_s", timebase_v4.DT_FRAME_S)) * 1e3
        t0_ms = float(rec.get("t0_s", 0.0)) * 1e3
        lm = np.asarray(rec.get("live_mask", np.ones(n_f, dtype=bool)), dtype=bool)[:n_f]
        pred_idx = np.flatnonzero(lm[k0:n_f]) + k0
        if pred_idx.size == 0:
            continue

        # Average probabilities across K seeds for calibrated ensemble survival trace
        ph_p = torch.softmax(pt["phase_logits"].float(), dim=-1).mean(dim=0).numpy()[:n_f]  # (F, 7)
        hz_p_all = torch.softmax(pt["hazard_logits"].float(), dim=-1)  # (K, F, 3)
        hz_p = hz_p_all.mean(dim=0).numpy()[:n_f]  # (F, 3)
        ttd_p = torch.sigmoid(pt["ttd_logits"].float()).mean(dim=0).numpy()[:n_f]  # (F, 3)

        gt_ph = gt.get("phase_id")
        if gt_ph is not None:
            g_p = np.asarray(gt_ph, dtype=np.int64)[pred_idx]
            ok = (g_p >= 0) & (g_p < len(PHASE_NAMES_V4))
            if ok.any():
                phase_correct.append(float(np.mean(ph_p[pred_idx][ok].argmax(axis=-1) == g_p[ok])))

        gt_hz = gt.get("hazard_target")
        gt_hm = gt.get("hazard_mask")
        if gt_hz is not None:
            g_h = np.asarray(gt_hz, dtype=np.int64)[pred_idx]
            hm = np.asarray(gt_hm, dtype=bool)[pred_idx] if gt_hm is not None else np.ones_like(g_h, dtype=bool)
            ok = hm & (g_h >= 0) & (g_h < len(HAZARD_NAMES_V4))
            if ok.any():
                haz_correct.append(float(np.mean(hz_p[pred_idx][ok].argmax(axis=-1) == g_h[ok])))
                eos_y_true.append((g_h[ok] > 0).astype(np.float64))
                eos_y_prob.append((1.0 - hz_p[pred_idx][ok, 0]).astype(np.float64))

        gt_ttd = gt.get("ttd_targets")
        if gt_ttd is not None:
            g_t = np.asarray(gt_ttd, dtype=np.float64)[pred_idx]  # (L, 3)
            for h_i in range(min(3, g_t.shape[1])):
                ok = np.isfinite(g_t[:, h_i]) & (g_t[:, h_i] >= 0.0) & (g_t[:, h_i] <= 1.0)
                if ok.any():
                    ttd_y_true[h_i].append(g_t[ok, h_i])
                    ttd_y_prob[h_i].append(ttd_p[pred_idx][ok, h_i])

        # Autonomous stopping time using TerminationHeadV4.should_stop_eos over rollout frames
        stop_frame: int | None = None
        hz_mean_t = torch.from_numpy(hz_p[None, :, :])  # (1, F, 3)
        for fi in range(k0, n_f):
            st = dynamics_v4.TerminationHeadV4.should_stop_eos(
                hz_mean_t[:, k0 : fi + 1, :],
                tau_eos=tau_eos,
                hysteresis_frames=hysteresis_frames,
            )
            if bool(st[0]):
                stop_frame = fi
                break

        term_meta = gt.get("termination") or {}
        t_eos_true_s = term_meta.get("t_eos_s")
        t_eos_true_ms = float(t_eos_true_s) * 1e3 if t_eos_true_s is not None else float("nan")
        pred_stop_ms = (t0_ms + (stop_frame + 0.5) * dt_ms) if stop_frame is not None else float("nan")
        win_end_ms = t0_ms + n_f * dt_ms
        if math.isfinite(t_eos_true_ms) and t_eos_true_ms <= win_end_ms + dt_ms:
            if stop_frame is not None:
                dt_err = pred_stop_ms - t_eos_true_ms
                abs_dt_eos_ms.append(abs(dt_err))
                premature_flags.append(1.0 if dt_err < -30.0 else 0.0)
        elif stop_frame is not None:
            # Shot did NOT end in this rollout window, yet model triggered EOS
            premature_flags.append(1.0)
        else:
            premature_flags.append(0.0)

        per_shot_term.append(
            {
                "shot": int(rec["shot"]),
                "regime": str(term_meta.get("regime", "unknown")),
                "t_eos_true_ms": t_eos_true_ms,
                "t_eos_pred_ms": pred_stop_ms,
                "max_p_disrupt": float(np.max(hz_p[k0:n_f, 2])),
                "max_p_normal_term": float(np.max(hz_p[k0:n_f, 1])),
                "max_p_ttd_50ms": float(np.max(ttd_p[k0:n_f, 1])),
            }
        )

    ttd_summary: dict[str, dict[str, float]] = {}
    for h_i, h_ms in enumerate(TTD_HORIZONS_MS_V4):
        if ttd_y_true[h_i]:
            yt = np.concatenate(ttd_y_true[h_i])
            yp = np.concatenate(ttd_y_prob[h_i])
            ttd_summary[f"{h_ms}ms"] = {
                "n_frames": int(yt.size),
                "pos_rate": float(np.mean(yt > 0.5)),
                "brier": float(np.mean((yp - yt) ** 2)),
                "auroc": _binary_auroc(yt, yp),
            }
        else:
            ttd_summary[f"{h_ms}ms"] = {"n_frames": 0, "pos_rate": float("nan"), "brier": float("nan"), "auroc": float("nan")}

    eos_brier = float("nan")
    eos_auroc = float("nan")
    if eos_y_true:
        ey_t = np.concatenate(eos_y_true)
        ey_p = np.concatenate(eos_y_prob)
        eos_brier = float(np.mean((ey_p - ey_t) ** 2))
        eos_auroc = _binary_auroc(ey_t, ey_p)

    return spectral_metrics.sanitize_json(
        {
            "n_shots": len(per_shot_term),
            "phase_acc": float(np.mean(phase_correct)) if phase_correct else float("nan"),
            "hazard_acc": float(np.mean(haz_correct)) if haz_correct else float("nan"),
            "eos_brier": eos_brier,
            "eos_auroc": eos_auroc,
            "ttd": ttd_summary,
            "autonomous_stop": {
                "tau_eos": float(tau_eos),
                "hysteresis_frames": int(hysteresis_frames),
                "n_eos_in_window": len(abs_dt_eos_ms),
                "abs_dt_eos_ms_mae": float(np.mean(abs_dt_eos_ms)) if abs_dt_eos_ms else float("nan"),
                "premature_stop_rate": float(np.mean(premature_flags)) if premature_flags else float("nan"),
            },
            "per_shot": per_shot_term,
        }
    )


# ---------------------------------------------------------------------------
# Hero Publication Plots (rollout_2d, rollout_camera, rollout_1d, dashboard)
# ---------------------------------------------------------------------------


def _plot_v4_dashboard(
    scorecard: dict[str, Any], out_dir: Path, stem: str = "v4_rollout_dashboard"
) -> tuple[Path, Path]:
    """Render a 4-panel v4 summary dashboard (Mirnov lead, Horizon bins, Slow/Tier-1, Camera+<EOS>)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    oi = mse_critique_metrics.OKABE_ITO
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.4))
    fig.subplots_adjust(hspace=0.36, wspace=0.28)

    # Panel A: Mirnov OMV VRMSE & Spread-Skill vs Lead Time (ms)
    ax = axes[0, 0]
    omv_r = scorecard.get("mirnov", {}).get("omv", {}).get("rollout", {})
    vrmse_l = omv_r.get("vrmse_vs_lead") or []
    ssr_l = omv_r.get("spread_skill_vs_lead") or []
    dt_ms = float(scorecard.get("dt_frame_s", timebase_v4.DT_FRAME_S)) * 1e3
    if vrmse_l:
        t_ms = (np.arange(len(vrmse_l)) + 0.5) * dt_ms
        ax.plot(t_ms, vrmse_l, lw=2.0, color=oi["blue"], label="OMV VRMSE")
        if ssr_l and len(ssr_l) == len(vrmse_l) and any(
            x is not None and math.isfinite(float(x)) and float(x) > 0 for x in ssr_l
        ):
            ax.plot(t_ms, ssr_l, lw=1.8, ls="--", color=oi["bluish_green"], label="Spread-Skill (ideal=1)")
            ax.axhline(1.0, ls=":", lw=1.0, color=oi["grey"])
        ax.legend(fontsize=8.5)
    else:
        ax.text(0.5, 0.5, "No Mirnov OMV frames", transform=ax.transAxes, ha="center", va="center")
    ax.set_xlabel("Lead Time (ms)")
    ax.set_ylabel("VRMSE / Spread-Skill")
    ax.set_title("A. Mirnov OMV Lead-Time Dynamics (No Truncation)", fontweight="bold")
    ax.grid(alpha=0.3)

    # Panel B: Horizon-Binned Slow NRMSE & Mirnov Sharpness
    ax = axes[0, 1]
    bins = [f"{lo}-{hi}ms" for lo, hi in eval_v3.HORIZON_BINS_MS]
    sl_bins = scorecard.get("slow", {}).get("horizon_bins", {})
    omv_bins = omv_r.get("horizon_bins", {})
    x = np.arange(len(bins), dtype=np.float64)
    w = 0.34
    sl_vals = [float((sl_bins.get(b) or {}).get("median_nrmse") or np.nan) for b in bins]
    sh_vals = [float((omv_bins.get(b) or {}).get("sharpness_2d_ratio") or np.nan) for b in bins]
    ax.bar(x - w / 2, np.nan_to_num(sl_vals, nan=0.0), width=w, color=oi["vermillion"], label="Slow Median NRMSE")
    ax.bar(x + w / 2, np.nan_to_num(sh_vals, nan=0.0), width=w, color=oi["blue"], label="OMV 2D Sharpness")
    ax.set_xticks(x)
    ax.set_xticklabels(bins)
    ax.set_title("B. Horizon-Binned Slow NRMSE & OMV Sharpness", fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8.5)

    # Panel C: Slow + v4 Tier-1 NRMSE (Rollout vs Persistence)
    ax = axes[1, 0]
    sl = scorecard.get("slow", {})
    t1 = scorecard.get("v4_tier1", {})
    cats = ["v3 Slow", "SumExtra", "Bolo Prad", "EqProf", "CXRS Ti"]
    r_vals = [
        float(sl.get("median_nrmse") or np.nan),
        float((t1.get("summary_extra") or {}).get("median_nrmse_rollout") or np.nan),
        float((t1.get("bolometer") or {}).get("total_nrmse_rollout") or np.nan),
        float((t1.get("eq_profiles") or {}).get("mean_nrmse_rollout") or np.nan),
        float((t1.get("cxrs") or {}).get("ti_nrmse_rollout") or np.nan),
    ]
    p_vals = [
        float(sl.get("persistence_median_nrmse") or np.nan),
        float((t1.get("summary_extra") or {}).get("median_nrmse_persistence") or np.nan),
        float((t1.get("bolometer") or {}).get("total_nrmse_persistence") or np.nan),
        float((t1.get("eq_profiles") or {}).get("mean_nrmse_persistence") or np.nan),
        float((t1.get("cxrs") or {}).get("ti_nrmse_persistence") or np.nan),
    ]
    xc = np.arange(len(cats), dtype=np.float64)
    ax.bar(xc - 0.18, np.nan_to_num(r_vals, nan=0.0), width=0.34, color=oi["blue"], label="v4 Rollout")
    ax.bar(xc + 0.18, np.nan_to_num(p_vals, nan=0.0), width=0.34, color=oi["grey"], label="Persistence")
    ax.set_xticks(xc)
    ax.set_xticklabels(cats, fontsize=8.5)
    ax.set_ylabel("Median / Mean NRMSE (lower better)")
    ax.set_title("C. Slow & v4 Tier-1 Diagnostics (Rollout vs Persistence)", fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8.5)

    # Panel D: Camera + TerminationHeadV4 (<EOS>) Metrics
    ax = axes[1, 1]
    cam = scorecard.get("camera")
    term = scorecard.get("termination") or {}
    d_labels: list[str] = []
    d_vals: list[float] = []
    d_cols: list[str] = []
    if isinstance(cam, dict) and isinstance(cam.get("rollout"), dict):
        cr = cam["rollout"]
        d_labels.extend(["STREAM-T", "HF Sharp", "SSIM", "CamScore"])
        d_vals.extend(
            [
                float(cr.get("stream_t_score") or 0.0),
                float(cr.get("hf_sharpness_ratio") or 0.0),
                float(cr.get("ssim") or 0.0),
                float(cr.get("camera_score") or 0.0),
            ]
        )
        d_cols.extend([oi["blue"], oi["vermillion"], oi["orange"], oi["bluish_green"]])
    if isinstance(term, dict) and term.get("n_shots", 0) > 0:
        d_labels.extend(["PhaseAcc", "HazAcc"])
        d_vals.extend([float(term.get("phase_acc") or 0.0), float(term.get("hazard_acc") or 0.0)])
        d_cols.extend([oi["sky_blue"], oi["reddish_purple"]])
    if d_labels:
        ax.bar(d_labels, np.nan_to_num(d_vals, nan=0.0), color=d_cols, width=0.55)
        ax.axhline(1.0, ls="--", lw=1.0, color=oi["black"], alpha=0.6)
        ax.tick_params(axis="x", labelsize=8.0)
        ttd50 = (term.get("ttd") or {}).get("50ms") or {}
        if ttd50.get("brier") is not None and math.isfinite(float(ttd50["brier"])):
            ax.set_xlabel(
                f"TTD-50ms Brier={float(ttd50['brier']):.3f} | "
                f"Premature EOS={100.0 * float((term.get('autonomous_stop') or {}).get('premature_stop_rate') or 0.0):.1f}%"
            )
    else:
        ax.text(0.5, 0.5, "Camera & <EOS> unavailable", transform=ax.transAxes, ha="center", va="center")
    ax.set_title("D. Camera Video Realism & <EOS> Termination", fontweight="bold")
    ax.grid(axis="y", alpha=0.3)

    s_phys = scorecard.get("physical_score")
    s_str = f"{float(s_phys):.4f}" if s_phys is not None and math.isfinite(float(s_phys)) else "n/a"
    n_p = scorecard.get("n_params_m")
    p_str = f" ({float(n_p):.1f}M)" if n_p is not None else ""
    fig.suptitle(
        f"IGNITE FAIR-MAST v4{p_str} Rollout Scorecard — Step {scorecard.get('step')} | S_phys = {s_str}",
        fontsize=12.5,
        fontweight="bold",
    )
    return mse_critique_metrics._save_figure_png_pdf(fig, out_dir, stem)


def _resolve_eos_plot_bounds(rec: Mapping[str, Any]) -> tuple[float, float, int, float]:
    """Return ``(t_eos_true_ms, t_eos_pred_ms, eos_stop_f0, t_plot_end_ms)`` for EOS-aware plotting."""
    k0 = int(rec["k0"])
    n_f = int(rec["n_frames"])
    t0_ms = float(rec.get("t0_s", 0.0)) * 1e3
    dt_ms = float(rec.get("dt_s", timebase_v4.DT_FRAME_S)) * 1e3
    t_end_ms = t0_ms + n_f * dt_ms

    term_meta = (rec.get("gt_termination") or {}).get("termination") or {}
    t_eos_true_s = term_meta.get("t_eos_s")
    t_eos_true_ms = float(t_eos_true_s) * 1e3 if t_eos_true_s is not None else float("nan")

    stop_on_eos = bool(rec.get("stop_on_eos", False))
    eos_frames = rec.get("eos_stop_frames") or []
    eos_stop_f0 = int(eos_frames[0]) if (stop_on_eos and len(eos_frames) > 0) else -1
    t_eos_pred_ms = (t0_ms + eos_stop_f0 * dt_ms) if eos_stop_f0 >= 0 else float("nan")

    t_plot_end_ms = t_end_ms
    if stop_on_eos and math.isfinite(t_eos_pred_ms):
        req_h = int(rec.get("requested_horizon", n_f - k0))
        req_end_ms = t0_ms + (k0 + req_h) * dt_ms
        # Ensure at least ~150 ms of visibly shaded HALTED (<EOS>) region when EOS fires
        t_plot_end_ms = max(t_end_ms, min(max(req_end_ms, t_eos_pred_ms + 150.0), t_eos_pred_ms + 220.0))
    return t_eos_true_ms, t_eos_pred_ms, eos_stop_f0, t_plot_end_ms


def _plot_v4_shot_1d(
    rec: dict[str, Any],
    bundle: V4EvalBundle,
    out_path: Path,
) -> Path:
    """Render 13-panel 1D physical trajectory plot including v4 Tier-1 (SXR-tang, Prad, Ti CXRS) & <EOS> hazard."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    oi = mse_critique_metrics.OKABE_ITO
    shot = int(rec["shot"])
    k0 = int(rec["k0"])
    n_f = int(rec["n_frames"])
    t0_ms = float(rec.get("t0_s", 0.0)) * 1e3
    dt_f = float(rec.get("dt_s", timebase_v4.DT_FRAME_S))
    dt_ms = dt_f * 1e3
    t_seed_ms = t0_ms + k0 * dt_ms
    t_end_ms = t0_ms + n_f * dt_ms
    t_frames_ms = t0_ms + (np.arange(n_f, dtype=np.float64) + 0.5) * dt_ms

    dec_seeds = rec["decoded_seeds"]
    dec0 = dec_seeds[0]
    sl_t = dec0.get("slow", {}).get("truth", {})
    sl_r = dec0.get("slow", {}).get("rollout", {})
    sl_p = dec0.get("slow", {}).get("persistence", {})
    t1_0 = dec0.get("v4_tier1") or {}

    gt_term = rec.get("gt_termination") or {}
    term_meta = gt_term.get("termination") or {}
    regime = str(term_meta.get("regime", ""))
    t_eos_true_ms, t_eos_pred_ms, eos_stop_f0, t_plot_end_ms = _resolve_eos_plot_bounds(rec)
    halted_vis = math.isfinite(t_eos_pred_ms) and t0_ms <= t_eos_pred_ms <= t_plot_end_ms

    def _mask_post_eos(ts_arr: np.ndarray, vals: np.ndarray) -> np.ndarray:
        if not halted_vis:
            return vals
        out_v = np.asarray(vals, dtype=np.float64).copy()
        out_v[ts_arr > t_eos_pred_ms] = np.nan
        return out_v

    sxr_cal_tag = ", cal" if bool(dec0.get("sxr_calibrated", False)) else ""

    # Build dynamic panel list (includes v4 SXR tangential, Prad/Wmhd, CXRS Ti or P_ohm, and <EOS> hazard!)
    has_cxrs_ti = (
        "cxrs" in t1_0
        and np.isfinite(np.asarray(t1_0["cxrs"]["truth_ti"], dtype=np.float64)).any()
    )
    panels: list[tuple[str, tuple[Any, ...]]] = [
        (r"$I_p$ (kA)", ("slow", "summary-ip", 1e-3, 0)),
        (r"$\bar{n}_e L$ ($10^{19}\,\mathrm{m}^{-2}$)", ("slow", "interferometer-n_e_line", 1e-19, 0)),
        (r"$D_\alpha$ (V)", ("fastts", "dalpha")),
        (r"$\beta_p$", ("slow", "equilibrium-beta_pol", 1.0, 0)),
        (r"$q_{95}$", ("slow", "equilibrium-q95", 1.0, 0)),
        (r"$T_e$ core (keV)", ("slow", "thomson_scattering-t_e", 1e-3, 60)),
        (f"SXR Upper (V{sxr_cal_tag})", ("fastts", "sxr_upper")),
        (f"SXR Lower (V{sxr_cal_tag})", ("fastts", "sxr_lower")),
        ("SXR Tang. (V, v4)", ("sxr_tangential",)),
        (r"$P_{\mathrm{rad}}$ (MW, v4 Bolo)", ("bolometer_or_prad",)),
        (r"$T_i$ core (keV, v4 CXRS)" if has_cxrs_ti else r"$W_{\mathrm{MHD}}$ (kJ, v4)", ("cxrs_ti" if has_cxrs_ti else "wmhd",)),
        ("<EOS> / Hazard (v4)", ("termination",)),
        (r"$P_{\mathrm{NBI}}$ (MW, ctx)", ("nbi",)),
    ]

    fig, axes = plt.subplots(len(panels), 1, figsize=(11.8, 1.32 * len(panels) + 1.1), sharex=True)
    for idx, (ax, (ylabel, spec)) in enumerate(zip(axes, panels)):
        ax.axvspan(t0_ms, t_seed_ms, color="#DCE9F5", alpha=0.65, zorder=0)
        ax.axvline(t_seed_ms, color="0.35", ls="--", lw=1.0, zorder=4)
        if math.isfinite(t_eos_true_ms) and t0_ms <= t_eos_true_ms <= t_plot_end_ms:
            ax.axvline(
                t_eos_true_ms,
                color=oi["reddish_purple"],
                ls="--",
                lw=1.3,
                alpha=0.90,
                zorder=5,
                label="True <EOS>" if idx == 0 else None,
            )
        if halted_vis:
            ax.axvline(
                t_eos_pred_ms,
                color=oi["bluish_green"],
                ls="--",
                lw=1.4,
                alpha=0.95,
                zorder=5,
                label="Pred <EOS>" if idx == 0 else None,
            )
            ax.axvspan(
                t_eos_pred_ms,
                t_plot_end_ms,
                facecolor="#CBD5E1",
                edgecolor="#64748B",
                hatch="///",
                alpha=0.35,
                lw=0.0,
                zorder=2,
            )
            if idx in (0, 11):
                ax.text(
                    0.5 * (t_eos_pred_ms + t_plot_end_ms),
                    0.50,
                    "HALTED (<EOS>)",
                    transform=ax.get_xaxis_transform(),
                    ha="center",
                    va="center",
                    fontsize=8.2,
                    fontweight="bold",
                    color="#1E293B",
                    bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "#64748B", "alpha": 0.9},
                    zorder=6,
                )
        ax.set_xlim(t0_ms, t_plot_end_ms)
        ax.grid(alpha=0.25, lw=0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_ylabel(ylabel, fontsize=8.3)

        kind = spec[0]
        if kind == "slow":
            _, sig, scale, ch = spec
            if sig in sl_t and sig in sl_r:
                gt = np.asarray(sl_t[sig], dtype=np.float64) * scale
                ro = np.asarray(sl_r[sig], dtype=np.float64) * scale
                pe = np.asarray(sl_p.get(sig, sl_t[sig]), dtype=np.float64) * scale
                if gt.ndim >= 2:
                    c_use = ch if ch < gt.shape[0] else 0
                    gt, ro, pe = gt[c_use], ro[c_use], pe[c_use]
                if np.isfinite(gt).any():
                    ts = np.linspace(t0_ms, t_end_ms, gt.shape[-1], endpoint=False)
                    if len(dec_seeds) >= 2:
                        all_r = []
                        for ds in dec_seeds:
                            a_k = np.asarray(ds["slow"]["rollout"][sig], dtype=np.float64) * scale
                            if a_k.ndim >= 2:
                                a_k = a_k[ch if ch < a_k.shape[0] else 0]
                            all_r.append(_mask_post_eos(ts, a_k))
                        stk = np.stack(all_r, axis=0)
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore", RuntimeWarning)
                            lo_q, hi_q = np.nanpercentile(stk, [25.0, 75.0], axis=0)
                        ax.fill_between(ts, lo_q, hi_q, color=oi["vermillion"], alpha=0.18, zorder=1)
                    ax.plot(ts, gt, color=oi["black"], lw=1.3, label="Truth")
                    ax.plot(ts, pe, color=oi["grey"], lw=0.9, ls=":", alpha=0.8, label="Persistence")
                    ax.plot(ts, _mask_post_eos(ts, ro), color=oi["vermillion"], lw=1.1, alpha=0.9, label="v4 Rollout")
                else:
                    ax.text(0.5, 0.5, "not recorded", transform=ax.transAxes, ha="center", va="center", color="0.5", fontsize=8)
            else:
                ax.text(0.5, 0.5, "not recorded", transform=ax.transAxes, ha="center", va="center", color="0.5", fontsize=8)
        elif kind == "fastts":
            _, mod = spec
            fe = dec0.get("fastts", {}).get(mod)
            if isinstance(fe, dict) and "truth" in fe:
                h_idx = np.asarray(fe.get("healthy_idx", [0]), dtype=np.int64)
                gt_h = np.transpose(fe["truth"][:, h_idx, :], (1, 0, 2)).reshape(len(h_idx), -1)
                ro_h = np.transpose(fe["rollout"][:, h_idx, :], (1, 0, 2)).reshape(len(h_idx), -1)
                vars_ch = np.nanvar(gt_h, axis=1)
                best_i = int(np.nanargmax(vars_ch)) if np.isfinite(vars_ch).any() else 0
                ts = np.linspace(t0_ms, t_end_ms, gt_h.shape[-1], endpoint=False)
                ax.plot(ts, gt_h[best_i], color=oi["black"], lw=0.75, alpha=0.85, label="Truth")
                ax.plot(ts, _mask_post_eos(ts, ro_h[best_i]), color=oi["vermillion"], lw=0.75, alpha=0.85, label="v4 Rollout")
            else:
                ax.text(0.5, 0.5, "not recorded", transform=ax.transAxes, ha="center", va="center", color="0.5", fontsize=8)
        elif kind == "sxr_tangential":
            st0 = t1_0.get("sxr_tangential")
            if isinstance(st0, dict) and "truth" in st0:
                h_idx = np.asarray(st0.get("healthy_idx", [0]), dtype=np.int64)
                gt_h = np.transpose(st0["truth"][:, h_idx, :], (1, 0, 2)).reshape(len(h_idx), -1)
                ro_h = np.transpose(st0["rollout"][:, h_idx, :], (1, 0, 2)).reshape(len(h_idx), -1)
                vars_ch = np.nanvar(gt_h, axis=1)
                best_i = int(np.nanargmax(vars_ch)) if np.isfinite(vars_ch).any() else 0
                ts = np.linspace(t0_ms, t_end_ms, gt_h.shape[-1], endpoint=False)
                ax.plot(ts, gt_h[best_i], color=oi["black"], lw=0.75, alpha=0.85)
                ax.plot(ts, _mask_post_eos(ts, ro_h[best_i]), color=oi["vermillion"], lw=0.75, alpha=0.85)
            else:
                ax.text(0.5, 0.5, "not recorded", transform=ax.transAxes, ha="center", va="center", color="0.5", fontsize=8)
        elif kind == "bolometer_or_prad":
            plotted = False
            if "bolometer" in t1_0:
                gt_p = np.asarray(t1_0["bolometer"]["truth_total"], dtype=np.float64) * 1e-6
                ro_p = np.asarray(t1_0["bolometer"]["rollout_total"], dtype=np.float64) * 1e-6
                pe_p = np.asarray(t1_0["bolometer"]["persistence_total"], dtype=np.float64) * 1e-6
                if np.isfinite(gt_p).any():
                    ax.plot(t_frames_ms, gt_p, color=oi["black"], lw=1.3)
                    ax.plot(t_frames_ms, pe_p, color=oi["grey"], lw=0.9, ls=":", alpha=0.8)
                    ax.plot(t_frames_ms, _mask_post_eos(t_frames_ms, ro_p), color=oi["vermillion"], lw=1.1, alpha=0.9)
                    plotted = True
            if not plotted and "summary_extra" in t1_0 and "summary/power_radiated" in t1_0["summary_extra"]["truth"]:
                gt_p = np.asarray(t1_0["summary_extra"]["truth"]["summary/power_radiated"], dtype=np.float64) * 1e-6
                ro_p = np.asarray(t1_0["summary_extra"]["rollout"]["summary/power_radiated"], dtype=np.float64) * 1e-6
                pe_p = np.asarray(t1_0["summary_extra"]["persistence"]["summary/power_radiated"], dtype=np.float64) * 1e-6
                if np.isfinite(gt_p).any():
                    ax.plot(t_frames_ms, gt_p, color=oi["black"], lw=1.3)
                    ax.plot(t_frames_ms, pe_p, color=oi["grey"], lw=0.9, ls=":", alpha=0.8)
                    ax.plot(t_frames_ms, _mask_post_eos(t_frames_ms, ro_p), color=oi["vermillion"], lw=1.1, alpha=0.9)
                    plotted = True
            if not plotted:
                ax.text(0.5, 0.5, "not recorded", transform=ax.transAxes, ha="center", va="center", color="0.5", fontsize=8)
        elif kind == "cxrs_ti":
            gt_ti = np.asarray(t1_0["cxrs"]["truth_ti"], dtype=np.float64) * 1e-3  # (F, 161) keV
            ro_ti = np.asarray(t1_0["cxrs"]["rollout_ti"], dtype=np.float64) * 1e-3
            pe_ti = np.asarray(t1_0["cxrs"]["persistence_ti"], dtype=np.float64) * 1e-3
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                gt_c = np.nanpercentile(gt_ti, 90.0, axis=1)
                ro_c = np.nanpercentile(ro_ti, 90.0, axis=1)
                pe_c = np.nanpercentile(pe_ti, 90.0, axis=1)
            ax.plot(t_frames_ms, gt_c, color=oi["black"], lw=1.3)
            ax.plot(t_frames_ms, pe_c, color=oi["grey"], lw=0.9, ls=":", alpha=0.8)
            ax.plot(t_frames_ms, _mask_post_eos(t_frames_ms, ro_c), color=oi["vermillion"], lw=1.1, alpha=0.9)
        elif kind == "wmhd":
            if "summary_extra" in t1_0 and "equilibrium/wmhd" in t1_0["summary_extra"]["truth"]:
                gt_w = np.asarray(t1_0["summary_extra"]["truth"]["equilibrium/wmhd"], dtype=np.float64) * 1e-3
                ro_w = np.asarray(t1_0["summary_extra"]["rollout"]["equilibrium/wmhd"], dtype=np.float64) * 1e-3
                pe_w = np.asarray(t1_0["summary_extra"]["persistence"]["equilibrium/wmhd"], dtype=np.float64) * 1e-3
                if np.isfinite(gt_w).any():
                    ax.plot(t_frames_ms, gt_w, color=oi["black"], lw=1.3)
                    ax.plot(t_frames_ms, pe_w, color=oi["grey"], lw=0.9, ls=":", alpha=0.8)
                    ax.plot(t_frames_ms, _mask_post_eos(t_frames_ms, ro_w), color=oi["vermillion"], lw=1.1, alpha=0.9)
                else:
                    ax.text(0.5, 0.5, "not recorded", transform=ax.transAxes, ha="center", va="center", color="0.5", fontsize=8)
            else:
                ax.text(0.5, 0.5, "not recorded", transform=ax.transAxes, ha="center", va="center", color="0.5", fontsize=8)
        elif kind == "termination":
            pt = rec.get("pred_termination")
            if isinstance(pt, Mapping) and "hazard_logits" in pt:
                hz_p = torch.softmax(pt["hazard_logits"].float(), dim=-1).mean(dim=0).numpy()[:n_f]
                ttd_p = torch.sigmoid(pt["ttd_logits"].float()).mean(dim=0).numpy()[:n_f]
                ax.plot(t_frames_ms, _mask_post_eos(t_frames_ms, hz_p[:, 2]), color=oi["vermillion"], lw=1.3, label="P(disrupt)")
                ax.plot(t_frames_ms, _mask_post_eos(t_frames_ms, hz_p[:, 1]), color=oi["bluish_green"], lw=1.1, ls="--", label="P(normal term)")
                ax.plot(t_frames_ms, _mask_post_eos(t_frames_ms, ttd_p[:, 1]), color=oi["orange"], lw=1.1, ls=":", label="P(TTD <= 50 ms)")
                ax.axhline(0.50, color="0.45", ls=":", lw=0.8)
                ax.set_ylim(-0.05, 1.05)
                ax.legend(loc="upper left", fontsize=7.2, ncol=3, frameon=True)
            else:
                ax.text(0.5, 0.5, "no termination head", transform=ax.transAxes, ha="center", va="center", color="0.5", fontsize=8)
        elif kind == "nbi":
            act_t = rec.get("actuators_edited")
            if act_t is not None and bundle.act_stats is not None:
                a_np = act_t[:n_f].float().cpu().numpy()
                nbi_i = 3
                d_act = int(a_np.shape[-1] // 2)
                nbi_mw = np.where(
                    a_np[:, d_act + nbi_i] > 0.5,
                    (a_np[:, nbi_i] * float(bundle.act_stats.sd[nbi_i]) + float(bundle.act_stats.mu[nbi_i])) * 1e-6,
                    np.nan,
                )
                ax.plot(t_frames_ms, nbi_mw, color=oi["blue"], lw=1.4, label=r"$P_{\mathrm{NBI}}$")
        if idx == 0:
            ax.legend(loc="upper right", fontsize=7.6, ncol=5, frameon=True)

    axes[-1].set_xlabel("Shot Time (ms)", fontsize=10)
    eos_tag = f" | True {regime} @ {t_eos_true_ms:.0f} ms" if math.isfinite(t_eos_true_ms) else ""
    if halted_vis:
        eos_tag += f" | Pred <EOS> @ {t_eos_pred_ms:.0f} ms"
    n_p_m = sum(p.numel() for p in bundle.model.parameters()) / 1e6
    fig.suptitle(
        f"IGNITE FAIR-MAST v4 ({n_p_m:.0f}M, Step {bundle.step}) — Shot {shot} | "
        f"Seed {k0*5} ms -> Rollout {(n_f-k0)*5} ms{eos_tag}",
        fontsize=11.0,
        fontweight="bold",
        y=0.995,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_v4_shot_2d_mirnov(
    rec: dict[str, Any],
    bundle: V4EvalBundle,
    out_path: Path,
) -> Path | None:
    """Render 2D Mirnov OMV/CC spectrogram comparison (Truth vs v4 Rollout vs Persistence)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dec = rec["decoded_seeds"][0]
    mir = dec.get("mirnov", {})
    avail = [m for m in ("mirnov_omv", "mirnov_cc") if m in mir]
    if not avail:
        return None

    shot = int(rec["shot"])
    k0 = int(rec["k0"])
    n_f = int(rec["n_frames"])
    t0_ms = float(rec.get("t0_s", 0.0)) * 1e3
    dt_ms = float(rec.get("dt_s", timebase_v4.DT_FRAME_S)) * 1e3
    t_seed_ms = t0_ms + k0 * dt_ms
    t_end_ms = t0_ms + n_f * dt_ms
    t_eos_true_ms, t_eos_pred_ms, _eos_f0, t_plot_end_ms = _resolve_eos_plot_bounds(rec)
    halted_vis = math.isfinite(t_eos_pred_ms) and t0_ms <= t_eos_pred_ms <= t_plot_end_ms
    n_p_m = sum(p.numel() for p in bundle.model.parameters()) / 1e6

    n_rows = 3 * len(avail)
    fig, axes = plt.subplots(n_rows, 1, figsize=(12.0, 2.1 * n_rows + 0.8), sharex=True)
    if n_rows == 1:
        axes = [axes]

    row_i = 0
    for mod in avail:
        me = mir[mod]
        pok = np.flatnonzero(np.asarray(me["probe_ok"], dtype=bool))
        p_idx = int(pok[0]) if pok.size > 0 else 0
        t_img = np.transpose(me["truth"][:n_f, p_idx], (1, 0, 2)).reshape(me["truth"].shape[2], -1)
        r_img = np.transpose(me["rollout"][:n_f, p_idx], (1, 0, 2)).reshape(me["rollout"].shape[2], -1)
        p_img = np.transpose(me["persistence"][:n_f, p_idx], (1, 0, 2)).reshape(me["persistence"].shape[2], -1)
        vmin = float(np.nanpercentile(t_img, 2.0))
        vmax = float(np.nanpercentile(t_img, 99.0))
        label_mod = "OMV" if mod == "mirnov_omv" else "CC"

        for kind_row, title_s, img in (
            ("truth", f"{label_mod} (probe {p_idx}) — Truth (codec ceiling, log10 power)", t_img),
            ("rollout", f"{label_mod} (probe {p_idx}) — IGNITE v4 ({n_p_m:.0f}M) Rollout (Step {bundle.step})", r_img),
            ("pers", f"{label_mod} (probe {p_idx}) — Persistence Baseline", p_img),
        ):
            ax = axes[row_i]
            ax.set_facecolor("#1E293B")
            ax.imshow(
                img,
                aspect="auto",
                origin="lower",
                cmap="magma",
                vmin=vmin,
                vmax=vmax,
                extent=[t0_ms, t_end_ms, 0.0, 250.0],
            )
            ax.axvline(t_seed_ms, color="#56B4E9", ls="--", lw=1.4)
            if math.isfinite(t_eos_true_ms) and t0_ms <= t_eos_true_ms <= t_plot_end_ms:
                ax.axvline(t_eos_true_ms, color="#CC79A7", ls="--", lw=1.4, label="True <EOS>")
            if halted_vis:
                ax.axvline(t_eos_pred_ms, color="#009E73", ls="--", lw=1.5, label="Pred <EOS>")
                if kind_row == "rollout":
                    ax.axvspan(
                        t_eos_pred_ms,
                        t_plot_end_ms,
                        facecolor="#0F172A",
                        edgecolor="#94A3B8",
                        hatch="///",
                        alpha=0.88,
                        lw=0.0,
                        zorder=5,
                    )
                    ax.text(
                        0.5 * (t_eos_pred_ms + t_plot_end_ms),
                        125.0,
                        "HALTED (<EOS>)",
                        ha="center",
                        va="center",
                        fontsize=9.5,
                        fontweight="bold",
                        color="white",
                        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#0F172A", "edgecolor": "#009E73", "alpha": 0.95},
                        zorder=6,
                    )
            ax.set_xlim(t0_ms, t_plot_end_ms)
            ax.set_ylabel("Freq (kHz)", fontsize=8.5)
            ax.set_title(title_s, fontsize=9.5, fontweight="bold")
            row_i += 1

    axes[-1].set_xlabel("Shot Time (ms)", fontsize=10)
    eos_tag = f" | Pred <EOS> @ {t_eos_pred_ms:.0f} ms" if halted_vis else ""
    fig.suptitle(
        f"IGNITE FAIR-MAST v4 ({n_p_m:.0f}M) Mirnov Spectrograms — Shot {shot} "
        f"(Seed {k0*5} ms | Rollout {(n_f-k0)*5} ms{eos_tag})",
        fontsize=11.5,
        fontweight="bold",
        y=0.995,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_v4_shot_camera(
    rec: dict[str, Any],
    bundle: V4EvalBundle,
    out_path: Path,
    *,
    n_cols: int = 8,
) -> Path | None:
    """Render 2-row camera filmstrip (Truth vs IGNITE v4 Rollout) with <EOS> STOPPED badges."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dec = rec["decoded_seeds"][0]
    cam = dec.get("camera")
    if not isinstance(cam, dict) or not bool(cam.get("present", False)):
        return None
    gt = np.asarray(cam.get("truth_u", cam.get("truth")), dtype=np.float64)
    ro = np.asarray(cam.get("rollout_u", cam.get("rollout")), dtype=np.float64)
    fv = np.asarray(cam.get("frame_valid", np.isfinite(gt).all(axis=(1, 2))), dtype=bool)
    k0 = int(rec["k0"])
    n_f = int(rec["n_frames"])
    valid_pred = np.flatnonzero(fv[k0:n_f]) + k0
    if valid_pred.size < 2:
        return None

    _t_eos_true_ms, t_eos_pred_ms, eos_stop_f0, _t_plot_end_ms = _resolve_eos_plot_bounds(rec)
    halted_vis = eos_stop_f0 >= 0

    n_show = min(int(n_cols), valid_pred.size)
    if halted_vis:
        pre = valid_pred[valid_pred < eos_stop_f0]
        post = valid_pred[valid_pred >= eos_stop_f0]
        if pre.size >= 1 and post.size >= 1:
            n_post = min(2, post.size, max(1, n_show - 1))
            n_pre = n_show - n_post
            pick_pre = pre[np.linspace(0, pre.size - 1, min(n_pre, pre.size)).round().astype(np.int64)]
            pick_post = post[np.linspace(0, post.size - 1, n_post).round().astype(np.int64)]
            pick = np.concatenate([pick_pre, pick_post])
        else:
            pick = valid_pred[np.linspace(0, valid_pred.size - 1, n_show).round().astype(np.int64)]
    else:
        pick = valid_pred[np.linspace(0, valid_pred.size - 1, n_show).round().astype(np.int64)]

    # Append 1 synthetic post-<EOS> display column if EOS fired on/after the last valid camera frame
    extra_halted_fi: list[int] = []
    if halted_vis and not bool(np.any(pick >= eos_stop_f0)):
        extra_halted_fi = [int(eos_stop_f0 + 6)]

    all_cols: list[tuple[int, bool]] = [(int(fi), False) for fi in pick] + [
        (fi, True) for fi in extra_halted_fi
    ]
    vmin = float(np.nanpercentile(gt[pick], 1.0))
    vmax = float(np.nanpercentile(gt[pick], 99.5))
    dt_ms = float(rec.get("dt_s", timebase_v4.DT_FRAME_S)) * 1e3
    n_p_m = sum(p.numel() for p in bundle.model.parameters()) / 1e6

    fig, axes = plt.subplots(2, len(all_cols), figsize=(2.1 * len(all_cols), 4.4))
    if len(all_cols) == 1:
        axes = np.asarray(axes).reshape(2, 1)
    for j, (fi, is_extra) in enumerate(all_cols):
        lead_ms = int(round((fi - k0) * dt_ms))
        is_post_eos = halted_vis and (fi >= eos_stop_f0)
        gt_img = np.full_like(gt[pick[-1]], vmin) if is_extra else gt[fi]
        ro_img = np.full_like(ro[pick[-1]], vmin) if is_extra else ro[fi]

        axes[0, j].imshow(gt_img, cmap="inferno", vmin=vmin, vmax=vmax)
        title_str = f"+{lead_ms} ms" + ("\n(<EOS>)" if is_post_eos else "")
        axes[0, j].set_title(title_str, fontsize=8.8, fontweight="bold", color=("#991B1B" if is_post_eos else "black"))
        axes[0, j].set_xticks([])
        axes[0, j].set_yticks([])
        if is_extra:
            axes[0, j].text(
                0.5, 0.5, "Post-shot\n(no data)", transform=axes[0, j].transAxes,
                ha="center", va="center", color="0.75", fontsize=8.0, fontweight="bold",
            )

        if is_post_eos:
            # Dim post-<EOS> rollout frame and stamp <EOS> STOPPED badge
            dim_img = vmin + 0.25 * (ro_img - vmin)
            axes[1, j].imshow(dim_img, cmap="inferno", vmin=vmin, vmax=vmax)
            axes[1, j].text(
                0.5,
                0.5,
                "<EOS>\nSTOPPED",
                transform=axes[1, j].transAxes,
                ha="center",
                va="center",
                fontsize=9.0,
                fontweight="bold",
                color="white",
                bbox={"boxstyle": "round,pad=0.3", "facecolor": "#991B1B", "edgecolor": "white", "alpha": 0.92},
            )
        else:
            axes[1, j].imshow(ro_img, cmap="inferno", vmin=vmin, vmax=vmax)
        axes[1, j].set_xticks([])
        axes[1, j].set_yticks([])

    axes[0, 0].set_ylabel("Truth", fontsize=10, fontweight="bold")
    axes[1, 0].set_ylabel("v4 Rollout", fontsize=10, fontweight="bold")

    eos_tag = f" | Pred <EOS> @ {t_eos_pred_ms:.0f} ms" if halted_vis else ""
    fig.suptitle(
        f"IGNITE FAIR-MAST v4 ({n_p_m:.0f}M) Plasma Camera — Shot {rec['shot']} (Step {bundle.step}{eos_tag})",
        fontsize=11.3,
        fontweight="bold",
        y=0.99,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Full Cohort Evaluation Orchestrator
# ---------------------------------------------------------------------------


def evaluate_rollout_cohort_v4(
    ckpt_path: Path | str,
    *,
    shots: Sequence[int] | None = None,
    split: str = "val",
    cache_dir: Path | str = DEFAULT_V4_CACHE_DIR,
    v4_codecs_dir: Path | str = DEFAULT_V4_CODECS_DIR,
    v3_codecs_dir: Path | str = DEFAULT_V3_CODECS_DIR,
    k0: int = timebase_v4.K0_SEED_DEFAULT,
    horizon: int = timebase_v4.EVAL_ROLLOUT_FRAMES,
    n_seeds: int = 4,
    seed_base: int = 0,
    seed_chunk_size: int | None = None,
    temperature: float = 1.0,
    gumbel: float | Mapping[str, float] = 3.0,
    cfg_scale: float = 1.0,
    decode_steps: int = 10,
    n_shots: int = 24,
    use_ema: bool = True,
    include_sanity: bool = True,
    load_camera: bool = True,
    load_tokeye: bool = True,
    allow_sealed_test: bool = False,
    sealed_log_path: Path | str = DEFAULT_V4_SEALED_TEST_LOG,
    device: str | torch.device | None = "auto",
    bundle: V4EvalBundle | None = None,
    return_records: bool = False,
    calibrate_sxr_level: bool = True,
    stop_on_eos: bool = True,
    eos_tau: float = 0.50,
    eos_hysteresis: int = 2,
    teacher_forced: bool = False,
    pre_score_hook: Any | None = None,
) -> dict[str, Any] | tuple[dict[str, Any], list[dict[str, Any]], V4EvalBundle]:
    """Run full K-seed v4 rollout evaluation (19 modalities + <EOS> + exact v3 S_phys)."""
    ckpt_p = Path(ckpt_path)
    eval_v3.check_sealed_test_guard(
        split,
        allow_sealed_test=allow_sealed_test,
        eval_key="rollout_v4",
        ckpt_tag=ckpt_p.stem,
        sealed_log_path=sealed_log_path,
    )

    if bundle is None:
        bundle = load_v4_model_and_codecs(
            ckpt_p,
            cache_dir=cache_dir,
            v4_codecs_dir=v4_codecs_dir,
            v3_codecs_dir=v3_codecs_dir,
            device=device,
            use_ema=use_ema,
            load_tokeye=load_tokeye,
            load_camera=load_camera,
        )

    if shots is None:
        if str(split).strip().lower() == "test":
            eval_shots = [
                int(s) for s in bundle.splits["test"] if (bundle.cache_dir / f"{s}.pt").is_file()
            ][: int(n_shots)]
        else:
            eval_shots = curate_eval_val_cohort_v4(bundle.cache_dir, n_shots=int(n_shots))
    else:
        eval_shots = [int(s) for s in shots]

    shot_records: list[dict[str, Any]] = []
    for sh in eval_shots:
        r = rollout_v4_shot(
            bundle,
            sh,
            k0=k0,
            horizon=horizon,
            n_seeds=n_seeds,
            seed_base=seed_base,
            seed_chunk_size=seed_chunk_size,
            temperature=temperature,
            gumbel=gumbel,
            cfg_scale=cfg_scale,
            decode_steps=decode_steps,
            split=split,
            allow_sealed_test=allow_sealed_test,
            sealed_log_path=sealed_log_path,
            stop_on_eos=bool(stop_on_eos),
            eos_tau=float(eos_tau),
            eos_hysteresis=int(eos_hysteresis),
            teacher_forced=bool(teacher_forced),
        )
        r["decoded_seeds"] = [
            decode_v4_seed_to_physical(
                r, k, bundle, load_camera=load_camera, calibrate_sxr_level=bool(calibrate_sxr_level)
            )
            for k in range(int(n_seeds))
        ]
        shot_records.append(r)

    if pre_score_hook is not None:
        pre_score_hook(shot_records)

    # Exact apples-to-apples v3 S_phys scorecard across all 13 shared modalities!
    # Run JTFS / TokEye scoring on CPU so Blackwell sm_100 NVRTC complex.abs() JIT
    # can never crash after hours of rollouts (mathematically identical, ~3s on CPU).
    score_dev = torch.device("cpu")
    tokeye_for_score = bundle.tokeye_model.to(score_dev) if bundle.tokeye_model is not None else None
    scorecard = eval_v3.evaluate_decoded_cohort_v3(
        shot_records,
        ckpt_path=ckpt_p,
        step=bundle.step,
        split=split,
        seeds=[int(seed_base) + k for k in range(int(n_seeds))],
        inference_meta={
            "k0": int(k0),
            "horizon": int(horizon),
            "n_seeds": int(n_seeds),
            "temperature": float(temperature),
            "gumbel": dict(gumbel) if isinstance(gumbel, Mapping) else float(gumbel),
            "cfg_scale": float(cfg_scale),
            "decode_steps": int(decode_steps),
            "use_ema": bool(use_ema),
            "forbid_missing": True,
            "history_cache": True,
            "calibrate_sxr_level": bool(calibrate_sxr_level),
            "stop_on_eos": bool(stop_on_eos),
            "eos_tau": float(eos_tau),
            "eos_hysteresis": int(eos_hysteresis),
            "teacher_forced": bool(teacher_forced),
        },
        tokeye_model=tokeye_for_score,
        device=score_dev,
        signal_stds=bundle.signal_stds,
        run_sanity=include_sanity,
        dt_frame_s=timebase_v4.DT_FRAME_S,
    )

    scorecard["version"] = "v4_5ms"
    scorecard["n_modalities"] = int(bundle.cfg.n_modalities)
    scorecard["tokens_per_frame"] = int(bundle.cfg.tokens_per_frame)
    scorecard["n_params_m"] = float(sum(p.numel() for p in bundle.model.parameters()) / 1e6)
    scorecard["v4_tier1"] = score_v4_tier1_cohort(shot_records)
    scorecard["termination"] = score_termination_cohort_v4(
        shot_records, tau_eos=float(eos_tau), hysteresis_frames=int(eos_hysteresis)
    )
    scorecard = spectral_metrics.sanitize_json(scorecard)

    if str(split).strip().lower() == "test":
        eval_v3.record_sealed_test_done(
            "rollout_v4",
            ckpt_path=ckpt_p,
            ckpt_tag=ckpt_p.stem,
            shots=eval_shots,
            metadata={"physical_score": scorecard.get("physical_score")},
            sealed_log_path=sealed_log_path,
        )

    if return_records:
        return scorecard, shot_records, bundle
    return scorecard


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def _parse_int_list(raw: str | None) -> list[int] | None:
    if not raw or not str(raw).strip():
        return None
    return [int(x.strip()) for x in str(raw).split(",") if x.strip()]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="IGNITE FAIR-MAST v4 (5 ms, up to 1B) rollout scorecard, <EOS> survival & hero plots"
    )
    p.add_argument("--ckpt", required=True, help="Path to v4 dynamics checkpoint (.pt)")
    p.add_argument("--cache-dir", default=str(DEFAULT_V4_CACHE_DIR))
    p.add_argument("--v4-codecs-dir", default=str(DEFAULT_V4_CODECS_DIR))
    p.add_argument("--v3-codecs-dir", default=str(DEFAULT_V3_CODECS_DIR))
    p.add_argument("--split", default="val", choices=("val", "test"))
    p.add_argument("--n-shots", type=int, default=24)
    p.add_argument("--shots", default="", help="Comma-separated shot IDs (overrides --n-shots)")
    p.add_argument("--k-seeds", type=int, default=4)
    p.add_argument("--seed-base", type=int, default=0)
    p.add_argument("--seed-chunk-size", type=int, default=0, help="0 = auto VRAM-safe chunk size")
    p.add_argument("--k0", type=int, default=timebase_v4.K0_SEED_DEFAULT)
    p.add_argument("--horizon", type=int, default=timebase_v4.EVAL_ROLLOUT_FRAMES)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--gumbel", type=float, default=3.0)
    p.add_argument("--per-modality-gumbel-json", default="")
    p.add_argument("--cfg-scale", type=float, default=1.0)
    p.add_argument("--decode-steps", type=int, default=10)
    p.add_argument("--use-ema", type=int, default=1)
    p.add_argument(
        "--calibrate-sxr-level",
        type=int,
        default=1,
        help="1 = calibrate decoded sxr_upper/lower waveforms using predicted sxr_level_stats (default 1)",
    )
    p.add_argument(
        "--stop-on-eos",
        type=int,
        default=1,
        help="1 = autonomously halt rollout per seed when TerminationHeadV4.should_stop_eos fires (default 1)",
    )
    p.add_argument("--eos-tau", type=float, default=0.50)
    p.add_argument("--eos-hysteresis", type=int, default=2)
    p.add_argument("--no-camera", action="store_true")
    p.add_argument("--no-tokeye", action="store_true")
    p.add_argument("--no-sanity", action="store_true")
    p.add_argument("--out-eval", default="", help="Directory for scorecard.json & dashboard")
    p.add_argument("--out-plots", default="", help="Directory for per-shot rollout_{1d,2d,camera}_<shot>.png")
    p.add_argument("--max-plot-shots", type=int, default=8)
    p.add_argument("--device", default="auto")
    p.add_argument("--allow-sealed-test", action="store_true")
    p.add_argument("--sealed-test-log", default=str(DEFAULT_V4_SEALED_TEST_LOG))
    return p


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    shots = _parse_int_list(args.shots)
    gumbel_cfg = resolve_per_modality_gumbel_v4(
        float(args.gumbel), args.per_modality_gumbel_json or None
    )

    scorecard, records, bundle = evaluate_rollout_cohort_v4(
        args.ckpt,
        shots=shots,
        split=args.split,
        cache_dir=args.cache_dir,
        v4_codecs_dir=args.v4_codecs_dir,
        v3_codecs_dir=args.v3_codecs_dir,
        k0=args.k0,
        horizon=args.horizon,
        n_seeds=args.k_seeds,
        seed_base=args.seed_base,
        seed_chunk_size=(int(args.seed_chunk_size) if int(args.seed_chunk_size) > 0 else None),
        temperature=args.temperature,
        gumbel=gumbel_cfg,
        cfg_scale=args.cfg_scale,
        decode_steps=args.decode_steps,
        n_shots=args.n_shots,
        use_ema=bool(args.use_ema),
        include_sanity=not args.no_sanity,
        load_camera=not args.no_camera,
        load_tokeye=not args.no_tokeye,
        allow_sealed_test=bool(args.allow_sealed_test),
        sealed_log_path=args.sealed_test_log,
        device=args.device,
        return_records=True,
        calibrate_sxr_level=bool(args.calibrate_sxr_level),
        stop_on_eos=bool(args.stop_on_eos),
        eos_tau=float(args.eos_tau),
        eos_hysteresis=int(args.eos_hysteresis),
    )

    if args.out_eval:
        out_eval = Path(args.out_eval)
        out_eval.mkdir(parents=True, exist_ok=True)
        (out_eval / "scorecard.json").write_text(
            json.dumps(scorecard, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        _plot_v4_dashboard(scorecard, out_eval, stem="v4_rollout_dashboard")

    if args.out_plots:
        out_plots = Path(args.out_plots)
        out_plots.mkdir(parents=True, exist_ok=True)
        for rec in records[: max(0, int(args.max_plot_shots))]:
            sh = int(rec["shot"])
            _plot_v4_shot_1d(rec, bundle, out_plots / f"rollout_1d_{sh}.png")
            _plot_v4_shot_2d_mirnov(rec, bundle, out_plots / f"rollout_2d_{sh}.png")
            _plot_v4_shot_camera(rec, bundle, out_plots / f"rollout_camera_{sh}.png")

    s_phys = scorecard.get("physical_score")
    slow_med = (scorecard.get("slow") or {}).get("median_nrmse")
    omv_f1 = ((scorecard.get("mirnov") or {}).get("omv") or {}).get("rollout", {}).get("f1")
    cam_fwd = ((scorecard.get("camera") or {}).get("rollout") or {}).get("fwd_haar")
    term = scorecard.get("termination") or {}
    print(
        f"[v4_eval_rollout] ckpt={Path(args.ckpt).name} ({scorecard.get('n_params_m', 0):.1f}M) "
        f"step={scorecard.get('step')} shots={len(records)} K={args.k_seeds} | "
        f"S_phys={s_phys} | OMV_F1={omv_f1} | Slow_med={slow_med} | Cam_FWD={cam_fwd} | "
        f"PhaseAcc={term.get('phase_acc')} | HazAcc={term.get('hazard_acc')}",
        flush=True,
    )


if __name__ == "__main__":
    main()
