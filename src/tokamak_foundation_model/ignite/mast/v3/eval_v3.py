"""IGNITE MAST v3 (5 ms) world-model evaluation suite, checkpoint selection & counterfactual control.

Fixes every evaluation bug identified in IGNITE MAST v2 (``v2/eval_v2.py``) and
adds full multi-modality probabilistic evaluation:

1. **Zero Silent Truncation:** Evaluates full 500 ms (100 frames at 5 ms) rollouts
   using per-frame live validity masks rather than truncating the entire cohort to
   ``min(f_pred)``. Reports both full-rollout averages and horizon-binned metrics
   over ``[0-100 ms, 100-250 ms, 250-500 ms]``.
2. **Fixed ``S_phys`` Checkpoint Selection:** Replaces v2's dead
   ``max(0, 1 - slow_med / 0.10)`` term with smooth ``exp(-slow_med / 0.15)``
   (strictly sensitive across ``[0.02, 0.30]``) and balanced weights across
   Mirnov TokEye F1 (0.25), Mirnov JTFS-KAD (0.15), Mirnov 2D Sharpness (0.10),
   FastTS Burst F1 (0.20), Slow NRMSE (0.20), and Camera FWD/dynamics (0.10,
   gracefully renormalized when camera is absent).
3. **Full Multi-Seed Rollout (``K=16`` eval / ``K=4`` fast selection) with
   ``HistoryCacheV3`` & ``forbid_missing=True``** across all 13 modalities
   (Mirnov OMV/CC, FastTS D-alpha/SXR, all 29 slow signals, ``actuators_out``,
   and ``camera_rgb``), scoring both sharp individual trajectories and the
   physical-space ensemble mean ``y_bar_K`` plus full probabilistic calibration.
4. **Multi-Shot Counterfactual Actuator Controllability Scorecard** across
   ``nbi_off``, ``nbi_boost``, ``gas_puff_up``, and ``ip_ramp_down``.
5. **Sealed-Test Guard** requiring explicit ``allow_sealed_test=True`` and
   preventing duplicate test peeks via ``SEALED_TEST_DONE.json``.
"""

from __future__ import annotations

import datetime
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
from scipy import ndimage

with warnings.catch_warnings():
    warnings.filterwarnings(
        "ignore",
        message=r".*torch\.jit\.script.*is deprecated.*",
        category=FutureWarning,
    )
    from ..v2 import impulse_metrics, spectral_metrics, tokeye25
from . import actuators as act_v3
from . import camera_metrics, dynamics_v3, mse_critique_metrics, timebase

# ---------------------------------------------------------------------------
# Constants & Shared v3 Contract
# ---------------------------------------------------------------------------

DT_FRAME_S: float = timebase.DT_FRAME_S                     # 0.005 s (5 ms)
K0_SEED_DEFAULT: int = timebase.K0_SEED_DEFAULT             # 20 frames (100 ms)
EVAL_ROLLOUT_FRAMES: int = timebase.EVAL_ROLLOUT_FRAMES     # 100 frames (500 ms)
MAX_EVAL_FRAMES: int = timebase.MAX_EVAL_FRAMES             # 240 frames (1.2 s)

DEFAULT_V3_ROOT: Path = timebase.DEFAULT_V3_ROOT
DEFAULT_CACHE_DIR: Path = timebase.DEFAULT_CACHE_DIR
DEFAULT_CODECS_DIR: Path = timebase.DEFAULT_CODECS_DIR
DEFAULT_EVAL_DIR: Path = DEFAULT_V3_ROOT / "eval"
DEFAULT_SEALED_TEST_LOG: Path = DEFAULT_EVAL_DIR / "SEALED_TEST_DONE.json"

DEFAULT_K_EVAL: int = 16
DEFAULT_K_SELECT: int = 4

HORIZON_BINS_MS: tuple[tuple[int, int], ...] = (
    (0, 100),
    (100, 250),
    (250, 500),
)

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

DEFAULT_PER_MODALITY_GUMBEL_V3: dict[str, float] = {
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

_SLOW_GROUP_MODALITIES: tuple[str, ...] = (
    "efit_scalars",
    "efit_shape_psi",
    "thomson_te",
    "thomson_ne",
    "magnetics_slow",
)

# Exact actuator channel indices in the 54-D physical vector (v3/actuators.py)
_NBI_ACT_INDICES: tuple[int, ...] = (0, 1, 2, 3)  # ss_sum, sw_sum, tot_sum, summary/power_nbi
_GAS_TOTAL_INDICES: tuple[int, ...] = (5, 6, 7)   # inboard_total, outboard_total, total_injected
_GAS_VALVE_SLICE: slice = slice(8, 41)            # 33 gas_injection/valve_voltage channels
_IP_SCHED_INDEX: int = 46                         # pulse_schedule/i_plasma

# Expected physical signs (+1 = increase, -1 = decrease) per counterfactual sweep
COUNTERFACTUAL_EXPECTATIONS: dict[str, dict[str, int]] = {
    "nbi_off": {
        "equilibrium-beta_pol": -1,
        "thomson_scattering-t_e": -1,
        "sxr": -1,
        "mirnov": -1,
    },
    "nbi_boost": {
        "equilibrium-beta_pol": +1,
        "thomson_scattering-t_e": +1,
        "sxr": +1,
        "mirnov": +1,
    },
    "gas_puff_up": {
        "interferometer-n_e_line": +1,
        "dalpha": +1,
    },
    "ip_ramp_down": {
        "summary-ip": -1,
        "equilibrium-q95": +1,
    },
}

# Mapping from counterfactual intervention -> corresponding actuators_out target signal & expected sign
_COUNTERFACTUAL_ACTUATOR_OUT_CHECK: dict[str, tuple[str, int]] = {
    "nbi_off": ("summary-power_nbi", -1),
    "nbi_boost": ("summary-power_nbi", +1),
    "gas_puff_up": ("gas_injection-total_injected", +1),
    "ip_ramp_down": ("pulse_schedule-i_plasma", -1),
}


# ---------------------------------------------------------------------------
# Sealed-Test Protection Guard
# ---------------------------------------------------------------------------


def check_sealed_test_guard(
    split: str,
    *,
    allow_sealed_test: bool = False,
    eval_key: str = "rollout_v3",
    ckpt_tag: str = "",
    sealed_log_path: Path | str = DEFAULT_SEALED_TEST_LOG,
) -> None:
    """Enforce strict one-shot protection on the held-out ``test`` split.

    Raises :class:`PermissionError` if:
      1. ``split == "test"`` without explicit ``allow_sealed_test=True``, OR
      2. ``SEALED_TEST_DONE.json`` already records ``eval_key`` (or ``eval_key::ckpt_tag``).
    """
    if str(split).strip().lower() != "test":
        return
    if not allow_sealed_test:
        raise PermissionError(
            "Refusing to run evaluation on strictly held-out split='test' without "
            "--allow-sealed-test / allow_sealed_test=True."
        )
    log_p = Path(sealed_log_path)
    if not log_p.is_file():
        return
    try:
        doc = json.loads(log_p.read_text(encoding="utf-8"))
    except Exception:
        return
    records = doc.get("completed", doc) if isinstance(doc, dict) else {}
    full_key = f"{eval_key}::{ckpt_tag}" if ckpt_tag else str(eval_key)
    if str(eval_key) in records or full_key in records:
        raise PermissionError(
            f"Sealed test evaluation for key {full_key!r} is already recorded in "
            f"{log_p}. Refusing duplicate test evaluation to prevent test peeking."
        )


def record_sealed_test_done(
    eval_key: str,
    *,
    ckpt_path: Path | str = "",
    ckpt_tag: str = "",
    shots: Sequence[int] = (),
    metadata: Mapping[str, Any] | None = None,
    sealed_log_path: Path | str = DEFAULT_SEALED_TEST_LOG,
) -> Path:
    """Atomically record a completed sealed-test run in ``SEALED_TEST_DONE.json``."""
    log_p = Path(sealed_log_path)
    log_p.parent.mkdir(parents=True, exist_ok=True)
    if log_p.is_file():
        try:
            doc = json.loads(log_p.read_text(encoding="utf-8"))
        except Exception:
            doc = {}
    else:
        doc = {}
    if not isinstance(doc, dict):
        doc = {}
    completed = doc.setdefault("completed", {})
    full_key = f"{eval_key}::{ckpt_tag}" if ckpt_tag else str(eval_key)
    completed[full_key] = spectral_metrics.sanitize_json(
        {
            "eval_key": str(eval_key),
            "ckpt": str(ckpt_path),
            "ckpt_tag": str(ckpt_tag),
            "n_shots": int(len(shots)),
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "metadata": dict(metadata) if metadata else {},
        }
    )
    dynamics_v3.save_json_atomic(doc, log_p, indent=2)
    return log_p


# ---------------------------------------------------------------------------
# Fixed S_phys Checkpoint Selection Score (v3)
# ---------------------------------------------------------------------------


def compute_physical_selection_breakdown_v3(scorecard: Mapping[str, Any]) -> dict[str, Any]:
    """Compute v3 composite physical score ``S_phys`` and its per-term breakdown.

    Weights (renormalized automatically if camera is absent on the cohort):
      - Mirnov TokEye F1:           ``0.25``
      - Mirnov JTFS-KAD:            ``0.15``  (``1 / (1 + kad / 10)``)
      - Mirnov 2D Sharpness:        ``0.10``  (``exp(-|sharp - 1|)``)
      - FastTS Burst Timing F1:     ``0.20``
      - Slow Median NRMSE:          ``0.20``  (``exp(-slow_med / 0.15)`` — fixes v2's dead clamp!)
      - Camera FWD / Dynamics:      ``0.10``  (from ``camera_metrics.compute_camera_composite_score``)
    """
    mirnov = scorecard.get("mirnov", {})
    omv_r = mirnov.get("omv", {}).get("rollout", {}) if isinstance(mirnov, Mapping) else {}
    cc_r = mirnov.get("cc", {}).get("rollout", {}) if isinstance(mirnov, Mapping) else {}

    f1_vals = [
        float(r["f1"])
        for r in (omv_r, cc_r)
        if isinstance(r, Mapping) and r.get("f1") is not None and math.isfinite(float(r["f1"]))
    ]
    mirnov_f1 = float(np.mean(f1_vals)) if f1_vals else 0.0

    kad_vals = [
        float(r["jtfs_kad"])
        for r in (omv_r, cc_r)
        if isinstance(r, Mapping)
        and r.get("jtfs_kad") is not None
        and math.isfinite(float(r["jtfs_kad"]))
    ]
    kad_mean = float(np.mean(kad_vals)) if kad_vals else 50.0
    kad_score = float(1.0 / (1.0 + max(0.0, kad_mean) / 10.0))

    sharp_vals = [
        float(r["sharpness_2d_ratio"])
        for r in (omv_r, cc_r)
        if isinstance(r, Mapping)
        and r.get("sharpness_2d_ratio") is not None
        and math.isfinite(float(r["sharpness_2d_ratio"]))
    ]
    sharp_score = (
        float(np.mean([math.exp(-abs(s - 1.0)) for s in sharp_vals])) if sharp_vals else 0.5
    )

    imp = scorecard.get("impulse", {})
    imp_f1s: list[float] = []
    if isinstance(imp, Mapping):
        for m in timebase.FASTTS_MODALITIES:
            if m not in imp or not isinstance(imp[m], Mapping):
                continue
            row = imp[m].get("v3") or imp[m].get("rollout") or imp[m].get("v2") or {}
            if isinstance(row, Mapping) and row.get("burst_timing_f1") is not None:
                v = float(row["burst_timing_f1"])
                if math.isfinite(v):
                    imp_f1s.append(v)
    impulse_f1 = float(np.mean(imp_f1s)) if imp_f1s else 0.0

    slow_sec = scorecard.get("slow", {})
    raw_slow = slow_sec.get("median_nrmse") if isinstance(slow_sec, Mapping) else None
    slow_med = float(raw_slow) if (raw_slow is not None and math.isfinite(float(raw_slow))) else 0.25
    # Smooth exponential sensitivity across [0.02, 0.30] (replaces v2's dead max(0, 1 - slow/0.10))
    slow_score = float(math.exp(-max(0.0, slow_med) / 0.15))

    cam_sec = scorecard.get("camera")
    cam_score = float("nan")
    if isinstance(cam_sec, Mapping):
        cam_roll = cam_sec.get("rollout", cam_sec)
        if isinstance(cam_roll, Mapping):
            if cam_roll.get("camera_score") is not None and math.isfinite(float(cam_roll["camera_score"])):
                cam_score = float(cam_roll["camera_score"])
            else:
                cam_score = camera_metrics.compute_camera_composite_score(dict(cam_roll))

    base_weights: dict[str, tuple[float, float]] = {
        "mirnov_f1": (0.25, mirnov_f1),
        "kad_score": (0.15, kad_score),
        "sharp_score": (0.10, sharp_score),
        "impulse_f1": (0.20, impulse_f1),
        "slow_score": (0.20, slow_score),
    }
    camera_present = math.isfinite(cam_score)
    if camera_present:
        base_weights["camera_score"] = (0.10, float(np.clip(cam_score, 0.0, 1.0)))

    total_w = sum(w for w, _ in base_weights.values())
    s_phys = float(sum(w * v for w, v in base_weights.values()) / total_w)

    return {
        "s_phys": s_phys,
        "camera_present": camera_present,
        "effective_weights": {k: float(w / total_w) for k, (w, _) in base_weights.items()},
        "terms": {
            "mirnov_f1": mirnov_f1,
            "kad_score": kad_score,
            "sharp_score": sharp_score,
            "impulse_f1": impulse_f1,
            "slow_median_nrmse": slow_med,
            "slow_score": slow_score,
            "camera_score": cam_score if camera_present else None,
        },
    }


def compute_physical_selection_score_v3(scorecard: Mapping[str, Any]) -> float:
    """Return scalar v3 composite physical rollout score ``S_phys`` in ``[0, 1]``."""
    return float(compute_physical_selection_breakdown_v3(scorecard)["s_phys"])


# ---------------------------------------------------------------------------
# Horizon Binning & Per-Frame Mask Helpers (Zero Silent Truncation)
# ---------------------------------------------------------------------------


def _horizon_frame_slices(
    dt_frame_s: float = DT_FRAME_S,
    bins_ms: Sequence[tuple[int, int]] = HORIZON_BINS_MS,
) -> list[tuple[str, int, int]]:
    out: list[tuple[str, int, int]] = []
    for lo_ms, hi_ms in bins_ms:
        f_lo = int(round((float(lo_ms) / 1000.0) / float(dt_frame_s)))
        f_hi = int(round((float(hi_ms) / 1000.0) / float(dt_frame_s)))
        out.append((f"{int(lo_ms)}-{int(hi_ms)}ms", f_lo, f_hi))
    return out


def _default_signal_stds() -> dict[str, float]:
    from ..v2 import actuators_out as v2_act_out
    from ..v2 import fixed_codecs as v2_fc

    stds: dict[str, float] = {
        spec[0]: float(spec[4])
        for spec in (*v2_fc._FALLBACK_SPECS_RAW, *v2_act_out._ACTUATOR_OUT_FALLBACK_SPECS_RAW)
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


def select_medoid_seed(seed_arrays: np.ndarray) -> int:
    """Return single-seed medoid index from ``(K, ...)`` decoded physical rollouts."""
    arr = np.asarray(seed_arrays, dtype=np.float64)
    if arr.shape[0] <= 1:
        return 0
    m = int(arr.shape[0])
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
        float(np.median([dists[i, j] for j in range(m) if j != i])) for i in range(m)
    ]
    return int(np.argmin(medians))


def _ragged_lead_time_curves(
    pred_list: Sequence[np.ndarray],
    truth_list: Sequence[np.ndarray],
    probe_ok_list: Sequence[np.ndarray],
    *,
    ens_list: Sequence[np.ndarray] | None = None,
) -> dict[str, Any]:
    """Compute lead-time VRMSE, PSD MSE, and Spread-Skill across ragged shot lengths (NO truncation)."""
    if not pred_list:
        return {
            "vrmse_vs_lead": [],
            "psd_vs_lead": [],
            "spread_skill_vs_lead": [],
            "n_active_shots_vs_lead": [],
        }

    max_l = max(int(p.shape[0]) for p in pred_list)
    vrmse_lead: list[float] = []
    psd_lead: list[float] = []
    ssr_lead: list[float] = []
    active_lead: list[int] = []

    for h in range(max_l):
        p_h_items: list[np.ndarray] = []
        t_h_items: list[np.ndarray] = []
        e_h_items: list[np.ndarray] = []
        n_act = 0
        for idx, (p, t, pok) in enumerate(zip(pred_list, truth_list, probe_ok_list)):
            if h >= p.shape[0]:
                continue
            ok_idx = np.flatnonzero(pok)
            if ok_idx.size == 0:
                continue
            n_act += 1
            for ch in ok_idx:
                ph = p[h, ch]
                th = t[h, ch]
                if np.isfinite(ph).all() and np.isfinite(th).all():
                    p_h_items.append(ph)
                    t_h_items.append(th)
                    if ens_list is not None and idx < len(ens_list) and h < ens_list[idx].shape[1]:
                        e_h_items.append(ens_list[idx][:, h, ch])  # (K, F, T)
        active_lead.append(n_act)
        if not p_h_items:
            vrmse_lead.append(float("nan"))
            psd_lead.append(float("nan"))
            ssr_lead.append(float("nan"))
            continue
        p_stack = np.stack(p_h_items, axis=0)
        t_stack = np.stack(t_h_items, axis=0)
        mse_h = float(np.mean((p_stack - t_stack) ** 2))
        var_h = float(np.var(t_stack))
        vrmse_lead.append(float(math.sqrt(mse_h / (var_h + 1e-7))))
        psd_lead.append(float(np.mean((p_stack.mean(axis=-1) - t_stack.mean(axis=-1)) ** 2)))

        if e_h_items and len(e_h_items) == len(t_h_items):
            e_stack = np.stack(e_h_items, axis=0)  # (N_items, K, F, T)
            k_sz = int(e_stack.shape[1])
            if k_sz >= 2:
                e_mean = np.mean(e_stack, axis=1)
                skill = math.sqrt(float(np.mean((e_mean - t_stack) ** 2)))
                spread = math.sqrt((k_sz + 1.0) / float(k_sz)) * math.sqrt(
                    float(np.mean(np.var(e_stack, axis=1, ddof=1)))
                )
                ssr_lead.append(float(spread / skill) if skill > 1e-12 else float("nan"))
            else:
                ssr_lead.append(0.0)
        else:
            ssr_lead.append(float("nan"))

    return {
        "vrmse_vs_lead": vrmse_lead,
        "psd_vs_lead": psd_lead,
        "spread_skill_vs_lead": ssr_lead,
        "n_active_shots_vs_lead": active_lead,
    }


# ---------------------------------------------------------------------------
# Truncation-Free Cohort Scorers (Mirnov, FastTS, Slow + ActOut, Camera)
# ---------------------------------------------------------------------------


def score_mirnov_cohort_v3(
    shot_records: Sequence[Mapping[str, Any]],
    modality: str,
    *,
    tokeye_model: Any | None = None,
    device: str | torch.device = "cpu",
    train_ref_specs: np.ndarray | None = None,
    train_ref_masks: np.ndarray | None = None,
    run_sanity: bool = True,
    dt_frame_s: float = DT_FRAME_S,
) -> dict[str, Any]:
    """Score Mirnov cohort with ZERO silent truncation + horizon bins + ensemble mean & calibration.

    Every shot contributes ALL of its live predicted frames ``[k0, n_frames)``;
    shots with short live durations NEVER truncate longer shots in the cohort.
    """
    gt_per_shot: list[np.ndarray] = []       # each (L_i, P, F, T)
    roll_per_shot: list[np.ndarray] = []
    ens_mean_per_shot: list[np.ndarray] = []
    pers_per_shot: list[np.ndarray] = []
    onestep_per_shot: list[np.ndarray] = []
    ens_per_shot: list[np.ndarray] = []      # each (K, L_i, P, F, T)
    pok_per_shot: list[np.ndarray] = []      # each (P,)

    tokeye_roll_rows: list[dict[str, float]] = []
    tokeye_ens_mean_rows: list[dict[str, float]] = []
    tokeye_pers_rows: list[dict[str, float]] = []
    tokeye_blur_rows: list[dict[str, float]] = []
    tokeye_ceil_rows: list[dict[str, float]] = []
    tokeye_1step_rows: list[dict[str, float]] = []

    for rec in shot_records:
        dec_seeds = rec["decoded_seeds"]
        if not dec_seeds:
            continue
        dec0 = dec_seeds[0]
        if modality not in dec0.get("mirnov", {}):
            continue
        k0 = int(rec["k0"])
        n_f = int(dec0["n_frames"])
        live_mask = rec.get("live_mask")
        if live_mask is not None:
            lm = np.asarray(live_mask, dtype=bool)[:n_f]
            pred_idx = np.flatnonzero(lm[k0:n_f]) + k0
        else:
            pred_idx = np.arange(k0, n_f, dtype=np.int64)
        if pred_idx.size < 1:
            continue

        m0 = dec0["mirnov"][modality]
        probe_ok = np.asarray(m0["probe_ok"], dtype=bool)
        if not probe_ok.any():
            continue

        gt_s = np.asarray(m0["truth"], dtype=np.float64)[pred_idx]         # (L_i, P, F, T)
        pers_s = np.asarray(m0["persistence"], dtype=np.float64)[pred_idx]
        ceil_s = np.asarray(m0.get("ceiling", m0["truth"]), dtype=np.float64)[pred_idx]
        seed_preds = np.stack(
            [np.asarray(d["mirnov"][modality]["rollout"], dtype=np.float64)[pred_idx] for d in dec_seeds],
            axis=0,
        )  # (K, L_i, P, F, T)
        med_idx = select_medoid_seed(seed_preds[:, :, probe_ok])
        roll_s = seed_preds[med_idx]
        ens_mean_s = np.mean(seed_preds, axis=0)

        gt_per_shot.append(gt_s)
        roll_per_shot.append(roll_s)
        ens_mean_per_shot.append(ens_mean_s)
        pers_per_shot.append(pers_s)
        ens_per_shot.append(seed_preds)
        pok_per_shot.append(probe_ok)

        if rec.get("onestep_mirnov") and modality in rec["onestep_mirnov"]:
            onestep_per_shot.append(
                np.asarray(rec["onestep_mirnov"][modality], dtype=np.float64)[pred_idx]
            )

        if tokeye_model is not None and gt_s.shape[0] * gt_s.shape[-1] >= 16:
            ok_idx = np.flatnonzero(probe_ok)
            f_bins = gt_s.shape[-2]

            def _cat_probes(arr_l: np.ndarray) -> np.ndarray:
                sub = arr_l[:, ok_idx, :, :]
                return np.transpose(sub, (1, 2, 0, 3)).reshape(ok_idx.size, f_bins, -1)

            t_cat = _cat_probes(gt_s)
            tokeye_roll_rows.append(
                tokeye25.mode_agreement_25ms(
                    tokeye_model, t_cat, _cat_probes(roll_s), is_log10=True, has_dc=False, device=str(device)
                )
            )
            tokeye_ens_mean_rows.append(
                tokeye25.mode_agreement_25ms(
                    tokeye_model, t_cat, _cat_probes(ens_mean_s), is_log10=True, has_dc=False, device=str(device)
                )
            )
            tokeye_pers_rows.append(
                tokeye25.mode_agreement_25ms(
                    tokeye_model, t_cat, _cat_probes(pers_s), is_log10=True, has_dc=False, device=str(device)
                )
            )
            tokeye_ceil_rows.append(
                tokeye25.mode_agreement_25ms(
                    tokeye_model, t_cat, _cat_probes(ceil_s), is_log10=True, has_dc=False, device=str(device)
                )
            )
            if run_sanity:
                blur_s = spectral_metrics.blur_gt_2d(gt_s, ksize=9, passes=2)
                tokeye_blur_rows.append(
                    tokeye25.mode_agreement_25ms(
                        tokeye_model, t_cat, _cat_probes(blur_s), is_log10=True, has_dc=False, device=str(device)
                    )
                )
            if rec.get("onestep_mirnov") and modality in rec["onestep_mirnov"]:
                os_s = np.asarray(rec["onestep_mirnov"][modality], dtype=np.float64)[pred_idx]
                tokeye_1step_rows.append(
                    tokeye25.mode_agreement_25ms(
                        tokeye_model, t_cat, _cat_probes(os_s), is_log10=True, has_dc=False, device=str(device)
                    )
                )

    def _agg_tokeye(rows: Sequence[Mapping[str, float]]) -> dict[str, float]:
        out: dict[str, float] = {}
        for k in ("f1", "recall", "precision", "lit_ratio", "truth_peak_db", "other_peak_db"):
            vals = [float(r[k]) for r in rows if k in r and math.isfinite(float(r[k]))]
            out[k] = float(np.mean(vals)) if vals else float("nan")
        if "other_peak_db" in out:
            out["rollout_peak_db"] = out["other_peak_db"]
        return out

    if not gt_per_shot:
        return spectral_metrics.sanitize_json(
            {
                "n_shots": 0,
                "truncation_applied": False,
                "min_f_pred": 0,
                "max_f_pred": 0,
                "total_eval_frames": 0,
                "rollout": _agg_tokeye([]),
                "persistence": _agg_tokeye([]),
            }
        )

    lengths = [int(x.shape[0]) for x in gt_per_shot]
    total_frames = int(sum(lengths))
    n_shots = len(gt_per_shot)
    n_probes = int(gt_per_shot[0].shape[1])

    # Concatenate ALL valid frames across all shots (ZERO truncation!)
    gt_4d = np.concatenate(gt_per_shot, axis=0)               # (sum L_i, P, F, T)
    roll_4d = np.concatenate(roll_per_shot, axis=0)
    ens_mean_4d = np.concatenate(ens_mean_per_shot, axis=0)
    pers_4d = np.concatenate(pers_per_shot, axis=0)
    # Transpose each shot's (K, L_i, P, F, T) -> (L_i, K, P, F, T) and concat along frame axis
    ens_5d = np.concatenate(
        [np.transpose(e, (1, 0, 2, 3, 4)) for e in ens_per_shot], axis=0
    )  # (sum L_i, K, P, F, T)
    mask_2d = np.concatenate(
        [np.broadcast_to(pok[None, :], (L, n_probes)).copy() for pok, L in zip(pok_per_shot, lengths)],
        axis=0,
    )  # (sum L_i, P)

    if train_ref_specs is None:
        half = max(1, gt_4d.shape[0] // 2)
        train_ref_specs = gt_4d[:half]
        train_ref_masks = mask_2d[:half]

    gt_jtfs = spectral_metrics.extract_jtfs_features(gt_4d, mask=mask_2d, device=device)
    roll_jtfs = spectral_metrics.extract_jtfs_features(roll_4d, mask=mask_2d, device=device)
    ens_mean_jtfs = spectral_metrics.extract_jtfs_features(ens_mean_4d, mask=mask_2d, device=device)
    pers_jtfs = spectral_metrics.extract_jtfs_features(pers_4d, mask=mask_2d, device=device)

    def _ragged_temporal_activity(syn_list: Sequence[np.ndarray]) -> float:
        vals: list[float] = []
        for s_sh, g_sh, pok in zip(syn_list, gt_per_shot, pok_per_shot):
            if s_sh.shape[0] < 2:
                continue
            ok = np.flatnonzero(pok)
            if ok.size == 0:
                continue
            r = spectral_metrics.temporal_activity_ratio(
                g_sh[:, ok], s_sh[:, ok], frame_axis=0
            )
            if math.isfinite(r):
                vals.append(r)
        return float(np.mean(vals)) if vals else float("nan")

    def _ragged_variogram(syn_list: Sequence[np.ndarray], syn_ens_list: Sequence[np.ndarray] | None) -> dict[str, float]:
        vt_vals: list[float] = []
        vf_vals: list[float] = []
        for idx, (s_sh, g_sh, pok) in enumerate(zip(syn_list, gt_per_shot, pok_per_shot)):
            if s_sh.shape[0] < 2:
                continue
            arg = syn_ens_list[idx][None, ...] if syn_ens_list is not None else s_sh[None, ...]
            vs = spectral_metrics.variogram_scores(
                arg, g_sh[None, ...], p=0.5, freq_bands=16, mask=pok[None, :]
            )
            if math.isfinite(vs["vs_05_time"]):
                vt_vals.append(vs["vs_05_time"])
            if math.isfinite(vs["vs_05_freq"]):
                vf_vals.append(vs["vs_05_freq"])
        vt = float(np.mean(vt_vals)) if vt_vals else float("nan")
        vf = float(np.mean(vf_vals)) if vf_vals else float("nan")
        return {"vs_05": vt, "vs_05_time": vt, "vs_05_freq": vf}

    def _compute_spec_block(
        syn_list: Sequence[np.ndarray],
        syn_4d: np.ndarray,
        syn_ens_5d: np.ndarray | None,
        syn_ens_list: Sequence[np.ndarray] | None,
        syn_jtfs_feats: np.ndarray,
        tokeye_rows: Sequence[Mapping[str, float]],
    ) -> dict[str, Any]:
        fd = spectral_metrics.compute_diag_fd_with_lower_bound(
            syn_4d, gt_4d, train_ref_specs,
            mask_pred=mask_2d, mask_val=mask_2d, mask_train=train_ref_masks,
        )
        amp_spread = spectral_metrics.amplitude_spread_ratio(
            gt_4d, syn_4d, mask_obs=mask_2d, mask_syn=mask_2d
        )
        sharp_2d = spectral_metrics.sharpness_2d_ratio(
            gt_4d, syn_4d, mask_obs=mask_2d, mask_syn=mask_2d
        )
        t_act = _ragged_temporal_activity(syn_list)
        crps = spectral_metrics.multiscale_pooled_crps_and_spread_skill(
            syn_ens_5d if syn_ens_5d is not None else syn_4d,
            gt_4d,
            pool_hw=(16, 16),
            mask=mask_2d,
        )
        vs = _ragged_variogram(syn_list, syn_ens_list)
        kad_prdc = spectral_metrics.jtfs_kad_and_prdc(gt_jtfs, syn_jtfs_feats, alpha=100.0, k=5)
        lead = _ragged_lead_time_curves(
            syn_list, gt_per_shot, pok_per_shot, ens_list=syn_ens_list
        )
        tok = _agg_tokeye(tokeye_rows)

        # Overall NRMSE across all valid frames & healthy probes
        valid_gt = gt_4d[mask_2d]
        valid_sy = syn_4d[mask_2d]
        fin = np.isfinite(valid_gt) & np.isfinite(valid_sy)
        if fin.any():
            sd_gt = float(np.std(valid_gt[fin]))
            rmse_all = math.sqrt(float(np.mean((valid_sy[fin] - valid_gt[fin]) ** 2)))
            nrmse_all = float(rmse_all / sd_gt) if sd_gt > 1e-12 else float("nan")
        else:
            rmse_all, nrmse_all = float("nan"), float("nan")

        # Energy score and rank histogram over valid frames when multi-seed ensemble available
        es_val = float("nan")
        rh_w = float("nan")
        if syn_ens_5d is not None and syn_ens_5d.shape[1] >= 2:
            # Select valid (frame, probe) items -> (N_items, K, F, T)
            e_items = syn_ens_5d.transpose(0, 2, 1, 3, 4)[mask_2d]  # (M_valid, K, F, T)
            g_items = gt_4d[mask_2d]                                # (M_valid, F, T)
            if e_items.shape[0] > 0:
                es_val = float(
                    mse_critique_metrics.energy_score(e_items, g_items, beta=1.0, batched=True)
                )
                rh_w = float(
                    mse_critique_metrics.rank_histogram(e_items, g_items, ensemble_axis=1)[
                        "wasserstein_uniform"
                    ]
                )

        # Horizon-binned metrics [0-100ms, 100-250ms, 250-500ms]
        horizon_bins: dict[str, dict[str, Any]] = {}
        for bname, f_lo, f_hi in _horizon_frame_slices(dt_frame_s):
            b_gt: list[np.ndarray] = []
            b_sy: list[np.ndarray] = []
            b_mk: list[np.ndarray] = []
            n_sh_bin = 0
            for s_sh, g_sh, pok in zip(syn_list, gt_per_shot, pok_per_shot):
                hi_eff = min(f_hi, g_sh.shape[0])
                if hi_eff <= f_lo:
                    continue
                n_sh_bin += 1
                b_gt.append(g_sh[f_lo:hi_eff])
                b_sy.append(s_sh[f_lo:hi_eff])
                b_mk.append(np.broadcast_to(pok[None, :], (hi_eff - f_lo, n_probes)).copy())
            if b_gt:
                bg = np.concatenate(b_gt, axis=0)
                bs = np.concatenate(b_sy, axis=0)
                bm = np.concatenate(b_mk, axis=0)
                vg = bg[bm]
                vs_arr = bs[bm]
                bfin = np.isfinite(vg) & np.isfinite(vs_arr)
                b_sd = float(np.std(vg[bfin])) if bfin.any() else float("nan")
                b_nrmse = (
                    float(math.sqrt(float(np.mean((vs_arr[bfin] - vg[bfin]) ** 2))) / b_sd)
                    if (bfin.any() and math.isfinite(b_sd) and b_sd > 1e-12)
                    else float("nan")
                )
                horizon_bins[bname] = {
                    "n_shots": n_sh_bin,
                    "n_frames": int(bg.shape[0]),
                    "nrmse": b_nrmse,
                    "sharpness_2d_ratio": spectral_metrics.sharpness_2d_ratio(
                        bg, bs, mask_obs=bm, mask_syn=bm
                    ),
                    "amplitude_spread_ratio": spectral_metrics.amplitude_spread_ratio(
                        bg, bs, mask_obs=bm, mask_syn=bm
                    ),
                    "diag_fd": spectral_metrics.diag_log_fas_fd(
                        bg, bs, mask_obs=bm, mask_syn=bm
                    ),
                }
            else:
                horizon_bins[bname] = {"n_shots": 0, "n_frames": 0}

        return {
            **tok,
            **fd,
            "rmse": rmse_all,
            "nrmse": nrmse_all,
            "amplitude_spread_ratio": amp_spread,
            "sharpness_2d_ratio": sharp_2d,
            "temporal_activity": t_act,
            **crps,
            "energy_score": es_val,
            "rank_wasserstein": rh_w,
            **vs,
            **kad_prdc,
            **lead,
            "horizon_bins": horizon_bins,
        }

    roll_sec = _compute_spec_block(
        roll_per_shot, roll_4d, ens_5d, ens_per_shot, roll_jtfs, tokeye_roll_rows
    )
    ens_mean_sec = _compute_spec_block(
        ens_mean_per_shot, ens_mean_4d, None, None, ens_mean_jtfs, tokeye_ens_mean_rows
    )
    pers_sec = _compute_spec_block(
        pers_per_shot, pers_4d, None, None, pers_jtfs, tokeye_pers_rows
    )

    # Proof 1 ensemble convergence on pooled valid (frame, probe) items
    k_ens = int(ens_5d.shape[1])
    ens_conv = None
    if k_ens >= 2:
        e_valid = ens_5d.transpose(0, 2, 1, 3, 4)[mask_2d]  # (M_valid, K, F, T)
        g_valid = gt_4d[mask_2d]                             # (M_valid, F, T)
        if e_valid.shape[0] > 0:
            # Transpose to (K, M_valid, F, T) for Proof 1
            ens_conv = mse_critique_metrics.compute_ensemble_convergence_and_blur(
                np.transpose(e_valid, (1, 0, 2, 3)),
                g_valid,
                k_values=tuple(k for k in (1, 2, 4, 8, 16) if k <= k_ens),
                modality="mirnov",
                is_log10=True,
                n_subsets=16,
            )

    out_doc: dict[str, Any] = {
        "n_shots": n_shots,
        "truncation_applied": False,
        "min_f_pred": int(min(lengths)),
        "max_f_pred": int(max(lengths)),
        "total_eval_frames": total_frames,
        "shot_pred_lengths": lengths,
        "diag_fd_lower_bound": roll_sec["diag_fd_lower_bound"],
        "rollout": roll_sec,
        "ensemble_mean": ens_mean_sec,
        "persistence": pers_sec,
        "ceiling": _agg_tokeye(tokeye_ceil_rows),
        "ensemble_convergence": ens_conv,
    }

    if onestep_per_shot and len(onestep_per_shot) == n_shots:
        os_4d = np.concatenate(onestep_per_shot, axis=0)
        os_jtfs = spectral_metrics.extract_jtfs_features(os_4d, mask=mask_2d, device=device)
        out_doc["onestep"] = _compute_spec_block(
            onestep_per_shot, os_4d, None, None, os_jtfs, tokeye_1step_rows
        )

    if run_sanity:
        if n_shots >= 2:
            half_sh = n_shots // 2
            a_4d = np.concatenate(gt_per_shot[:half_sh], axis=0)
            b_4d = np.concatenate(gt_per_shot[half_sh:], axis=0)
            ma = np.concatenate(
                [np.broadcast_to(pok[None, :], (L, n_probes)).copy() for pok, L in zip(pok_per_shot[:half_sh], lengths[:half_sh])],
                axis=0,
            )
            mb = np.concatenate(
                [np.broadcast_to(pok[None, :], (L, n_probes)).copy() for pok, L in zip(pok_per_shot[half_sh:], lengths[half_sh:])],
                axis=0,
            )
            fa = spectral_metrics.extract_jtfs_features(a_4d, mask=ma, device=device)
            fb = spectral_metrics.extract_jtfs_features(b_4d, mask=mb, device=device)
            out_doc["real_split_ab"] = {
                "diag_fd": spectral_metrics.diag_log_fas_fd(a_4d, b_4d, mask_obs=ma, mask_syn=mb),
                "amplitude_spread_ratio": spectral_metrics.amplitude_spread_ratio(a_4d, b_4d, mask_obs=ma, mask_syn=mb),
                "sharpness_2d_ratio": spectral_metrics.sharpness_2d_ratio(a_4d, b_4d, mask_obs=ma, mask_syn=mb),
                **spectral_metrics.jtfs_kad_and_prdc(fa, fb, alpha=100.0, k=5),
            }
        else:
            out_doc["real_split_ab"] = {"diag_fd": 0.0, "jtfs_kad": 0.0}

        blur_list = [spectral_metrics.blur_gt_2d(g, ksize=9, passes=2) for g in gt_per_shot]
        blur_4d = np.concatenate(blur_list, axis=0)
        blur_jtfs = spectral_metrics.extract_jtfs_features(blur_4d, mask=mask_2d, device=device)
        out_doc["blurred_gt"] = _compute_spec_block(
            blur_list, blur_4d, None, None, blur_jtfs, tokeye_blur_rows
        )

        shuf_list = [
            spectral_metrics.time_shuffle_gt(g, frame_axis=0, seed=idx)
            for idx, g in enumerate(gt_per_shot)
        ]
        shuf_4d = np.concatenate(shuf_list, axis=0)
        shuf_jtfs = spectral_metrics.extract_jtfs_features(shuf_4d, mask=mask_2d, device=device)
        out_doc["time_shuffled_gt"] = _compute_spec_block(
            shuf_list, shuf_4d, None, None, shuf_jtfs, []
        )

    return spectral_metrics.sanitize_json(out_doc)


def _blur_1d_gaussian(arr: np.ndarray, sigma: float = 25.0) -> np.ndarray:
    """Smooth 1D waveforms along last axis to form the FastTS Blurred-GT sanity control."""
    return ndimage.gaussian_filter1d(np.asarray(arr, dtype=np.float64), sigma=float(sigma), axis=-1, mode="nearest")


def score_fastts_cohort_v3(
    shot_records: Sequence[Mapping[str, Any]],
    *,
    fs: float = impulse_metrics.MAST_FASTTS_FS,
    dt_frame_s: float = DT_FRAME_S,
    run_sanity: bool = True,
) -> dict[str, Any]:
    """Evaluate 50 kHz D-alpha & SXR across FULL variable-length shots & ALL K seeds (NO truncation)."""
    out: dict[str, Any] = {}
    for mod in timebase.FASTTS_MODALITIES:
        per_shot_v3: list[dict[str, float]] = []
        per_shot_ens_mean: list[dict[str, float]] = []
        per_shot_pers: list[dict[str, float]] = []
        per_shot_blur: list[dict[str, float]] = []

        crps_raw_list: list[float] = []
        crps_max_list: list[float] = []
        es_list: list[float] = []
        ssr_list: list[float] = []
        rh_w_list: list[float] = []
        lengths: list[int] = []
        horizon_acc: dict[str, dict[str, list[float]]] = {
            bname: {"burst_timing_f1": [], "amp_p99_ratio": [], "nrmse": []}
            for bname, _, _ in _horizon_frame_slices(dt_frame_s)
        }
        subich_single_feff: list[float] = []
        subich_mean_feff: list[float] = []

        for rec in shot_records:
            dec_seeds = rec["decoded_seeds"]
            if not dec_seeds or mod not in dec_seeds[0].get("fastts", {}):
                continue
            dec0 = dec_seeds[0]
            k0 = int(rec["k0"])
            n_f = int(dec0["n_frames"])
            live_mask = rec.get("live_mask")
            if live_mask is not None:
                lm = np.asarray(live_mask, dtype=bool)[:n_f]
                pred_idx = np.flatnonzero(lm[k0:n_f]) + k0
            else:
                pred_idx = np.arange(k0, n_f, dtype=np.int64)
            if pred_idx.size < 1:
                continue

            f0 = dec0["fastts"][mod]
            h_idx = np.asarray(f0.get("healthy_idx", np.arange(f0["truth"].shape[1])), dtype=np.int64)
            if h_idx.size == 0:
                continue

            def _clean_cat(arr_fcw: np.ndarray) -> np.ndarray:
                sub = np.asarray(arr_fcw, dtype=np.float64)[pred_idx][:, h_idx, :]  # (L_i, C_h, W)
                if not np.isfinite(sub).all():
                    med = float(np.nanmedian(sub)) if np.isfinite(sub).any() else 0.0
                    sub = np.where(np.isfinite(sub), sub, med)
                return np.transpose(sub, (1, 0, 2)).reshape(h_idx.size, -1)

            gt_cat = _clean_cat(f0["truth"])               # (C_h, L_i * W)
            pers_cat = _clean_cat(f0["persistence"])
            seed_cats = np.stack([_clean_cat(d["fastts"][mod]["rollout"]) for d in dec_seeds], axis=0)  # (K, C_h, T_i)
            med_idx = select_medoid_seed(seed_cats)
            roll_cat = seed_cats[med_idx]
            ens_mean_cat = np.mean(seed_cats, axis=0)
            lengths.append(int(pred_idx.size))

            def _eval_one(pred_2d: np.ndarray) -> dict[str, float]:
                imp = impulse_metrics.evaluate_impulse_suite(pred_2d, gt_cat, fs=fs)
                inter = impulse_metrics.intermittency_agreement(pred_2d, gt_cat)
                sd_gt = float(np.std(gt_cat))
                nrmse = (
                    float(math.sqrt(float(np.mean((pred_2d - gt_cat) ** 2))) / sd_gt)
                    if sd_gt > 1e-12
                    else float("nan")
                )
                return {
                    **imp,
                    "flatness_f4_log10_mae": float(inter["flatness_f4_log10_mae"]),
                    "flatness_f4_mean_ratio": float(inter["flatness_f4_mean_ratio"]),
                    "pred_short_lag_flatness": float(inter["pred_short_lag_flatness"]),
                    "truth_short_lag_flatness": float(inter["truth_short_lag_flatness"]),
                    "nrmse": nrmse,
                }

            per_shot_v3.append(_eval_one(roll_cat))
            per_shot_ens_mean.append(_eval_one(ens_mean_cat))
            per_shot_pers.append(_eval_one(pers_cat))
            if run_sanity:
                per_shot_blur.append(_eval_one(_blur_1d_gaussian(gt_cat, sigma=25.0)))

            # Probabilistic calibration across ALL K seeds
            if seed_cats.shape[0] >= 2:
                m_crps = mse_critique_metrics.multiscale_fair_crps(
                    seed_cats, gt_cat, scales=(1, 4, 16), ensemble_axis=0, pool_axes=(1,)
                )
                crps_raw_list.append(float(m_crps["crps_raw"]))
                crps_max_list.append(float(m_crps["crps_max_mean"]))
                es_list.append(
                    float(mse_critique_metrics.energy_score(seed_cats, gt_cat, beta=1.0, batched=False))
                )
                ss = mse_critique_metrics.spread_skill_vs_lead(
                    seed_cats, gt_cat, time_axis=1
                )
                if math.isfinite(ss["mean_spread_skill_ratio"]):
                    ssr_list.append(float(ss["mean_spread_skill_ratio"]))
                rh = mse_critique_metrics.rank_histogram(seed_cats, gt_cat, ensemble_axis=0)
                if math.isfinite(rh["wasserstein_uniform"]):
                    rh_w_list.append(float(rh["wasserstein_uniform"]))

            # Subich effective resolution (single sample vs ensemble mean)
            if gt_cat.shape[-1] >= 64:
                s1 = mse_critique_metrics.compute_subich_spectral_coherence(roll_cat, gt_cat, mode="1d", fs=fs)
                sm = mse_critique_metrics.compute_subich_spectral_coherence(ens_mean_cat, gt_cat, mode="1d", fs=fs)
                if math.isfinite(s1["f_eff_fraction"]):
                    subich_single_feff.append(float(s1["f_eff_fraction"]))
                if math.isfinite(sm["f_eff_fraction"]):
                    subich_mean_feff.append(float(sm["f_eff_fraction"]))

            # Horizon bins [0-100ms, 100-250ms, 250-500ms]
            spf = int(f0["truth"].shape[-1])
            for bname, f_lo, f_hi in _horizon_frame_slices(dt_frame_s):
                hi_eff = min(f_hi, int(pred_idx.size))
                if hi_eff <= f_lo:
                    continue
                s0, s1_i = f_lo * spf, hi_eff * spf
                g_b = gt_cat[:, s0:s1_i]
                p_b = roll_cat[:, s0:s1_i]
                if g_b.shape[-1] < 16:
                    continue
                bt = impulse_metrics.burst_timing_f1(p_b, g_b, fs=fs)
                pq = impulse_metrics.peak_amplitude_quantile_match(p_b, g_b, fs=fs)
                sd_b = float(np.std(g_b))
                nrmse_b = (
                    float(math.sqrt(float(np.mean((p_b - g_b) ** 2))) / sd_b)
                    if sd_b > 1e-12
                    else float("nan")
                )
                horizon_acc[bname]["burst_timing_f1"].append(float(bt["burst_timing_f1"]))
                horizon_acc[bname]["amp_p99_ratio"].append(float(pq["amp_p99_ratio"]))
                horizon_acc[bname]["nrmse"].append(nrmse_b)

        def _agg_rows(rows: Sequence[Mapping[str, float]]) -> dict[str, Any]:
            if not rows:
                return {}
            agg: dict[str, Any] = {}
            for k in rows[0]:
                vals = [float(r[k]) for r in rows if k in r and math.isfinite(float(r[k]))]
                agg[k] = float(np.mean(vals)) if vals else float("nan")
            if "burst_timing_f1" in rows[0]:
                agg["burst_timing_f1_ci"] = mse_critique_metrics.bootstrap_ci(
                    [float(r["burst_timing_f1"]) for r in rows], n_boot=400
                )
            return agg

        if not per_shot_v3:
            out[mod] = {
                "n_shots": 0,
                "truncation_applied": False,
                "v3": {},
                "ensemble_mean": {},
                "persistence": {},
            }
            continue

        hb_out = {
            bname: {
                "n_shots": len(d["nrmse"]),
                **{
                    k: float(np.nanmean(v)) if any(math.isfinite(x) for x in v) else float("nan")
                    for k, v in d.items()
                },
            }
            for bname, d in horizon_acc.items()
        }

        out[mod] = {
            "n_shots": len(per_shot_v3),
            "truncation_applied": False,
            "min_f_pred": int(min(lengths)),
            "max_f_pred": int(max(lengths)),
            "total_eval_frames": int(sum(lengths)),
            "v3": _agg_rows(per_shot_v3),
            "ensemble_mean": _agg_rows(per_shot_ens_mean),
            "persistence": _agg_rows(per_shot_pers),
            "blurred_gt": _agg_rows(per_shot_blur) if run_sanity else None,
            "probabilistic": {
                "crps_raw": float(np.nanmean(crps_raw_list)) if crps_raw_list else float("nan"),
                "crps_max_mean": float(np.nanmean(crps_max_list)) if crps_max_list else float("nan"),
                "energy_score": float(np.nanmean(es_list)) if es_list else float("nan"),
                "spread_skill_ratio": float(np.nanmean(ssr_list)) if ssr_list else float("nan"),
                "rank_wasserstein": float(np.nanmean(rh_w_list)) if rh_w_list else float("nan"),
            },
            "subich_f_eff_fraction": {
                "single_sample": float(np.nanmean(subich_single_feff)) if subich_single_feff else float("nan"),
                "ensemble_mean": float(np.nanmean(subich_mean_feff)) if subich_mean_feff else float("nan"),
            },
            "horizon_bins": hb_out,
        }
    return spectral_metrics.sanitize_json(out)


def score_slow_and_actuators_cohort_v3(
    shot_records: Sequence[Mapping[str, Any]],
    *,
    section_key: str = "slow",
    signal_stds: Mapping[str, float] | None = None,
    dt_frame_s: float = DT_FRAME_S,
) -> dict[str, Any]:
    """Score all 29 slow signals (or ``actuators_out``) across ALL K seeds & horizon bins."""
    stds = dict(_default_signal_stds())
    if signal_stds is not None:
        for k, v in signal_stds.items():
            if v is not None and math.isfinite(float(v)) and float(v) > 0.0:
                stds[str(k)] = float(v)

    single_per_sig: dict[str, list[float]] = {}
    ens_mean_per_sig: dict[str, list[float]] = {}
    pers_per_sig: dict[str, list[float]] = {}
    crps_per_sig: dict[str, list[float]] = {}
    es_per_sig: dict[str, list[float]] = {}
    ssr_per_sig: dict[str, list[float]] = {}
    rh_w_per_sig: dict[str, list[float]] = {}
    horizon_per_bin: dict[str, dict[str, list[float]]] = {
        bname: {} for bname, _, _ in _horizon_frame_slices(dt_frame_s)
    }

    for rec in shot_records:
        dec_seeds = rec["decoded_seeds"]
        if not dec_seeds:
            continue
        dec0 = dec_seeds[0]
        sec0 = dec0.get(section_key)
        if not isinstance(sec0, Mapping) or "truth" not in sec0 or "rollout" not in sec0:
            continue
        k0 = int(rec["k0"])
        n_f = int(dec0["n_frames"])
        live_mask = rec.get("live_mask")
        lm = np.asarray(live_mask, dtype=bool)[:n_f] if live_mask is not None else np.ones(n_f, dtype=bool)
        fi_map = sec0.get("frame_idx", {})

        for sig, t_full in sec0["truth"].items():
            if sig not in sec0["rollout"]:
                continue
            t_arr = np.asarray(t_full, dtype=np.float64)
            # Gather all K seeds
            seed_arrs = [
                np.asarray(d[section_key]["rollout"][sig], dtype=np.float64)
                for d in dec_seeds
                if isinstance(d.get(section_key), Mapping) and sig in d[section_key].get("rollout", {})
            ]
            if not seed_arrs:
                continue
            p_stack = np.stack(seed_arrs, axis=0)  # (K, *shape)
            p_pers = (
                np.asarray(sec0["persistence"][sig], dtype=np.float64)
                if "persistence" in sec0 and sig in sec0["persistence"]
                else None
            )

            fi = fi_map.get(sig)
            if fi is not None and len(fi) == t_arr.shape[-1]:
                fi_arr = np.asarray(fi, dtype=np.int64)
                in_live = (fi_arr >= k0) & (fi_arr < n_f) & lm[np.clip(fi_arr, 0, n_f - 1)]
                t_pred = t_arr[..., in_live]
                p_pred = p_stack[..., in_live]
                pe_pred = p_pers[..., in_live] if p_pers is not None else None
                rel_fi = fi_arr[in_live] - k0
            else:
                lo = int(round(k0 * (t_arr.shape[-1] / max(n_f, 1))))
                t_pred = t_arr[..., lo:]
                p_pred = p_stack[..., lo:]
                pe_pred = p_pers[..., lo:] if p_pers is not None else None
                rel_fi = np.linspace(0, max(n_f - k0 - 1, 0), t_pred.shape[-1]).astype(np.int64)

            if t_pred.size == 0:
                continue
            fin = np.isfinite(t_pred) & np.isfinite(p_pred).all(axis=0)
            if not fin.any():
                continue

            denom = stds.get(sig, float("nan"))
            if not (math.isfinite(denom) and denom > 0.0):
                denom = float(np.std(t_pred[fin]))
            if not (math.isfinite(denom) and denom > 0.0):
                continue

            # Single-sample NRMSE averaged across seeds (unbiased estimate of 1-sample NRMSE)
            s_nrmses = [
                float(math.sqrt(float(np.mean((p_pred[k][fin] - t_pred[fin]) ** 2))) / denom)
                for k in range(p_pred.shape[0])
            ]
            single_per_sig.setdefault(sig, []).append(float(np.mean(s_nrmses)))

            # Physical-space ensemble mean NRMSE
            ens_mean = np.mean(p_pred, axis=0)
            em_nrmse = float(math.sqrt(float(np.mean((ens_mean[fin] - t_pred[fin]) ** 2))) / denom)
            ens_mean_per_sig.setdefault(sig, []).append(em_nrmse)

            if pe_pred is not None:
                fin_p = fin & np.isfinite(pe_pred)
                if fin_p.any():
                    pers_per_sig.setdefault(sig, []).append(
                        float(math.sqrt(float(np.mean((pe_pred[fin_p] - t_pred[fin_p]) ** 2))) / denom)
                    )

            # Probabilistic calibration when K >= 2
            if p_pred.shape[0] >= 2:
                crps_v = float(mse_critique_metrics.fair_crps(p_pred / denom, t_pred / denom, ensemble_axis=0))
                if math.isfinite(crps_v):
                    crps_per_sig.setdefault(sig, []).append(crps_v)
                es_v = float(
                    mse_critique_metrics.energy_score(p_pred / denom, t_pred / denom, beta=1.0, batched=False)
                )
                if math.isfinite(es_v):
                    es_per_sig.setdefault(sig, []).append(es_v)
                ss = mse_critique_metrics.spread_skill_vs_lead(p_pred, t_pred, time_axis=-1)
                if math.isfinite(ss["mean_spread_skill_ratio"]):
                    ssr_per_sig.setdefault(sig, []).append(float(ss["mean_spread_skill_ratio"]))
                rh = mse_critique_metrics.rank_histogram(p_pred, t_pred, ensemble_axis=0)
                if math.isfinite(rh["wasserstein_uniform"]):
                    rh_w_per_sig.setdefault(sig, []).append(float(rh["wasserstein_uniform"]))

            # Horizon bins [0-100ms, 100-250ms, 250-500ms]
            for bname, f_lo, f_hi in _horizon_frame_slices(dt_frame_s):
                bm = (rel_fi >= f_lo) & (rel_fi < f_hi)
                if not bm.any():
                    continue
                tb = t_pred[..., bm]
                pb = p_pred[0][..., bm]
                bfin = np.isfinite(tb) & np.isfinite(pb)
                if bfin.any():
                    bn = float(math.sqrt(float(np.mean((pb[bfin] - tb[bfin]) ** 2))) / denom)
                    horizon_per_bin[bname].setdefault(sig, []).append(bn)

    per_sig_single = {s: float(np.median(v)) for s, v in sorted(single_per_sig.items()) if v}
    per_sig_ens = {s: float(np.median(v)) for s, v in sorted(ens_mean_per_sig.items()) if v}
    per_sig_pers = {s: float(np.median(v)) for s, v in sorted(pers_per_sig.items()) if v}
    med_single = float(np.median(list(per_sig_single.values()))) if per_sig_single else float("nan")
    med_ens = float(np.median(list(per_sig_ens.values()))) if per_sig_ens else float("nan")
    med_pers = float(np.median(list(per_sig_pers.values()))) if per_sig_pers else float("nan")

    horizon_bins: dict[str, dict[str, Any]] = {}
    for bname, sig_map in horizon_per_bin.items():
        b_meds = {s: float(np.median(v)) for s, v in sig_map.items() if v}
        horizon_bins[bname] = {
            "n_signals": len(b_meds),
            "median_nrmse": float(np.median(list(b_meds.values()))) if b_meds else float("nan"),
        }

    return spectral_metrics.sanitize_json(
        {
            "n_signals": len(per_sig_single),
            "median_nrmse": med_single,
            "median_nrmse_ci": mse_critique_metrics.bootstrap_ci(list(per_sig_single.values()), stat="median", n_boot=500),
            "ensemble_mean_median_nrmse": med_ens,
            "persistence_median_nrmse": med_pers,
            "per_signal": per_sig_single,
            "per_signal_ensemble_mean": per_sig_ens,
            "probabilistic": {
                "median_crps_norm": float(np.median([np.median(v) for v in crps_per_sig.values()])) if crps_per_sig else float("nan"),
                "median_energy_score_norm": float(np.median([np.median(v) for v in es_per_sig.values()])) if es_per_sig else float("nan"),
                "median_spread_skill_ratio": float(np.median([np.median(v) for v in ssr_per_sig.values()])) if ssr_per_sig else float("nan"),
                "median_rank_wasserstein": float(np.median([np.median(v) for v in rh_w_per_sig.values()])) if rh_w_per_sig else float("nan"),
            },
            "horizon_bins": horizon_bins,
        }
    )


def score_camera_cohort_v3(
    shot_records: Sequence[Mapping[str, Any]],
    *,
    dt_frame_s: float = DT_FRAME_S,
    fs_dalpha: float = impulse_metrics.MAST_FASTTS_FS,
    run_sanity: bool = True,
) -> dict[str, Any]:
    """Evaluate camera video across ALL valid live frames (ZERO truncation) with FWD, STREAM-T, PSD & D-alpha coherence."""
    truth_list: list[np.ndarray] = []
    roll_list: list[np.ndarray] = []
    ens_mean_list: list[np.ndarray] = []
    pers_list: list[np.ndarray] = []
    valid_list: list[np.ndarray] = []
    crps_list: list[float] = []
    ssr_list: list[float] = []
    coh_pred_r: list[float] = []
    coh_truth_r: list[float] = []
    lengths: list[int] = []

    for rec in shot_records:
        dec_seeds = rec["decoded_seeds"]
        if not dec_seeds:
            continue
        dec0 = dec_seeds[0]
        cam0 = dec0.get("camera")
        if not isinstance(cam0, Mapping) or not bool(cam0.get("present", True)):
            continue
        k0 = int(rec["k0"])
        n_f = int(dec0["n_frames"])
        live_mask = rec.get("live_mask")
        if live_mask is not None:
            lm = np.asarray(live_mask, dtype=bool)[:n_f]
            pred_idx = np.flatnonzero(lm[k0:n_f]) + k0
        else:
            pred_idx = np.arange(k0, n_f, dtype=np.int64)
        if pred_idx.size < 2:
            continue

        # Prefer log-brightness u when present (smoother dynamic range), else linear counts
        key_t = "truth_u" if "truth_u" in cam0 else "truth"
        key_r = "rollout_u" if "rollout_u" in cam0 else "rollout"

        gt_c = np.asarray(cam0[key_t], dtype=np.float64)[pred_idx]
        fv = (
            np.asarray(cam0["frame_valid"], dtype=bool)[pred_idx]
            if "frame_valid" in cam0
            else np.isfinite(gt_c).all(axis=(1, 2))
        )
        if int(fv.sum()) < 2:
            continue

        seed_cams = np.stack(
            [np.asarray(d["camera"][key_r], dtype=np.float64)[pred_idx] for d in dec_seeds if isinstance(d.get("camera"), Mapping)],
            axis=0,
        )  # (K, L_i, H, W)
        med_idx = select_medoid_seed(seed_cams[:, fv])
        roll_c = seed_cams[med_idx]
        ens_mean_c = np.mean(seed_cams, axis=0)
        # Persistence holds last seed frame
        last_seed_f = max(0, k0 - 1)
        pers_frame = np.asarray(cam0[key_t], dtype=np.float64)[last_seed_f]
        pers_c = np.broadcast_to(pers_frame[None, :, :], gt_c.shape).copy()

        truth_list.append(gt_c)
        roll_list.append(roll_c)
        ens_mean_list.append(ens_mean_c)
        pers_list.append(pers_c)
        valid_list.append(fv)
        lengths.append(int(pred_idx.size))

        if seed_cams.shape[0] >= 2:
            crps_v = float(mse_critique_metrics.fair_crps(seed_cams[:, fv], gt_c[fv], ensemble_axis=0))
            if math.isfinite(crps_v):
                crps_list.append(crps_v)
            ss = mse_critique_metrics.spread_skill_vs_lead(seed_cams, gt_c, time_axis=0, mask=fv[:, None, None])
            if math.isfinite(ss["mean_spread_skill_ratio"]):
                ssr_list.append(float(ss["mean_spread_skill_ratio"]))

        # Cross-modal Camera <-> D-alpha coherence on this shot
        if "dalpha" in dec0.get("fastts", {}):
            da_pred = np.asarray(dec_seeds[med_idx]["fastts"]["dalpha"]["rollout"], dtype=np.float64)[pred_idx]
            da_truth = np.asarray(dec0["fastts"]["dalpha"]["truth"], dtype=np.float64)[pred_idx]
            coh = camera_metrics.camera_dalpha_coherence(
                roll_c,
                da_pred,
                valid_mask=fv,
                dt_frame_s=dt_frame_s,
                fs=fs_dalpha,
                truth_camera_frames=gt_c,
                truth_dalpha_wave=da_truth,
            )
            if math.isfinite(coh["cam_dalpha_env_pearson"]):
                coh_pred_r.append(float(coh["cam_dalpha_env_pearson"]))
            if math.isfinite(coh.get("truth_cam_dalpha_env_pearson", float("nan"))):
                coh_truth_r.append(float(coh["truth_cam_dalpha_env_pearson"]))

    if not truth_list:
        return spectral_metrics.sanitize_json(
            {
                "n_shots": 0,
                "truncation_applied": False,
                "rollout": None,
            }
        )

    # Pad ragged videos to max_L with valid_mask=False so ZERO frames are truncated!
    max_l = max(lengths)
    h, w = truth_list[0].shape[1], truth_list[0].shape[2]

    def _pad_stack(lst: Sequence[np.ndarray]) -> np.ndarray:
        out_arr = np.full((len(lst), max_l, h, w), np.nan, dtype=np.float64)
        for i, a in enumerate(lst):
            out_arr[i, : a.shape[0]] = a
        return out_arr

    def _pad_mask(mlst: Sequence[np.ndarray]) -> np.ndarray:
        out_m = np.zeros((len(mlst), max_l), dtype=bool)
        for i, m in enumerate(mlst):
            out_m[i, : m.shape[0]] = m
        return out_m

    gt_pad = _pad_stack(truth_list)
    roll_pad = _pad_stack(roll_list)
    ens_mean_pad = _pad_stack(ens_mean_list)
    pers_pad = _pad_stack(pers_list)
    vm_pad = _pad_mask(valid_list)

    roll_suite = camera_metrics.evaluate_camera_suite(
        roll_pad, gt_pad, valid_mask=vm_pad, dt_frame_s=dt_frame_s, fs_dalpha=fs_dalpha
    )
    if coh_pred_r:
        roll_suite["cam_dalpha_env_pearson"] = float(np.mean(coh_pred_r))
    if coh_truth_r:
        roll_suite["truth_cam_dalpha_env_pearson"] = float(np.mean(coh_truth_r))
    if crps_list:
        roll_suite["crps_raw"] = float(np.mean(crps_list))
    if ssr_list:
        roll_suite["spread_skill_ratio"] = float(np.mean(ssr_list))

    ens_mean_suite = camera_metrics.evaluate_camera_suite(
        ens_mean_pad, gt_pad, valid_mask=vm_pad, dt_frame_s=dt_frame_s, fs_dalpha=fs_dalpha
    )
    pers_suite = camera_metrics.evaluate_camera_suite(
        pers_pad, gt_pad, valid_mask=vm_pad, dt_frame_s=dt_frame_s, fs_dalpha=fs_dalpha
    )

    blur_suite = None
    if run_sanity:
        blur_pad = np.full_like(gt_pad, np.nan)
        for i, g in enumerate(truth_list):
            blur_pad[i, : g.shape[0]] = spectral_metrics.blur_gt_2d(g, ksize=9, passes=2)
        blur_suite = camera_metrics.evaluate_camera_suite(
            blur_pad, gt_pad, valid_mask=vm_pad, dt_frame_s=dt_frame_s, fs_dalpha=fs_dalpha
        )

    # Horizon-binned camera PSNR/SSIM/HF sharpness
    horizon_bins: dict[str, dict[str, Any]] = {}
    for bname, f_lo, f_hi in _horizon_frame_slices(dt_frame_s):
        hi_eff = min(f_hi, max_l)
        if hi_eff <= f_lo or not vm_pad[:, f_lo:hi_eff].any():
            horizon_bins[bname] = {"n_valid_frames": 0}
            continue
        ps_b = camera_metrics.camera_psnr_ssim(
            roll_pad[:, f_lo:hi_eff], gt_pad[:, f_lo:hi_eff], valid_mask=vm_pad[:, f_lo:hi_eff]
        )
        psd_b = camera_metrics.spatial_radial_psd_metrics(
            roll_pad[:, f_lo:hi_eff], gt_pad[:, f_lo:hi_eff], valid_mask=vm_pad[:, f_lo:hi_eff]
        )
        horizon_bins[bname] = {
            "n_valid_frames": ps_b["n_valid_frames"],
            "psnr_db": ps_b["psnr_db"],
            "ssim": ps_b["ssim"],
            "hf_sharpness_ratio": psd_b["hf_sharpness_ratio"],
        }

    return spectral_metrics.sanitize_json(
        {
            "n_shots": len(truth_list),
            "truncation_applied": False,
            "min_f_pred": int(min(lengths)),
            "max_f_pred": int(max(lengths)),
            "total_valid_frames": int(vm_pad.sum()),
            "rollout": roll_suite,
            "ensemble_mean": ens_mean_suite,
            "persistence": pers_suite,
            "blurred_gt": blur_suite,
            "horizon_bins": horizon_bins,
        }
    )


# ---------------------------------------------------------------------------
# Counterfactual Actuator Controllability Scorecard
# ---------------------------------------------------------------------------


def apply_counterfactual_intervention(
    act_tensor: torch.Tensor | np.ndarray,
    intervention: str,
    t_cut_frame: int,
    *,
    act_mu: np.ndarray | Sequence[float] | None = None,
    act_sd: np.ndarray | Sequence[float] | None = None,
) -> torch.Tensor:
    """Apply an exact physical-unit counterfactual actuator edit for ``t >= t_cut_frame``.

    Supported interventions:
      - ``"nbi_off"``:       Set NBI power channels ``[0, 1, 2, 3]`` to physical ``0.0``.
      - ``"nbi_boost"``:     Scale NBI power channels by ``+50%`` (or ``+0.5 std`` if zero).
      - ``"gas_puff_up"``:   Add ``+1.0 std`` to gas injection totals ``[5, 6, 7]`` & active valves.
      - ``"ip_ramp_down"``:  Scale ``pulse_schedule/i_plasma`` (index ``46``) by ``0.8`` (``-20%``).
    """
    is_tensor = isinstance(act_tensor, torch.Tensor)
    t_in = act_tensor.detach().clone().float() if is_tensor else torch.as_tensor(act_tensor, dtype=torch.float32).clone()
    if t_in.ndim != 2 or t_in.shape[1] < 2 * act_v3.D_ACT:
        raise ValueError(
            f"Expected actuator tensor (F, {2 * act_v3.D_ACT}), got {tuple(t_in.shape)}"
        )
    d = act_v3.D_ACT
    n_f = int(t_in.shape[0])
    cut = max(0, min(int(t_cut_frame), n_f))
    if cut >= n_f or intervention == "real":
        return t_in

    mu = (
        np.asarray(act_mu, dtype=np.float64)
        if act_mu is not None
        else np.zeros(d, dtype=np.float64)
    )
    sd = (
        np.asarray(act_sd, dtype=np.float64)
        if act_sd is not None
        else np.ones(d, dtype=np.float64)
    )
    sd_safe = np.where(np.isfinite(sd) & (sd > 1e-12), sd, 1.0)
    mu_safe = np.where(np.isfinite(mu), mu, 0.0)

    vals = t_in[cut:, :d].cpu().numpy().astype(np.float64)
    valid = t_in[cut:, d : 2 * d].cpu().numpy().astype(np.float64)

    if intervention == "nbi_off":
        for idx in _NBI_ACT_INDICES:
            # Physical 0.0 -> z = (0 - mu) / sd
            vals[:, idx] = (0.0 - mu_safe[idx]) / sd_safe[idx]
            valid[:, idx] = 1.0
    elif intervention == "nbi_boost":
        for idx in _NBI_ACT_INDICES:
            phys = vals[:, idx] * sd_safe[idx] + mu_safe[idx]
            phys_pos = np.maximum(phys, 0.0)
            # +50% boost; if NBI was off/tiny (< 0.05*sd), add +0.5*sd so boost is strictly positive
            boosted = np.where(
                phys_pos > 0.05 * sd_safe[idx],
                1.5 * phys_pos,
                phys_pos + 0.5 * sd_safe[idx],
            )
            vals[:, idx] = (boosted - mu_safe[idx]) / sd_safe[idx]
            valid[:, idx] = 1.0
    elif intervention == "gas_puff_up":
        for idx in _GAS_TOTAL_INDICES:
            vals[:, idx] = vals[:, idx] + 1.0
            valid[:, idx] = 1.0
        # Also boost currently active gas valves (or Group-5 primary valves if none active)
        valve_valid = valid[:, _GAS_VALVE_SLICE] > 0.5
        if valve_valid.any():
            v_slice = vals[:, _GAS_VALVE_SLICE]
            v_slice[valve_valid] += 1.0
            vals[:, _GAS_VALVE_SLICE] = v_slice
        else:
            for g5_idx in act_v3.GROUP5_VALVE_INDICES:
                vals[:, g5_idx] = vals[:, g5_idx] + 1.0
                valid[:, g5_idx] = 1.0
    elif intervention == "ip_ramp_down":
        idx = _IP_SCHED_INDEX
        phys = vals[:, idx] * sd_safe[idx] + mu_safe[idx]
        # -20% Ip schedule (preserving sign of plasma current)
        ramped = 0.8 * phys
        vals[:, idx] = (ramped - mu_safe[idx]) / sd_safe[idx]
        valid[:, idx] = 1.0
    else:
        raise ValueError(
            f"Unknown counterfactual intervention {intervention!r}; expected one of "
            f"{sorted(COUNTERFACTUAL_EXPECTATIONS)}"
        )

    t_in[cut:, :d] = torch.from_numpy(vals.astype(np.float32)).to(t_in.device)
    t_in[cut:, d : 2 * d] = torch.from_numpy(valid.astype(np.float32)).to(t_in.device)
    return t_in


def _extract_counterfactual_observable_mean(dec: Mapping[str, Any], obs_name: str, t_cut: int) -> float:
    """Extract post-intervention scalar summary of observable ``obs_name`` from a decoded rollout."""
    n_f = int(dec.get("n_frames", 0))
    if n_f <= t_cut:
        return float("nan")

    if obs_name == "sxr":
        vals: list[float] = []
        for mod in ("sxr_upper", "sxr_lower"):
            ent = dec.get("fastts", {}).get(mod)
            if isinstance(ent, Mapping) and "rollout" in ent:
                h_idx = ent.get("healthy_idx")
                arr = np.asarray(ent["rollout"], dtype=np.float64)[t_cut:n_f]
                if h_idx is not None and len(h_idx) > 0:
                    arr = arr[:, h_idx, :]
                fin = arr[np.isfinite(arr)]
                if fin.size > 0:
                    vals.append(float(np.mean(fin)))
        return float(np.mean(vals)) if vals else float("nan")

    if obs_name == "dalpha":
        ent = dec.get("fastts", {}).get("dalpha")
        if isinstance(ent, Mapping) and "rollout" in ent:
            arr = np.asarray(ent["rollout"], dtype=np.float64)[t_cut:n_f]
            fin = arr[np.isfinite(arr)]
            return float(np.mean(fin)) if fin.size > 0 else float("nan")
        return float("nan")

    if obs_name == "mirnov":
        vals = []
        for mod in ("mirnov_omv", "mirnov_cc"):
            ent = dec.get("mirnov", {}).get(mod)
            if isinstance(ent, Mapping) and "rollout" in ent:
                arr = np.asarray(ent["rollout"], dtype=np.float64)[t_cut:n_f]
                pok = ent.get("probe_ok")
                if pok is not None and np.asarray(pok, dtype=bool).any():
                    arr = arr[:, np.asarray(pok, dtype=bool)]
                fin = arr[np.isfinite(arr)]
                if fin.size > 0:
                    vals.append(float(np.mean(fin)))
        return float(np.mean(vals)) if vals else float("nan")

    # Slow or actuators_out signal
    for sec_key in ("slow", "actuators_out"):
        sec = dec.get(sec_key)
        if not isinstance(sec, Mapping) or obs_name not in sec.get("rollout", {}):
            continue
        arr = np.asarray(sec["rollout"][obs_name], dtype=np.float64)
        fi = sec.get("frame_idx", {}).get(obs_name)
        if fi is not None and len(fi) == arr.shape[-1]:
            fi_a = np.asarray(fi, dtype=np.int64)
            sub = arr[..., (fi_a >= t_cut) & (fi_a < n_f)]
        else:
            lo = int(round(t_cut * (arr.shape[-1] / max(n_f, 1))))
            sub = arr[..., lo:]
        fin = sub[np.isfinite(sub)]
        if fin.size > 0:
            return float(np.mean(fin))
    return float("nan")


def score_counterfactual_pairs(
    baseline_by_shot: Mapping[int, Mapping[str, Any]],
    interventions_by_name: Mapping[str, Mapping[int, Mapping[str, Any]]],
    *,
    t_cut_frame: int = K0_SEED_DEFAULT,
    edited_act_targets: Mapping[str, Mapping[int, float]] | None = None,
) -> dict[str, Any]:
    """Score paired baseline vs counterfactual rollouts across shots & interventions.

    Computes for each intervention and each expected physical observable:
      - ``correct_sign_frac``: fraction of shots with physically expected delta sign
      - ``median_delta``, ``mean_delta``, ``cohens_d``, and bootstrap 95% CI
      - ``actuators_out`` tracking fidelity (sign agreement & correlation with edited actuator)
      - Overall ``controllability_score`` across all expected physical checks.
    """
    per_intervention: dict[str, Any] = {}
    all_sign_fracs: list[float] = []

    for interv, expected_map in COUNTERFACTUAL_EXPECTATIONS.items():
        cf_map = interventions_by_name.get(interv, {})
        shared_shots = sorted(set(baseline_by_shot.keys()) & set(cf_map.keys()))
        obs_results: dict[str, Any] = {}

        for obs_name, exp_sign in expected_map.items():
            deltas: list[float] = []
            for sh in shared_shots:
                v_base = _extract_counterfactual_observable_mean(baseline_by_shot[sh], obs_name, t_cut_frame)
                v_cf = _extract_counterfactual_observable_mean(cf_map[sh], obs_name, t_cut_frame)
                if math.isfinite(v_base) and math.isfinite(v_cf):
                    deltas.append(float(v_cf - v_base))

            if deltas:
                d_arr = np.asarray(deltas, dtype=np.float64)
                correct = (d_arr * float(exp_sign)) > 0.0
                sign_frac = float(np.mean(correct))
                mean_d = float(np.mean(d_arr))
                med_d = float(np.median(d_arr))
                sd_d = float(np.std(d_arr, ddof=1)) if d_arr.size >= 2 else float("nan")
                cohens_d = (
                    float(mean_d / sd_d)
                    if (math.isfinite(sd_d) and sd_d > 1e-12)
                    else (float(np.sign(mean_d)) * float("inf") if abs(mean_d) > 1e-12 else 0.0)
                )
                if not math.isfinite(cohens_d):
                    cohens_d = float(np.sign(mean_d) * 10.0)
                all_sign_fracs.append(sign_frac)
                obs_results[obs_name] = {
                    "expected_sign": int(exp_sign),
                    "n_shots": int(d_arr.size),
                    "correct_sign_frac": sign_frac,
                    "median_delta": med_d,
                    "mean_delta": mean_d,
                    "cohens_d": cohens_d,
                    "delta_ci": mse_critique_metrics.bootstrap_ci(d_arr, n_boot=400),
                }
            else:
                obs_results[obs_name] = {
                    "expected_sign": int(exp_sign),
                    "n_shots": 0,
                    "correct_sign_frac": float("nan"),
                    "median_delta": float("nan"),
                    "mean_delta": float("nan"),
                    "cohens_d": float("nan"),
                }

        # Actuators-out tracking fidelity check
        act_check: dict[str, Any] = {}
        if interv in _COUNTERFACTUAL_ACTUATOR_OUT_CHECK:
            act_sig, act_sign = _COUNTERFACTUAL_ACTUATOR_OUT_CHECK[interv]
            act_deltas: list[float] = []
            pred_vals: list[float] = []
            targ_vals: list[float] = []
            for sh in shared_shots:
                vb = _extract_counterfactual_observable_mean(baseline_by_shot[sh], act_sig, t_cut_frame)
                vc = _extract_counterfactual_observable_mean(cf_map[sh], act_sig, t_cut_frame)
                if math.isfinite(vb) and math.isfinite(vc):
                    act_deltas.append(float(vc - vb))
                    if edited_act_targets and interv in edited_act_targets and sh in edited_act_targets[interv]:
                        pred_vals.append(vc)
                        targ_vals.append(float(edited_act_targets[interv][sh]))
            if act_deltas:
                ad = np.asarray(act_deltas, dtype=np.float64)
                act_check = {
                    "signal": act_sig,
                    "expected_sign": int(act_sign),
                    "n_shots": int(ad.size),
                    "tracking_sign_frac": float(np.mean((ad * float(act_sign)) > 0.0)),
                    "median_delta": float(np.median(ad)),
                }
                if len(pred_vals) >= 3 and float(np.std(pred_vals)) > 1e-12 and float(np.std(targ_vals)) > 1e-12:
                    act_check["tracking_corr"] = float(np.corrcoef(pred_vals, targ_vals)[0, 1])

        interv_signs = [
            float(v["correct_sign_frac"])
            for v in obs_results.values()
            if math.isfinite(float(v["correct_sign_frac"]))
        ]
        per_intervention[interv] = {
            "n_shots": len(shared_shots),
            "mean_correct_sign_frac": float(np.mean(interv_signs)) if interv_signs else float("nan"),
            "observables": obs_results,
            "actuators_out_tracking": act_check,
        }

    return spectral_metrics.sanitize_json(
        {
            "t_cut_frame": int(t_cut_frame),
            "controllability_score": float(np.mean(all_sign_fracs)) if all_sign_fracs else float("nan"),
            "interventions": per_intervention,
        }
    )


# ---------------------------------------------------------------------------
# Live v3 Bundle, Multi-Seed Rollout, Cohort Eval & Checkpoint Selection
# ---------------------------------------------------------------------------


@dataclass
class V3EvalBundle:
    """Loaded IGNITE MAST v3 dynamics model, codecs, stats, splits, and optional TokEye/camera."""

    ckpt_path: Path
    cache_dir: Path
    codecs_dir: Path
    cache_v1_dir: Path
    device: torch.device
    model: dynamics_v3.IGNITEv3Model
    cfg: dynamics_v3.IGNITEv3Config
    step: int
    manifest: dict[str, Any]
    splits: dict[str, list[int]]
    presence: dict[str, dict[str, bool]]
    act_stats: act_v3.ActuatorStatsV3 | None
    spectro_codecs: dict[str, Any]
    fastts_codecs: dict[str, Any]
    fixed_bundle: Any | None
    v1_stats: dict[str, Any]
    signal_stds: dict[str, float]
    camera_codec: Any | None = None
    camera_fit: Any | None = None
    camera_frames_dir: Path | None = None
    tokeye_model: Any | None = None
    tokeye_audit: dict[str, dict[int, dict[str, Any]]] | None = None
    zarr_root: Path = Path("/models/mast/fairmast/level2")


def _resolve_device(spec: str | torch.device | None) -> torch.device:
    if isinstance(spec, torch.device):
        return spec
    if spec is None or str(spec) == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return torch.device(spec)


def curate_eval_val_cohort_v3(
    cache_dir: Path | str = DEFAULT_CACHE_DIR,
    *,
    n_shots: int = 24,
    min_live: int = 40,
    seed: int = 0,
    prefer_hero: bool = True,
) -> list[int]:
    """Select a diverse held-out ``val`` cohort strictly disjoint from ``splits['test']``."""
    cdir = Path(cache_dir)
    splits = json.loads((cdir / "splits.json").read_text(encoding="utf-8"))
    val_set = {int(s) for s in splits["val"]}
    test_set = {int(s) for s in splits["test"]}
    assert val_set.isdisjoint(test_set)

    live_end_p = cdir / "live_end.json"
    live_end = json.loads(live_end_p.read_text(encoding="utf-8")) if live_end_p.is_file() else {}
    pres_p = cdir / "presence.json"
    if not pres_p.is_file():
        pres_p = cdir / "_presence.json"
    pres_doc = json.loads(pres_p.read_text(encoding="utf-8")) if pres_p.is_file() else {}
    pres = pres_doc.get("presence", pres_doc)

    cached_val = sorted(s for s in val_set if (cdir / f"{s}.pt").is_file())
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
        n_live = int(round(float(t_end) / DT_FRAME_S)) if t_end is not None else 120
        if n_live >= int(min_live) and bool(p_info.get("mirnov_omv", True)) and bool(p_info.get("dalpha", True)):
            candidates.append(s)

    rng = np.random.default_rng(int(seed))
    rng.shuffle(candidates)
    # Prioritize shots that have BOTH camera_rgb and mirnov_cc
    with_cam = [
        s for s in candidates
        if bool(pres.get(str(s), {}).get("camera_rgb", False))
        and bool(pres.get(str(s), {}).get("mirnov_cc", False))
    ]
    rest = [s for s in candidates if s not in set(with_cam)]
    for s in with_cam + rest:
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


def load_v3_model_and_codecs(
    ckpt_path: Path | str,
    *,
    cache_dir: Path | str = DEFAULT_CACHE_DIR,
    codecs_dir: Path | str = DEFAULT_CODECS_DIR,
    cache_v1_dir: Path | str = timebase.CACHE_V1_DEFAULT,
    device: str | torch.device | None = "auto",
    load_tokeye: bool = True,
    load_camera: bool = True,
) -> V3EvalBundle:
    """Load an ``IGNITEv3Model`` checkpoint and all v3 5 ms Phase-A & fixed codecs."""
    ckpt = Path(ckpt_path)
    cdir = Path(cache_dir)
    kdir = Path(codecs_dir)
    v1_dir = Path(cache_v1_dir)
    dev = _resolve_device(device)

    model, cfg, ckpt_doc = dynamics_v3.load_v3_checkpoint(ckpt, device=dev)
    model.eval()
    step = int(ckpt_doc.get("step", 0))

    manifest = dynamics_v3.load_v3_manifest(cdir) if (cdir / "_codec_manifest.json").is_file() else {}
    splits_p = cdir / "splits.json"
    if splits_p.is_file():
        splits = {k: [int(s) for s in v] for k, v in json.loads(splits_p.read_text(encoding="utf-8")).items()}
    else:
        splits = {"train": [], "val": [], "test": []}

    pres_p = cdir / "presence.json"
    if not pres_p.is_file():
        pres_p = cdir / "_presence.json"
    if pres_p.is_file():
        pdoc = json.loads(pres_p.read_text(encoding="utf-8"))
        presence = pdoc.get("presence", pdoc)
    else:
        presence = {}

    act_stats = None
    for cand_a in (kdir / "actuator_stats_v3.json", kdir / "actuator_stats_v3.npz", cdir / "actuator_stats_v3.json"):
        if cand_a.is_file():
            act_stats = act_v3.ActuatorStatsV3.load(cand_a)
            break

    # Lazy import sibling v3 codec modules so eval_v3 stays cleanly decoupled
    spectro_codecs: dict[str, Any] = {}
    fastts_codecs: dict[str, Any] = {}
    fixed_bundle: Any | None = None
    try:
        from . import phase_a_codecs as v3_pa

        for mod in timebase.MIRNOV_MODALITIES:
            c_path = manifest.get("modalities", {}).get(mod, {}).get("ckpt_path")
            if c_path and Path(c_path).is_file():
                spectro_codecs[mod] = v3_pa.load_spectro_v3_checkpoint(c_path, device=dev)
        for mod in timebase.FASTTS_MODALITIES:
            c_path = manifest.get("modalities", {}).get(mod, {}).get("ckpt_path")
            if c_path and Path(c_path).is_file():
                fastts_codecs[mod] = v3_pa.load_fastts_v3_checkpoint(c_path, device=dev)
    except ImportError:
        pass

    try:
        from . import fixed_codecs as v3_fc

        for fc_cand in (kdir / "fixed_codecs", kdir):
            if (fc_cand / "fixed_codecs_v3.json").is_file() and (fc_cand / "fixed_codecs_v3.npz").is_file():
                fixed_bundle = v3_fc.FixedCodecBundleV3.load(fc_cand)
                break
    except Exception:
        pass

    from .. import transform

    v1_stats = transform.load_stats(v1_dir / "stats.npz") if (v1_dir / "stats.npz").is_file() else {}
    signal_stds = _default_signal_stds()

    cam_codec = cam_fit = cam_frames_dir = None
    if load_camera:
        try:
            from ..port import camera as port_camera
            from ..v2 import camera_align

            cam_ckpt = Path(manifest.get("camera_codec_path", camera_align.CAMERA_CODEC_CKPT_DEFAULT))
            cam_fit_dir = Path(manifest.get("camera_fit_path", camera_align.CAMERA_FIT_DIR_DEFAULT))
            cam_frames_dir = Path(manifest.get("camera_frames_dir", camera_align.CAMERA_FRAMES_DIR_DEFAULT))
            if cam_ckpt.is_file() and cam_fit_dir.is_dir():
                cam_codec, _ = camera_align.load_camera_codec(cam_ckpt, device=dev)
                cam_fit = port_camera.load_camera_fit(cam_fit_dir)
        except Exception:
            pass

    tokeye_model = None
    tokeye_audit: dict[str, dict[int, dict[str, Any]]] = {}
    try:
        from ..v2 import phase_a_codecs as v2_pa

        tokeye_audit = v2_pa.load_tokeye_audit(v2_pa.DEFAULT_TOKEYE_SCORES_DIR)
        if load_tokeye and v2_pa.DEFAULT_TOKEYE_CKPT.is_file():
            from labeler.events.unet import load_unet

            tokeye_model = load_unet(str(v2_pa.DEFAULT_TOKEYE_CKPT), device=str(dev)).eval()
    except Exception:
        pass

    return V3EvalBundle(
        ckpt_path=ckpt,
        cache_dir=cdir,
        codecs_dir=kdir,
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
        camera_codec=cam_codec,
        camera_fit=cam_fit,
        camera_frames_dir=cam_frames_dir,
        tokeye_model=tokeye_model,
        tokeye_audit=tokeye_audit,
    )


def rollout_v3_shot(
    bundle: V3EvalBundle,
    shot: int | str,
    *,
    k0: int = K0_SEED_DEFAULT,
    horizon: int = EVAL_ROLLOUT_FRAMES,
    n_seeds: int = DEFAULT_K_EVAL,
    seed_base: int = 0,
    temperature: float = 1.0,
    gumbel: float | Mapping[str, float] = 3.0,
    cfg_scale: float = 1.0,
    intervention: str = "real",
    t_cut_frame: int | None = None,
    split: str = "val",
    allow_sealed_test: bool = False,
    sealed_log_path: Path | str = DEFAULT_SEALED_TEST_LOG,
) -> dict[str, Any]:
    """Run K-seed autoregressive rollout on one cached v3 shot using ``HistoryCacheV3`` + ``forbid_missing=True``."""
    shot_id = int(shot)
    if shot_id in set(bundle.splits.get("test", ())):
        check_sealed_test_guard(
            "test",
            allow_sealed_test=allow_sealed_test,
            eval_key=f"rollout_shot_{shot_id}",
            sealed_log_path=sealed_log_path,
        )
    elif split == "test":
        check_sealed_test_guard(
            split, allow_sealed_test=allow_sealed_test, sealed_log_path=sealed_log_path
        )

    entry = torch.load(bundle.cache_dir / f"{shot_id}.pt", map_location="cpu", weights_only=False)
    n_k0 = int(k0)
    n_avail = int(entry["n_frames"])
    n_live = int(entry.get("n_live", n_avail))
    n_frames = min(n_k0 + int(horizon), n_avail, n_live, MAX_EVAL_FRAMES)
    if n_frames <= n_k0:
        raise ValueError(f"Shot {shot_id} has n_frames={n_frames} <= k0={n_k0}")

    dev = bundle.device
    gt_codes = {m.name: entry["codes"][m.name][:n_frames].long().cpu() for m in bundle.cfg.modalities}
    raw_soft = entry.get("soft_hi_weight", {})
    gt_soft = {
        m.name: raw_soft[m.name][:n_frames].float().cpu()
        for m in bundle.cfg.modalities
        if m.ordered_soft and m.name in raw_soft
    }

    seed_codes = {m: c[:n_k0].unsqueeze(0).to(dev) for m, c in gt_codes.items()}
    seed_soft = {m: w[:n_k0].unsqueeze(0).to(dev) for m, w in gt_soft.items()} or None

    raw_acts = entry["actuators"][:n_frames].float()
    cut = int(t_cut_frame) if t_cut_frame is not None else n_k0
    if intervention != "real":
        edited_acts = apply_counterfactual_intervention(
            raw_acts,
            intervention,
            cut,
            act_mu=bundle.act_stats.mu if bundle.act_stats is not None else None,
            act_sd=bundle.act_stats.sd if bundle.act_stats is not None else None,
        )
    else:
        edited_acts = raw_acts
    acts_t = edited_acts.unsqueeze(0).to(dev)

    n_pred = n_frames - n_k0
    res = bundle.model.rollout_samples(
        seed_codes,
        acts_t,
        n_predict=n_pred,
        n_seeds=int(n_seeds),
        seed_base=int(seed_base),
        temperature=float(temperature),
        gumbel=gumbel,
        cfg_scale=float(cfg_scale),
        forbid_missing=True,
        history_cache=True,
        return_ordered_probs=True,
        seed_soft_hi_weight=seed_soft,
    )

    pred_codes_seeds = [
        {m: res.codes[m][k, 0, :n_frames].long().cpu() for m in gt_codes}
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

    return {
        "shot": shot_id,
        "k0": n_k0,
        "n_frames": n_frames,
        "n_live": n_live,
        "horizon": n_pred,
        "t0_s": float(entry.get("t0_s", 0.0)),
        "dt_s": float(entry.get("dt_s", DT_FRAME_S)),
        "live_mask": live_mask,
        "present": present,
        "gt_codes": gt_codes,
        "gt_soft": gt_soft,
        "pred_codes_seeds": pred_codes_seeds,
        "ordered_probs": (
            {m: p[:, 0, :n_frames].float().cpu() for m, p in res.ordered_probs.items()}
            if res.ordered_probs is not None
            else None
        ),
        "actuators_edited": edited_acts,
        "intervention": str(intervention),
        "step": int(bundle.step),
    }


def decode_v3_seed_to_physical(
    rollout_res: Mapping[str, Any],
    seed_idx: int,
    bundle: V3EvalBundle,
    *,
    load_camera: bool = True,
) -> dict[str, Any]:
    """Decode one seed of a v3 rollout across all 13 modalities to physical units."""
    shot_id = int(rollout_res["shot"])
    k0 = int(rollout_res["k0"])
    n_f = int(rollout_res["n_frames"])
    t0 = float(rollout_res.get("t0_s", 0.0))
    present = dict(rollout_res.get("present", {}))
    gt_codes = {m: c[:n_f] for m, c in rollout_res["gt_codes"].items()}
    pred_codes = {m: c[:n_f] for m, c in rollout_res["pred_codes_seeds"][seed_idx].items()}
    pers_codes = {
        m: torch.cat([c[:k0], c[k0 - 1 : k0].expand(n_f - k0, -1)], dim=0)
        for m, c in gt_codes.items()
    }

    gt_soft = rollout_res.get("gt_soft") or {}

    def _decode_flat_chunked_safe(codec: Any, codes_f: torch.Tensor, chunk: int = 24) -> np.ndarray:
        if hasattr(codec, "decode_codes"):
            with torch.no_grad():
                return codec.decode_codes(codes_f.to(bundle.device)).float().cpu().numpy()
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=r".*torch\.jit\.script.*is deprecated.*", category=FutureWarning)
            from ... import eval_dynamics as ev

        return ev.decode_flat_chunked(codec, codes_f.long(), bundle.device, chunk=chunk)

    mirnov_out: dict[str, dict[str, Any]] = {}
    for mod in timebase.MIRNOV_MODALITIES:
        if mod in bundle.spectro_codecs and mod in gt_codes and bool(present.get(mod, True)):
            codec_entry = bundle.spectro_codecs[mod]
            codec = codec_entry[0] if isinstance(codec_entry, tuple) else codec_entry
            cfg_m = codec_entry[1] if isinstance(codec_entry, tuple) and len(codec_entry) > 1 else None
            ceil_raw = _decode_flat_chunked_safe(codec, gt_codes[mod])
            roll_raw = _decode_flat_chunked_safe(codec, pred_codes[mod])
            pers_raw = _decode_flat_chunked_safe(codec, pers_codes[mod])
            if cfg_m is not None:
                from ..v2 import phase_a_codecs as v2_pa

                ceil_lp = v2_pa.destandardize_mirnov_to_log10(ceil_raw, cfg_m)
                roll_lp = v2_pa.destandardize_mirnov_to_log10(roll_raw, cfg_m)
                pers_lp = v2_pa.destandardize_mirnov_to_log10(pers_raw, cfg_m)
            else:
                ceil_lp, roll_lp, pers_lp = ceil_raw, roll_raw, pers_raw
            audit_info = (bundle.tokeye_audit or {}).get(mod, {}).get(int(shot_id))
            probe_ok = np.asarray(
                audit_info.get("probe_ok", [True] * ceil_lp.shape[1]) if audit_info else [True] * ceil_lp.shape[1],
                dtype=bool,
            )[: ceil_lp.shape[1]]
            mirnov_out[mod] = {
                "truth": ceil_lp,
                "ceiling": ceil_lp,
                "rollout": roll_lp,
                "persistence": pers_lp,
                "probe_ok": probe_ok,
            }

    fastts_out: dict[str, dict[str, Any]] = {}
    for mod in timebase.FASTTS_MODALITIES:
        if mod in bundle.fastts_codecs and mod in gt_codes and bool(present.get(mod, True)):
            codec_entry = bundle.fastts_codecs[mod]
            codec = codec_entry[0] if isinstance(codec_entry, tuple) else codec_entry
            ceil_std = _decode_flat_chunked_safe(codec, gt_codes[mod])
            roll_std = _decode_flat_chunked_safe(codec, pred_codes[mod])
            pers_std = _decode_flat_chunked_safe(codec, pers_codes[mod])
            try:
                from .. import transform
                from . import fastts_data_v3

                sig_name, _ = fastts_data_v3.FASTTS_SIGNALS[mod]
                st = bundle.v1_stats.get(sig_name)

                def _to_phys_3d(arr: np.ndarray) -> np.ndarray:
                    if st is None:
                        return arr
                    nf_a, nc_a, nt_a = arr.shape
                    flat = arr.transpose(1, 0, 2).reshape(nc_a, nf_a * nt_a)
                    return transform.to_physical(flat, st).reshape(nc_a, nf_a, nt_a).transpose(1, 0, 2)

                ceil_w = _to_phys_3d(ceil_std)
                roll_w = _to_phys_3d(roll_std)
                pers_w = _to_phys_3d(pers_std)
                live_ch = fastts_data_v3.compute_shot_channel_liveness(ceil_w, None, mod)
                h_idx = np.flatnonzero(live_ch)
                if h_idx.size == 0:
                    h_idx = np.arange(ceil_w.shape[1], dtype=np.int64)
            except Exception:
                ceil_w, roll_w, pers_w = ceil_std, roll_std, pers_std
                h_idx = np.arange(ceil_w.shape[1], dtype=np.int64)
            fastts_out[mod] = {
                "truth": ceil_w,
                "ceiling": ceil_w,
                "rollout": roll_w,
                "persistence": pers_w,
                "healthy_idx": h_idx,
            }

    slow_block: dict[str, Any] = {"truth": {}, "ceiling": {}, "rollout": {}, "persistence": {}, "frame_idx": {}}
    act_out_block: dict[str, Any] | None = None
    if bundle.fixed_bundle is not None:
        slow_gt_mods = {g: gt_codes[g] for g in _SLOW_GROUP_MODALITIES if g in gt_codes}
        slow_gt_soft = {g: gt_soft[g][:n_f] for g in _SLOW_GROUP_MODALITIES if g in gt_soft}
        slow_pred_mods = {g: pred_codes[g] for g in _SLOW_GROUP_MODALITIES if g in pred_codes}
        slow_pers_mods = {g: pers_codes[g] for g in _SLOW_GROUP_MODALITIES if g in pers_codes}
        if len(slow_gt_soft) == len(slow_gt_mods) and hasattr(bundle.fixed_bundle, "decode_soft_to_signals"):
            gt_s = bundle.fixed_bundle.decode_soft_to_signals(slow_gt_mods, slow_gt_soft, n_frames=n_f)
        else:
            gt_s = bundle.fixed_bundle.decode_to_signals(slow_gt_mods, n_frames=n_f)
        pr_s = bundle.fixed_bundle.decode_to_signals(slow_pred_mods, n_frames=n_f)
        pe_s = bundle.fixed_bundle.decode_to_signals(slow_pers_mods, n_frames=n_f)
        slow_block["truth"] = gt_s
        slow_block["ceiling"] = gt_s
        slow_block["rollout"] = pr_s
        slow_block["persistence"] = pe_s
        slow_block["frame_idx"] = {
            sig: np.repeat(np.arange(n_f, dtype=np.int64), max(1, arr.shape[-1] // max(n_f, 1)))[: arr.shape[-1]]
            for sig, arr in gt_s.items()
        }

        if "actuators_out" in gt_codes and "actuators_out" in getattr(bundle.fixed_bundle, "codecs", {}):
            ao_codec = bundle.fixed_bundle.codecs["actuators_out"]
            if "actuators_out" in gt_soft and hasattr(ao_codec, "decode_soft_pair"):
                gt_a = ao_codec.decode_soft_pair(gt_codes["actuators_out"], gt_soft["actuators_out"][:n_f], n_frames=n_f)
            else:
                gt_a = ao_codec.decode_codes(gt_codes["actuators_out"], n_frames=n_f)
            pr_a = ao_codec.decode_codes(pred_codes["actuators_out"], n_frames=n_f)
            pe_a = ao_codec.decode_codes(pers_codes["actuators_out"], n_frames=n_f)
            act_fi = {
                sig: np.repeat(np.arange(n_f, dtype=np.int64), max(1, arr.shape[-1] // max(n_f, 1)))[: arr.shape[-1]]
                for sig, arr in gt_a.items()
            }
            act_out_block = {"truth": gt_a, "ceiling": gt_a, "rollout": pr_a, "persistence": pe_a, "frame_idx": act_fi}

    cam_out: dict[str, Any] | None = None
    if (
        load_camera
        and bundle.camera_codec is not None
        and bundle.camera_fit is not None
        and bool(present.get("camera_rgb", False))
        and "camera_rgb" in gt_codes
        and "camera_rgb_stats" in gt_codes
    ):
        from . import fixed_codecs as v3_fc

        cam_stats_codec = v3_fc.CameraStatsCodecV3.from_camera_fit(bundle.camera_fit)

        def _decode_cam_with_v3_stats(
            c_codes: torch.Tensor,
            st_codes: torch.Tensor,
            st_soft: torch.Tensor | None = None,
        ) -> tuple[np.ndarray, np.ndarray]:
            if st_soft is not None:
                m_dec, s_dec = cam_stats_codec.decode_soft_pair(st_codes, st_soft[:n_f])
            else:
                m_dec, s_dec = cam_stats_codec.decode_codes(st_codes)
            c_t = c_codes.detach().cpu().long()
            codebook = int(bundle.camera_codec.codebook_size)
            valid = ((c_t >= 0) & (c_t < codebook)).all(dim=1).numpy() & np.isfinite(m_dec) & np.isfinite(s_dec)
            h, w = int(bundle.camera_codec.cfg.height), int(bundle.camera_codec.cfg.width)
            u_arr = np.full((n_f, h, w), np.nan, dtype=np.float32)
            c_arr = np.full((n_f, h, w), np.nan, dtype=np.float32)
            v_idx = np.flatnonzero(valid)
            if v_idx.size > 0:
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", message=r".*torch\.jit\.script.*is deprecated.*", category=FutureWarning)
                    from ... import eval_dynamics as ev

                z_rec = ev.decode_flat(bundle.camera_codec, c_t[torch.from_numpy(v_idx)].to(bundle.device)).float().cpu().numpy()
                scale = np.maximum(s_dec[v_idx], float(bundle.camera_fit.s_floor)).astype(np.float32)
                u_v = z_rec[:, 0, 0] * scale[:, None, None] + m_dec[v_idx].astype(np.float32)[:, None, None]
                u_arr[v_idx] = u_v
                c_arr[v_idx] = np.expm1(np.clip(u_v, -20.0, 20.0))
            return c_arr, u_arr

        c_gt, u_gt = _decode_cam_with_v3_stats(
            gt_codes["camera_rgb"], gt_codes["camera_rgb_stats"], gt_soft.get("camera_rgb_stats")
        )
        c_pr, u_pr = _decode_cam_with_v3_stats(pred_codes["camera_rgb"], pred_codes["camera_rgb_stats"])
        cam_out = {
            "present": True,
            "truth": c_gt,
            "rollout": c_pr,
            "truth_u": u_gt,
            "rollout_u": u_pr,
            "frame_valid": np.isfinite(u_gt).all(axis=(1, 2)),
            "times_s": t0 + (np.arange(n_f, dtype=np.float64) + 0.5) * DT_FRAME_S,
        }

    return {
        "shot": shot_id,
        "k0": k0,
        "n_frames": n_f,
        "t0_s": t0,
        "present": present,
        "mirnov": mirnov_out,
        "fastts": fastts_out,
        "slow": slow_block,
        "actuators_out": act_out_block,
        "camera": cam_out,
    }


def evaluate_decoded_cohort_v3(
    shot_records: Sequence[Mapping[str, Any]],
    *,
    ckpt_path: Path | str = "",
    step: int = 0,
    split: str = "val",
    seeds: Sequence[int] = (),
    inference_meta: Mapping[str, Any] | None = None,
    tokeye_model: Any | None = None,
    device: str | torch.device = "cpu",
    signal_stds: Mapping[str, float] | None = None,
    run_sanity: bool = True,
    dt_frame_s: float = DT_FRAME_S,
) -> dict[str, Any]:
    """Assemble full IGNITE MAST v3 scorecard from already-decoded multi-seed ``shot_records``.

    Separated cleanly from model loading so unit tests and offline re-scoring can
    verify zero-truncation, horizon binning, camera metrics, probabilistic calibration,
    and ``S_phys`` directly on synthetic or saved physical rollouts.
    """
    omv_doc = score_mirnov_cohort_v3(
        shot_records, "mirnov_omv", tokeye_model=tokeye_model, device=device, run_sanity=run_sanity, dt_frame_s=dt_frame_s
    )
    cc_doc = score_mirnov_cohort_v3(
        shot_records, "mirnov_cc", tokeye_model=tokeye_model, device=device, run_sanity=run_sanity, dt_frame_s=dt_frame_s
    )
    imp_doc = score_fastts_cohort_v3(
        shot_records, dt_frame_s=dt_frame_s, run_sanity=run_sanity
    )
    slow_doc = score_slow_and_actuators_cohort_v3(
        shot_records, section_key="slow", signal_stds=signal_stds, dt_frame_s=dt_frame_s
    )
    act_out_doc = score_slow_and_actuators_cohort_v3(
        shot_records, section_key="actuators_out", signal_stds=signal_stds, dt_frame_s=dt_frame_s
    )
    cam_doc = score_camera_cohort_v3(
        shot_records, dt_frame_s=dt_frame_s, run_sanity=run_sanity
    )

    scorecard: dict[str, Any] = {
        "version": "v3_5ms",
        "ckpt": str(ckpt_path),
        "step": int(step),
        "split": str(split),
        "dt_frame_s": float(dt_frame_s),
        "truncation_applied": False,
        "shots": [int(r["shot"]) for r in shot_records],
        "seeds": [int(s) for s in seeds],
        "inference": dict(inference_meta) if inference_meta else {},
        "mirnov": {"omv": omv_doc, "cc": cc_doc},
        "impulse": imp_doc,
        "slow": slow_doc,
        "actuators_out": act_out_doc if act_out_doc.get("n_signals", 0) > 0 else None,
        "camera": cam_doc if cam_doc.get("n_shots", 0) > 0 else None,
    }
    breakdown = compute_physical_selection_breakdown_v3(scorecard)
    scorecard["physical_score"] = breakdown["s_phys"]
    scorecard["physical_score_breakdown"] = breakdown
    return spectral_metrics.sanitize_json(scorecard)


def evaluate_rollout_cohort_v3(
    ckpt_path: Path | str,
    *,
    shots: Sequence[int] | None = None,
    split: str = "val",
    cache_dir: Path | str = DEFAULT_CACHE_DIR,
    codecs_dir: Path | str = DEFAULT_CODECS_DIR,
    k0: int = K0_SEED_DEFAULT,
    horizon: int = EVAL_ROLLOUT_FRAMES,
    n_seeds: int = DEFAULT_K_EVAL,
    seed_base: int = 0,
    temperature: float = 1.0,
    gumbel: float | Mapping[str, float] = 3.0,
    cfg_scale: float = 1.0,
    n_shots: int = 24,
    include_sanity: bool = True,
    load_camera: bool = True,
    allow_sealed_test: bool = False,
    sealed_log_path: Path | str = DEFAULT_SEALED_TEST_LOG,
    device: str | torch.device | None = "auto",
    bundle: V3EvalBundle | None = None,
    return_records: bool = False,
) -> dict[str, Any] | tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run full K-seed v3 cohort evaluation (500 ms, 13 modalities, zero silent truncation)."""
    ckpt_p = Path(ckpt_path)
    check_sealed_test_guard(
        split,
        allow_sealed_test=allow_sealed_test,
        eval_key="rollout_v3",
        ckpt_tag=ckpt_p.stem,
        sealed_log_path=sealed_log_path,
    )

    if bundle is None:
        bundle = load_v3_model_and_codecs(
            ckpt_p,
            cache_dir=cache_dir,
            codecs_dir=codecs_dir,
            device=device,
            load_tokeye=True,
            load_camera=load_camera,
        )

    if shots is None:
        if split == "test":
            eval_shots = [
                int(s) for s in bundle.splits["test"] if (bundle.cache_dir / f"{s}.pt").is_file()
            ][: int(n_shots)]
        else:
            eval_shots = curate_eval_val_cohort_v3(bundle.cache_dir, n_shots=n_shots)
    else:
        eval_shots = [int(s) for s in shots]

    shot_records: list[dict[str, Any]] = []
    for sh in eval_shots:
        r = rollout_v3_shot(
            bundle,
            sh,
            k0=k0,
            horizon=horizon,
            n_seeds=n_seeds,
            seed_base=seed_base,
            temperature=temperature,
            gumbel=gumbel,
            cfg_scale=cfg_scale,
            split=split,
            allow_sealed_test=allow_sealed_test,
            sealed_log_path=sealed_log_path,
        )
        decoded_seeds = [
            decode_v3_seed_to_physical(r, k, bundle, load_camera=load_camera)
            for k in range(int(n_seeds))
        ]
        shot_records.append(
            {
                "shot": sh,
                "k0": int(r["k0"]),
                "n_frames": int(r["n_frames"]),
                "t0_s": float(r["t0_s"]),
                "live_mask": r["live_mask"],
                "actuators_edited": r["actuators_edited"],
                "gt_codes": r["gt_codes"],
                "pred_codes_0": r["pred_codes_seeds"][0],
                "present": r["present"],
                "decoded_seeds": decoded_seeds,
            }
        )

    scorecard = evaluate_decoded_cohort_v3(
        shot_records,
        ckpt_path=ckpt_p.resolve() if ckpt_p.exists() else ckpt_p,
        step=bundle.step,
        split=split,
        seeds=list(range(int(seed_base), int(seed_base) + int(n_seeds))),
        inference_meta={
            "k0": int(k0),
            "horizon": int(horizon),
            "n_seeds": int(n_seeds),
            "temperature": float(temperature),
            "gumbel": gumbel if isinstance(gumbel, Mapping) else float(gumbel),
            "cfg_scale": float(cfg_scale),
            "forbid_missing": True,
            "history_cache": True,
        },
        tokeye_model=bundle.tokeye_model,
        device=bundle.device,
        signal_stds=bundle.signal_stds,
        run_sanity=include_sanity,
    )

    if split == "test":
        record_sealed_test_done(
            "rollout_v3",
            ckpt_path=str(ckpt_p),
            ckpt_tag=ckpt_p.stem,
            shots=eval_shots,
            metadata={"physical_score": scorecard["physical_score"], "step": bundle.step},
            sealed_log_path=sealed_log_path,
        )
    if return_records:
        return scorecard, shot_records
    return scorecard


def evaluate_counterfactual_control(
    ckpt_path: Path | str,
    *,
    val_shots: Sequence[int] | None = None,
    cache_dir: Path | str = DEFAULT_CACHE_DIR,
    codecs_dir: Path | str = DEFAULT_CODECS_DIR,
    n_shots: int = 24,
    k0: int = K0_SEED_DEFAULT,
    horizon: int = EVAL_ROLLOUT_FRAMES,
    t_cut_frame: int | None = None,
    n_seeds: int = 4,
    temperature: float = 1.0,
    gumbel: float | Mapping[str, float] = 3.0,
    cfg_scale: float = 1.5,
    interventions: Sequence[str] = ("nbi_off", "nbi_boost", "gas_puff_up", "ip_ramp_down"),
    device: str | torch.device | None = "auto",
    bundle: V3EvalBundle | None = None,
) -> dict[str, Any]:
    """Run paired multi-shot counterfactual actuator sweeps on ``val`` shots."""
    if bundle is None:
        bundle = load_v3_model_and_codecs(
            ckpt_path, cache_dir=cache_dir, codecs_dir=codecs_dir, device=device, load_tokeye=False, load_camera=False
        )
    shots = (
        [int(s) for s in val_shots]
        if val_shots is not None
        else curate_eval_val_cohort_v3(bundle.cache_dir, n_shots=n_shots)
    )
    test_set = set(bundle.splits.get("test", ()))
    if not set(shots).isdisjoint(test_set):
        raise PermissionError("Counterfactual actuator sweep must run strictly on val shots, never test.")

    cut = int(t_cut_frame) if t_cut_frame is not None else int(k0)
    baseline_by_shot: dict[int, dict[str, Any]] = {}
    intervs_by_name: dict[str, dict[int, dict[str, Any]]] = {str(iv): {} for iv in interventions}

    for sh in shots:
        base_r = rollout_v3_shot(
            bundle, sh, k0=k0, horizon=horizon, n_seeds=n_seeds, seed_base=0,
            temperature=temperature, gumbel=gumbel, cfg_scale=cfg_scale, intervention="real",
        )
        baseline_by_shot[sh] = decode_v3_seed_to_physical(base_r, 0, bundle, load_camera=False)
        for iv in interventions:
            cf_r = rollout_v3_shot(
                bundle, sh, k0=k0, horizon=horizon, n_seeds=n_seeds, seed_base=0,
                temperature=temperature, gumbel=gumbel, cfg_scale=cfg_scale,
                intervention=str(iv), t_cut_frame=cut,
            )
            intervs_by_name[str(iv)][sh] = decode_v3_seed_to_physical(cf_r, 0, bundle, load_camera=False)

    doc = score_counterfactual_pairs(baseline_by_shot, intervs_by_name, t_cut_frame=cut)
    doc["ckpt"] = str(ckpt_path)
    doc["step"] = int(bundle.step)
    doc["shots"] = shots
    doc["cfg_scale"] = float(cfg_scale)
    return spectral_metrics.sanitize_json(doc)


def select_best_physical_checkpoint_v3(
    run_dir: Path | str,
    *,
    val_shots: Sequence[int] | None = None,
    cache_dir: Path | str = DEFAULT_CACHE_DIR,
    codecs_dir: Path | str = DEFAULT_CODECS_DIR,
    n_shots: int = 12,
    n_seeds: int = DEFAULT_K_SELECT,
    k0: int = K0_SEED_DEFAULT,
    horizon: int = EVAL_ROLLOUT_FRAMES,
    best_alias: str | None = None,
    device: str | torch.device | None = "auto",
) -> dict[str, Any]:
    """Evaluate all ``dynamics_step*.pt`` snapshots with fast ``K=4`` seeds & fixed ``S_phys``."""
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

    bundle = load_v3_model_and_codecs(
        snaps[0][1],
        cache_dir=cache_dir,
        codecs_dir=codecs_dir,
        device=device,
        load_tokeye=True,
        load_camera=True,
    )
    shots = (
        [int(s) for s in val_shots]
        if val_shots is not None
        else curate_eval_val_cohort_v3(bundle.cache_dir, n_shots=n_shots)
    )

    snapshot_rows: list[dict[str, Any]] = []
    best_score = float("-inf")
    best_step = snaps[0][0]
    best_path = snaps[0][1]

    for step_num, ckpt_p in snaps:
        model, cfg, ckpt_doc = dynamics_v3.load_v3_checkpoint(ckpt_p, device=bundle.device)
        model.eval()
        bundle.model = model
        bundle.cfg = cfg
        bundle.step = int(ckpt_doc.get("step", step_num))
        bundle.ckpt_path = ckpt_p

        sc = evaluate_rollout_cohort_v3(
            ckpt_p,
            shots=shots,
            split="val",
            k0=k0,
            horizon=horizon,
            n_seeds=n_seeds,
            include_sanity=False,
            load_camera=True,
            bundle=bundle,
        )
        phys_score = float(sc["physical_score"])
        row = {
            "step": int(step_num),
            "ckpt": str(ckpt_p),
            "physical_score": phys_score,
            "breakdown": sc.get("physical_score_breakdown"),
            "omv_tokeye_f1": sc["mirnov"]["omv"].get("rollout", {}).get("f1"),
            "cc_tokeye_f1": sc["mirnov"]["cc"].get("rollout", {}).get("f1"),
            "dalpha_burst_f1": sc["impulse"].get("dalpha", {}).get("v3", {}).get("burst_timing_f1"),
            "slow_median_nrmse": sc["slow"].get("median_nrmse"),
            "camera_fwd": (sc["camera"].get("rollout") or {}).get("fwd") if isinstance(sc.get("camera"), Mapping) else None,
        }
        snapshot_rows.append(row)
        if phys_score > best_score:
            best_score = phys_score
            best_step = int(step_num)
            best_path = ckpt_p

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
            "best_physical_score": float(best_score),
            "n_seeds": int(n_seeds),
            "val_shots": shots,
            "snapshots": snapshot_rows,
        }
    )
    dynamics_v3.save_json_atomic(sel_doc, rdir / "snapshot_eval.json", indent=2)
    dynamics_v3.save_json_atomic(sel_doc, rdir / "physical_selection.json", indent=2)
    return sel_doc


def format_scorecard_markdown_v3(scorecard: Mapping[str, Any]) -> str:
    """Format a concise Markdown report for an IGNITE MAST v3 (5 ms) scorecard."""
    def _fmt(v: Any, nd: int = 3) -> str:
        if v is None:
            return "n/a"
        try:
            fv = float(v)
            return f"{fv:.{nd}f}" if math.isfinite(fv) else "n/a"
        except Exception:
            return "n/a"

    lines: list[str] = [
        f"# IGNITE MAST v3 (5 ms) Rollout Scorecard — Step {scorecard.get('step')}\n",
        f"- **Split:** `{scorecard.get('split')}` (`{len(scorecard.get('shots', []))}` shots, "
        f"`K={len(scorecard.get('seeds', []))}` seeds, `truncation_applied={scorecard.get('truncation_applied')}`)",
        f"- **Composite Physical Score (`S_phys` v3):** `{_fmt(scorecard.get('physical_score'), 4)}`\n",
        "## 1. Mirnov Spectrograms (Full 500 ms, Zero Truncation)\n",
        "| Probe / Row | TokEye F1 | NRMSE | 2D Sharp | DiagFD | CRPS Max | Energy Score | JTFS-KAD |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for pkey, plab in (("omv", "OMV"), ("cc", "CC")):
        psec = scorecard.get("mirnov", {}).get(pkey, {})
        for rkey, rlab in (
            ("rollout", f"**{plab} v3 Rollout**"),
            ("ensemble_mean", f"{plab} Ensemble Mean"),
            ("persistence", f"{plab} Persistence"),
            ("blurred_gt", f"{plab} Blurred GT"),
        ):
            r = psec.get(rkey)
            if not isinstance(r, Mapping):
                continue
            lines.append(
                f"| {rlab} | {_fmt(r.get('f1'))} | {_fmt(r.get('nrmse'))} | "
                f"{_fmt(r.get('sharpness_2d_ratio'))} | {_fmt(r.get('diag_fd'))} | "
                f"{_fmt(r.get('crps_max'))} | {_fmt(r.get('energy_score'))} | {_fmt(r.get('jtfs_kad'), 2)} |"
            )

    lines.extend([
        "\n## 2. FastTS 50 kHz (D-alpha & SXR)\n",
        "| Modality | Burst F1 (v3 / Mean / Pers) | Amp p99 Ratio | F4 Log10 MAE | Energy Score |",
        "|---|---:|---:|---:|---:|",
    ])
    for mod in timebase.FASTTS_MODALITIES:
        msec = scorecard.get("impulse", {}).get(mod, {})
        if not isinstance(msec, Mapping) or msec.get("n_shots", 0) == 0:
            continue
        v3r = msec.get("v3", {})
        emr = msec.get("ensemble_mean", {})
        per = msec.get("persistence", {})
        prb = msec.get("probabilistic", {})
        lines.append(
            f"| {mod} | {_fmt(v3r.get('burst_timing_f1'))} / {_fmt(emr.get('burst_timing_f1'))} / {_fmt(per.get('burst_timing_f1'))} | "
            f"{_fmt(v3r.get('amp_p99_ratio'))} | {_fmt(v3r.get('flatness_f4_log10_mae'))} | {_fmt(prb.get('energy_score'))} |"
        )

    sl = scorecard.get("slow", {})
    lines.extend([
        "\n## 3. Slow Diagnostics (29 Signals) & Camera Video\n",
        f"- **Slow Median NRMSE:** Single Sample `{_fmt(sl.get('median_nrmse'))}` | "
        f"Ensemble Mean `{_fmt(sl.get('ensemble_mean_median_nrmse'))}` | "
        f"Persistence `{_fmt(sl.get('persistence_median_nrmse'))}`",
    ])
    cam = scorecard.get("camera")
    if isinstance(cam, Mapping) and isinstance(cam.get("rollout"), Mapping):
        cr = cam["rollout"]
        lines.append(
            f"- **Camera Video ({cam.get('n_shots')} shots):** "
            f"FWD(Haar) `{_fmt(cr.get('fwd_haar'))}` | STREAM-T `{_fmt(cr.get('stream_t_score'))}` | "
            f"HF Sharpness `{_fmt(cr.get('hf_sharpness_ratio'))}` | PSNR `{_fmt(cr.get('psnr_db'), 1)} dB` | "
            f"SSIM `{_fmt(cr.get('ssim'))}` | Cam<->D-alpha r `{_fmt(cr.get('cam_dalpha_env_pearson'))}`"
        )
    return "\n".join(lines) + "\n"
