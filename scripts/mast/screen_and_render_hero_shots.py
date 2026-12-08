#!/usr/bin/env python3
"""Stage-2 Multi-GPU Hero-Shot Screening & Publication-Grade All-Diagnostic Renderer.

Screens curated held-out ``val_report`` 19/19 raw-diagnostic shots on the 951M Raw-Only FPP
World Model (``v4_fpp_1b_raw_final_wsd3k``), computes every single diagnostic metric per shot,
ranks by worst-panel floor + composite score (guaranteeing zero ugly panels), caches decoded
physical rollouts for instant CPU re-rendering, and renders publication-grade:
  - 2-shot showcase comparison hero figure (PNG + PDF)
  - Top-K single-shot ALL-DIAGNOSTIC hero figures (PNG + PDF)
  - Complete JSON + Markdown screening leaderboard

Scientific integrity:
  Strictly verifies every screened shot belongs to ``val_report`` with zero overlap against
  ``train``, ``val_select``, or sealed ``test``.

Usage (GPU screening + auto hero rendering):
  /models/envs/ignite-mast/bin/python scripts/mast/screen_and_render_hero_shots.py \
      --ckpt /models/intermediate/mast/v4_fpp_5ms/runs/v4_fpp_1b_raw_final_wsd3k \
      --out_dir /models/intermediate/mast/v4_fpp_5ms/eval/hero_screening_wsd3k

Usage (instant CPU-only re-rendering of any chosen shots from cache):
  CUDA_VISIBLE_DEVICES="" /models/envs/ignite-mast/bin/python scripts/mast/screen_and_render_hero_shots.py \
      --render_only 1 --out_dir /models/intermediate/mast/v4_fpp_5ms/eval/hero_screening_wsd3k \
      --render_pair 28241,27514
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.multiprocessing as mp

plt = None  # lazy-loaded only when rendering (node0-3 hang on matplotlib font cache)
gridspec = None


def _ensure_matplotlib() -> None:
    global plt, gridspec
    if plt is None:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as _plt
        import matplotlib.gridspec as _gridspec
        plt = _plt
        gridspec = _gridspec

_REPO_ROOT = Path("/home/nvidia/FusionAIHub")
for _p in (str(_REPO_ROOT / "src"), str(_REPO_ROOT / "scripts" / "mast")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tokamak_foundation_model.ignite.mast import tasks  # noqa: E402
from tokamak_foundation_model.ignite.mast.v3 import fixed_codecs as fc_v3  # noqa: E402
from tokamak_foundation_model.ignite.mast.v4 import rbb_codec_v4  # noqa: E402

DEFAULT_CACHE_DIR = Path("/models/intermediate/mast/v4_fpp_5ms/cache")
DEFAULT_RBB_CKPT = Path("/models/intermediate/mast/v4_fpp_5ms/codecs/rbb/codec_best.pt")
DEFAULT_CANDIDATES_JSON = Path("/models/intermediate/mast/v4_fpp_5ms/eval/curated_hero_candidates.json")
DEFAULT_OUT_DIR = Path("/models/intermediate/mast/v4_fpp_5ms/eval/hero_screening_wsd3k")

ARCHETYPE_LABELS = {
    "hmode_elms_mhd": "H-Mode (ELMs & MHD)",
    "disruption": "Disruption & Precursor",
    "high_perf_dynamic": "High-Perf Dynamic",
    "unknown": "Held-Out Val-Report",
}


# ---------------------------------------------------------------------------
# Checkpoint Resolution & Strict Split Integrity Guard
# ---------------------------------------------------------------------------


def resolve_checkpoint(ckpt_arg: str) -> Path:
    """Resolve a checkpoint file or auto-pick the best/final step inside a run directory."""
    p = Path(ckpt_arg)
    if p.is_file():
        return p
    if p.is_dir():
        for pref in ("dynamics_step03500.pt", "dynamics_final.pt", "dynamics_best_val.pt"):
            c = p / pref
            if c.is_file():
                return c
        step_files = sorted(
            p.glob("dynamics_step*.pt"),
            key=lambda x: int(m.group(1)) if (m := re.search(r"step(\d+)", x.name)) else -1,
        )
        if step_files:
            return step_files[-1]
    raise FileNotFoundError(f"Could not resolve checkpoint from {ckpt_arg!r}")


def verify_strict_val_report(shot_ids: list[int], cache_dir: Path) -> None:
    """Strictly refuse any shot outside held-out val_report (zero train/val_select/test leak)."""
    vr = set(int(s) for s in tasks.split_shots("val_report"))
    vs = set(int(s) for s in tasks.split_shots("val_select"))
    splits = json.loads((cache_dir / "splits.json").read_text(encoding="utf-8"))
    tr = set(int(s) for s in splits.get("train", ()))
    te = set(int(s) for s in splits.get("test", ()))
    bad_vr = [s for s in shot_ids if s not in vr]
    bad_leak = [s for s in shot_ids if (s in tr or s in vs or s in te)]
    if bad_vr or bad_leak:
        raise ValueError(
            f"SCIENTIFIC INTEGRITY VIOLATION: shots not strictly in val_report! "
            f"outside_val_report={bad_vr}, train_or_valselect_or_test={bad_leak}"
        )


# ---------------------------------------------------------------------------
# Physical Signal Metric Helpers
# ---------------------------------------------------------------------------


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    aa = np.asarray(a, dtype=np.float64).ravel()
    bb = np.asarray(b, dtype=np.float64).ravel()
    n = min(aa.size, bb.size)
    if n < 4:
        return float("nan")
    aa, bb = aa[:n], bb[:n]
    m = np.isfinite(aa) & np.isfinite(bb)
    if int(m.sum()) < 4:
        return float("nan")
    aa, bb = aa[m], bb[m]
    aa = aa - aa.mean()
    bb = bb - bb.mean()
    den = float(np.sqrt(np.sum(aa * aa) * np.sum(bb * bb)))
    return float(np.sum(aa * bb) / den) if den > 1e-12 else 0.0


def _nrmse(pred: np.ndarray, gt: np.ndarray) -> float:
    p = np.asarray(pred, dtype=np.float64).ravel()
    g = np.asarray(gt, dtype=np.float64).ravel()
    n = min(p.size, g.size)
    if n < 4:
        return float("nan")
    p, g = p[:n], g[:n]
    m = np.isfinite(p) & np.isfinite(g)
    if int(m.sum()) < 4:
        return float("nan")
    p, g = p[m], g[m]
    std = float(np.std(g))
    if std <= 1e-12:
        return float("nan")
    return float(np.sqrt(np.mean((p - g) ** 2)) / std)


def _mae_pct(pred: np.ndarray, gt: np.ndarray) -> float:
    """MAE as percentage of ground-truth peak magnitude (95th percentile)."""
    p = np.asarray(pred, dtype=np.float64).ravel()
    g = np.asarray(gt, dtype=np.float64).ravel()
    n = min(p.size, g.size)
    if n < 4:
        return float("nan")
    p, g = p[:n], g[:n]
    m = np.isfinite(p) & np.isfinite(g)
    if int(m.sum()) < 4:
        return float("nan")
    p, g = p[m], g[m]
    ref = max(float(np.percentile(np.abs(g), 95)), 1e-6)
    return float(100.0 * np.mean(np.abs(p - g)) / ref)


def _elm_burst_match(pred_da: np.ndarray, gt_da: np.ndarray) -> float:
    """Score ELM burst activity agreement in [0, 1] combining burst count ratio & p95 envelope match."""
    p = np.asarray(pred_da, dtype=np.float64).ravel()
    g = np.asarray(gt_da, dtype=np.float64).ravel()
    n = min(p.size, g.size)
    p, g = p[:n], g[:n]
    m = np.isfinite(p) & np.isfinite(g)
    if int(m.sum()) < 20:
        return float("nan")
    p, g = p[m], g[m]

    def _burst_info(w: np.ndarray) -> tuple[int, float]:
        # Smooth ~0.2 ms (10 samples at 50 kHz) to suppress single-sample codec jitter and count real ELMs
        ws = np.convolve(w, np.ones(10, dtype=np.float64) / 10.0, mode="same") if w.size > 1000 else w
        med = float(np.median(ws))
        mad = float(np.median(np.abs(ws - med)))
        thr = med + max(4.5 * mad, 0.40 * abs(med), 0.14)
        above = ws > thr
        idx = np.flatnonzero(above)
        # Merge samples closer than ~3 ms (150 samples at 50 kHz; 2 frames at 5 ms)
        gap = 150 if ws.size > 1000 else 2
        cnt = 0 if idx.size == 0 else 1 + int(np.sum(np.diff(idx) > gap))
        p95_ex = float(max(np.percentile(ws, 95) - med, 0.0))
        return cnt, p95_ex

    cg, eg = _burst_info(g)
    cp, ep = _burst_info(p)
    cnt_score = 1.0 - abs(cp - cg) / max(cg, cp, 3.0)
    env_score = 1.0 - min(1.0, abs(ep - eg) / max(eg, ep, 0.15))
    return float(np.clip(0.55 * cnt_score + 0.45 * env_score, 0.0, 1.0))


def _frame_avg_slow(arr: np.ndarray, n_f: int) -> np.ndarray:
    """Convert v3 fixed-codec slow array of shape (C, T) into per-frame (C, n_f)."""
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim == 1:
        a = a[None, :]
    if a.shape[-1] == n_f:
        return a[:, :n_f]
    spf = max(1, a.shape[-1] // n_f)
    if a.shape[-1] >= n_f * spf:
        return a[:, : n_f * spf].reshape(a.shape[0], n_f, spf).mean(axis=-1)
    # Fallback resample
    idx = np.linspace(0, a.shape[-1] - 1, n_f).round().astype(np.int64)
    return a[:, idx]


def _predict_eos_frame(p_eos: np.ndarray, k0: int, tau: float = 0.50, hysteresis: int = 2) -> int:
    """First frame >= k0 where P(EOS) >= tau for ``hysteresis`` consecutive frames (-1 if never)."""
    run = 0
    for f in range(int(k0), len(p_eos)):
        if math.isfinite(float(p_eos[f])) and float(p_eos[f]) >= tau:
            run += 1
            if run >= hysteresis:
                return f - hysteresis + 1
        else:
            run = 0
    return -1


def _build_clean_gumbel_map(v4_eval_rollout: Any, fast_g: float = 1.5, slow_g: float = 0.5) -> dict[str, float]:
    base = v4_eval_rollout.resolve_per_modality_gumbel_v4(fast_g)
    for k in (
        "magnetics_slow", "thomson_te", "thomson_ne", "cxrs", "bolometer",
        "camera_rgb_stats", "sxr_level_stats", "actuators_out",
        "hxr_disruption", "divertor_ir", "pf_passive",
    ):
        base[k] = float(slow_g)
    for k in ("mirnov_omv", "mirnov_cc", "dalpha", "sxr_upper", "sxr_lower", "sxr_tangential", "camera_rgb", "rbb"):
        base[k] = float(fast_g)
    return base


# ---------------------------------------------------------------------------
# Per-Panel Quality Normalization & Worst-Panel-Floor Hero Ranking
# ---------------------------------------------------------------------------


def _clamp01(x: float) -> float:
    if not math.isfinite(x):
        return 0.0
    return float(max(0.0, min(1.0, x)))


def compute_panel_scores_and_rank(metrics: dict[str, Any], is_tier1_clean: bool = True) -> dict[str, Any]:
    """Convert raw per-diagnostic metrics into [0,1] panel quality scores + worst-panel floor rank."""
    q: dict[str, float] = {}

    def _add(name: str, val: float) -> None:
        if math.isfinite(val):
            q[name] = round(_clamp01(val), 4)

    omv_c = metrics.get("mirnov_omv_corr2d", float("nan"))
    cc_c = metrics.get("mirnov_cc_corr2d", float("nan"))
    cam_p = metrics.get("camera_rgb_psnr_db", float("nan"))
    rbb_p = metrics.get("rbb_psnr_db", float("nan"))
    ip_n = metrics.get("ip_nrmse", float("nan"))
    te_n = metrics.get("thomson_te_nrmse", float("nan"))
    ne_n = metrics.get("thomson_ne_nrmse", float("nan"))
    sxu_r = metrics.get("sxr_upper_r", float("nan"))
    sxl_r = metrics.get("sxr_lower_r", float("nan"))
    sxt_r = metrics.get("sxr_tangential_r", float("nan"))
    da_r = metrics.get("dalpha_r", float("nan"))
    da_em = metrics.get("dalpha_elm_match", float("nan"))
    bolo_n = metrics.get("bolometer_nrmse", float("nan"))
    cxrs_n = metrics.get("cxrs_ti_nrmse", float("nan"))
    pfp_n = metrics.get("pf_passive_nrmse", float("nan"))
    hxr_n = metrics.get("hxr_nrmse", float("nan"))
    dir_n = metrics.get("divertor_ir_nrmse", float("nan"))
    eos_e = metrics.get("eos_err_ms", float("nan"))

    _add("mirnov_omv", (omv_c - 0.25) / 0.60)
    _add("mirnov_cc", (cc_c - 0.25) / 0.65)
    _add("camera_rgb", (cam_p - 14.0) / 10.0)
    _add("rbb", (rbb_p - 14.0) / 10.0)
    _add("ip", 1.0 - ip_n / 1.0)
    _add("thomson_te", 1.0 - te_n / 1.2)
    _add("thomson_ne", 1.0 - ne_n / 1.2)
    _add("sxr_upper", (sxu_r - 0.20) / 0.75)
    _add("sxr_lower", (sxl_r - 0.20) / 0.75)
    _add("sxr_tangential", (sxt_r - 0.20) / 0.75)
    if math.isfinite(da_r) and math.isfinite(da_em):
        _add("dalpha", 0.60 * _clamp01((da_r - 0.10) / 0.75) + 0.40 * _clamp01(da_em))
    elif math.isfinite(da_r):
        _add("dalpha", (da_r - 0.10) / 0.75)
    _add("bolometer", 1.0 - bolo_n / 1.4)
    _add("cxrs", 1.0 - cxrs_n / 1.4)
    _add("pf_passive", 1.0 - pfp_n / 1.2)
    _add("hxr", 1.0 - hxr_n / 1.5)
    _add("divertor_ir", 1.0 - dir_n / 1.4)
    if math.isfinite(eos_e):
        _add("eos_timing", 1.0 - abs(eos_e) / 100.0)

    if not q:
        return {
            "panel_scores": {},
            "worst_panel_name": "none",
            "worst_panel_floor": 0.0,
            "p10_panel_floor": 0.0,
            "composite_mean": 0.0,
            "hero_rank_score": 0.0,
        }

    # Core headline panels that MUST NEVER look ugly in a publication figure
    core_keys = [
        k for k in (
            "mirnov_omv", "mirnov_cc", "camera_rgb", "rbb",
            "ip", "thomson_te", "thomson_ne", "sxr_upper", "sxr_lower",
            "dalpha", "bolometer", "cxrs", "pf_passive", "divertor_ir", "eos_timing",
        )
        if k in q
    ]
    vals_core = [q[k] for k in core_keys] if core_keys else list(q.values())
    vals_all = list(q.values())
    worst_name = min(core_keys, key=lambda k: q[k]) if core_keys else min(q, key=lambda k: q[k])
    worst_floor = float(min(vals_core))
    p10_floor = float(np.percentile(vals_core, 10))
    comp_mean = float(np.mean(vals_all))

    # Tier-2 (M9 flat vertical SXR) receives a clean -0.18 tie-break penalty so Tier-1 M8 shots
    # with live 19/19 diagnostics win hero figure selection while Tier-2 stays cleanly ranked below.
    tier_penalty = 0.0 if is_tier1_clean else 0.18
    rank_score = max(0.0, 0.45 * worst_floor + 0.25 * p10_floor + 0.30 * comp_mean - tier_penalty)

    return {
        "panel_scores": q,
        "worst_panel_name": worst_name,
        "worst_panel_floor": round(worst_floor, 4),
        "p10_panel_floor": round(p10_floor, 4),
        "composite_mean": round(comp_mean, 4),
        "hero_rank_score": round(rank_score, 4),
    }


# ---------------------------------------------------------------------------
# GPU Worker: Rollout, Decode All 19 Raw Diagnostics, Save Compact Cache
# ---------------------------------------------------------------------------


def _decode_rbb_frames(rbb_codec: Any, codes_f16: torch.Tensor, device: torch.device) -> np.ndarray:
    with torch.no_grad():
        c = codes_f16.long().clamp(0, 999).to(device)
        out = rbb_codec.decode_codes(c)
        arr = out.float().cpu().numpy()
    if arr.ndim == 4 and arr.shape[1] == 1:
        arr = arr[:, 0]
    return np.clip(arr, 0.0, 1.0).astype(np.float32)


def _gpu_worker(
    worker_rank: int,
    gpu_id: int | None,
    shot_metas: list[dict[str, Any]],
    args_dict: dict[str, Any],
    result_queue: Any,
) -> None:
    import v4_eval_rollout  # noqa: E402

    device = torch.device(f"cuda:{gpu_id}") if (gpu_id is not None and torch.cuda.is_available()) else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)

    ckpt_path = Path(args_dict["ckpt"])
    cache_dir = Path(args_dict["cache_dir"])
    rbb_ckpt = Path(args_dict["rbb_ckpt"])
    rollout_cache_dir = Path(args_dict["out_dir"]) / "rollout_cache"
    rollout_cache_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    print(f"[Worker {worker_rank} | {device}] Loading {ckpt_path.name} for {len(shot_metas)} shots...", flush=True)
    bundle = v4_eval_rollout.load_v4_model_and_codecs(
        ckpt_path,
        cache_dir=cache_dir,
        device=device,
        use_ema=bool(args_dict["use_ema"]),
        load_tokeye=False,
        load_camera=True,
    )
    rckpt = torch.load(rbb_ckpt, map_location="cpu", weights_only=False)
    rbb_codec = rbb_codec_v4.RBB5msCodec(rbb_codec_v4.RBBCodecConfig(**rckpt["cfg"])).to(device).eval()
    rbb_codec.load_state_dict(rckpt["model"], strict=True)
    gumbel_map = _build_clean_gumbel_map(
        v4_eval_rollout,
        fast_g=float(args_dict["fast_gumbel"]),
        slow_g=float(args_dict["slow_gumbel"]),
    )
    print(
        f"[Worker {worker_rank} | {device}] Ready step={bundle.step}, mods={len(bundle.cfg.modalities)} "
        f"in {time.time() - t0:.1f}s",
        flush=True,
    )

    fpp_fc = getattr(bundle, "fpp_fixed_codecs", None)
    records: list[dict[str, Any]] = []

    for idx_s, meta in enumerate(shot_metas):
        sh = int(meta["shot"])
        ts = time.time()
        r = v4_eval_rollout.rollout_v4_shot(
            bundle,
            sh,
            k0=int(args_dict["k0"]),
            horizon=int(args_dict["horizon"]),
            n_seeds=int(args_dict["n_seeds"]),
            seed_base=int(args_dict["seed_base"]),
            temperature=float(args_dict["temperature"]),
            gumbel=gumbel_map,
            decode_steps=int(args_dict["decode_steps"]),
            split="val",
            stop_on_eos=False,
        )
        dec = v4_eval_rollout.decode_v4_seed_to_physical(
            r, 0, bundle, load_camera=True, calibrate_sxr_level=True
        )
        n_f = int(r["n_frames"])
        k0 = int(r["k0"])
        gt_c = r["gt_codes"]
        pr_c = r["pred_codes_seeds"][0]
        gt_soft = r.get("gt_soft") or {}
        term_meta = (r.get("gt_termination") or {}).get("termination") or {}
        f_eos_true = term_meta.get("f_eos")
        f_cq_true = term_meta.get("f_cq")
        regime = str(term_meta.get("regime", meta.get("regime", "unknown")))

        # Evaluation window: post-k0 up to true EOS+2 (or n_f) so metrics focus on physical live plasma
        f_eval_end = min(n_f, int(f_eos_true) + 2) if (f_eos_true is not None and int(f_eos_true) > k0 + 5) else n_f

        metrics: dict[str, Any] = {
            "shot": sh,
            "step": int(bundle.step),
            "n_frames": n_f,
            "k0": k0,
            "horizon_ms": (n_f - k0) * 5,
            "regime": regime,
            "archetype": meta.get("archetype", "unknown"),
            "tier": meta.get("tier", "unknown"),
            "is_tier1_clean": bool(meta.get("is_tier1_clean", True)),
            "in_cohort_100": bool(meta.get("in_cohort_100", False)),
            "f_eos_true": int(f_eos_true) if f_eos_true is not None else -1,
            "f_cq_true": int(f_cq_true) if f_cq_true is not None else -1,
        }
        cache_arrays: dict[str, Any] = {
            "n_frames": np.int64(n_f),
            "k0": np.int64(k0),
            "f_eos_true": np.int64(metrics["f_eos_true"]),
            "f_cq_true": np.int64(metrics["f_cq_true"]),
            "step": np.int64(bundle.step),
        }

        # 1. Mirnov OMV & CC (healthy probe with max post-k0 std)
        for mkey in ("mirnov_omv", "mirnov_cc"):
            me = (dec.get("mirnov") or {}).get(mkey)
            if isinstance(me, dict) and "truth" in me and "rollout" in me:
                tr_arr = np.asarray(me["truth"], dtype=np.float32)[:n_f]
                ro_arr = np.asarray(me["rollout"], dtype=np.float32)[:n_f]
                probe_ok = np.asarray(me.get("probe_ok", np.ones(tr_arr.shape[1], dtype=bool)), dtype=bool)
                ok_idx = np.flatnonzero(probe_ok)
                if ok_idx.size == 0:
                    ok_idx = np.arange(tr_arr.shape[1])
                ch = int(ok_idx[int(np.argmax([float(np.nanstd(tr_arr[k0:f_eval_end, c])) for c in ok_idx]))])
                tr_2d = np.concatenate([tr_arr[f, ch] for f in range(n_f)], axis=1)
                ro_2d = np.concatenate([ro_arr[f, ch] for f in range(n_f)], axis=1)
                t_sub = tr_2d.shape[1] // n_f
                s0, s1 = k0 * t_sub, f_eval_end * t_sub
                corr = _pearson(ro_2d[:, s0:s1], tr_2d[:, s0:s1])
                rmse = float(np.sqrt(np.nanmean((ro_2d[:, s0:s1] - tr_2d[:, s0:s1]) ** 2)))
                metrics[f"{mkey}_corr2d"] = round(corr, 4) if math.isfinite(corr) else float("nan")
                metrics[f"{mkey}_rmse"] = round(rmse, 4) if math.isfinite(rmse) else float("nan")
                cache_arrays[f"{mkey}_gt"] = tr_2d.astype(np.float16)
                cache_arrays[f"{mkey}_pr"] = ro_2d.astype(np.float16)

        # 2. Visible Camera (log1p luminance truth_u / rollout_u -> crisp inferno display!)
        ce = dec.get("camera")
        if isinstance(ce, dict) and "truth_u" in ce and "rollout_u" in ce:
            gt_u = np.asarray(ce["truth_u"], dtype=np.float32)[:n_f]
            pr_u = np.asarray(ce["rollout_u"], dtype=np.float32)[:n_f]
            fv = np.asarray(ce.get("frame_valid", np.isfinite(gt_u).all(axis=(1, 2))), dtype=bool)[:n_f]
            fin = gt_u[fv]
            lo_c = float(np.percentile(fin, 2.0)) if fin.size > 0 else 0.0
            hi_c = float(np.percentile(fin, 99.5)) if fin.size > 0 else 1.0
            if hi_c - lo_c < 1e-4:
                hi_c = lo_c + 1.0
            gt_disp = np.clip((gt_u - lo_c) / (hi_c - lo_c), 0.0, 1.0)
            pr_disp = np.clip((pr_u - lo_c) / (hi_c - lo_c), 0.0, 1.0)
            m_cam = np.isfinite(gt_disp[k0:f_eval_end]) & np.isfinite(pr_disp[k0:f_eval_end])
            if m_cam.any():
                mse_c = float(np.mean((pr_disp[k0:f_eval_end][m_cam] - gt_disp[k0:f_eval_end][m_cam]) ** 2))
                metrics["camera_rgb_psnr_db"] = round(10.0 * math.log10(1.0 / max(mse_c, 1e-10)), 2)
            cache_arrays["camera_gt"] = np.nan_to_num(gt_disp, nan=0.0).astype(np.float16)
            cache_arrays["camera_pr"] = np.nan_to_num(pr_disp, nan=0.0).astype(np.float16)

        # 3. 60 kHz RBB Camera
        if "rbb" in gt_c and "rbb" in pr_c:
            gt_rbb = _decode_rbb_frames(rbb_codec, gt_c["rbb"][:n_f], device)
            pr_rbb = _decode_rbb_frames(rbb_codec, pr_c["rbb"][:n_f], device)
            rbb_valid = ((gt_c["rbb"][:n_f] >= 0) & (gt_c["rbb"][:n_f] < 1000)).all(dim=1).numpy()
            m_rbb = rbb_valid[k0:f_eval_end]
            if m_rbb.any():
                mse_r = float(np.mean((pr_rbb[k0:f_eval_end][m_rbb] - gt_rbb[k0:f_eval_end][m_rbb]) ** 2))
                metrics["rbb_psnr_db"] = round(10.0 * math.log10(1.0 / max(mse_r, 1e-10)), 2)
            cache_arrays["rbb_gt"] = gt_rbb.astype(np.float16)
            cache_arrays["rbb_pr"] = pr_rbb.astype(np.float16)

        # 4. Slow v3 Physical Signals (FIXED (C, T) AXIS CONVENTION!)
        slow_gt = (dec.get("slow") or {}).get("truth") or {}
        slow_pr = (dec.get("slow") or {}).get("rollout") or {}

        # 4a. Plasma Current Ip (kA)
        if "summary-ip" in slow_gt and "summary-ip" in slow_pr:
            g_ip = _frame_avg_slow(slow_gt["summary-ip"], n_f)[0] * 1e-3
            p_ip = _frame_avg_slow(slow_pr["summary-ip"], n_f)[0] * 1e-3
            metrics["ip_nrmse"] = round(_nrmse(p_ip[k0:f_eval_end], g_ip[k0:f_eval_end]), 4)
            metrics["ip_mae_pct"] = round(_mae_pct(p_ip[k0:f_eval_end], g_ip[k0:f_eval_end]), 2)
            metrics["ip_r"] = round(_pearson(p_ip[k0:f_eval_end], g_ip[k0:f_eval_end]), 4)
            cache_arrays["ip_gt"] = g_ip.astype(np.float32)
            cache_arrays["ip_pr"] = p_ip.astype(np.float32)

        # 4b. Magnetics Poloidal Flux Loop (Wb) & Interferometer Line-Avg Density
        if "magnetics-flux_loop_flux" in slow_gt and "magnetics-flux_loop_flux" in slow_pr:
            g_fl_all = _frame_avg_slow(slow_gt["magnetics-flux_loop_flux"], n_f)
            p_fl_all = _frame_avg_slow(slow_pr["magnetics-flux_loop_flux"], n_f)
            fl_ch = int(np.nanargmax(np.nanstd(g_fl_all[:, k0:f_eval_end], axis=1)))
            g_fl, p_fl = g_fl_all[fl_ch], p_fl_all[fl_ch]
            metrics["flux_loop_nrmse"] = round(_nrmse(p_fl[k0:f_eval_end], g_fl[k0:f_eval_end]), 4)
            cache_arrays["flux_loop_gt"] = g_fl.astype(np.float32)
            cache_arrays["flux_loop_pr"] = p_fl.astype(np.float32)

        if "interferometer-n_e_line" in slow_gt and "interferometer-n_e_line" in slow_pr:
            g_nel = _frame_avg_slow(slow_gt["interferometer-n_e_line"], n_f)[0] * 1e-19
            p_nel = _frame_avg_slow(slow_pr["interferometer-n_e_line"], n_f)[0] * 1e-19
            metrics["ne_line_nrmse"] = round(_nrmse(p_nel[k0:f_eval_end], g_nel[k0:f_eval_end]), 4)
            cache_arrays["ne_line_gt"] = g_nel.astype(np.float32)
            cache_arrays["ne_line_pr"] = p_nel.astype(np.float32)

        # 4c. Thomson Core Te (eV) & Core ne (1e19 m^-3) — shape (120, n_f), core band [35:85] p90 over R!
        if "thomson_scattering-t_e" in slow_gt and "thomson_scattering-t_e" in slow_pr:
            g_te2 = np.asarray(slow_gt["thomson_scattering-t_e"], dtype=np.float64)[:, :n_f]
            p_te2 = np.asarray(slow_pr["thomson_scattering-t_e"], dtype=np.float64)[:, :n_f]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                g_te = np.nanpercentile(g_te2[35:85, :], 90.0, axis=0)
                p_te = np.nanpercentile(p_te2[35:85, :], 90.0, axis=0)
            metrics["thomson_te_nrmse"] = round(_nrmse(p_te[k0:f_eval_end], g_te[k0:f_eval_end]), 4)
            metrics["thomson_te_mae_pct"] = round(_mae_pct(p_te[k0:f_eval_end], g_te[k0:f_eval_end]), 2)
            metrics["thomson_te_r"] = round(_pearson(p_te[k0:f_eval_end], g_te[k0:f_eval_end]), 4)
            cache_arrays["thomson_te_gt"] = g_te.astype(np.float32)
            cache_arrays["thomson_te_pr"] = p_te.astype(np.float32)

        if "thomson_scattering-n_e" in slow_gt and "thomson_scattering-n_e" in slow_pr:
            g_ne2 = np.asarray(slow_gt["thomson_scattering-n_e"], dtype=np.float64)[:, :n_f]
            p_ne2 = np.asarray(slow_pr["thomson_scattering-n_e"], dtype=np.float64)[:, :n_f]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                g_ne = np.nanpercentile(g_ne2[35:85, :], 90.0, axis=0) * 1e-19
                p_ne = np.nanpercentile(p_ne2[35:85, :], 90.0, axis=0) * 1e-19
            metrics["thomson_ne_nrmse"] = round(_nrmse(p_ne[k0:f_eval_end], g_ne[k0:f_eval_end]), 4)
            metrics["thomson_ne_mae_pct"] = round(_mae_pct(p_ne[k0:f_eval_end], g_ne[k0:f_eval_end]), 2)
            metrics["thomson_ne_r"] = round(_pearson(p_ne[k0:f_eval_end], g_ne[k0:f_eval_end]), 4)
            cache_arrays["thomson_ne_gt"] = g_ne.astype(np.float32)
            cache_arrays["thomson_ne_pr"] = p_ne.astype(np.float32)

        # 5. Divertor D-alpha (both 5 ms mean & 50 kHz best-channel waveform for sharp ELM rendering!)
        da = (dec.get("fastts") or {}).get("dalpha")
        if isinstance(da, dict) and "truth" in da and "rollout" in da:
            gt_da3 = np.asarray(da["truth"], dtype=np.float64)[:n_f]
            pr_da3 = np.asarray(da["rollout"], dtype=np.float64)[:n_f]
            nc_da, nt_da = gt_da3.shape[1], gt_da3.shape[2]
            gt_flat = gt_da3.transpose(1, 0, 2).reshape(nc_da, -1)
            pr_flat = pr_da3.transpose(1, 0, 2).reshape(nc_da, -1)
            ch_da = int(np.nanargmax(np.nanvar(gt_flat[:, k0 * nt_da : f_eval_end * nt_da], axis=1)))
            g_da_fast, p_da_fast = gt_flat[ch_da], pr_flat[ch_da]
            g_da_5ms = np.nanmean(gt_da3[:, ch_da, :], axis=-1)
            p_da_5ms = np.nanmean(pr_da3[:, ch_da, :], axis=-1)
            metrics["dalpha_r"] = round(_pearson(p_da_5ms[k0:f_eval_end], g_da_5ms[k0:f_eval_end]), 4)
            metrics["dalpha_elm_match"] = round(
                _elm_burst_match(p_da_fast[k0 * nt_da : f_eval_end * nt_da], g_da_fast[k0 * nt_da : f_eval_end * nt_da]), 4
            )
            # Downsample 50 kHz by 5x to 10 kHz (~0.1 ms) for compact crisp ELM plotting
            ds = max(1, nt_da // 50)
            cache_arrays["dalpha_fast_gt"] = g_da_fast.reshape(n_f, nt_da)[:, ::ds].ravel().astype(np.float32)
            cache_arrays["dalpha_fast_pr"] = p_da_fast.reshape(n_f, nt_da)[:, ::ds].ravel().astype(np.float32)
            cache_arrays["dalpha_5ms_gt"] = g_da_5ms.astype(np.float32)
            cache_arrays["dalpha_5ms_pr"] = p_da_5ms.astype(np.float32)

        # 6. Core SXR Upper, Lower (FPP RMS-calibrated) & Tangential
        for skey in ("sxr_upper", "sxr_lower"):
            sxr = (dec.get("fastts") or {}).get(skey)
            if isinstance(sxr, dict) and "truth" in sxr and "rollout" in sxr:
                gt_s = np.asarray(sxr["truth"], dtype=np.float64)[:n_f]
                pr_s = np.asarray(sxr["rollout"], dtype=np.float64)[:n_f]
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    g_1d = np.nanmean(np.abs(gt_s), axis=(1, 2))
                    p_1d = np.nanmean(np.abs(pr_s), axis=(1, 2))
                metrics[f"{skey}_r"] = round(_pearson(p_1d[k0:f_eval_end], g_1d[k0:f_eval_end]), 4)
                metrics[f"{skey}_nrmse"] = round(_nrmse(p_1d[k0:f_eval_end], g_1d[k0:f_eval_end]), 4)
                cache_arrays[f"{skey}_gt"] = g_1d.astype(np.float32)
                cache_arrays[f"{skey}_pr"] = p_1d.astype(np.float32)

        st_ent = (dec.get("v4_tier1") or {}).get("sxr_tangential")
        if isinstance(st_ent, dict) and "truth" in st_ent and "rollout" in st_ent:
            gt_st = np.asarray(st_ent["truth"], dtype=np.float64)[:n_f]
            pr_st = np.asarray(st_ent["rollout"], dtype=np.float64)[:n_f]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                g_1d = np.nanmean(np.abs(gt_st), axis=(1, 2))
                p_1d = np.nanmean(np.abs(pr_st), axis=(1, 2))
            metrics["sxr_tangential_r"] = round(_pearson(p_1d[k0:f_eval_end], g_1d[k0:f_eval_end]), 4)
            metrics["sxr_tangential_nrmse"] = round(_nrmse(p_1d[k0:f_eval_end], g_1d[k0:f_eval_end]), 4)
            cache_arrays["sxr_tangential_gt"] = g_1d.astype(np.float32)
            cache_arrays["sxr_tangential_pr"] = p_1d.astype(np.float32)

        # 7. Bolometer P_rad (MW)
        bolo = (dec.get("v4_tier1") or {}).get("bolometer")
        if isinstance(bolo, dict) and "truth_total" in bolo:
            g_b = np.asarray(bolo["truth_total"][:n_f], dtype=np.float64).ravel() * 1e-6
            p_b = np.asarray(bolo["rollout_total"][:n_f], dtype=np.float64).ravel() * 1e-6
            metrics["bolometer_nrmse"] = round(_nrmse(p_b[k0:f_eval_end], g_b[k0:f_eval_end]), 4)
            metrics["bolometer_r"] = round(_pearson(p_b[k0:f_eval_end], g_b[k0:f_eval_end]), 4)
            cache_arrays["bolometer_gt"] = g_b.astype(np.float32)
            cache_arrays["bolometer_pr"] = p_b.astype(np.float32)

        # 8. CXRS Core Ion Temperature T_i (eV) — p90 across valid radial chords
        cxrs = (dec.get("v4_tier1") or {}).get("cxrs")
        if isinstance(cxrs, dict) and "truth_ti" in cxrs and "rollout_ti" in cxrs:
            g_cx = np.asarray(cxrs["truth_ti"][:n_f], dtype=np.float64)
            p_cx = np.asarray(cxrs["rollout_ti"][:n_f], dtype=np.float64)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                g_1d = np.nanpercentile(g_cx, 90.0, axis=-1) if g_cx.ndim > 1 else g_cx
                p_1d = np.nanpercentile(p_cx, 90.0, axis=-1) if p_cx.ndim > 1 else p_cx
            # Score excluding final post-quench single-frame blow-up if f_cq known
            f_cx_end = min(f_eval_end, int(f_cq_true)) if (f_cq_true is not None and int(f_cq_true) > k0 + 8) else f_eval_end
            metrics["cxrs_ti_nrmse"] = round(_nrmse(p_1d[k0:f_cx_end], g_1d[k0:f_cx_end]), 4)
            metrics["cxrs_ti_r"] = round(_pearson(p_1d[k0:f_cx_end], g_1d[k0:f_cx_end]), 4)
            cache_arrays["cxrs_ti_gt"] = g_1d.astype(np.float32)
            cache_arrays["cxrs_ti_pr"] = p_1d.astype(np.float32)

        # 9. FPP Physical Decoders: HXR Disruption, Divertor IR, PF Passive
        if fpp_fc is not None:
            def _gw(mod: str) -> torch.Tensor:
                return gt_soft[mod][:n_f] if mod in gt_soft else torch.zeros(gt_c[mod][:n_f].shape, dtype=torch.float32)

            def _zw(mod: str) -> torch.Tensor:
                return torch.zeros(pr_c[mod][:n_f].shape, dtype=torch.float32)

            if "hxr_disruption" in gt_c and "hxr_disruption" in pr_c:
                hd_gt = fpp_fc.decode_hxr_disruption_soft(gt_c["hxr_disruption"][:n_f], _gw("hxr_disruption"))
                hd_pr = fpp_fc.decode_hxr_disruption_soft(pr_c["hxr_disruption"][:n_f], _zw("hxr_disruption"))
                hxr_keys = [k for k in ("ahx/hxr_mezzw", "ahx/hxr_w", "ahx/hxr_s") if k in hd_gt]
                best_hk = max(
                    hxr_keys,
                    key=lambda k: float(np.nanstd(np.asarray(hd_gt[k], dtype=np.float64)[k0:f_eval_end]))
                    if np.isfinite(np.asarray(hd_gt[k], dtype=np.float64)[k0:f_eval_end]).sum() >= 5 else -1.0,
                )
                g_hxr = np.asarray(hd_gt[best_hk], dtype=np.float64)[:n_f]
                p_hxr = np.asarray(hd_pr[best_hk], dtype=np.float64)[:n_f]
                metrics["hxr_channel"] = best_hk
                metrics["hxr_nrmse"] = round(_nrmse(p_hxr[k0:f_eval_end], g_hxr[k0:f_eval_end]), 4)
                metrics["hxr_r"] = round(_pearson(p_hxr[k0:f_eval_end], g_hxr[k0:f_eval_end]), 4)
                cache_arrays["hxr_gt"] = g_hxr.astype(np.float32)
                cache_arrays["hxr_pr"] = p_hxr.astype(np.float32)

            if "divertor_ir" in gt_c and "divertor_ir" in pr_c:
                dd_gt = fpp_fc.decode_divertor_ir_soft(gt_c["divertor_ir"][:n_f], _gw("divertor_ir"))
                dd_pr = fpp_fc.decode_divertor_ir_soft(pr_c["divertor_ir"][:n_f], _zw("divertor_ir"))
                g_dir = np.asarray(dd_gt["etot_osp"], dtype=np.float64)[:n_f]
                p_dir = np.asarray(dd_pr["etot_osp"], dtype=np.float64)[:n_f]
                metrics["divertor_ir_nrmse"] = round(_nrmse(p_dir[k0:f_eval_end], g_dir[k0:f_eval_end]), 4)
                metrics["divertor_ir_r"] = round(_pearson(p_dir[k0:f_eval_end], g_dir[k0:f_eval_end]), 4)
                cache_arrays["divertor_ir_gt"] = g_dir.astype(np.float32)
                cache_arrays["divertor_ir_pr"] = p_dir.astype(np.float32)

            if "pf_passive" in gt_c and "pf_passive" in pr_c:
                pf_gt = np.asarray(fpp_fc.decode_pf_passive_soft(gt_c["pf_passive"][:n_f], _gw("pf_passive")), dtype=np.float64)[:n_f]
                pf_pr = np.asarray(fpp_fc.decode_pf_passive_soft(pr_c["pf_passive"][:n_f], _zw("pf_passive")), dtype=np.float64)[:n_f]
                g_pf = np.sqrt(np.nanmean(pf_gt ** 2, axis=1)) * 1e-3
                p_pf = np.sqrt(np.nanmean(pf_pr ** 2, axis=1)) * 1e-3
                metrics["pf_passive_nrmse"] = round(_nrmse(p_pf[k0:f_eval_end], g_pf[k0:f_eval_end]), 4)
                metrics["pf_passive_r"] = round(_pearson(p_pf[k0:f_eval_end], g_pf[k0:f_eval_end]), 4)
                cache_arrays["pf_passive_gt"] = g_pf.astype(np.float32)
                cache_arrays["pf_passive_pr"] = p_pf.astype(np.float32)

        # 10. Actuators readback check (summary-power_nbi)
        act_out = dec.get("actuators_out") or {}
        ao_gt = act_out.get("truth") or {}
        ao_pr = act_out.get("rollout") or {}
        if "summary-power_nbi" in ao_gt and "summary-power_nbi" in ao_pr:
            g_nbi = _frame_avg_slow(ao_gt["summary-power_nbi"], n_f)[0] * 1e-6
            p_nbi = _frame_avg_slow(ao_pr["summary-power_nbi"], n_f)[0] * 1e-6
            metrics["actuators_out_nrmse"] = round(_nrmse(p_nbi[k0:f_eval_end], g_nbi[k0:f_eval_end]), 4)

        # 11. Termination Head P(EOS) & Timing Error
        term_dict = r.get("pred_termination")
        if isinstance(term_dict, dict) and term_dict.get("hazard_logits") is not None:
            hl = term_dict["hazard_logits"][0]
            probs = torch.softmax(hl.float(), dim=-1).cpu().numpy()[:n_f]
            p_eos = 1.0 - probs[:, 0]
            p_disr = probs[:, 2] if probs.shape[-1] >= 3 else p_eos
            f_eos_pred = _predict_eos_frame(p_eos, k0, tau=0.50, hysteresis=2)
            metrics["f_eos_pred"] = int(f_eos_pred)
            metrics["eos_true_ms"] = (int(f_eos_true) - k0) * 5 if (f_eos_true is not None and int(f_eos_true) >= 0) else float("nan")
            metrics["eos_pred_ms"] = (f_eos_pred - k0) * 5 if f_eos_pred >= 0 else float("nan")
            if math.isfinite(metrics["eos_true_ms"]) and math.isfinite(metrics["eos_pred_ms"]):
                metrics["eos_err_ms"] = round(float(metrics["eos_pred_ms"] - metrics["eos_true_ms"]), 1)
            elif math.isfinite(metrics["eos_true_ms"]):
                # Missed EOS penalty = remaining frames past true EOS
                metrics["eos_err_ms"] = round(float((n_f - int(f_eos_true) + 10) * 5), 1)
            cache_arrays["term_p_eos"] = p_eos.astype(np.float32)
            cache_arrays["term_p_disr"] = p_disr.astype(np.float32)

        rank_info = compute_panel_scores_and_rank(metrics, is_tier1_clean=bool(metrics["is_tier1_clean"]))
        metrics.update(rank_info)

        # Save compact decoded rollout cache for instant CPU re-rendering
        np.savez_compressed(rollout_cache_dir / f"shot_{sh}.npz", **cache_arrays)
        records.append(metrics)
        print(
            f"  [W{worker_rank} {idx_s+1}/{len(shot_metas)}] #{sh} ({metrics['archetype'][:6]}, {metrics['tier'][:5]}) "
            f"rank={metrics['hero_rank_score']:.3f} floor={metrics['worst_panel_floor']:.2f}({metrics['worst_panel_name']}) "
            f"OMV={metrics.get('mirnov_omv_corr2d', float('nan')):.2f} CC={metrics.get('mirnov_cc_corr2d', float('nan')):.2f} "
            f"Cam={metrics.get('camera_rgb_psnr_db', float('nan')):.1f}dB Ip={metrics.get('ip_nrmse', float('nan')):.2f} "
            f"Te={metrics.get('thomson_te_nrmse', float('nan')):.2f} ne={metrics.get('thomson_ne_nrmse', float('nan')):.2f} "
            f"SXR=({metrics.get('sxr_upper_r', float('nan')):.2f},{metrics.get('sxr_lower_r', float('nan')):.2f}) "
            f"EOS_err={metrics.get('eos_err_ms', float('nan')):+.0f}ms ({time.time() - ts:.1f}s)",
            flush=True,
        )

    peak_vram = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 2) if device.type == "cuda" else 0.0
    result_queue.put({"worker": worker_rank, "step": int(bundle.step), "peak_vram_gb": peak_vram, "records": records})


# ---------------------------------------------------------------------------
# Publication-Grade All-Diagnostic Plotting (Runs Cleanly on CPU / node13)
# ---------------------------------------------------------------------------


def _smart_ylim(
    g: np.ndarray,
    p: np.ndarray,
    k0: int,
    f_eos_true: int,
    *,
    zero_based: bool = True,
    clip_post_eos_outliers: bool = False,
    skip_seed_for_scale: bool = False,
) -> tuple[float, float]:
    """Compute clean, non-distorted y-limits (zero-based when appropriate, resistant to 1-frame spikes)."""
    n = len(g)
    i0 = k0 if skip_seed_for_scale else 0
    i1 = min(n, f_eos_true) if (clip_post_eos_outliers and f_eos_true > k0 + 5) else n
    g_sub = g[i0:i1]
    p_sub = p[max(k0, i0):i1]
    vals = np.concatenate([g_sub[np.isfinite(g_sub)], p_sub[np.isfinite(p_sub)]])
    if vals.size < 2:
        return (0.0, 1.0)
    if clip_post_eos_outliers:
        hi = float(np.percentile(vals, 98.0))
        lo = float(np.percentile(vals, 2.0))
    else:
        hi = float(np.max(vals))
        lo = float(np.min(vals))
    span = max(hi - lo, abs(hi) * 0.1, 1e-4)
    if zero_based and lo >= -0.15 * max(hi, 1e-4):
        return (min(0.0, lo - 0.05 * span), hi + 0.14 * span)
    return (lo - 0.10 * span, hi + 0.14 * span)


def _select_camera_leads(n_f: int, k0: int, f_eos_true: int, n_cols: int = 4) -> list[tuple[int, int]]:
    """Select n_cols well-spaced lead frames inside the live post-k0 rollout (avoiding dead post-EOS black frames)."""
    live_end = min(n_f - 1, f_eos_true - 2) if (f_eos_true > k0 + 12) else (n_f - 1)
    if live_end <= k0 + 4:
        live_end = n_f - 1
    # Standard clean spacing across the live rollout
    fracs = np.linspace(0.14, 0.88, n_cols)
    picks = []
    for fr in fracs:
        fi = int(round(k0 + fr * (live_end - k0)))
        fi = max(k0 + 2, min(n_f - 1, fi))
        picks.append((fi, (fi - k0) * 5))
    return picks


def _build_14_trace_specs(arrs: dict[str, np.ndarray], rec: dict[str, Any]) -> list[dict[str, Any]]:
    """Construct the ordered 13 raw physical 1D trace specs (+ P(EOS) makes a crisp 7x2 = 14-panel grid)."""
    n_f = int(arrs["n_frames"])
    k0 = int(arrs["k0"])
    f_eos = int(arrs.get("f_eos_true", -1))
    t_f = (np.arange(n_f) - k0) * 5.0

    def _get(k: str) -> tuple[np.ndarray, np.ndarray] | None:
        if f"{k}_gt" in arrs and f"{k}_pr" in arrs:
            return np.asarray(arrs[f"{k}_gt"], dtype=np.float64), np.asarray(arrs[f"{k}_pr"], dtype=np.float64)
        return None

    specs: list[dict[str, Any]] = []

    def _add(title: str, key: str, stat: str, *, zero_based: bool = True, clip_out: bool = False, skip_seed_scale: bool = False, is_fast_da: bool = False) -> None:
        if is_fast_da and "dalpha_fast_gt" in arrs:
            gf = np.asarray(arrs["dalpha_fast_gt"], dtype=np.float64)
            pf = np.asarray(arrs["dalpha_fast_pr"], dtype=np.float64)
            g5 = np.asarray(arrs["dalpha_5ms_gt"], dtype=np.float64)
            p5 = np.asarray(arrs["dalpha_5ms_pr"], dtype=np.float64)
            tf = np.linspace(-k0 * 5.0, (n_f - k0) * 5.0, gf.size, endpoint=False)
            specs.append({
                "title": title, "stat": stat, "t": t_f, "gt": g5, "pr": p5,
                "t_fast": tf, "gt_fast": gf, "pr_fast": pf,
                "zero_based": True, "clip_out": False, "skip_seed_scale": True,
            })
            return
        pair = _get(key)
        if pair is None:
            return
        g, p = pair
        specs.append({
            "title": title, "stat": stat, "t": t_f[: len(g)], "gt": g, "pr": p,
            "zero_based": zero_based, "clip_out": clip_out, "skip_seed_scale": skip_seed_scale,
        })

    def _fmt(val: Any, prefix: str, fmt: str = ".2f", suffix: str = "") -> str:
        if val is None or (isinstance(val, float) and not math.isfinite(val)):
            return f"{prefix}n/a"
        return f"{prefix}{val:{fmt}}{suffix}"

    _add("Plasma Current I_p (kA)", "ip",
         f"{_fmt(rec.get('ip_nrmse'), 'NRMSE=')}, {_fmt(rec.get('ip_mae_pct'), 'MAE=', '.1f', '%')}")
    _add("Divertor D-α (V, 10 kHz / 5 ms)", "dalpha",
         f"{_fmt(rec.get('dalpha_r'), 'r=')}, {_fmt(rec.get('dalpha_elm_match'), 'ELM=')}", is_fast_da=True)
    _add("Thomson Core T_e (eV)", "thomson_te",
         f"{_fmt(rec.get('thomson_te_nrmse'), 'NRMSE=')}, {_fmt(rec.get('thomson_te_mae_pct'), 'MAE=', '.1f', '%')}")
    _add("Thomson Core n_e (10¹⁹ m⁻³)", "thomson_ne",
         f"{_fmt(rec.get('thomson_ne_nrmse'), 'NRMSE=')}, {_fmt(rec.get('thomson_ne_mae_pct'), 'MAE=', '.1f', '%')}")
    _add("Core SXR Upper (V)", "sxr_upper", _fmt(rec.get("sxr_upper_r"), "r="))
    _add("Core SXR Lower (V)", "sxr_lower", _fmt(rec.get("sxr_lower_r"), "r="))
    _add("Core SXR Tangential (V)", "sxr_tangential", _fmt(rec.get("sxr_tangential_r"), "r="), skip_seed_scale=True)
    _add("Bolometer P_rad (MW)", "bolometer", _fmt(rec.get("bolometer_nrmse"), "NRMSE="))
    _add("CXRS Core Ion T_i (eV)", "cxrs_ti", _fmt(rec.get("cxrs_ti_nrmse"), "NRMSE="), clip_out=True)
    _add("PF Passive Currents RMS (kA)", "pf_passive", _fmt(rec.get("pf_passive_nrmse"), "NRMSE="))
    _add("HXR Disruption Monitor (V)", "hxr", _fmt(rec.get("hxr_nrmse"), "NRMSE="), zero_based=False)
    _add("Divertor IR OSP Heat Load (MW)", "divertor_ir", _fmt(rec.get("divertor_ir_nrmse"), "NRMSE="))
    _add("Magnetics Flux Loop (Wb)", "flux_loop", _fmt(rec.get("flux_loop_nrmse"), "NRMSE="), zero_based=False)
    return specs


def _render_column_into_spec(
    fig: plt.Figure,
    col_spec: Any,
    arrs: dict[str, np.ndarray],
    rec: dict[str, Any],
    *,
    is_single_shot: bool = False,
) -> None:
    sh = int(rec["shot"])
    n_f = int(arrs["n_frames"])
    k0 = int(arrs["k0"])
    f_eos_true = int(arrs.get("f_eos_true", -1))
    f_eos_pred = int(rec.get("f_eos_pred", -1))
    t_start_ms = -k0 * 5.0
    t_end_ms = (n_f - k0) * 5.0
    t_eos_true_ms = (f_eos_true - k0) * 5.0 if f_eos_true >= 0 else float("nan")
    t_eos_pred_ms = (f_eos_pred - k0) * 5.0 if f_eos_pred >= 0 else float("nan")

    arch_lbl = ARCHETYPE_LABELS.get(str(rec.get("archetype", "unknown")), "Held-Out Val-Report")
    coh_tag = " [Cohort-100]" if rec.get("in_cohort_100") else ""

    col_gs = gridspec.GridSpecFromSubplotSpec(
        5, 1, subplot_spec=col_spec,
        height_ratios=[1.05, 1.00, 0.92, 0.92, 4.35],
        hspace=0.25 if not is_single_shot else 0.23,
    )

    # Row 0 & 1: Mirnov OMV & CC spectrograms
    for row_i, (mkey, mname) in enumerate((
        ("mirnov_omv", f"Shot #{sh} ({arch_lbl}{coh_tag}) — Mirnov OMV"),
        ("mirnov_cc", "Mirnov CC"),
    )):
        if f"{mkey}_gt" not in arrs:
            continue
        gt_m = np.asarray(arrs[f"{mkey}_gt"], dtype=np.float32)
        pr_m = np.asarray(arrs[f"{mkey}_pr"], dtype=np.float32)
        g_m = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=col_gs[row_i], hspace=0.26)
        vmin, vmax = float(np.nanpercentile(gt_m, 8)), float(np.nanpercentile(gt_m, 99.5))
        c2d = rec.get(f"{mkey}_corr2d", float("nan"))
        rms = rec.get(f"{mkey}_rmse", float("nan"))
        for ri, (img, ttl) in enumerate((
            (gt_m, f"{mname}: Ground Truth"),
            (pr_m, f"IGNITE-MAST-v1 Open-Loop (corr2d={c2d:.3f}, RMSE={rms:.2f})"),
        )):
            ax = fig.add_subplot(g_m[ri])
            ax.imshow(
                img, aspect="auto", origin="lower", cmap="Blues", vmin=vmin, vmax=vmax,
                extent=[t_start_ms, t_end_ms, 0.0, 250.0],
            )
            ax.axvline(0.0, color="#DC2626", ls="--", lw=1.2)
            if math.isfinite(t_eos_true_ms):
                ax.axvline(t_eos_true_ms, color="#9333EA", ls=":", lw=1.0, alpha=0.85)
            ax.set_title(ttl, fontsize=9.2 if is_single_shot else 8.8, fontweight="bold", loc="left", pad=2.0)
            ax.set_ylabel("kHz", fontsize=7.8)
            ax.set_yticks([0, 125, 250])
            ax.tick_params(labelsize=7.5)
            if ri == 0:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel("Lead Time (ms)", fontsize=7.8)

    # Row 2 & 3: Visible Camera & 60 kHz RBB (4 lead times!)
    leads = _select_camera_leads(n_f, k0, f_eos_true, n_cols=4)
    for row_i, (ckey, clbl, psnr_k) in enumerate((
        ("camera", "Visible Cam", "camera_rgb_psnr_db"),
        ("rbb", "60 kHz RBB", "rbb_psnr_db"),
    ), start=2):
        if f"{ckey}_gt" not in arrs:
            continue
        gt_v = np.asarray(arrs[f"{ckey}_gt"], dtype=np.float32)
        pr_v = np.asarray(arrs[f"{ckey}_pr"], dtype=np.float32)
        psnr = rec.get(psnr_k, float("nan"))
        g_v = gridspec.GridSpecFromSubplotSpec(2, len(leads), subplot_spec=col_gs[row_i], wspace=0.05, hspace=0.14)
        for ci, (fi, ms) in enumerate(leads):
            ax_t = fig.add_subplot(g_v[0, ci])
            ax_t.imshow(gt_v[fi], cmap="inferno", vmin=0.0, vmax=1.0)
            ax_t.set_xticks([]); ax_t.set_yticks([])
            if ci == 0:
                ax_t.set_ylabel("GT", fontsize=8.3, fontweight="bold")
            badge = f" (PSNR {psnr:.1f} dB)" if (ci == 1 and math.isfinite(psnr)) else ""
            ax_t.set_title(f"{clbl} +{ms} ms{badge}", fontsize=8.0, fontweight="bold", pad=2.0)

            ax_p = fig.add_subplot(g_v[1, ci])
            ax_p.imshow(pr_v[fi], cmap="inferno", vmin=0.0, vmax=1.0)
            ax_p.set_xticks([]); ax_p.set_yticks([])
            if ci == 0:
                ax_p.set_ylabel("Gen", fontsize=8.3, fontweight="bold", color="#0072B2")

    # Row 4: Crisp 7x2 = 14-panel ALL-DIAGNOSTIC 1D grid (13 raw physical traces + P(EOS))
    specs = _build_14_trace_specs(arrs, rec)[:13]
    n_slots = len(specs) + 1
    n_rows = (n_slots + 1) // 2
    g_tr = gridspec.GridSpecFromSubplotSpec(n_rows, 2, subplot_spec=col_gs[4], wspace=0.19, hspace=0.52)

    for ti, sp in enumerate(specs):
        ax = fig.add_subplot(g_tr[ti // 2, ti % 2])
        ax.set_facecolor("white")
        ax.grid(True, color="#E5E7EB", lw=0.6)
        ax.axvspan(t_start_ms, 0.0, color="#EFF6FF", alpha=0.75, zorder=0)

        t_arr = sp["t"]
        g_arr, p_arr = sp["gt"], sp["pr"]
        if "t_fast" in sp:
            tf = sp["t_fast"]
            gf, pf = sp["gt_fast"], sp["pr_fast"]
            mf_g = np.isfinite(gf)
            mf_p = np.isfinite(pf) & (tf >= 0.0)
            if mf_g.any():
                ax.plot(tf[mf_g], gf[mf_g], color="#111111", lw=0.55, alpha=0.55, zorder=2)
            if mf_p.any():
                ax.plot(tf[mf_p], pf[mf_p], color="#0072B2", lw=0.55, alpha=0.55, zorder=2)
            # Bold 5 ms envelope overlay
            mg5 = np.isfinite(g_arr)
            mp5 = np.isfinite(p_arr) & (t_arr >= 0.0)
            if mg5.any():
                ax.plot(t_arr[mg5], g_arr[mg5], color="#111111", lw=1.25, label="GT", zorder=3)
            if mp5.any():
                ax.plot(t_arr[mp5], p_arr[mp5], color="#0072B2", lw=1.25, label="IGNITE-MAST-v1", zorder=3)
            # Scale cleanly to post-k0 fast signal (clip breakdown flash at -100ms)
            post_f = np.concatenate([gf[(tf >= 0.0) & mf_g], pf[mf_p]])
            if post_f.size >= 10:
                ax.set_ylim(0.0, max(float(np.percentile(post_f, 99.6)) * 1.18, 0.25))
        else:
            mg = np.isfinite(g_arr)
            mp_m = np.isfinite(p_arr) & (t_arr >= 0.0)
            if mg.any():
                ax.plot(t_arr[mg], g_arr[mg], color="#111111", lw=1.35, label="GT", zorder=3)
            if mp_m.any():
                ax.plot(t_arr[mp_m], p_arr[mp_m], color="#0072B2", lw=1.35, label="IGNITE-MAST-v1", zorder=3)
            ylo, yhi = _smart_ylim(
                g_arr, p_arr, k0, f_eos_true,
                zero_based=bool(sp["zero_based"]),
                clip_post_eos_outliers=bool(sp["clip_out"]),
                skip_seed_for_scale=bool(sp["skip_seed_scale"]),
            )
            ax.set_ylim(ylo, yhi)

        ax.axvline(0.0, color="#DC2626", ls="--", lw=1.0, zorder=4)
        if math.isfinite(t_eos_true_ms):
            ax.axvline(t_eos_true_ms, color="#9333EA", ls=":", lw=0.9, alpha=0.75, zorder=4)
        ax.set_xlim(t_start_ms, t_end_ms)
        ax.set_title(f"{sp['title']} ({sp['stat']})", fontsize=7.9, fontweight="bold", loc="left", pad=2.0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(labelsize=7.1)
        if ti == 0:
            ax.legend(loc="upper right", fontsize=6.8, frameon=True, facecolor="white", edgecolor="#D1D5DB")
        if ti // 2 == n_rows - 1:
            ax.set_xlabel("Lead Time (ms)", fontsize=7.4)

    # Last panel: Termination Head P(EOS)
    eos_slot = len(specs)
    ax_e = fig.add_subplot(g_tr[eos_slot // 2, eos_slot % 2])
    ax_e.set_facecolor("white")
    ax_e.grid(True, color="#E5E7EB", lw=0.6)
    ax_e.axvspan(t_start_ms, 0.0, color="#EFF6FF", alpha=0.75, zorder=0)
    t_f = (np.arange(n_f) - k0) * 5.0
    if "term_p_eos" in arrs:
        pe = np.asarray(arrs["term_p_eos"], dtype=np.float64)[:n_f]
        ax_e.plot(t_f, pe, color="#D97706", lw=1.55, label="P(EOS | Gen)", zorder=3)
        if "term_p_disr" in arrs:
            pd = np.asarray(arrs["term_p_disr"], dtype=np.float64)[:n_f]
            ax_e.plot(t_f, pd, color="#DC2626", lw=1.0, ls="--", alpha=0.8, label="P(Disrupt)", zorder=3)
    ax_e.axvline(0.0, color="#DC2626", ls="--", lw=1.0, zorder=4)
    ax_e.axhline(0.5, color="#6B7280", ls=":", lw=0.9)
    if math.isfinite(t_eos_true_ms):
        ax_e.axvline(t_eos_true_ms, color="#9333EA", ls="--", lw=1.2, label=f"True EOS (+{t_eos_true_ms:.0f} ms)", zorder=5)
    if math.isfinite(t_eos_pred_ms):
        ax_e.axvline(t_eos_pred_ms, color="#059669", ls="-.", lw=1.2, label=f"Pred EOS (+{t_eos_pred_ms:.0f} ms)", zorder=5)
    ax_e.set_xlim(t_start_ms, t_end_ms)
    ax_e.set_ylim(-0.05, 1.06)
    err_v = rec.get("eos_err_ms", float("nan"))
    err_s = f"Δt={err_v:+.0f} ms" if (isinstance(err_v, (int, float)) and math.isfinite(err_v)) else "EOS n/a"
    ax_e.set_title(f"Termination Head P(EOS) ({err_s})", fontsize=7.9, fontweight="bold", loc="left", pad=2.0)
    ax_e.set_xlabel("Lead Time (ms)", fontsize=7.4)
    ax_e.spines["top"].set_visible(False)
    ax_e.spines["right"].set_visible(False)
    ax_e.tick_params(labelsize=7.1)
    ax_e.legend(loc="upper left", fontsize=6.0, ncol=2, frameon=True, facecolor="white", edgecolor="#D1D5DB")


def render_2shot_hero(
    pair_recs: list[dict[str, Any]],
    rollout_cache_dir: Path,
    out_stem: Path,
    title_meta: dict[str, Any],
) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "#333333", "axes.linewidth": 0.8})
    step = int(title_meta.get("step", 0))
    fig = plt.figure(figsize=(20.5, 27.5), dpi=160, facecolor="white")
    fig.suptitle(
        f"IGNITE-MAST-v1 (951M, Zero Derived EFIT) — Held-Out val_report All-Diagnostic Showcase",
        fontsize=15.5, fontweight="bold", y=0.988, color="#111111",
    )
    fig.text(
        0.5, 0.972,
        f"100% Out-of-Sample MAST val_report Open-Loop Rollouts (100 ms seed → full discharge through EOS; "
        f"19 raw diagnostics + 4 registers, zero derived EFIT; T={title_meta.get('temperature', 0.95)}, "
        f"Gumbel fast={title_meta.get('fast_gumbel', 1.5)} / slow={title_meta.get('slow_gumbel', 0.5)}).",
        ha="center", va="top", fontsize=10.2, color="#374151",
    )
    outer = gridspec.GridSpec(1, 2, wspace=0.14, left=0.042, right=0.985, top=0.955, bottom=0.025)
    for col_i, rec in enumerate(pair_recs[:2]):
        arrs = dict(np.load(rollout_cache_dir / f"shot_{int(rec['shot'])}.npz"))
        _render_column_into_spec(fig, outer[col_i], arrs, rec, is_single_shot=False)

    out_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_stem.with_suffix(".png"), dpi=160, facecolor="white")
    fig.savefig(out_stem.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)
    print(f"Rendered 2-shot showcase: {out_stem.with_suffix('.png')} & .pdf", flush=True)


def render_single_shot_hero(
    rec: dict[str, Any],
    rollout_cache_dir: Path,
    out_stem: Path,
    title_meta: dict[str, Any],
) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "#333333", "axes.linewidth": 0.8})
    step = int(title_meta.get("step", 0))
    sh = int(rec["shot"])
    arch_lbl = ARCHETYPE_LABELS.get(str(rec.get("archetype", "unknown")), "Held-Out Val-Report")
    fig = plt.figure(figsize=(11.8, 26.0), dpi=160, facecolor="white")
    fig.suptitle(
        f"Shot #{sh} ({arch_lbl}) — IGNITE-MAST-v1 (951M, Zero Derived EFIT)",
        fontsize=13.5, fontweight="bold", y=0.988, color="#111111",
    )
    fig.text(
        0.5, 0.971,
        f"Held-out val_report | Rank={rec.get('hero_rank_score', 0):.3f} | "
        f"Worst-Panel Floor={rec.get('worst_panel_floor', 0):.2f} ({rec.get('worst_panel_name', '')}) | "
        f"Composite={rec.get('composite_mean', 0):.3f} | 19/19 Raw Diagnostics, Zero Derived EFIT",
        ha="center", va="top", fontsize=9.4, color="#374151",
    )
    outer = gridspec.GridSpec(1, 1, left=0.070, right=0.975, top=0.953, bottom=0.025)
    arrs = dict(np.load(rollout_cache_dir / f"shot_{sh}.npz"))
    _render_column_into_spec(fig, outer[0], arrs, rec, is_single_shot=True)

    out_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_stem.with_suffix(".png"), dpi=160, facecolor="white")
    fig.savefig(out_stem.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)
    print(f"Rendered single-shot hero: {out_stem.with_suffix('.png')}", flush=True)


def write_leaderboard_markdown(ranked: list[dict[str, Any]], out_md: Path, meta: dict[str, Any]) -> None:
    lines = [
        f"# IGNITE-MAST-v1 — Held-Out `val_report` Hero Screening Leaderboard",
        "",
        f"- **Checkpoint:** `{meta.get('ckpt', '')}` (Step `{meta.get('step', 0):,}`, EMA=`{meta.get('use_ema', True)}`)",
        f"- **Shots Screened:** `{len(ranked)}` strict 19/19 `val_report` shots (`0` overlap with train/val_select/test)",
        f"- **Ranking:** `0.45 * worst_panel_floor + 0.25 * p10_panel_floor + 0.30 * composite_mean` (Tier-1 M8 19/19 preferred)",
        "",
        "| Rank | Shot | Tier | Archetype | Score | Floor (Worst) | Comp | OMV r | CC r | Cam dB | RBB dB | Ip NRMSE | Te NRMSE | ne NRMSE | SXR U/L r | D-α r/ELM | Bolo | CXRS | PFp | HXR | IR | ΔEOS |",
        "|---:|---:|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    def _f(v: Any, fmt: str = ".2f") -> str:
        return f"{v:{fmt}}" if isinstance(v, (int, float)) and math.isfinite(v) else "—"

    for idx, r in enumerate(ranked, start=1):
        tier_s = "T1-M8" if r.get("is_tier1_clean") else "T2-M9"
        coh = "*" if r.get("in_cohort_100") else ""
        lines.append(
            f"| {idx} | **{r['shot']}{coh}** | {tier_s} | {r.get('archetype','')} | "
            f"**{r['hero_rank_score']:.3f}** | {r['worst_panel_floor']:.2f} ({r['worst_panel_name']}) | {r['composite_mean']:.3f} | "
            f"{_f(r.get('mirnov_omv_corr2d'))} | {_f(r.get('mirnov_cc_corr2d'))} | "
            f"{_f(r.get('camera_rgb_psnr_db'), '.1f')} | {_f(r.get('rbb_psnr_db'), '.1f')} | "
            f"{_f(r.get('ip_nrmse'))} | {_f(r.get('thomson_te_nrmse'))} | {_f(r.get('thomson_ne_nrmse'))} | "
            f"{_f(r.get('sxr_upper_r'))}/{_f(r.get('sxr_lower_r'))} | "
            f"{_f(r.get('dalpha_r'))}/{_f(r.get('dalpha_elm_match'))} | "
            f"{_f(r.get('bolometer_nrmse'))} | {_f(r.get('cxrs_ti_nrmse'))} | {_f(r.get('pf_passive_nrmse'))} | "
            f"{_f(r.get('hxr_nrmse'))} | {_f(r.get('divertor_ir_nrmse'))} | {_f(r.get('eos_err_ms'), '+.0f')}ms |"
        )
    lines.append("")
    lines.append("`*` = member of frozen 100-shot `val_report_cohort.json`.")
    out_md.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Screen curated val_report shots & render publication-grade hero figures.")
    ap.add_argument("--ckpt", default="/models/intermediate/mast/v4_fpp_5ms/runs/v4_fpp_1b_raw_final_wsd3k",
                    help="Path to dynamics checkpoint .pt or run directory (auto-picks step3500/final).")
    ap.add_argument("--candidates_json", default=str(DEFAULT_CANDIDATES_JSON))
    ap.add_argument("--cache_dir", default=str(DEFAULT_CACHE_DIR))
    ap.add_argument("--rbb_ckpt", default=str(DEFAULT_RBB_CKPT))
    ap.add_argument("--out_dir", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--gpus", default="auto", help="Comma-separated GPU IDs (e.g. '0,1,2,3') or 'auto'.")
    ap.add_argument("--tier1_only", type=int, default=0, help="If 1, screen only Tier-1 M8 clean 19/19 shots.")
    ap.add_argument("--shots", default="", help="Optional comma-separated explicit val_report shot IDs.")
    ap.add_argument("--k0", type=int, default=20)
    ap.add_argument("--horizon", type=int, default=160)
    ap.add_argument("--n_seeds", type=int, default=1)
    ap.add_argument("--seed_base", type=int, default=0)
    ap.add_argument("--use_ema", type=int, default=1)
    ap.add_argument("--temperature", type=float, default=0.95)
    ap.add_argument("--fast_gumbel", type=float, default=1.5)
    ap.add_argument("--slow_gumbel", type=float, default=0.5)
    ap.add_argument("--decode_steps", type=int, default=10)
    ap.add_argument("--top_single", type=int, default=6, help="Number of single-shot ALL-DIAGNOSTIC figures to render.")
    ap.add_argument("--decode_only", type=int, default=0, help="If 1, run GPU screening & save rollout_cache + leaderboard without importing matplotlib.")
    ap.add_argument("--render_only", type=int, default=0, help="Skip GPU rollout; re-render from out_dir/rollout_cache on CPU.")
    ap.add_argument("--render_pair", default="", help="Optional 'shotA,shotB' for 2-shot showcase figure.")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rollout_cache_dir = out_dir / "rollout_cache"
    lb_json = out_dir / "hero_screening_leaderboard.json"
    lb_md = out_dir / "hero_screening_leaderboard.md"

    if args.render_only:
        if not lb_json.is_file():
            raise FileNotFoundError(f"--render_only requires existing {lb_json}")
        doc = json.loads(lb_json.read_text(encoding="utf-8"))
        ranked = doc["ranked_shots"]
        meta = doc["meta"]
        print(f"[Render-Only CPU Mode] Loaded {len(ranked)} screened shots from {lb_json}", flush=True)
    else:
        ckpt_path = resolve_checkpoint(args.ckpt)
        cache_dir = Path(args.cache_dir)

        cand_doc = json.loads(Path(args.candidates_json).read_text(encoding="utf-8"))
        cand_map = {int(c["shot"]): c for c in cand_doc.get("candidates", [])}

        if args.shots.strip():
            req_shots = [int(x.strip()) for x in args.shots.split(",") if x.strip()]
            shot_metas = [
                cand_map.get(s, {"shot": s, "archetype": "unknown", "tier": "custom", "is_tier1_clean": True})
                for s in req_shots
            ]
        else:
            shot_metas = list(cand_doc.get("candidates", []))
            if args.tier1_only:
                shot_metas = [c for c in shot_metas if c.get("is_tier1_clean", False)]

        verify_strict_val_report([int(c["shot"]) for c in shot_metas], cache_dir)
        print(f"Verified strict val_report integrity for all {len(shot_metas)} shots (0 train/val_select/test leak).", flush=True)

        # Resolve GPUs
        if args.gpus.strip().lower() == "auto":
            n_gpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
            gpu_ids: list[int | None] = list(range(n_gpu)) if n_gpu > 0 else [None]
        else:
            gpu_ids = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]
        n_workers = min(len(gpu_ids), max(1, len(shot_metas)))
        gpu_ids = gpu_ids[:n_workers]

        # Round-robin shard shots across workers
        shards: list[list[dict[str, Any]]] = [[] for _ in range(n_workers)]
        for i, sm in enumerate(shot_metas):
            shards[i % n_workers].append(sm)

        args_dict = {
            "ckpt": str(ckpt_path),
            "cache_dir": str(cache_dir),
            "rbb_ckpt": str(args.rbb_ckpt),
            "out_dir": str(out_dir),
            "k0": args.k0,
            "horizon": args.horizon,
            "n_seeds": args.n_seeds,
            "seed_base": args.seed_base,
            "use_ema": args.use_ema,
            "temperature": args.temperature,
            "fast_gumbel": args.fast_gumbel,
            "slow_gumbel": args.slow_gumbel,
            "decode_steps": args.decode_steps,
        }

        t_all = time.time()
        all_records: list[dict[str, Any]] = []
        peak_vrams: list[float] = []
        model_step = 0

        if n_workers == 1:
            q_local: list[dict[str, Any]] = []

            class _LocalQ:
                def put(self, obj: Any) -> None:
                    q_local.append(obj)

            _gpu_worker(0, gpu_ids[0], shards[0], args_dict, _LocalQ())
            res_list = q_local
        else:
            ctx = mp.get_context("spawn")
            q = ctx.Queue()
            procs = []
            for wi in range(n_workers):
                p = ctx.Process(target=_gpu_worker, args=(wi, gpu_ids[wi], shards[wi], args_dict, q))
                p.start()
                procs.append(p)
            res_list = [q.get() for _ in range(n_workers)]
            for p in procs:
                p.join()
                if p.exitcode != 0:
                    raise RuntimeError(f"Worker process exited with code {p.exitcode}")

        for item in res_list:
            all_records.extend(item["records"])
            peak_vrams.append(float(item["peak_vram_gb"]))
            model_step = int(item["step"])

        ranked = sorted(all_records, key=lambda r: (r["hero_rank_score"], r["worst_panel_floor"], r["composite_mean"]), reverse=True)
        meta = {
            "ckpt": str(ckpt_path),
            "step": model_step,
            "use_ema": bool(args.use_ema),
            "temperature": float(args.temperature),
            "fast_gumbel": float(args.fast_gumbel),
            "slow_gumbel": float(args.slow_gumbel),
            "k0": int(args.k0),
            "horizon": int(args.horizon),
            "n_workers": n_workers,
            "gpu_ids": gpu_ids,
            "peak_vram_gb": max(peak_vrams) if peak_vrams else 0.0,
            "wall_time_s": round(time.time() - t_all, 1),
        }
        lb_json.write_text(json.dumps({"meta": meta, "ranked_shots": ranked}, indent=2), encoding="utf-8")
        write_leaderboard_markdown(ranked, lb_md, meta)
        print(f"\nScreening complete in {meta['wall_time_s']}s! Saved leaderboard: {lb_json} & {lb_md}", flush=True)

    # Print top-10 summary table to stdout
    print("\n=== TOP SCREENED HERO SHOTS (val_report, 19/19 raw diagnostics) ===", flush=True)
    for i, r in enumerate(ranked[:12], start=1):
        print(
            f"  #{i:2d}: Shot {r['shot']} ({r['archetype']:17s} | {r['tier']:24s}) "
            f"rank={r['hero_rank_score']:.3f} floor={r['worst_panel_floor']:.2f}({r['worst_panel_name']}) "
            f"comp={r['composite_mean']:.3f} OMV={r.get('mirnov_omv_corr2d', float('nan')):.2f} "
            f"CC={r.get('mirnov_cc_corr2d', float('nan')):.2f} Cam={r.get('camera_rgb_psnr_db', float('nan')):.1f}dB "
            f"Ip={r.get('ip_nrmse', float('nan')):.2f} Te={r.get('thomson_te_nrmse', float('nan')):.2f} "
            f"ne={r.get('thomson_ne_nrmse', float('nan')):.2f} ΔEOS={r.get('eos_err_ms', float('nan')):+.0f}ms",
            flush=True,
        )

    if int(args.decode_only):
        print(f"\n[--decode_only 1] Skipping matplotlib rendering; rollout_cache & leaderboard saved in: {out_dir}", flush=True)
        return

    _ensure_matplotlib()

    # Select 2-shot showcase pair (Best H-Mode/ELM or Dynamic left + Best Disruption right, preferring Tier-1)
    by_shot = {int(r["shot"]): r for r in ranked}
    if args.render_pair.strip():
        pair_ids = [int(x.strip()) for x in args.render_pair.split(",") if x.strip()]
        pair_recs = [by_shot[s] for s in pair_ids if s in by_shot]
    else:
        t1 = [r for r in ranked if r.get("is_tier1_clean", True)] or ranked
        best_hmode = next((r for r in t1 if r.get("archetype") == "hmode_elms_mhd"), None)
        best_disr = next((r for r in t1 if r.get("archetype") == "disruption"), None)
        best_dyn = next((r for r in t1 if r.get("archetype") == "high_perf_dynamic"), None)
        left = best_hmode or best_dyn or t1[0]
        right = best_disr if (best_disr and best_disr["shot"] != left["shot"]) else next((r for r in t1 if r["shot"] != left["shot"]), left)
        pair_recs = [left, right]

    if len(pair_recs) >= 2:
        render_2shot_hero(pair_recs[:2], rollout_cache_dir, out_dir / "hero_2shot_showcase", meta)

    # Render Top-K single-shot ALL-DIAGNOSTIC hero figures (ensuring every archetype is represented)
    chosen_single: list[dict[str, Any]] = []
    seen_s: set[int] = set()
    for arch in ("hmode_elms_mhd", "disruption", "high_perf_dynamic"):
        pick = next((r for r in ranked if r.get("archetype") == arch and int(r["shot"]) not in seen_s), None)
        if pick is not None:
            chosen_single.append(pick)
            seen_s.add(int(pick["shot"]))
    for r in ranked:
        if len(chosen_single) >= int(args.top_single):
            break
        if int(r["shot"]) not in seen_s:
            chosen_single.append(r)
            seen_s.add(int(r["shot"]))

    for r in chosen_single:
        sh = int(r["shot"])
        render_single_shot_hero(r, rollout_cache_dir, out_dir / f"hero_single_shot_{sh}", meta)

    print(f"\nAll hero figures & leaderboards written to: {out_dir}", flush=True)


if __name__ == "__main__":
    main()
