#!/usr/bin/env python3
"""Presentation-Grade Animated 2D GSFit Equilibrium & Multi-Diagnostic Video Generator.

Strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`), zero GPU usage, zero tracked core edits.
Renders 16:9 widescreen (1920x1080) 15 fps (= 3x slow-motion of 5 ms tokamak frames)
both as true H.264 `.mp4` (PowerPoint/Keynote) and palette-optimized `.gif` (Google Slides).

Centerpiece visual: Direct `(R, Z)` overlay inside the real MAST limiter vessel wall of:
  - Ground Truth (`GSFit` on real magnetics): solid dark ink LCFS + slate inner flux surfaces
    (psi_N in {0.2, 0.4, 0.6, 0.8}) + `x` magnetic axis + hollow diamond X-points.
  - IGNITE-MAST-v1 (`GSFit` on zero-EFIT generated raw magnetics): bold teal dashed LCFS
    (with crisp white halo) + teal inner flux surfaces + `o` magnetic axis + X-points +
    translucent LCFS overlap shading (`GT ∩ IGNITE`).

Two layout modes:
  - `--mode full`    : 3-column full digital-twin movie (2D GSFit Overlay | Visible & 60 kHz RBB Cameras | Scrolling Ip, Te, P_rad, Mirnov + P(EOS))
  - `--mode eq_only` : Tight 2-panel slide video (Large 2D GSFit Overlay | Cameras + Scrolling Ip & Live LCFS IoU(t))

Run with `/models/envs/simbench_mhd/bin/python` (has `zarr`, `gsfit`, `PIL`, `scipy`, `matplotlib`, `torch`):
  CUDA_VISIBLE_DEVICES="" /models/envs/simbench_mhd/bin/python \
      /home/nvidia/FusionAIHub/scripts/mast/paper_figures/render_equilibrium_video.py \
      --npz <hero_screening_dir>/rollout_cache/shot_<id>.npz \
      --simbench_pt <final_v1_eval_dir>/decoded_rollouts_simbench.pt \
      --shot <id> --mode full \
      --out_stem /models/intermediate/mast/v4_fpp_5ms/eval/presentation_figures/ignite_mast_v1_equilibrium_video
"""
from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import importlib.util
import json
import math
import re
import shutil
import subprocess
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy import ndimage
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from matplotlib.path import Path as MplPath

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from style import (  # noqa: E402
    AMBER,
    DARK_SLATE,
    DEFAULT_OUT_DIR,
    GRID,
    INK,
    LIGHT_SLATE,
    MUTED,
    NAVY,
    SLATE,
    TEAL,
    TINT_AMBER,
    TINT_COND,
    TINT_NAVY,
    TINT_SLATE,
    TINT_TEAL,
    TINT_VERMILION,
    VERMILION,
    WHITE,
    apply_style,
    style_axes,
)

DEFAULT_SIMBENCH_PROTO_DIR = Path(
    "/home/nvidia/.gemini/antigravity-cli/brain/bcc5b624-1414-44f9-8e5b-a8f02bc8f385/scratch/simulatorbench_proto"
)
DEFAULT_FAIRMAST_LEVEL2 = Path("/models/mast/fairmast/level2")
DEFAULT_TOKAMARK_V1 = Path("/models/mast/tokamark/v1")
DEFAULT_FPP_CACHE = Path("/models/intermediate/mast/v4_fpp_5ms/cache")
DEFAULT_V4_CACHE = Path("/models/intermediate/mast/v4_5ms/cache")
DEFAULT_GEOM_ZARR = DEFAULT_FAIRMAST_LEVEL2 / "24649.zarr"
BUNDLED_FFMPEG_CANDIDATES = (
    Path("/models/envs/faith/lib/python3.11/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-aarch64-v9.0.2"),
)

PSI_NORM_LEVELS = (0.20, 0.40, 0.60, 0.80)


# ---------------------------------------------------------------------------
# Helpers: FFmpeg discovery, Zarr reader, Picard GS loader, X-point detector
# ---------------------------------------------------------------------------


def _find_ffmpeg() -> str | None:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg  # type: ignore
        cand = imageio_ffmpeg.get_ffmpeg_exe()
        if cand and Path(cand).is_file():
            return cand
    except Exception:
        pass
    for p in BUNDLED_FFMPEG_CANDIDATES:
        if p.is_file():
            return str(p)
    # Glob fallback under /models/envs
    for p in Path("/models/envs").glob("*/lib/python*/site-packages/imageio_ffmpeg/binaries/ffmpeg*"):
        if p.is_file():
            return str(p)
    return None


def _open_zarr_quiet(path: Path) -> Any:
    import zarr  # type: ignore
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=DeprecationWarning)
        return zarr.open(str(path), mode="r")


def _load_gs_module(proto_dir: Path = DEFAULT_SIMBENCH_PROTO_DIR) -> Any:
    p = Path(proto_dir) / "mast_gs_reconstructor.py"
    if not p.is_file():
        raise FileNotFoundError(f"mast_gs_reconstructor.py not found at {p}")
    mod_name = "_eq_video_mast_gs_reconstructor"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, p)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load spec from {p}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _frame_reduce(arr: np.ndarray, n_frames: int) -> np.ndarray:
    """Convert `(C, T)` or `(T,)` slow-channel rollout to `(C, n_frames)`."""
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim == 1:
        a = a[None, :]
    if a.shape[-1] == n_frames:
        return a[:, :n_frames]
    spf = max(1, a.shape[-1] // n_frames)
    if a.shape[-1] >= n_frames * spf:
        return a[:, : n_frames * spf].reshape(a.shape[0], n_frames, spf).mean(axis=-1)
    idx = np.linspace(0, a.shape[-1] - 1, n_frames).round().astype(np.int64)
    return a[:, idx]


def _extract_mag_from_slow(slow_dict: dict[str, Any], n_frames: int) -> dict[str, np.ndarray]:
    fl = _frame_reduce(slow_dict["magnetics-flux_loop_flux"], n_frames).T
    ccbv = _frame_reduce(slow_dict["magnetics-b_field_pol_probe_ccbv_field"], n_frames).T
    obr = _frame_reduce(slow_dict["magnetics-b_field_pol_probe_obr_field"], n_frames).T
    obv = _frame_reduce(slow_dict["magnetics-b_field_pol_probe_obv_field"], n_frames).T
    bp = np.concatenate([ccbv, obr, obv], axis=1)
    pf_c = _frame_reduce(slow_dict["pf_active-coil_current"], n_frames).T
    pf_s = _frame_reduce(slow_dict["pf_active-solenoid_current"], n_frames).T
    pf = np.concatenate([pf_c, pf_s], axis=1)
    ip = _frame_reduce(slow_dict["summary-ip"], n_frames).reshape(n_frames)
    return {"fl": fl, "bp": bp, "pf": pf, "ip": ip}


def _load_tokamark_gt_mag_series(
    shot: int, t0_s: float, n_frames: int, tokamark_dir: Path = DEFAULT_TOKAMARK_V1
) -> dict[str, np.ndarray]:
    tp = tokamark_dir / f"{int(shot)}.zarr"
    if not tp.exists():
        raise FileNotFoundError(f"TokaMark zarr not found at {tp}")
    tz = _open_zarr_quiet(tp)
    tm_mag, tm_pf, tm_sum = tz["magnetics"], tz["pf_active"], tz["summary"]
    t_mag = np.asarray(tm_mag["time"][:], dtype=np.float64)
    t_pf = np.asarray(tm_pf["time"][:], dtype=np.float64)
    t_sum = np.asarray(tm_sum["time"][:], dtype=np.float64)

    fl_all = np.asarray(tm_mag["flux_loop_flux"][:15, :], dtype=np.float64)
    ccbv_all = np.asarray(tm_mag["b_field_pol_probe_ccbv_field"][:40, :], dtype=np.float64)
    obr_all = np.asarray(tm_mag["b_field_pol_probe_obr_field"][:18, :], dtype=np.float64)
    obv_all = np.asarray(tm_mag["b_field_pol_probe_obv_field"][:18, :], dtype=np.float64)
    pfc_all = np.asarray(tm_pf["coil_current"][:10, :], dtype=np.float64)
    pfs_all = np.asarray(tm_pf["solenoid_current"][:], dtype=np.float64)
    ip_all = np.asarray(tm_sum["ip"][:], dtype=np.float64)

    t_frames = t0_s + (np.arange(n_frames, dtype=np.float64) + 0.5) * 0.005
    im = np.clip(np.searchsorted(t_mag, t_frames), 0, t_mag.size - 1)
    ipf = np.clip(np.searchsorted(t_pf, t_frames), 0, t_pf.size - 1)
    isum = np.clip(np.searchsorted(t_sum, t_frames), 0, t_sum.size - 1)

    fl = fl_all[:, im].T
    bp = np.concatenate([ccbv_all[:, im].T, obr_all[:, im].T, obv_all[:, im].T], axis=1)
    pf = np.concatenate([pfc_all[:, ipf].T, pfs_all[ipf][:, None]], axis=1)
    ip = ip_all[isum]
    return {"fl": fl, "bp": bp, "pf": pf, "ip": ip}


def _find_x_points(
    psi: np.ndarray,
    psi_axis: float,
    psi_bnd: float,
    R: np.ndarray,
    Z: np.ndarray,
    lim_mask: np.ndarray,
    lcfs_mask: np.ndarray | None = None,
) -> list[tuple[float, float]]:
    """Detect upper/lower magnetic X-points (saddle points of psi on/adjacent to the LCFS)."""
    d_psi = psi_axis - psi_bnd
    if not math.isfinite(d_psi) or abs(d_psi) < 1e-6:
        return []
    psi_n = (psi_axis - psi) / d_psi
    dR = float(R[1] - R[0])
    dZ = float(Z[1] - Z[0])
    dZ_p, dR_p = np.gradient(psi, dZ, dR)
    grad2 = dR_p ** 2 + dZ_p ** 2
    dZZ, dZR = np.gradient(dZ_p, dZ, dR)
    dRZ, dRR = np.gradient(dR_p, dZ, dR)
    hess_det = dRR * dZZ - dZR * dRZ

    # Candidate saddle points: inside limiter, adjacent to LCFS separatrix, above/below midplane
    Rg, Zg = np.meshgrid(R, Z)
    local_min = (grad2 == ndimage.minimum_filter(grad2, size=5))
    near_lcfs = ndimage.binary_dilation(lcfs_mask, iterations=3) if lcfs_mask is not None else np.ones_like(lim_mask)
    cand = (
        lim_mask
        & near_lcfs
        & local_min
        & (hess_det < 0.0)
        & (psi_n >= 0.88)
        & (psi_n <= 1.15)
        & (np.abs(Zg) >= 0.35)
        & (Rg >= 0.30)
        & (Rg <= 1.35)
    )
    izs, irs = np.nonzero(cand)
    if izs.size == 0:
        return []
    pts: list[tuple[float, float, float]] = []
    for iz, ir in zip(izs, irs):
        # Score by proximity to psi_n=1 and low |grad psi|
        score = abs(float(psi_n[iz, ir]) - 1.0) + 0.5 * math.sqrt(float(grad2[iz, ir])) / max(abs(d_psi), 1e-4)
        pts.append((score, float(R[ir]), float(Z[iz])))
    # Keep at most 1 upper and 1 lower X-point
    out: list[tuple[float, float]] = []
    upper = sorted([p for p in pts if p[2] > 0.0], key=lambda x: x[0])
    lower = sorted([p for p in pts if p[2] < 0.0], key=lambda x: x[0])
    if upper:
        out.append((upper[0][1], upper[0][2]))
    if lower:
        out.append((lower[0][1], lower[0][2]))
    return out


def _load_shot_limiter_wall(shot: int, level2_dir: Path = DEFAULT_FAIRMAST_LEVEL2) -> tuple[np.ndarray, np.ndarray]:
    for cand in (level2_dir / f"{int(shot)}.zarr", DEFAULT_GEOM_ZARR):
        if cand.exists():
            z = _open_zarr_quiet(cand)
            if "wall" in z and "limiter_r" in z["wall"] and "limiter_z" in z["wall"]:
                lr = np.asarray(z["wall"]["limiter_r"][:], dtype=np.float64)
                lz = np.asarray(z["wall"]["limiter_z"][:], dtype=np.float64)
                if lr.size >= 10:
                    return lr, lz
    raise FileNotFoundError(f"Could not find MAST limiter wall for shot {shot}")


def _resolve_t0_s(shot: int) -> float:
    import torch
    for cdir in (DEFAULT_FPP_CACHE, DEFAULT_V4_CACHE):
        p = cdir / f"{int(shot)}.pt"
        if p.is_file():
            ce = torch.load(p, map_location="cpu", weights_only=False)
            if "t0_s" in ce:
                return float(ce["t0_s"])
    # Fallback: read FAIR-MAST summary-ip 50 kA crossing
    zp = DEFAULT_FAIRMAST_LEVEL2 / f"{int(shot)}.zarr"
    if zp.exists():
        z = _open_zarr_quiet(zp)
        t = np.asarray(z["summary"]["time"][:], dtype=np.float64)
        ip = np.abs(np.asarray(z["summary"]["ip"][:], dtype=np.float64))
        hits = np.flatnonzero(ip >= 50_000.0)
        if hits.size > 0:
            return float(max(t[0], t[hits[0]] - 0.050))
    return -0.05


# ---------------------------------------------------------------------------
# Unified Data Assembly (NPZ + SimBench PT + Legacy Bundle + Level2 GT)
# ---------------------------------------------------------------------------


def load_video_inputs(
    *,
    shot_id: int | None,
    npz_path: Path | None,
    simbench_pt: Path | None,
    bundle_path: Path | None,
    gsfit_cache: Path | None,
) -> dict[str, Any]:
    """Assemble synchronized magnetics, cameras, Mirnov, and 1D traces on CPU."""
    import torch

    data: dict[str, Any] = {
        "shot": shot_id,
        "n_frames": None,
        "k0": 20,
        "t0_s": None,
        "f_eos_true": -1,
        "gt_mag": None,
        "pr_mag": None,
        "camera": None,
        "rbb": None,
        "mirnov_cc": None,
        "ip_gt": None,
        "ip_pr": None,
        "te_gt": None,
        "te_pr": None,
        "bolo_gt": None,
        "bolo_pr": None,
        "eos": None,
        "gs_precomputed": None,
    }

    # 1. Primary hero rollout `.npz` (cameras, Mirnov, true axis-aligned Te, Bolometer, Ip, P(EOS))
    if npz_path is not None and Path(npz_path).is_file():
        arrs = dict(np.load(npz_path, allow_pickle=False))
        if data["shot"] is None:
            m = re.search(r"shot_(\d+)", Path(npz_path).stem)
            if m:
                data["shot"] = int(m.group(1))
        data["n_frames"] = int(arrs["n_frames"])
        data["k0"] = int(arrs["k0"])
        if "f_eos_true" in arrs:
            data["f_eos_true"] = int(arrs["f_eos_true"])
        if "camera_gt" in arrs and "camera_pr" in arrs:
            data["camera"] = {
                "gt": np.asarray(arrs["camera_gt"], dtype=np.float32),
                "pr": np.asarray(arrs["camera_pr"], dtype=np.float32),
            }
        if "rbb_gt" in arrs and "rbb_pr" in arrs:
            data["rbb"] = {
                "gt": np.asarray(arrs["rbb_gt"], dtype=np.float32),
                "pr": np.asarray(arrs["rbb_pr"], dtype=np.float32),
            }
        if "mirnov_cc_gt" in arrs and "mirnov_cc_pr" in arrs:
            data["mirnov_cc"] = {
                "gt": np.asarray(arrs["mirnov_cc_gt"], dtype=np.float32),
                "pr": np.asarray(arrs["mirnov_cc_pr"], dtype=np.float32),
            }
        elif "mirnov_omv_gt" in arrs and "mirnov_omv_pr" in arrs:
            data["mirnov_cc"] = {
                "gt": np.asarray(arrs["mirnov_omv_gt"], dtype=np.float32),
                "pr": np.asarray(arrs["mirnov_omv_pr"], dtype=np.float32),
            }
        for dst, src in [
            ("ip", "ip"),
            ("te", "thomson_te"),
            ("bolo", "bolometer"),
        ]:
            if f"{src}_gt" in arrs and f"{src}_pr" in arrs:
                data[f"{dst}_gt"] = np.asarray(arrs[f"{src}_gt"], dtype=np.float64)
                data[f"{dst}_pr"] = np.asarray(arrs[f"{src}_pr"], dtype=np.float64)
        if "term_p_eos" in arrs:
            data["eos"] = np.asarray(arrs["term_p_eos"], dtype=np.float64)
        # Direct 103-ch magnetics inside npz if saved
        if all(f"{k}_pr" in arrs for k in ("fl", "bp", "pf", "ip")):
            data["pr_mag"] = {
                "fl": np.asarray(arrs["fl_pr"], dtype=np.float64),
                "bp": np.asarray(arrs["bp_pr"], dtype=np.float64),
                "pf": np.asarray(arrs["pf_pr"], dtype=np.float64),
                "ip": np.asarray(arrs["ip_pr"], dtype=np.float64) * (1e3 if np.nanmax(np.abs(arrs["ip_pr"])) < 5e3 else 1.0),
            }
        if all(f"{k}_gt" in arrs for k in ("fl", "bp", "pf", "ip")):
            data["gt_mag"] = {
                "fl": np.asarray(arrs["fl_gt"], dtype=np.float64),
                "bp": np.asarray(arrs["bp_gt"], dtype=np.float64),
                "pf": np.asarray(arrs["pf_gt"], dtype=np.float64),
                "ip": np.asarray(arrs["ip_gt"], dtype=np.float64) * (1e3 if np.nanmax(np.abs(arrs["ip_gt"])) < 5e3 else 1.0),
            }

    # 2. Optional legacy `.pt` rollout bundle (for cameras / Mirnov / Bolometer / P(EOS) during dry-run tests)
    if bundle_path is not None and Path(bundle_path).is_file():
        b = torch.load(bundle_path, map_location="cpu", weights_only=False)
        slist = b.get("shot_data", [])
        if data["shot"] is None and slist:
            data["shot"] = int(slist[0]["shot"])
        matches = [s for s in slist if int(s["shot"]) == int(data["shot"])]
        if matches:
            sd = matches[0]
            if data["n_frames"] is None:
                data["n_frames"] = int(sd["n_frames"])
                data["k0"] = int(sd["k0"])
            if data["camera"] is None and sd.get("camera") is not None:
                data["camera"] = {
                    "gt": np.asarray(sd["camera"]["gt"], dtype=np.float32),
                    "pr": np.asarray(sd["camera"]["gen"], dtype=np.float32),
                }
            if data["rbb"] is None and sd.get("rbb") is not None:
                data["rbb"] = {
                    "gt": np.asarray(sd["rbb"]["gt"], dtype=np.float32),
                    "pr": np.asarray(sd["rbb"]["gen"], dtype=np.float32),
                }
            if data["mirnov_cc"] is None and (sd.get("mirnov") or {}).get("mirnov_cc") is not None:
                mc = sd["mirnov"]["mirnov_cc"]
                data["mirnov_cc"] = {
                    "gt": np.asarray(mc["gt"], dtype=np.float32),
                    "pr": np.asarray(mc["gen"], dtype=np.float32),
                }
            traces = sd.get("traces") or {}
            if data["bolo_gt"] is None:
                for tk, tv in traces.items():
                    if "bolometer" in tk.lower():
                        data["bolo_gt"] = np.asarray(tv[0], dtype=np.float64)
                        data["bolo_pr"] = np.asarray(tv[1], dtype=np.float64)
                        break
            if data["eos"] is None and sd.get("term_p_eos") is not None:
                data["eos"] = np.asarray(sd["term_p_eos"], dtype=np.float64)

    # 3. Decoded 103-ch SimBench magnetics `.pt` (from v4_eval_rollout / rigor suite)
    if simbench_pt is not None and Path(simbench_pt).is_file():
        doc = torch.load(simbench_pt, map_location="cpu", weights_only=False)
        shots_map = doc.get("shots", doc)
        if data["shot"] is None:
            data["shot"] = int(next(iter(shots_map.keys())))
        rec = shots_map.get(int(data["shot"])) or shots_map.get(str(data["shot"]))
        if rec is None:
            raise KeyError(f"Shot {data['shot']} not found in {simbench_pt}")
        nf = int(rec.get("n_frames", data["n_frames"] or 100))
        if data["n_frames"] is None:
            data["n_frames"] = nf
            data["k0"] = int(rec.get("k0", 20))
        else:
            nf = min(nf, int(data["n_frames"]))
            data["n_frames"] = nf
        if "slow" in rec and "rollout" in rec["slow"]:
            slow_ro = rec["slow"]["rollout"]
            data["pr_mag"] = _extract_mag_from_slow(slow_ro, nf)
            # Also pull true core Thomson Te (eV) from slow_ro if not yet present
            if data["te_pr"] is None and "thomson_scattering-t_e" in slow_ro:
                te2 = np.asarray(slow_ro["thomson_scattering-t_e"], dtype=np.float64)[:, :nf]
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    data["te_pr"] = np.nanpercentile(te2[35:85, :], 90.0, axis=0)
        elif all(k in rec for k in ("fl", "bp", "pf", "ip")):
            data["pr_mag"] = {k: np.asarray(rec[k], dtype=np.float64)[:nf] for k in ("fl", "bp", "pf", "ip")}

    if data["shot"] is None:
        raise ValueError("Could not infer shot ID. Pass --shot <id> explicitly.")
    sh = int(data["shot"])
    data["t0_s"] = _resolve_t0_s(sh)

    # 4. Ground-Truth 103-ch raw magnetics from TokaMark v1 zarr (always exact!)
    if data["gt_mag"] is None and data["n_frames"] is not None:
        data["gt_mag"] = _load_tokamark_gt_mag_series(sh, float(data["t0_s"]), int(data["n_frames"]))

    if data["ip_gt"] is None and data["gt_mag"] is not None:
        data["ip_gt"] = data["gt_mag"]["ip"] * 1e-3
    if data["ip_pr"] is None and data["pr_mag"] is not None:
        data["ip_pr"] = data["pr_mag"]["ip"] * 1e-3

    # Fill GT Thomson Te from FAIR-MAST level2 if predicted Te exists but GT Te missing
    if data["te_gt"] is None and data["n_frames"] is not None:
        zp = DEFAULT_FAIRMAST_LEVEL2 / f"{sh}.zarr"
        if zp.exists():
            z = _open_zarr_quiet(zp)
            if "thomson_scattering" in z and "t_e" in z["thomson_scattering"]:
                ts = z["thomson_scattering"]
                t_ts = np.asarray(ts["time"][:], dtype=np.float64)
                te_raw = np.asarray(ts["t_e"][:], dtype=np.float64)
                t_frames = float(data["t0_s"]) + (np.arange(int(data["n_frames"])) + 0.5) * 0.005
                its = np.clip(np.searchsorted(t_ts, t_frames), 0, t_ts.size - 1)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    if te_raw.ndim == 2 and te_raw.shape[0] == t_ts.size:
                        te_sel = te_raw[its, :]
                        data["te_gt"] = np.nanpercentile(te_sel[:, 35:85] if te_sel.shape[1] >= 85 else te_sel, 90.0, axis=1)
                    elif te_raw.ndim == 2 and te_raw.shape[1] == t_ts.size:
                        te_sel = te_raw[:, its]
                        data["te_gt"] = np.nanpercentile(te_sel[35:85, :] if te_sel.shape[0] >= 85 else te_sel, 90.0, axis=0)

    # 5. Optional precomputed GS cache
    if gsfit_cache is not None and Path(gsfit_cache).is_file():
        data["gs_precomputed"] = dict(np.load(gsfit_cache, allow_pickle=False))

    return data


# ---------------------------------------------------------------------------
# Fast CPU GSFit Frame Solver
# ---------------------------------------------------------------------------


def solve_equilibrium_sequence(
    data: dict[str, Any],
    frame_indices: list[int],
    *,
    proto_dir: Path = DEFAULT_SIMBENCH_PROTO_DIR,
    save_cache_path: Path | None = None,
) -> tuple[Any, list[dict[str, Any]]]:
    """Run independent magnetics-only Grad-Shafranov reconstruction on GT & Model frames."""
    gs_mod = _load_gs_module(proto_dir)
    mach = gs_mod.MASTMachineModel.from_fairmast_zarr(DEFAULT_GEOM_ZARR)

    gt_mag = data["gt_mag"]
    pr_mag = data["pr_mag"]
    if gt_mag is None or pr_mag is None:
        raise ValueError(
            "103-channel raw magnetics required for GSFit equilibrium overlay. "
            "Pass --simbench_pt <decoded_rollouts_simbench.pt> or an --npz containing fl/bp/pf/ip arrays."
        )

    k0 = int(data["k0"])
    t_start = time.time()
    solved: list[dict[str, Any]] = []

    for fi in frame_indices:
        ip_g = float(gt_mag["ip"][fi])
        ip_p = float(pr_mag["ip"][fi])
        # During conditioning window (fi < k0), model receives exact history
        if fi < k0:
            fl_p, bp_p, pf_p, ip_p_use = gt_mag["fl"][fi], gt_mag["bp"][fi], gt_mag["pf"][fi], ip_g
        else:
            fl_p, bp_p, pf_p, ip_p_use = pr_mag["fl"][fi], pr_mag["bp"][fi], pr_mag["pf"][fi], ip_p

        active_g = math.isfinite(ip_g) and abs(ip_g) >= 35_000.0
        active_p = math.isfinite(ip_p_use) and abs(ip_p_use) >= 35_000.0

        r_gt = (
            gs_mod.reconstruct_equilibrium_magnetics_only(
                mach, fl_meas=gt_mag["fl"][fi], bp_meas=gt_mag["bp"][fi], pf_currents=gt_mag["pf"][fi], ip_meas=ip_g
            )
            if active_g else None
        )
        r_pr = (
            r_gt if (fi < k0 and r_gt is not None) else (
                gs_mod.reconstruct_equilibrium_magnetics_only(
                    mach, fl_meas=fl_p, bp_meas=bp_p, pf_currents=pf_p, ip_meas=ip_p_use
                )
                if active_p else None
            )
        )

        iou = float("nan")
        dr_cm = float("nan")
        dz_cm = float("nan")
        xpts_gt: list[tuple[float, float]] = []
        xpts_pr: list[tuple[float, float]] = []
        if r_gt is not None:
            xpts_gt = _find_x_points(r_gt["psi"], r_gt["psi_axis"], r_gt["psi_boundary"], mach.R, mach.Z, mach.lim_mask, r_gt["lcfs_mask"])
        if r_pr is not None:
            xpts_pr = xpts_gt if (fi < k0) else _find_x_points(
                r_pr["psi"], r_pr["psi_axis"], r_pr["psi_boundary"], mach.R, mach.Z, mach.lim_mask, r_pr["lcfs_mask"]
            )
        if r_gt is not None and r_pr is not None:
            iou = float(gs_mod.lcfs_mask_iou(r_gt["lcfs_mask"], r_pr["lcfs_mask"]))
            dr_cm = abs(float(r_pr["r_mag"]) - float(r_gt["r_mag"])) * 100.0
            dz_cm = abs(float(r_pr["z_mag"]) - float(r_gt["z_mag"])) * 100.0

        solved.append({
            "frame": int(fi),
            "t_ms": (int(fi) - k0) * 5.0,
            "is_cond": bool(fi < k0),
            "ip_gt_ka": ip_g * 1e-3,
            "ip_pr_ka": ip_p_use * 1e-3,
            "r_gt": r_gt,
            "r_pr": r_pr,
            "iou": iou,
            "dr_cm": dr_cm,
            "dz_cm": dz_cm,
            "xpts_gt": xpts_gt,
            "xpts_pr": xpts_pr,
        })

    elapsed = time.time() - t_start
    valid_ious = [s["iou"] for s in solved if not s["is_cond"] and math.isfinite(s["iou"])]
    mean_iou = float(np.mean(valid_ious)) if valid_ious else float("nan")
    print(f"[GSFit] Solved {len(solved)} frames in {elapsed:.2f}s (open-loop mean LCFS IoU = {mean_iou:.3f})", flush=True)

    if save_cache_path is not None:
        save_cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            save_cache_path,
            frames=np.array([s["frame"] for s in solved], dtype=np.int64),
            ious=np.array([s["iou"] for s in solved], dtype=np.float32),
            dr_cm=np.array([s["dr_cm"] for s in solved], dtype=np.float32),
            dz_cm=np.array([s["dz_cm"] for s in solved], dtype=np.float32),
        )
    return mach, solved


# ---------------------------------------------------------------------------
# 2D Equilibrium Overlay Drawing Helper
# ---------------------------------------------------------------------------


def _normalized_psi_upsampled(
    res: dict[str, Any], R: np.ndarray, Z: np.ndarray, zoom: int = 3
) -> tuple[np.ndarray, np.ndarray, np.ma.MaskedArray, np.ndarray]:
    """Compute silky-smooth upsampled psi_N(Z, R) directly from continuous psi (zero Gibbs ringing!)."""
    d_psi = float(res["psi_axis"]) - float(res["psi_boundary"])
    if abs(d_psi) < 1e-6:
        psi_n = np.full_like(res["psi"], 2.0)
    else:
        psi_n = (float(res["psi_axis"]) - res["psi"]) / d_psi
    # Upsample the CONTINUOUS unmasked psi_n first (zero step discontinuity -> zero ringing dots!)
    near_pl = ndimage.binary_dilation(res["lcfs_mask"], iterations=2).astype(np.float32)
    if zoom > 1:
        R_hi = np.linspace(float(R[0]), float(R[-1]), (R.size - 1) * zoom + 1)
        Z_hi = np.linspace(float(Z[0]), float(Z[-1]), (Z.size - 1) * zoom + 1)
        zf = (R_hi.size / R.size, Z_hi.size / Z.size)
        psi_hi = ndimage.zoom(psi_n, zoom=zf, order=3)
        near_hi = ndimage.zoom(near_pl, zoom=zf, order=1) >= 0.40
        mask_hi = ndimage.zoom(res["lcfs_mask"].astype(np.float32), zoom=zf, order=1) >= 0.45
        psi_masked = np.ma.masked_where(~near_hi, psi_hi)
        return R_hi, Z_hi, psi_masked, mask_hi
    return R, Z, np.ma.masked_where(near_pl < 0.5, psi_n), res["lcfs_mask"].astype(bool)


def _draw_mast_vessel_static(ax: plt.Axes, lim_r: np.ndarray, lim_z: np.ndarray) -> None:
    """Draw the exact MAST poloidal limiter vessel wall with clean metallic shading."""
    lr = np.append(lim_r, lim_r[0])
    lz = np.append(lim_z, lim_z[0])

    outer_r = [0.0, 2.0, 2.0, 0.0, 0.0]
    outer_z = [-2.0, -2.0, 2.0, 2.0, -2.0]
    ax.fill(outer_r, outer_z, color="#F1F5F9", zorder=0)
    ax.fill(lr, lz, color=WHITE, zorder=1)
    ax.plot(lr, lz, color=DARK_SLATE, linewidth=1.8, zorder=3)

    ax.grid(True, color=GRID, linewidth=0.65, alpha=0.85, zorder=2)
    ax.axhline(0.0, color=LIGHT_SLATE, linestyle=":", linewidth=0.8, zorder=2)

    ax.set_xlim(0.14, 1.72)
    ax.set_ylim(-1.62, 1.62)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Major Radius $R$ (m)", fontsize=9.3, color=DARK_SLATE, labelpad=3)
    ax.set_ylabel("Vertical Position $Z$ (m)", fontsize=9.3, color=DARK_SLATE, labelpad=3)
    ax.tick_params(labelsize=8.4)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(LIGHT_SLATE)
        ax.spines[sp].set_linewidth(0.9)


def _draw_equilibrium_overlay_frame(
    ax: plt.Axes,
    mach: Any,
    entry: dict[str, Any],
    model_name: str,
) -> list[Any]:
    """Draw GT vs. IGNITE direct equilibrium overlay onto `ax`, returning artists to clear next frame."""
    artists: list[Any] = []
    r_gt = entry["r_gt"]
    r_pr = entry["r_pr"]

    # 1. Translucent LCFS overlap shading (teal = GT ∩ IGNITE, faint vermilion = mismatch fringe)
    if r_gt is not None and r_pr is not None:
        R_hi, Z_hi, psi_g, _ = _normalized_psi_upsampled(r_gt, mach.R, mach.Z, zoom=3)
        _, _, psi_p, _ = _normalized_psi_upsampled(r_pr, mach.R, mach.Z, zoom=3)
        in_g = (~psi_g.mask) & (psi_g.data <= 1.0)
        in_p = (~psi_p.mask) & (psi_p.data <= 1.0)
        inter = (in_g & in_p).astype(np.float32)
        diff = (in_g ^ in_p).astype(np.float32)
        if inter.any():
            artists.append(ax.contourf(R_hi, Z_hi, inter, levels=[0.5, 1.5], colors=[TEAL], alpha=0.14, zorder=3))
        if diff.any():
            artists.append(ax.contourf(R_hi, Z_hi, diff, levels=[0.5, 1.5], colors=[VERMILION], alpha=0.14, zorder=3))
    else:
        psi_g = psi_p = R_hi = Z_hi = None
        if r_gt is not None:
            R_hi, Z_hi, psi_g, _ = _normalized_psi_upsampled(r_gt, mach.R, mach.Z, zoom=3)
            in_g = (~psi_g.mask) & (psi_g.data <= 1.0)
            artists.append(ax.contourf(R_hi, Z_hi, in_g.astype(np.float32), levels=[0.5, 1.5], colors=[NAVY], alpha=0.10, zorder=3))
        if r_pr is not None:
            R_hi, Z_hi, psi_p, _ = _normalized_psi_upsampled(r_pr, mach.R, mach.Z, zoom=3)

    # 2. Ground Truth inner flux surfaces + silky-smooth solid dark-ink LCFS (psi_N = 1.0) + axis (x) + X-points
    if r_gt is not None and psi_g is not None:
        c_gin = ax.contour(R_hi, Z_hi, psi_g, levels=PSI_NORM_LEVELS, colors=[SLATE], linewidths=0.85, alpha=0.60, zorder=4)
        c_glcfs = ax.contour(R_hi, Z_hi, psi_g, levels=[1.0], colors=[INK], linewidths=2.6, zorder=6)
        artists.extend([c_gin, c_glcfs])
        if math.isfinite(r_gt["r_mag"]) and math.isfinite(r_gt["z_mag"]):
            artists.extend(ax.plot([r_gt["r_mag"]], [r_gt["z_mag"]], marker="x", color=INK, ms=8.0, mew=2.1, ls="none", zorder=8))
        for xr, xz in entry["xpts_gt"]:
            artists.extend(ax.plot([xr], [xz], marker="D", color=INK, mfc=WHITE, ms=5.8, mew=1.4, ls="none", zorder=8))

    # 3. IGNITE-MAST-v1 inner flux surfaces + silky-smooth bold teal dashed LCFS (with halo) + axis (o) + X-points
    if r_pr is not None and psi_p is not None:
        c_pin = ax.contour(R_hi, Z_hi, psi_p, levels=PSI_NORM_LEVELS, colors=[TEAL], linewidths=0.95, linestyles="--", alpha=0.72, zorder=5)
        c_halo = ax.contour(R_hi, Z_hi, psi_p, levels=[1.0], colors=[WHITE], linewidths=4.4, alpha=0.70, zorder=6.5)
        c_plcfs = ax.contour(R_hi, Z_hi, psi_p, levels=[1.0], colors=[TEAL], linewidths=2.7, linestyles=[(0, (5.5, 2.5))], zorder=7)
        artists.extend([c_pin, c_halo, c_plcfs])
        if math.isfinite(r_pr["r_mag"]) and math.isfinite(r_pr["z_mag"]):
            artists.extend(ax.plot([r_pr["r_mag"]], [r_pr["z_mag"]], marker="o", color=TEAL, mec=WHITE, mew=1.1, ms=6.8, ls="none", zorder=9))
        for xr, xz in entry["xpts_pr"]:
            artists.extend(ax.plot([xr], [xz], marker="+", color=TEAL, ms=7.6, mew=1.9, ls="none", zorder=9))

    if r_gt is None and r_pr is None:
        txt = ax.text(
            0.90, 0.0, "Pre-Breakdown /\nPost-Quench\n(|Ip| < 35 kA)",
            ha="center", va="center", fontsize=10.0, fontweight="bold", color=SLATE,
            bbox=dict(boxstyle="round,pad=0.35", facecolor=TINT_SLATE, edgecolor=LIGHT_SLATE),
            zorder=10,
        )
        artists.append(txt)

    return artists


def _clear_artists(artists: list[Any]) -> None:
    for a in artists:
        try:
            a.remove()
        except Exception:
            for col in getattr(a, "collections", ()):
                try:
                    col.remove()
                except Exception:
                    pass


# ---------------------------------------------------------------------------
# Video Renderer (16:9 1920x1080 MP4 + Optimized GIF)
# ---------------------------------------------------------------------------


def _render_video_frames(
    data: dict[str, Any],
    mach: Any,
    solved: list[dict[str, Any]],
    lim_r: np.ndarray,
    lim_z: np.ndarray,
    *,
    mode: str = "full",
    model_name: str = "IGNITE-MAST-v1",
    fps: int = 15,
    out_stem: Path,
    gif_width: int = 1280,
    save_keyframe_png: Path | None = None,
) -> dict[str, Path]:
    apply_style(base_font=9.5)
    sh = int(data["shot"])
    n_f = int(data["n_frames"])
    k0 = int(data["k0"])
    t_all = (np.arange(n_f) - k0) * 5.0

    # Exact 1920x1080 widescreen canvas (12.8 x 7.2 in @ 150 dpi)
    dpi = 150
    fig = plt.figure(figsize=(12.8, 7.2), dpi=dpi, facecolor=WHITE)

    # Top header bar (crisp concise title with generous whitespace before top-right phase pill)
    fig.text(
        0.022, 0.968,
        f"{model_name}: Real-Time 2D Equilibrium Evolution (MAST Shot #{sh})",
        fontsize=13.2, fontweight="bold", color=INK, ha="left", va="top",
    )
    fig.text(
        0.022, 0.928,
        f"Direct GSFit Grad-Shafranov overlay from raw magnetics only (zero EFIT inputs) · 5 ms frames at {fps} fps (3× slow-motion)",
        fontsize=9.0, color=MUTED, ha="left", va="top",
    )
    phase_pill = fig.text(
        0.978, 0.964, "  CONDITIONING (100 ms)  ",
        fontsize=8.8, fontweight="bold", color=NAVY, ha="right", va="top",
        bbox=dict(boxstyle="round,pad=0.34", facecolor=TINT_NAVY, edgecolor=NAVY, lw=1.1),
    )

    # Pre-compute camera contrast ranges from GT
    cam = data["camera"]
    rbb = data["rbb"]
    cam_clim = (0.0, 1.0)
    if cam is not None:
        c_lo = float(np.nanpercentile(cam["gt"], 1.5))
        c_hi = float(np.nanpercentile(cam["gt"], 99.5))
        cam_clim = (c_lo, c_hi if c_hi > c_lo + 1e-4 else c_lo + 1.0)
    rbb_clim = (0.0, 1.0)
    if rbb is not None:
        r_lo = float(np.nanpercentile(rbb["gt"], 1.5))
        r_hi = float(np.nanpercentile(rbb["gt"], 99.5))
        rbb_clim = (r_lo, r_hi if r_hi > r_lo + 1e-4 else r_lo + 1.0)

    # Build layout grids depending on mode
    playheads: list[Any] = []
    cam_imgs: dict[str, Any] = {}
    cam_t_label: Any = None
    eos_bar_patch: Any = None
    eos_val_txt: Any = None
    iou_dot: Any = None

    if mode == "full":
        outer = gridspec.GridSpec(
            1, 3, figure=fig,
            left=0.052, right=0.978, top=0.865, bottom=0.088,
            width_ratios=[0.92, 1.18, 1.12],
            wspace=0.22,
        )
        # Left column: 2D Equilibrium + Live Telemetry HUD strip cleanly separated beneath
        left_gs = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0, 0], height_ratios=[1.0, 0.16], hspace=0.28)
        ax_eq = fig.add_subplot(left_gs[0, 0])
        ax_hud = fig.add_subplot(left_gs[1, 0])
        ax_hud.axis("off")

        # Center column: Synchronized Visible Camera (4:3) + 60 kHz RBB Camera (1:1) with clean aspect & short titles
        mid_gs = gridspec.GridSpecFromSubplotSpec(2, 2, subplot_spec=outer[0, 1], hspace=0.26, wspace=0.08)
        cam_specs = [
            (0, 0, "cam_gt", cam["gt"][0] if cam else np.zeros((120, 160)), "inferno", cam_clim, "Visible — Truth", INK),
            (0, 1, "cam_pr", cam["pr"][0] if cam else np.zeros((120, 160)), "inferno", cam_clim, "Visible — Forecast", TEAL),
            (1, 0, "rbb_gt", rbb["gt"][0] if rbb else np.zeros((64, 64)), "magma", rbb_clim, "60 kHz RBB — Truth", INK),
            (1, 1, "rbb_pr", rbb["pr"][0] if rbb else np.zeros((64, 64)), "magma", rbb_clim, "60 kHz RBB — Forecast", TEAL),
        ]
        for rr, cc, key, init_img, cmap_nm, (v0, v1), ttl, col in cam_specs:
            axc = fig.add_subplot(mid_gs[rr, cc])
            im = axc.imshow(init_img, cmap=cmap_nm, vmin=v0, vmax=v1, aspect="equal")
            axc.set_xticks([])
            axc.set_yticks([])
            axc.set_title(ttl, fontsize=8.8, fontweight="bold", color=col, pad=5)
            for sp in axc.spines.values():
                sp.set_visible(True)
                sp.set_edgecolor(col if cc == 1 else DARK_SLATE)
                sp.set_linewidth(1.8 if cc == 1 else 1.0)
            cam_imgs[key] = im

        # Right column: 4 synchronized scrolling rows + explicit spacer + P(EOS) live meter bar
        right_gs = gridspec.GridSpecFromSubplotSpec(
            6, 1, subplot_spec=outer[0, 2],
            height_ratios=[0.95, 0.88, 0.88, 1.12, 0.22, 0.26],
            hspace=0.32,
        )
        # Row 0: Ip (kA)
        ax_ip = fig.add_subplot(right_gs[0, 0])
        style_axes(ax_ip, grid_axis="y")
        ax_ip.axvspan(t_all[0], 0.0, color=TINT_COND, alpha=0.85, zorder=0)
        ax_ip.axvline(0.0, color=SLATE, ls="--", lw=0.9, zorder=1)
        if data["ip_gt"] is not None:
            ax_ip.plot(t_all[: len(data["ip_gt"])], data["ip_gt"], color=INK, lw=1.6, label="Truth", zorder=3)
        if data["ip_pr"] is not None:
            ax_ip.plot(t_all[: len(data["ip_pr"])], data["ip_pr"], color=TEAL, lw=1.6, label=model_name, zorder=4)
        ax_ip.set_title(r"Plasma Current $I_p$ (kA)", loc="left", fontsize=9.0, fontweight="bold", pad=3)
        ax_ip.set_ylabel("kA", fontsize=8.2)
        ax_ip.set_xlim(t_all[0], t_all[-1] + 5.0)
        ax_ip.set_xticklabels([])
        ax_ip.legend(loc="upper right", fontsize=7.3, ncol=2, frameon=True, handlelength=1.3)
        playheads.append(ax_ip.axvline(t_all[0], color=VERMILION, lw=1.8, zorder=7))

        # Row 1: Thomson Core Te (eV)
        ax_te = fig.add_subplot(right_gs[1, 0])
        style_axes(ax_te, grid_axis="y")
        ax_te.axvspan(t_all[0], 0.0, color=TINT_COND, alpha=0.85, zorder=0)
        ax_te.axvline(0.0, color=SLATE, ls="--", lw=0.9, zorder=1)
        if data["te_gt"] is not None:
            ax_te.plot(t_all[: len(data["te_gt"])], data["te_gt"], color=INK, lw=1.5, zorder=3)
        if data["te_pr"] is not None:
            ax_te.plot(t_all[: len(data["te_pr"])], data["te_pr"], color=TEAL, lw=1.5, zorder=4)
        ax_te.set_title(r"Core Electron Temperature $T_e$ (eV)", loc="left", fontsize=9.0, fontweight="bold", pad=3)
        ax_te.set_ylabel("eV", fontsize=8.2)
        ax_te.set_xlim(t_all[0], t_all[-1] + 5.0)
        ax_te.set_xticklabels([])
        playheads.append(ax_te.axvline(t_all[0], color=VERMILION, lw=1.8, zorder=7))

        # Row 2: Bolometer P_rad (MW)
        ax_bo = fig.add_subplot(right_gs[2, 0])
        style_axes(ax_bo, grid_axis="y")
        ax_bo.axvspan(t_all[0], 0.0, color=TINT_COND, alpha=0.85, zorder=0)
        ax_bo.axvline(0.0, color=SLATE, ls="--", lw=0.9, zorder=1)
        if data["bolo_gt"] is not None:
            ax_bo.plot(t_all[: len(data["bolo_gt"])], data["bolo_gt"], color=INK, lw=1.5, zorder=3)
        if data["bolo_pr"] is not None:
            ax_bo.plot(t_all[: len(data["bolo_pr"])], data["bolo_pr"], color=TEAL, lw=1.5, zorder=4)
        ax_bo.set_title(r"Bolometer Radiated Power $P_{\mathrm{rad}}$ (MW)", loc="left", fontsize=9.0, fontweight="bold", pad=3)
        ax_bo.set_ylabel("MW", fontsize=8.2)
        ax_bo.set_xlim(t_all[0], t_all[-1] + 5.0)
        ax_bo.set_xticklabels([])
        playheads.append(ax_bo.axvline(t_all[0], color=VERMILION, lw=1.8, zorder=7))

        # Row 3: Center-Column Mirnov Spectrogram (0-250 kHz)
        ax_mr = fig.add_subplot(right_gs[3, 0])
        if data["mirnov_cc"] is not None:
            m_arr = data["mirnov_cc"]["pr"]
            m_lo, m_hi = float(np.nanpercentile(data["mirnov_cc"]["gt"], 3)), float(np.nanpercentile(data["mirnov_cc"]["gt"], 99.2))
            ax_mr.imshow(m_arr, aspect="auto", origin="lower", extent=[t_all[0], t_all[-1] + 5.0, 0.0, 250.0], cmap="PuBu", vmin=m_lo, vmax=m_hi)
        ax_mr.axvline(0.0, color=DARK_SLATE, ls="--", lw=0.9, zorder=4)
        ax_mr.set_title("Center-Column Mirnov MHD (0–250 kHz)", loc="left", fontsize=9.0, fontweight="bold", pad=3)
        ax_mr.set_ylabel("kHz", fontsize=8.2)
        ax_mr.set_yticks([0, 125, 250])
        ax_mr.set_xlabel("Time from Open-Loop Start (ms)", fontsize=8.5, labelpad=2)
        ax_mr.set_xlim(t_all[0], t_all[-1] + 5.0)
        playheads.append(ax_mr.axvline(t_all[0], color=VERMILION, lw=1.8, zorder=7))

        # Row 5 (after clean spacer row 4): Autonomous Termination P(EOS) live meter bar
        ax_eos = fig.add_subplot(right_gs[5, 0])
        ax_eos.set_xlim(0.0, 1.0)
        ax_eos.set_ylim(0.0, 1.0)
        ax_eos.axis("off")
        ax_eos.add_patch(mpatches.FancyBboxPatch((0.40, 0.14), 0.39, 0.72, boxstyle="round,pad=0.0,rounding_size=0.10", facecolor=TINT_SLATE, edgecolor=LIGHT_SLATE, lw=0.9))
        eos_bar_patch = mpatches.FancyBboxPatch((0.40, 0.14), 0.01, 0.72, boxstyle="round,pad=0.0,rounding_size=0.10", facecolor=TEAL, edgecolor="none")
        ax_eos.add_patch(eos_bar_patch)
        ax_eos.text(0.0, 0.50, r"Autonomous $P(\mathrm{EOS})$:", fontsize=8.3, fontweight="bold", color=INK, va="center", ha="left")
        eos_val_txt = ax_eos.text(0.815, 0.50, "0.00 (Alive)", fontsize=8.1, fontweight="bold", color=NAVY, va="center", ha="left")

    else:
        # --mode eq_only: Tight 2-panel slide video (Giant Equilibrium Overlay | Cameras + Ip + Live IoU)
        outer = gridspec.GridSpec(
            1, 2, figure=fig,
            left=0.052, right=0.978, top=0.865, bottom=0.105,
            width_ratios=[0.95, 1.32],
            wspace=0.18,
        )
        left_gs = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0, 0], height_ratios=[1.0, 0.16], hspace=0.28)
        ax_eq = fig.add_subplot(left_gs[0, 0])
        ax_hud = fig.add_subplot(left_gs[1, 0])
        ax_hud.axis("off")

        right_gs = gridspec.GridSpecFromSubplotSpec(3, 1, subplot_spec=outer[0, 1], height_ratios=[1.22, 0.90, 0.90], hspace=0.34)
        cam_gs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=right_gs[0, 0], wspace=0.08)
        for cc, (key, init_img, ttl, col) in enumerate([
            ("cam_gt", cam["gt"][0] if cam else np.zeros((120, 160)), "Visible Camera — Truth", INK),
            ("cam_pr", cam["pr"][0] if cam else np.zeros((120, 160)), f"Visible Camera — {model_name}", TEAL),
        ]):
            axc = fig.add_subplot(cam_gs[0, cc])
            im = axc.imshow(init_img, cmap="inferno", vmin=cam_clim[0], vmax=cam_clim[1], aspect="equal")
            axc.set_xticks([])
            axc.set_yticks([])
            axc.set_title(ttl, fontsize=9.0, fontweight="bold", color=col, pad=5)
            for sp in axc.spines.values():
                sp.set_visible(True)
                sp.set_edgecolor(col if cc == 1 else DARK_SLATE)
                sp.set_linewidth(1.8 if cc == 1 else 1.0)
            cam_imgs[key] = im

        # Ip timeline
        ax_ip = fig.add_subplot(right_gs[1, 0])
        style_axes(ax_ip, grid_axis="y")
        ax_ip.axvspan(t_all[0], 0.0, color=TINT_COND, alpha=0.85, zorder=0)
        ax_ip.axvline(0.0, color=SLATE, ls="--", lw=1.0, zorder=1)
        if data["ip_gt"] is not None:
            ax_ip.plot(t_all[: len(data["ip_gt"])], data["ip_gt"], color=INK, lw=1.8, label="Ground Truth", zorder=3)
        if data["ip_pr"] is not None:
            ax_ip.plot(t_all[: len(data["ip_pr"])], data["ip_pr"], color=TEAL, lw=1.8, label=model_name, zorder=4)
        ax_ip.set_title(r"Open-Loop Plasma Current $I_p$ (kA)", loc="left", fontsize=9.8, fontweight="bold", pad=4)
        ax_ip.set_ylabel("kA", fontsize=8.8)
        ax_ip.set_xlim(t_all[0], t_all[-1] + 5.0)
        ax_ip.set_xticklabels([])
        ax_ip.legend(loc="upper right", fontsize=8.2, ncol=2, frameon=True)
        playheads.append(ax_ip.axvline(t_all[0], color=VERMILION, lw=1.9, zorder=7))

        # Live LCFS IoU(t) timeline
        ax_iou = fig.add_subplot(right_gs[2, 0])
        style_axes(ax_iou, grid_axis="y")
        ax_iou.axvspan(t_all[0], 0.0, color=TINT_COND, alpha=0.85, zorder=0)
        ax_iou.axvline(0.0, color=SLATE, ls="--", lw=1.0, zorder=1)
        t_solved = np.array([s["t_ms"] for s in solved], dtype=float)
        iou_solved = np.array([s["iou"] for s in solved], dtype=float)
        ax_iou.plot(t_solved, iou_solved, color=NAVY, lw=2.0, zorder=3)
        ax_iou.fill_between(t_solved, 0.70, np.where(np.isfinite(iou_solved), iou_solved, np.nan), color=TINT_TEAL, alpha=0.7, zorder=2)
        iou_dot, = ax_iou.plot([], [], marker="o", color=VERMILION, mec=WHITE, mew=1.2, ms=7.5, zorder=8)
        ax_iou.set_title("Live GSFit 2D Equilibrium Overlap — LCFS IoU(t)", loc="left", fontsize=9.8, fontweight="bold", pad=4)
        ax_iou.set_ylabel("LCFS IoU", fontsize=8.8)
        ax_iou.set_xlabel("Time from Open-Loop Start (ms)", fontsize=9.2)
        ax_iou.set_ylim(0.70, 1.02)
        ax_iou.set_xlim(t_all[0], t_all[-1] + 5.0)
        playheads.append(ax_iou.axvline(t_all[0], color=VERMILION, lw=1.9, zorder=7))

    # Draw static MAST vessel + overlay legend on `ax_eq`
    _draw_mast_vessel_static(ax_eq, lim_r, lim_z)
    ax_eq.set_title("2D GSFit Equilibrium Overlay", loc="left", fontsize=9.8, fontweight="bold", color=INK, pad=6)
    eq_handles = [
        Line2D([0], [0], color=INK, lw=2.4, ls="-", label="Ground Truth LCFS (× axis)"),
        Line2D([0], [0], color=TEAL, lw=2.5, ls="--", label=f"{model_name} LCFS (● axis)"),
    ]
    ax_eq.legend(handles=eq_handles, loc="upper right", fontsize=7.2, frameon=True, facecolor=WHITE, edgecolor=GRID, framealpha=0.94)

    # Static rounded HUD card frame beneath equilibrium plot
    ax_hud.set_xlim(0, 1)
    ax_hud.set_ylim(0, 1)
    ax_hud.add_patch(mpatches.FancyBboxPatch((0.0, 0.04), 1.0, 0.92, boxstyle="round,pad=0.0,rounding_size=0.08", facecolor=TINT_NAVY, edgecolor=NAVY, lw=1.0))
    hud_line1 = ax_hud.text(0.5, 0.68, "", ha="center", va="center", fontsize=9.2, fontweight="bold", color=NAVY)
    hud_line2 = ax_hud.text(0.5, 0.28, "", ha="center", va="center", fontsize=7.6, color=DARK_SLATE)

    # Subtle bottom footnote
    fig.text(
        0.022, 0.012,
        f"Held-out MAST Shot #{sh} · Both Ground Truth and {model_name} equilibria reconstructed independently via free-boundary Grad-Shafranov (GSFit) from 103 raw magnetic sensors only.",
        fontsize=8.0, color=SLATE, style="italic", ha="left", va="bottom",
    )

    # Render all frames to RGB numpy buffers
    out_stem = Path(out_stem)
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    mp4_path = out_stem.with_suffix(".mp4")
    gif_path = out_stem.with_suffix(".gif")

    ffmpeg_exe = _find_ffmpeg()
    w_px, h_px = int(round(fig.get_figwidth() * dpi)), int(round(fig.get_figheight() * dpi))
    # Guarantee even pixel dimensions for yuv420p H.264
    w_px -= (w_px % 2)
    h_px -= (h_px % 2)

    ff_proc = None
    if ffmpeg_exe:
        ff_cmd = [
            ffmpeg_exe, "-y",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{w_px}x{h_px}", "-pix_fmt", "rgb24", "-r", str(fps),
            "-i", "-",
            "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p",
            "-crf", "18", "-preset", "medium", "-movflags", "+faststart",
            str(mp4_path),
        ]
        ff_proc = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

    gif_frames: list[Image.Image] = []
    t_rend = time.time()
    prev_eq_artists: list[Any] = []
    # Pick a mid-flattop open-loop frame for optional QA keyframe PNG
    ol_entries = [idx for idx, s in enumerate(solved) if not s["is_cond"] and math.isfinite(s["iou"])]
    keyframe_idx = ol_entries[len(ol_entries) // 2] if ol_entries else (len(solved) // 2)

    for idx_s, entry in enumerate(solved):
        _clear_artists(prev_eq_artists)
        prev_eq_artists = _draw_equilibrium_overlay_frame(ax_eq, mach, entry, model_name)

        fi = entry["frame"]
        t_cur = entry["t_ms"]
        is_cond = entry["is_cond"]

        # Update dynamic Phase Pill
        if is_cond:
            phase_pill.set_text(f"  CONDITIONING ({k0*5} ms)  ")
            phase_pill.set_color(NAVY)
            phase_pill.get_bbox_patch().set_facecolor(TINT_NAVY)
            phase_pill.get_bbox_patch().set_edgecolor(NAVY)
        else:
            phase_pill.set_text("  FREE-RUNNING OPEN-LOOP FORECAST  ")
            phase_pill.set_color(TEAL)
            phase_pill.get_bbox_patch().set_facecolor(TINT_TEAL)
            phase_pill.get_bbox_patch().set_edgecolor(TEAL)

        # Update HUD telemetry card
        iou_str = f"{entry['iou']:.3f}" if math.isfinite(entry["iou"]) else "—"
        dr_str = f"{entry['dr_cm']:.1f}" if math.isfinite(entry["dr_cm"]) else "—"
        dz_str = f"{entry['dz_cm']:.1f}" if math.isfinite(entry["dz_cm"]) else "—"
        hud_line1.set_text(f"t = {t_cur:+4.0f} ms   |   LCFS IoU = {iou_str}")
        hud_line2.set_text(
            rf"$I_p$: {entry['ip_gt_ka']:.0f} / {entry['ip_pr_ka']:.0f} kA   ·   $|\Delta R_a|$ {dr_str} cm   ·   $|\Delta Z_a|$ {dz_str} cm"
        )

        # Update cameras
        if cam is not None and "cam_gt" in cam_imgs:
            cam_imgs["cam_gt"].set_data(cam["gt"][fi])
            cam_imgs["cam_pr"].set_data(cam["pr"][fi])
        if rbb is not None and "rbb_gt" in cam_imgs:
            rbb_imgs_gt = rbb["gt"][fi]
            rbb_imgs_pr = rbb["pr"][fi]
            cam_imgs["rbb_gt"].set_data(rbb_imgs_gt)
            cam_imgs["rbb_pr"].set_data(rbb_imgs_pr)

        # Update moving playheads
        for ph in playheads:
            ph.set_xdata([t_cur, t_cur])

        # Update P(EOS) bar (full mode) or IoU dot (eq_only mode)
        if eos_bar_patch is not None and data["eos"] is not None:
            pe = float(np.clip(data["eos"][fi], 0.0, 1.0))
            eos_bar_patch.set_width(max(0.008, 0.39 * pe))
            eos_bar_patch.set_facecolor(VERMILION if pe >= 0.5 else TEAL)
            eos_val_txt.set_text(f"{pe:.2f} ({'EOS!' if pe >= 0.5 else 'Alive'})")
            eos_val_txt.set_color(VERMILION if pe >= 0.5 else NAVY)
        if iou_dot is not None:
            if math.isfinite(entry["iou"]):
                iou_dot.set_data([t_cur], [entry["iou"]])
            else:
                iou_dot.set_data([], [])

        fig.canvas.draw()
        rgba = np.asarray(fig.canvas.buffer_rgba())
        rgb = rgba[:h_px, :w_px, :3].copy()

        if ff_proc is not None and ff_proc.stdin is not None:
            ff_proc.stdin.write(rgb.tobytes())

        # Save QA keyframe PNG if requested
        if save_keyframe_png is not None and idx_s == keyframe_idx:
            save_keyframe_png.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(rgb).save(save_keyframe_png)
            print(f"[saved] QA keyframe PNG -> {save_keyframe_png} (frame={fi}, t={t_cur:+.0f} ms, IoU={iou_str})")

        # Prepare resized adaptive-palette PIL frame for Google Slides GIF
        im_pil = Image.fromarray(rgb)
        if gif_width and gif_width < w_px:
            gh = int(round(h_px * (gif_width / float(w_px))))
            im_pil = im_pil.resize((gif_width, gh), Image.Resampling.LANCZOS)
        gif_frames.append(im_pil.quantize(colors=256, method=Image.Quantize.MEDIANCUT))

    plt.close(fig)

    out_paths: dict[str, Path] = {}
    if ff_proc is not None:
        if ff_proc.stdin is not None:
            ff_proc.stdin.close()
        stderr_bytes = ff_proc.stderr.read() if ff_proc.stderr else b""
        rc = ff_proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg failed (rc={rc}): {stderr_bytes.decode('utf-8', errors='replace')[-500:]}")
        out_paths["mp4"] = mp4_path
        print(f"[saved] {mp4_path} ({mp4_path.stat().st_size / 1e6:.2f} MB, {len(solved)} frames @ {fps} fps)")
    else:
        print("[WARN] ffmpeg not found; skipped MP4 encoding (GIF still saved).")

    if gif_frames:
        gif_frames[0].save(
            gif_path,
            save_all=True,
            append_images=gif_frames[1:],
            duration=int(round(1000.0 / fps)),
            loop=0,
            optimize=True,
        )
        out_paths["gif"] = gif_path
        print(f"[saved] {gif_path} ({gif_path.stat().st_size / 1e6:.2f} MB, {len(gif_frames)} frames @ {fps} fps)")

    print(f"[DONE] Rendered {len(solved)} frames in {time.time() - t_rend:.2f}s ({mode} mode).")
    return out_paths


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    p = argparse.ArgumentParser(description="Render 16:9 Animated 2D GSFit Equilibrium Video (MP4 + GIF).")
    p.add_argument("--npz", type=Path, default=None, help="Hero rollout cache rollout_cache/shot_<id>.npz")
    p.add_argument("--simbench_pt", type=Path, default=None, help="Decoded 103-ch magnetics decoded_rollouts_simbench.pt")
    p.add_argument("--bundle", type=Path, default=None, help="Optional legacy .pt bundle fallback for cameras/Mirnov")
    p.add_argument("--gsfit_cache", type=Path, default=None, help="Optional precomputed GSFit cache")
    p.add_argument("--shot", type=int, default=None, help="Held-out MAST shot ID")
    p.add_argument("--model_name", type=str, default="IGNITE-MAST-v1", help="Official public model name (default: IGNITE-MAST-v1)")
    p.add_argument("--mode", choices=("full", "eq_only"), default="full", help="full (3-col digital twin) or eq_only (2-panel)")
    p.add_argument("--stride", type=int, default=1, help="Frame stride (1 = every 5 ms frame; 2 = every 10 ms)")
    p.add_argument("--fps", type=int, default=15, help="Playback FPS (15 fps = 3x slow-motion of 5 ms frames)")
    p.add_argument("--max_frames", type=int, default=0, help="Optional frame cap for quick dry runs (0 = all frames)")
    p.add_argument("--start_frame", type=int, default=0, help="Starting frame index (default 0)")
    p.add_argument("--gif_width", type=int, default=1280, help="GIF pixel width for Google Slides (default 1280)")
    p.add_argument("--out_stem", type=Path, default=DEFAULT_OUT_DIR / "ignite_mast_v1_equilibrium_video")
    p.add_argument("--keyframe_png", type=Path, default=None, help="Optional path to save a mid-rollout QA keyframe PNG")
    p.add_argument("--save_gs_cache", type=Path, default=None, help="Optional path to save solved GSFit summary npz")
    args = p.parse_args()

    data = load_video_inputs(
        shot_id=args.shot,
        npz_path=args.npz,
        simbench_pt=args.simbench_pt,
        bundle_path=args.bundle,
        gsfit_cache=args.gsfit_cache,
    )
    sh = int(data["shot"])
    n_f = int(data["n_frames"])
    f_start = max(0, int(args.start_frame))
    frame_indices = list(range(f_start, n_f, max(1, int(args.stride))))
    if args.max_frames > 0:
        frame_indices = frame_indices[: int(args.max_frames)]

    lim_r, lim_z = _load_shot_limiter_wall(sh)
    mach, solved = solve_equilibrium_sequence(data, frame_indices, save_cache_path=args.save_gs_cache)
    _render_video_frames(
        data, mach, solved, lim_r, lim_z,
        mode=args.mode,
        model_name=args.model_name,
        fps=int(args.fps),
        out_stem=args.out_stem,
        gif_width=int(args.gif_width),
        save_keyframe_png=args.keyframe_png,
    )


if __name__ == "__main__":
    main()
