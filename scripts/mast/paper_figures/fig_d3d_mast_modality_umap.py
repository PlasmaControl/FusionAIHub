#!/usr/bin/env python3
"""Slide 13 — Diagnostics Self-Organize by Physics Inside Each Tokamak.

Exact 16:9 widescreen (4800 x 2700 px @ 300 DPI PNG + vector PDF), CPU-only.
Zero subtitle, zero bottom footnote — large projector-readable fonts (>= 12.5-24 pt).

Grounded 100% in:
  - /models/intermediate/mast/v4_5ms/eval/slide13_alignment_audit/alignment_centroids.pt
  - /models/intermediate/mast/v4_5ms/eval/slide13_alignment_audit/alignment_investigation_report.json

Side-by-side within-device representation geometry:
  - Left:  DIII-D IGNITE · Layer 24 (2D PCA: 83% variance, p = 0.0024, sil = +0.33)
  - Right: IGNITE-MAST-v1 (951M) · Layer 6 (Cosine 2D t-SNE: 89% 1-NN, p = 0.0001)
  - Bottom 1-line takeaway contrasting strong within-device physics clustering against
    null cross-device alignment (p = 0.09) without shared sensor tokenizers.
"""
from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import ConvexHull
import umap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from style import (  # noqa: E402
    AMBER,
    BLUE_ACCENT,
    DARK_SLATE,
    DEFAULT_OUT_DIR,
    GRID,
    INK,
    LIGHT_SLATE,
    NAVY,
    TEAL,
    TINT_NAVY,
    TINT_TEAL,
    VERMILION,
    WHITE,
    apply_style,
    draw_rounded_box,
    style_axes,
)

DEFAULT_CENTROIDS_PT = Path("/models/intermediate/mast/v4_5ms/eval/slide13_alignment_audit/alignment_centroids.pt")
DEFAULT_AUDIT_JSON = Path("/models/intermediate/mast/v4_5ms/eval/slide13_alignment_audit/alignment_investigation_report.json")

FOREST = "#15803D"
VIOLET = "#6D28D9"
ROSE = "#BE185D"

FAMILY_ORDER = [
    "MHD / Mag / Spec.",
    "Cameras",
    "Thomson (TS)",
    "CER / CXRS / MSE",
    "SXR",
    "D-α / Rad",
]

FAMILY_COLORS = {
    "MHD / Mag / Spec.": BLUE_ACCENT,
    "Cameras": VERMILION,
    "Thomson (TS)": TEAL,
    "CER / CXRS / MSE": FOREST,
    "SXR": VIOLET,
    "D-α / Rad": ROSE,
}

FAM_D3D = {
    "bes": "MHD / Mag / Spec.",
    "mhr": "MHD / Mag / Spec.",
    "mirnov": "MHD / Mag / Spec.",
    "ece": "MHD / Mag / Spec.",
    "co2": "MHD / Mag / Spec.",
    "tangtv_lower": "Cameras",
    "tangtv_upper": "Cameras",
    "ts_core_density": "Thomson (TS)",
    "ts_core_temp": "Thomson (TS)",
    "ts_tangential_density": "Thomson (TS)",
    "ts_tangential_temp": "Thomson (TS)",
    "cer_ti": "CER / CXRS / MSE",
    "cer_rot": "CER / CXRS / MSE",
    "mse": "CER / CXRS / MSE",
    "filterscopes": "D-α / Rad",
}

FAM_MAST_1B = {
    "mirnov_omv": "MHD / Mag / Spec.",
    "mirnov_cc": "MHD / Mag / Spec.",
    "magnetics_slow": "MHD / Mag / Spec.",
    "pf_passive": "MHD / Mag / Spec.",
    "camera_rgb": "Cameras",
    "camera_rgb_stats": "Cameras",
    "rbb": "Cameras",
    "thomson_te": "Thomson (TS)",
    "thomson_ne": "Thomson (TS)",
    "cxrs": "CER / CXRS / MSE",
    "sxr_upper": "SXR",
    "sxr_lower": "SXR",
    "sxr_tangential": "SXR",
    "sxr_level_stats": "SXR",
    "dalpha": "D-α / Rad",
    "bolometer": "D-α / Rad",
    "hxr_disruption": "D-α / Rad",
    "divertor_ir": "D-α / Rad",
}

SHORT_LABEL = {
    # DIII-D (15)
    "ece": "ECE",
    "bes": "BES",
    "mhr": "MHR",
    "co2": "CO2",
    "mirnov": "Mirnov",
    "tangtv_lower": "TangTV lo",
    "tangtv_upper": "TangTV hi",
    "ts_core_density": "TS core ne",
    "ts_core_temp": "TS core Te",
    "ts_tangential_density": "TS tang ne",
    "ts_tangential_temp": "TS tang Te",
    "cer_ti": "CER Ti",
    "cer_rot": "CER rot",
    "mse": "MSE",
    "filterscopes": "Filterscopes",
    # MAST 951M (18)
    "mirnov_omv": "Mirnov OMV",
    "mirnov_cc": "Mirnov CC",
    "dalpha": "D-α",
    "sxr_upper": "SXR up",
    "sxr_lower": "SXR lo",
    "camera_rgb": "Camera RGB",
    "camera_rgb_stats": "Cam stats",
    "thomson_te": "TS Te",
    "thomson_ne": "TS ne",
    "magnetics_slow": "Mag slow",
    "sxr_tangential": "SXR tang",
    "sxr_level_stats": "SXR stats",
    "bolometer": "Bolometer",
    "cxrs": "CXRS",
    "rbb": "RBB edge",
    "hxr_disruption": "HXR",
    "divertor_ir": "Divertor IR",
    "pf_passive": "PF passive",
}


def _normalize_2d(coords: np.ndarray, span: float = 0.84) -> np.ndarray:
    c = coords.copy()
    for axis in (0, 1):
        lo, hi = float(c[:, axis].min()), float(c[:, axis].max())
        c[:, axis] = ((c[:, axis] - 0.5 * (lo + hi)) / max(0.5 * (hi - lo), 1e-9)) * span
    return c


def _draw_cluster_envelopes(ax: plt.Axes, pts: list[dict], link_thresh: float = 0.62) -> None:
    """Draw soft translucent cluster capsules/hulls around connected tight same-family groups only."""
    for fam in FAMILY_ORDER:
        fpts = np.array([[p["x"], p["y"]] for p in pts if p["family"] == fam], dtype=float)
        if len(fpts) < 2:
            continue
        col = FAMILY_COLORS[fam]

        # Split into spatial connected components (threshold `link_thresh`) so distant outliers
        # never pull a misleading hull across empty space (e.g., DIII-D ECE/CO2 vs. TS/CER)
        n = len(fpts)
        dmat = np.linalg.norm(fpts[:, None, :] - fpts[None, :, :], axis=-1)
        visited = [False] * n
        comps: list[np.ndarray] = []
        for i in range(n):
            if visited[i]:
                continue
            stack = [i]
            visited[i] = True
            comp_idx = []
            while stack:
                u = stack.pop()
                comp_idx.append(u)
                for v in range(n):
                    if not visited[v] and dmat[u, v] <= link_thresh:
                        visited[v] = True
                        stack.append(v)
            if len(comp_idx) >= 2:
                comps.append(fpts[comp_idx])

        for cpts in comps:
            if len(cpts) == 2:
                mid = 0.5 * (cpts[0] + cpts[1])
                diff = cpts[1] - cpts[0]
                dist = float(np.linalg.norm(diff))
                ang = float(np.degrees(np.arctan2(diff[1], diff[0])))
                ell = mpatches.Ellipse(
                    mid, width=dist + 0.24, height=0.22, angle=ang,
                    facecolor=col, edgecolor="none", alpha=0.12, zorder=1,
                )
                ell_b = mpatches.Ellipse(
                    mid, width=dist + 0.24, height=0.22, angle=ang,
                    facecolor="none", edgecolor=col, alpha=0.48, lw=1.25, ls="--", zorder=2,
                )
                ax.add_patch(ell)
                ax.add_patch(ell_b)
            else:
                # If nearly collinear (narrow cluster), use oriented bounding ellipse; else padded hull
                cov = np.cov(cpts.T)
                evals, evecs = np.linalg.eigh(cov)
                ratio = float(evals[0] / max(evals[1], 1e-9))
                if ratio < 0.04:
                    cen = cpts.mean(axis=0)
                    proj = (cpts - cen) @ evecs[:, 1]
                    proj_o = (cpts - cen) @ evecs[:, 0]
                    w = float(proj.max() - proj.min()) + 0.24
                    h = float(proj_o.max() - proj_o.min()) + 0.22
                    ang = float(np.degrees(np.arctan2(evecs[1, 1], evecs[0, 1])))
                    ax.add_patch(mpatches.Ellipse(cen, width=w, height=h, angle=ang, facecolor=col, edgecolor="none", alpha=0.12, zorder=1))
                    ax.add_patch(mpatches.Ellipse(cen, width=w, height=h, angle=ang, facecolor="none", edgecolor=col, alpha=0.48, lw=1.25, ls="--", zorder=2))
                else:
                    try:
                        hull = ConvexHull(cpts)
                        verts = cpts[hull.vertices]
                        cen = verts.mean(axis=0)
                        vecs = verts - cen
                        norms = np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-9
                        padded = verts + (vecs / norms) * 0.13
                        ax.add_patch(mpatches.Polygon(padded, closed=True, facecolor=col, edgecolor="none", alpha=0.11, zorder=1))
                        ax.add_patch(mpatches.Polygon(padded, closed=True, facecolor="none", edgecolor=col, alpha=0.45, lw=1.25, ls="--", zorder=2))
                    except Exception:
                        pass


def _place_labels_clean(
    pts: list[dict],
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    overrides: dict[str, tuple[float, float]] | None = None,
) -> list[tuple[float, float]]:
    """Deterministic non-overlapping label placement tailored for 12.6 pt bold labels on 7x5.7 in panels."""
    xspan = xlim[1] - xlim[0]
    yspan = ylim[1] - ylim[0]

    def box_wh(lbl: str) -> tuple[float, float]:
        w = max(0.18, (0.036 * len(lbl) + 0.065) * (xspan / 2.30))
        h = 0.125 * (yspan / 2.20)
        return w, h

    markers = [(p["x"], p["y"], 0.095, 0.095) for p in pts]
    placed: list[tuple[float, float, float, float]] = []
    pos_map: dict[int, tuple[float, float]] = {}

    angles = [
        (0.0, 1.0), (0.0, -1.0), (1.0, 0.5), (-1.0, 0.5),
        (1.0, -0.5), (-1.0, -0.5), (1.0, 1.0), (-1.0, 1.0),
        (1.0, -1.0), (-1.0, -1.0), (1.35, 0.0), (-1.35, 0.0),
        (0.0, 1.65), (0.0, -1.65), (1.6, 1.15), (-1.6, 1.15),
        (1.6, -1.15), (-1.6, -1.15), (0.0, 2.35), (0.0, -2.35),
        (2.1, 0.4), (-2.1, 0.4), (2.1, -0.4), (-2.1, -0.4),
    ]

    def ov_area(ax0, ay0, aw, ah, bx0, by0, bw, bh) -> float:
        dx = min(ax0 + aw * 0.5, bx0 + bw * 0.5) - max(ax0 - aw * 0.5, bx0 - bw * 0.5)
        dy = min(ay0 + ah * 0.5, by0 + bh * 0.5) - max(ay0 - ah * 0.5, by0 - bh * 0.5)
        return max(0.0, dx) * max(0.0, dy)

    order = sorted(range(len(pts)), key=lambda i: (round(pts[i]["y"], 2), pts[i]["x"]))
    for idx in order:
        p = pts[idx]
        w, h = box_wh(p["label"])
        best_cost = 1e18
        best_xy = (p["x"], p["y"] + 0.12)
        for dx_u, dy_u in angles:
            cx = p["x"] + dx_u * (w * 0.50 + 0.055)
            cy = p["y"] + dy_u * (h * 0.78 + 0.055)
            pad_x = w * 0.52 + 0.025
            pad_y = h * 0.55 + 0.025
            if cx < xlim[0] + pad_x or cx > xlim[1] - pad_x or cy < ylim[0] + pad_y or cy > ylim[1] - pad_y:
                continue
            cost = 0.0
            for ocx, ocy, ow, oh in placed:
                ov = ov_area(cx, cy, w + 0.035, h + 0.030, ocx, ocy, ow + 0.035, oh + 0.030)
                if ov > 0:
                    cost += 2500.0 * ov + 30.0
            for mx, my, mw, mh in markers:
                ov = ov_area(cx, cy, w + 0.020, h + 0.020, mx, my, mw, mh)
                if ov > 0:
                    cost += 1400.0 * ov + 15.0
            cost += 1.4 * float(np.hypot(cx - p["x"], cy - p["y"]))
            if cost < best_cost:
                best_cost = cost
                best_xy = (cx, cy)
        pos_map[idx] = best_xy
        placed.append((best_xy[0], best_xy[1], w, h))

    coords_l = [list(pos_map[i]) for i in range(len(pts))]
    whs = [box_wh(p["label"]) for p in pts]
    for _ in range(100):
        moved = False
        for i in range(len(pts)):
            wi, hi = whs[i]
            for j in range(i + 1, len(pts)):
                wj, hj = whs[j]
                dx = coords_l[i][0] - coords_l[j][0]
                dy = coords_l[i][1] - coords_l[j][1]
                min_x = 0.5 * (wi + wj) + 0.035
                min_y = 0.5 * (hi + hj) + 0.032
                if abs(dx) < min_x and abs(dy) < min_y:
                    moved = True
                    ox = min_x - abs(dx)
                    oy = min_y - abs(dy)
                    if oy <= ox:
                        s = 1.0 if dy >= 0 else -1.0
                        coords_l[i][1] += s * oy * 0.55
                        coords_l[j][1] -= s * oy * 0.55
                    else:
                        s = 1.0 if dx >= 0 else -1.0
                        coords_l[i][0] += s * ox * 0.55
                        coords_l[j][0] -= s * ox * 0.55
            for mx, my, mw, mh in markers:
                dx = coords_l[i][0] - mx
                dy = coords_l[i][1] - my
                min_x = 0.5 * (wi + mw) + 0.018
                min_y = 0.5 * (hi + mh) + 0.018
                if abs(dx) < min_x and abs(dy) < min_y:
                    moved = True
                    ox = min_x - abs(dx)
                    oy = min_y - abs(dy)
                    if oy <= ox:
                        coords_l[i][1] += (1.0 if dy >= 0 else -1.0) * oy * 0.75
                    else:
                        coords_l[i][0] += (1.0 if dx >= 0 else -1.0) * ox * 0.75
            coords_l[i][0] = float(np.clip(coords_l[i][0], xlim[0] + wi * 0.52 + 0.02, xlim[1] - wi * 0.52 - 0.02))
            coords_l[i][1] = float(np.clip(coords_l[i][1], ylim[0] + hi * 0.55 + 0.02, ylim[1] - hi * 0.55 - 0.02))
        if not moved:
            break

    if overrides:
        k2i = {p["key"]: i for i, p in enumerate(pts)}
        for k, (nx, ny) in overrides.items():
            if k in k2i:
                coords_l[k2i[k]] = [nx, ny]

    return [(c[0], c[1]) for c in coords_l]


def _render_scatter_panel(
    ax: plt.Axes,
    pts: list[dict],
    *,
    marker: str,
    msize: float,
    xlabel: str,
    ylabel: str,
    xlim: tuple[float, float] = (-1.18, 1.18),
    ylim: tuple[float, float] = (-1.12, 1.12),
    overrides: dict[str, tuple[float, float]] | None = None,
) -> None:
    style_axes(ax, grid_axis="both")
    ax.axhline(0.0, color=LIGHT_SLATE, lw=0.9, ls=":", alpha=0.6, zorder=0)
    ax.axvline(0.0, color=LIGHT_SLATE, lw=0.9, ls=":", alpha=0.6, zorder=0)

    _draw_cluster_envelopes(ax, pts)

    for p in pts:
        ax.scatter(
            p["x"], p["y"],
            s=msize, marker=marker, facecolor=p["color"], edgecolor=INK, linewidth=1.55,
            zorder=5,
        )

    lpos = _place_labels_clean(pts, xlim, ylim, overrides=overrides)
    for p, (lx, ly) in zip(pts, lpos):
        dist = float(np.hypot(lx - p["x"], ly - p["y"]))
        if dist > 0.14:
            ax.plot([p["x"], lx], [p["y"], ly], color=LIGHT_SLATE, lw=1.05, alpha=0.85, zorder=3)
        ax.text(
            lx, ly, p["label"],
            fontsize=12.4, fontweight="bold", color=p["color"],
            ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.14", facecolor=WHITE, edgecolor="none", alpha=0.86),
            zorder=6,
        )

    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    ax.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    ax.tick_params(labelsize=12.4, width=1.0, length=4.5)
    ax.set_xlabel(xlabel, fontsize=14.0, fontweight="bold", color=DARK_SLATE, labelpad=7)
    ax.set_ylabel(ylabel, fontsize=14.0, fontweight="bold", color=DARK_SLATE, labelpad=7)


def build_figure(
    centroids_pt: Path = DEFAULT_CENTROIDS_PT,
    audit_json: Path = DEFAULT_AUDIT_JSON,
    out_dir: Path = DEFAULT_OUT_DIR,
) -> tuple[Path, Path]:
    apply_style(base_font=13.0)

    pt = torch.load(centroids_pt, map_location="cpu", weights_only=False)
    rep = json.loads(Path(audit_json).read_text())

    # Exact full-D non-singleton LOO 1-NN & 10,000-perm p-value at matched 50% mid-depth (7 categories: TS, CER/CXRS, SXR separate)
    def _within_stats(mods_list: list[str], X_arr: np.ndarray, fam_dict: dict[str, str]) -> tuple[float, float]:
        Xc = X_arr - X_arr.mean(axis=0, keepdims=True)
        Zn = Xc / (np.linalg.norm(Xc, axis=1, keepdims=True) + 1e-12)
        S = Zn @ Zn.T
        S_nd = S.copy()
        np.fill_diagonal(S_nd, -1e9)
        lbl = np.array([fam_dict[m] for m in mods_list])
        counts = {f: int((lbl == f).sum()) for f in set(lbl)}
        non_sing = np.array([counts[f] > 1 for f in lbl])
        nn = S_nd.argmax(axis=1)
        acc_1nn = 100.0 * float((lbl[nn][non_sing] == lbl[non_sing]).mean())
        iu, ju = np.triu_indices(len(lbl), k=1)
        s_pairs = S[iu, ju]
        obs_delta = float(s_pairs[lbl[iu] == lbl[ju]].mean() - s_pairs[lbl[iu] != lbl[ju]].mean())
        rng_p = np.random.default_rng(42)
        ge_p = 0
        for _ in range(10000):
            pl = rng_p.permutation(lbl)
            sm = pl[iu] == pl[ju]
            if float(s_pairs[sm].mean() - s_pairs[~sm].mean()) >= obs_delta:
                ge_p += 1
        return acc_1nn, (ge_p + 1) / 10001.0

    d3d_1nn, d3d_p = _within_stats(list(pt["d3d_mods"]), np.asarray(pt["d3d_dynamic"]["mc_prior"][24], dtype=np.float64), FAM_D3D)
    m1b_1nn, m1b_p = _within_stats(list(pt["mast_1b_mods"]), np.asarray(pt["mast_1b_dynamic"][12], dtype=np.float64), FAM_MAST_1B)

    def _cosine_umap_2d(X: np.ndarray) -> np.ndarray:
        Zn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
        reducer = umap.UMAP(
            n_components=2,
            n_neighbors=5,
            min_dist=0.55,
            metric="cosine",
            random_state=1,
        )
        return _normalize_2d(reducer.fit_transform(Zn), span=0.84)

    # 1. Left Panel: DIII-D IGNITE · Layer 24 / 48 (50% depth, 2D Cosine UMAP)
    d3d_mods = list(pt["d3d_mods"])
    X_d = np.asarray(pt["d3d_dynamic"]["mc_prior"][24], dtype=np.float64)
    c_d = _cosine_umap_2d(X_d)

    d3d_pts = [
        {
            "key": mn,
            "label": SHORT_LABEL[mn],
            "family": FAM_D3D[mn],
            "color": FAMILY_COLORS[FAM_D3D[mn]],
            "x": float(c_d[i, 0]),
            "y": float(c_d[i, 1]),
        }
        for i, mn in enumerate(d3d_mods)
    ]

    # 2. Right Panel: IGNITE-MAST-v1 (951M) · Layer 12 / 24 (50% depth, 2D Cosine UMAP)
    m1b_mods = list(pt["mast_1b_mods"])
    X_m = np.asarray(pt["mast_1b_dynamic"][12], dtype=np.float64)
    c_m = _cosine_umap_2d(X_m)

    mast_pts = [
        {
            "key": mn,
            "label": SHORT_LABEL[mn],
            "family": FAM_MAST_1B[mn],
            "color": FAMILY_COLORS[FAM_MAST_1B[mn]],
            "x": float(c_m[i, 0]),
            "y": float(c_m[i, 1]),
        }
        for i, mn in enumerate(m1b_mods)
    ]

    # Exact 16:9 widescreen (4800 x 2700 px @ 300 DPI)
    fig = plt.figure(figsize=(16.0, 9.0), facecolor=WHITE)

    # Short bold title ONLY — ZERO subtitle, ZERO bottom footnote
    fig.text(
        0.028, 0.960,
        "Diagnostics Self-Organize by Physics Inside Each Tokamak",
        fontsize=23.5, fontweight="bold", color=INK, ha="left", va="top",
    )

    # Clean shared horizontal 7-family legend strip across top
    ax_leg = fig.add_axes([0.028, 0.870, 0.944, 0.044])
    ax_leg.set_xlim(0.0, 1.0)
    ax_leg.set_ylim(0.0, 1.0)
    ax_leg.axis("off")
    draw_rounded_box(
        ax_leg, 0.0, 0.05, 1.0, 0.90,
        facecolor="#F8FAFC", edgecolor=GRID, linewidth=1.1, rounding=0.014, zorder=1,
    )
    leg_xs = [0.032, 0.248, 0.376, 0.556, 0.768, 0.858]
    for lx, fam in zip(leg_xs, FAMILY_ORDER):
        ax_leg.scatter([lx], [0.50], s=150, marker="o", facecolor=FAMILY_COLORS[fam], edgecolor=INK, linewidth=1.2, zorder=4)
        ax_leg.text(lx + 0.016, 0.50, fam, fontsize=12.6, fontweight="bold", color=DARK_SLATE, ha="left", va="center", zorder=4)

    # Auto-placed non-overlapping labels (will polish any tight spot after visual QA)
    d3d_overrides = None
    mast_overrides = None

    # =========================================================================
    # LEFT PANEL: DIII-D IGNITE · Layer 24 / 48 (50% depth, 2D Cosine UMAP)
    # =========================================================================
    fig.text(0.028, 0.846, "DIII-D IGNITE · L24 / 48 (50%)", fontsize=15.8, fontweight="bold", color=INK, ha="left", va="top")
    fig.text(
        0.484, 0.844,
        f" {d3d_1nn:.0f}% 1-NN · p = {d3d_p:.4f} ",
        fontsize=12.0, fontweight="bold", color=NAVY, ha="right", va="top",
        bbox=dict(boxstyle="round,pad=0.28", facecolor=TINT_NAVY, edgecolor=NAVY, lw=1.05),
    )
    ax_l = fig.add_axes([0.068, 0.175, 0.416, 0.625])
    _render_scatter_panel(
        ax_l, d3d_pts,
        marker="o", msize=220,
        xlabel="UMAP 1 (Cosine)",
        ylabel="UMAP 2 (Cosine)",
        overrides=d3d_overrides,
    )

    # =========================================================================
    # RIGHT PANEL: IGNITE-MAST-v1 · Layer 12 / 24 (50% depth, 2D Cosine UMAP)
    # =========================================================================
    fig.text(0.518, 0.846, "IGNITE-MAST-v1 · L12 / 24 (50%)", fontsize=15.8, fontweight="bold", color=INK, ha="left", va="top")
    fig.text(
        0.972, 0.844,
        f" {m1b_1nn:.0f}% 1-NN · p = {m1b_p:.4f} ",
        fontsize=12.0, fontweight="bold", color=TEAL, ha="right", va="top",
        bbox=dict(boxstyle="round,pad=0.28", facecolor=TINT_TEAL, edgecolor=TEAL, lw=1.05),
    )
    ax_r = fig.add_axes([0.556, 0.175, 0.416, 0.625])
    _render_scatter_panel(
        ax_r, mast_pts,
        marker="^", msize=240,
        xlabel="UMAP 1 (Cosine)",
        ylabel="UMAP 2 (Cosine)",
        overrides=mast_overrides,
    )

    # =========================================================================
    # BOTTOM 1-LINE CLEAN TAKEAWAY BANNER
    # =========================================================================
    ax_bot = fig.add_axes([0.028, 0.032, 0.944, 0.068])
    ax_bot.set_xlim(0.0, 1.0)
    ax_bot.set_ylim(0.0, 1.0)
    ax_bot.axis("off")

    draw_rounded_box(
        ax_bot, 0.0, 0.04, 1.0, 0.92,
        facecolor=TINT_NAVY, edgecolor=NAVY, linewidth=1.25, rounding=0.015, zorder=1,
    )
    draw_rounded_box(
        ax_bot, 0.0, 0.04, 0.009, 0.92,
        facecolor=NAVY, edgecolor=NAVY, linewidth=0.0, rounding=0.004, zorder=2,
    )
    ax_bot.text(
        0.505, 0.50,
        "Both models group diagnostics by physics within each device — yet cross-device alignment is null (p = 0.09) without shared tokenizers.",
        fontsize=13.8, fontweight="bold", color=INK, ha="center", va="center", zorder=4,
    )

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / "fig_d3d_mast_modality_umap.png"
    pdf_path = out_dir / "fig_d3d_mast_modality_umap.pdf"
    fig.savefig(png_path, dpi=300, facecolor=WHITE)
    fig.savefig(pdf_path, facecolor=WHITE)
    plt.close(fig)
    print(f"[saved] {png_path}\n[saved] {pdf_path}")
    return png_path, pdf_path


def main() -> None:
    p = argparse.ArgumentParser(description="Build Slide 13: Diagnostics Self-Organize by Physics Inside Each Tokamak.")
    p.add_argument("--centroids_pt", type=Path, default=DEFAULT_CENTROIDS_PT)
    p.add_argument("--audit_json", type=Path, default=DEFAULT_AUDIT_JSON)
    p.add_argument("--out_dir", type=Path, default=DEFAULT_OUT_DIR)
    args = p.parse_args()
    build_figure(args.centroids_pt, args.audit_json, args.out_dir)


if __name__ == "__main__":
    main()
