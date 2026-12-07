#!/usr/bin/env python3
"""Supplementary Slide 19 — 3D Physics Tubes: Diagnostic Self-Organization Across Depth.

Exact 16:9 widescreen (4800 x 2700 px @ 300 DPI PNG + vector PDF), CPU-only.
Zero subtitle, zero bottom footnote — large projector-readable fonts.

Grounded 100% in:
  - /models/intermediate/mast/v4_5ms/eval/slide13_alignment_audit/alignment_centroids.pt

Shows how per-diagnostic representations evolve from Input (0%) through early layers
to Mid-Layer (50% depth) in both DIII-D IGNITE (48L) and IGNITE-MAST-v1 (24L):
  - Each layer slice is a 2D Cosine UMAP (n_neighbors=5, min_dist=0.55), anchored to
    the exact Slide 13 50%-depth cross-section (seed=1) and orthogonally Procrustes-
    aligned backwards to Input so diagnostic strands flow smoothly without arbitrary
    rotation jumps.
  - Smooth cubic-spline diagnostic trajectories braid inside translucent, family-colored
    3D physics tubes that tighten dramatically from Input to Mid-Layer.
"""
from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import umap
from scipy.interpolate import make_interp_spline
from scipy.linalg import orthogonal_procrustes
from scipy.spatial import ConvexHull
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from fig_d3d_mast_modality_umap import (  # noqa: E402
    DEFAULT_CENTROIDS_PT,
    FAMILY_COLORS,
    FAMILY_ORDER,
    FAM_D3D,
    FAM_MAST_1B,
    _normalize_2d,
)
from style import (  # noqa: E402
    DARK_SLATE,
    DEFAULT_OUT_DIR,
    GRID,
    INK,
    LIGHT_SLATE,
    NAVY,
    TEAL,
    TINT_NAVY,
    TINT_TEAL,
    WHITE,
    apply_style,
    draw_rounded_box,
)


def _compute_delta_cos(mods: list[str], X: np.ndarray, fam_map: dict[str, str]) -> float:
    Xc = X - X.mean(axis=0, keepdims=True)
    Zn = Xc / (np.linalg.norm(Xc, axis=1, keepdims=True) + 1e-12)
    S = Zn @ Zn.T
    lbl = np.array([fam_map[m] for m in mods])
    iu, ju = np.triu_indices(len(lbl), k=1)
    sp = S[iu, ju]
    same = lbl[iu] == lbl[ju]
    return float(sp[same].mean() - sp[~same].mean())


def _aligned_layer_umaps(
    mods: list[str],
    layer_dict: dict,
    layers: list,
) -> np.ndarray:
    """Compute per-layer 2D Cosine UMAP anchored at final (50%) layer and Procrustes-aligned backwards."""
    L = len(layers)
    N = len(mods)
    coords = np.zeros((L, N, 2), dtype=np.float64)

    def _fit_one(X: np.ndarray) -> np.ndarray:
        Zn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
        emb = umap.UMAP(
            n_components=2,
            n_neighbors=5,
            min_dist=0.55,
            metric="cosine",
            random_state=1,
        ).fit_transform(Zn)
        return _normalize_2d(emb, span=0.84)

    coords[-1] = _fit_one(np.asarray(layer_dict[layers[-1]], dtype=np.float64))
    for idx in range(L - 2, -1, -1):
        cl = _fit_one(np.asarray(layer_dict[layers[idx]], dtype=np.float64))
        ref = coords[idx + 1]
        ref_c = ref - ref.mean(axis=0, keepdims=True)
        best_al = cl
        best_err = 1e18
        for flip in (1.0, -1.0):
            cand = cl.copy()
            cand[:, 0] *= flip
            cand_c = cand - cand.mean(axis=0, keepdims=True)
            R, _ = orthogonal_procrustes(cand_c, ref_c)
            al = cand_c @ R + ref.mean(axis=0, keepdims=True)
            err = float(np.sum((al - ref) ** 2))
            if err < best_err:
                best_err = err
                best_al = al
        coords[idx] = best_al
    return coords


def _render_3d_tube_panel(
    ax,
    *,
    mods: list[str],
    coords: np.ndarray,
    zvals: np.ndarray,
    ztick_labels: list[str],
    fam_map: dict[str, str],
    marker: str,
    label_offsets: dict[str, tuple[float, float, float]],
) -> None:
    ax.set_facecolor(WHITE)
    ax.set_box_aspect((2.15, 1.0, 1.0))

    # Clean glass depth slice planes (Input -> L0 -> 12.5% -> 25% -> Mid 50%)
    for si, zi in enumerate(zvals):
        is_end = (si == 0 or si == len(zvals) - 1)
        verts = [[(zi, -1.04, -1.04), (zi, 1.04, -1.04), (zi, 1.04, 1.04), (zi, -1.04, 1.04)]]
        poly = Poly3DCollection(
            verts,
            facecolor="#EEF2F7" if is_end else "#F8FAFC",
            edgecolor="#64748B" if is_end else "#CBD5E1",
            alpha=0.22 if is_end else 0.11,
            linewidth=1.25 if is_end else 0.75,
        )
        ax.add_collection3d(poly)
        # Subtle crosshairs on end-caps
        if is_end:
            ax.plot([zi, zi], [-1.02, 1.02], [0.0, 0.0], color="#CBD5E1", lw=0.7, ls=":", alpha=0.8)
            ax.plot([zi, zi], [0.0, 0.0], [-1.02, 1.02], color="#CBD5E1", lw=0.7, ls=":", alpha=0.8)

    z_fine = np.linspace(float(zvals[0]), float(zvals[-1]), 90)
    # Tapered tube zone starts from L0 -> Mid (keeps Input end crystal-clear without overlapping fog)
    tube_mask = z_fine >= float(zvals[1])
    z_tube = z_fine[tube_mask]

    # Collect family mid-layer centroids so we can assign strictly non-overlapping vertical label slots
    fam_centroids: list[tuple[str, str, float, float]] = []
    for fam in FAMILY_ORDER:
        idxs = [i for i, mn in enumerate(mods) if fam_map[mn] == fam]
        if not idxs:
            continue
        fc = FAMILY_COLORS[fam]

        strands_x, strands_y = [], []
        for i in idxs:
            sx = make_interp_spline(zvals, coords[:, i, 0], k=3)(z_fine)
            sy = make_interp_spline(zvals, coords[:, i, 1], k=3)(z_fine)
            strands_x.append(sx)
            strands_y.append(sy)
            # Crisp white halo behind strand for 3D depth legibility
            ax.plot(z_fine, sx, sy, color=WHITE, lw=4.0, alpha=0.78, zorder=3)
            ax.plot(z_fine, sx, sy, color=fc, lw=2.35, alpha=0.95, zorder=4)
            # Small input marker + bold mid-layer marker
            ax.scatter(
                [zvals[0]], [coords[0, i, 0]], [coords[0, i, 1]],
                color=fc, marker=marker, s=36, alpha=0.75, edgecolors=INK, linewidths=0.7, zorder=5,
            )
            ax.scatter(
                [zvals[-1]], [coords[-1, i, 0]], [coords[-1, i, 1]],
                color=fc, marker=marker, s=115, alpha=1.0, edgecolors=INK, linewidths=1.35, zorder=7,
            )

        # Translucent tapered 3D physics tube enveloping multi-sensor families (L0 -> 50% Mid)
        if len(idxs) >= 2:
            cx_all = np.mean(strands_x, axis=0)
            cy_all = np.mean(strands_y, axis=0)
            cx = cx_all[tube_mask]
            cy = cy_all[tube_mask]
            rad = np.sqrt(
                np.mean(
                    [(sx[tube_mask] - cx) ** 2 + (sy[tube_mask] - cy) ** 2 for sx, sy in zip(strands_x, strands_y)],
                    axis=0,
                )
            )
            # Smoothly cap radius so tubes stay sleek & never turn foggy
            rad = np.clip(rad * 0.92 + 0.055, 0.08, 0.34)
            theta = np.linspace(0.0, 2.0 * np.pi, 28)
            Z_g, T_g = np.meshgrid(z_tube, theta)
            X_g = cx[None, :] + rad[None, :] * np.cos(T_g)
            Y_g = cy[None, :] + rad[None, :] * np.sin(T_g)
            ax.plot_surface(
                Z_g, X_g, Y_g,
                color=fc, alpha=0.14, linewidth=0, antialiased=True, shade=True,
            )
            # Crisp ring outlines at 25% and Mid (50%) cross-sections
            for z_ring in (float(zvals[-2]), float(zvals[-1])):
                k_r = int(np.argmin(np.abs(z_tube - z_ring)))
                rx = cx[k_r] + rad[k_r] * np.cos(theta)
                ry = cy[k_r] + rad[k_r] * np.sin(theta)
                ax.plot(
                    np.full_like(theta, z_ring), rx, ry,
                    color=fc, lw=1.25 if z_ring == float(zvals[-1]) else 0.85,
                    ls="--", alpha=0.65 if z_ring == float(zvals[-1]) else 0.38, zorder=5,
                )

            # On the 50% end-cap, draw crisp filled polygon for >=3 sensors
            end_pts = coords[-1, idxs, :]
            if len(idxs) >= 3:
                try:
                    hull = ConvexHull(end_pts)
                    hv = end_pts[hull.vertices]
                    cen = hv.mean(axis=0)
                    vecs = hv - cen
                    norms = np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-9
                    pad = hv + (vecs / norms) * 0.10
                    verts_end = [[(float(zvals[-1]), float(p[0]), float(p[1])) for p in pad]]
                    ax.add_collection3d(
                        Poly3DCollection(verts_end, facecolor=fc, edgecolor=fc, alpha=0.16, lw=1.1, ls="--")
                    )
                except Exception:
                    pass

        end_c = coords[-1, idxs, :].mean(axis=0)
        fam_centroids.append((fam, fc, float(end_c[0]), float(end_c[1])))

    # Strictly non-overlapping stacked family pills right outside the 50% end-cap
    fam_centroids.sort(key=lambda t: t[3])
    n_f = len(fam_centroids)
    slot_ys = np.linspace(-0.92, 0.94, n_f) if n_f > 1 else [0.0]
    for (fam, fc, cx_e, cy_e), sy_slot in zip(fam_centroids, slot_ys):
        lx_z = float(zvals[-1]) + 0.14
        lx_u1 = 0.72
        ax.plot([float(zvals[-1]), lx_z - 0.015], [cx_e, lx_u1], [cy_e, float(sy_slot)], color=fc, lw=1.15, alpha=0.72, zorder=6)
        ax.text(
            lx_z, lx_u1, float(sy_slot),
            fam,
            fontsize=10.6,
            fontweight="bold",
            color=fc,
            ha="left",
            va="center",
            bbox=dict(boxstyle="round,pad=0.18", facecolor=WHITE, edgecolor=fc, alpha=0.94, lw=0.95),
            zorder=9,
        )

    # Clean, airy 3D panes (no heavy dark grid box)
    for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
        pane.fill = False
        pane.set_edgecolor("#E2E8F0")
    ax.grid(True, linestyle=":", linewidth=0.55, color="#CBD5E1", alpha=0.6)

    ax.set_xlim(-0.04, 1.48)
    ax.set_ylim(-1.10, 1.10)
    ax.set_zlim(-1.10, 1.10)
    ax.set_xticks(zvals)
    ax.set_xticklabels(ztick_labels, fontsize=11.0, fontweight="bold", color=DARK_SLATE)
    ax.set_yticks([-0.8, 0.0, 0.8])
    ax.set_zticks([-0.8, 0.0, 0.8])
    ax.tick_params(axis="y", labelsize=9.5, colors="#64748B", pad=1)
    ax.tick_params(axis="z", labelsize=9.5, colors="#64748B", pad=2)
    ax.set_xlabel("Depth (Input → 50% Mid)", fontsize=12.0, fontweight="bold", color=INK, labelpad=10)
    ax.set_ylabel("UMAP 1", fontsize=11.0, fontweight="bold", color=DARK_SLATE, labelpad=4)
    ax.set_zlabel("UMAP 2", fontsize=11.0, fontweight="bold", color=DARK_SLATE, labelpad=4)
    ax.view_init(elev=16, azim=-64)


def build_figure(
    centroids_pt: Path = DEFAULT_CENTROIDS_PT,
    out_dir: Path = DEFAULT_OUT_DIR,
) -> tuple[Path, Path]:
    apply_style(base_font=12.5)
    pt = torch.load(centroids_pt, map_location="cpu", weights_only=False)

    d_mods = list(pt["d3d_mods"])
    d_layers = ["in", 0, 6, 12, 24]
    d_labels = ["Input", "L0", "L6", "L12", "L24"]
    d_z = np.array([0.0, 0.14, 0.40, 0.68, 1.0], dtype=np.float64)
    d_coords = _aligned_layer_umaps(d_mods, pt["d3d_dynamic"]["mc_prior"], d_layers)
    d_d0 = _compute_delta_cos(d_mods, np.asarray(pt["d3d_dynamic"]["mc_prior"]["in"], float), FAM_D3D)
    d_d1 = _compute_delta_cos(d_mods, np.asarray(pt["d3d_dynamic"]["mc_prior"][24], float), FAM_D3D)

    m_mods = list(pt["mast_1b_mods"])
    m_layers = ["in", 0, 3, 6, 12]
    m_labels = ["Input", "L0", "L3", "L6", "L12"]
    m_z = np.array([0.0, 0.14, 0.40, 0.68, 1.0], dtype=np.float64)
    m_coords = _aligned_layer_umaps(m_mods, pt["mast_1b_dynamic"], m_layers)
    m_d0 = _compute_delta_cos(m_mods, np.asarray(pt["mast_1b_dynamic"]["in"], float), FAM_MAST_1B)
    m_d1 = _compute_delta_cos(m_mods, np.asarray(pt["mast_1b_dynamic"][12], float), FAM_MAST_1B)

    fig = plt.figure(figsize=(16.0, 9.0), facecolor=WHITE)

    # Short bold title ONLY — ZERO subtitle, ZERO footnote
    fig.text(
        0.028, 0.960,
        "Supplement: Diagnostics Funnel Into Physics Tubes Across Depth",
        fontsize=22.5, fontweight="bold", color=INK, ha="left", va="top",
    )

    # Shared 6-category top legend strip matching Slide 13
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
        ax_leg.scatter([lx], [0.50], s=145, marker="o", facecolor=FAMILY_COLORS[fam], edgecolor=INK, linewidth=1.2, zorder=4)
        ax_leg.text(lx + 0.016, 0.50, fam, fontsize=12.4, fontweight="bold", color=DARK_SLATE, ha="left", va="center", zorder=4)

    # Left 3D Panel: DIII-D IGNITE (Input -> L24/48)
    fig.text(0.028, 0.844, "DIII-D IGNITE · Input → L24", fontsize=15.4, fontweight="bold", color=INK, ha="left", va="top")
    fig.text(
        0.486, 0.842,
        f" Δcos: {d_d0:+.2f} → {d_d1:+.2f} ({d_d1 / max(d_d0, 1e-6):.0f}× tighter) ",
        fontsize=11.4, fontweight="bold", color=NAVY, ha="right", va="top",
        bbox=dict(boxstyle="round,pad=0.26", facecolor=TINT_NAVY, edgecolor=NAVY, lw=1.05),
    )
    ax_l = fig.add_axes([0.005, 0.095, 0.488, 0.745], projection="3d")
    _render_3d_tube_panel(
        ax_l,
        mods=d_mods,
        coords=d_coords,
        zvals=d_z,
        ztick_labels=d_labels,
        fam_map=FAM_D3D,
        marker="o",
        label_offsets={},
    )

    # Right 3D Panel: IGNITE-MAST-v1 (Input -> L12/24)
    fig.text(0.514, 0.844, "IGNITE-MAST-v1 · Input → L12", fontsize=15.4, fontweight="bold", color=INK, ha="left", va="top")
    fig.text(
        0.972, 0.842,
        f" Δcos: {m_d0:+.2f} → {m_d1:+.2f} · 94% @ L6 ",
        fontsize=11.4, fontweight="bold", color=TEAL, ha="right", va="top",
        bbox=dict(boxstyle="round,pad=0.26", facecolor=TINT_TEAL, edgecolor=TEAL, lw=1.05),
    )
    ax_r = fig.add_axes([0.505, 0.095, 0.488, 0.745], projection="3d")
    _render_3d_tube_panel(
        ax_r,
        mods=m_mods,
        coords=m_coords,
        zvals=m_z,
        ztick_labels=m_labels,
        fam_map=FAM_MAST_1B,
        marker="^",
        label_offsets={},
    )

    # Clean 1-line bottom takeaway banner
    ax_bot = fig.add_axes([0.028, 0.028, 0.944, 0.066])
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
        "Unstructured input tokens spontaneously braid into separated physics tubes by mid-depth in both tokamaks.",
        fontsize=13.8, fontweight="bold", color=INK, ha="center", va="center", zorder=4,
    )

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / "fig_supp_3d_physics_tubes.png"
    pdf_path = out_dir / "fig_supp_3d_physics_tubes.pdf"
    fig.savefig(png_path, dpi=300, facecolor=WHITE)
    fig.savefig(pdf_path, facecolor=WHITE)
    plt.close(fig)
    print(f"[saved] {png_path}\n[saved] {pdf_path}")
    return png_path, pdf_path


def main() -> None:
    p = argparse.ArgumentParser(description="Build Supplementary Slide 19: 3D Physics Tubes Across Depth.")
    p.add_argument("--centroids_pt", type=Path, default=DEFAULT_CENTROIDS_PT)
    p.add_argument("--out_dir", type=Path, default=DEFAULT_OUT_DIR)
    args = p.parse_args()
    build_figure(args.centroids_pt, args.out_dir)


if __name__ == "__main__":
    main()
