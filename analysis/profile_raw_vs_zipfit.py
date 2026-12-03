"""Raw MDSplus TS/CER points against ZIPFIT01 on EFIT01 psi_N, one 50 ms window.

Every raw sample inside the window is drawn (no averaging), at its chord's MDSplus
(R, Z) mapped to psi_N with the EFIT01 slice nearest the window centre. ZIPFIT01
is stored on rho_N and was fitted on EFIT01 (its ``:EFIT`` node), so it is moved
to psi_N with that same EFIT01 slice's rho_N(psi_N) (``RHOVN`` on ``PSIN``).
Rotation is the corrected CER node, omega = ROTC / R (krad/s), ZIPFIT's TROTFIT unit.

Input: ``<omega_dir>/<shot>.npz`` from ``analysis/omega/fetch_check.py``.

Usage::

    python analysis/profile_raw_vs_zipfit.py --omega_dir <dir> --out <png> \
        --shots 204011,200729,201240,201081,201085 --time 3.0
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from profile_fit_compare import eq_slice, psin_at  # noqa: E402

RAW, ZIP = "tab:blue", "black"
WINDOW_S = 0.05

# row -> (label, ZIPFIT node, raw scale)
ROWS = (
    ("te", r"$T_e$ (keV)", "etempfit", 1e-3),
    ("ne", r"$n_e$ ($10^{19}$ m$^{-3}$)", "edensfit", 1e-19),
    ("ti", r"$T_i$ (keV)", "itempfit", 1e-3),
    ("omega", r"$\omega_{tor}$ = ROTC/R (krad/s)", "trotfit", 1.0),
)


def raw_points(m, kind, t0, t1, f01):
    """(psi_N, value) of every raw sample in [t0, t1)."""
    xs, ys = [], []
    if kind in ("te", "ne"):
        y = m["ts_core_temp" if kind == "te" else "ts_core_density"].astype(float)
        t = m["ts_core_time"] / 1e3
        w = (t >= t0) & (t < t1)
        x = psin_at(f01, m["ts_core_r"].astype(float), m["ts_core_z"].astype(float))
        for j in np.flatnonzero(w):
            ok = y[:, j] > 0  # TS writes 0 for no data
            xs.append(x[ok])
            ys.append(y[ok, j])
    else:
        q = "temp" if kind == "ti" else "rotc"
        for ch in range(1, 49):
            key = f"cer_t{ch:02d}"
            if f"{key}_{q}" not in m.files:
                continue
            t = m[f"{key}_time"] / 1e3
            y = m[f"{key}_{q}"].astype(float)
            r = np.broadcast_to(np.atleast_1d(m[f"{key}_r"]).astype(float), t.shape)
            z = np.broadcast_to(np.atleast_1d(m[f"{key}_z"]).astype(float), t.shape)
            w = (t >= t0) & (t < t1) & np.isfinite(y) & (y != 0)
            if not w.any():
                continue
            xs.append(psin_at(f01, r[w], z[w]))
            ys.append(y[w] / r[w] if kind == "omega" else y[w])  # km/s / m = krad/s
    if not xs:
        return np.array([]), np.array([])
    return np.concatenate(xs), np.concatenate(ys)


def zipfit_on_psin(m, node, tc, rho_n, psin_grid):
    key = f"zipfit_{node}"
    if key not in m.files:
        return None
    t = m[f"{key}_time"] / 1e3
    k = int(np.argmin(np.abs(t - tc)))
    if abs(t[k] - tc) > 0.03:
        return None
    psin = np.interp(m[f"{key}_rhon"], rho_n, psin_grid, right=np.nan)
    return psin, m[key][k], float(t[k])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--omega_dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--shots", default="204011,200729,201240,201081,201085")
    p.add_argument("--time", type=float, default=3.0, help="Window start (s).")
    args = p.parse_args(argv)

    shots = args.shots.split(",")
    t0, t1 = args.time, args.time + WINDOW_S
    tc = 0.5 * (t0 + t1)
    fig, axes = plt.subplots(len(ROWS), len(shots), figsize=(3.6 * len(shots), 2.7 * len(ROWS)),
                             squeeze=False)
    for col, shot in enumerate(shots):
        m = np.load(Path(args.omega_dir) / f"{shot}.npz")
        f01, rho01, gt = eq_slice(m, "EFIT01", tc)
        psin_grid = m["EFIT01__PSIN"]
        for row, (kind, label, node, scale) in enumerate(ROWS):
            ax = axes[row, col]
            x, y = raw_points(m, kind, t0, t1, f01)
            ax.plot(x, y * scale, "o", ms=3, color=RAW, label="MDSplus raw samples")
            if x.size == 0:
                ax.text(0.5, 0.4, "no raw sample in window", transform=ax.transAxes,
                        ha="center", color="0.5", fontsize=8)
            zp = zipfit_on_psin(m, node, tc, rho01, psin_grid)
            if zp is not None:
                ax.plot(zp[0], zp[1], "-", lw=1.5, color=ZIP, label="ZIPFIT01")
            else:
                ax.text(0.5, 0.5, "no ZIPFIT", transform=ax.transAxes, ha="center",
                        color="0.5", fontsize=8)
            ax.axvline(1.0, color="0.6", lw=0.8, ls="--")
            ax.set_xlim(0, 1.2)
            ax.set_xlabel(r"$\psi_N$ (EFIT01)")
            if col == 0:
                ax.set_ylabel(label)
            if row == 0:
                ax.text(0.02, 0.97, f"{shot}  {t0:.2f}-{t1:.2f} s\nEFIT01 slice {gt:.2f} s",
                        transform=ax.transAxes, va="top", fontsize=8)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=9)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(args.out, dpi=130)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
