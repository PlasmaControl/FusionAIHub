"""Raw MDSplus TS/CER points against ZIPFIT01 on EFIT01 psi_N, one 50 ms window.

Every raw sample inside the window is drawn (no averaging), at its chord's MDSplus
(R, Z) mapped to psi_N with the EFIT01 slice nearest the window centre. ZIPFIT01
is stored on rho_N and was fitted on EFIT01 (its ``:EFIT`` node), so it is moved
to psi_N with that same EFIT01 slice's rho_N(psi_N) (``RHOVN`` on ``PSIN``).
Rotation is the corrected CER node, omega = ROTC / R (krad/s), ZIPFIT's TROTFIT unit.
With ``--ignite_dir`` the IGNITE codec reconstruction of the same frame is added (50 ms
mean per chord, same MDSplus R/Z and EFIT01); its rotation is ROT / R, since IGNITE
trains on ROT, whose sign is flipped on the core chords.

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

from profile_fit_compare import chord_geometry, eq_slice, psin_at  # noqa: E402

RAW, ZIP, PRED = "tab:blue", "black", "tab:orange"
WINDOW_S = 0.05
IGNITE_SIGNAL = {"te": "ts_core_temp", "ne": "ts_core_density", "ti": "cer_ti",
                 "omega": "cer_rot"}

# row -> (label, ZIPFIT node, raw scale)
ROWS = (
    ("te", r"$T_e$ (keV)", "etempfit", 1e-3),
    ("ne", r"$n_e$ ($10^{19}$ m$^{-3}$)", "edensfit", 1e-19),
    ("ti", r"$T_i$ (keV)", "itempfit", 1e-3),
    ("omega", r"$\omega_{tor}$ (krad/s)", "trotfit", 1.0),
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
    p.add_argument("--time", type=float, default=3.0,
                   help="Window start (s); must be a frame start, 1.0 + k * 0.05.")
    p.add_argument("--ignite_dir", default=None,
                   help="Directory of <shot>_profiles.npz from profile_codec_examples.py; "
                   "adds the IGNITE codec reconstruction of the same frame.")
    args = p.parse_args(argv)

    shots = args.shots.split(",")
    t0, t1 = args.time, args.time + WINDOW_S
    tc = 0.5 * (t0 + t1)
    frame = int(round((t0 - 1.0) / WINDOW_S))
    rotc_coef = {}
    if args.ignite_dir:
        from rotation_rot_vs_rotc import fit_coefficients  # lazy: it imports this module

        models = {s: np.load(Path(args.omega_dir) / f"{s}.npz") for s in shots}
        # each shot's ROT -> ROTC coefficients are fitted on the other shots only
        rotc_coef = {s: fit_coefficients(models, [o for o in shots if o != s]) for s in shots}
    fig, axes = plt.subplots(len(ROWS), len(shots), figsize=(3.6 * len(shots), 2.7 * len(ROWS)),
                             squeeze=False)
    for col, shot in enumerate(shots):
        m = np.load(Path(args.omega_dir) / f"{shot}.npz")
        f01, rho01, gt = eq_slice(m, "EFIT01", tc)
        psin_grid = m["EFIT01__PSIN"]
        ig = None
        if args.ignite_dir and (Path(args.ignite_dir) / f"{shot}_profiles.npz").exists():
            ig = np.load(Path(args.ignite_dir) / f"{shot}_profiles.npz")
            geo = chord_geometry(m, tc)
        for row, (kind, label, node, scale) in enumerate(ROWS):
            ax = axes[row, col]
            x, y = raw_points(m, kind, t0, t1, f01)
            ax.plot(x, y * scale, "o", ms=3, color=RAW,
                    label="MDSplus raw samples (rotation: ROTC/R)")
            if ig is not None:
                name = IGNITE_SIGNAL[kind]
                r, z = geo["ts" if kind in ("te", "ne") else "cer"]
                xi = psin_at(f01, r, z)
                # 50 ms mean of the frame's five decoded 10 ms samples per chord
                with np.errstate(invalid="ignore"):
                    yi = np.nanmean(ig[f"recon__{name}"][frame], axis=-1)
                order = np.argsort(np.where(np.isfinite(xi), xi, np.inf))
                if kind == "omega":
                    # IGNITE trains on ROT (line of sight). Show it as ROT/R and converted
                    # to ROTC* = a*ROT + k*T_i with its own decoded T_i (km/s / m = krad/s).
                    with np.errstate(invalid="ignore"):
                        ti = np.nanmean(ig["recon__cer_ti"][frame], axis=-1) / 1e3
                    ak = np.array([rotc_coef[shot].get(i + 1, (np.nan, np.nan))
                                   for i in range(yi.size)])
                    curves = ((yi / r, "--", "IGNITE rotation as ROT/R (as trained)"),
                              ((ak[:, 0] * yi + ak[:, 1] * ti) / r, "-",
                               "IGNITE rotation converted: ROTC*/R"))
                else:
                    curves = ((yi * scale, "-", "IGNITE codec reconstruction, 50 ms mean"),)
                for yv, ls, lab in curves:
                    o = order[np.isfinite(xi[order]) & np.isfinite(yv[order])]
                    ax.plot(xi[o], yv[o], marker=".", ls=ls, ms=3, lw=1.2, color=PRED,
                            label=lab)
            if x.size == 0:
                ax.text(0.5, 0.3, "no raw sample in window", transform=ax.transAxes,
                        ha="center", color="0.5", fontsize=8)
            zp = zipfit_on_psin(m, node, tc, rho01, psin_grid)
            if zp is not None:
                ax.plot(zp[0], zp[1], "-", lw=1.5, color=ZIP, label="ZIPFIT01 (rotation: TROTFIT)")
            else:
                ax.text(0.5, 0.6, "no ZIPFIT", transform=ax.transAxes, ha="center",
                        color="0.5", fontsize=8)
            ax.axvline(1.0, color="0.6", lw=0.8, ls="--")
            ax.set_xlim(0, 1.2)
            ax.set_xlabel(r"$\psi_N$ (EFIT01)")
            if col == 0:
                ax.set_ylabel(label)
            if row == 0:
                ax.text(0.02, 0.97,
                        f"{shot}  {1e3 * t0:.0f}-{1e3 * t1:.0f} ms\n"
                        f"EFIT01 slice {1e3 * gt:.0f} ms",
                        transform=ax.transAxes, va="top", fontsize=8)
    handles, labels = [], []
    for ax in axes.ravel():
        for h, lab in zip(*ax.get_legend_handles_labels()):
            if lab not in labels:
                handles.append(h)
                labels.append(lab)
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=9)
    if rotc_coef:
        fig.text(0.5, 0.995,
                 r"rotation row: ROTC$^*$ = $a_{ch}\,$ROT + $k_{ch}\,T_i$ (km/s, $T_i$ in keV), "
                 r"$\omega$ = v/R;  empirical per-chord fit, each shot fitted on the other shots:  "
                 r"$a \approx -1.01$ (30$^\circ$-beam chords T1-T7, T17-T22), "
                 r"$+1.00$ (330$^\circ$-beam chords), $k \approx$ 4.5-6.7 km/s/keV",
                 ha="center", va="top", fontsize=9,
                 bbox=dict(boxstyle="round", fc="0.96", ec="0.7"))
    fig.tight_layout(rect=(0, 0.04, 1, 0.975 if rotc_coef else 1))
    fig.savefig(args.out, dpi=130)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
