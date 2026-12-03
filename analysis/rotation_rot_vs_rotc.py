"""CER rotation: line-of-sight ROT, corrected ROTC, and ROTC* rebuilt from ROT and T_i.

DIII-D CER stores ``ROT`` (line-of-sight velocity, positive toward the lens) and, for
tangential chords, ``ROTC`` (toroidal rotation, cross-section corrected, positive in
the normal Ip direction). IGNITE trains on ROT. Per chord, ROTC is reproduced by an
empirical least-squares fit (not DIII-D's own algorithm)::

    ROTC* = a_ch * ROT + k_ch * T_i      (km/s, T_i = CER TEMP in keV)

with a_ch close to -1 on chords viewing the 30 deg beams and +1 on chords viewing the
330 deg beams, and k_ch a few km/s per keV. Each shot's coefficients are fitted on the
other shots only. The figure shows, as omega = v / R (krad/s, ZIPFIT TROTFIT's unit):

* top row: raw MDSplus samples in the 50 ms window: ROT/R, ROTC/R, ROTC*/R, plus ZIPFIT01
* bottom row: the IGNITE codec reconstruction (50 ms mean per chord) as ROT/R and
  converted to ROTC*/R with its own decoded T_i, against measured ROTC/R and ZIPFIT01

Inputs: ``<omega_dir>/<shot>.npz`` (``analysis/omega/fetch_check.py``, with ROTC) and
``<ignite_dir>/<shot>_profiles.npz`` (``analysis/profile_codec_examples.py``).

Usage::

    python analysis/rotation_rot_vs_rotc.py --omega_dir <dir> --ignite_dir <dir> \
        --out <png> --shots 204011,200729,201240,201081,201085 --time 3.0
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from profile_fit_compare import chord_geometry, eq_slice, psin_at  # noqa: E402
from profile_raw_vs_zipfit import zipfit_on_psin  # noqa: E402

WINDOW_S = 0.05
MEAS, PRED, ZIP = "tab:blue", "tab:orange", "black"


def chord_series(m, ch):
    """ROT, ROTC (km/s), T_i (keV), time (s), R (m) of tangential chord ``ch``, or None."""
    k = f"cer_t{ch:02d}"
    if f"{k}_rot" not in m.files or f"{k}_rotc" not in m.files:
        return None
    rot, rotc, ti = (m[f"{k}_{q}"].astype(float) for q in ("rot", "rotc", "temp"))
    t = m[f"{k}_time"] / 1e3
    n = min(len(rot), len(rotc), len(ti), len(t))
    r = np.broadcast_to(np.atleast_1d(m[f"{k}_r"]).astype(float), t.shape)[:n]
    z = np.broadcast_to(np.atleast_1d(m[f"{k}_z"]).astype(float), t.shape)[:n]
    return rot[:n], rotc[:n], ti[:n] / 1e3, t[:n], r, z


def fit_coefficients(models, shots):
    """Per chord (a, k) of ROTC = a*ROT + k*Ti, least squares over ``shots``."""
    coef = {}
    for ch in range(1, 49):
        X, y = [], []
        for s in shots:
            cs = chord_series(models[s], ch)
            if cs is None:
                continue
            rot, rotc, ti = cs[:3]
            ok = np.isfinite(rot) & np.isfinite(rotc) & np.isfinite(ti) & (rot != 0) & (rotc != 0)
            X.append(np.column_stack([rot[ok], ti[ok]]))
            y.append(rotc[ok])
        if X and sum(len(v) for v in y) > 20:
            c, *_ = np.linalg.lstsq(np.concatenate(X), np.concatenate(y), rcond=None)
            coef[ch] = (float(c[0]), float(c[1]))
    return coef


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--omega_dir", required=True)
    p.add_argument("--ignite_dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--shots", default="204011,200729,201240,201081,201085")
    p.add_argument("--time", type=float, default=3.0, help="Window start (s), a frame start.")
    args = p.parse_args(argv)

    shots = args.shots.split(",")
    t0, t1 = args.time, args.time + WINDOW_S
    tc = 0.5 * (t0 + t1)
    frame = int(round((t0 - 1.0) / WINDOW_S))
    models = {s: np.load(Path(args.omega_dir) / f"{s}.npz") for s in shots}

    fig, axes = plt.subplots(2, len(shots), figsize=(3.8 * len(shots), 7.6), squeeze=False)
    report = {}
    for col, shot in enumerate(shots):
        m = models[shot]
        coef = fit_coefficients(models, [s for s in shots if s != shot])
        f01, rho01, gt = eq_slice(m, "EFIT01", tc)
        zp = zipfit_on_psin(m, "trotfit", tc, rho01, m["EFIT01__PSIN"])

        # top: raw samples in the window
        ax = axes[0, col]
        pts = {"rot": [], "rotc": [], "rotc*": []}
        for ch, (a, k) in coef.items():
            cs = chord_series(m, ch)
            if cs is None:
                continue
            rot, rotc, ti, t, r, z = cs
            w = (t >= t0) & (t < t1) & np.isfinite(rot) & (rot != 0) & np.isfinite(rotc) & (rotc != 0)
            if not w.any():
                continue
            x = psin_at(f01, r[w], z[w])
            pts["rot"].append((x, rot[w] / r[w]))
            pts["rotc"].append((x, rotc[w] / r[w]))
            pts["rotc*"].append((x, (a * rot[w] + k * ti[w]) / r[w]))
        style = {"rot": dict(marker="o", mfc="none", ms=4, color="tab:red", ls="none",
                             label="raw ROT/R (line of sight)"),
                 "rotc": dict(marker="o", ms=4, color=MEAS, ls="none", label="raw ROTC/R (measured)"),
                 "rotc*": dict(marker="x", ms=4, color="tab:green", ls="none",
                               label="raw ROTC*/R (from ROT, T_i)")}
        for key, lst in pts.items():
            if lst:
                ax.plot(np.concatenate([v[0] for v in lst]), np.concatenate([v[1] for v in lst]),
                        **style[key])
        if pts["rotc"]:
            d = np.concatenate([b[1] - c[1] for b, c in zip(pts["rotc*"], pts["rotc"])])
            report[shot] = {"raw_rotcstar_minus_rotc_median_abs_krad_s": float(np.median(np.abs(d)))}
        else:
            ax.text(0.5, 0.5, "no CER sample in window", transform=ax.transAxes, ha="center",
                    color="0.5", fontsize=8)
            report[shot] = {}
        if zp is not None:
            ax.plot(zp[0], zp[1], "-", lw=1.5, color=ZIP, label="ZIPFIT01 TROTFIT")

        # bottom: IGNITE, with measured ROTC and ZIPFIT for reference
        ax = axes[1, col]
        ig = np.load(Path(args.ignite_dir) / f"{shot}_profiles.npz")
        r_ch, z_ch = chord_geometry(m, tc)["cer"]
        xi = psin_at(f01, r_ch, z_ch)
        with np.errstate(invalid="ignore"):
            rot_i = np.nanmean(ig["recon__cer_rot"][frame], axis=-1)
            ti_i = np.nanmean(ig["recon__cer_ti"][frame], axis=-1) / 1e3
        a_k = np.array([coef.get(i + 1, (np.nan, np.nan)) for i in range(48)])
        rotcs_i = a_k[:, 0] * rot_i + a_k[:, 1] * ti_i
        order = np.argsort(np.where(np.isfinite(xi), xi, np.inf))
        for vals, kw in ((rot_i, dict(ls="--", label="IGNITE ROT/R")),
                         (rotcs_i, dict(ls="-", label="IGNITE ROTC*/R (converted)"))):
            o = order[np.isfinite(xi[order]) & np.isfinite(vals[order])]
            ax.plot(xi[o], vals[o] / r_ch[o], marker=".", ms=3, lw=1.2, color=PRED, **kw)
        if pts["rotc"]:
            ax.plot(np.concatenate([v[0] for v in pts["rotc"]]),
                    np.concatenate([v[1] for v in pts["rotc"]]), **style["rotc"])
        if zp is not None:
            ax.plot(zp[0], zp[1], "-", lw=1.5, color=ZIP, label="ZIPFIT01 TROTFIT")
        # IGNITE ROTC* against the measured frame-mean ROTC per chord
        meas = np.full(48, np.nan)
        for ch in coef:
            cs = chord_series(m, ch)
            if cs is not None:
                w = (cs[3] >= t0) & (cs[3] < t1) & np.isfinite(cs[1]) & (cs[1] != 0)
                if w.any():
                    meas[ch - 1] = cs[1][w].mean()
        ok = np.isfinite(meas) & np.isfinite(rotcs_i)
        if ok.any():
            report[shot]["ignite_rotcstar_minus_rotc_median_abs_km_s"] = float(
                np.median(np.abs(rotcs_i[ok] - meas[ok])))
            report[shot]["ignite_rot_minus_rotc_median_abs_km_s"] = float(
                np.median(np.abs(rot_i[ok] - meas[ok])))

        for row in (0, 1):
            ax = axes[row, col]
            ax.axvline(1.0, color="0.6", lw=0.8, ls="--")
            ax.axhline(0.0, color="0.85", lw=0.8)
            ax.set_xlim(0, 1.2)
            ax.set_xlabel(r"$\psi_N$ (EFIT01)")
        axes[0, col].text(0.02, 0.97, f"{shot}  {1e3 * t0:.0f}-{1e3 * t1:.0f} ms",
                          transform=axes[0, col].transAxes, va="top", fontsize=8)
        print(shot, json.dumps(report[shot]))
    axes[0, 0].set_ylabel("measured\n" + r"$\omega_{tor}$ (krad/s)")
    axes[1, 0].set_ylabel("IGNITE\n" + r"$\omega_{tor}$ (krad/s)")

    formula = (r"ROTC$^*$ = $a_{ch}\,$ROT + $k_{ch}\,T_i$   (km/s; $T_i$ = CER TEMP in keV; "
               r"$\omega$ = v / R)" "\n"
               r"empirical per-chord least squares, each shot fitted on the other shots only:  "
               r"$a \approx -1.01$ on 30$^\circ$-beam chords (T1-T7, T17-T22), "
               r"$a \approx +1.00$ on 330$^\circ$-beam chords (T8-T16, T23-T24, T41-T48), "
               r"$k \approx$ 4.5-6.7 km/s per keV")
    fig.text(0.5, 0.995, formula, ha="center", va="top", fontsize=9,
             bbox=dict(boxstyle="round", fc="0.96", ec="0.7"))
    handles, labels = [], []
    for ax in axes.ravel():
        for h, lab in zip(*ax.get_legend_handles_labels()):
            if lab not in labels:
                handles.append(h)
                labels.append(lab)
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8)
    fig.tight_layout(rect=(0, 0.05, 1, 0.93))
    fig.savefig(args.out, dpi=130)
    json.dump(report, open(Path(args.out).with_suffix(".json"), "w"), indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
