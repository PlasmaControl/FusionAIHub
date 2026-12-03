"""IGNITE profiles against DIII-D's own fitted profiles, and a check of the
chord -> psi_N mapping.

Inputs per shot:

* ``<ignite_dir>/<shot>_profiles.npz`` from ``analysis/profile_codec_examples.py``:
  measured codec input and codec reconstruction, (F, C, 5) in physical units,
  frame 0 at 1.0 s, 10 ms samples.
* ``<omega_dir>/<shot>.npz`` from ``fetch_check.py`` on omega (direct MDSplus reads,
  no time averaging): raw TS core chords with their R/Z, raw CERAUTO tangential
  channels with their R/Z, EFITRT1/EFIT01/EFIT02 GEQDSK nodes, ZIPFIT01 fits.
* ``<cake_dir>/<shot>.h5`` (FDP CAKE campaign), where it exists.

Everything is compared as a 50 ms frame mean, the time resolution of the model:
the mean of the frame's five 10 ms samples for IGNITE, the mean of the raw samples
inside the frame for MDSplus, and the fit slice nearest the frame centre for ZIPFIT
and CAKE. Chords are placed with their MDSplus (R, Z) for that shot.

Rotation is compared as angular velocity: omega = v_tor / R_chord (krad/s), the
unit of ZIPFIT's TROTFIT; CAKE's v_tor_c is converted with its own R_mid.

Outputs: ``fit_compare_t<time>.png``, ``mapping_check_t<time>.png`` and
``fit_compare.json`` (numbers quoted in the figure captions).

Usage::

    python analysis/profile_fit_compare.py --ignite_dir <dir> --omega_dir <dir> \
        --out_dir <dir> --shots 204011,200729,201240,201081,201085 --time 3.0
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.interpolate import RegularGridInterpolator  # noqa: E402

T0, FRAME_S = 1.0, 0.05
TREES = ("EFITRT1", "EFIT01", "EFIT02")
TRUTH, PRED, ZIP, CAKE = "tab:blue", "tab:orange", "black", "tab:green"
GEOMETRY = "/scratch/gpfs/EKOLEMEN/D3D/sensor_geometry_v1.csv"

# row -> (IGNITE signal, label, IGNITE scale, ZIPFIT node, ZIPFIT scale, CAKE key, CAKE scale)
ROWS = (
    ("ts_core_temp", r"$T_e$ (keV)", 1e-3, "etempfit", 1.0, "t_e", 1e-3),
    ("ts_core_density", r"$n_e$ ($10^{19}$ m$^{-3}$)", 1e-19, "edensfit", 1.0, "n_e", 1e-19),
    ("cer_ti", r"$T_i$ (keV)", 1e-3, "itempfit", 1.0, "t_c", 1e-3),
    ("cer_rot", r"$\omega_{tor}$ (krad/s)", 1.0, "trotfit", 1.0, "v_tor_c", 1e-3),
)


def eq_slice(m, tree, t_s):
    """psi_N(R, Z) interpolator and rho_N(psi_N) of ``tree`` at the slice nearest t_s."""
    gtime = m[f"{tree}__GTIME"] / 1e3
    k = int(np.argmin(np.abs(gtime - t_s)))
    psi = m[f"{tree}__PSIRZ"][k]
    norm = (psi - m[f"{tree}__SSIMAG"][k]) / (m[f"{tree}__SSIBRY"][k] - m[f"{tree}__SSIMAG"][k])
    f = RegularGridInterpolator((m[f"{tree}__Z"], m[f"{tree}__R"]), norm,
                                bounds_error=False, fill_value=np.nan)
    rho = m[f"{tree}__RHOVN"][k] if f"{tree}__RHOVN" in m.files else None
    return f, rho, float(gtime[k])


def psin_at(f, r, z):
    out = np.full(np.shape(r), np.nan)
    ok = np.isfinite(r) & np.isfinite(z)
    out[ok] = f(np.stack([z[ok], r[ok]], axis=1))
    return out


def chord_geometry(m, t_s):
    """MDSplus (R, Z) of the IGNITE channels: TS core index i = chord i (padded to 44),
    CER index i = tangential channel T(i+1) (verified by exact value match)."""
    geo = {}
    r = np.full(44, np.nan)
    z = np.full(44, np.nan)
    n = len(m["ts_core_r"])
    r[:n], z[:n] = m["ts_core_r"], m["ts_core_z"]
    geo["ts"] = (r, z)
    r = np.full(48, np.nan)
    z = np.full(48, np.nan)
    for i in range(48):
        key = f"cer_t{i + 1:02d}"
        if f"{key}_r" in m.files:
            t = m[f"{key}_time"] / 1e3
            k = int(np.argmin(np.abs(t - t_s)))
            r[i] = np.atleast_1d(m[f"{key}_r"])[min(k, np.size(m[f"{key}_r"]) - 1)]
            z[i] = np.atleast_1d(m[f"{key}_z"])[min(k, np.size(m[f"{key}_z"]) - 1)]
    geo["cer"] = (r, z)
    return geo


def csv_geometry():
    """The static sensor_geometry_v1.csv positions used before (TS C00-C43, CER T01-T48)."""
    rows = {r["id"]: r for r in csv.DictReader(open(GEOMETRY))}

    def get(pattern, n):
        vals = [(rows[pattern.format(i=i, n=i + 1)]["r1_m"],
                 rows[pattern.format(i=i, n=i + 1)]["z1_m"]) for i in range(n)]
        return (np.array([float(a) if a else np.nan for a, _ in vals]),
                np.array([float(b) if b else np.nan for _, b in vals]))

    return {"ts": get("thomson_scattering/C{i:02d}/ts_core_temp", 44),
            "cer": get("cer/T{n:02d}/cer_ti", 48)}


def raw_frame_mean(m, name, t0, t1):
    """Mean of the raw MDSplus samples in [t0, t1) per IGNITE channel (physical units)."""
    if name.startswith("ts_"):
        q = "temp" if name.endswith("temp") else "density"
        y = m[f"ts_core_{q}"].astype(float)
        t = m["ts_core_time"] / 1e3
        w = (t >= t0) & (t < t1)
        y = np.where(y[:, w] > 0, y[:, w], np.nan)  # TS writes 0 for missing
        out = np.full(44, np.nan)
        n_ok = np.isfinite(y).sum(axis=1)
        mean = np.where(n_ok > 0, np.nansum(y, axis=1) / np.maximum(n_ok, 1), np.nan)
        out[: y.shape[0]] = mean
        return out
    q = "temp" if name == "cer_ti" else "rot"
    out = np.full(48, np.nan)
    for i in range(48):
        key = f"cer_t{i + 1:02d}"
        if f"{key}_{q}" not in m.files:
            continue
        t = m[f"{key}_time"] / 1e3
        y = m[f"{key}_{q}"].astype(float)
        w = (t >= t0) & (t < t1)
        if w.any():
            out[i] = np.mean(y[w])
    return out


def zipfit_profile(m, node, t_s, rho_n, psin_grid):
    """ZIPFIT slice nearest t_s on psi_N, using the equilibrium's rho_N(psi_N)."""
    key = f"zipfit_{node}"
    if key not in m.files or rho_n is None:
        return None
    t = m[f"{key}_time"] / 1e3
    k = int(np.argmin(np.abs(t - t_s)))
    if abs(t[k] - t_s) > 0.03:
        return None
    rhon = m[f"{key}_rhon"]
    psin = np.interp(rhon, rho_n, psin_grid, right=np.nan)
    return psin, m[key][k], float(t[k])


def cake_profile(path, key, t_s):
    import h5py

    with h5py.File(path, "r") as c:
        t = c["profs/time"][:] / 1e3
        k = int(np.argmin(np.abs(t - t_s)))
        if abs(t[k] - t_s) > 0.03:
            return None
        y = c[f"profs/{key}"][k]
        if key == "v_tor_c":
            y = y / c["profs/r_mid"][k]  # rad/s
        # CAKE's own raw points and the psi_N it gave them (T_e, n_e, T_C only:
        # its rotation points are v_tor, whose R is not stored with them)
        raw = None
        if key != "v_tor_c" and f"profs/ps_{key}" in c:
            raw = (c[f"profs/ps_{key}"][k], c[f"profs/rw_{key}"][k])
        return c["profs/psi_n"][:], y, raw, float(t[k])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--ignite_dir", required=True)
    p.add_argument("--omega_dir", required=True)
    p.add_argument("--cake_dir", default="/scratch/gpfs/EKOLEMEN/D3D/cake")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--shots", default="204011,200729,201240,201081,201085")
    p.add_argument("--time", type=float, default=3.0, help="Start of the 50 ms frame (s).")
    args = p.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    shots = args.shots.split(",")
    frame = int(round((args.time - T0) / FRAME_S))
    t0, t1 = T0 + frame * FRAME_S, T0 + (frame + 1) * FRAME_S
    tc = 0.5 * (t0 + t1)
    csv_geo = csv_geometry()

    fig, axes = plt.subplots(len(ROWS), len(shots), figsize=(3.6 * len(shots), 2.7 * len(ROWS)),
                             squeeze=False)
    mfig, maxes = plt.subplots(2, len(shots), figsize=(3.6 * len(shots), 5.4), squeeze=False)
    report = {}
    for col, shot in enumerate(shots):
        ig = np.load(Path(args.ignite_dir) / f"{shot}_profiles.npz")
        m = np.load(Path(args.omega_dir) / f"{shot}.npz")
        cake = Path(args.cake_dir) / f"{shot}.h5"
        geo = chord_geometry(m, tc)
        eqs = {tree: eq_slice(m, tree, tc) for tree in TREES if f"{tree}__PSIRZ" in m.files}
        f01, rho01, gt01 = eqs["EFIT01"]
        psin_grid = m["EFIT01__PSIN"] if "EFIT01__PSIN" in m.files else np.linspace(0, 1, 65)
        rep = {"frame": [t0, t1], "efit01_time": gt01}

        # mapping check: CSV geometry vs MDSplus geometry, and tree vs tree
        for diag, mrow in (("ts", 0), ("cer", 1)):
            r, z = geo[diag]
            base = psin_at(f01, r, z)
            rc, zc = csv_geo[diag]
            dcsv = psin_at(f01, rc, zc) - base
            ax = maxes[mrow, col]
            idx = np.arange(len(base))
            ax.plot(idx, dcsv, "o", ms=3, color="tab:red", label="CSV geometry - MDSplus geometry")
            rep[f"{diag}_dz_csv_vs_mds_max_m"] = float(np.nanmax(np.abs(zc - z)))
            rep[f"{diag}_dr_csv_vs_mds_max_m"] = float(np.nanmax(np.abs(rc - r)))
            rep[f"{diag}_dpsin_csv_max"] = float(np.nanmax(np.abs(dcsv)))
            for tree, color in (("EFITRT1", "tab:purple"), ("EFIT02", "tab:gray")):
                if tree in eqs:
                    d = psin_at(eqs[tree][0], r, z) - base
                    ax.plot(idx, d, "s", ms=2.5, color=color, label=f"{tree} - EFIT01")
                    inside = base < 1.0
                    rep[f"{diag}_dpsin_{tree}_median_inside"] = float(np.nanmedian(np.abs(d[inside])))
            ax.axhline(0, color="0.6", lw=0.8)
            ax.set_xlabel("TS core chord index" if diag == "ts" else "CER chord index (T01 = 0)")
            if col == 0:
                ax.set_ylabel(r"$\Delta\psi_N$")
            if mrow == 0:
                ax.set_title(str(shot), fontsize=9, loc="left")

        for row, (name, label, scale, znode, zscale, ckey, cscale) in enumerate(ROWS):
            ax = axes[row, col]
            diag = "ts" if name.startswith("ts_") else "cer"
            r, z = geo[diag]
            x = psin_at(f01, r, z)
            meas = np.nanmean(ig[f"meas__{name}"][frame], axis=-1)
            recon = np.nanmean(ig[f"recon__{name}"][frame], axis=-1)
            raw = raw_frame_mean(m, name, t0, t1)
            if name == "cer_rot":  # km/s / m = krad/s
                meas, recon, raw = meas / r, recon / r, raw / r
            else:
                meas, recon, raw = meas * scale, recon * scale, raw * scale
            # IGNITE's measured frame mean should equal the raw MDSplus frame mean
            ok = np.isfinite(meas) & np.isfinite(raw)
            if ok.any():
                rel = np.abs(meas[ok] - raw[ok]) / np.maximum(np.abs(raw[ok]), 1e-9)
                rep[f"{name}_meas_vs_raw_median_rel"] = float(np.median(rel))
            # reconstruction vs measurement, inside the separatrix
            ok = np.isfinite(meas) & np.isfinite(recon) & (x < 1.0)
            if ok.any():
                rep[f"{name}_recon_minus_meas_median"] = float(np.median(recon[ok] - meas[ok]))
            order = np.argsort(np.where(np.isfinite(x), x, np.inf))
            order = order[np.isfinite(x[order])]
            ax.plot(x[order], raw[order], "o", ms=4.5, mfc="none", color=TRUTH,
                    label="measured (MDSplus, 50 ms mean)")
            ax.plot(x[order], recon[order], ".-", ms=3, lw=1.1, color=PRED,
                    label="IGNITE codec reconstruction (50 ms mean)")
            zp = zipfit_profile(m, znode, tc, rho01, psin_grid)
            if zp is not None:
                ax.plot(zp[0], zp[1] * zscale, "-", lw=1.4, color=ZIP, label="ZIPFIT01")
                # ZIPFIT evaluated at the chords, to score against
                zat = np.interp(x, zp[0][np.isfinite(zp[0])], (zp[1] * zscale)[np.isfinite(zp[0])],
                                right=np.nan)
                for lab, v in (("meas", raw), ("recon", recon)):
                    ok = np.isfinite(zat) & np.isfinite(v) & (x < 1.0)
                    if ok.sum() > 3:
                        rep[f"{name}_{lab}_minus_zipfit_median"] = float(np.median(v[ok] - zat[ok]))
            if cake.exists():
                cp = cake_profile(cake, ckey, tc)
                if cp is not None:
                    ax.plot(cp[0], cp[1] * cscale, "-", lw=1.4, color=CAKE, label="CAKE fit")
                    if cp[2] is not None:
                        ps, rw = cp[2]
                        ax.plot(ps, rw * cscale, "x", ms=3, color=CAKE, alpha=0.6,
                                label="CAKE raw points (its own psi_N)")
            ax.axvline(1.0, color="0.6", lw=0.8, ls="--")
            ax.set_xlim(0, 1.2)
            ax.set_xlabel(r"$\psi_N$ (EFIT01, MDSplus chord R/Z)")
            if col == 0:
                ax.set_ylabel(label)
            if row == 0:
                ax.text(0.02, 0.97, f"{shot}  {t0:.2f}-{t1:.2f} s", transform=ax.transAxes,
                        va="top", fontsize=9)
        report[shot] = rep
        print(shot, json.dumps(rep))

    handles, labels = [], []
    for ax in axes.ravel():
        for h, lab in zip(*ax.get_legend_handles_labels()):
            if lab not in labels:
                handles.append(h)
                labels.append(lab)
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out_dir / f"fit_compare_t{args.time:.2f}.png", dpi=130)
    handles, labels = maxes[0, 0].get_legend_handles_labels()
    mfig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8)
    mfig.tight_layout(rect=(0, 0.06, 1, 1))
    mfig.savefig(out_dir / f"mapping_check_t{args.time:.2f}.png", dpi=130)
    json.dump(report, open(out_dir / "fit_compare.json", "w"), indent=1)
    print("wrote", out_dir)


if __name__ == "__main__":
    main()
