"""Measured profiles against their frozen-codec reconstruction (IGNITE slow-TS codecs).

The dynamics model never sees a profile directly: each 50 ms frame of a profile
diagnostic is a (channels, 5) window at 100 Hz that the frozen slow-TS codec
(``ignite_codecs_v4``) compresses into 4 FSQ tokens. Whatever the dynamics model
predicts is decoded through the same codec, so this reconstruction is the best
profile a perfect token prediction can give.

For each shot this script

* loads the codec input windows from ``{shot}_processed.h5`` (the training loader,
  frame 0 at ``t0_start`` = 1.0 s),
* decodes the shot's cached frame codes (the tokens the dynamics model trains on),
  re-encodes the windows to check those codes still match the data,
* converts both to physical units with the codecs' own normalisation, and
* plots them against chord position from ``sensor_geometry_v1.csv``.

Figures:

``profiles_t<time>.png``
    Rows are signals, columns are shots, at one time sample.
``profiles_psin_t<time>.png``
    The same against psi_N, for shots with an EFIT01 time series
    (``geqdsk_<shot>.npz`` from ``analysis/paper_figures/fetch_geqdsk.py``).
``traces_<shot>.png``
    Time traces of a few chords over the whole shot, 10 ms samples.

Each ``<shot>_profiles.npz`` holds ``meas__<m>`` / ``recon__<m>`` (F, C, 5) in physical
units, ``pos__<m>`` (C,) and, with EFIT, ``psin__<m>`` (F, C) at each frame centre.

Usage::

    python analysis/profile_codec_examples.py --out_dir <dir> \
        --shots 203213,204011,200729,201240,192945 --time 3.02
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
import torch  # noqa: E402

IGNITE = Path("/scratch/gpfs/EKOLEMEN/ps9551/ignite/models")
DEFAULTS = dict(
    data_dir="/scratch/gpfs/EKOLEMEN/ps9551/FusionAIHub/claude_scratch/codec_fidelity/processed",
    cache_dir=str(IGNITE / "ignite_prod_v4/frame_codes"),
    codec_tmpl=str(IGNITE / "ignite_codecs_v4/{m}/codec_best.pt"),
    geometry="/scratch/gpfs/EKOLEMEN/D3D/sensor_geometry_v1.csv",
)
T0, FRAME_S, SAMPLE_S = 1.0, 0.05, 0.01

# name -> (label, scale to plotted unit, geometry id pattern, position axis)
SIGNALS = {
    "ts_core_temp": (r"$T_e$ (keV)", 1e-3, "thomson_scattering/C{i:02d}/ts_core_temp", "z"),
    "ts_core_density": (
        r"$n_e$ ($10^{19}$ m$^{-3}$)",
        1e-19,
        "thomson_scattering/C{i:02d}/ts_core_density",
        "z",
    ),
    "cer_ti": (r"$T_i$ (keV)", 1e-3, "cer/T{n:02d}/cer_ti", "r"),
    "cer_rot": (r"$v_{tor}$ (km/s)", 1.0, "cer/T{n:02d}/cer_rot", "r"),
    "mse": ("MSE pitch angle (deg)", 1.0, "mse/MS{n:02d}", "index"),
}
CHANNEL_NAME = {
    "ts_core_temp": "C{i:02d}",
    "ts_core_density": "C{i:02d}",
    "cer_ti": "T{n:02d}",
    "cer_rot": "T{n:02d}",
    "mse": "MS{n:02d}",
}
TRUTH, PRED = "tab:blue", "tab:orange"


def chord_positions(path, name, n_channels):
    """(R or Z in m) of each channel of ``name``, from the sensor geometry table.

    Chords without a position in the table (CER T25-T32, T37-T40) are NaN. MSE chords
    come from several arrays with different views, so sorting them by R mixes arrays;
    MSE is plotted against chord number instead.
    """
    _, _, pattern, axis = SIGNALS[name]
    if axis == "index":
        return np.arange(1, n_channels + 1, dtype=float)
    r, z = chord_rz(path, name, n_channels)
    return z if axis == "z" else r


def chord_rz(path, name, n_channels):
    """(R, Z) in m of each channel of ``name``; NaN where the table has none."""
    rows = {r["id"]: r for r in csv.DictReader(open(path))}
    pattern = SIGNALS[name][2]
    out = []
    for key in ("r1_m", "z1_m"):
        values = [rows[pattern.format(i=i, n=i + 1)][key] for i in range(n_channels)]
        out.append(np.array([float(v) if v else np.nan for v in values]))
    return out[0], out[1]


def chord_psin(efit_path, r, z, n_frames):
    """Normalised poloidal flux of each chord at each frame centre, (F, C).

    Uses the EFIT slice nearest each frame centre (EFIT01 from
    ``analysis/paper_figures/fetch_geqdsk.py``: ``PSIRZ`` is (t, Z, R) on the
    ``R``/``Z`` grid, ``GTIME`` in ms). psi_N = (psi - psi_axis) / (psi_bdry - psi_axis).
    """
    from scipy.interpolate import RegularGridInterpolator

    eq = np.load(efit_path)
    gtime = eq["GTIME"] / 1e3
    ok = np.isfinite(r) & np.isfinite(z)
    points = np.stack([z[ok], r[ok]], axis=1)
    psin = np.full((n_frames, r.size), np.nan)
    for f in range(n_frames):
        k = int(np.argmin(np.abs(gtime - (T0 + (f + 0.5) * FRAME_S))))
        psi = RegularGridInterpolator((eq["Z"], eq["R"]), eq["PSIRZ"][k])(points)
        psin[f, ok] = (psi - eq["SSIMAG"][k]) / (eq["SSIBRY"][k] - eq["SSIMAG"][k])
    return psin


@torch.no_grad()
def shot_profiles(shot, codecs, convert, args):
    """Measured and reconstructed windows of one shot in physical units.

    Returns ``{name: dict(meas=(F, C, 5), recon=(F, C, 5), code_match=float)}``.
    """
    from tokamak_foundation_model.ignite import eval_dynamics as ev
    from tokamak_foundation_model.ignite import train_dynamics as td

    cache = torch.load(Path(args.cache_dir) / f"{shot}.pt", weights_only=False)
    out = {}
    for name, (codec, cfg, family) in codecs.items():
        dataset = td._single_shot_dataset(
            name, family, cfg, shot, args.data_dir, t0_start=T0
        )
        cached = cache["codes"][name].long()
        n = min(len(dataset), cached.shape[0])
        windows, masks = [], []
        for t in range(n):
            item = dataset[t]
            windows.append(td._window(item).float())
            masks.append(np.asarray(item[1], dtype=bool))
        windows = torch.stack(windows)
        fresh = torch.cat(
            [td.encode_flat(codec, windows[i : i + 64]) for i in range(0, n, 64)]
        )
        recon = torch.cat(
            [ev.decode_flat(codec, cached[i : i + 64]) for i in range(0, n, 64)]
        )
        meas = convert[name](windows.numpy())
        meas[~np.stack(masks)[:, : meas.shape[1]]] = np.nan
        out[name] = dict(
            meas=meas,
            recon=convert[name](recon.numpy()),
            code_match=float((fresh == cached[:n]).float().mean()),
        )
    return out


def plot_profiles(data, shots, splits, positions, time, path):
    frame = int(round((time - T0) / FRAME_S - 0.5))
    sample = int(round((time - T0 - frame * FRAME_S) / SAMPLE_S))
    names = list(SIGNALS)
    fig, axes = plt.subplots(
        len(names), len(shots), figsize=(3.4 * len(shots), 2.5 * len(names)),
        squeeze=False,
    )
    for col, shot in enumerate(shots):
        for row, name in enumerate(names):
            ax = axes[row, col]
            label, scale, _, axis = SIGNALS[name]
            x = positions[name]
            meas = data[shot][name]["meas"][frame, :, sample] * scale
            recon = data[shot][name]["recon"][frame, :, sample] * scale
            order = np.argsort(x)
            order = order[np.isfinite(x[order])]
            ax.plot(x[order], meas[order], "o", ms=3.5, color=TRUTH, label="measured")
            ax.plot(x[order], recon[order], ".-", ms=2.5, lw=1.2, color=PRED,
                    label="codec reconstruction")
            ax.set_xlabel({"z": "Z (m) at R = 1.94 m", "r": "R (m)",
                           "index": "MSE chord (MS01-MS69)"}[axis])
            if col == 0:
                ax.set_ylabel(label)
            if row == 0:
                ax.text(0.02, 0.97, f"{shot} ({splits[shot]})", transform=ax.transAxes,
                        va="top", fontsize=9)
    axes[0, -1].legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


PSIN_SIGNALS = ("ts_core_temp", "ts_core_density", "cer_ti", "cer_rot")


def plot_profiles_psin(data, psin, shots, splits, time, path):
    """Profiles against psi_N at one time sample; rows are signals, columns shots."""
    frame = int(round((time - T0) / FRAME_S - 0.5))
    sample = int(round((time - T0 - frame * FRAME_S) / SAMPLE_S))
    fig, axes = plt.subplots(
        len(PSIN_SIGNALS), len(shots), figsize=(3.4 * len(shots), 2.5 * len(PSIN_SIGNALS)),
        squeeze=False,
    )
    for col, shot in enumerate(shots):
        for row, name in enumerate(PSIN_SIGNALS):
            ax = axes[row, col]
            label, scale, _, _ = SIGNALS[name]
            x = psin[shot][name][frame]
            meas = data[shot][name]["meas"][frame, :, sample] * scale
            recon = data[shot][name]["recon"][frame, :, sample] * scale
            order = np.argsort(x)
            order = order[np.isfinite(x[order])]
            ax.plot(x[order], meas[order], "o", ms=3.5, color=TRUTH, label="measured")
            ax.plot(x[order], recon[order], ".-", ms=2.5, lw=1.2, color=PRED,
                    label="codec reconstruction")
            ax.axvline(1.0, color="0.6", lw=0.8, ls="--")
            ax.set_xlim(0, 1.25)
            ax.set_xlabel(r"$\psi_N$ (EFIT01)")
            if col == 0:
                ax.set_ylabel(label)
            if row == 0:
                ax.text(0.02, 0.97, f"{shot} ({splits[shot]})", transform=ax.transAxes,
                        va="top", fontsize=9)
    axes[0, -1].legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_traces(data, shot, channels, path, t_end=None):
    names = list(SIGNALS)
    fig, axes = plt.subplots(len(names), 1, figsize=(10, 2.2 * len(names)), sharex=True)
    for ax, name in zip(axes, names):
        label, scale, _, _ = SIGNALS[name]
        meas, recon = data[shot][name]["meas"], data[shot][name]["recon"]
        F = meas.shape[0]
        t = T0 + np.arange(F * 5) * SAMPLE_S
        for c in channels[name]:
            chan = CHANNEL_NAME[name].format(i=c, n=c + 1)
            ax.plot(t, meas[:, c, :].reshape(-1) * scale, ".", ms=2, color=TRUTH)
            ax.plot(t, recon[:, c, :].reshape(-1) * scale, "-", lw=0.9, color=PRED)
            last = np.flatnonzero(np.isfinite(recon[:, c, :].reshape(-1)))
            if last.size:
                ax.annotate(chan, (t[last[-1]], recon[:, c, :].reshape(-1)[last[-1]] * scale),
                            fontsize=7, xytext=(2, 0), textcoords="offset points")
        ax.set_ylabel(label)
    # The decoder emits values with or without plasma; stop the axis just after the
    # plasma-current end time and mark it.
    if t_end is not None:
        for ax in axes:
            ax.axvline(t_end, color="0.5", lw=0.8, ls="--")
        axes[-1].set_xlim(T0, t_end + 0.3)
    axes[-1].set_xlabel("time (s)")
    axes[0].plot([], [], ".", color=TRUTH, label="measured")
    axes[0].plot([], [], "-", color=PRED, label="codec reconstruction")
    axes[0].legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def core_channels(data, shot, name, k=2):
    """The ``k`` channels with the largest mean |measured| value (finite stats only)."""
    meas, recon = data[shot][name]["meas"], data[shot][name]["recon"]
    with np.errstate(invalid="ignore"):
        level = np.nanmean(np.abs(meas), axis=(0, 2))
    level[~np.isfinite(level) | ~np.isfinite(recon).any(axis=(0, 2))] = -np.inf
    return [int(c) for c in np.argsort(level)[::-1][:k]]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out_dir", required=True)
    p.add_argument("--shots", default="203213,204011,200729,201240,192945")
    p.add_argument("--time", type=float, default=3.02, help="Shot time of the profiles (s).")
    p.add_argument("--split", default=str(
        IGNITE / "ignite_prod_v4/runs/ss75g_l48_spec3_h16/split_shots.json"))
    p.add_argument("--tend", default=str(IGNITE / "ignite_prod_v4/tend_ip_fallback.json"),
                   help="Plasma end times (s) per shot, for the trace axis.")
    p.add_argument("--efit_dir",
                   default="/scratch/gpfs/EKOLEMEN/ps9551/ignite/paper_figures/data8_maskfree_ftspec",
                   help="Directory of geqdsk_<shot>.npz (fetch_geqdsk.py); shots that "
                   "have one also get psi_N per chord and the psi_N figure.")
    for k, v in DEFAULTS.items():
        p.add_argument(f"--{k}", default=v)
    args = p.parse_args(argv)

    from tokamak_foundation_model.ignite import eval_dynamics as ev
    from tokamak_foundation_model.ignite import train_dynamics as td

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    shots = args.shots.split(",")
    tend = json.load(open(args.tend)) if Path(args.tend).exists() else {}
    split = json.load(open(args.split))
    splits = {
        s: "+".join(k for k in ("train", "val", "test") if s in split[k]) or "none"
        for s in shots
    }
    names = list(SIGNALS)
    codecs = td.load_frozen_codecs(names, tmpl=args.codec_tmpl)
    convert = ev.profile_converters(codecs, names)
    positions = {
        n: chord_positions(args.geometry, n, codecs[n][1].channels) for n in names
    }

    rz = {n: chord_rz(args.geometry, n, codecs[n][1].channels) for n in PSIN_SIGNALS}

    data, summary, psin = {}, {}, {}
    for shot in shots:
        data[shot] = shot_profiles(shot, codecs, convert, args)
        efit = Path(args.efit_dir) / f"geqdsk_{shot}.npz"
        if efit.exists():
            F = data[shot][PSIN_SIGNALS[0]]["meas"].shape[0]
            psin[shot] = {n: chord_psin(efit, *rz[n], F) for n in PSIN_SIGNALS}
        summary[shot] = {"split": splits[shot]}
        for n in names:
            d = data[shot][n]
            ok = np.isfinite(d["meas"]) & np.isfinite(d["recon"])
            err = np.abs(d["meas"] - d["recon"])[ok] * SIGNALS[n][1]
            summary[shot][n] = dict(
                shape_per_frame=list(d["meas"].shape[1:]),
                frames=int(d["meas"].shape[0]),
                cached_codes_match_fresh_encode=round(d["code_match"], 4),
                median_abs_err=float(np.median(err)) if err.size else None,
            )
        np.savez_compressed(
            out_dir / f"{shot}_profiles.npz",
            **{f"meas__{n}": data[shot][n]["meas"].astype(np.float32) for n in names},
            **{f"recon__{n}": data[shot][n]["recon"].astype(np.float32) for n in names},
            **{f"pos__{n}": positions[n] for n in names},
            **{f"psin__{n}": v.astype(np.float32) for n, v in psin.get(shot, {}).items()},
        )
        print(shot, json.dumps(summary[shot]))

    plot_profiles(data, shots, splits, positions, args.time,
                  out_dir / f"profiles_t{args.time:.2f}.png")
    with_efit = [s for s in shots if s in psin]
    if with_efit:
        plot_profiles_psin(data, psin, with_efit, splits, args.time,
                           out_dir / f"profiles_psin_t{args.time:.2f}.png")
    print("psi_N for", with_efit or "no shot (no geqdsk_<shot>.npz)")
    plot_traces(data, shots[0],
                {n: core_channels(data, shots[0], n) for n in names},
                out_dir / f"traces_{shots[0]}.png", t_end=tend.get(shots[0]))
    json.dump(summary, open(out_dir / "summary.json", "w"), indent=1)
    print("wrote", out_dir)


if __name__ == "__main__":
    main()
