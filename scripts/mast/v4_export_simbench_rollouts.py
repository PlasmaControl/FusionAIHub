#!/usr/bin/env python3
"""Export decoded IGNITE v4 rollouts in the format SimulatorBench v2 MHD reads (Format B).

`simbench_v2_mhd_eq.py` can only test the equilibrium / MHD gates on a rollout when the
input carries predicted magnetics. The hero bundle (`/tmp/raw_final_3k_bundle.pt`) holds
Mirnov spectrograms and 1D traces but no magnetics, and `v4_eval_rollout.py` writes only a
scorecard. This script reruns the rollout and saves, from one sampled seed per shot:

  * `slow/{truth,rollout,persistence}`: the decoded `magnetics_slow` signals (15 flux loops,
    76 pickup coils, 10 PF coil currents, solenoid current, Ip, line-integrated n_e) and the
    Thomson n_e profile. `truth` is the GT soft-code decode, `persistence` holds the last
    context frame (k0 - 1) for the whole horizon.
  * `mirnov/{mirnov_omv,mirnov_cc}`: one probe's log10 spectrogram (256 bins x frames*t_sub)
    for truth, rollout and persistence. The probe is the healthy one with the largest
    post-k0 GT variance, the same rule `screen_and_render_hero_shots.py` uses.
  * `traces["Thomson Core n_e (10¹⁹ m⁻³)"]`: (gt, rollout, persistence) core n_e, the 90th
    percentile of Thomson channels 35..85, as in the hero renderer.

Defaults reproduce the hero bundle's checkpoint and sampling settings
(`v4_fpp_1b_raw_final/dynamics_step03000.pt`, EMA, temperature 0.95, fast Gumbel 1.5, slow
Gumbel 0.5). The sample is a new draw, so the Mirnov `gen` differs from the hero bundle's.

Usage (GPU 2 or 3 on node13; GPUs 0-1 are reserved):
    scripts/mast/py.sh scripts/mast/v4_export_simbench_rollouts.py --gpu 2 \\
        --out /models/intermediate/mast/v4_fpp_5ms/eval/simbench_v2/decoded_rollouts_simbench.pt
"""
from __future__ import annotations

import argparse
import datetime
import math
import subprocess
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_REPO_ROOT / "src"), str(_REPO_ROOT / "scripts" / "mast")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

DEFAULT_CKPT = Path("/models/intermediate/mast/v4_fpp_5ms/runs/v4_fpp_1b_raw_final/dynamics_step03000.pt")
DEFAULT_CACHE_DIR = Path("/models/intermediate/mast/v4_fpp_5ms/cache")
NE_TRACE_KEY = "Thomson Core n_e (10¹⁹ m⁻³)"

# Signals SimulatorBench v2 MHD reads (`_extract_mag_bundle_from_slow`) plus the density signals
SLOW_EXPORT_SIGNALS: tuple[str, ...] = (
    "magnetics-flux_loop_flux",
    "magnetics-b_field_pol_probe_ccbv_field",
    "magnetics-b_field_pol_probe_obr_field",
    "magnetics-b_field_pol_probe_obv_field",
    "pf_active-coil_current",
    "pf_active-solenoid_current",
    "summary-ip",
    "interferometer-n_e_line",
    "thomson_scattering-n_e",
)


def _core_ne_1e19(ne2d: np.ndarray, n_f: int) -> np.ndarray:
    a = np.asarray(ne2d, dtype=np.float64)[:, :n_f]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanpercentile(a[35:85, :], 90.0, axis=0) * 1e-19


def _spectrogram_2d(arr: np.ndarray, ch: int, n_f: int) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32)[:n_f]
    return np.concatenate([a[f, ch] for f in range(n_f)], axis=1)


def _git_head() -> str:
    try:
        return subprocess.run(
            ["git", "-C", str(_REPO_ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def export_shot(bundle: Any, v4_eval_rollout: Any, shot: int, args: argparse.Namespace, gumbel_map: dict[str, float]) -> dict[str, Any]:
    entry = torch.load(Path(args.cache_dir) / f"{shot}.pt", map_location="cpu", weights_only=False)
    n_cache = int(entry["n_frames"])
    horizon = int(args.horizon) if args.horizon > 0 else n_cache - int(args.k0)
    r = v4_eval_rollout.rollout_v4_shot(
        bundle,
        shot,
        k0=int(args.k0),
        horizon=horizon,
        n_seeds=1,
        seed_base=int(args.seed_base),
        temperature=float(args.temperature),
        gumbel=gumbel_map,
        decode_steps=int(args.decode_steps),
        split="val",
        stop_on_eos=False,
    )
    dec = v4_eval_rollout.decode_v4_seed_to_physical(r, 0, bundle, load_camera=False, calibrate_sxr_level=False)
    n_f = int(r["n_frames"])
    k0 = int(r["k0"])

    slow_dec = dec.get("slow") or {}
    slow: dict[str, dict[str, np.ndarray]] = {}
    for role in ("truth", "rollout", "persistence"):
        src = slow_dec.get(role) or {}
        slow[role] = {s: np.asarray(src[s], dtype=np.float32) for s in SLOW_EXPORT_SIGNALS if s in src}
    missing = [s for s in SLOW_EXPORT_SIGNALS if s not in slow["rollout"]]

    mirnov: dict[str, dict[str, Any]] = {}
    for mkey in ("mirnov_omv", "mirnov_cc"):
        me = (dec.get("mirnov") or {}).get(mkey)
        if not (isinstance(me, dict) and all(k in me for k in ("truth", "rollout", "persistence"))):
            continue
        tr = np.asarray(me["truth"], dtype=np.float32)[:n_f]
        ok_idx = np.flatnonzero(np.asarray(me.get("probe_ok", np.ones(tr.shape[1], dtype=bool)), dtype=bool))
        if ok_idx.size == 0:
            continue
        ch = int(ok_idx[int(np.argmax([float(np.nanstd(tr[k0:n_f, c])) for c in ok_idx]))])
        mirnov[mkey] = {
            "gt": _spectrogram_2d(me["truth"], ch, n_f),
            "gen": _spectrogram_2d(me["rollout"], ch, n_f),
            "pers": _spectrogram_2d(me["persistence"], ch, n_f),
            "ch": ch,
        }

    traces: dict[str, tuple[np.ndarray, ...]] = {}
    if all("thomson_scattering-n_e" in slow[r_] for r_ in ("truth", "rollout", "persistence")):
        traces[NE_TRACE_KEY] = (
            _core_ne_1e19(slow["truth"]["thomson_scattering-n_e"], n_f),
            _core_ne_1e19(slow["rollout"]["thomson_scattering-n_e"], n_f),
            _core_ne_1e19(slow["persistence"]["thomson_scattering-n_e"], n_f),
        )

    return {
        "shot": int(shot),
        "n_frames": n_f,
        "k0": k0,
        "t0_s": float(entry["t0_s"]),
        "dt_s": float(entry.get("dt_s", 0.005)),
        "seed": int(args.seed_base),
        "slow": slow,
        "slow_missing_signals": missing,
        "mirnov": mirnov,
        "traces": traces,
    }


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    ap.add_argument("--cache_dir", type=Path, default=DEFAULT_CACHE_DIR)
    ap.add_argument("--shots", default="28308,29807")
    ap.add_argument("--k0", type=int, default=20)
    ap.add_argument("--horizon", type=int, default=0, help="Frames after k0 (0 = to the end of the cached shot)")
    ap.add_argument("--seed_base", type=int, default=0)
    ap.add_argument("--temperature", type=float, default=0.95)
    ap.add_argument("--fast_gumbel", type=float, default=1.5)
    ap.add_argument("--slow_gumbel", type=float, default=0.5)
    ap.add_argument("--decode_steps", type=int, default=10)
    ap.add_argument("--no_ema", action="store_true")
    ap.add_argument("--gpu", type=int, default=2, help="CUDA device index (node13: use 2 or 3)")
    ap.add_argument("--out", type=Path, required=True)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.gpu in (0, 1):
        raise SystemExit("GPUs 0 and 1 on node13 are reserved; pass --gpu 2 or --gpu 3")
    import screen_and_render_hero_shots as hero
    import v4_eval_rollout

    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)
    t0 = time.time()
    bundle = v4_eval_rollout.load_v4_model_and_codecs(
        args.ckpt, cache_dir=args.cache_dir, device=device, use_ema=not args.no_ema, load_tokeye=False, load_camera=False
    )
    gumbel_map = hero._build_clean_gumbel_map(v4_eval_rollout, fast_g=args.fast_gumbel, slow_g=args.slow_gumbel)
    print(f"[export] loaded {args.ckpt.name} step={bundle.step} in {time.time() - t0:.1f}s", flush=True)

    shots_out: dict[int, Any] = {}
    for sh in (int(s) for s in args.shots.split(",") if s.strip()):
        ts = time.time()
        rec = export_shot(bundle, v4_eval_rollout, sh, args, gumbel_map)
        shots_out[sh] = rec
        print(
            f"[export] shot {sh}: n_frames={rec['n_frames']} k0={rec['k0']} t0_s={rec['t0_s']:.4f} "
            f"mirnov={sorted(rec['mirnov'])} missing_slow={rec['slow_missing_signals']} ({time.time() - ts:.1f}s)",
            flush=True,
        )

    doc = {
        "model_label": f"ignite_v4_{args.ckpt.parent.name}_step{int(bundle.step)}",
        "ckpt": str(args.ckpt),
        "step": int(bundle.step),
        "sampling": {
            "use_ema": not args.no_ema,
            "temperature": args.temperature,
            "fast_gumbel": args.fast_gumbel,
            "slow_gumbel": args.slow_gumbel,
            "decode_steps": args.decode_steps,
            "seed_base": args.seed_base,
            "n_seeds": 1,
        },
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "git_head": _git_head(),
        "shots": shots_out,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(doc, args.out)
    mb = args.out.stat().st_size / 2**20
    print(f"[export] wrote {args.out} ({mb:.1f} MiB, {time.time() - t0:.1f}s total)", flush=True)
    return 0 if all(not r["slow_missing_signals"] and math.isfinite(r["t0_s"]) for r in shots_out.values()) else 2


if __name__ == "__main__":
    raise SystemExit(main())
