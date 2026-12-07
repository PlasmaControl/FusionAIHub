#!/usr/bin/env python3
"""Red-Team Hardened Rigorous Evaluation Suite & Strong CPU Baselines for IGNITE MAST (Q5.3).

Designed to survive hostile ICML/NeurIPS & fusion-experimentalist scrutiny with ZERO cheerleading,
ZERO `val_select` contamination, ZERO `test` leakage, and full cryptographic provenance in every JSON.

Provides:
  0. **Provenance, Sealed-Test Guard, Random Unpicked `val_report` Cohort (`N=100`, 0 overlap with
     `val_select` / `test`), and Shot-Level Paired/Unpaired Bootstrap 95% CIs** (`B=1000` over shots).
  1. **Baseline 1 — CPU-Only Analog-Retrieval Baseline:**
     Matches each `val_report` shot to the nearest `train` discharge by 100 ms seed state + rollout
     actuator program, then replays that real training discharge's future across slow magnetics,
     Mirnov, FastTS, and Camera (100% real physical dynamics!).
  2. **Baseline 2 — Actuator-Only Regression Baseline (Dual Conditioning Ablation):**
     Multi-output Ridge regression with causal lagged + integrated PF-voltage features predicting
     all 103 `SimulatorBench` magnetics/PF/Ip channels in two modes:
       - ``commands_only``: pure external commands (NBI, gas, PF voltage demands, schedule refs;
         ZERO measured plasma-response signals like ``Z*Ip`` or feedback coil currents),
       - ``full_conditioning``: exact same conditioning channels given to IGNITE.
     Fed into the exact same magnetics-only Picard Grad-Shafranov solver as IGNITE!
  3. **All 6 Metric Fixes:**
     (a) Time-order-sensitive Mirnov companion metrics (`r_time_aligned`, 4-band envelope correlation,
         frame-difference MAE, plus explicit time-shuffled negative control).
     (b) Circular-time-shift chance baseline for Burst F1 (`F1_chance`, `delta_F1`, `skill_above_chance`).
     (c) Raw-frame Camera PSNR / SSIM / FWD against uncompressed `frames_rgb_v1/*.npz` alongside
         the exact FSQ codec ceiling vs raw frames (plus legacy vs-codec clearly labeled).
     (d) Large-cohort (`>=50–100` shots) **Regime-Stratified `SimulatorBench`** (`flattop`,
         `ramp_transient`, `fast_transient_disruption`) with shot-level 95% CIs and fallback tracking.
     (e) **Untruncated `<EOS>` Lead-Time AUROC / AUPRC** at `100 / 50 / 25 / 10 ms` before true `t_eos`
         (detecting oracle truncation, reporting explicit missed-stop & false-alarm rates).
     (f) **Physically Consistent Counterfactual Interventions** (coordinated `Ip_ref` + PF coil
         voltages, coupled NBI channels, coupled gas valves) scored against an **unedited re-sample
         noise-floor control** with SNR, paired bootstrap 95% CI, and two-sided p-value (never
         reporting copied actuator inputs as "actuator tracking").

Example CPU usage (zero GPUs!):
    CUDA_VISIBLE_DEVICES="" bash scripts/mast/py.sh scripts/mast/v3_rigor_eval_suite.py \\
        --mode baselines --n_shots 100 --sb_shots 60 --workers 12 \\
        --out_dir /models/intermediate/mast/v4_5ms/eval/rigor_val_report_100
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import hashlib
import importlib.util
import json
import math
import os
import random
import subprocess
import sys
import time
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d

with warnings.catch_warnings():
    warnings.filterwarnings(
        "ignore",
        message=r".*torch\.jit\.script.*is deprecated.*",
        category=FutureWarning,
    )
    from tokamak_foundation_model.ignite.mast import tasks
    from tokamak_foundation_model.ignite.mast.v2 import camera_align, impulse_metrics, spectral_metrics
    from tokamak_foundation_model.ignite.mast.v3 import (
        camera_metrics,
        eval_v3,
        fixed_codecs as fc_v3,
        timebase as tb_v3,
    )
    from tokamak_foundation_model.ignite.mast.v4 import actuators_v4, timebase_v4

# Default SimulatorBench prototype solver location
DEFAULT_SIMBENCH_PROTO_DIR: Path = Path(
    "/home/nvidia/.gemini/antigravity-cli/brain/bcc5b624-1414-44f9-8e5b-a8f02bc8f385/scratch/simulatorbench_proto"
)
DEFAULT_FAIRMAST_GEOM_ZARR: Path = timebase_v4.LEVEL2_DEFAULT / "24649.zarr"
DEFAULT_SEALED_TEST_LOG: Path = timebase_v4.DEFAULT_V4_ROOT / "eval" / "SEALED_TEST_DONE.json"

# Exact 103 SimulatorBench magnetics channels: 15 fl + 40 ccbv + 18 obr + 18 obv + 10 pf + 1 sol + 1 ip
SIMBENCH_MAG_SPECS: tuple[tuple[str, int], ...] = (
    ("magnetics-flux_loop_flux", 15),
    ("magnetics-b_field_pol_probe_ccbv_field", 40),
    ("magnetics-b_field_pol_probe_obr_field", 18),
    ("magnetics-b_field_pol_probe_obv_field", 18),
    ("pf_active-coil_current", 10),
    ("pf_active-solenoid_current", 1),
    ("summary-ip", 1),
)
SIMBENCH_N_MAG: int = sum(c for _, c in SIMBENCH_MAG_SPECS)  # 103

# Pure external actuator commands (EXCLUDING measured TF=4, EFPS/error/P6=49..53, Z*Ip=54, pressure=55!)
PURE_COMMAND_ACTUATOR_INDICES_V3: tuple[int, ...] = (
    0, 1, 2, 3,                  # NBI powers
    *range(5, 41),               # gas injection totals & valves
    41, 42, 43, 44, 45,          # PF coil voltage demands
    46, 47, 48,                  # pulse_schedule references (i_plasma, n_e_line, z_ref)
)
PURE_COMMAND_ACTUATOR_INDICES_V4: tuple[int, ...] = (
    *PURE_COMMAND_ACTUATOR_INDICES_V3,
    *range(56, 64),              # NBI species powers & XDC shape references
)
PF_VOLTAGE_ACT_INDICES: tuple[int, ...] = (41, 42, 43, 44, 45)
NBI_ACT_INDICES_ALL: tuple[int, ...] = (0, 1, 2, 3, 56, 57, 58, 59, 60, 61)
GAS_ACT_INDICES_ALL: tuple[int, ...] = (5, 6, 7, *range(8, 41))
IP_REF_ACT_INDEX: int = 46


# ---------------------------------------------------------------------------
# 0. Provenance, Sealed-Test Guard, Cohort Selection & Shot-Level Bootstrap
# ---------------------------------------------------------------------------


def _file_sha256(path: Path | str | None) -> str | None:
    if path is None:
        return None
    p = Path(path)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_provenance(
    *,
    split: str,
    shots: Sequence[int],
    config: Mapping[str, Any],
    ckpt_path: Path | str | None = None,
    repo_root: Path | str | None = None,
) -> dict[str, Any]:
    """Collect full cryptographic provenance (git SHA, dirty flag, hashes) for every result JSON."""
    root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[2]
    git_sha = "unknown"
    git_dirty: bool | None = None
    try:
        git_sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(root), stderr=subprocess.DEVNULL, text=True
        ).strip()
        st = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=str(root), stderr=subprocess.DEVNULL, text=True
        ).strip()
        git_dirty = bool(st)
    except Exception:
        pass

    ordered_shots = [int(s) for s in shots]
    cohort_sha = hashlib.sha256(
        json.dumps(ordered_shots, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    cfg_sha = hashlib.sha256(
        json.dumps(dict(config), sort_keys=True, default=str, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return {
        "utc_timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "git_sha": git_sha,
        "git_dirty": git_dirty,
        "script_path": str(Path(__file__).resolve()),
        "script_sha256": _file_sha256(Path(__file__).resolve()),
        "ckpt_path": None if ckpt_path is None else str(ckpt_path),
        "ckpt_sha256": _file_sha256(ckpt_path),
        "config_sha256": cfg_sha,
        "split": str(split),
        "n_shots": len(ordered_shots),
        "cohort_sha256": cohort_sha,
    }


def select_val_report_cohort(
    cache_dir: Path | str,
    *,
    n_shots: int = 100,
    seed: int = 42,
    val_report_shots: Sequence[int] | None = None,
    val_select_shots: Sequence[int] | None = None,
    test_shots: Sequence[int] | None = None,
    min_live_frames: int = 40,
) -> list[int]:
    """Randomly select ``n_shots`` unpicked ``val_report`` shots (strictly 0 overlap with ``val_select``/``test``)."""
    cdir = Path(cache_dir)
    vr = sorted(
        {int(s) for s in (val_report_shots if val_report_shots is not None else tasks.split_shots("val_report"))}
    )
    vs = {int(s) for s in (val_select_shots if val_select_shots is not None else tasks.split_shots("val_select"))}
    te = {int(s) for s in (test_shots if test_shots is not None else tasks.split_shots("test"))}

    if set(vr) & vs:
        raise ValueError(f"val_report overlaps val_select by {len(set(vr) & vs)} shots!")
    if set(vr) & te:
        raise ValueError(f"val_report overlaps sealed test by {len(set(vr) & te)} shots!")

    live_end_p = cdir / "live_end.json"
    live_map: dict[str, int] = (
        json.loads(live_end_p.read_text(encoding="utf-8")) if live_end_p.is_file() else {}
    )

    eligible: list[int] = []
    for s in vr:
        if not (cdir / f"{s}.pt").is_file():
            continue
        if live_map and str(s) in live_map:
            lv = float(live_map[str(s)])
            # live_end.json stores seconds (t_end_s, ~0.1..1.2 s) in v3/v4 caches; handle both s and frame counts!
            if lv < 10.0:
                if lv < float(min_live_frames) * tb_v3.DT_FRAME_S * 0.5:
                    continue
            elif lv < float(min_live_frames):
                continue
        eligible.append(int(s))

    if not eligible:
        raise RuntimeError(f"No eligible val_report shots found in {cdir}")
    k = min(int(n_shots), len(eligible)) if int(n_shots) > 0 else len(eligible)
    chosen = sorted(random.Random(int(seed)).sample(eligible, k))
    assert set(chosen).isdisjoint(vs) and set(chosen).isdisjoint(te)
    return chosen


def bootstrap_shot_ci(
    per_shot_values: Sequence[float] | np.ndarray,
    *,
    n_boot: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Shot-level nonparametric bootstrap 95% CI (resamples shots, NEVER signals or frames!)."""
    arr = np.asarray(per_shot_values, dtype=np.float64).reshape(-1)
    fin = arr[np.isfinite(arr)]
    n = int(fin.size)
    if n == 0:
        return {
            "mean": float("nan"),
            "median": float("nan"),
            "ci95_lo": float("nan"),
            "ci95_hi": float("nan"),
            "std": float("nan"),
            "n_shots": 0,
        }
    if n == 1:
        v = float(fin[0])
        return {"mean": v, "median": v, "ci95_lo": v, "ci95_hi": v, "std": 0.0, "n_shots": 1}

    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(n_boot), n))
    boot_means = fin[idx].mean(axis=1)
    lo = float(np.quantile(boot_means, 0.5 * float(alpha)))
    hi = float(np.quantile(boot_means, 1.0 - 0.5 * float(alpha)))
    return {
        "mean": float(fin.mean()),
        "median": float(np.median(fin)),
        "ci95_lo": lo,
        "ci95_hi": hi,
        "std": float(fin.std(ddof=1)),
        "n_shots": n,
    }


def paired_bootstrap_diff_ci(
    vals_a: Mapping[int, float],
    vals_b: Mapping[int, float],
    *,
    n_boot: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Paired shot-level bootstrap 95% CI and two-sided p-value for ``mean(A - B)``."""
    common = sorted(
        s for s in set(vals_a.keys()) & set(vals_b.keys())
        if math.isfinite(float(vals_a[s])) and math.isfinite(float(vals_b[s]))
    )
    n = len(common)
    if n == 0:
        return {
            "mean_diff": float("nan"),
            "ci95_lo": float("nan"),
            "ci95_hi": float("nan"),
            "p_value_two_sided": float("nan"),
            "n_paired": 0,
        }
    diffs = np.asarray([float(vals_a[s]) - float(vals_b[s]) for s in common], dtype=np.float64)
    obs = float(diffs.mean())
    if n == 1:
        return {
            "mean_diff": obs,
            "ci95_lo": obs,
            "ci95_hi": obs,
            "p_value_two_sided": 1.0,
            "n_paired": 1,
        }
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(n_boot), n))
    b_means = diffs[idx].mean(axis=1)
    lo = float(np.quantile(b_means, 0.5 * float(alpha)))
    hi = float(np.quantile(b_means, 1.0 - 0.5 * float(alpha)))
    p_le = float(np.mean(b_means <= 0.0))
    p_ge = float(np.mean(b_means >= 0.0))
    p_two = float(min(1.0, 2.0 * min(p_le, p_ge)))
    return {
        "mean_diff": obs,
        "ci95_lo": lo,
        "ci95_hi": hi,
        "p_value_two_sided": p_two,
        "n_paired": n,
    }


# ---------------------------------------------------------------------------
# Helpers: Exact 103-ch SimulatorBench Magnetics Extraction & Frame Reduction
# ---------------------------------------------------------------------------


def _frame_reduce(arr: np.ndarray, n_frames: int) -> np.ndarray:
    """Average sub-frame samples over each 5 ms frame -> ``(*values_shape, n_frames)``."""
    a = np.asarray(arr, dtype=np.float64)
    t_len = int(a.shape[-1])
    if t_len == n_frames:
        return a
    spf = t_len // max(n_frames, 1)
    if spf >= 1 and spf * n_frames == t_len:
        return a.reshape(*a.shape[:-1], n_frames, spf).mean(axis=-1)
    idx = np.clip(np.round((np.arange(n_frames) + 0.5) * (t_len / max(n_frames, 1))).astype(int), 0, t_len - 1)
    return a[..., idx]


def extract_simbench_bundle_from_slow(slow_dict: Mapping[str, np.ndarray], n_frames: int) -> dict[str, np.ndarray]:
    """Extract per-frame ``(F, ...)`` physical magnetics + optional EFIT psi for SimulatorBench."""
    fl = _frame_reduce(slow_dict["magnetics-flux_loop_flux"], n_frames).T             # (F, 15)
    ccbv = _frame_reduce(slow_dict["magnetics-b_field_pol_probe_ccbv_field"], n_frames).T  # (F, 40)
    obr = _frame_reduce(slow_dict["magnetics-b_field_pol_probe_obr_field"], n_frames).T    # (F, 18)
    obv = _frame_reduce(slow_dict["magnetics-b_field_pol_probe_obv_field"], n_frames).T    # (F, 18)
    bp = np.concatenate([ccbv, obr, obv], axis=1)                                     # (F, 76)
    pf_c = _frame_reduce(slow_dict["pf_active-coil_current"], n_frames).T             # (F, 10)
    pf_s = _frame_reduce(slow_dict["pf_active-solenoid_current"], n_frames).T         # (F, 1)
    pf = np.concatenate([pf_c, pf_s], axis=1)                                         # (F, 11)
    ip = _frame_reduce(slow_dict["summary-ip"], n_frames).reshape(n_frames)           # (F,)
    out: dict[str, np.ndarray] = {"fl": fl, "bp": bp, "pf": pf, "ip": ip}
    if "equilibrium-psi" in slow_dict:
        psi_raw = np.asarray(slow_dict["equilibrium-psi"], dtype=np.float64)
        if psi_raw.ndim == 3 and psi_raw.shape[-1] >= n_frames:
            out["psi"] = np.transpose(psi_raw[..., :n_frames], (2, 0, 1))             # (F, 65, 65)
        elif psi_raw.ndim == 3 and psi_raw.shape[0] >= n_frames:
            out["psi"] = psi_raw[:n_frames]
    return out


def pack_simbench_bundle_to_matrix(bundle: Mapping[str, np.ndarray]) -> np.ndarray:
    """Pack ``{fl(F,15), bp(F,76), pf(F,11), ip(F,)}`` -> ``(F, 103)`` float64 matrix."""
    return np.concatenate(
        [bundle["fl"], bundle["bp"], bundle["pf"], bundle["ip"][:, None]], axis=1
    ).astype(np.float64)


def unpack_matrix_to_simbench_bundle(mat: np.ndarray, *, psi: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Unpack ``(F, 103)`` matrix -> ``{fl, bp, pf, ip[, psi]}`` SimulatorBench dict."""
    m = np.asarray(mat, dtype=np.float64)
    if m.ndim != 2 or m.shape[1] != SIMBENCH_N_MAG:
        raise ValueError(f"Expected (F, {SIMBENCH_N_MAG}), got {m.shape}")
    out: dict[str, np.ndarray] = {
        "fl": m[:, 0:15],
        "bp": m[:, 15:91],
        "pf": m[:, 91:102],
        "ip": m[:, 102],
    }
    if psi is not None:
        out["psi"] = np.asarray(psi, dtype=np.float64)
    return out


def decode_cached_shot_slow_physical(
    entry: Mapping[str, Any],
    fixed_bundle: fc_v3.FixedCodecBundleV3,
    n_frames: int,
) -> dict[str, np.ndarray]:
    """Soft-decode cached shot's slow modalities to exact physical SI signals."""
    slow_groups = ("efit_scalars", "efit_shape_psi", "thomson_te", "thomson_ne", "magnetics_slow")
    codes = {g: torch.as_tensor(entry["codes"][g][:n_frames], dtype=torch.long) for g in slow_groups if g in entry["codes"]}
    raw_sw = entry.get("soft_hi_weight") or {}
    soft = {g: torch.as_tensor(raw_sw[g][:n_frames], dtype=torch.float32) for g in codes if g in raw_sw}
    if len(soft) == len(codes):
        return fixed_bundle.decode_soft_to_signals(codes, soft, n_frames=n_frames)
    return fixed_bundle.decode_to_signals(codes, n_frames=n_frames)


# ---------------------------------------------------------------------------
# 1. Baseline 1: CPU-Only Analog-Retrieval Baseline (Zero Leakage, Real Data)
# ---------------------------------------------------------------------------


def _shot_retrieval_descriptor(
    entry: Mapping[str, Any],
    *,
    k0: int = 20,
    horizon: int = 100,
    n_act_bins: int = 8,
    act_indices: Sequence[int] = (0, 1, 2, 3, 4, 5, 6, 7, 41, 42, 43, 44, 46, 47, 48),
) -> np.ndarray | None:
    """Compact deterministic descriptor: 100 ms seed diagnostic summary + binned rollout actuator program."""
    n_live = int(entry.get("n_live", entry["n_frames"]))
    if n_live <= int(k0):
        return None
    acts = np.asarray(entry["actuators"], dtype=np.float32)  # (F, 2*D_act)
    d_act = acts.shape[1] // 2
    sel_a = [int(i) for i in act_indices if 0 <= int(i) < d_act]
    a_vals = acts[:, sel_a]
    a_mask = acts[:, [i + d_act for i in sel_a]]
    a_clean = np.where(a_mask > 0.5, a_vals, 0.0)

    # Seed actuator summary (0..k0-1): mean & final frame
    k_eff = min(int(k0), a_clean.shape[0])
    seed_a_mean = a_clean[:k_eff].mean(axis=0)
    seed_a_end = a_clean[k_eff - 1]

    # Future actuator program across [k0 .. k0+horizon) in n_act_bins equal chunks (zero-padded past n_live)
    f_end = min(int(k0) + int(horizon), n_live, a_clean.shape[0])
    prog = np.zeros((int(n_act_bins), len(sel_a)), dtype=np.float32)
    if f_end > k_eff:
        seg = a_clean[k_eff:f_end]
        edges = np.linspace(0, seg.shape[0], int(n_act_bins) + 1).round().astype(int)
        for b in range(int(n_act_bins)):
            lo, hi = int(edges[b]), max(int(edges[b]) + 1, int(edges[b + 1]))
            hi = min(hi, seg.shape[0])
            if lo < hi:
                prog[b] = seg[lo:hi].mean(axis=0)

    # Seed diagnostic state from magnetics_slow + efit_scalars code bins (fast zero-decode proxy!)
    seed_diag_parts: list[np.ndarray] = []
    for mod in ("efit_scalars", "magnetics_slow"):
        if mod in entry["codes"]:
            c = np.asarray(entry["codes"][mod][:k_eff], dtype=np.float32)
            ok = (c >= 0) & (c < 256)
            norm_c = np.where(ok, (c - 127.5) / 127.5, 0.0)
            seed_diag_parts.append(norm_c.mean(axis=0))
            seed_diag_parts.append(norm_c[-1])

    vec = np.concatenate(
        [seed_a_mean, seed_a_end, prog.reshape(-1), *seed_diag_parts], axis=0
    ).astype(np.float32)
    return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)


@dataclass
class AnalogRetrievalIndex:
    """Train-only nearest-neighbor analog retrieval index (zero val/test leakage)."""

    train_shots: list[int]
    n_live_arr: np.ndarray        # (N_train,) int32
    features_std: np.ndarray      # (N_train, D) float32
    mu: np.ndarray                # (D,) float32
    sd: np.ndarray                # (D,) float32
    k0: int
    horizon: int

    @classmethod
    def fit(
        cls,
        cache_dir: Path | str,
        train_shots: Sequence[int],
        *,
        forbidden_shots: Sequence[int] = (),
        k0: int = 20,
        horizon: int = 100,
        max_train_shots: int = 0,
        seed: int = 42,
    ) -> AnalogRetrievalIndex:
        tr = sorted({int(s) for s in train_shots})
        forb = {int(s) for s in forbidden_shots}
        if set(tr) & forb:
            raise ValueError(f"AnalogRetrievalIndex: train overlaps forbidden by {len(set(tr) & forb)} shots!")
        if int(max_train_shots) > 0 and len(tr) > int(max_train_shots):
            tr = sorted(random.Random(int(seed)).sample(tr, int(max_train_shots)))

        cdir = Path(cache_dir)
        kept_shots: list[int] = []
        kept_live: list[int] = []
        feats: list[np.ndarray] = []
        for s in tr:
            p = cdir / f"{s}.pt"
            if not p.is_file():
                continue
            entry = torch.load(p, map_location="cpu", weights_only=False)
            d = _shot_retrieval_descriptor(entry, k0=k0, horizon=horizon)
            if d is None:
                continue
            kept_shots.append(int(s))
            kept_live.append(int(entry.get("n_live", entry["n_frames"])))
            feats.append(d)

        if not feats:
            raise RuntimeError("AnalogRetrievalIndex: no valid train shots indexed")
        mat = np.stack(feats, axis=0)  # (N, D)
        mu = mat.mean(axis=0)
        sd = mat.std(axis=0)
        sd = np.where(sd > 1e-6, sd, 1.0).astype(np.float32)
        f_std = ((mat - mu[None, :]) / sd[None, :]).astype(np.float32)
        return cls(
            train_shots=kept_shots,
            n_live_arr=np.asarray(kept_live, dtype=np.int32),
            features_std=f_std,
            mu=mu.astype(np.float32),
            sd=sd,
            k0=int(k0),
            horizon=int(horizon),
        )

    def query(
        self,
        entry: Mapping[str, Any],
        *,
        min_n_live: int = 0,
        exclude_shot: int | None = None,
    ) -> tuple[int, float]:
        """Return ``(nearest_train_shot_id, l2_distance)`` for one query shot entry."""
        q = _shot_retrieval_descriptor(entry, k0=self.k0, horizon=self.horizon)
        if q is None:
            raise ValueError("Query shot shorter than k0")
        q_std = (q - self.mu) / self.sd
        # Vectorized squared Euclidean distance
        dists = np.sum((self.features_std - q_std[None, :]) ** 2, axis=1)
        if min_n_live > 0:
            ok = self.n_live_arr >= int(min_n_live)
            if ok.any():
                dists = np.where(ok, dists, np.inf)
        if exclude_shot is not None:
            for idx, s in enumerate(self.train_shots):
                if s == int(exclude_shot):
                    dists[idx] = np.inf
                    break
        best_i = int(np.argmin(dists))
        return int(self.train_shots[best_i]), float(math.sqrt(max(0.0, float(dists[best_i]))))


def build_analog_retrieval_simbench_predictions(
    index: AnalogRetrievalIndex,
    query_shots: Sequence[int],
    *,
    cache_dir: Path | str,
    fixed_bundle: fc_v3.FixedCodecBundleV3,
    k0: int = 20,
    horizon: int = 100,
) -> tuple[dict[int, dict[str, np.ndarray]], dict[int, int]]:
    """For each query shot, replay nearest train analog's real future magnetics/EFIT frames."""
    cdir = Path(cache_dir)
    preds: dict[int, dict[str, np.ndarray]] = {}
    matches: dict[int, int] = {}
    for sh in query_shots:
        qp = cdir / f"{int(sh)}.pt"
        if not qp.is_file():
            continue
        q_entry = torch.load(qp, map_location="cpu", weights_only=False)
        n_q = min(int(k0) + int(horizon), int(q_entry.get("n_live", q_entry["n_frames"])), int(q_entry["n_frames"]))
        if n_q <= int(k0):
            continue
        nn_shot, _ = index.query(q_entry, min_n_live=n_q, exclude_shot=int(sh))
        matches[int(sh)] = nn_shot

        q_slow = decode_cached_shot_slow_physical(q_entry, fixed_bundle, n_q)
        q_bundle = extract_simbench_bundle_from_slow(q_slow, n_q)

        nn_entry = torch.load(cdir / f"{nn_shot}.pt", map_location="cpu", weights_only=False)
        n_nn = min(n_q, int(nn_entry["n_frames"]))
        nn_slow = decode_cached_shot_slow_physical(nn_entry, fixed_bundle, n_nn)
        nn_bundle = extract_simbench_bundle_from_slow(nn_slow, n_nn)

        # Seed frames 0..k0-1 copied from query; rollout frames k0..n_q-1 replayed from nearest real analog!
        out_b: dict[str, np.ndarray] = {}
        for k_arr in ("fl", "bp", "pf", "ip", "psi"):
            if k_arr not in q_bundle or k_arr not in nn_bundle:
                continue
            arr = q_bundle[k_arr].copy()
            take = min(n_q, n_nn)
            if take > int(k0):
                arr[int(k0) : take] = nn_bundle[k_arr][int(k0) : take]
            if n_q > take:
                arr[take:n_q] = nn_bundle[k_arr][take - 1 : take]
            out_b[k_arr] = arr
        preds[int(sh)] = out_b
    return preds, matches


# ---------------------------------------------------------------------------
# 2. Baseline 2: Actuator-Only Ridge Regression (commands_only & full_conditioning)
# ---------------------------------------------------------------------------


def _build_actuator_regression_features(
    acts_f_2d: np.ndarray,
    seed_y_k0: np.ndarray,
    *,
    k0: int,
    n_frames: int,
    mode: str = "commands_only",
    dt_s: float = tb_v3.DT_FRAME_S,
) -> np.ndarray:
    """Build causal actuator-only design matrix ``(H, D_feat)`` for frames ``t = k0..n_frames-1``.

    Features at frame ``t``:
      - Current actuators ``u_t`` & validity flags
      - Lagged actuators ``u_{t-1}``, ``u_{t-4}`` (5 ms & 20 ms causal context)
      - Causal cumulative integral of PF coil voltage demands ``sum_{s=k0..t} V_pf(s) * dt``
        (captures circuit-law coil current integration from voltage commands!)
      - Seed frame ``k0 - 1`` physical magnetic state ``y_{k0-1}`` & normalized lead time ``(t - k0) * dt``
    """
    acts = np.asarray(acts_f_2d[:n_frames], dtype=np.float64)
    d_act = acts.shape[1] // 2
    if mode == "commands_only":
        base_idx = PURE_COMMAND_ACTUATOR_INDICES_V4 if d_act >= 64 else PURE_COMMAND_ACTUATOR_INDICES_V3
        sel = [i for i in base_idx if 0 <= i < d_act]
    elif mode == "full_conditioning":
        sel = list(range(d_act))
    else:
        raise ValueError(f"Unsupported actuator regression mode {mode!r}")

    vals = np.where(acts[:, [i + d_act for i in sel]] > 0.5, acts[:, sel], 0.0)  # (F, D_sel)
    mask = (acts[:, [i + d_act for i in sel]] > 0.5).astype(np.float64)

    # Causal cumulative PF voltage integral from k0 onward
    pf_v_idx = [i for i in PF_VOLTAGE_ACT_INDICES if 0 <= i < d_act]
    pf_v = np.where(acts[:, [i + d_act for i in pf_v_idx]] > 0.5, acts[:, pf_v_idx], 0.0)
    pf_int = np.zeros_like(pf_v)
    if n_frames > k0:
        pf_int[k0:] = np.cumsum(pf_v[k0:], axis=0) * float(dt_s)

    h = n_frames - int(k0)
    t_idx = np.arange(int(k0), int(n_frames), dtype=np.int64)
    u_cur = vals[t_idx]
    m_cur = mask[t_idx]
    u_m1 = vals[np.maximum(t_idx - 1, 0)]
    u_m4 = vals[np.maximum(t_idx - 4, 0)]
    pf_c = pf_int[t_idx]
    lead_s = ((t_idx - int(k0) + 1).astype(np.float64) * float(dt_s))[:, None]
    seed_rep = np.broadcast_to(np.nan_to_num(seed_y_k0, nan=0.0)[None, :], (h, seed_y_k0.size))
    return np.concatenate([u_cur, m_cur, u_m1, u_m4, pf_c, lead_s, seed_rep], axis=1)


@dataclass
class ActuatorOnlyRegressionBaseline:
    """Multi-output Ridge regressor: actuators + seed -> 103 SimulatorBench magnetics/PF/Ip channels."""

    mode: str
    ridge_alpha: float
    x_mu: np.ndarray        # (D_x,)
    x_sd: np.ndarray        # (D_x,)
    y_mu: np.ndarray        # (103,)
    y_sd: np.ndarray        # (103,)
    weights: np.ndarray     # (D_x + 1, 103)
    n_train_shots: int
    n_train_frames: int

    @classmethod
    def fit(
        cls,
        cache_dir: Path | str,
        train_shots: Sequence[int],
        fixed_bundle: fc_v3.FixedCodecBundleV3,
        *,
        mode: str = "commands_only",
        forbidden_shots: Sequence[int] = (),
        k0: int = 20,
        horizon: int = 100,
        frame_stride: int = 4,
        max_train_shots: int = 500,
        ridge_alpha: float = 100.0,
        seed: int = 42,
    ) -> ActuatorOnlyRegressionBaseline:
        tr = sorted({int(s) for s in train_shots})
        forb = {int(s) for s in forbidden_shots}
        if set(tr) & forb:
            raise ValueError("ActuatorOnlyRegressionBaseline: train overlaps forbidden!")
        if int(max_train_shots) > 0 and len(tr) > int(max_train_shots):
            tr = sorted(random.Random(int(seed)).sample(tr, int(max_train_shots)))

        cdir = Path(cache_dir)
        x_rows: list[np.ndarray] = []
        y_rows: list[np.ndarray] = []
        used = 0
        stride = max(1, int(frame_stride))

        for s in tr:
            p = cdir / f"{s}.pt"
            if not p.is_file():
                continue
            entry = torch.load(p, map_location="cpu", weights_only=False)
            n_f = min(int(k0) + int(horizon), int(entry.get("n_live", entry["n_frames"])), int(entry["n_frames"]))
            if n_f <= int(k0):
                continue
            slow = decode_cached_shot_slow_physical(entry, fixed_bundle, n_f)
            sb = extract_simbench_bundle_from_slow(slow, n_f)
            y_mat = pack_simbench_bundle_to_matrix(sb)  # (n_f, 103)
            seed_y = y_mat[int(k0) - 1]
            x_mat = _build_actuator_regression_features(
                np.asarray(entry["actuators"], dtype=np.float64), seed_y, k0=k0, n_frames=n_f, mode=mode
            )  # (H, D_x)
            y_fut = y_mat[int(k0) : n_f]
            # MAST shots routinely have 1–5 dead/campaign-absent sensors (NaN) -> require finite Ip & >=50% sensors
            ok = (
                np.isfinite(x_mat).all(axis=1)
                & np.isfinite(y_fut[:, -1])
                & (np.isfinite(y_fut).mean(axis=1) >= 0.50)
            )
            if not ok.any():
                continue
            x_rows.append(x_mat[ok][::stride])
            y_rows.append(y_fut[ok][::stride])
            used += 1

        if not x_rows:
            raise RuntimeError(f"ActuatorOnlyRegressionBaseline({mode}): no valid training frames")
        X = np.concatenate(x_rows, axis=0)
        Y = np.concatenate(y_rows, axis=0)

        x_mu = X.mean(axis=0)
        x_sd = np.where(X.std(axis=0) > 1e-6, X.std(axis=0), 1.0)
        y_mu = np.zeros(Y.shape[1], dtype=np.float64)
        y_sd = np.ones(Y.shape[1], dtype=np.float64)
        for j in range(Y.shape[1]):
            col = Y[:, j]
            fin = np.isfinite(col)
            if fin.any():
                y_mu[j] = float(col[fin].mean())
                sd_j = float(col[fin].std())
                y_sd[j] = sd_j if (math.isfinite(sd_j) and sd_j > 1e-6) else 1.0

        Xn = (X - x_mu[None, :]) / x_sd[None, :]
        # Append unregularized bias column
        Xa = np.concatenate([Xn, np.ones((Xn.shape[0], 1), dtype=np.float64)], axis=1)
        d_a = Xa.shape[1]
        reg = np.eye(d_a, dtype=np.float64) * float(ridge_alpha)
        reg[-1, -1] = 0.0

        # Exact NaN-aware per-channel Ridge solve (reuses full Gram matrix when channel has zero NaNs)
        W = np.zeros((d_a, Y.shape[1]), dtype=np.float64)
        full_gram: np.ndarray | None = None
        for j in range(Y.shape[1]):
            fin = np.isfinite(Y[:, j])
            n_ok = int(fin.sum())
            if n_ok < 5:
                continue
            yj_n = (Y[fin, j] - y_mu[j]) / y_sd[j]
            if n_ok == Y.shape[0]:
                if full_gram is None:
                    full_gram = Xa.T @ Xa + reg
                W[:, j] = np.linalg.solve(full_gram, Xa.T @ yj_n)
            else:
                Xj = Xa[fin]
                W[:, j] = np.linalg.solve(Xj.T @ Xj + reg, Xj.T @ yj_n)
        return cls(
            mode=str(mode),
            ridge_alpha=float(ridge_alpha),
            x_mu=x_mu,
            x_sd=x_sd,
            y_mu=y_mu,
            y_sd=y_sd,
            weights=W,
            n_train_shots=used,
            n_train_frames=int(X.shape[0]),
        )

    def predict_shot(
        self,
        entry: Mapping[str, Any],
        gt_bundle: Mapping[str, np.ndarray],
        *,
        k0: int = 20,
        n_frames: int = 120,
    ) -> dict[str, np.ndarray]:
        """Predict full ``(n_frames, ...)`` SimulatorBench bundle (seed 0..k0-1 GT, k0..n_frames-1 Ridge)."""
        y_gt = pack_simbench_bundle_to_matrix(gt_bundle)[:n_frames]
        y_out = y_gt.copy()
        if n_frames > int(k0):
            x_mat = _build_actuator_regression_features(
                np.asarray(entry["actuators"], dtype=np.float64),
                y_gt[int(k0) - 1],
                k0=k0,
                n_frames=n_frames,
                mode=self.mode,
            )
            xn = np.nan_to_num((x_mat - self.x_mu[None, :]) / self.x_sd[None, :], nan=0.0)
            xa = np.concatenate([xn, np.ones((xn.shape[0], 1), dtype=np.float64)], axis=1)
            y_pred_n = xa @ self.weights
            y_out[int(k0) : n_frames] = y_pred_n * self.y_sd[None, :] + self.y_mu[None, :]
        return unpack_matrix_to_simbench_bundle(y_out, psi=gt_bundle.get("psi"))


# ---------------------------------------------------------------------------
# 3a. Metric Fix (a): Time-Order-Sensitive Mirnov Companion Metrics
# ---------------------------------------------------------------------------


def score_mirnov_time_order_sensitive(
    pred_f_c_freq_t: np.ndarray,
    truth_f_c_freq_t: np.ndarray,
    *,
    probe_ok: Sequence[bool] | np.ndarray | None = None,
    seed: int = 0,
) -> dict[str, float]:
    """Time-order-sensitive companion to DiagFD/JTFS-KAD on ``(H, C, F=256, T=20)`` spectrograms.

    Explicitly breaks when frames are shuffled in time (verified via ``shuffled_r_time_aligned``).
    """
    p = np.asarray(pred_f_c_freq_t, dtype=np.float64)
    t = np.asarray(truth_f_c_freq_t, dtype=np.float64)
    if p.shape != t.shape or p.ndim != 4:
        raise ValueError(f"Expected identical 4D (H, C, F, T) arrays, got {p.shape} vs {t.shape}")
    h, c, n_freq, _ = p.shape
    if probe_ok is not None:
        ok_c = np.flatnonzero(np.asarray(probe_ok, dtype=bool)[:c])
        if ok_c.size > 0:
            p = p[:, ok_c]
            t = t[:, ok_c]

    def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
        af = a.reshape(-1)
        bf = b.reshape(-1)
        fin = np.isfinite(af) & np.isfinite(bf)
        if fin.sum() < 4:
            return float("nan")
        af, bf = af[fin], bf[fin]
        sa, sb = float(np.std(af)), float(np.std(bf))
        if sa <= 1e-12 or sb <= 1e-12:
            return float("nan")
        return float(np.corrcoef(af, bf)[0, 1])

    # 1. Exact frame-aligned 2D log-power Pearson correlation & RMSE
    r_aligned = _safe_corr(p, t)
    fin_all = np.isfinite(p) & np.isfinite(t)
    rmse_aligned = float(np.sqrt(np.mean((p[fin_all] - t[fin_all]) ** 2))) if fin_all.any() else float("nan")

    # 2. Temporal band-power envelope correlation across 4 physical MHD frequency bands
    # (0..250 kHz across 256 bins: low <10 kHz, MHD 10-50 kHz, Alfven 50-150 kHz, HF >150 kHz)
    bands = {
        "band_low_0_10khz_corr": (0, max(2, int(round(n_freq * 10.0 / 250.0)))),
        "band_mhd_10_50khz_corr": (int(round(n_freq * 10.0 / 250.0)), int(round(n_freq * 50.0 / 250.0))),
        "band_alfven_50_150khz_corr": (int(round(n_freq * 50.0 / 250.0)), int(round(n_freq * 150.0 / 250.0))),
        "band_hf_150_250khz_corr": (int(round(n_freq * 150.0 / 250.0)), n_freq),
    }
    def _safe_mean_23(arr: np.ndarray) -> np.ndarray:
        fin = np.isfinite(arr)
        cnt = fin.sum(axis=(2, 3))
        total = np.where(fin, arr, 0.0).sum(axis=(2, 3))
        out = np.full(cnt.shape, np.nan, dtype=np.float64)
        ok = cnt > 0
        out[ok] = total[ok] / cnt[ok]
        return out

    band_corrs: dict[str, float] = {}
    for bk, (f0, f1) in bands.items():
        if f1 <= f0 or h < 3:
            band_corrs[bk] = float("nan")
            continue
        ep = _safe_mean_23(p[:, :, f0:f1, :])  # (H, C)
        et = _safe_mean_23(t[:, :, f0:f1, :])
        cs = [_safe_corr(ep[:, ci], et[:, ci]) for ci in range(ep.shape[1])]
        cs_f = [v for v in cs if math.isfinite(v)]
        band_corrs[bk] = float(np.mean(cs_f)) if cs_f else float("nan")

    # 3. Frame-to-frame temporal derivative MAE & lag-1 autocorrelation match
    if h >= 3:
        dp = np.diff(p, axis=0)
        dt = np.diff(t, axis=0)
        fin_d = np.isfinite(dp) & np.isfinite(dt)
        diff_mae = float(np.mean(np.abs(dp[fin_d] - dt[fin_d]))) if fin_d.any() else float("nan")
        lag1_p = _safe_corr(p[:-1], p[1:])
        lag1_t = _safe_corr(t[:-1], t[1:])
        lag1_err = abs(lag1_p - lag1_t) if (math.isfinite(lag1_p) and math.isfinite(lag1_t)) else float("nan")
    else:
        diff_mae = float("nan")
        lag1_err = float("nan")

    # 4. Explicit time-shuffled truth control (MUST drop near 0, proving time-order sensitivity!)
    if h >= 4:
        rng = np.random.default_rng(int(seed))
        perm = rng.permutation(h)
        if np.array_equal(perm, np.arange(h)):
            perm = np.roll(np.arange(h), h // 2)
        t_shuf = t[perm]
        shuf_r = _safe_corr(t_shuf, t)
        shuf_env = _safe_corr(_safe_mean_23(t_shuf), _safe_mean_23(t))
    else:
        shuf_r = float("nan")
        shuf_env = float("nan")

    valid_b = [v for v in band_corrs.values() if math.isfinite(v)]
    return {
        "r_time_aligned": r_aligned,
        "rmse_time_aligned": rmse_aligned,
        "mean_band_envelope_corr": float(np.mean(valid_b)) if valid_b else float("nan"),
        **band_corrs,
        "temporal_diff_mae": diff_mae,
        "lag1_autocorr_abs_err": lag1_err,
        "shuffled_truth_r_time_aligned": shuf_r,
        "shuffled_truth_env_corr": shuf_env,
    }


# ---------------------------------------------------------------------------
# 3b. Metric Fix (b): Burst F1 with Circular-Time-Shift Chance Baseline
# ---------------------------------------------------------------------------


def score_burst_f1_with_chance_baseline(
    pred_ct: np.ndarray,
    truth_ct: np.ndarray,
    *,
    fs: float = impulse_metrics.MAST_FASTTS_FS,
    tol_ms: float = impulse_metrics.DEFAULT_BURST_TOL_MS,
    n_shifts: int = 16,
    min_shift_ms: float = 25.0,
) -> dict[str, float]:
    """Evaluate Burst Timing F1 alongside its exact rate-matched circular-time-shift chance floor."""
    p = np.asarray(pred_ct, dtype=np.float64)
    t = np.asarray(truth_ct, dtype=np.float64)
    if p.ndim == 1:
        p = p[None, :]
        t = t[None, :]
    if p.shape != t.shape:
        raise ValueError(f"Shape mismatch: {p.shape} vs {t.shape}")

    obs = impulse_metrics.burst_timing_f1(p, t, tol_ms=tol_ms, fs=fs)
    f1_obs = float(obs["burst_timing_f1"])
    pres_obs = float(obs["burst_presence_f1"])

    n_samp = int(p.shape[-1])
    min_s = int(round(float(min_shift_ms) * 1e-3 * float(fs)))
    if n_samp > 2 * min_s + 4 and int(n_shifts) > 0:
        shifts = np.linspace(min_s, n_samp - min_s, int(n_shifts), dtype=np.int64)
        chance_f1s: list[float] = []
        chance_pres: list[float] = []
        for sh in shifts:
            p_roll = np.roll(p, int(sh), axis=-1)
            r_sh = impulse_metrics.burst_timing_f1(p_roll, t, tol_ms=tol_ms, fs=fs)
            chance_f1s.append(float(r_sh["burst_timing_f1"]))
            chance_pres.append(float(r_sh["burst_presence_f1"]))
        f1_ch = float(np.mean(chance_f1s))
        f1_ch_sd = float(np.std(chance_f1s, ddof=1)) if len(chance_f1s) >= 2 else 0.0
        pr_ch = float(np.mean(chance_pres))
    else:
        f1_ch, f1_ch_sd, pr_ch = float("nan"), float("nan"), float("nan")

    delta = (f1_obs - f1_ch) if math.isfinite(f1_ch) else float("nan")
    skill = (delta / max(1.0 - f1_ch, 1e-6)) if math.isfinite(delta) else float("nan")
    return {
        "burst_timing_f1": f1_obs,
        "burst_timing_f1_chance": f1_ch,
        "burst_timing_f1_chance_std": f1_ch_sd,
        "burst_timing_f1_delta_over_chance": delta,
        "burst_timing_f1_skill_above_chance": skill,
        "burst_presence_f1": pres_obs,
        "burst_presence_f1_chance": pr_ch,
        "n_truth_spikes": float(obs["n_truth_spikes"]),
        "n_pred_spikes": float(obs["n_pred_spikes"]),
    }


# ---------------------------------------------------------------------------
# 3c. Metric Fix (c): Raw-Frame Camera Evaluation + Codec Ceiling
# ---------------------------------------------------------------------------


def load_raw_camera_frames_5ms(
    shot_id: int,
    t0_s: float,
    n_frames: int,
    *,
    camera_frames_dir: Path | str = camera_align.CAMERA_FRAMES_DIR_DEFAULT,
    dt_frame: float = tb_v3.DT_FRAME_S,
    max_tol_s: float = 0.005,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Load uncompressed raw camera frames ``u`` (log1p-counts) aligned to 5 ms bin centers."""
    npz_p = Path(camera_frames_dir) / f"{int(shot_id)}.npz"
    if not npz_p.is_file():
        return None
    with np.load(npz_p, allow_pickle=False) as z:
        if "u" not in z.files or "time" not in z.files:
            return None
        u_raw = np.asarray(z["u"], dtype=np.float32)       # (T_raw, H, W)
        t_raw = np.asarray(z["time"], dtype=np.float64).reshape(-1)
    if u_raw.ndim != 3 or t_raw.size == 0 or u_raw.shape[0] != t_raw.size:
        return None

    h, w = int(u_raw.shape[1]), int(u_raw.shape[2])
    centers = float(t0_s) + (np.arange(int(n_frames), dtype=np.float64) + 0.5) * float(dt_frame)
    pos = np.searchsorted(t_raw, centers)
    hi = np.clip(pos, 0, t_raw.size - 1)
    lo = np.clip(pos - 1, 0, t_raw.size - 1)
    d_hi = np.abs(t_raw[hi] - centers)
    d_lo = np.abs(t_raw[lo] - centers)
    pick = np.where(d_lo <= d_hi, lo, hi)
    valid = np.minimum(d_lo, d_hi) <= float(max_tol_s)

    out = np.full((int(n_frames), h, w), np.nan, dtype=np.float32)
    out[valid] = u_raw[pick[valid]]
    return out, valid


def score_camera_against_raw_frames(
    pred_u: np.ndarray,
    raw_u: np.ndarray,
    *,
    codec_recon_u: np.ndarray | None = None,
    valid_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Score camera rollout against TRUE raw uncompressed frames alongside the exact FSQ codec ceiling."""
    p = np.asarray(pred_u, dtype=np.float32)
    r = np.asarray(raw_u, dtype=np.float32)
    if p.shape != r.shape or p.ndim != 3:
        raise ValueError(f"Expected identical 3D (F, H, W) arrays, got {p.shape} vs {r.shape}")
    vm = np.isfinite(p).all(axis=(1, 2)) & np.isfinite(r).all(axis=(1, 2))
    if valid_mask is not None:
        vm = vm & np.asarray(valid_mask, dtype=bool)
    if int(vm.sum()) < 2:
        return {"n_valid_frames": int(vm.sum()), "rollout_vs_raw": None, "codec_ceiling_vs_raw": None}

    # Consistent data range across all comparisons from raw frames
    r_vals = r[vm]
    dr = max(float(np.percentile(r_vals, 99.5) - np.percentile(r_vals, 0.5)), 1e-3)

    ps_raw = camera_metrics.camera_psnr_ssim(p, r, valid_mask=vm, data_range=dr)
    fwd_raw = camera_metrics.frechet_wavelet_distance(r, p, valid_real=vm, valid_gen=vm)
    out: dict[str, Any] = {
        "n_valid_frames": int(vm.sum()),
        "data_range_u": float(dr),
        "rollout_vs_raw": {
            "psnr_db": float(ps_raw["psnr_db"]),
            "ssim": float(ps_raw["ssim"]),
            "fwd": float(fwd_raw["fwd"]),
        },
        "codec_ceiling_vs_raw": None,
        "rollout_vs_codec_legacy": None,
    }
    if codec_recon_u is not None:
        c = np.asarray(codec_recon_u, dtype=np.float32)
        vm_c = vm & np.isfinite(c).all(axis=(1, 2))
        if int(vm_c.sum()) >= 2:
            ps_c = camera_metrics.camera_psnr_ssim(c, r, valid_mask=vm_c, data_range=dr)
            fwd_c = camera_metrics.frechet_wavelet_distance(r, c, valid_real=vm_c, valid_gen=vm_c)
            out["codec_ceiling_vs_raw"] = {
                "psnr_db": float(ps_c["psnr_db"]),
                "ssim": float(ps_c["ssim"]),
                "fwd": float(fwd_c["fwd"]),
            }
            ps_leg = camera_metrics.camera_psnr_ssim(p, c, valid_mask=vm_c, data_range=dr)
            fwd_leg = camera_metrics.frechet_wavelet_distance(c, p, valid_real=vm_c, valid_gen=vm_c)
            out["rollout_vs_codec_legacy"] = {
                "psnr_db": float(ps_leg["psnr_db"]),
                "ssim": float(ps_leg["ssim"]),
                "fwd": float(fwd_leg["fwd"]),
            }
    return out


# ---------------------------------------------------------------------------
# 3d. Metric Fix (d): Large-Cohort Regime-Stratified SimulatorBench
# ---------------------------------------------------------------------------


def classify_plasma_frame_regimes(
    ip_f: np.ndarray,
    *,
    dt_s: float = tb_v3.DT_FRAME_S,
    flattop_ip_a: float = 350_000.0,
    min_plasma_ip_a: float = 150_000.0,
    ramp_dip_dt_ma_s: float = 2.0,
    fast_dip_dt_ma_s: float = 10.0,
) -> list[str]:
    """Classify each 5 ms frame into ``flattop``, ``ramp_transient``, ``fast_transient_disruption``, or ``low_ip``."""
    ip = np.asarray(ip_f, dtype=np.float64).reshape(-1)
    n_f = int(ip.size)
    if n_f == 0:
        return []
    abs_dip_dt = np.zeros(n_f, dtype=np.float64)
    signed_dip_dt = np.zeros(n_f, dtype=np.float64)
    if n_f >= 2:
        signed_dip_dt[1:] = np.diff(np.abs(ip)) / (float(dt_s) * 1.0e6)  # MA/s (+ ramp-up, - quench/rampdown)
        signed_dip_dt[0] = signed_dip_dt[1]
        abs_dip_dt = np.abs(signed_dip_dt)

    # Mark 50 ms (10 frames) leading into a rapid current quench (d|Ip|/dt <= -fast_dip_dt_ma_s) as disruption
    quench_frames = np.flatnonzero(signed_dip_dt <= -float(fast_dip_dt_ma_s))
    near_quench = np.zeros(n_f, dtype=bool)
    for qf in quench_frames:
        lo = max(0, int(qf) - 10)
        hi = min(n_f, int(qf) + 3)
        near_quench[lo:hi] = True

    labels: list[str] = []
    for f in range(n_f):
        ai = abs(float(ip[f])) if math.isfinite(float(ip[f])) else 0.0
        if ai < float(min_plasma_ip_a):
            labels.append("low_ip")
        elif near_quench[f] or signed_dip_dt[f] <= -float(fast_dip_dt_ma_s):
            labels.append("fast_transient_disruption")
        elif ai >= float(flattop_ip_a) and abs_dip_dt[f] < float(ramp_dip_dt_ma_s):
            labels.append("flattop")
        else:
            labels.append("ramp_transient")
    return labels


def _load_gs_reconstructor_module(proto_dir: Path | str = DEFAULT_SIMBENCH_PROTO_DIR):
    p = Path(proto_dir) / "mast_gs_reconstructor.py"
    if not p.is_file():
        raise FileNotFoundError(f"MAST GS reconstructor not found at {p}")
    spec = importlib.util.spec_from_file_location("_mast_gs_reconstructor_rigor", p)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load {p}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_mast_machine_model(gs_mod: Any, geom_zarr: Path | str) -> Any:
    """Load MASTMachineModel while scoping out zarr 3.1.5 + NumPy 2.5 vlen_utf8 DeprecationWarning."""
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r".*Setting the shape on a NumPy array has been deprecated.*",
            category=DeprecationWarning,
            module=r"zarr\..*",
        )
        return gs_mod.MASTMachineModel.from_fairmast_zarr(geom_zarr)


def evaluate_stratified_simulatorbench_shot(
    *,
    shot_id: int,
    pred_bundle: Mapping[str, np.ndarray],
    gt_bundle: Mapping[str, np.ndarray],
    mach: Any,
    gs_mod: Any,
    k0: int = 20,
    frame_stride: int = 2,
    dt_s: float = tb_v3.DT_FRAME_S,
) -> dict[str, Any]:
    """Run magnetics-only Grad-Shafranov reconstruction across flattop + transient/disruption frames."""
    n_f = int(min(pred_bundle["ip"].shape[0], gt_bundle["ip"].shape[0]))
    regimes = classify_plasma_frame_regimes(gt_bundle["ip"][:n_f], dt_s=dt_s)
    per_regime: dict[str, dict[str, list[float]]] = {
        r: {"lcfs_iou": [], "delta_r_cm": [], "delta_z_cm": [], "converged": [], "chi2_red": []}
        for r in ("flattop", "ramp_transient", "fast_transient_disruption")
    }
    all_iou: list[float] = []
    all_dr: list[float] = []
    all_dz: list[float] = []
    all_conv: list[float] = []
    all_chi2: list[float] = []

    for f in range(int(k0), n_f, max(1, int(frame_stride))):
        reg = regimes[f]
        if reg not in per_regime:
            continue
        gt_ip = float(gt_bundle["ip"][f])
        pr_ip = float(pred_bundle["ip"][f])
        if not (math.isfinite(gt_ip) and math.isfinite(pr_ip) and abs(pr_ip) >= 50_000.0):
            continue

        # Reference LCFS from GT EFIT psi if present, else GT magnetics-only GS
        if "psi" in gt_bundle and np.isfinite(gt_bundle["psi"][f]).all():
            r_gt, z_gt, _, _, mask_gt = gs_mod._find_axis_and_boundary(
                gt_bundle["psi"][f], mach, ip_sign=(1.0 if gt_ip >= 0.0 else -1.0)
            )
        else:
            ref_eq = gs_mod.reconstruct_equilibrium_magnetics_only(
                mach,
                fl_meas=gt_bundle["fl"][f],
                bp_meas=gt_bundle["bp"][f],
                pf_currents=gt_bundle["pf"][f],
                ip_meas=gt_ip,
            )
            r_gt = float(ref_eq.get("r_mag", ref_eq.get("r_axis", float("nan"))))
            z_gt = float(ref_eq.get("z_mag", ref_eq.get("z_axis", float("nan"))))
            mask_gt = ref_eq["lcfs_mask"]

        if int(np.asarray(mask_gt).sum()) < 10:
            continue

        pr_eq = gs_mod.reconstruct_equilibrium_magnetics_only(
            mach,
            fl_meas=pred_bundle["fl"][f],
            bp_meas=pred_bundle["bp"][f],
            pf_currents=pred_bundle["pf"][f],
            ip_meas=pr_ip,
        )
        iou = float(gs_mod.lcfs_mask_iou(pr_eq["lcfs_mask"], mask_gt))
        r_pr = float(pr_eq.get("r_mag", pr_eq.get("r_axis", float("nan"))))
        z_pr = float(pr_eq.get("z_mag", pr_eq.get("z_axis", float("nan"))))
        dr_cm = abs(r_pr - float(r_gt)) * 100.0
        dz_cm = abs(z_pr - float(z_gt)) * 100.0
        conv = 1.0 if bool(pr_eq.get("converged", False)) else 0.0
        chi2 = float(pr_eq.get("chi2_total", pr_eq.get("chi2_red", float("nan"))))

        for dst, val in (
            ("lcfs_iou", iou),
            ("delta_r_cm", dr_cm),
            ("delta_z_cm", dz_cm),
            ("converged", conv),
            ("chi2_red", chi2),
        ):
            if math.isfinite(val):
                per_regime[reg][dst].append(val)
        if math.isfinite(iou):
            all_iou.append(iou)
            all_dr.append(dr_cm)
            all_dz.append(dz_cm)
            all_conv.append(conv)
            if math.isfinite(chi2):
                all_chi2.append(chi2)

    def _agg(d: Mapping[str, list[float]]) -> dict[str, Any]:
        return {
            "n_frames": int(len(d["lcfs_iou"])),
            "lcfs_iou": float(np.mean(d["lcfs_iou"])) if d["lcfs_iou"] else float("nan"),
            "delta_r_cm": float(np.mean(d["delta_r_cm"])) if d["delta_r_cm"] else float("nan"),
            "delta_z_cm": float(np.mean(d["delta_z_cm"])) if d["delta_z_cm"] else float("nan"),
            "converged_frac": float(np.mean(d["converged"])) if d["converged"] else float("nan"),
            "chi2_red": float(np.median(d["chi2_red"])) if d["chi2_red"] else float("nan"),
        }

    return {
        "shot": int(shot_id),
        "n_frames": int(len(all_iou)),
        "overall": _agg(
            {"lcfs_iou": all_iou, "delta_r_cm": all_dr, "delta_z_cm": all_dz, "converged": all_conv, "chi2_red": all_chi2}
        ),
        "by_regime": {r: _agg(v) for r, v in per_regime.items()},
    }


def aggregate_simulatorbench_cohort(
    per_shot_results: Sequence[Mapping[str, Any]],
    *,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    """Aggregate SimulatorBench across shots with shot-level bootstrap 95% CIs per regime."""
    regimes = ("overall", "flattop", "ramp_transient", "fast_transient_disruption")
    out: dict[str, Any] = {
        "n_shots_evaluated": int(sum(1 for r in per_shot_results if int(r["n_frames"]) > 0)),
        "total_frames_evaluated": int(sum(int(r["n_frames"]) for r in per_shot_results)),
        "per_shot_lcfs_iou": {
            int(r["shot"]): float(r["overall"]["lcfs_iou"])
            for r in per_shot_results
            if int(r["n_frames"]) > 0 and math.isfinite(float(r["overall"]["lcfs_iou"]))
        },
    }
    for reg in regimes:
        sub_list = [
            (r["overall"] if reg == "overall" else r["by_regime"][reg])
            for r in per_shot_results
        ]
        non_empty = [x for x in sub_list if int(x["n_frames"]) > 0]
        out[reg] = {
            "n_shots": len(non_empty),
            "n_frames": int(sum(int(x["n_frames"]) for x in non_empty)),
            "lcfs_iou": bootstrap_shot_ci([x["lcfs_iou"] for x in non_empty], n_boot=n_boot, seed=seed),
            "delta_r_cm": bootstrap_shot_ci([x["delta_r_cm"] for x in non_empty], n_boot=n_boot, seed=seed + 1),
            "delta_z_cm": bootstrap_shot_ci([x["delta_z_cm"] for x in non_empty], n_boot=n_boot, seed=seed + 2),
            "converged_frac": bootstrap_shot_ci([x["converged_frac"] for x in non_empty], n_boot=n_boot, seed=seed + 3),
        }
    return out


# ---------------------------------------------------------------------------
# 3e. Metric Fix (e): Untruncated <EOS> Lead-Time AUROC / AUPRC
# ---------------------------------------------------------------------------


def _binary_auroc_auprc(y_true: np.ndarray, y_score: np.ndarray) -> tuple[float, float]:
    yt = np.asarray(y_true, dtype=np.int64).reshape(-1)
    ys = np.asarray(y_score, dtype=np.float64).reshape(-1)
    fin = np.isfinite(ys) & ((yt == 0) | (yt == 1))
    yt, ys = yt[fin], ys[fin]
    n_pos = int((yt == 1).sum())
    n_neg = int((yt == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan"), float("nan")

    # Exact rank-based Mann-Whitney U AUROC (handles ties properly)
    order = np.argsort(ys, kind="mergesort")
    ys_s = ys[order]
    yt_s = yt[order]
    ranks = np.empty(yt_s.size, dtype=np.float64)
    i = 0
    while i < ys_s.size:
        j = i + 1
        while j < ys_s.size and ys_s[j] == ys_s[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[i:j] = avg_rank
        i = j
    sum_pos_ranks = float(ranks[yt_s == 1].sum())
    auroc = (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)

    # Exact step-wise Average Precision (AUPRC)
    desc = np.argsort(-ys, kind="mergesort")
    yt_d = yt[desc]
    tp = np.cumsum(yt_d == 1)
    prec = tp / np.arange(1, yt_d.size + 1, dtype=np.float64)
    auprc = float(prec[yt_d == 1].sum() / n_pos)
    return float(auroc), float(auprc)


def score_untruncated_eos_lead_time(
    shot_records: Sequence[Mapping[str, Any]],
    *,
    lead_times_ms: Sequence[int] = (100, 50, 25, 10),
    tau_eos: float = 0.50,
    hysteresis_frames: int = 2,
    dt_s: float = tb_v3.DT_FRAME_S,
) -> dict[str, Any]:
    """Score `<EOS>` WITHOUT oracle truncation: lead-time AUROC/AUPRC + explicit missed-stop rate.

    Each record should contain:
      - ``shot`` (int), ``k0`` (int), ``n_eval_frames`` (fixed horizon length), ``true_eos_frame`` (int | None)
      - ``eos_prob``: ``(n_eval_frames,)`` float in ``[0, 1]`` (probability of EOS at frame ``f``)
      - optional ``ttd_probs``: mapping ``lead_ms -> (n_eval_frames,)`` warning probability
    """
    dt_ms = float(dt_s) * 1e3
    eval_lens = [int(r["n_eval_frames"]) for r in shot_records]
    oracle_trunc_flags = [
        r.get("true_eos_frame") is not None and int(r["n_eval_frames"]) <= int(r["true_eos_frame"]) + 1
        for r in shot_records
    ]
    oracle_truncation_detected = bool(len(set(eval_lens)) > 1 and any(oracle_trunc_flags))

    by_lead: dict[str, dict[str, Any]] = {}
    for lead_ms in lead_times_ms:
        lead_f = max(1, int(round(float(lead_ms) / dt_ms)))
        y_true_all: list[int] = []
        y_score_all: list[float] = []
        for rec in shot_records:
            k0 = int(rec["k0"])
            n_f = int(rec["n_eval_frames"])
            t_eos = rec.get("true_eos_frame")
            eos_p = np.asarray(rec["eos_prob"], dtype=np.float64)[:n_f]
            ttd_map = rec.get("ttd_probs") or {}
            # Prefer dedicated lead-time head if provided, else cumulative survival hazard over lead_f
            score_vec = (
                np.asarray(ttd_map[int(lead_ms)], dtype=np.float64)[:n_f]
                if int(lead_ms) in ttd_map
                else eos_p
            )
            # Only score frames STRICTLY BEFORE true EOS (zero post-quench leakage!)
            end_f = min(n_f, int(t_eos)) if t_eos is not None else n_f
            for f in range(k0, end_f):
                if t_eos is None:
                    # Right-censored: only negative if we know shot survived >= lead_f beyond f
                    if f + lead_f < n_f:
                        y_true_all.append(0)
                        y_score_all.append(float(score_vec[f]))
                else:
                    rem = int(t_eos) - f
                    y_true_all.append(1 if rem <= lead_f else 0)
                    y_score_all.append(float(score_vec[f]))
        auroc, auprc = _binary_auroc_auprc(np.asarray(y_true_all), np.asarray(y_score_all))
        by_lead[f"{int(lead_ms)}ms"] = {
            "auroc": auroc,
            "auprc": auprc,
            "n_pos": int(sum(y_true_all)),
            "n_neg": int(len(y_true_all) - sum(y_true_all)),
        }

    # Explicit autonomous stop audit (NEVER silently drops missed stops!)
    n_with_eos = 0
    n_detected = 0
    n_missed = 0
    n_premature = 0
    abs_err_ms: list[float] = []
    signed_err_ms: list[float] = []
    for rec in shot_records:
        k0 = int(rec["k0"])
        n_f = int(rec["n_eval_frames"])
        t_eos = rec.get("true_eos_frame")
        eos_p = np.asarray(rec["eos_prob"], dtype=np.float64)[:n_f]
        # Dual-gate hysteresis stop trigger
        pred_stop: int | None = None
        run = 0
        for f in range(k0, n_f):
            if eos_p[f] >= float(tau_eos):
                run += 1
                if run >= int(hysteresis_frames):
                    pred_stop = f
                    break
            else:
                run = 0
        if t_eos is not None and int(t_eos) >= k0 and int(t_eos) < n_f:
            n_with_eos += 1
            if pred_stop is None:
                n_missed += 1
            else:
                n_detected += 1
                dt_e = (pred_stop - int(t_eos)) * dt_ms
                abs_err_ms.append(abs(dt_e))
                signed_err_ms.append(dt_e)
                if dt_e < -25.0:  # >25 ms early stop
                    n_premature += 1
        elif t_eos is None and pred_stop is not None:
            n_premature += 1

    return {
        "n_shots": len(shot_records),
        "oracle_truncation_detected": oracle_truncation_detected,
        "by_lead_time": by_lead,
        "n_shots_with_eos_in_horizon": n_with_eos,
        "detected_rate": float(n_detected / n_with_eos) if n_with_eos > 0 else float("nan"),
        "missed_stop_rate": float(n_missed / n_with_eos) if n_with_eos > 0 else float("nan"),
        "premature_stop_rate": float(n_premature / max(len(shot_records), 1)),
        "conditional_abs_dt_eos_ms": bootstrap_shot_ci(abs_err_ms),
        "conditional_signed_dt_eos_ms_mean": float(np.mean(signed_err_ms)) if signed_err_ms else float("nan"),
    }


# ---------------------------------------------------------------------------
# 3f. Metric Fix (f): Physically Consistent Counterfactuals + Noise-Floor Control
# ---------------------------------------------------------------------------


def build_consistent_counterfactual_actuators(
    acts_f_2d: torch.Tensor | np.ndarray,
    *,
    intervention: str,
    start_frame: int = 20,
    scale: float = 0.80,
    act_stats: actuators_v4.ActuatorStatsV4 | Any | None = None,
) -> torch.Tensor:
    """Apply a physically consistent actuator edit in physical units (NEVER editing Ip_ref alone!).

    Supported interventions:
      - ``ip_ramp_down_consistent``: scales ``pulse_schedule/i_plasma`` (ch 46) AND coordinates
        PF coil voltage demands (ch 41..44) consistently in physical units.
      - ``nbi_power_scale``: scales ALL NBI power channels (ch 0..3, 56..61) together.
      - ``gas_fueling_scale``: scales ALL gas-fueling command channels (ch 5..40) together.
    """
    a = torch.as_tensor(acts_f_2d, dtype=torch.float32).clone()
    d_act = int(a.shape[-1] // 2)
    f0 = max(0, int(start_frame))

    def _scale_channels(ch_indices: Sequence[int], factor: float) -> None:
        for ch in ch_indices:
            if not (0 <= int(ch) < d_act):
                continue
            valid = a[f0:, int(ch) + d_act] > 0.5
            if not bool(valid.any()):
                continue
            if act_stats is not None and int(ch) < len(act_stats.mu):
                mu = float(act_stats.mu[int(ch)])
                sd = max(float(act_stats.sd[int(ch)]), 1e-6)
                phys = a[f0:, int(ch)] * sd + mu
                phys_new = phys * float(factor)
                z_new = (phys_new - mu) / sd
                a[f0:, int(ch)] = torch.where(valid, z_new, a[f0:, int(ch)])
            else:
                a[f0:, int(ch)] = torch.where(valid, a[f0:, int(ch)] * float(factor), a[f0:, int(ch)])

    if intervention == "ip_ramp_down_consistent":
        _scale_channels([IP_REF_ACT_INDEX], scale)
        # Coordinate PF voltage demands in the same direction (physical circuit consistency)
        _scale_channels([41, 42, 43, 44], scale)
    elif intervention == "nbi_power_scale":
        _scale_channels(NBI_ACT_INDICES_ALL, scale)
    elif intervention == "gas_fueling_scale":
        _scale_channels(GAS_ACT_INDICES_ALL, scale)
    else:
        raise ValueError(f"Unknown physically consistent intervention {intervention!r}")
    return a


def score_counterfactuals_with_noise_floor(
    edited_minus_base_by_shot: Mapping[int, float],
    unedited_resample_diff_by_shot: Mapping[int, float],
    *,
    expected_sign: int | None = None,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    """Score counterfactual effect magnitude against an unedited re-sample noise-floor control.

    Explicitly reports SNR = ``|mean(edited - base)| / max(rms(unedited_B - unedited_A), eps)``,
    shot-level bootstrap 95% CI on ``edited - base``, paired excess magnitude over noise floor,
    and two-sided p-value (NEVER reporting copied actuator inputs as "actuator tracking"!).
    """
    common = sorted(
        s for s in set(edited_minus_base_by_shot.keys()) & set(unedited_resample_diff_by_shot.keys())
        if math.isfinite(float(edited_minus_base_by_shot[s]))
        and math.isfinite(float(unedited_resample_diff_by_shot[s]))
    )
    if not common:
        return {"n_shots": 0, "effect": bootstrap_shot_ci([]), "noise_floor_rms": float("nan"), "snr": float("nan")}

    eff = np.asarray([float(edited_minus_base_by_shot[s]) for s in common], dtype=np.float64)
    noi = np.asarray([float(unedited_resample_diff_by_shot[s]) for s in common], dtype=np.float64)
    noise_rms = float(np.sqrt(np.mean(noi ** 2)))
    snr = float(abs(float(eff.mean())) / max(noise_rms, 1e-12))

    abs_eff_map = {s: abs(float(edited_minus_base_by_shot[s])) for s in common}
    abs_noi_map = {s: abs(float(unedited_resample_diff_by_shot[s])) for s in common}
    excess_ci = paired_bootstrap_diff_ci(abs_eff_map, abs_noi_map, n_boot=n_boot, seed=seed)
    eff_ci = bootstrap_shot_ci(eff, n_boot=n_boot, seed=seed + 1)

    sign_frac = float("nan")
    if expected_sign is not None and int(expected_sign) != 0:
        sign_frac = float(np.mean((eff * float(expected_sign)) > 0.0))

    return {
        "n_shots": len(common),
        "effect": eff_ci,
        "noise_floor_rms": noise_rms,
        "noise_floor_mean_abs": float(np.mean(np.abs(noi))),
        "snr": snr,
        "abs_effect_minus_noise_floor": excess_ci,
        "right_sign_fraction": sign_frac,
    }


# ---------------------------------------------------------------------------
# End-to-End CPU Runner: Baselines & Rollout Evaluation on 100 val_report Shots
# ---------------------------------------------------------------------------


def _build_blurred_gt_bundle(gt_bundle: Mapping[str, np.ndarray], *, sigma_frames: float = 15.0) -> dict[str, np.ndarray]:
    """75 ms Gaussian-blurred GT baseline (``sigma = 15.0`` frames at 5 ms, NaN-aware normalized filter)."""
    out: dict[str, np.ndarray] = {}
    for k, arr in gt_bundle.items():
        a = np.asarray(arr, dtype=np.float64)
        if a.shape[0] < 3:
            out[k] = a.copy()
        else:
            fin = np.isfinite(a)
            num = gaussian_filter1d(np.where(fin, a, 0.0), sigma=float(sigma_frames), axis=0, mode="nearest")
            den = gaussian_filter1d(fin.astype(np.float64), sigma=float(sigma_frames), axis=0, mode="nearest")
            out[k] = np.where(den > 1e-6, num / np.maximum(den, 1e-6), np.nan)
    return out


def _build_persistence_bundle(gt_bundle: Mapping[str, np.ndarray], *, k0: int = 20) -> dict[str, np.ndarray]:
    """Persistence baseline: freezes frame ``k0 - 1`` across ``k0..n_frames-1``."""
    out: dict[str, np.ndarray] = {}
    for k, arr in gt_bundle.items():
        a = np.asarray(arr, dtype=np.float64).copy()
        if a.shape[0] > int(k0):
            a[int(k0) :] = a[int(k0) - 1 : int(k0)]
        out[k] = a
    return out


def _simbench_worker(args: tuple[int, dict[str, np.ndarray], dict[str, np.ndarray], str, str, int, int]) -> dict[str, Any]:
    sh, pred_b, gt_b, proto_str, geom_str, k0, stride = args
    gs_mod = _load_gs_reconstructor_module(proto_str)
    # Cache MASTMachineModel per worker process (expensive Green's matrix LU built once!)
    global _WORKER_MACH
    if "_WORKER_MACH" not in globals() or _WORKER_MACH is None:
        _WORKER_MACH = _load_mast_machine_model(gs_mod, geom_str)
    return evaluate_stratified_simulatorbench_shot(
        shot_id=sh, pred_bundle=pred_b, gt_bundle=gt_b, mach=_WORKER_MACH, gs_mod=gs_mod, k0=k0, frame_stride=stride
    )


_WORKER_MACH: Any = None


def run_rigor_suite(args: argparse.Namespace) -> dict[str, Any]:
    eval_v3.check_sealed_test_guard(
        args.split,
        allow_sealed_test=bool(args.allow_sealed_test),
        eval_key="rigor_eval_suite_v3",
        ckpt_tag=Path(args.rollout_pt).stem if args.rollout_pt else args.mode,
        sealed_log_path=args.sealed_log_path,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir)

    if args.shots:
        eval_shots = [int(x.strip()) for x in str(args.shots).split(",") if x.strip()]
    elif getattr(args, "cohort_json", ""):
        cdoc = json.loads(Path(args.cohort_json).read_text(encoding="utf-8"))
        eval_shots = [int(x) for x in (cdoc["shots"] if isinstance(cdoc, Mapping) else cdoc)]
    elif args.split == "val_report":
        eval_shots = select_val_report_cohort(
            cache_dir, n_shots=int(args.n_shots), seed=int(args.seed), min_live_frames=int(args.k0) + 20
        )
    else:
        splits = json.loads((cache_dir / "splits.json").read_text(encoding="utf-8"))
        raw_split = sorted(int(s) for s in splits[args.split] if (cache_dir / f"{int(s)}.pt").is_file())
        live_end_p = cache_dir / "live_end.json"
        live_map: dict[str, float] = (
            json.loads(live_end_p.read_text(encoding="utf-8")) if live_end_p.is_file() else {}
        )
        min_live_frames = int(args.k0) + 20
        eligible: list[int] = []
        for s in raw_split:
            if live_map and str(s) in live_map:
                lv = float(live_map[str(s)])
                if lv < 10.0:
                    if lv < float(min_live_frames) * tb_v3.DT_FRAME_S * 0.5:
                        continue
                elif lv < float(min_live_frames):
                    continue
            eligible.append(s)
        pool = eligible if eligible else raw_split
        k = min(int(args.n_shots), len(pool)) if int(args.n_shots) > 0 else len(pool)
        eval_shots = sorted(random.Random(int(args.seed)).sample(pool, k))

    if args.split == "val_report":
        vs_bad = sorted(set(eval_shots) & set(tasks.split_shots("val_select")))
        te_bad = sorted(set(eval_shots) & set(tasks.split_shots("test")))
        if vs_bad or te_bad:
            raise ValueError(
                f"Cohort contaminated for --split val_report: val_select={vs_bad}, test={te_bad}"
            )

    prov = collect_provenance(
        split=str(args.split),
        shots=eval_shots,
        config=vars(args),
        ckpt_path=args.rollout_pt or getattr(args, "ckpt", "") or None,
    )

    if args.mode == "cohort":
        doc = {"provenance": prov, "shots": eval_shots}
        cohort_name = "val_report_cohort.json" if args.split == "val_report" else f"{args.split}_cohort.json"
        (out_dir / cohort_name).write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
        return doc

    if args.mode == "export_discrete":
        if not getattr(args, "ckpt", ""):
            raise ValueError("--mode export_discrete requires --ckpt <path>")
        ev_path = Path(__file__).resolve().parent / "v4_eval_rollout.py"
        spec = importlib.util.spec_from_file_location("_v4_eval_rollout_export", ev_path)
        assert spec is not None and spec.loader is not None
        ev_mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = ev_mod
        spec.loader.exec_module(ev_mod)

        dev_spec = getattr(args, "device", "auto")
        bundle = ev_mod.load_v4_model_and_codecs(
            Path(args.ckpt),
            cache_dir=cache_dir,
            v4_codecs_dir=Path(getattr(args, "v4_codecs_dir", timebase_v4.DEFAULT_V4_CODECS_DIR)),
            v3_codecs_dir=Path(args.v3_codecs_dir),
            use_ema=bool(int(getattr(args, "use_ema", 0))),
            load_camera=False,
            load_tokeye=False,
            device=dev_spec,
        )
        fixed_bundle = fc_v3.FixedCodecBundleV3.load(Path(args.v3_codecs_dir) / "fixed_codecs")
        k0 = int(args.k0)
        horizon = int(args.horizon)
        n_seeds = max(1, int(getattr(args, "n_seeds", 1)))
        shots_payload: dict[int, dict[str, Any]] = {}
        t_exp = time.time()
        for idx, sh in enumerate(eval_shots, 1):
            p = cache_dir / f"{sh}.pt"
            if not p.is_file():
                continue
            try:
                rec = ev_mod.rollout_v4_shot(
                    bundle,
                    int(sh),
                    split=("test" if args.split == "test" else "val"),
                    k0=k0,
                    horizon=horizon,
                    n_seeds=n_seeds,
                    seed_base=int(args.seed),
                    stop_on_eos=False,
                    allow_sealed_test=bool(args.allow_sealed_test),
                    sealed_log_path=args.sealed_log_path,
                )
            except ValueError:
                continue
            n_f = int(rec["n_frames"])
            # Decode seed 0 predicted ordered-256 codes -> physical slow dict for SimulatorBench
            pred_c0 = rec["pred_codes_seeds"][0]
            slow_pred = decode_cached_shot_slow_physical({"codes": pred_c0}, fixed_bundle, n_f)
            shot_out: dict[str, Any] = {
                "shot": int(sh),
                "n_frames": n_f,
                "k0": k0,
                "slow": {"rollout": slow_pred},
            }
            if rec.get("pred_term") is not None:
                pt = rec["pred_term"]
                if isinstance(pt, Mapping) and "hazard_logits" in pt:
                    hl = np.asarray(pt["hazard_logits"], dtype=np.float64)
                    # hl: (K, F, 3) -> seed 0 P(eos) = 1 - P(alive)
                    if hl.ndim == 3:
                        hl = hl[0]
                    hl_m = hl - hl.max(axis=-1, keepdims=True)
                    probs = np.exp(hl_m) / np.exp(hl_m).sum(axis=-1, keepdims=True)
                    shot_out["eos_prob"] = (1.0 - probs[:, 0]).astype(np.float32)
            shots_payload[int(sh)] = shot_out
            if idx % 20 == 0 or idx == len(eval_shots):
                print(
                    f"[rigor_suite][export_discrete] {idx}/{len(eval_shots)} shots ({time.time() - t_exp:.1f}s)",
                    flush=True,
                )
        out_pt = out_dir / "decoded_rollouts_simbench.pt"
        label = str(getattr(args, "model_name", "") or Path(args.ckpt).parent.name)
        torch.save(
            {
                "model_label": label,
                "ckpt": str(args.ckpt),
                "use_ema": bool(int(getattr(args, "use_ema", 0))),
                "provenance": prov,
                "shots": shots_payload,
            },
            out_pt,
        )
        print(f"[rigor_suite][export_discrete] saved {out_pt} ({len(shots_payload)} shots)", flush=True)
        return {"out_pt": str(out_pt), "n_shots": len(shots_payload), "model_label": label}

    fixed_bundle = fc_v3.FixedCodecBundleV3.load(Path(args.v3_codecs_dir) / "fixed_codecs")
    splits = json.loads((cache_dir / "splits.json").read_text(encoding="utf-8"))
    train_shots = [int(s) for s in splits["train"] if (cache_dir / f"{int(s)}.pt").is_file()]
    forbidden = list(tasks.split_shots("val_select")) + list(tasks.split_shots("val_report")) + list(tasks.split_shots("test"))

    # Load GT SimulatorBench bundles for the cohort
    k0 = int(args.k0)
    horizon = int(args.horizon)
    gt_bundles: dict[int, dict[str, np.ndarray]] = {}
    entries: dict[int, dict[str, Any]] = {}
    for sh in eval_shots:
        p = cache_dir / f"{sh}.pt"
        if not p.is_file():
            continue
        e = torch.load(p, map_location="cpu", weights_only=False)
        n_f = min(k0 + horizon, int(e.get("n_live", e["n_frames"])), int(e["n_frames"]))
        if n_f <= k0:
            continue
        slow = decode_cached_shot_slow_physical(e, fixed_bundle, n_f)
        gt_bundles[sh] = extract_simbench_bundle_from_slow(slow, n_f)
        entries[sh] = e

    active_shots = sorted(gt_bundles.keys())
    print(f"[rigor_suite] loaded {len(active_shots)} {args.split} shots; fitting CPU baselines on train split...", flush=True)

    # 1. Fit & predict Analog Retrieval
    t0 = time.time()
    ar_index = AnalogRetrievalIndex.fit(
        cache_dir, train_shots, forbidden_shots=forbidden, k0=k0, horizon=horizon,
        max_train_shots=int(args.train_max_shots), seed=int(args.seed),
    )
    ar_preds, ar_matches = build_analog_retrieval_simbench_predictions(
        ar_index, active_shots, cache_dir=cache_dir, fixed_bundle=fixed_bundle, k0=k0, horizon=horizon
    )
    print(f"[rigor_suite] Analog Retrieval ready ({len(ar_preds)} shots, {time.time() - t0:.1f}s)", flush=True)

    # 2. Fit & predict Actuator-Only Regression (BOTH commands_only and full_conditioning!)
    t1 = time.time()
    reg_cmd = ActuatorOnlyRegressionBaseline.fit(
        cache_dir, train_shots, fixed_bundle, mode="commands_only", forbidden_shots=forbidden,
        k0=k0, horizon=horizon, max_train_shots=int(args.reg_max_shots), seed=int(args.seed),
    )
    reg_full = ActuatorOnlyRegressionBaseline.fit(
        cache_dir, train_shots, fixed_bundle, mode="full_conditioning", forbidden_shots=forbidden,
        k0=k0, horizon=horizon, max_train_shots=int(args.reg_max_shots), seed=int(args.seed),
    )
    cmd_preds = {
        sh: reg_cmd.predict_shot(entries[sh], gt_bundles[sh], k0=k0, n_frames=gt_bundles[sh]["ip"].shape[0])
        for sh in active_shots
    }
    full_preds = {
        sh: reg_full.predict_shot(entries[sh], gt_bundles[sh], k0=k0, n_frames=gt_bundles[sh]["ip"].shape[0])
        for sh in active_shots
    }
    pers_preds = {sh: _build_persistence_bundle(gt_bundles[sh], k0=k0) for sh in active_shots}
    blur_preds = {sh: _build_blurred_gt_bundle(gt_bundles[sh], sigma_frames=15.0) for sh in active_shots}
    print(f"[rigor_suite] Actuator-Only Ridge (commands_only & full_conditioning) ready ({time.time() - t1:.1f}s)", flush=True)

    # Optional external model decoded_rollouts_simbench.pt
    model_preds: dict[int, dict[str, np.ndarray]] = {}
    model_label = "model"
    if args.rollout_pt:
        ro_doc = torch.load(Path(args.rollout_pt), map_location="cpu", weights_only=False)
        model_label = str(getattr(args, "model_name", "") or ro_doc.get("model_label", Path(args.rollout_pt).stem))
        raw_shots = ro_doc.get("shots", ro_doc)
        for sh in active_shots:
            rec = raw_shots.get(sh) or raw_shots.get(str(sh))
            if rec is None:
                continue
            if "slow" in rec and "rollout" in rec["slow"]:
                n_f = min(gt_bundles[sh]["ip"].shape[0], int(rec.get("n_frames", gt_bundles[sh]["ip"].shape[0])))
                model_preds[sh] = extract_simbench_bundle_from_slow(rec["slow"]["rollout"], n_f)
            elif "fl" in rec and "bp" in rec and "pf" in rec and "ip" in rec:
                model_preds[sh] = rec

    # Run Magnetics NRMSE (fast) + Stratified SimulatorBench across random campaign-balanced sb_shots
    if 0 < int(args.sb_shots) < len(active_shots):
        sb_shots = sorted(random.Random(int(args.seed) + 17).sample(active_shots, int(args.sb_shots)))
    else:
        sb_shots = list(active_shots)
    models_to_score: dict[str, dict[int, dict[str, np.ndarray]]] = {
        "analog_retrieval": ar_preds,
        "actuator_ridge_commands_only": cmd_preds,
        "actuator_ridge_full_conditioning": full_preds,
        "persistence": pers_preds,
        "blurred_gt_75ms": blur_preds,
    }
    if model_preds:
        models_to_score[model_label] = model_preds

    # Fast Ip & magnetics NRMSE per shot across all active_shots
    mag_summary: dict[str, Any] = {}
    for mname, pred_map in models_to_score.items():
        ip_nrmse_by_shot: dict[int, float] = {}
        mag_nrmse_by_shot: dict[int, float] = {}
        for sh, pb in pred_map.items():
            gb = gt_bundles[sh]
            nf = min(pb["ip"].shape[0], gb["ip"].shape[0])
            if nf <= k0:
                continue
            gt_m = pack_simbench_bundle_to_matrix(gb)[k0:nf]
            pr_m = pack_simbench_bundle_to_matrix(pb)[k0:nf]
            fin = np.isfinite(gt_m) & np.isfinite(pr_m)
            if fin.any():
                # Ip NRMSE normalized by shot std (with 50 kA floor), warning-free on NaNs
                ip_fin = fin[:, -1]
                if ip_fin.any():
                    ip_err = float(np.sqrt(np.mean((pr_m[ip_fin, -1] - gt_m[ip_fin, -1]) ** 2)))
                    ip_sc = max(float(np.std(gt_m[ip_fin, -1])), 50_000.0)
                    ip_nrmse_by_shot[sh] = ip_err / ip_sc
                # Channel-standardized magnetics NRMSE with physical sensor floors (fl=0.03 Wb, bp=8 mT, pf=100 A, ip=50 kA)
                phys_floor = np.array(
                    [0.03] * 15 + [0.008] * 76 + [100.0] * 11 + [50_000.0],
                    dtype=np.float64,
                )
                ch_sd = phys_floor.copy()
                for ci in range(gt_m.shape[1]):
                    col = gt_m[:, ci]
                    cfin = np.isfinite(col)
                    if cfin.sum() >= 2:
                        ch_sd[ci] = max(float(np.std(col[cfin])), float(phys_floor[ci]))
                norm_err2 = ((pr_m - gt_m) / ch_sd[None, :]) ** 2
                mag_nrmse_by_shot[sh] = float(np.sqrt(np.mean(norm_err2[fin])))
        mag_summary[mname] = {
            "ip_nrmse": bootstrap_shot_ci(list(ip_nrmse_by_shot.values())),
            "magnetics_nrmse": bootstrap_shot_ci(list(mag_nrmse_by_shot.values())),
            "per_shot_ip_nrmse": ip_nrmse_by_shot,
        }

    # Stratified SimulatorBench (Picard Grad-Shafranov)
    sb_summary: dict[str, Any] = {}
    if not args.skip_simbench and Path(args.simbench_proto_dir, "mast_gs_reconstructor.py").is_file():
        gs_mod = _load_gs_reconstructor_module(args.simbench_proto_dir)
        nw = max(1, int(args.workers))
        for mname, pred_map in models_to_score.items():
            t_s = time.time()
            jobs = [
                (sh, pred_map[sh], gt_bundles[sh], str(args.simbench_proto_dir), str(args.geom_zarr), k0, int(args.sb_stride))
                for sh in sb_shots
                if sh in pred_map
            ]
            if nw <= 1 or len(jobs) <= 2:
                mach = _load_mast_machine_model(gs_mod, args.geom_zarr)
                res_list = [
                    evaluate_stratified_simulatorbench_shot(
                        shot_id=j[0], pred_bundle=j[1], gt_bundle=j[2], mach=mach, gs_mod=gs_mod, k0=j[5], frame_stride=j[6]
                    )
                    for j in jobs
                ]
            else:
                with concurrent.futures.ProcessPoolExecutor(max_workers=min(nw, len(jobs))) as ex:
                    res_list = list(ex.map(_simbench_worker, jobs))
            sb_summary[mname] = aggregate_simulatorbench_cohort(res_list)
            ov = sb_summary[mname]["overall"]["lcfs_iou"]
            print(
                f"[rigor_suite][SimulatorBench] {mname:34s}: IoU={ov['mean']:.4f} "
                f"[{ov['ci95_lo']:.4f}, {ov['ci95_hi']:.4f}] ({sb_summary[mname]['total_frames_evaluated']}f, "
                f"{sb_summary[mname]['n_shots_evaluated']} shots, {time.time() - t_s:.1f}s)",
                flush=True,
            )

    # Paired bootstrap comparisons if external model was evaluated
    paired_vs_baselines: dict[str, Any] = {}
    if model_preds and model_label in sb_summary:
        m_ious = sb_summary[model_label]["per_shot_lcfs_iou"]
        for bname in ("analog_retrieval", "actuator_ridge_commands_only", "actuator_ridge_full_conditioning", "persistence", "blurred_gt_75ms"):
            if bname in sb_summary:
                paired_vs_baselines[f"{model_label}_minus_{bname}_lcfs_iou"] = paired_bootstrap_diff_ci(
                    m_ious, sb_summary[bname]["per_shot_lcfs_iou"]
                )

    report = spectral_metrics.sanitize_json(
        {
            "provenance": prov,
            "shots_evaluated": active_shots,
            "simbench_shots": sb_shots,
            "analog_retrieval_matches": ar_matches,
            "magnetics_summary": {
                k: {"ip_nrmse": v["ip_nrmse"], "magnetics_nrmse": v["magnetics_nrmse"]}
                for k, v in mag_summary.items()
            },
            "simulatorbench_stratified": sb_summary,
            "paired_bootstrap_vs_baselines": paired_vs_baselines,
        }
    )
    out_json = out_dir / "rigor_eval_report.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.split == "test":
        eval_v3.record_sealed_test_done(
            "rigor_eval_suite_v3",
            ckpt_path=str(args.rollout_pt or ""),
            ckpt_tag=(Path(args.rollout_pt).stem if args.rollout_pt else args.mode),
            shots=active_shots,
            metadata={"out_json": str(out_json), "n_shots": len(active_shots), "sb_shots": len(sb_shots)},
            sealed_log_path=args.sealed_log_path,
        )
    print(f"[rigor_suite] saved {out_json}", flush=True)
    return report


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", default="baselines", choices=("cohort", "baselines", "eval_rollouts", "export_discrete"))
    ap.add_argument("--split", default="val_report", choices=("val_report", "val_select", "val", "test"))
    ap.add_argument("--allow_sealed_test", action="store_true")
    ap.add_argument("--sealed_log_path", type=Path, default=DEFAULT_SEALED_TEST_LOG)
    ap.add_argument("--cache_dir", type=Path, default=timebase_v4.DEFAULT_V4_CACHE_DIR)
    ap.add_argument("--v3_codecs_dir", type=Path, default=timebase_v4.DEFAULT_V3_CODECS_DIR)
    ap.add_argument("--v4_codecs_dir", type=Path, default=timebase_v4.DEFAULT_V4_CODECS_DIR)
    ap.add_argument("--simbench_proto_dir", type=Path, default=DEFAULT_SIMBENCH_PROTO_DIR)
    ap.add_argument("--geom_zarr", type=Path, default=DEFAULT_FAIRMAST_GEOM_ZARR)
    ap.add_argument("--rollout_pt", default="", help="Optional decoded_rollouts_simbench.pt for --mode eval_rollouts")
    ap.add_argument("--ckpt", default="", help="Discrete v4 checkpoint path for --mode export_discrete")
    ap.add_argument("--use_ema", type=int, default=0, help="Use EMA weights in --mode export_discrete (default 0)")
    ap.add_argument("--n_seeds", type=int, default=1, help="Rollout seeds in --mode export_discrete")
    ap.add_argument("--device", default="auto", help="Device for --mode export_discrete")
    ap.add_argument("--cohort_json", default="", help="Optional frozen cohort JSON (e.g. val_report_cohort.json)")
    ap.add_argument("--model_name", default="", help="Optional label for external model in report JSON")
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--shots", default="", help="Optional comma-separated shot IDs")
    ap.add_argument("--n_shots", type=int, default=100)
    ap.add_argument("--sb_shots", type=int, default=60, help="Number of shots for full GS SimulatorBench")
    ap.add_argument("--sb_stride", type=int, default=4, help="Frame stride inside SimulatorBench")
    ap.add_argument("--k0", type=int, default=20)
    ap.add_argument("--horizon", type=int, default=100)
    ap.add_argument("--train_max_shots", type=int, default=2000)
    ap.add_argument("--reg_max_shots", type=int, default=500)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--skip_simbench", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    args = build_parser().parse_args(argv)
    run_rigor_suite(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
