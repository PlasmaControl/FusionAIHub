#!/usr/bin/env python3
"""Rigorous Qualitative & Quantitative Counterfactual Actuator Perturbation Study for IGNITE-MAST.

Mirrors the actuator-conditioning & input-parameter-sweep claims of the main IGNITE paper
(§2.4–§2.6: same initial plasma state under counterfactual actuator trajectories yields
physically correct, causally distinct outcomes) for BOTH flagship MAST models:
  1. Matched Discrete 299M (`v4_5ms`, 64-ch / 128-D packed actuators, 19 modalities incl. EFIT)
  2. Active 951M Raw-Only FPP (`v4_fpp_5ms`, 76-ch / 152-D packed actuators, 19 raw modalities + 4 reg)

Four physically decisive counterfactual experiments (all edits strictly for `t >= k0`, zero
conditioning-window leakage, zero state-proxy edits, clamped strictly within empirical MAST
`[p01, p99]` training hardware bounds), plus an unedited re-sample stochastic noise-floor control:
  1. NBI Heating Power:          `nbi_cut` (0x)        vs. `baseline` (1x) vs. `nbi_boost` (2x, <=3.60 MW)
  2. Solenoid / PF Current Drive:`pf_drive_down` (-25%) vs. `baseline` (1x) vs. `pf_drive_up` (+25%)
  3. Gas Puff / Fueling:         `gas_cut` (0x)        vs. `baseline` (1x) vs. `gas_boost` (2.5x)
  4. Early Controlled Ramp-Down: `early_ramp_down` (-125 ms) vs. `baseline` vs. `extended_flattop`

Optional `--run-nbi-sweep` runs a 5-point monotonic NBI dose-response sweep (`0.0x, 0.5x, 1.0x,
1.5x, 2.0x`) on the first single-beam shot (default `#27490`) directly mirroring IGNITE §2.6.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import importlib.util
import json
import math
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
from torch import Tensor

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_REPO_ROOT / "src"), str(_REPO_ROOT / "scripts" / "mast")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

with warnings.catch_warnings():
    warnings.filterwarnings(
        "ignore",
        message=r".*torch\.jit\.script.*is deprecated.*",
        category=FutureWarning,
    )
    from tokamak_foundation_model.ignite.mast import tasks
    from tokamak_foundation_model.ignite.mast.v2 import spectral_metrics
    from tokamak_foundation_model.ignite.mast.v3 import eval_v3
    from tokamak_foundation_model.ignite.mast.v4 import (
        actuators_v4,
        dynamics_v4,
        fpp_v4,
        rbb_codec_v4,
        timebase_v4,
    )

# ---------------------------------------------------------------------------
# Constants, Curated Zero-Defect Tier-1 M8 val_report Shots & Actuator Schema
# ---------------------------------------------------------------------------

# 5 visually verified zero-defect full-19/19 M8 val_report shots (0 overlap with train/val_select/test)
# - 27490: 1-beam 1.65 MW NBI (textbook 0x/1x/2x), 11 ELMs, 92% CXRS Ti, 4 AGA ch
# - 28241: ONLY zero-defect full-19/19 val_report normal_termination soft ramp-down (490 ms)
# - 28319: 1-beam 1.65 MW NBI + high Ip (743 kA) + 6 AGA ch
# - 27519: High Ip (807 kA) + strongest M8 gas puffing + multi-harmonic Mirnov chirps
# - 28308: Figure 1 flagship hero shot (in 100-shot frozen val_report cohort, 465 ms)
DEFAULT_COUNTERFACTUAL_SHOTS: tuple[int, ...] = (27490, 28241, 28319, 27519, 28308)

DEFAULT_V4_CACHE_DIR = Path("/models/intermediate/mast/v4_5ms/cache")
DEFAULT_V4_CODECS_DIR = Path("/models/intermediate/mast/v4_5ms/codecs")
DEFAULT_FPP_CACHE_DIR = Path("/models/intermediate/mast/v4_fpp_5ms/cache")
DEFAULT_FPP_CODECS_DIR = Path("/models/intermediate/mast/v4_fpp_5ms/codecs")
DEFAULT_RBB_CKPT = DEFAULT_FPP_CODECS_DIR / "rbb" / "codec_best.pt"
DEFAULT_SIMBENCH_PROTO_DIR = Path(
    "/home/nvidia/.gemini/antigravity-cli/brain/bcc5b624-1414-44f9-8e5b-a8f02bc8f385/scratch/simulatorbench_proto"
)
DEFAULT_FAIRMAST_GEOM_ZARR = timebase_v4.LEVEL2_DEFAULT / "24649.zarr"
DEFAULT_SEALED_TEST_LOG = timebase_v4.DEFAULT_V4_ROOT / "eval" / "SEALED_TEST_DONE.json"

# Exact actuator channel indices (identical for 0..63 in v4_5ms & v4_fpp_5ms; 64..75 FPP-only)
NBI_SS_SUM_IDX = 0
NBI_SW_SUM_IDX = 1
NBI_TOT_SUM_IDX = 2
NBI_SUMMARY_W_IDX = 3
NBI_SS_SPECIES_INDICES: tuple[int, ...] = (56, 57, 58)   # ss_full, ss_half, ss_third (MW)
NBI_SW_THIRD_IDX = 61                                     # sw_third (MW)
# NOTE: indices 59 (anb/sw_full_power, sd=6.35e14) and 60 (anb/sw_half_power, sd=5221) have
# outlier-inflated train stats and are strictly protected (NEVER edited!).
CORRUPTED_STATS_INDICES: frozenset[int] = frozenset({59, 60})

# Measured plasma-response / feedback proxies (NEVER edited to prevent state-proxy leakage!)
MEASURED_PROXY_INDICES: frozenset[int] = frozenset({
    4,                     # tf/coil_current (measured TF current)
    49, 50, 51, 52, 53,    # amc/efps, error_field_02/05, p6l/p6u measured currents
    54,                    # controllers/zip_proxy (measured Z*Ip plasma response!)
    55,                    # gas_injection/pressure (measured vessel pressure response!)
    74, 75,                # FPP amc/error_field_02/05
})
PROTECTED_INDICES: frozenset[int] = CORRUPTED_STATS_INDICES | MEASURED_PROXY_INDICES

GAS_INBOARD_IDX = 5
GAS_OUTBOARD_IDX = 6
GAS_TOTAL_INJECTED_IDX = 7
GAS_VALVE_INDICES: tuple[int, ...] = tuple(range(8, 41))  # 33 valve_voltage channels (V)
GAS_G5_VALVE_INDICES: tuple[int, ...] = actuators_v4.GROUP5_VALVE_INDICES  # (10, 14, 15, 16, 12, 13)
GAS_AGA_INDICES: tuple[int, ...] = tuple(range(64, 74))   # 10 FPP aga channels in asinh(x/1e18) space
GAS_AGA_OUTBOARD_IDX = 67
AGA_ASINH_SCALE = float(fpp_v4.AGA_ASINH_SCALE)           # 1.0e18

PF_COIL_VOLTAGE_INDICES: tuple[int, ...] = (41, 42, 43, 44)  # P1, P2, P4, P5 (V)
PF_P1_IDX = 41
PF_P2_IDX = 42
PF_P4_IDX = 43
PF_P5_IDX = 44
PF_XPC_IDX = 45
IP_REF_IDX = 46
NE_REF_IDX = 47
Z_REF_IDX = 48
XDC_SHAPE_INDICES: tuple[int, ...] = (62, 63)

# All pure external command channels eligible for time-shift in Early Ramp-Down / Extended Flattop
EXTERNAL_COMMAND_INDICES_64: tuple[int, ...] = (
    0, 1, 2, 3,
    5, 6, 7, *range(8, 41),
    41, 42, 43, 44, 45,
    46, 47, 48,
    56, 57, 58, 61,
    62, 63,
)
EXTERNAL_COMMAND_INDICES_76: tuple[int, ...] = (
    *EXTERNAL_COMMAND_INDICES_64,
    *range(64, 74),
)

# Empirical MAST physical hardware clamping envelopes (derived from train split [p01, p99])
PHYS_CLAMP_BOUNDS: dict[int, tuple[float, float]] = {
    0: (0.0, 2.05),          # anb/ss_sum_power (MW)
    1: (0.0, 1.75),          # anb/sw_sum_power (MW)
    2: (0.0, 3.60),          # anb/tot_sum_power (MW)
    3: (0.0, 3.60e6),        # summary/power_nbi (W)
    5: (0.0, 2.15e22),       # gas_injection/inboard_total (cps)
    6: (0.0, 3.80e22),       # gas_injection/outboard_total (cps)
    7: (0.0, 1.01e22),       # gas_injection/total_injected (count)
    41: (-1450.0, 1850.0),   # pf_active/coil_voltage:P1 (V)
    42: (-330.0, 225.0),     # pf_active/coil_voltage:P2 (V)
    43: (-490.0, 790.0),     # pf_active/coil_voltage:P4 (V)
    44: (-440.0, 750.0),     # pf_active/coil_voltage:P5 (V)
    45: (-0.95, 1.15),       # pf_active/coil_voltage:XPC_FA DRIVE
    46: (-7.50e5, 9.00e5),   # pulse_schedule/i_plasma (A)
    47: (0.0, 1.70e20),      # pulse_schedule/n_e_line (m^-2)
    48: (-0.20, 0.05),       # pulse_schedule/z_ref (m)
    56: (0.0, 1.87),         # anb/ss_full_power (MW)
    57: (0.0, 0.19),         # anb/ss_half_power (MW)
    58: (0.0, 0.055),        # anb/ss_third_power (MW)
    61: (0.0, 0.24),         # anb/sw_third_power (MW)
    62: (-50.0, 11.0),       # xdc/shape_t_drref (cm)
    63: (-0.12, 0.22),       # xdc/shape_s_dpsiref (Wb)
}
VALVE_PHYS_BOUNDS: tuple[float, float] = (-100.0, 118.0)
AGA_ASINH_BOUNDS: tuple[float, float] = (0.0, 10.8)
Z_SAFE_CLAMP: float = 6.0

# Canonical 4 experiments & their arms
EXPERIMENT_ARMS: dict[str, tuple[str, str]] = {
    "nbi_heating": ("nbi_cut", "nbi_boost"),
    "pf_shaping": ("pf_drive_down", "pf_drive_up"),
    "gas_fueling": ("gas_cut", "gas_boost"),
    "ramp_termination": ("early_ramp_down", "extended_flattop"),
}
ALL_INTERVENTION_ARMS: tuple[str, ...] = (
    "nbi_cut",
    "nbi_boost",
    "pf_drive_down",
    "pf_drive_up",
    "gas_cut",
    "gas_boost",
    "early_ramp_down",
    "extended_flattop",
)

# Expected physical signs (+1 increase, -1 decrease) relative to `baseline`
EXPECTED_PHYSICS_SIGNS: dict[str, dict[str, int]] = {
    "nbi_cut": {
        "te_ev": -1,
        "cxrs_ti_ev": -1,
        "sxr_core_v": -1,
        "mirnov_power": -1,
        "bolo_prad_mw": -1,
        "divertor_ir_kj": -1,
    },
    "nbi_boost": {
        "te_ev": +1,
        "cxrs_ti_ev": +1,
        "sxr_core_v": +1,
        "mirnov_power": +1,
        "bolo_prad_mw": +1,
        "divertor_ir_kj": +1,
    },
    "pf_drive_down": {
        "ip_ka": -1,
        "flux_loop_rms_wb": -1,
        "pf_passive_rms_ka": -1,
    },
    "pf_drive_up": {
        "ip_ka": +1,
        "flux_loop_rms_wb": +1,
        "pf_passive_rms_ka": +1,
    },
    "gas_cut": {
        "ne_1e19": -1,
        "dalpha": -1,
        "bolo_prad_mw": -1,
        "edge_brightness": -1,
    },
    "gas_boost": {
        "ne_1e19": +1,
        "dalpha": +1,
        "bolo_prad_mw": +1,
        "edge_brightness": +1,
    },
    "early_ramp_down": {
        "ip_ka": -1,
        "te_ev": -1,
        "cam_brightness": -1,
        "p_eos_mean": +1,
        "t_eos_ms": -1,
    },
    "extended_flattop": {
        "ip_ka": +1,
        "te_ev": +1,
        "cam_brightness": +1,
        "p_eos_mean": -1,
        "t_eos_ms": +1,
    },
}


# ---------------------------------------------------------------------------
# Actuator Statistics Wrapper & Physically Consistent Counterfactual Editors
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class UnifiedActuatorStats:
    """Thin unified wrapper around 64-ch `ActuatorStatsV4` and 76-ch `ActuatorStatsV4FPP`."""

    dim: int
    channel_names: tuple[str, ...]
    mu: np.ndarray
    sd: np.ndarray
    is_fpp: bool

    @classmethod
    def load_for_dim(
        cls,
        d_act: int,
        stats_path: Path | str | None = None,
    ) -> UnifiedActuatorStats:
        if stats_path is not None and Path(stats_path).is_file():
            doc = json.loads(Path(stats_path).read_text(encoding="utf-8"))
        elif int(d_act) == fpp_v4.D_ACT_V4_FPP:
            doc = json.loads((DEFAULT_FPP_CODECS_DIR / "actuator_stats_v4_fpp.json").read_text(encoding="utf-8"))
        elif int(d_act) == actuators_v4.D_ACT_V4:
            doc = json.loads((DEFAULT_V4_CODECS_DIR / "actuator_stats_v4.json").read_text(encoding="utf-8"))
        else:
            raise ValueError(f"Unsupported actuator channel count d_act={d_act}; expected 64 or 76")

        mu = np.asarray(doc["mu"], dtype=np.float64)
        sd = np.asarray(doc["sd"], dtype=np.float64)
        names = tuple(str(x) for x in doc["channel_names"])
        if mu.shape[0] != int(d_act) or sd.shape[0] != int(d_act):
            raise ValueError(
                f"Actuator stats dim {mu.shape[0]} != requested d_act={d_act} from {stats_path}"
            )
        return cls(
            dim=int(d_act),
            channel_names=names,
            mu=mu,
            sd=np.where(np.isfinite(sd) & (sd > 1e-12), sd, 1.0),
            is_fpp=(int(d_act) == fpp_v4.D_ACT_V4_FPP),
        )

    def z_to_phys(self, z: np.ndarray, idx: int) -> np.ndarray:
        return np.asarray(z, dtype=np.float64) * self.sd[idx] + self.mu[idx]

    def phys_to_z(self, phys: np.ndarray, idx: int, *, clamp_z: float = Z_SAFE_CLAMP) -> np.ndarray:
        z = (np.asarray(phys, dtype=np.float64) - self.mu[idx]) / self.sd[idx]
        return np.clip(z, -float(clamp_z), float(clamp_z))


def _clamp_phys_value(val: np.ndarray, idx: int) -> np.ndarray:
    arr = np.asarray(val, dtype=np.float64)
    if idx in PHYS_CLAMP_BOUNDS:
        lo, hi = PHYS_CLAMP_BOUNDS[idx]
        return np.clip(arr, lo, hi)
    if 8 <= idx <= 40:
        return np.clip(arr, VALVE_PHYS_BOUNDS[0], VALVE_PHYS_BOUNDS[1])
    if 64 <= idx <= 73:
        return np.clip(arr, AGA_ASINH_BOUNDS[0], AGA_ASINH_BOUNDS[1])
    return arr


def _smooth_onset_ramp(n_len: int, ramp_frames: int = 4) -> np.ndarray:
    """Cosine ramp from 0 -> 1 over `ramp_frames` frames (smooth physical slew at t=0)."""
    if n_len <= 0:
        return np.zeros(0, dtype=np.float64)
    if ramp_frames <= 1:
        return np.ones(n_len, dtype=np.float64)
    t = np.arange(n_len, dtype=np.float64)
    x = np.clip((t + 1.0) / float(ramp_frames), 0.0, 1.0)
    return 0.5 * (1.0 - np.cos(math.pi * x))


def detect_ramp_down_frame(
    act_packed: Tensor | np.ndarray,
    stats: UnifiedActuatorStats,
    *,
    k0: int = 20,
    phase_id: np.ndarray | Tensor | None = None,
) -> int:
    """Locate the earliest frame `f >= k0 + 25` where natural ramp-down / termination begins."""
    a = torch.as_tensor(act_packed, dtype=torch.float32).cpu().numpy()
    n_f = int(a.shape[0])
    d = stats.dim
    min_f = min(n_f - 10, max(int(k0) + 25, int(k0) + (n_f - int(k0)) // 2))
    if n_f <= int(k0) + 25:
        return max(int(k0) + 5, n_f - 8)

    # Priority 1: explicit phase_id >= 3 (ramp-down / termination) after flattop
    if phase_id is not None:
        ph = np.asarray(phase_id, dtype=np.int64)[:n_f]
        hits = np.flatnonzero((np.arange(n_f) >= int(k0) + 25) & (ph >= 3))
        if hits.size > 0:
            return int(hits[0])

    # Priority 2: P1 solenoid voltage reversal (negative flattop -> > -100 V)
    p1_valid = a[:, PF_P1_IDX + d] > 0.5
    p1_v = stats.z_to_phys(a[:, PF_P1_IDX], PF_P1_IDX)
    flattop_neg = np.flatnonzero((np.arange(n_f) >= int(k0) + 10) & p1_valid & (p1_v < -300.0))
    if flattop_neg.size > 0:
        f_neg_start = int(flattop_neg[0])
        rev_hits = np.flatnonzero(
            (np.arange(n_f) >= max(f_neg_start + 15, int(k0) + 25)) & p1_valid & (p1_v > -150.0)
        )
        if rev_hits.size > 0:
            return int(rev_hits[0])

    # Priority 3: NBI step-down near shot end
    nbi_v = stats.z_to_phys(a[:, NBI_TOT_SUM_IDX], NBI_TOT_SUM_IDX)
    nbi_ok = a[:, NBI_TOT_SUM_IDX + d] > 0.5
    high_nbi = np.flatnonzero((np.arange(n_f) >= int(k0) + 10) & nbi_ok & (nbi_v > 0.8))
    if high_nbi.size > 0:
        last_high = int(high_nbi[-1])
        if last_high < n_f - 4:
            return max(int(k0) + 25, last_high)

    return max(int(k0) + 25, min(min_f, n_f - 22))


def apply_counterfactual_actuators(
    act_packed: Tensor | np.ndarray,
    intervention: str,
    stats: UnifiedActuatorStats,
    *,
    k0: int = 20,
    phase_id: np.ndarray | Tensor | None = None,
    nbi_scale: float | None = None,
    pf_scale: float | None = None,
    gas_scale: float | None = None,
    ramp_shift_frames: int = 25,
) -> tuple[Tensor, dict[str, Any]]:
    """Apply a physically consistent, hardware-clamped counterfactual actuator edit strictly for `t >= k0`.

    Guarantees:
      1. Bit-for-bit identity on the conditioning window `t < k0` (`edited[:k0] == orig[:k0]`).
      2. Zero mutations to measured plasma-response proxies or outlier-corrupted stats channels.
      3. All edited physical channels stay strictly inside empirical MAST `[p01, p99]` bounds.
      4. Works identically on both 128-D (`v4_5ms`, 299M) and 152-D (`v4_fpp_5ms`, 951M) tensors.
    """
    orig_t = torch.as_tensor(act_packed, dtype=torch.float32).detach().cpu().clone()
    d = stats.dim
    if orig_t.ndim != 2 or orig_t.shape[1] != 2 * d:
        raise ValueError(f"Expected packed actuator shape (F, {2 * d}), got {tuple(orig_t.shape)}")

    n_f = int(orig_t.shape[0])
    cut = max(0, min(int(k0), n_f))
    if cut >= n_f or intervention in ("baseline", "real", "noise_floor_ctrl"):
        return orig_t, {"intervention": intervention, "k0": cut, "edited_channels": []}

    a_np = orig_t.numpy().astype(np.float64, copy=True)
    z_all = a_np[:, :d]
    v_all = a_np[:, d:]
    z_fut = z_all[cut:].copy()
    v_fut = v_all[cut:].copy()
    n_fut = n_f - cut
    meta: dict[str, Any] = {"intervention": intervention, "k0": cut}
    edited_set: set[int] = set()

    def _set_phys(idx: int, phys_vals: np.ndarray, mask: np.ndarray | None = None, set_valid: bool = False) -> None:
        if idx >= d or idx in PROTECTED_INDICES:
            return
        clamped = _clamp_phys_value(phys_vals, idx)
        z_new = stats.phys_to_z(clamped, idx)
        if mask is None:
            z_fut[:, idx] = z_new
            if set_valid:
                v_fut[:, idx] = 1.0
        else:
            m = np.asarray(mask, dtype=bool)
            z_fut[:, idx] = np.where(m, z_new, z_fut[:, idx])
            if set_valid:
                v_fut[:, idx] = np.where(m, 1.0, v_fut[:, idx])
        edited_set.add(idx)

    # ------------------------------------------------------------------
    # 1. NBI Heating Power: nbi_cut / nbi_boost / nbi_scale_custom
    # ------------------------------------------------------------------
    if intervention in ("nbi_cut", "nbi_boost", "nbi_scale"):
        if intervention == "nbi_cut":
            factor = 0.0 if nbi_scale is None else float(nbi_scale)
        elif intervention == "nbi_boost":
            factor = 2.0 if nbi_scale is None else float(nbi_scale)
        else:
            factor = 1.0 if nbi_scale is None else float(nbi_scale)
        meta["nbi_scale"] = factor

        v_ss = v_fut[:, NBI_SS_SUM_IDX] > 0.5
        v_sw = v_fut[:, NBI_SW_SUM_IDX] > 0.5
        v_tot = v_fut[:, NBI_TOT_SUM_IDX] > 0.5
        v_sum = v_fut[:, NBI_SUMMARY_W_IDX] > 0.5

        p_ss = np.where(v_ss, np.maximum(stats.z_to_phys(z_fut[:, NBI_SS_SUM_IDX], NBI_SS_SUM_IDX), 0.0), 0.0)
        p_sw = np.where(v_sw, np.maximum(stats.z_to_phys(z_fut[:, NBI_SW_SUM_IDX], NBI_SW_SUM_IDX), 0.0), 0.0)
        p_tot_raw = np.where(
            v_tot,
            np.maximum(stats.z_to_phys(z_fut[:, NBI_TOT_SUM_IDX], NBI_TOT_SUM_IDX), 0.0),
            np.where(v_sum, np.maximum(stats.z_to_phys(z_fut[:, NBI_SUMMARY_W_IDX], NBI_SUMMARY_W_IDX) * 1e-6, 0.0), p_ss + p_sw),
        )

        if factor <= 0.0:
            # Clean 0 MW beam cut across all valid NBI channels (preserve validity flags on invalid beams)
            _set_phys(NBI_TOT_SUM_IDX, np.zeros(n_fut), set_valid=True)
            _set_phys(NBI_SUMMARY_W_IDX, np.zeros(n_fut), set_valid=True)
            if v_ss.any():
                _set_phys(NBI_SS_SUM_IDX, np.zeros(n_fut), mask=v_ss)
            if v_sw.any():
                _set_phys(NBI_SW_SUM_IDX, np.zeros(n_fut), mask=v_sw)
            for sp_idx in (*NBI_SS_SPECIES_INDICES, NBI_SW_THIRD_IDX):
                m_sp = v_fut[:, sp_idx] > 0.5
                if m_sp.any():
                    _set_phys(sp_idx, np.zeros(n_fut), mask=m_sp)
        else:
            # Beam-conserving scaling within MAST hardware envelope:
            # ss_sum <= 2.05 MW, sw_sum <= 1.75 MW, tot_sum <= 3.60 MW
            ss_cap = PHYS_CLAMP_BOUNDS[NBI_SS_SUM_IDX][1]
            sw_cap = PHYS_CLAMP_BOUNDS[NBI_SW_SUM_IDX][1]
            tot_cap = PHYS_CLAMP_BOUNDS[NBI_TOT_SUM_IDX][1]

            # If boosting on a shot with low/zero early NBI, boost active frames (p_tot > 0.05 MW)
            # OR if entire shot is Ohmic (< 0.05 MW), inject a clean 1.8 MW step after smooth onset.
            has_any_beam = bool((p_tot_raw > 0.05).any())
            if has_any_beam:
                p_tot_tgt = np.clip(p_tot_raw * factor, 0.0, tot_cap)
            else:
                ramp = _smooth_onset_ramp(n_fut, ramp_frames=4)
                p_tot_tgt = np.clip(1.8 * max(factor - 1.0, 0.0) * ramp, 0.0, tot_cap)

            # Distribute p_tot_tgt across SS and SW while respecting per-beam hardware caps
            p_ss_new = np.zeros(n_fut, dtype=np.float64)
            p_sw_new = np.zeros(n_fut, dtype=np.float64)
            need_sw_activation = np.zeros(n_fut, dtype=bool)
            for i in range(n_fut):
                tgt = float(p_tot_tgt[i])
                if tgt <= 1e-6:
                    continue
                if v_ss[i] and v_sw[i] and (p_ss[i] + p_sw[i]) > 1e-4:
                    frac_ss = float(p_ss[i] / (p_ss[i] + p_sw[i]))
                    s1 = min(ss_cap, tgt * frac_ss)
                    s2 = min(sw_cap, tgt - s1)
                    if s1 + s2 < tgt:
                        s1 = min(ss_cap, tgt - s2)
                    p_ss_new[i], p_sw_new[i] = s1, s2
                elif v_sw[i] and not v_ss[i]:
                    s2 = min(sw_cap, tgt)
                    s1 = min(ss_cap, max(0.0, tgt - s2))
                    p_ss_new[i], p_sw_new[i] = s1, s2
                else:
                    # Single-beam SS shot boosted past 1 beam -> activate second beam SW cleanly!
                    s1 = min(ss_cap, tgt)
                    s2 = min(sw_cap, max(0.0, tgt - s1))
                    p_ss_new[i], p_sw_new[i] = s1, s2
                    if s2 > 0.05 and not v_sw[i]:
                        need_sw_activation[i] = True

            p_tot_actual = np.clip(p_ss_new + p_sw_new, 0.0, tot_cap)
            _set_phys(NBI_TOT_SUM_IDX, p_tot_actual, set_valid=True)
            _set_phys(NBI_SUMMARY_W_IDX, p_tot_actual * 1e6, set_valid=True)
            m_ss_write = v_ss | (p_ss_new > 0.05)
            if m_ss_write.any():
                _set_phys(NBI_SS_SUM_IDX, p_ss_new, mask=m_ss_write, set_valid=True)
            m_sw_write = v_sw | need_sw_activation | (p_sw_new > 0.05)
            if m_sw_write.any():
                _set_phys(NBI_SW_SUM_IDX, p_sw_new, mask=m_sw_write, set_valid=True)

            # Scale valid SS species powers proportionally with p_ss_new / max(p_ss, eps)
            ss_ratio = np.where(p_ss > 0.05, p_ss_new / np.maximum(p_ss, 0.05), factor)
            for sp_idx in NBI_SS_SPECIES_INDICES:
                m_sp = v_fut[:, sp_idx] > 0.5
                if m_sp.any():
                    sp_phys = np.maximum(stats.z_to_phys(z_fut[:, sp_idx], sp_idx), 0.0)
                    _set_phys(sp_idx, sp_phys * ss_ratio, mask=m_sp)
            m_sw3 = v_fut[:, NBI_SW_THIRD_IDX] > 0.5
            if m_sw3.any():
                sw_ratio = np.where(p_sw > 0.05, p_sw_new / np.maximum(p_sw, 0.05), factor)
                sw3_phys = np.maximum(stats.z_to_phys(z_fut[:, NBI_SW_THIRD_IDX], NBI_SW_THIRD_IDX), 0.0)
                _set_phys(NBI_SW_THIRD_IDX, sw3_phys * sw_ratio, mask=m_sw3)

    # ------------------------------------------------------------------
    # 2. Solenoid / PF Shaping Current Drive: pf_drive_down / pf_drive_up
    # ------------------------------------------------------------------
    elif intervention in ("pf_drive_down", "pf_drive_up"):
        factor = (
            (0.75 if intervention == "pf_drive_down" else 1.25)
            if pf_scale is None
            else float(pf_scale)
        )
        meta["pf_scale"] = factor
        ramp = _smooth_onset_ramp(n_fut, ramp_frames=4)
        eff_scale = 1.0 + (factor - 1.0) * ramp  # smoothly transitions 1.0 -> factor over 20 ms

        # Circuit-consistent coordinated scaling: Ip_ref + PF coil voltages (P1, P2, P4, P5)
        for ch_idx in (IP_REF_IDX, *PF_COIL_VOLTAGE_INDICES):
            m_v = v_fut[:, ch_idx] > 0.5
            if m_v.any():
                phys = stats.z_to_phys(z_fut[:, ch_idx], ch_idx)
                _set_phys(ch_idx, phys * eff_scale, mask=m_v)

    # ------------------------------------------------------------------
    # 3. Gas Puff / Fueling: gas_cut (0x) vs. gas_boost (2.5x)
    # ------------------------------------------------------------------
    elif intervention in ("gas_cut", "gas_boost"):
        factor = (
            (0.0 if intervention == "gas_cut" else 2.5)
            if gas_scale is None
            else float(gas_scale)
        )
        meta["gas_scale"] = factor
        ramp = _smooth_onset_ramp(n_fut, ramp_frames=4)

        # Anchor cumulative total_injected at the final conditioning frame k0 - 1
        tot_anchor = (
            float(stats.z_to_phys(z_all[cut - 1, GAS_TOTAL_INJECTED_IDX], GAS_TOTAL_INJECTED_IDX))
            if (cut > 0 and v_all[cut - 1, GAS_TOTAL_INJECTED_IDX] > 0.5)
            else 0.0
        )
        tot_anchor = max(tot_anchor, 0.0)

        v_inb = v_fut[:, GAS_INBOARD_IDX] > 0.5
        v_out = v_fut[:, GAS_OUTBOARD_IDX] > 0.5
        v_tot = v_fut[:, GAS_TOTAL_INJECTED_IDX] > 0.5
        inb_p = np.maximum(stats.z_to_phys(z_fut[:, GAS_INBOARD_IDX], GAS_INBOARD_IDX), 0.0)
        out_p = np.maximum(stats.z_to_phys(z_fut[:, GAS_OUTBOARD_IDX], GAS_OUTBOARD_IDX), 0.0)
        tot_p = np.maximum(stats.z_to_phys(z_fut[:, GAS_TOTAL_INJECTED_IDX], GAS_TOTAL_INJECTED_IDX), tot_anchor)

        if factor <= 0.0:
            # Cut fueling flow rates to 0, hold cumulative total_injected flat at k0-1 (physical!),
            # close all valid gas valves to -60 V, lower ne_ref slightly, and zero FPP aga channels.
            if v_inb.any():
                _set_phys(GAS_INBOARD_IDX, np.zeros(n_fut), mask=v_inb)
            if v_out.any():
                _set_phys(GAS_OUTBOARD_IDX, np.zeros(n_fut), mask=v_out)
            if v_tot.any():
                _set_phys(GAS_TOTAL_INJECTED_IDX, np.full(n_fut, tot_anchor), mask=v_tot)
            for v_idx in GAS_VALVE_INDICES:
                m_v = v_fut[:, v_idx] > 0.5
                if m_v.any():
                    _set_phys(v_idx, np.full(n_fut, -60.0), mask=m_v)
            m_ne = v_fut[:, NE_REF_IDX] > 0.5
            if m_ne.any():
                ne_p = np.maximum(stats.z_to_phys(z_fut[:, NE_REF_IDX], NE_REF_IDX), 0.0)
                _set_phys(NE_REF_IDX, ne_p * (1.0 - 0.35 * ramp), mask=m_ne)
            if stats.is_fpp:
                for ag_idx in GAS_AGA_INDICES:
                    m_ag = v_fut[:, ag_idx] > 0.5
                    if m_ag.any():
                        _set_phys(ag_idx, np.zeros(n_fut), mask=m_ag)
        else:
            # Boost gas fueling flow rates & cumulative total_injected consistently within [p01, p99]
            has_flow = bool(((inb_p > 1e20) & v_inb).any() or ((out_p > 1e20) & v_out).any())
            if v_inb.any():
                _set_phys(GAS_INBOARD_IDX, inb_p * factor, mask=v_inb)
            if v_out.any():
                out_new = out_p * factor if has_flow else (out_p + 8.0e21 * ramp)
                _set_phys(GAS_OUTBOARD_IDX, out_new, mask=v_out)
            if v_tot.any():
                delta_tot = np.maximum(tot_p - tot_anchor, 0.0)
                if bool((delta_tot > 1e20).any()):
                    tot_new = tot_anchor + factor * delta_tot
                else:
                    # Baseline had quiet post-seed gas (e.g. #28308): inject smooth physical puff ramp
                    dt_s = float(timebase_v4.DT_FRAME_S)
                    cum_floor = np.cumsum(np.full(n_fut, 6.0e21 * dt_s)) * ramp
                    tot_new = tot_anchor + cum_floor
                _set_phys(GAS_TOTAL_INJECTED_IDX, tot_new, mask=v_tot)

            # Open/boost active valves (+35 V, clamped <= 118 V); if none open, boost G5 valves
            any_open = False
            for v_idx in GAS_VALVE_INDICES:
                m_v = v_fut[:, v_idx] > 0.5
                if not m_v.any():
                    continue
                vp = stats.z_to_phys(z_fut[:, v_idx], v_idx)
                if bool((vp[m_v] > 10.0).any()):
                    any_open = True
                    vp_new = np.where(vp > 10.0, np.minimum(vp + 35.0, VALVE_PHYS_BOUNDS[1]), vp)
                    _set_phys(v_idx, vp_new, mask=m_v)
            if not any_open:
                for g5_idx in GAS_G5_VALVE_INDICES:
                    m_v = v_fut[:, g5_idx] > 0.5
                    if m_v.any():
                        _set_phys(g5_idx, 75.0 * ramp - 60.0 * (1.0 - ramp), mask=m_v)

            m_ne = v_fut[:, NE_REF_IDX] > 0.5
            if m_ne.any():
                ne_p = np.maximum(stats.z_to_phys(z_fut[:, NE_REF_IDX], NE_REF_IDX), 0.0)
                _set_phys(NE_REF_IDX, ne_p * (1.0 + 0.40 * ramp), mask=m_ne)

            # In FPP 152-D: boost aga/* IN PHYSICAL e/s SPACE via asinh(factor * sinh(u))!
            if stats.is_fpp:
                any_aga = False
                for ag_idx in GAS_AGA_INDICES:
                    m_ag = v_fut[:, ag_idx] > 0.5
                    if not m_ag.any():
                        continue
                    u_ag = stats.z_to_phys(z_fut[:, ag_idx], ag_idx)
                    if bool((u_ag[m_ag] > 0.5).any()):
                        any_aga = True
                        phys_es = np.sinh(np.clip(u_ag, -12.0, 12.0)) * AGA_ASINH_SCALE
                        u_new = np.arcsinh(np.clip(phys_es * factor, 0.0, 1.0e24) / AGA_ASINH_SCALE)
                        _set_phys(ag_idx, u_new, mask=m_ag)
                if not any_aga and bool((v_fut[:, GAS_AGA_OUTBOARD_IDX] > 0.5).any()):
                    m_ao = v_fut[:, GAS_AGA_OUTBOARD_IDX] > 0.5
                    _set_phys(GAS_AGA_OUTBOARD_IDX, np.full(n_fut, 9.6) * ramp, mask=m_ao)

    # ------------------------------------------------------------------
    # 4. Early Controlled Ramp-Down vs. Extended Flattop (EOS Timing Shift)
    # ------------------------------------------------------------------
    elif intervention in ("early_ramp_down", "extended_flattop"):
        f_ramp = detect_ramp_down_frame(orig_t, stats, k0=cut, phase_id=phase_id)
        ext_indices = EXTERNAL_COMMAND_INDICES_76 if stats.is_fpp else EXTERNAL_COMMAND_INDICES_64
        meta["f_ramp_detected"] = int(f_ramp)

        if intervention == "early_ramp_down":
            # Shift the real ramp-down / termination actuator program earlier by ~100-125 ms
            max_shift = max(12, min(int(ramp_shift_frames), max(12, (f_ramp - cut) - 10)))
            shift = min(int(ramp_shift_frames), max_shift)
            f_start = max(cut + 8, f_ramp - shift)
            meta["shift_frames"] = int(shift)
            meta["shift_ms"] = float(shift * timebase_v4.DT_FRAME_S * 1e3)
            meta["f_edit_start"] = int(f_start)

            # Build time-shifted view of all external command actuators
            rel_start = f_start - cut
            blend_len = 3
            for ch_idx in ext_indices:
                if ch_idx >= d or ch_idx in PROTECTED_INDICES:
                    continue
                src_z = z_all[:, ch_idx]
                src_v = v_all[:, ch_idx]
                new_z = z_fut[:, ch_idx].copy()
                new_v = v_fut[:, ch_idx].copy()
                for rf in range(rel_start, n_fut):
                    f_abs = cut + rf
                    f_src = min(n_f - 1, f_abs + shift)
                    if src_v[f_src] > 0.5:
                        w = min(1.0, (rf - rel_start + 1) / float(blend_len))
                        w = 0.5 * (1.0 - math.cos(math.pi * w))
                        if new_v[rf] > 0.5:
                            new_z[rf] = (1.0 - w) * new_z[rf] + w * src_z[f_src]
                        else:
                            new_z[rf] = src_z[f_src]
                            new_v[rf] = 1.0
                z_fut[:, ch_idx] = np.clip(new_z, -Z_SAFE_CLAMP, Z_SAFE_CLAMP)
                v_fut[:, ch_idx] = new_v
                edited_set.add(ch_idx)

            # Guarantee clean controlled ramp-down circuit signature over the shifted ramp window:
            # smooth Ip_ref ramp-down to 25%, NBI cut to 0 MW, and P1 solenoid reversal >= +800 V
            # at the tail even on discharges whose original Ip_ref stayed flat until disruption!
            ramp_len = max(12, min(24, n_fut - rel_start))
            for rf in range(rel_start, n_fut):
                prog = min(1.0, (rf - rel_start) / float(max(1, ramp_len - 1)))
                # Smoothly ramp Ip_ref down to 0.20x over ramp_len frames
                if v_fut[rf, IP_REF_IDX] > 0.5:
                    ip_p = stats.z_to_phys(z_fut[rf, IP_REF_IDX], IP_REF_IDX)
                    ip_new = _clamp_phys_value(ip_p * (1.0 - 0.80 * prog), IP_REF_IDX)
                    z_fut[rf, IP_REF_IDX] = float(stats.phys_to_z(ip_new, IP_REF_IDX))
                # Ensure P1 drives positive ramp-down voltage in second half of shifted ramp
                if prog > 0.35 and v_fut[rf, PF_P1_IDX] > 0.5:
                    p1_p = float(stats.z_to_phys(z_fut[rf, PF_P1_IDX], PF_P1_IDX))
                    p1_min_rd = -200.0 + 1150.0 * min(1.0, (prog - 0.35) / 0.50)
                    if p1_p < p1_min_rd:
                        p1_c = _clamp_phys_value(np.asarray(p1_min_rd), PF_P1_IDX)
                        z_fut[rf, PF_P1_IDX] = float(stats.phys_to_z(p1_c, PF_P1_IDX))
                # Ensure NBI is completely off once prog > 0.40
                if prog > 0.40:
                    for nb_i in (NBI_TOT_SUM_IDX, NBI_SUMMARY_W_IDX, NBI_SS_SUM_IDX, NBI_SW_SUM_IDX):
                        if v_fut[rf, nb_i] > 0.5:
                            z_fut[rf, nb_i] = float(stats.phys_to_z(np.asarray(0.0), nb_i))

        else:  # extended_flattop
            # Hold steady flattop actuator commands starting 5 frames before natural ramp-down
            f_hold = max(cut + 15, min(f_ramp - 5, n_f - 16))
            f_win_lo = max(cut + 5, f_hold - 12)
            rel_hold = f_hold - cut
            meta["f_hold_start"] = int(f_hold)
            meta["flattop_avg_window"] = [int(f_win_lo), int(f_hold)]

            for ch_idx in ext_indices:
                if ch_idx >= d or ch_idx in PROTECTED_INDICES:
                    continue
                win_v = v_all[f_win_lo:f_hold, ch_idx] > 0.5
                if not bool(win_v.any()):
                    continue
                hold_z = float(np.mean(z_all[f_win_lo:f_hold, ch_idx][win_v]))
                hold_z = float(np.clip(hold_z, -Z_SAFE_CLAMP, Z_SAFE_CLAMP))
                for rf in range(rel_hold, n_fut):
                    w = min(1.0, (rf - rel_hold + 1) / 3.0)
                    if v_fut[rf, ch_idx] > 0.5:
                        z_fut[rf, ch_idx] = (1.0 - w) * z_fut[rf, ch_idx] + w * hold_z
                    else:
                        z_fut[rf, ch_idx] = hold_z
                        v_fut[rf, ch_idx] = 1.0
                edited_set.add(ch_idx)
    else:
        raise ValueError(f"Unknown counterfactual intervention {intervention!r}")

    # Assemble edited tensor and strictly enforce zero conditioning leakage (t < cut)
    out = orig_t.clone()
    out[cut:, :d] = torch.from_numpy(z_fut.astype(np.float32))
    out[cut:, d:] = torch.from_numpy(v_fut.astype(np.float32))

    # Hard runtime invariant assertions (fail fast if any bug ever leaks into t < k0 or protected channels)
    if not torch.equal(out[:cut], orig_t[:cut]):
        raise AssertionError(f"Conditioning-window leakage detected for {intervention}!")
    for p_idx in PROTECTED_INDICES:
        if p_idx < d:
            if not torch.equal(out[:, p_idx], orig_t[:, p_idx]) or not torch.equal(
                out[:, p_idx + d], orig_t[:, p_idx + d]
            ):
                raise AssertionError(f"Protected channel {p_idx} was mutated by {intervention}!")

    meta["edited_channels"] = sorted(edited_set)
    return out, meta


def extract_actuator_summary_traces(
    act_packed: Tensor | np.ndarray,
    stats: UnifiedActuatorStats,
) -> dict[str, np.ndarray]:
    """Extract clean physical 1D actuator traces `(F,)` for plotting & verification."""
    a = torch.as_tensor(act_packed, dtype=torch.float32).cpu().numpy()
    d = stats.dim
    z, v = a[:, :d], a[:, d:] > 0.5

    def _ch(idx: int, scale: float = 1.0) -> np.ndarray:
        if idx >= d:
            return np.full(a.shape[0], np.nan, dtype=np.float64)
        phys = stats.z_to_phys(z[:, idx], idx) * scale
        return np.where(v[:, idx], phys, np.nan)

    nbi_mw = _ch(NBI_TOT_SUM_IDX, 1.0)
    nbi_sum_mw = _ch(NBI_SUMMARY_W_IDX, 1e-6)
    nbi_comb = np.where(np.isfinite(nbi_mw), nbi_mw, nbi_sum_mw)

    out = {
        "nbi_mw": nbi_comb,
        "nbi_ss_mw": _ch(NBI_SS_SUM_IDX, 1.0),
        "nbi_sw_mw": _ch(NBI_SW_SUM_IDX, 1.0),
        "ip_ref_ka": _ch(IP_REF_IDX, 1e-3),
        "p1_v": _ch(PF_P1_IDX, 1.0),
        "p2_v": _ch(PF_P2_IDX, 1.0),
        "p4_v": _ch(PF_P4_IDX, 1.0),
        "p5_v": _ch(PF_P5_IDX, 1.0),
        "gas_tot_e21": _ch(GAS_TOTAL_INJECTED_IDX, 1e-21),
        "gas_outb_e21": _ch(GAS_OUTBOARD_IDX, 1e-21),
        "gas_inb_e21": _ch(GAS_INBOARD_IDX, 1e-21),
        "ne_ref_e19": _ch(NE_REF_IDX, 1e-19),
    }
    if stats.is_fpp:
        out["aga_outb_asinh"] = _ch(GAS_AGA_OUTBOARD_IDX, 1.0)
    return out


# ---------------------------------------------------------------------------
# Physical Diagnostic Trace Extraction (Shared Across 299M & 951M FPP)
# ---------------------------------------------------------------------------


def _frame_reduce_last(arr: np.ndarray, n_frames: int) -> np.ndarray:
    """Reduce last axis (sub-frame samples) to exact `n_frames`."""
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim == 0:
        return np.full(n_frames, float(a), dtype=np.float64)
    t_len = int(a.shape[-1])
    if t_len == n_frames:
        return a
    spf = t_len // max(n_frames, 1)
    if spf >= 1 and spf * n_frames == t_len:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=RuntimeWarning)
            return np.nanmean(a.reshape(*a.shape[:-1], n_frames, spf), axis=-1)
    idx = np.clip(np.round((np.arange(n_frames) + 0.5) * (t_len / max(n_frames, 1))).astype(int), 0, t_len - 1)
    return a[..., idx]


def _pick_gt_core_channels(arr_cf: np.ndarray, k0: int, n_top: int = 10) -> np.ndarray:
    """Pick fixed top-`n_top` spatial chords from GT over `t >= k0` for apples-to-apples arm comparison."""
    a = np.asarray(arr_cf, dtype=np.float64)
    if a.ndim != 2 or a.shape[0] == 0:
        return np.arange(0, dtype=np.int64)
    sub = a[:, k0:] if a.shape[1] > k0 else a
    scores = np.full(a.shape[0], -1e30, dtype=np.float64)
    for c in range(a.shape[0]):
        fin = sub[c][np.isfinite(sub[c])]
        if fin.size >= 3:
            scores[c] = float(np.percentile(fin, 75))
    valid = np.flatnonzero(scores > -1e29)
    if valid.size == 0:
        return np.arange(min(n_top, a.shape[0]), dtype=np.int64)
    order = valid[np.argsort(scores[valid])[::-1]]
    return order[: min(n_top, order.size)]


def _extract_seed_physical_traces(
    dec: Mapping[str, Any],
    rollout_res: Mapping[str, Any],
    seed_idx: int,
    bundle: Any,
    *,
    rbb_codec: Any | None,
    core_ch_cache: dict[str, np.ndarray],
    snapshot_frames: Sequence[int],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray] | None]:
    """Extract standardized physical 1D traces `(F,)`, 2D camera/RBB snapshots, and 103-ch magnetics."""
    n_f = int(rollout_res["n_frames"])
    k0 = int(rollout_res["k0"])
    traces: dict[str, np.ndarray] = {}
    snaps: dict[str, np.ndarray] = {}
    mag_103: dict[str, np.ndarray] | None = None

    slow_ro = (dec.get("slow") or {}).get("rollout") or {}
    slow_gt = (dec.get("slow") or {}).get("truth") or {}

    # 1. Plasma Current Ip (kA)
    if "summary-ip" in slow_ro:
        ip_a = _frame_reduce_last(slow_ro["summary-ip"], n_f).reshape(-1)[:n_f]
        traces["ip_ka"] = ip_a * 1e-3

    # 2. Flux Loop RMS (Wb) & 103-ch magnetics bundle for GSFit
    if "magnetics-flux_loop_flux" in slow_ro:
        fl = _frame_reduce_last(slow_ro["magnetics-flux_loop_flux"], n_f)  # (15, F)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=RuntimeWarning)
            traces["flux_loop_rms_wb"] = np.sqrt(np.nanmean(fl ** 2, axis=0))[:n_f]

    mag_keys = (
        "magnetics-flux_loop_flux",
        "magnetics-b_field_pol_probe_ccbv_field",
        "magnetics-b_field_pol_probe_obr_field",
        "magnetics-b_field_pol_probe_obv_field",
        "pf_active-coil_current",
        "pf_active-solenoid_current",
        "summary-ip",
    )
    if all(k in slow_ro for k in mag_keys):
        fl_m = _frame_reduce_last(slow_ro["magnetics-flux_loop_flux"], n_f).T
        ccbv = _frame_reduce_last(slow_ro["magnetics-b_field_pol_probe_ccbv_field"], n_f).T
        obr = _frame_reduce_last(slow_ro["magnetics-b_field_pol_probe_obr_field"], n_f).T
        obv = _frame_reduce_last(slow_ro["magnetics-b_field_pol_probe_obv_field"], n_f).T
        pf_c = _frame_reduce_last(slow_ro["pf_active-coil_current"], n_f).T
        pf_s = _frame_reduce_last(slow_ro["pf_active-solenoid_current"], n_f).T
        ip_m = _frame_reduce_last(slow_ro["summary-ip"], n_f).reshape(n_f)
        mag_103 = {
            "fl": fl_m,
            "bp": np.concatenate([ccbv, obr, obv], axis=1),
            "pf": np.concatenate([pf_c, pf_s], axis=1),
            "ip": ip_m,
        }

    # 3. Thomson Core Te (eV) & Core ne (1e19 m^-3) using canonical core radial slice [35:85] p90
    #    (matches Hero Curator convention, immune to edge/dead chords & exact axis-1 time indexing)
    for sig_key, out_key, scale in (
        ("thomson_scattering-t_e", "te_ev", 1.0),
        ("thomson_scattering-n_e", "ne_1e19", 1e-19),
    ):
        if sig_key in slow_ro:
            ro_cf = _frame_reduce_last(slow_ro[sig_key], n_f)  # (C=120, F)
            core_sub = ro_cf[35:85, :n_f] if (ro_cf.ndim == 2 and ro_cf.shape[0] >= 85) else ro_cf
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=RuntimeWarning)
                if core_sub.ndim == 2:
                    traces[out_key] = np.nanpercentile(core_sub, 90, axis=0)[:n_f] * scale
                else:
                    traces[out_key] = core_sub.reshape(-1)[:n_f] * scale

    # 4. EFIT scalars (present in 299M Matched Discrete; absent in 951M Raw-Only)
    for sig_key, out_key, scale in (
        ("equilibrium-beta_pol", "efit_beta_pol", 1.0),
        ("equilibrium-w_mhd", "efit_wmhd_kj", 1e-3),
        ("equilibrium-q95", "efit_q95", 1.0),
    ):
        if sig_key in slow_ro:
            traces[out_key] = _frame_reduce_last(slow_ro[sig_key], n_f).reshape(-1)[:n_f] * scale

    # 5. FastTS: Divertor D-alpha & Core SXR (Upper / Lower / Tangential + Combined Core SXR)
    fastts = dec.get("fastts") or {}
    da = fastts.get("dalpha")
    if isinstance(da, Mapping) and "rollout" in da:
        arr = np.asarray(da["rollout"], dtype=np.float64)[:n_f]
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=RuntimeWarning)
            traces["dalpha"] = np.nanmean(np.abs(arr), axis=tuple(range(1, arr.ndim)))

    sxr_parts: list[np.ndarray] = []
    for skey, out_k in (("sxr_upper", "sxr_upper_v"), ("sxr_lower", "sxr_lower_v")):
        se = fastts.get(skey)
        if isinstance(se, Mapping) and "rollout" in se:
            arr = np.asarray(se["rollout"], dtype=np.float64)[:n_f]
            h_idx = se.get("healthy_idx")
            if h_idx is not None and len(h_idx) > 0:
                arr = arr[:, np.asarray(h_idx, dtype=np.int64), :]
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=RuntimeWarning)
                tr = np.nanmean(np.abs(arr), axis=(1, 2))
            traces[out_k] = tr
            sxr_parts.append(tr)
    st = (dec.get("v4_tier1") or {}).get("sxr_tangential")
    if isinstance(st, Mapping) and "rollout" in st:
        arr = np.asarray(st["rollout"], dtype=np.float64)[:n_f]
        h_idx = st.get("healthy_idx")
        if h_idx is not None and len(h_idx) > 0:
            arr = arr[:, np.asarray(h_idx, dtype=np.int64), :]
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=RuntimeWarning)
            tr = np.nanmean(np.abs(arr), axis=(1, 2))
        traces["sxr_tang_v"] = tr
        sxr_parts.append(tr)
    if sxr_parts:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=RuntimeWarning)
            traces["sxr_core_v"] = np.nanmean(np.stack(sxr_parts, axis=0), axis=0)

    # 6. Mirnov OMV & CC MHD Fluctuation Log-Power
    mir_parts: list[np.ndarray] = []
    mirnov = dec.get("mirnov") or {}
    for mkey, out_k in (("mirnov_omv", "mirnov_omv_power"), ("mirnov_cc", "mirnov_cc_power")):
        me = mirnov.get(mkey)
        if isinstance(me, Mapping) and "rollout" in me:
            arr = np.asarray(me["rollout"], dtype=np.float64)[:n_f]
            pok = me.get("probe_ok")
            if pok is not None and arr.ndim == 4 and np.asarray(pok, dtype=bool).any():
                arr = arr[:, np.asarray(pok, dtype=bool)]
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=RuntimeWarning)
                tr = np.nanmean(arr, axis=tuple(range(1, arr.ndim)))
            traces[out_k] = tr
            mir_parts.append(tr)
    if mir_parts:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=RuntimeWarning)
            traces["mirnov_power"] = np.nanmean(np.stack(mir_parts, axis=0), axis=0)

    # 7. v4 Tier-1: Bolometer P_rad (MW) & CXRS Core Ti (eV)
    t1 = dec.get("v4_tier1") or {}
    bolo = t1.get("bolometer")
    if isinstance(bolo, Mapping) and "rollout_total" in bolo:
        traces["bolo_prad_mw"] = np.asarray(bolo["rollout_total"][:n_f], dtype=np.float64).ravel() * 1e-6

    cxrs = t1.get("cxrs")
    if isinstance(cxrs, Mapping) and "rollout_ti" in cxrs:
        ti_ro = np.asarray(cxrs["rollout_ti"][:n_f], dtype=np.float64)  # (F, C)
        if "cxrs_ti" not in core_ch_cache and "truth_ti" in cxrs:
            ti_gt = np.asarray(cxrs["truth_ti"][:n_f], dtype=np.float64)
            core_ch_cache["cxrs_ti"] = _pick_gt_core_channels(ti_gt.T, k0=k0, n_top=10)
        ch_idx = core_ch_cache.get("cxrs_ti")
        sub = ti_ro[:, ch_idx] if (ch_idx is not None and ch_idx.size > 0 and ti_ro.ndim == 2) else ti_ro
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=RuntimeWarning)
            traces["cxrs_ti_ev"] = np.nanmean(sub, axis=-1)[:n_f] if sub.ndim > 1 else sub[:n_f]

    # 8. FPP Raw Ordered Modalities (divertor_ir, pf_passive, hxr_disruption)
    fpp_fc = getattr(bundle, "fpp_fixed_codecs", None)
    pr_codes = rollout_res["pred_codes_seeds"][seed_idx]
    if fpp_fc is not None:
        if "divertor_ir" in pr_codes:
            c_dir = pr_codes["divertor_ir"][:n_f]
            d_ir = fpp_fc.decode_divertor_ir_soft(c_dir, torch.zeros(c_dir.shape, dtype=torch.float32))
            traces["divertor_ir_kj"] = np.asarray(d_ir["etot_osp"], dtype=np.float64)[:n_f]
            traces["divertor_ir_mw_m2"] = np.asarray(d_ir["minpow_dens_osp_elm"], dtype=np.float64)[:n_f]
        if "pf_passive" in pr_codes:
            c_pfp = pr_codes["pf_passive"][:n_f]
            pfp_a = fpp_fc.decode_pf_passive_soft(c_pfp, torch.zeros(c_pfp.shape, dtype=torch.float32))
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=RuntimeWarning)
                traces["pf_passive_rms_ka"] = np.sqrt(np.nanmean(pfp_a ** 2, axis=-1))[:n_f] * 1e-3
        if "hxr_disruption" in pr_codes:
            c_hxr = pr_codes["hxr_disruption"][:n_f]
            hxr_d = fpp_fc.decode_hxr_disruption_soft(c_hxr, torch.zeros(c_hxr.shape, dtype=torch.float32))
            traces["hxr_mezzw"] = np.asarray(hxr_d["ahx/hxr_mezzw"], dtype=np.float64)[:n_f]

    # 9. Visible Camera & 60 kHz RBB Brightness + Edge Recycling Glow + 2D Snapshots
    ce = dec.get("camera")
    edge_parts: list[np.ndarray] = []
    if isinstance(ce, Mapping) and "rollout" in ce:
        cam_ro = np.asarray(ce["rollout"], dtype=np.float32)[:n_f]
        if cam_ro.ndim == 4 and cam_ro.shape[1] in (1, 3):
            cam_ro = np.transpose(cam_ro, (0, 2, 3, 1))
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=RuntimeWarning)
            traces["cam_brightness"] = np.nanmean(cam_ro, axis=tuple(range(1, cam_ro.ndim)))
            h_cam = cam_ro.shape[1]
            div_slice = cam_ro[:, int(h_cam * 2 // 3) :, ...]
            edge_cam = np.nanmean(div_slice, axis=tuple(range(1, div_slice.ndim)))
            traces["cam_edge_brightness"] = edge_cam
            edge_parts.append(edge_cam)
        snap_idx = [min(n_f - 1, max(0, int(fi))) for fi in snapshot_frames]
        snaps["camera"] = np.nan_to_num(cam_ro[snap_idx], nan=0.0).astype(np.float32)

    if rbb_codec is not None and "rbb" in pr_codes:
        with torch.no_grad():
            c_rbb = pr_codes["rbb"][:n_f].long().clamp(0, 999).to(bundle.device)
            rbb_arr = rbb_codec.decode_codes(c_rbb).float().cpu().numpy()
        if rbb_arr.ndim == 4 and rbb_arr.shape[1] == 1:
            rbb_arr = rbb_arr[:, 0]
        rbb_arr = np.clip(rbb_arr, 0.0, 1.0)
        traces["rbb_brightness"] = np.mean(rbb_arr, axis=(1, 2))
        edge_rbb = np.mean(rbb_arr[:, 42:, :], axis=(1, 2))
        traces["rbb_edge_brightness"] = edge_rbb
        edge_parts.append(edge_rbb)
        snap_idx = [min(n_f - 1, max(0, int(fi))) for fi in snapshot_frames]
        snaps["rbb"] = rbb_arr[snap_idx].astype(np.float32)

    if edge_parts:
        # Use camera edge brightness primarily (consistent across both 299M & 951M)
        traces["edge_brightness"] = edge_parts[0]

    return traces, snaps, mag_103


def _compute_eos_traces(
    pred_term: Mapping[str, Tensor] | None,
    *,
    k0: int,
    n_frames: int,
    dt_s: float = timebase_v4.DT_FRAME_S,
    eos_tau: float = 0.50,
    eos_hysteresis: int = 2,
) -> dict[str, np.ndarray]:
    """Compute per-seed P(EOS), P(normal_term), P(disrupt) `(K, F)` and autonomous `t_eos_ms` `(K,)`."""
    if not isinstance(pred_term, Mapping) or pred_term.get("hazard_logits") is None:
        return {}
    hl = pred_term["hazard_logits"].float()[:, :n_frames, :]  # (K, F, 3)
    probs = torch.softmax(hl, dim=-1)  # (K, F, 3): alive, normal_term, disrupt
    k_seeds = int(probs.shape[0])
    p_eos = (1.0 - probs[:, :, 0]).cpu().numpy().astype(np.float64)
    p_norm = probs[:, :, 1].cpu().numpy().astype(np.float64)
    p_disr = probs[:, :, 2].cpu().numpy().astype(np.float64)

    t_eos_rel_ms = np.full(k_seeds, float("nan"), dtype=np.float64)
    dt_ms = float(dt_s) * 1e3
    for ki in range(k_seeds):
        hz_k = probs[ki : ki + 1, :, :]
        stop_f: int | None = None
        for fi in range(int(k0), n_frames):
            st = dynamics_v4.TerminationHeadV4.should_stop_eos(
                hz_k[:, int(k0) : fi + 1, :],
                tau_eos=float(eos_tau),
                hysteresis_frames=int(eos_hysteresis),
            )
            if bool(st[0]):
                stop_f = fi
                break
        if stop_f is not None:
            t_eos_rel_ms[ki] = (stop_f - int(k0)) * dt_ms
        else:
            # Right-censored at horizon end -> record exact horizon end for conservative comparison
            t_eos_rel_ms[ki] = float((n_frames - int(k0)) * dt_ms)

    return {
        "p_eos": p_eos,
        "p_normal_term": p_norm,
        "p_disrupt": p_disr,
        "t_eos_rel_ms": t_eos_rel_ms,
    }


def _run_gsfit_snapshot(
    mag_mean: Mapping[str, np.ndarray],
    frame_idx: int,
    *,
    gs_state: dict[str, Any],
) -> dict[str, Any] | None:
    """Run independent magnetics-only Grad-Shafranov reconstruction at one flattop lead frame."""
    if not DEFAULT_SIMBENCH_PROTO_DIR.is_dir() or not DEFAULT_FAIRMAST_GEOM_ZARR.is_dir():
        return None
    if "gs_mod" not in gs_state:
        mod_path = DEFAULT_SIMBENCH_PROTO_DIR / "mast_gs_reconstructor.py"
        if not mod_path.is_file():
            return None
        spec = importlib.util.spec_from_file_location("mast_gs_reconstructor", str(mod_path))
        if spec is None or spec.loader is None:
            return None
        gs_mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = gs_mod
        spec.loader.exec_module(gs_mod)
        mach = gs_mod.MASTMachineModel.from_fairmast_zarr(DEFAULT_FAIRMAST_GEOM_ZARR)
        gs_state["gs_mod"] = gs_mod
        gs_state["mach"] = mach

    gs_mod = gs_state["gs_mod"]
    mach = gs_state["mach"]
    fi = min(int(frame_idx), int(mag_mean["ip"].shape[0]) - 1)
    ip_val = float(mag_mean["ip"][fi])
    if not math.isfinite(ip_val) or abs(ip_val) < 50_000.0:
        return None

    eq = gs_mod.reconstruct_equilibrium_magnetics_only(
        mach,
        fl_meas=mag_mean["fl"][fi],
        bp_meas=mag_mean["bp"][fi],
        pf_currents=mag_mean["pf"][fi],
        ip_meas=ip_val,
    )
    return {
        "frame_idx": fi,
        "converged": bool(eq.get("converged", False)),
        "r_mag": float(eq.get("r_mag", float("nan"))),
        "z_mag": float(eq.get("z_mag", float("nan"))),
        "a_minor": float(eq.get("a_minor", float("nan"))),
        "kappa": float(eq.get("kappa", float("nan"))),
        "ip_fit_ka": float(eq.get("ip_fit", float("nan"))) * 1e-3,
        "lcfs_mask": np.asarray(eq["lcfs_mask"], dtype=bool),
        "R_grid": np.asarray(mach.R, dtype=np.float32),
        "Z_grid": np.asarray(mach.Z, dtype=np.float32),
        "wall_R": np.asarray(getattr(mach, "lim_r", []), dtype=np.float32),
        "wall_Z": np.asarray(getattr(mach, "lim_z", []), dtype=np.float32),
    }


# ---------------------------------------------------------------------------
# Quantitative Counterfactual Scoring (Noise-Floor SNR, Cohen's d, Bootstrap CI)
# ---------------------------------------------------------------------------


def _bootstrap_mean_ci(vals: Sequence[float], n_boot: int = 1000, seed: int = 0) -> dict[str, float]:
    arr = np.asarray([float(v) for v in vals if math.isfinite(float(v))], dtype=np.float64)
    if arr.size == 0:
        return {"mean": float("nan"), "std": float("nan"), "ci95_lo": float("nan"), "ci95_hi": float("nan"), "n": 0}
    mean_v = float(arr.mean())
    std_v = float(arr.std(ddof=1)) if arr.size >= 2 else 0.0
    if arr.size == 1:
        return {"mean": mean_v, "std": 0.0, "ci95_lo": mean_v, "ci95_hi": mean_v, "n": 1}
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, arr.size, size=(int(n_boot), arr.size))
    b_means = arr[idx].mean(axis=1)
    return {
        "mean": mean_v,
        "std": std_v,
        "ci95_lo": float(np.quantile(b_means, 0.025)),
        "ci95_hi": float(np.quantile(b_means, 0.975)),
        "n": int(arr.size),
    }


def _arm_scalar_value(
    arm_data: Mapping[str, Any],
    obs_key: str,
    *,
    window_start: int,
    window_end: int,
) -> float:
    """Compute ensemble-mean scalar value of `obs_key` over `[window_start, window_end)`."""
    if obs_key == "t_eos_ms":
        t_arr = arm_data.get("eos", {}).get("t_eos_rel_ms")
        if t_arr is None:
            return float("nan")
        arr = np.asarray(t_arr, dtype=np.float64)
        fin = arr[np.isfinite(arr)]
        return float(fin.mean()) if fin.size > 0 else float("nan")

    if obs_key == "p_eos_mean":
        p_arr = arm_data.get("eos", {}).get("p_eos")
        if p_arr is None:
            return float("nan")
        arr = np.asarray(p_arr, dtype=np.float64)[:, window_start:window_end]
        fin = arr[np.isfinite(arr)]
        return float(fin.mean()) if fin.size > 0 else float("nan")

    tr = arm_data.get("traces", {}).get(obs_key)
    if tr is None:
        return float("nan")
    arr = np.asarray(tr, dtype=np.float64)  # (K, F)
    sub = arr[:, window_start:window_end] if arr.ndim == 2 else arr[window_start:window_end]
    fin = sub[np.isfinite(sub)]
    return float(fin.mean()) if fin.size > 0 else float("nan")


def score_counterfactual_cohort(
    shots_data: Mapping[int, Mapping[str, Any]],
    *,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    """Score all counterfactual arms against `baseline` AND the unedited `noise_floor_ctrl`."""
    per_arm: dict[str, Any] = {}
    all_sign_fracs: list[float] = []
    all_snrs: list[float] = []

    shot_ids = sorted(int(s) for s in shots_data.keys())

    for arm_name, obs_map in EXPECTED_PHYSICS_SIGNS.items():
        obs_scores: dict[str, Any] = {}
        for obs_key, exp_sign in obs_map.items():
            deltas: list[float] = []
            rel_deltas: list[float] = []
            noise_diffs: list[float] = []
            per_shot_detail: dict[str, dict[str, float]] = {}

            for sh in shot_ids:
                sdoc = shots_data[sh]
                arms = sdoc.get("arms") or {}
                if "baseline" not in arms or arm_name not in arms:
                    continue
                k0 = int(sdoc["k0"])
                n_f = int(sdoc["n_frames"])

                # Focus window: for ramp_termination, score over the edited ramp/late region!
                if arm_name == "early_ramp_down":
                    w0 = int(arms[arm_name].get("edit_meta", {}).get("f_edit_start", k0 + 20))
                    w1 = n_f
                elif arm_name == "extended_flattop":
                    w0 = int(arms[arm_name].get("edit_meta", {}).get("f_hold_start", max(k0 + 20, n_f - 25)))
                    w1 = n_f
                else:
                    # Skip the first 4 frames (20 ms slew ramp) so physical plasma response is established
                    w0 = min(n_f - 2, k0 + 4)
                    w1 = n_f

                v_base = _arm_scalar_value(arms["baseline"], obs_key, window_start=w0, window_end=w1)
                v_cf = _arm_scalar_value(arms[arm_name], obs_key, window_start=w0, window_end=w1)
                if not (math.isfinite(v_base) and math.isfinite(v_cf)):
                    continue
                delta = float(v_cf - v_base)
                deltas.append(delta)
                rel_d = float(delta / max(abs(v_base), 1e-6))
                rel_deltas.append(rel_d)

                n_diff = float("nan")
                if "noise_floor_ctrl" in arms:
                    v_nc = _arm_scalar_value(arms["noise_floor_ctrl"], obs_key, window_start=w0, window_end=w1)
                    if math.isfinite(v_nc):
                        n_diff = float(v_nc - v_base)
                        noise_diffs.append(n_diff)

                per_shot_detail[str(sh)] = {
                    "baseline": v_base,
                    "counterfactual": v_cf,
                    "delta": delta,
                    "rel_delta": rel_d,
                    "noise_diff": n_diff,
                }

            if deltas:
                d_arr = np.asarray(deltas, dtype=np.float64)
                sign_frac = float(np.mean((d_arr * float(exp_sign)) > 0.0))
                mean_d = float(d_arr.mean())
                sd_d = float(d_arr.std(ddof=1)) if d_arr.size >= 2 else float("nan")
                cohens_d = (
                    float(mean_d / sd_d)
                    if (math.isfinite(sd_d) and sd_d > 1e-12)
                    else (float(np.sign(mean_d)) * 10.0 if abs(mean_d) > 1e-12 else 0.0)
                )
                noise_rms = (
                    float(np.sqrt(np.mean(np.asarray(noise_diffs, dtype=np.float64) ** 2)))
                    if noise_diffs
                    else float("nan")
                )
                # Signed causal SNR (>0 means expected physical direction & strong vs noise floor)
                signed_snr = (
                    float((mean_d * float(exp_sign)) / max(noise_rms, 1e-9))
                    if math.isfinite(noise_rms)
                    else float("nan")
                )
                abs_snr = float(abs(mean_d) / max(noise_rms, 1e-9)) if math.isfinite(noise_rms) else float("nan")
                all_sign_fracs.append(sign_frac)
                if math.isfinite(abs_snr):
                    all_snrs.append(abs_snr)

                obs_scores[obs_key] = {
                    "expected_sign": int(exp_sign),
                    "n_shots": int(d_arr.size),
                    "right_sign_frac": sign_frac,
                    "mean_delta": mean_d,
                    "median_delta": float(np.median(d_arr)),
                    "mean_rel_delta_pct": float(np.mean(rel_deltas) * 100.0),
                    "cohens_d": cohens_d,
                    "noise_floor_rms": noise_rms,
                    "causal_snr": abs_snr,
                    "signed_causal_snr": signed_snr,
                    "delta_ci": _bootstrap_mean_ci(deltas, n_boot=n_boot, seed=seed),
                    "per_shot": per_shot_detail,
                }
            else:
                obs_scores[obs_key] = {
                    "expected_sign": int(exp_sign),
                    "n_shots": 0,
                    "right_sign_frac": float("nan"),
                    "mean_delta": float("nan"),
                    "noise_floor_rms": float("nan"),
                    "causal_snr": float("nan"),
                }

        arm_signs = [
            float(v["right_sign_frac"])
            for v in obs_scores.values()
            if math.isfinite(float(v.get("right_sign_frac", float("nan"))))
        ]
        arm_snrs = [
            float(v["causal_snr"])
            for v in obs_scores.values()
            if math.isfinite(float(v.get("causal_snr", float("nan"))))
        ]
        per_arm[arm_name] = {
            "mean_right_sign_frac": float(np.mean(arm_signs)) if arm_signs else float("nan"),
            "median_causal_snr": float(np.median(arm_snrs)) if arm_snrs else float("nan"),
            "observables": obs_scores,
        }

    # Summarize per-experiment (4 flagship studies)
    per_experiment: dict[str, Any] = {}
    for exp_name, (arm_lo, arm_hi) in EXPERIMENT_ARMS.items():
        s_lo = per_arm[arm_lo]["mean_right_sign_frac"]
        s_hi = per_arm[arm_hi]["mean_right_sign_frac"]
        valid_s = [x for x in (s_lo, s_hi) if math.isfinite(x)]
        snr_lo = per_arm[arm_lo]["median_causal_snr"]
        snr_hi = per_arm[arm_hi]["median_causal_snr"]
        valid_snr = [x for x in (snr_lo, snr_hi) if math.isfinite(x)]
        per_experiment[exp_name] = {
            "arms": [arm_lo, arm_hi],
            "mean_right_sign_frac": float(np.mean(valid_s)) if valid_s else float("nan"),
            "median_causal_snr": float(np.median(valid_snr)) if valid_snr else float("nan"),
        }

    return spectral_metrics.sanitize_json(
        {
            "n_shots": len(shot_ids),
            "shots": shot_ids,
            "overall_controllability_score": float(np.mean(all_sign_fracs)) if all_sign_fracs else float("nan"),
            "overall_median_causal_snr": float(np.median(all_snrs)) if all_snrs else float("nan"),
            "per_experiment": per_experiment,
            "per_arm": per_arm,
        }
    )


# ---------------------------------------------------------------------------
# GPU Rollout Orchestration (Supports Both 299M v4_5ms & 951M Raw-Only FPP)
# ---------------------------------------------------------------------------


def _build_gumbel_map(is_fpp: bool, fast_g: float, slow_g: float) -> dict[str, float]:
    import v4_eval_rollout

    base = v4_eval_rollout.resolve_per_modality_gumbel_v4(fast_g)
    for k in (
        "magnetics_slow", "thomson_te", "thomson_ne", "cxrs", "bolometer",
        "camera_rgb_stats", "sxr_level_stats", "actuators_out",
        "efit_scalars", "efit_shape_psi", "summary_extra", "eq_profiles",
        "hxr_disruption", "divertor_ir", "pf_passive",
    ):
        base[k] = float(slow_g)
    for k in ("mirnov_omv", "mirnov_cc", "dalpha", "sxr_upper", "sxr_lower", "sxr_tangential", "camera_rgb"):
        base[k] = float(fast_g)
    if is_fpp:
        base["rbb"] = float(fast_g)
    return base


def _git_info() -> dict[str, Any]:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(_REPO_ROOT), text=True).strip()
        dirty = bool(
            subprocess.check_output(["git", "status", "-s", "-uno"], cwd=str(_REPO_ROOT), text=True).strip()
        )
        return {"git_sha": sha, "git_dirty": dirty}
    except Exception:
        return {"git_sha": None, "git_dirty": None}


def run_single_arm_rollout(
    bundle: Any,
    entry: Mapping[str, Any],
    shot_id: int,
    act_edited: Tensor,
    *,
    k0: int,
    horizon: int,
    n_seeds: int,
    seed_base: int,
    temperature: float,
    gumbel_map: Mapping[str, float],
    cfg_scale: float,
    decode_steps: int,
    rbb_codec: Any | None,
    core_ch_cache: dict[str, np.ndarray],
    snapshot_frames: Sequence[int],
    run_gsfit: bool,
    gs_state: dict[str, Any],
    gsfit_frame: int,
) -> dict[str, Any]:
    """Run K-seed open-loop rollout (`stop_on_eos=False`) for one actuator arm and decode physics."""
    import v4_eval_rollout

    n_avail = int(entry.get("n_frames", entry["actuators"].shape[0]))
    n_live = int(entry.get("n_live", n_avail))
    n_frames = min(int(k0) + int(horizon), n_avail, n_live, timebase_v4.MAX_EVAL_FRAMES)
    n_pred = n_frames - int(k0)
    dev = bundle.device

    gt_codes = {m.name: entry["codes"][m.name][:n_frames].long().cpu() for m in bundle.cfg.modalities}
    raw_soft = entry.get("soft_hi_weight", {}) or {}
    gt_soft = {
        m.name: raw_soft[m.name][:n_frames].float().cpu()
        for m in bundle.cfg.modalities
        if m.ordered_soft and m.name in raw_soft
    }
    seed_codes = {m: c[:k0].unsqueeze(0).to(dev) for m, c in gt_codes.items()}
    seed_soft = {m: w[:k0].unsqueeze(0).to(dev) for m, w in gt_soft.items()} or None
    acts_t = act_edited[:n_frames].float().unsqueeze(0).to(dev)

    res = v4_eval_rollout.rollout_v4_samples(
        bundle.model,
        seed_codes,
        acts_t,
        n_predict=n_pred,
        seed_soft_hi_weight=seed_soft,
        n_seeds=int(n_seeds),
        seed_base=int(seed_base),
        temperature=float(temperature),
        gumbel=gumbel_map,
        cfg_scale=float(cfg_scale),
        decode_steps=int(decode_steps),
        forbid_missing=True,
        stop_on_eos=False,  # Always roll full horizon so EOS & traces are un-truncated!
    )

    pred_codes_seeds = [
        {m: res["codes"][m][k, :n_frames].long().cpu() for m in gt_codes}
        for k in range(int(n_seeds))
    ]
    present = dict(entry.get("present", {}))
    rollout_res = {
        "shot": int(shot_id),
        "k0": int(k0),
        "n_frames": int(n_frames),
        "n_live": int(n_live),
        "t0_s": float(entry.get("t0_s", 0.0)),
        "dt_s": float(entry.get("dt_s", timebase_v4.DT_FRAME_S)),
        "present": present,
        "gt_codes": gt_codes,
        "gt_soft": gt_soft,
        "pred_codes_seeds": pred_codes_seeds,
        "pred_termination": res["termination"],
    }

    # Decode all K seeds to physical traces
    per_seed_traces: dict[str, list[np.ndarray]] = {}
    cam_snaps_list: list[np.ndarray] = []
    rbb_snaps_list: list[np.ndarray] = []
    mag_list: list[dict[str, np.ndarray]] = []

    for ki in range(int(n_seeds)):
        dec = v4_eval_rollout.decode_v4_seed_to_physical(
            rollout_res, ki, bundle, load_camera=True, calibrate_sxr_level=True
        )
        tr_k, sn_k, mag_k = _extract_seed_physical_traces(
            dec,
            rollout_res,
            ki,
            bundle,
            rbb_codec=rbb_codec,
            core_ch_cache=core_ch_cache,
            snapshot_frames=snapshot_frames,
        )
        for tkey, arr in tr_k.items():
            per_seed_traces.setdefault(tkey, []).append(np.asarray(arr, dtype=np.float32))
        if "camera" in sn_k:
            cam_snaps_list.append(sn_k["camera"])
        if "rbb" in sn_k:
            rbb_snaps_list.append(sn_k["rbb"])
        if mag_k is not None:
            mag_list.append(mag_k)

    traces_stacked = {k: np.stack(v, axis=0) for k, v in per_seed_traces.items()}
    snaps_mean: dict[str, np.ndarray] = {}
    if cam_snaps_list:
        snaps_mean["camera"] = np.mean(np.stack(cam_snaps_list, axis=0), axis=0).astype(np.float32)
    if rbb_snaps_list:
        snaps_mean["rbb"] = np.mean(np.stack(rbb_snaps_list, axis=0), axis=0).astype(np.float32)

    eos_dict = _compute_eos_traces(
        res["termination"],
        k0=int(k0),
        n_frames=int(n_frames),
        dt_s=float(entry.get("dt_s", timebase_v4.DT_FRAME_S)),
    )

    gsfit_res = None
    if run_gsfit and mag_list:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=RuntimeWarning)
            mag_mean = {
                mk: np.nanmean(np.stack([m[mk] for m in mag_list], axis=0), axis=0)
                for mk in ("fl", "bp", "pf", "ip")
            }
        try:
            gsfit_res = _run_gsfit_snapshot(mag_mean, gsfit_frame, gs_state=gs_state)
        except Exception as exc:
            gsfit_res = {"error": str(exc)}

    return {
        "traces": traces_stacked,
        "eos": eos_dict,
        "snapshots": snaps_mean,
        "gsfit": gsfit_res,
    }


def merge_counterfactual_bundles(bundle_paths: Sequence[Path], out_dir: Path) -> tuple[Path, Path]:
    """Merge shot-sharded `counterfactual_traces.pt` bundles into one unified cohort bundle + scorecard."""
    if not bundle_paths:
        raise ValueError("No bundle paths provided to merge")
    merged_shots: dict[int, Any] = {}
    base_meta: dict[str, Any] = {}
    nbi_sweep: dict[str, Any] | None = None

    for bp in bundle_paths:
        doc = torch.load(bp, map_location="cpu", weights_only=False)
        if not base_meta:
            base_meta = dict(doc.get("meta") or {})
        for sh_k, sh_v in (doc.get("shots") or {}).items():
            merged_shots[int(sh_k)] = sh_v
        if doc.get("nbi_sweep") is not None and nbi_sweep is None:
            nbi_sweep = doc["nbi_sweep"]

    summary = score_counterfactual_cohort(merged_shots)
    base_meta["merged_from"] = [str(p) for p in bundle_paths]
    base_meta["n_shots"] = len(merged_shots)
    base_meta["shots"] = sorted(merged_shots.keys())
    base_meta["utc_merged"] = datetime.datetime.now(datetime.timezone.utc).isoformat()

    out_dir.mkdir(parents=True, exist_ok=True)
    pt_path = out_dir / "counterfactual_traces.pt"
    json_path = out_dir / "counterfactual_summary.json"
    torch.save(
        {"meta": base_meta, "summary": summary, "shots": merged_shots, "nbi_sweep": nbi_sweep},
        pt_path,
    )
    json_path.write_text(json.dumps({"meta": base_meta, "summary": summary}, indent=2) + "\n", encoding="utf-8")
    print(f"[merged] {len(merged_shots)} shots -> {pt_path}\n[merged] summary -> {json_path}", flush=True)
    return pt_path, json_path


def run_study(args: argparse.Namespace) -> tuple[Path, Path]:
    import v4_eval_rollout

    if args.merge_bundles:
        paths = [Path(x.strip()) for x in args.merge_bundles.split(",") if x.strip()]
        return merge_counterfactual_bundles(paths, Path(args.out_dir))

    if not args.ckpt:
        raise ValueError("--ckpt is required unless --merge-bundles is specified")

    ckpt_path = Path(args.ckpt)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    # Strict val_report & sealed-test guard BEFORE touching any GPU
    shots = [int(x.strip()) for x in str(args.shots).split(",") if x.strip()]
    sealed_test = set(int(s) for s in tasks.split_shots("test"))
    val_select = set(int(s) for s in tasks.split_shots("val_select"))
    train_set = set(int(s) for s in tasks.split_shots("train"))
    for sh in shots:
        if sh in sealed_test:
            eval_v3.check_sealed_test_guard(
                "test",
                allow_sealed_test=bool(args.allow_sealed_test),
                eval_key=f"counterfactual_shot_{sh}",
                sealed_log_path=DEFAULT_SEALED_TEST_LOG,
            )
        if sh in train_set and not args.allow_non_val_report:
            raise ValueError(f"Shot #{sh} is in TRAIN split! Refusing to run counterfactual eval on train data.")
        if sh in val_select and not args.allow_non_val_report:
            raise ValueError(f"Shot #{sh} is in val_select! Use strictly held-out val_report shots.")

    # Auto-detect 299M (v4_5ms, 128-D) vs 951M Raw-Only FPP (v4_fpp_5ms, 152-D)
    cache_dir = Path(args.cache_dir) if args.cache_dir else None
    if cache_dir is None:
        # Peek checkpoint cfg on CPU
        raw_hdr = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg_d = raw_hdr.get("cfg") or {}
        act_dim_ckpt = int(cfg_d.get("actuator_dim", 128))
        is_fpp_ckpt = act_dim_ckpt == fpp_v4.D_ACT_PACKED_V4_FPP
        cache_dir = DEFAULT_FPP_CACHE_DIR if is_fpp_ckpt else DEFAULT_V4_CACHE_DIR
        del raw_hdr
    else:
        is_fpp_ckpt = "fpp" in str(cache_dir).lower()

    use_ema = (is_fpp_ckpt if args.use_ema < 0 else bool(args.use_ema))
    temperature = (0.95 if is_fpp_ckpt else 1.0) if args.temperature < 0 else float(args.temperature)
    fast_gumbel = (1.5 if is_fpp_ckpt else 3.0) if args.fast_gumbel < 0 else float(args.fast_gumbel)
    slow_gumbel = (0.5 if is_fpp_ckpt else 1.0) if args.slow_gumbel < 0 else float(args.slow_gumbel)

    device = torch.device(args.device if args.device != "auto" else ("cuda:0" if torch.cuda.is_available() else "cpu"))
    t_load = time.time()
    print(
        f"[CF] Loading {ckpt_path} on {device} (cache={cache_dir}, is_fpp={is_fpp_ckpt}, "
        f"use_ema={use_ema}, T={temperature}, g_fast={fast_gumbel}, g_slow={slow_gumbel})",
        flush=True,
    )
    bundle = v4_eval_rollout.load_v4_model_and_codecs(
        ckpt_path,
        cache_dir=cache_dir,
        v4_codecs_dir=DEFAULT_V4_CODECS_DIR,
        device=device,
        use_ema=use_ema,
        load_tokeye=False,
        load_camera=True,
    )
    d_act = int(bundle.cfg.actuator_dim) // 2
    is_fpp = d_act == fpp_v4.D_ACT_V4_FPP
    act_stats = UnifiedActuatorStats.load_for_dim(d_act, stats_path=args.act_stats or None)

    rbb_codec = None
    if is_fpp and DEFAULT_RBB_CKPT.is_file() and any(m.name == "rbb" for m in bundle.cfg.modalities):
        rckpt = torch.load(DEFAULT_RBB_CKPT, map_location="cpu", weights_only=False)
        rbb_codec = rbb_codec_v4.RBB5msCodec(rbb_codec_v4.RBBCodecConfig(**rckpt["cfg"])).to(device).eval()
        rbb_codec.load_state_dict(rckpt["model"], strict=True)

    gumbel_map = _build_gumbel_map(is_fpp=is_fpp, fast_g=fast_gumbel, slow_g=slow_gumbel)
    n_params_m = sum(p.numel() for p in bundle.model.parameters()) / 1e6
    print(
        f"[CF] Loaded step={bundle.step}, params={n_params_m:.1f}M, d_act={d_act} "
        f"({2*d_act}-D packed), mods={len(bundle.cfg.modalities)} in {time.time() - t_load:.1f}s",
        flush=True,
    )

    arms_to_run = ["baseline", "noise_floor_ctrl", *ALL_INTERVENTION_ARMS]
    if args.arms:
        req = [x.strip() for x in args.arms.split(",") if x.strip()]
        arms_to_run = ["baseline", "noise_floor_ctrl", *[a for a in req if a not in ("baseline", "noise_floor_ctrl")]]

    shots_results: dict[int, Any] = {}
    gs_state: dict[str, Any] = {}

    for sh in shots:
        ts_sh = time.time()
        entry = torch.load(cache_dir / f"{sh}.pt", map_location="cpu", weights_only=False)
        n_avail = int(entry.get("n_frames", entry["actuators"].shape[0]))
        n_live = int(entry.get("n_live", n_avail))
        k0 = int(args.k0)
        n_frames = min(k0 + int(args.horizon), n_avail, n_live, timebase_v4.MAX_EVAL_FRAMES)
        acts_orig = entry["actuators"][:n_frames].float()
        phase_id = entry["phase_id"][:n_frames].cpu().numpy() if "phase_id" in entry else None

        # Choose 3 canonical visual snapshot frames (+125, +250, +350 ms) & 1 GSFit flattop frame (+200 ms)
        snap_leads_ms = (125, 250, 350)
        snap_frames = [min(n_frames - 1, k0 + ms // 5) for ms in snap_leads_ms]
        gsfit_frame = min(n_frames - 6, k0 + 40)  # +200 ms flattop

        core_ch_cache: dict[str, np.ndarray] = {}
        arm_outputs: dict[str, Any] = {}

        for arm_name in arms_to_run:
            t_arm = time.time()
            seed_base_arm = int(args.seed_base) + (10000 if arm_name == "noise_floor_ctrl" else 0)
            act_ed, edit_meta = apply_counterfactual_actuators(
                acts_orig,
                arm_name,
                act_stats,
                k0=k0,
                phase_id=phase_id,
                ramp_shift_frames=int(args.ramp_shift_frames),
            )
            run_gs_here = bool(args.run_gsfit) and arm_name in ("baseline", "pf_drive_down", "pf_drive_up")
            arm_res = run_single_arm_rollout(
                bundle,
                entry,
                sh,
                act_ed,
                k0=k0,
                horizon=int(args.horizon),
                n_seeds=int(args.n_seeds),
                seed_base=seed_base_arm,
                temperature=temperature,
                gumbel_map=gumbel_map,
                cfg_scale=float(args.cfg_scale),
                decode_steps=int(args.decode_steps),
                rbb_codec=rbb_codec,
                core_ch_cache=core_ch_cache,
                snapshot_frames=snap_frames,
                run_gsfit=run_gs_here,
                gs_state=gs_state,
                gsfit_frame=gsfit_frame,
            )
            arm_res["actuators_phys"] = extract_actuator_summary_traces(act_ed, act_stats)
            arm_res["edit_meta"] = edit_meta
            arm_outputs[arm_name] = arm_res
            print(
                f"  [shot #{sh}] {arm_name:18s} done in {time.time() - t_arm:4.1f}s "
                f"(K={args.n_seeds}, F={n_frames})",
                flush=True,
            )

        shots_results[int(sh)] = {
            "shot": int(sh),
            "k0": k0,
            "n_frames": n_frames,
            "n_live": n_live,
            "t0_s": float(entry.get("t0_s", 0.0)),
            "dt_s": float(entry.get("dt_s", timebase_v4.DT_FRAME_S)),
            "snapshot_frames": snap_frames,
            "snapshot_leads_ms": [(f - k0) * 5 for f in snap_frames],
            "gsfit_frame": gsfit_frame,
            "termination_gt": dict(entry.get("termination") or {}),
            "arms": arm_outputs,
        }
        print(f"[CF] Shot #{sh} complete in {time.time() - ts_sh:.1f}s", flush=True)

    # Optional monotonic 5-point NBI dose-response sweep (mirrors main IGNITE paper §2.6 Input Parameter Sweeps)
    nbi_sweep_doc: dict[str, Any] | None = None
    if args.run_nbi_sweep:
        sweep_shot = int(args.sweep_shot if args.sweep_shot > 0 else shots[0])
        entry = torch.load(cache_dir / f"{sweep_shot}.pt", map_location="cpu", weights_only=False)
        k0 = int(args.k0)
        n_frames = min(k0 + int(args.horizon), int(entry.get("n_live", entry["actuators"].shape[0])), timebase_v4.MAX_EVAL_FRAMES)
        acts_orig = entry["actuators"][:n_frames].float()
        snap_frames = [min(n_frames - 1, k0 + ms // 5) for ms in (125, 250, 350)]
        core_ch_cache = {}
        factors = (0.0, 0.5, 1.0, 1.5, 2.0)
        sweep_levels: dict[str, Any] = {}
        print(f"[CF] Running 5-point NBI dose-response sweep {factors} on Shot #{sweep_shot}...", flush=True)
        for fac in factors:
            act_ed, edit_meta = apply_counterfactual_actuators(
                acts_orig, "nbi_scale", act_stats, k0=k0, nbi_scale=fac
            )
            res_f = run_single_arm_rollout(
                bundle,
                entry,
                sweep_shot,
                act_ed,
                k0=k0,
                horizon=int(args.horizon),
                n_seeds=int(args.n_seeds),
                seed_base=int(args.seed_base),
                temperature=temperature,
                gumbel_map=gumbel_map,
                cfg_scale=float(args.cfg_scale),
                decode_steps=int(args.decode_steps),
                rbb_codec=rbb_codec,
                core_ch_cache=core_ch_cache,
                snapshot_frames=snap_frames,
                run_gsfit=False,
                gs_state=gs_state,
                gsfit_frame=k0 + 40,
            )
            res_f["actuators_phys"] = extract_actuator_summary_traces(act_ed, act_stats)
            res_f["edit_meta"] = edit_meta
            sweep_levels[f"{fac:.1f}x"] = res_f
        nbi_sweep_doc = {"shot": sweep_shot, "k0": k0, "n_frames": n_frames, "factors": list(factors), "levels": sweep_levels}

    summary = score_counterfactual_cohort(shots_results)
    meta = {
        "schema_version": "ignite_mast_counterfactual_actuators_v1",
        "utc_timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "model_label": args.model_label or ("IGNITE-MAST-v1" if is_fpp else "IGNITE-MAST-v1-Small"),
        "ckpt_path": str(ckpt_path),
        "step": int(bundle.step),
        "n_params_m": round(n_params_m, 2),
        "is_fpp": bool(is_fpp),
        "actuator_dim_raw": int(d_act),
        "actuator_dim_packed": int(2 * d_act),
        "cache_dir": str(cache_dir),
        "use_ema": bool(use_ema),
        "temperature": float(temperature),
        "fast_gumbel": float(fast_gumbel),
        "slow_gumbel": float(slow_gumbel),
        "cfg_scale": float(args.cfg_scale),
        "decode_steps": int(args.decode_steps),
        "k0": int(args.k0),
        "horizon": int(args.horizon),
        "n_seeds": int(args.n_seeds),
        "seed_base": int(args.seed_base),
        "shots": shots,
        "split": "val_report",
        **_git_info(),
    }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pt_path = out_dir / "counterfactual_traces.pt"
    json_path = out_dir / "counterfactual_summary.json"
    torch.save(
        {"meta": meta, "summary": summary, "shots": shots_results, "nbi_sweep": nbi_sweep_doc},
        pt_path,
    )
    json_path.write_text(json.dumps({"meta": meta, "summary": summary}, indent=2) + "\n", encoding="utf-8")

    print(
        f"\n[CF DONE] Controllability={summary['overall_controllability_score']*100:.1f}% | "
        f"Median Causal SNR={summary['overall_median_causal_snr']:.2f}x\n"
        f"  Traces:  {pt_path}\n"
        f"  Summary: {json_path}",
        flush=True,
    )

    if args.render_fig:
        fig_dir = Path(args.fig_out_dir) if args.fig_out_dir else out_dir
        from paper_figures import fig8_counterfactual_actuators

        fig8_counterfactual_actuators.build_single_model_figure(
            bundle_path=pt_path,
            out_dir=fig_dir,
            stem=args.fig_stem or f"fig8_counterfactual_{'v1' if is_fpp else 'v1_small'}",
        )

    return pt_path, json_path


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="IGNITE-MAST Counterfactual Actuator Perturbation Study (299M Matched Discrete & 951M Raw-Only FPP)"
    )
    p.add_argument("--ckpt", default="", help="Checkpoint path (.pt)")
    p.add_argument("--cache-dir", default="", help="Cache dir override (auto-detected from ckpt actuator_dim if empty)")
    p.add_argument("--act-stats", default="", help="Optional actuator_stats JSON override")
    p.add_argument("--out-dir", required=True, help="Output directory for counterfactual_traces.pt & summary JSON")
    p.add_argument("--model-label", default="", help="Display label for figures/reports")
    p.add_argument(
        "--shots",
        default=",".join(str(s) for s in DEFAULT_COUNTERFACTUAL_SHOTS),
        help="Comma-separated held-out val_report shot IDs",
    )
    p.add_argument("--arms", default="", help="Optional subset of intervention arms (default: all 8 + baseline + noise_ctrl)")
    p.add_argument("--k0", type=int, default=20, help="Conditioning frames (default 20 = 100 ms)")
    p.add_argument("--horizon", type=int, default=100, help="Open-loop rollout frames (default 100 = 500 ms)")
    p.add_argument("--n-seeds", type=int, default=6, help="Stochastic ensemble seeds per shot/arm (default 6)")
    p.add_argument("--seed-base", type=int, default=0)
    p.add_argument("--use-ema", type=int, default=-1, help="-1=auto (1 for 951M FPP, 0 for 299M), or explicit 0/1")
    p.add_argument("--temperature", type=float, default=-1.0, help="<0=auto (0.95 for 951M, 1.0 for 299M)")
    p.add_argument("--fast-gumbel", type=float, default=-1.0, help="<0=auto (1.5 for 951M, 3.0 for 299M)")
    p.add_argument("--slow-gumbel", type=float, default=-1.0, help="<0=auto (0.5 for 951M, 1.0 for 299M)")
    p.add_argument("--cfg-scale", type=float, default=1.0)
    p.add_argument("--decode-steps", type=int, default=10)
    p.add_argument("--ramp-shift-frames", type=int, default=25, help="Early ramp-down time shift in 5 ms frames (25 = 125 ms)")
    p.add_argument("--run-gsfit", type=int, default=1, help="Run independent magnetics-only GSFit LCFS on PF shaping arms")
    p.add_argument("--run-nbi-sweep", type=int, default=0, help="Also run 5-point monotonic NBI sweep (0x..2x)")
    p.add_argument("--sweep-shot", type=int, default=27490, help="Shot for 5-point NBI dose-response sweep")
    p.add_argument("--device", default="auto")
    p.add_argument("--render-fig", type=int, default=1, help="Render Figure 8 PNG+PDF automatically after eval")
    p.add_argument("--fig-out-dir", default="", help="Optional separate output dir for Figure 8")
    p.add_argument("--fig-stem", default="", help="Optional figure filename stem")
    p.add_argument("--merge-bundles", default="", help="Comma-separated sharded counterfactual_traces.pt paths to merge")
    p.add_argument("--allow-sealed-test", action="store_true")
    p.add_argument("--allow-non-val-report", action="store_true")
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    run_study(args)


if __name__ == "__main__":
    main()
