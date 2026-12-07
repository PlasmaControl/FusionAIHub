"""IGNITE MAST v3 (5 ms) TokaMark (G1–G4) & GenToka Group 5 (5-1..5-3) Benchmark Engine.

Implements:
- Strict sealed-test guard (``check_sealed_test_guard`` / ``record_sealed_test_done``):
  refuses ``split="test"`` unless ``allow_sealed_test=True`` AND ``SEALED_TEST_DONE.json``
  does not already record that exact ``(task, mode)``.
- Exact 5 ms frame geometry for ALL 14 TokaMark tasks + ALL 3 GenToka Group 5 tasks (zero 5x
  repeat hacks, full ``history_s = 0.20..0.25 s`` on Group 4, exact TokaMark-legal actuators).
- Mode 1 (``unified``): Zero per-task weights — runs a single pretrained :class:`IGNITEv3Model`
  checkpoint directly on any task, scoring:
  * ``K = 1`` single-sample rollout NRMSE (matched to GenToka's 1 realization)
  * ``K = 16`` physical-space ensemble-mean NRMSE and full ``NRMSE(K)`` curve for
    ``K in [1, 2, 4, 8, 16]``
  * Expected-value ordered-bin readout NRMSE (continuous conditional expectation over 256 bins)
- Mode 2 (``adapt``): Per-task adaptation from ``IGNITEv3Model`` (``best_physical.pt``) or
  ``--scratch`` control on exact 5 ms windows, supporting both ``token_ev`` (differentiable
  expected-value readout through pretrained ordered-256 heads) and ``hybrid`` (soft/discrete
  tokens + zero-init continuous residual adapters + readout head), full FT on G1–G3 & G5,
  LoRA or full FT with cosine LR + EMA on G4, and automatic FA4 ``B > 65535`` safety via
  :class:`SafeAttentionDispatch`.
"""

from __future__ import annotations

import copy
import csv
import dataclasses
import hashlib
import json
import math
import os
import queue
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.fft
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .. import baselines, harness, paths, tasks
from ..headroom import direct as headroom_direct
from ..headroom import table as headroom_table
from . import actuators as act_v3
from . import dynamics_v3 as dv3
from . import group5_tasks as g5
from . import timebase as tb_v3

# ---------------------------------------------------------------------------
# Default paths & task registries (all 17 tasks: 14 TokaMark + 3 Group 5)
# ---------------------------------------------------------------------------

DEFAULT_CKPT_PATH: Path = dv3.DEFAULT_RUNS_DIR / "best_physical.pt"
DEFAULT_CODECS_DIR: Path = dv3.DEFAULT_CODECS_DIR
DEFAULT_ACTUATOR_STATS_PATH: Path = DEFAULT_CODECS_DIR / "actuator_stats_v3.npz"
DEFAULT_GROUP5_STATS_PATH: Path = DEFAULT_CODECS_DIR / "group5_target_stats.json"
DEFAULT_RUNS_ROOT: Path = dv3.DEFAULT_RUNS_DIR / "benchmarks_v3"
DEFAULT_EVAL_DIR: Path = dv3.DEFAULT_EVAL_DIR
DEFAULT_SEALED_TEST_LOG: Path = DEFAULT_EVAL_DIR / "SEALED_TEST_DONE.json"
DEFAULT_HEADROOM_CSV: Path = Path("/models/intermediate/mast/stage0/headroom_table_all.csv")

ALL_BENCHMARK_TASKS: tuple[str, ...] = tuple(tasks.ALL_TASKS) + tuple(g5.GROUP5_TASKS)
GROUP5_TASK_SET: frozenset[str] = frozenset(g5.GROUP5_TASKS)
DEFAULT_K_CURVE: tuple[int, ...] = (1, 2, 4, 8, 16)

# ---------------------------------------------------------------------------
# Exact v3 5 ms signal -> modality & token-slice layout (527 tokens/frame)
# ---------------------------------------------------------------------------

EFIT_SCALAR_SIGNALS: tuple[str, ...] = (
    "equilibrium-beta_normal",
    "equilibrium-beta_pol",
    "equilibrium-beta_tor",
    "equilibrium-bphi_rmag",
    "equilibrium-bvac_rmag",
    "equilibrium-elongation",
    "equilibrium-elongation_axis",
    "equilibrium-magnetic_axis_r",
    "equilibrium-magnetic_axis_z",
    "equilibrium-minor_radius",
    "equilibrium-q95",
    "equilibrium-triangularity_lower",
    "equilibrium-triangularity_upper",
    "equilibrium-x_point_r",
    "equilibrium-x_point_z",
)

EFIT_SHAPE_SIGNALS: tuple[str, ...] = (
    "equilibrium-lcfs_r",
    "equilibrium-lcfs_z",
    "equilibrium-psi",
)

MAGNETICS_SLOW_SIGNALS: tuple[str, ...] = (
    "interferometer-n_e_line",
    "magnetics-b_field_pol_probe_ccbv_field",
    "magnetics-b_field_pol_probe_obr_field",
    "magnetics-b_field_pol_probe_obv_field",
    "magnetics-b_field_tor_probe_saddle_voltage",
    "magnetics-flux_loop_flux",
    "pf_active-coil_current",
    "pf_active-solenoid_current",
    "summary-ip",
)

# Exact v3 K_t per magnetics_slow signal -> 92 (K_t=1) + 48 (K_t=2) = 140 tok/f
MAGNETICS_SLOW_KT_V3: dict[str, int] = {
    "interferometer-n_e_line": 1,
    "magnetics-b_field_pol_probe_ccbv_field": 1,
    "magnetics-b_field_pol_probe_obr_field": 1,
    "magnetics-b_field_pol_probe_obv_field": 1,
    "magnetics-b_field_tor_probe_saddle_voltage": 2,
    "magnetics-flux_loop_flux": 1,
    "pf_active-coil_current": 2,
    "pf_active-solenoid_current": 2,
    "summary-ip": 2,
}

_MAG_CH: dict[str, int] = {
    "interferometer-n_e_line": 1,
    "magnetics-b_field_pol_probe_ccbv_field": 40,
    "magnetics-b_field_pol_probe_obr_field": 18,
    "magnetics-b_field_pol_probe_obv_field": 18,
    "magnetics-b_field_tor_probe_saddle_voltage": 12,
    "magnetics-flux_loop_flux": 15,
    "pf_active-coil_current": 10,
    "pf_active-solenoid_current": 1,
    "summary-ip": 1,
}

# Token slices (lo, hi, n_ch, k_t) within each v3 modality
EFIT_SCALAR_SLICES_V3: dict[str, tuple[int, int, int, int]] = {}
_off = 0
for _s in EFIT_SCALAR_SIGNALS:
    _ch = 2 if _s in ("equilibrium-x_point_r", "equilibrium-x_point_z") else 1
    EFIT_SCALAR_SLICES_V3[_s] = (_off, _off + _ch, _ch, 1)
    _off += _ch  # total = 17

EFIT_SHAPE_SLICES_V3: dict[str, tuple[int, int]] = {
    "equilibrium-lcfs_r": (0, 24),
    "equilibrium-lcfs_z": (24, 48),
    "equilibrium-psi": (48, 80),
}

MAGNETICS_SLOW_SLICES_V3: dict[str, tuple[int, int, int, int]] = {}
_off = 0
for _s in MAGNETICS_SLOW_SIGNALS:
    _ch = _MAG_CH[_s]
    _kt = MAGNETICS_SLOW_KT_V3[_s]
    MAGNETICS_SLOW_SLICES_V3[_s] = (_off, _off + _ch * _kt, _ch, _kt)
    _off += _ch * _kt  # total = 140

# actuators_out (18 tok/f): PF voltages (4x2=8) + 4 TokaMark scalar actuators (4x1=4) + 6 G5 gas valves (6x1=6)
ACTUATORS_OUT_SLICES_V3: dict[str, tuple[int, int, int, int]] = {
    "pf_active-coil_voltage": (0, 8, 4, 2),
    "pulse_schedule-i_plasma": (8, 9, 1, 1),
    "pulse_schedule-n_e_line": (9, 10, 1, 1),
    "summary-power_nbi": (10, 11, 1, 1),
    "gas_injection-total_injected": (11, 12, 1, 1),
    g5.GAS_VALVE_G5_SIGNAL: (12, 18, 6, 1),
}

SIGNAL_TO_MODALITY_V3: dict[str, str] = {
    **{s: "efit_scalars" for s in EFIT_SCALAR_SIGNALS},
    **{s: "efit_shape_psi" for s in EFIT_SHAPE_SIGNALS},
    "thomson_scattering-t_e": "thomson_te",
    "thomson_scattering-n_e": "thomson_ne",
    **{s: "magnetics_slow" for s in MAGNETICS_SLOW_SIGNALS},
    "spectrometer_visible-filter_spectrometer_dalpha_voltage": "dalpha",
    "soft_x_rays-horizontal_cam_upper": "sxr_upper",
    "soft_x_rays-horizontal_cam_lower": "sxr_lower",
    "magnetics-b_field_tor_probe_cc_field": "mirnov_cc",
    "magnetics-b_field_pol_probe_omv_voltage": "mirnov_omv",
    **{s: "actuators_out" for s in ACTUATORS_OUT_SLICES_V3},
}

# Exact Actuators v3 slot indices (within 0..53) for TokaMark + Group-5 actuators
TOKAMARK_ACTUATOR_SLOTS_V3: dict[str, tuple[int, ...]] = {
    "summary-power_nbi": (3,),
    "gas_injection-total_injected": (7,),
    "pf_active-coil_voltage": (41, 42, 43, 44),  # P1, P2, P4, P5 (NEVER 45 = XPC_FA DRIVE)
    "pulse_schedule-i_plasma": (46,),
    "pulse_schedule-n_e_line": (47,),
    g5.GAS_VALVE_G5_SIGNAL: act_v3.GROUP5_VALVE_INDICES,  # (10, 14, 15, 16, 12, 13)
}
_COMPACT_ACT_SLOTS: tuple[int, ...] = (3, 7, 41, 42, 43, 44, 46, 47) + tuple(
    act_v3.GROUP5_VALVE_INDICES
)
_SLOT_TO_COMPACT: dict[int, int] = {sl: i for i, sl in enumerate(_COMPACT_ACT_SLOTS)}
_N_COMPACT_ACT: int = len(_COMPACT_ACT_SLOTS)  # 14
_SUBFRAME_BINS_V3: int = 5  # 5 ms / 1 ms = 5 sub-bins (4 samples/bin @ 4 kHz)

_FASTTS_SPF_5MS: int = 250  # 50 kHz * 5 ms = 250 samples/frame (10 tokens * 25 samp/tok)
_FASTTS_N_TOK_5MS: int = 10
_MIRNOV_COLS_5MS: int = 20  # hop=125 @ 500 kHz -> 20 cols / 5 ms

# Fallback physical signal metadata for Group 5 construction without needing zarr/tokamark import
_SIGNAL_DT_AND_SHAPE: dict[str, tuple[float, tuple[int, ...], float, float]] = {
    "equilibrium-beta_normal": (0.005, (1,), 1.1225, 1.2274),
    "equilibrium-beta_pol": (0.005, (1,), 0.2342, 0.2753),
    "equilibrium-beta_tor": (0.005, (1,), 2.6908, 2.9227),
    "equilibrium-bphi_rmag": (0.005, (1,), -0.5368, 0.0658),
    "equilibrium-bvac_rmag": (0.005, (1,), -0.4657, 0.0600),
    "equilibrium-elongation": (0.005, (1,), 1.7446, 0.2023),
    "equilibrium-elongation_axis": (0.005, (1,), 1.4378, 0.1947),
    "equilibrium-lcfs_r": (0.005, (170,), 0.7491, 0.3788),
    "equilibrium-lcfs_z": (0.005, (170,), -0.0370, 0.6554),
    "equilibrium-magnetic_axis_r": (0.005, (1,), 0.8601, 0.0871),
    "equilibrium-magnetic_axis_z": (0.005, (1,), -0.0269, 0.0762),
    "equilibrium-minor_radius": (0.005, (1,), 0.5487, 0.0563),
    "equilibrium-psi": (0.005, (65, 65), -0.0261, 0.0549),
    "equilibrium-q95": (0.005, (1,), 7.5121, 3.1488),
    "equilibrium-triangularity_lower": (0.005, (1,), 0.3556, 0.0932),
    "equilibrium-triangularity_upper": (0.005, (1,), 0.3295, 0.0990),
    "equilibrium-x_point_r": (0.005, (2,), 0.5593, 0.0740),
    "equilibrium-x_point_z": (0.005, (2,), -0.0465, 1.1106),
    "interferometer-n_e_line": (0.00025, (1,), 8.0755e19, 4.4791e20),
    "magnetics-b_field_pol_probe_ccbv_field": (0.0002, (40,), 0.0906, 0.1427),
    "magnetics-b_field_pol_probe_obr_field": (0.0002, (18,), -0.0056, 0.0797),
    "magnetics-b_field_pol_probe_obv_field": (0.0002, (18,), -0.0272, 0.0333),
    "magnetics-b_field_tor_probe_saddle_voltage": (2e-5, (12,), 0.1442, 0.8362),
    "magnetics-flux_loop_flux": (0.0002, (15,), -0.2555, 0.3829),
    "pf_active-coil_current": (0.00025, (10,), 602.582, 5045.139),
    "pf_active-solenoid_current": (0.00025, (1,), -3099.161, 12522.061),
    "summary-ip": (0.00025, (1,), 352977.59, 301642.03),
    "thomson_scattering-n_e": (0.005, (120,), 2.1920e19, 1.2774e19),
    "thomson_scattering-t_e": (0.005, (120,), 423.928, 311.286),
    "spectrometer_visible-filter_spectrometer_dalpha_voltage": (2e-5, (3,), 0.5, 1.0),
    "soft_x_rays-horizontal_cam_upper": (2e-5, (18,), 0.5, 1.0),
    "soft_x_rays-horizontal_cam_lower": (2e-5, (18,), 0.5, 1.0),
    "pf_active-coil_voltage": (0.00025, (4,), 0.0, 200.0),
    "pulse_schedule-i_plasma": (0.00025, (1,), 350000.0, 300000.0),
    "pulse_schedule-n_e_line": (0.00025, (1,), 8.0e19, 4.0e20),
    "summary-power_nbi": (0.00025, (1,), 1.0e6, 1.5e6),
    "gas_injection-total_injected": (0.00025, (1,), 0.0, 1.0),
    g5.GAS_VALVE_G5_SIGNAL: (0.00025, (6,), 0.0, 5.0),
}


# ---------------------------------------------------------------------------
# Strict Sealed-Test Guard (prevents accidental or repeated peeking on `test`)
# ---------------------------------------------------------------------------


class SealedTestGuardError(PermissionError):
    """Raised when ``--split test`` is invoked without authorization or after completion."""


def _sealed_key(task_name: str, mode: str) -> str:
    return f"{str(task_name).strip()}::{str(mode).strip()}"


def check_sealed_test_guard(
    split: str,
    *,
    task_name: str,
    mode: str,
    allow_sealed_test: bool = False,
    sealed_test_log: Path | str = DEFAULT_SEALED_TEST_LOG,
) -> None:
    """Enforce single-shot sealed-test protection for ``split == 'test'``.

    Refuses ``split == 'test'`` unless ``allow_sealed_test=True`` AND ``SEALED_TEST_DONE.json``
    does not already record ``task_name::mode``.
    """
    valid_eval_splits = ("val", "val_select", "val_report", "test")
    if split not in valid_eval_splits:
        raise ValueError(f"Unknown eval split {split!r}; expected one of {valid_eval_splits}")
    if split != "test":
        return
    if not bool(allow_sealed_test):
        raise SealedTestGuardError(
            f"Refused: '--split test' is strictly sealed for ({task_name}, mode={mode}). "
            "Use '--split val_report' for development/reporting, or pass '--allow-sealed-test' "
            "ONLY for the single authorized final test evaluation."
        )
    log_path = Path(sealed_test_log)
    if log_path.is_file():
        try:
            doc = json.loads(log_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise SealedTestGuardError(
                f"Cannot parse sealed test registry {log_path}; refusing test eval for safety: {exc}"
            ) from exc
        entries = doc.get("completed", {}) if isinstance(doc, dict) else {}
        key = _sealed_key(task_name, mode)
        if key in entries:
            prev = entries[key]
            raise SealedTestGuardError(
                f"Refused: sealed test split already evaluated for {key!r} "
                f"(recorded at {prev.get('completed_at', 'unknown')} in {log_path}). "
                "Multi-peeking on the sealed test split is strictly prohibited."
            )


def record_sealed_test_done(
    task_name: str,
    mode: str,
    summary: Mapping[str, Any],
    *,
    sealed_test_log: Path | str = DEFAULT_SEALED_TEST_LOG,
) -> Path:
    """Atomically record a completed sealed-test evaluation in ``SEALED_TEST_DONE.json``."""
    log_path = Path(sealed_test_log)
    doc: dict[str, Any] = {"completed": {}}
    if log_path.is_file():
        loaded = json.loads(log_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            doc = loaded
            doc.setdefault("completed", {})
    key = _sealed_key(task_name, mode)
    doc["completed"][key] = {
        "task": str(task_name),
        "mode": str(mode),
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "summary": dict(summary),
    }
    return dv3.save_json_atomic(doc, log_path, indent=2)


def validate_split_hygiene_v3(
    split: str,
    *,
    role: str = "eval",
    task_name: str = "",
    mode: str = "",
    allow_sealed_test: bool = False,
    sealed_test_log: Path | str = DEFAULT_SEALED_TEST_LOG,
) -> None:
    """Enforce split hygiene for train / select / eval."""
    if role == "train":
        if split != "train":
            raise ValueError(f"Training is restricted to 'train', got {split!r}")
        return
    if role == "select":
        if split not in ("val_select", "val"):
            raise ValueError(f"Checkpoint selection requires 'val_select' or 'val', got {split!r}")
        return
    if role == "eval":
        check_sealed_test_guard(
            split,
            task_name=task_name,
            mode=mode,
            allow_sealed_test=allow_sealed_test,
            sealed_test_log=sealed_test_log,
        )
        return
    raise ValueError(f"Unknown split role {role!r}")


# ---------------------------------------------------------------------------
# Unified Task Specification & Exact 5 ms Frame Geometry (G1–G4 + G5)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TaskFrameGeometryV3:
    """Exact 5 ms world-model frame layout for any TokaMark G1–G4 or GenToka G5 task."""

    task_name: str
    f_in: int
    f_out: int
    f_out_start: int
    f_out_end: int
    f_total: int
    in_frame: bool
    inverse: bool = False
    history_s: float = tb_v3.DT_FRAME_S


def is_group5_task(task_name: str) -> bool:
    return str(task_name) in GROUP5_TASK_SET


def load_benchmark_task_v3(
    task_name: str,
    *,
    group5_stats: g5.Group5TargetStats | None = None,
) -> tasks.TaskSpec:
    """Load any of the 17 tasks (14 TokaMark + 3 Group 5) as a unified :class:`tasks.TaskSpec`.

    For Group 5 inverse-control tasks, ``inputs`` holds history diagnostics + future observed
    response diagnostics, ``actuators`` holds history-only actuator signals, and ``outputs`` holds
    the target actuator voltage signal (``pf_active-coil_voltage`` or ``gas_injection-valve_voltage_g5``).
    """
    if not is_group5_task(task_name):
        return tasks.load_task(task_name)

    spec = g5.get_group5_spec(task_name)

    def _sig_spec(name: str) -> tasks.SignalSpec:
        dt, shape, mu, sd = _SIGNAL_DT_AND_SHAPE[name]
        if group5_stats is not None:
            if name == g5.PF_VOLTAGE_SIGNAL:
                mu, sd = float(group5_stats.pf_voltage_mean), float(group5_stats.pf_voltage_std)
            elif name == g5.GAS_VALVE_G5_SIGNAL:
                mu, sd = float(group5_stats.gas_valve_mean), float(group5_stats.gas_valve_std)
        return tasks.SignalSpec(name=name, dt=dt, values_shape=shape, mean=mu, std=sd)

    act_names = set(TOKAMARK_ACTUATOR_SLOTS_V3.keys())
    in_names: list[str] = []
    act_in_names: list[str] = []
    for sn in spec.history_signals:
        if sn in act_names:
            act_in_names.append(sn)
        else:
            in_names.append(sn)
    for sn in (*spec.future_response_signals, *spec.optional_future_signals):
        if sn not in in_names and sn not in act_names:
            in_names.append(sn)

    in_specs = tuple(_sig_spec(n) for n in in_names)
    act_specs = tuple(_sig_spec(n) for n in act_in_names)
    out_specs = (_sig_spec(spec.target_signal),)

    steps: dict[str, dict[str, int]] = {"input": {}, "actuator": {}, "output": {}}
    for s in in_specs:
        h_s = (
            spec.thomson_history_s
            if (spec.thomson_history_s is not None and s.name.startswith("thomson_scattering-"))
            else spec.history_s
        )
        steps["input"][s.name] = max(1, int(round(h_s / s.dt)))
    for s in act_specs:
        steps["actuator"][s.name] = max(1, int(round(spec.history_s / s.dt)))
    for s in out_specs:
        steps["output"][s.name] = int(spec.n_target_steps)

    return tasks.TaskSpec(
        name=spec.name,
        markovian=spec.markovian,
        input_length=float(spec.history_s),
        output_length=float(spec.output_s),
        delta=0.0,
        stride=float(spec.stride_s),
        inputs=in_specs,
        actuators=act_specs,
        outputs=out_specs,
        steps=steps,
    )


def compute_task_frame_geometry_v3(
    task: tasks.TaskSpec | str,
    history_s: float | None = None,
) -> TaskFrameGeometryV3:
    """Compute exact 5 ms frame layout ``(F_in, F_out, F_total)`` with zero 5x repeat hacks."""
    tname = task if isinstance(task, str) else task.name
    bw = tb_v3.BENCHMARK_WINDOWS.get(tname)
    dt_f = tb_v3.DT_FRAME_S

    if bw is not None:
        if bw.markovian:
            eff_in_s = bw.input_s
        elif history_s is not None:
            eff_in_s = float(history_s)
        else:
            eff_in_s = float(bw.default_history_frames) * dt_f
        f_in = max(1, int(round(eff_in_s / dt_f)))
        if bw.in_frame_only:
            return TaskFrameGeometryV3(
                task_name=tname,
                f_in=f_in,
                f_out=f_in,
                f_out_start=0,
                f_out_end=f_in,
                f_total=f_in,
                in_frame=True,
                inverse=False,
                history_s=f_in * dt_f,
            )
        f_out = bw.output_frames
        f_total = f_in + f_out
        return TaskFrameGeometryV3(
            task_name=tname,
            f_in=f_in,
            f_out=f_out,
            f_out_start=f_in,
            f_out_end=f_total,
            f_total=f_total,
            in_frame=False,
            inverse=bw.inverse,
            history_s=f_in * dt_f,
        )

    assert isinstance(task, tasks.TaskSpec)
    eff_in_s = (
        float(history_s) if (not task.markovian and history_s is not None) else float(task.input_length)
    )
    f_in = max(1, int(math.ceil((eff_in_s - 1e-9) / dt_f)))
    if float(task.delta) < 0.0:
        return TaskFrameGeometryV3(
            task_name=tname,
            f_in=f_in,
            f_out=1,
            f_out_start=0,
            f_out_end=1,
            f_total=f_in,
            in_frame=True,
            inverse=False,
            history_s=f_in * dt_f,
        )
    f_out = max(1, int(math.ceil((float(task.output_length) - 1e-9) / dt_f)))
    return TaskFrameGeometryV3(
        task_name=tname,
        f_in=f_in,
        f_out=f_out,
        f_out_start=f_in,
        f_out_end=f_in + f_out,
        f_total=f_in + f_out,
        in_frame=False,
        inverse=False,
        history_s=f_in * dt_f,
    )


def task_active_modalities_v3(
    task: tasks.TaskSpec,
    canonical_order: Sequence[str] | None = None,
) -> tuple[str, ...]:
    """Return active v3 modality names for ``task`` in canonical checkpoint order."""
    used: set[str] = set()
    for s in (*task.inputs, *task.outputs):
        if s.name not in SIGNAL_TO_MODALITY_V3:
            raise KeyError(f"Task {task.name}: signal {s.name!r} has no v3 modality mapping")
        used.add(SIGNAL_TO_MODALITY_V3[s.name])
    order = (
        tuple(str(m) for m in canonical_order)
        if canonical_order is not None
        else tuple(m.name for m in dv3.CANONICAL_MODALITIES_V3)
    )
    return tuple(m for m in order if m in used)


# ---------------------------------------------------------------------------
# Exact 5 ms TokaMark-Legal & Group-5-Legal Actuator Tensor Builder
# ---------------------------------------------------------------------------


def load_actuator_mu_sd_v3(
    stats_path: Path | str | None = DEFAULT_ACTUATOR_STATS_PATH,
) -> tuple[np.ndarray, np.ndarray]:
    """Load ``(mu_54, sd_54)`` float64 arrays from ``actuator_stats_v3.npz`` (or fallback zeros/ones)."""
    if stats_path is not None and Path(stats_path).is_file():
        st = act_v3.ActuatorStatsV3.load(stats_path)
        return np.asarray(st.mu, dtype=np.float64), np.asarray(st.sd, dtype=np.float64)
    return np.zeros(act_v3.D_ACT, dtype=np.float64), np.ones(act_v3.D_ACT, dtype=np.float64)


def build_tokamark_actuator_tensor_v3(
    actuators_dict: Mapping[str, Tensor],
    task: tasks.TaskSpec,
    *,
    f_in: int,
    f_total: int,
    mu_54: Tensor,
    sd_54: Tensor,
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    return_subframe: bool = False,
    history_s: float | None = None,
    inverse_zero_future_target: bool = False,
) -> tuple[Tensor, Tensor | None]:
    """Build exact 5 ms ``(B, F_total, 108)`` actuator tensor strictly from ``task.actuators``.

    Zeroes all non-task actuator values AND validity flags. For Group 5 inverse tasks
    (``inverse_zero_future_target=True``), populates ONLY history frames ``0..f_in-1`` and
    strictly zeroes all future frames ``f_in..f_total-1`` for target/leaking actuators!
    """
    acts_108 = torch.zeros((batch_size, f_total, dv3.ACTUATOR_DIM), device=device, dtype=dtype)
    subframe_feat: Tensor | None = (
        torch.zeros(
            (batch_size, f_total, _SUBFRAME_BINS_V3 * 2 * _N_COMPACT_ACT),
            device=device,
            dtype=dtype,
        )
        if return_subframe
        else None
    )
    if not task.actuators:
        return acts_108, subframe_feat

    eff_in_s = (
        float(history_s)
        if (not task.markovian and history_s is not None)
        else float(task.input_length)
    )
    dt_f = tb_v3.DT_FRAME_S

    for s in task.actuators:
        if s.name not in actuators_dict:
            continue
        slots = TOKAMARK_ACTUATOR_SLOTS_V3.get(s.name)
        if slots is None:
            raise KeyError(f"Actuator signal {s.name!r} has no Actuators v3 slot mapping")

        x = actuators_dict[s.name]  # (B, C, T_act)
        spf = max(1, int(round(dt_f / float(s.dt))))  # 20 @ 4 kHz
        n_hist = int(round(eff_in_s / float(s.dt)))
        t_act = int(x.shape[-1])
        total_buf = f_total * spf

        if inverse_zero_future_target:
            # History-only actuators occupy frames [0..f_in-1], future frames strictly NaN -> 0
            hist_buf_len = f_in * spf
            start_samp = max(0, hist_buf_len - t_act)
            take_len = min(t_act, hist_buf_len)
            x_use = x[..., -take_len:]
        else:
            start_samp = f_in * spf - n_hist
            if start_samp < 0:
                trim = -start_samp
                x_use = x[..., trim:]
                start_samp = 0
                take_len = min(int(x_use.shape[-1]), total_buf)
                x_use = x_use[..., :take_len]
            else:
                take_len = min(t_act, total_buf - start_samp)
                x_use = x[..., :take_len]

        n_ch = int(s.values_shape[0])
        if len(slots) != n_ch:
            raise ValueError(f"Actuator {s.name}: expected {len(slots)} channels, got {n_ch}")

        buf = torch.full(
            (batch_size, n_ch, total_buf), float("nan"), device=device, dtype=torch.float32
        )
        if take_len > 0:
            buf[:, :, start_samp : start_samp + take_len] = x_use.to(
                device=device, dtype=torch.float32
            )
        buf_f = buf.reshape(batch_size, n_ch, f_total, spf)

        fin = torch.isfinite(buf_f)
        cnt = fin.sum(dim=-1)
        has = cnt > 0
        frame_mean = torch.where(fin, buf_f, torch.zeros_like(buf_f)).sum(dim=-1) / cnt.clamp_min(
            1
        ).to(torch.float32)

        slot_idx = torch.tensor(slots, device=device, dtype=torch.long)
        mu_s = mu_54[slot_idx].view(1, n_ch, 1).to(device=device, dtype=torch.float32)
        sd_s = sd_54[slot_idx].clamp_min(1e-12).view(1, n_ch, 1).to(
            device=device, dtype=torch.float32
        )
        normed = torch.where(has, (frame_mean - mu_s) / sd_s, torch.zeros_like(frame_mean))
        valid_f = has.to(dtype)

        for c_i, sl in enumerate(slots):
            acts_108[:, :, sl] = normed[:, c_i, :].to(dtype)
            acts_108[:, :, act_v3.D_ACT + sl] = valid_f[:, c_i, :]

        if subframe_feat is not None:
            sub_len = max(1, spf // _SUBFRAME_BINS_V3)
            n_sub = min(_SUBFRAME_BINS_V3, spf // sub_len)
            buf_sub = buf_f[:, :, :, : n_sub * sub_len].reshape(
                batch_size, n_ch, f_total, n_sub, sub_len
            )
            fin_sub = torch.isfinite(buf_sub)
            cnt_sub = fin_sub.sum(dim=-1)
            has_sub = cnt_sub > 0
            mean_sub = torch.where(fin_sub, buf_sub, torch.zeros_like(buf_sub)).sum(
                dim=-1
            ) / cnt_sub.clamp_min(1).to(torch.float32)
            norm_sub = torch.where(
                has_sub,
                (mean_sub - mu_s.unsqueeze(-1)) / sd_s.unsqueeze(-1),
                torch.zeros_like(mean_sub),
            )
            val_sub = has_sub.to(dtype)
            for c_i, sl in enumerate(slots):
                comp = _SLOT_TO_COMPACT.get(sl)
                if comp is None:
                    continue
                base = comp * 2 * _SUBFRAME_BINS_V3
                subframe_feat[:, :, base : base + n_sub] = norm_sub[:, c_i, :, :].to(dtype)
                subframe_feat[
                    :, :, base + _SUBFRAME_BINS_V3 : base + _SUBFRAME_BINS_V3 + n_sub
                ] = val_sub[:, c_i, :, :]

    if inverse_zero_future_target and f_in < f_total:
        acts_108[:, f_in:, :] = 0.0
        if subframe_feat is not None:
            subframe_feat[:, f_in:, :] = 0.0

    return acts_108, subframe_feat


# ---------------------------------------------------------------------------
# LoRA & 5 ms Continuous Adapters / Token-EV / Hybrid Readout Heads (Mode 2)
# ---------------------------------------------------------------------------


def _zero_linear(linear: nn.Linear) -> nn.Linear:
    nn.init.zeros_(linear.weight)
    if linear.bias is not None:
        nn.init.zeros_(linear.bias)
    return linear


class LoRALinearV3(nn.Module):
    """Zero-init low-rank adapter wrapping a frozen ``nn.Linear``."""

    def __init__(
        self,
        base: nn.Linear,
        rank: int = 32,
        alpha: float = 64.0,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError(f"LoRA rank must be > 0, got {rank}")
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = float(alpha) / float(self.rank)
        self.drop = nn.Dropout(float(dropout)) if float(dropout) > 0.0 else nn.Identity()
        self.lora_A = nn.Parameter(
            torch.empty(self.rank, base.in_features, dtype=base.weight.dtype, device=base.weight.device)
        )
        self.lora_B = nn.Parameter(
            torch.zeros(base.out_features, self.rank, dtype=base.weight.dtype, device=base.weight.device)
        )
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    @property
    def weight(self) -> Tensor:
        return self.base.weight

    @property
    def bias(self) -> Tensor | None:
        return self.base.bias

    def forward(self, x: Tensor) -> Tensor:
        return self.base(x) + F.linear(F.linear(self.drop(x), self.lora_A), self.lora_B) * self.scaling


def apply_lora_to_ignite_v3(
    model: dv3.IGNITEv3Model,
    *,
    rank: int = 32,
    alpha: float = 64.0,
    dropout: float = 0.05,
    train_heads: bool = True,
) -> None:
    """Freeze base weights, wrap attention/FFN/act_cross linears with LoRA, keep ``out_norm`` trainable."""
    for p in model.parameters():
        p.requires_grad_(False)
    for blk in model.blocks:
        blk.spatial.qkv = LoRALinearV3(blk.spatial.qkv, rank=rank, alpha=alpha, dropout=dropout)  # type: ignore[assignment]
        blk.spatial.proj = LoRALinearV3(blk.spatial.proj, rank=rank, alpha=alpha, dropout=dropout)  # type: ignore[assignment]
        blk.temporal.qkv = LoRALinearV3(blk.temporal.qkv, rank=rank, alpha=alpha, dropout=dropout)  # type: ignore[assignment]
        blk.temporal.proj = LoRALinearV3(blk.temporal.proj, rank=rank, alpha=alpha, dropout=dropout)  # type: ignore[assignment]
        blk.ffn.net[0] = LoRALinearV3(blk.ffn.net[0], rank=rank, alpha=alpha, dropout=dropout)  # type: ignore[arg-type]
        blk.ffn.net[3] = LoRALinearV3(blk.ffn.net[3], rank=rank, alpha=alpha, dropout=dropout)  # type: ignore[arg-type]
    if model.act_cross is not None:
        model.act_cross.q = LoRALinearV3(model.act_cross.q, rank=rank, alpha=alpha, dropout=dropout)  # type: ignore[assignment]
        model.act_cross.kv = LoRALinearV3(model.act_cross.kv, rank=rank, alpha=alpha, dropout=dropout)  # type: ignore[assignment]
        model.act_cross.o = LoRALinearV3(model.act_cross.o, rank=rank, alpha=alpha, dropout=dropout)  # type: ignore[assignment]
    for p in model.out_norm.parameters():
        p.requires_grad_(True)
    if train_heads:
        for p in model.tok.heads.parameters():
            p.requires_grad_(True)


class _FastTS5msInputAdapter(nn.Module):
    """Zero-init 5 ms adapter mapping 50 kHz ``(B, C, T_in)`` -> ``(B, F, 10, d_model)``."""

    def __init__(self, sig_spec: tasks.SignalSpec, n_frames: int, d_model: int) -> None:
        super().__init__()
        self.sig_name = sig_spec.name
        self.n_ch = int(sig_spec.values_shape[0])
        self.n_frames = int(n_frames)
        self.spf = _FASTTS_SPF_5MS  # 250
        self.n_tok = _FASTTS_N_TOK_5MS  # 10
        self.samp_per_tok = self.spf // self.n_tok  # 25
        self.proj = _zero_linear(nn.Linear(2 * self.n_ch * self.samp_per_tok, d_model))

    def forward(self, x_std: Tensor, n_frames: int | None = None) -> Tensor:
        nf = self.n_frames if n_frames is None else int(n_frames)
        b = int(x_std.shape[0])
        t_in = int(x_std.shape[-1])
        total = nf * self.spf
        if t_in > total:
            x_std = x_std[..., -total:]
            t_in = total
        buf = torch.full((b, self.n_ch, total), float("nan"), device=x_std.device, dtype=torch.float32)
        buf[..., total - t_in :] = x_std.float()
        valid = torch.isfinite(buf)
        vals = torch.where(valid, buf, torch.zeros_like(buf))
        v_tok = vals.reshape(b, self.n_ch, nf, self.n_tok, self.samp_per_tok).permute(0, 2, 3, 1, 4)
        m_tok = valid.float().reshape(b, self.n_ch, nf, self.n_tok, self.samp_per_tok).permute(0, 2, 3, 1, 4)
        feats = torch.cat([v_tok.reshape(b, nf, self.n_tok, -1), m_tok.reshape(b, nf, self.n_tok, -1)], dim=-1)
        return self.proj(feats.to(self.proj.weight.dtype))


class _Mirnov5msInputAdapter(nn.Module):
    """Zero-init 5 ms adapter mapping TokaMark ``(B, 3, 256, T_in)`` -> ``(B, F, 64, d_model)``."""

    def __init__(self, sig_spec: tasks.SignalSpec, n_frames: int, d_model: int) -> None:
        super().__init__()
        self.sig_name = sig_spec.name
        self.n_frames = int(n_frames)
        self.n_freq_patch = 64
        self.patch_f = 4
        self.n_ch = 3
        self.proj = _zero_linear(nn.Linear(3 * self.n_ch * self.patch_f, d_model))

    def forward(self, x_phys: Tensor, n_frames: int | None = None) -> Tensor:
        nf = self.n_frames if n_frames is None else int(n_frames)
        b, c, f_bins, t_in = x_phys.shape
        valid = torch.isfinite(x_phys)
        x_safe = torch.where(valid, x_phys.float().clamp_min(0.0), torch.zeros_like(x_phys, dtype=torch.float32))
        feat = torch.where(valid, (torch.log10(x_safe + 1e-12) + 8.0) / 4.0, torch.zeros_like(x_safe))
        # Resample time axis cleanly onto exact nf bins (1 patch_t per 5 ms frame)
        feat_r = F.adaptive_avg_pool2d(feat.reshape(b * c, f_bins, t_in), (f_bins, nf)).reshape(
            b, c, self.n_freq_patch, self.patch_f, nf
        )
        max_r = F.adaptive_max_pool2d(
            torch.where(valid, feat, torch.full_like(feat, -1e4)).reshape(b * c, f_bins, t_in),
            (f_bins, nf),
        ).reshape(b, c, self.n_freq_patch, self.patch_f, nf)
        frac_r = F.adaptive_avg_pool2d(valid.float().reshape(b * c, f_bins, t_in), (f_bins, nf)).reshape(
            b, c, self.n_freq_patch, self.patch_f, nf
        )
        max_r = torch.where(frac_r > 0.0, max_r, torch.zeros_like(max_r))

        def _pack(z: Tensor) -> Tensor:
            # (B, 3, 64, 4, nf) -> (B, nf, 64, 12)
            return z.permute(0, 4, 2, 1, 3).reshape(b, nf, self.n_freq_patch, c * self.patch_f)

        tok_feats = torch.cat([_pack(feat_r), _pack(max_r), _pack(frac_r)], dim=-1)
        return self.proj(tok_feats.to(self.proj.weight.dtype))


class _MagneticsSlow5msInputAdapter(nn.Module):
    """Zero-init 5 ms adapter mapping allowed ``magnetics_slow`` signals -> ``(B, F, 140, d_model)``."""

    def __init__(self, input_specs: Sequence[tasks.SignalSpec], d_model: int) -> None:
        super().__init__()
        self.n_tok = 140
        self.d_model = int(d_model)
        self.specs = tuple(input_specs)
        self.projs = nn.ModuleDict()
        for s in self.specs:
            _lo, _hi, _n_ch, k_t = MAGNETICS_SLOW_SLICES_V3[s.name]
            spf = max(1, int(round(tb_v3.DT_FRAME_S / float(s.dt))))
            self.projs[s.name] = _zero_linear(nn.Linear(2 * spf, k_t * d_model))

    def forward(
        self,
        inputs_std: Mapping[str, Tensor],
        batch_size: int,
        n_frames: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tensor:
        out = torch.zeros((batch_size, n_frames, self.n_tok, self.d_model), device=device, dtype=dtype)
        for s in self.specs:
            if s.name not in inputs_std:
                continue
            lo, hi, n_ch, k_t = MAGNETICS_SLOW_SLICES_V3[s.name]
            spf = max(1, int(round(tb_v3.DT_FRAME_S / float(s.dt))))
            x = inputs_std[s.name]  # (B, C, T)
            t_in = int(x.shape[-1])
            total = n_frames * spf
            if t_in > total:
                x = x[..., -total:]
                t_in = total
            buf = torch.full((batch_size, n_ch, total), float("nan"), device=device, dtype=torch.float32)
            buf[..., total - t_in :] = x.float()
            buf_f = buf.reshape(batch_size, n_ch, n_frames, spf).permute(0, 2, 1, 3)
            valid = torch.isfinite(buf_f)
            vals = torch.where(valid, buf_f, torch.zeros_like(buf_f))
            feats = torch.cat([vals, valid.float()], dim=-1)  # (B, F, C, 2*spf)
            proj = self.projs[s.name]
            y = proj(feats.to(proj.weight.dtype))
            out[:, :, lo:hi, :] = y.reshape(batch_size, n_frames, n_ch * k_t, self.d_model).to(dtype)
        return out


class _Thomson5msInputAdapter(nn.Module):
    """Zero-init 5 ms adapter mapping 120-ch Thomson ``(B, 120, T)`` -> ``(B, F, 32, d_model)``."""

    def __init__(self, sig_spec: tasks.SignalSpec, d_model: int) -> None:
        super().__init__()
        self.sig_name = sig_spec.name
        self.n_ch = int(sig_spec.values_shape[0])  # 120
        self.n_tok = 32
        self.d_model = int(d_model)
        self.hidden = 32
        self.spatial = nn.Linear(2 * self.n_ch, self.n_tok * self.hidden)
        self.temporal = _zero_linear(nn.Linear(self.hidden, d_model))

    def forward(self, x_std: Tensor, n_frames: int) -> Tensor:
        b = int(x_std.shape[0])
        t_in = int(x_std.shape[-1])
        if t_in > n_frames:
            x_std = x_std[..., -n_frames:]
            t_in = n_frames
        buf = torch.full((b, self.n_ch, n_frames), float("nan"), device=x_std.device, dtype=torch.float32)
        buf[..., n_frames - t_in :] = x_std.float()
        buf_f = buf.permute(0, 2, 1)  # (B, F, 120)
        valid = torch.isfinite(buf_f)
        vals = torch.where(valid, buf_f, torch.zeros_like(buf_f))
        feats = torch.cat([vals, valid.float()], dim=-1)  # (B, F, 240)
        h = self.spatial(feats.to(self.spatial.weight.dtype)).reshape(b, n_frames, self.n_tok, self.hidden)
        return self.temporal(h)


class _ActuatorsOut5msInputAdapter(nn.Module):
    """Zero-init 5 ms history adapter mapping allowed ``actuators_out`` signals -> ``(B, F, 18, d_model)``."""

    def __init__(self, act_specs: Sequence[tasks.SignalSpec], d_model: int) -> None:
        super().__init__()
        self.n_tok = 18
        self.d_model = int(d_model)
        self.specs = tuple(s for s in act_specs if s.name in ACTUATORS_OUT_SLICES_V3)
        self.projs = nn.ModuleDict()
        for s in self.specs:
            _lo, _hi, _n_ch, k_t = ACTUATORS_OUT_SLICES_V3[s.name]
            spf = max(1, int(round(tb_v3.DT_FRAME_S / float(s.dt))))
            self.projs[s.name] = _zero_linear(nn.Linear(2 * spf, k_t * d_model))

    def forward(
        self,
        act_std: Mapping[str, Tensor],
        batch_size: int,
        n_frames: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tensor:
        out = torch.zeros((batch_size, n_frames, self.n_tok, self.d_model), device=device, dtype=dtype)
        for s in self.specs:
            if s.name not in act_std:
                continue
            lo, hi, n_ch, k_t = ACTUATORS_OUT_SLICES_V3[s.name]
            spf = max(1, int(round(tb_v3.DT_FRAME_S / float(s.dt))))
            x = act_std[s.name].reshape(batch_size, n_ch, -1)
            t_in = int(x.shape[-1])
            total = n_frames * spf
            if t_in > total:
                x = x[..., -total:]
                t_in = total
            buf = torch.full((batch_size, n_ch, total), float("nan"), device=device, dtype=torch.float32)
            buf[..., total - t_in :] = x.float()
            buf_f = buf.reshape(batch_size, n_ch, n_frames, spf).permute(0, 2, 1, 3)
            valid = torch.isfinite(buf_f)
            vals = torch.where(valid, buf_f, torch.zeros_like(buf_f))
            feats = torch.cat([vals, valid.float()], dim=-1)  # (B, F, C, 2*spf)
            proj = self.projs[s.name]
            y = proj(feats.to(proj.weight.dtype))
            out[:, :, lo:hi, :] = y.reshape(batch_size, n_frames, n_ch * k_t, self.d_model).to(dtype)
        return out


class _EFITShape5msInputAdapter(nn.Module):
    """Zero-init 5 ms adapter mapping optional LCFS/psi ``(B, *shape, T)`` -> ``(B, F, 80, d_model)``."""

    def __init__(self, input_specs: Sequence[tasks.SignalSpec], d_model: int) -> None:
        super().__init__()
        self.n_tok = 80
        self.d_model = int(d_model)
        self.specs = tuple(input_specs)
        self.projs = nn.ModuleDict()
        for s in self.specs:
            lo, hi = EFIT_SHAPE_SLICES_V3[s.name]
            flat_in = int(np.prod(s.values_shape))
            self.projs[s.name] = nn.Sequential(
                nn.Linear(2 * flat_in, 256),
                nn.GELU(),
                _zero_linear(nn.Linear(256, (hi - lo) * d_model)),
            )

    def forward(
        self,
        inputs_std: Mapping[str, Tensor],
        batch_size: int,
        n_frames: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tensor:
        out = torch.zeros((batch_size, n_frames, self.n_tok, self.d_model), device=device, dtype=dtype)
        for s in self.specs:
            if s.name not in inputs_std:
                continue
            lo, hi = EFIT_SHAPE_SLICES_V3[s.name]
            flat_in = int(np.prod(s.values_shape))
            x = inputs_std[s.name].reshape(batch_size, flat_in, -1)
            t_in = int(x.shape[-1])
            if t_in > n_frames:
                x = x[..., -n_frames:]
                t_in = n_frames
            buf = torch.full((batch_size, flat_in, n_frames), float("nan"), device=device, dtype=torch.float32)
            buf[..., n_frames - t_in :] = x.float()
            buf_f = buf.permute(0, 2, 1)
            valid = torch.isfinite(buf_f)
            feats = torch.cat([torch.where(valid, buf_f, torch.zeros_like(buf_f)), valid.float()], dim=-1)
            proj = self.projs[s.name]
            y = proj(feats.to(proj[0].weight.dtype)).reshape(batch_size, n_frames, hi - lo, self.d_model)
            out[:, :, lo:hi, :] = y.to(dtype)
        return out


class _SignalReadoutHeadV3(nn.Module):
    """Exact 5 ms readout head decoding target modality tokens -> ``(B, *values_shape, T_out)``."""

    def __init__(
        self,
        spec: tasks.SignalSpec,
        modality: str,
        d_model: int,
        geom: TaskFrameGeometryV3,
        t_out: int,
    ) -> None:
        super().__init__()
        self.spec = spec
        self.modality = modality
        self.d_model = int(d_model)
        self.geom = geom
        self.t_out = int(t_out)
        self.f_out = int(geom.f_out)
        self.t_per_frame = self.t_out // self.f_out if (self.t_out % self.f_out == 0) else None

        if modality in ("efit_scalars", "magnetics_slow", "actuators_out"):
            slices = (
                EFIT_SCALAR_SLICES_V3
                if modality == "efit_scalars"
                else (
                    MAGNETICS_SLOW_SLICES_V3
                    if modality == "magnetics_slow"
                    else ACTUATORS_OUT_SLICES_V3
                )
            )
            lo, hi, n_ch, k_t = slices[spec.name]
            self.tok_lo, self.tok_hi, self.n_ch, self.k_t = lo, hi, n_ch, k_t
            self.kind = "channel_tokens"
            assert self.t_per_frame is not None, f"t_out={t_out} not divisible by f_out={self.f_out}"
            self.norm = nn.LayerNorm(k_t * d_model)
            self.proj = nn.Linear(k_t * d_model, self.t_per_frame)
        elif modality == "efit_shape_psi":
            lo, hi = EFIT_SHAPE_SLICES_V3[spec.name]
            self.tok_lo, self.tok_hi = lo, hi
            self.n_tok_slice = hi - lo
            self.out_flat = int(np.prod(spec.values_shape))
            assert self.t_per_frame is not None
            self.kind = "slice_bottleneck"
            self.norm = nn.LayerNorm(d_model)
            self.tok_proj = nn.Linear(d_model, 64)
            self.out_proj = nn.Linear(self.n_tok_slice * 64, self.out_flat * self.t_per_frame)
        elif modality in ("thomson_te", "thomson_ne"):
            self.tok_lo, self.tok_hi = 0, 32
            self.n_tok_slice = 32
            self.out_flat = int(np.prod(spec.values_shape))
            assert self.t_per_frame is not None
            self.kind = "slice_bottleneck"
            self.norm = nn.LayerNorm(d_model)
            self.tok_proj = nn.Linear(d_model, 64)
            self.out_proj = nn.Linear(self.n_tok_slice * 64, self.out_flat * self.t_per_frame)
        elif modality in ("dalpha", "sxr_lower", "sxr_upper"):
            self.n_ch = int(spec.values_shape[0])
            self.n_tok_slice = _FASTTS_N_TOK_5MS  # 10
            self.samp_per_tok = _FASTTS_SPF_5MS // _FASTTS_N_TOK_5MS  # 25
            self.kind = "fastts_tokens"
            self.norm = nn.LayerNorm(d_model)
            self.proj = nn.Linear(d_model, self.n_ch * self.samp_per_tok)
        elif modality in ("mirnov_cc", "mirnov_omv"):
            self.n_ch = 3
            self.n_freq_patch = 64
            self.patch_f = 4
            self.cols_per_frame = 5  # 20 frames * 5 = 100 -> linear interp to exact T_out=98
            self.kind = "mirnov_tokens"
            self.norm = nn.LayerNorm(d_model)
            self.proj = nn.Linear(d_model, self.n_ch * self.patch_f * self.cols_per_frame)
        else:
            raise ValueError(f"Unsupported output modality {modality!r}")

    def forward(self, h_mod: Tensor) -> Tensor:
        b = int(h_mod.shape[0])
        if self.kind == "channel_tokens":
            h_s = h_mod[:, :, self.tok_lo : self.tok_hi, :]
            h_s = h_s.reshape(b, self.f_out, self.n_ch, self.k_t * self.d_model)
            y = self.proj(self.norm(h_s)).float()
            y = y.permute(0, 2, 1, 3).reshape(b, self.n_ch, self.f_out * int(self.t_per_frame))
            return y[..., : self.t_out].reshape(b, *self.spec.values_shape, self.t_out)

        if self.kind == "slice_bottleneck":
            h_s = h_mod[:, :, self.tok_lo : self.tok_hi, :]
            z = self.tok_proj(self.norm(h_s)).reshape(b, self.f_out, -1)
            y = self.out_proj(z).float().reshape(b, self.f_out, self.out_flat, int(self.t_per_frame))
            y = y.permute(0, 2, 1, 3).reshape(b, self.out_flat, self.f_out * int(self.t_per_frame))
            return y[..., : self.t_out].reshape(b, *self.spec.values_shape, self.t_out)

        if self.kind == "fastts_tokens":
            y = self.proj(self.norm(h_mod)).float()
            y = y.reshape(b, self.f_out, self.n_tok_slice, self.n_ch, self.samp_per_tok)
            y = y.permute(0, 3, 1, 2, 4).reshape(b, self.n_ch, self.f_out * _FASTTS_SPF_5MS)
            return y[..., : self.t_out]

        if self.kind == "mirnov_tokens":
            y = self.proj(self.norm(h_mod)).float()
            y = y.reshape(
                b, self.f_out, self.n_freq_patch, self.n_ch, self.patch_f, self.cols_per_frame
            )
            y = y.permute(0, 3, 2, 4, 1, 5).reshape(
                b, self.n_ch, self.n_freq_patch * self.patch_f, self.f_out * self.cols_per_frame
            )
            if y.shape[-1] != self.t_out:
                y = F.interpolate(
                    y.reshape(b * self.n_ch, 256, -1),
                    size=self.t_out,
                    mode="linear",
                    align_corners=False,
                ).reshape(b, self.n_ch, 256, self.t_out)
            return y

        raise RuntimeError(f"Unhandled readout kind {self.kind!r}")


class _TokenExpectedValueHeadV3(nn.Module):
    """Differentiable token-path expected-value readout from pretrained ordered-256 logits.

    Computes ``probs = logits[..., :256].softmax(-1)`` -> expected bin values
    ``e_val = (probs * bin_centres).sum(-1)`` -> affine/DCT/PCA projection to TokaMark
    standardized units ``(B, *values_shape, T_out)``.
    """

    def __init__(
        self,
        spec: tasks.SignalSpec,
        modality: str,
        geom: TaskFrameGeometryV3,
        t_out: int,
        *,
        bin_centres: Tensor | None = None,
    ) -> None:
        super().__init__()
        self.spec = spec
        self.modality = modality
        self.f_out = int(geom.f_out)
        self.t_out = int(t_out)
        self.t_per_frame = self.t_out // self.f_out if (self.t_out % self.f_out == 0) else 1

        if modality in ("efit_scalars", "magnetics_slow", "actuators_out"):
            slices = (
                EFIT_SCALAR_SLICES_V3
                if modality == "efit_scalars"
                else (
                    MAGNETICS_SLOW_SLICES_V3
                    if modality == "magnetics_slow"
                    else ACTUATORS_OUT_SLICES_V3
                )
            )
            lo, hi, n_ch, k_t = slices[spec.name]
            self.tok_lo, self.tok_hi, self.n_ch, self.k_t = lo, hi, n_ch, k_t
            self.kind = "channel_dct"
            # Differentiable inverse-DCT basis (k_t, t_per_frame) initialized to exact ortho IDCT
            idct_mat = scipy.fft.idct(
                np.eye(self.t_per_frame, dtype=np.float32)[:k_t],
                type=2,
                norm="ortho",
                axis=1,
            ) * math.sqrt(float(self.t_per_frame))
            self.idct_w = nn.Parameter(torch.from_numpy(idct_mat.astype(np.float32)))
            self.scale = nn.Parameter(torch.ones(n_ch, 1))
            self.bias = nn.Parameter(torch.zeros(n_ch, 1))
        elif modality in ("efit_shape_psi", "thomson_te", "thomson_ne"):
            if modality == "efit_shape_psi":
                lo, hi = EFIT_SHAPE_SLICES_V3[spec.name]
            else:
                lo, hi = 0, 32
            self.tok_lo, self.tok_hi = lo, hi
            self.n_comp = hi - lo
            self.out_flat = int(np.prod(spec.values_shape))
            self.kind = "pca_linear"
            self.proj = nn.Linear(self.n_comp, self.out_flat * self.t_per_frame)
        else:
            raise ValueError(f"TokenExpectedValueHeadV3 only supports ordered modalities, got {modality!r}")

        n_slice = self.tok_hi - self.tok_lo
        if bin_centres is not None:
            centres = bin_centres[self.tok_lo : self.tok_hi, : dv3.ORDERED_N_BINS].float().clone()
        else:
            centres = torch.linspace(-4.0, 4.0, dv3.ORDERED_N_BINS).unsqueeze(0).expand(n_slice, -1).clone()
        self.register_buffer("bin_centres", centres, persistent=True)

    def forward(self, mod_logits: Tensor) -> Tensor:
        """``mod_logits: (B, F_out, n_tok_mod, 257)`` -> ``(B, *values_shape, T_out)``."""
        b = int(mod_logits.shape[0])
        sl_logits = mod_logits[:, :, self.tok_lo : self.tok_hi, : dv3.ORDERED_N_BINS].float()
        probs = sl_logits.softmax(dim=-1)
        e_val = (probs * self.bin_centres.view(1, 1, -1, dv3.ORDERED_N_BINS)).sum(dim=-1)

        if self.kind == "channel_dct":
            e_ch = e_val.reshape(b, self.f_out, self.n_ch, self.k_t)
            y = torch.einsum("bfck,kt->bfct", e_ch, self.idct_w)
            y = y.permute(0, 2, 1, 3).reshape(b, self.n_ch, self.f_out * self.t_per_frame)
            y = y * self.scale.unsqueeze(0) + self.bias.unsqueeze(0)
            return y[..., : self.t_out].reshape(b, *self.spec.values_shape, self.t_out)

        y = self.proj(e_val)  # (B, F_out, out_flat * t_per_frame)
        y = y.reshape(b, self.f_out, self.out_flat, self.t_per_frame)
        y = y.permute(0, 2, 1, 3).reshape(b, self.out_flat, self.f_out * self.t_per_frame)
        return y[..., : self.t_out].reshape(b, *self.spec.values_shape, self.t_out)


# ---------------------------------------------------------------------------
# Pluggable v3 Codec Interface (supports real v3 codecs AND lightweight mocks)
# ---------------------------------------------------------------------------


class V3CodecAdapter:
    """Bridge between raw TokaMark/Group-5 physical arrays and v3 5 ms token codes/soft weights.

    Automatically loads:
    - ``FixedCodecBundleV3`` (6 ordered-256 soft groups: ``efit_scalars``, ``efit_shape_psi``,
      ``thomson_te``, ``thomson_ne``, ``magnetics_slow``, ``actuators_out``)
    - ``FastTS5msCodec`` (``dalpha``, ``sxr_upper``, ``sxr_lower``) + ``v1_stats`` + SXR liveness
    - ``Mirnov5msSpectroCodec`` (``mirnov_omv``, ``mirnov_cc``) + ``mirnov_norm_stats_v3`` +
      bidirectional ``tokamark_4_5_to_v3_stft`` / ``v3_stft_to_tokamark_4_5`` converters.
    """

    def __init__(
        self,
        codecs_dir: Path | str = DEFAULT_CODECS_DIR,
        *,
        device: str | torch.device = "cpu",
    ) -> None:
        self.codecs_dir = Path(codecs_dir)
        self.device = torch.device(device)
        self._fixed_bundle: Any = None
        self._fastts_codecs: dict[str, tuple[Any, Any]] = {}
        self._spectro_codecs: dict[str, tuple[Any, Any]] = {}
        self._mirnov_norm_stats: dict[str, Any] = {}
        self._fastts_dead_ch: dict[str, tuple[int, ...]] = {}
        self._v1_stats: dict[str, Any] = {}
        self._loaded = False

    def ensure_loaded(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        try:
            from . import fixed_codecs as fc_v3

            for cand in (self.codecs_dir / "fixed_codecs", self.codecs_dir):
                if (cand / "fixed_codecs_v3.json").is_file() and (cand / "fixed_codecs_v3.npz").is_file():
                    self._fixed_bundle = fc_v3.FixedCodecBundleV3.load(cand)
                    break
        except Exception:
            self._fixed_bundle = None

        try:
            from .. import transform

            st_p = tb_v3.CACHE_V1_DEFAULT / "stats.npz"
            if st_p.is_file():
                self._v1_stats = transform.load_stats(st_p)
        except Exception:
            self._v1_stats = {}

        try:
            from . import fastts_data_v3 as fv3
            from . import mirnov_data_v3 as mv3
            from . import phase_a_codecs as pa_v3

            for mod in tb_v3.FASTTS_MODALITIES:
                for fname in ("best.pt", "codec_best.pt", "codec_final.pt"):
                    ckpt_p = self.codecs_dir / mod / fname
                    if ckpt_p.is_file():
                        c_mod, c_cfg, _ = pa_v3.load_fastts_v3_checkpoint(ckpt_p, device=self.device)
                        c_mod.eval().requires_grad_(False)
                        self._fastts_codecs[mod] = (c_mod, c_cfg)
                        break
                try:
                    self._fastts_dead_ch[mod] = tuple(fv3.permanently_dead_channels_from_audit(mod))
                except Exception:
                    self._fastts_dead_ch[mod] = ()

            for mod in tb_v3.MIRNOV_MODALITIES:
                for fname in ("best.pt", "codec_best.pt", "codec_final.pt"):
                    ckpt_p = self.codecs_dir / mod / fname
                    if ckpt_p.is_file():
                        c_mod, c_cfg, _ = pa_v3.load_spectro_v3_checkpoint(ckpt_p, device=self.device)
                        c_mod.eval().requires_grad_(False)
                        self._spectro_codecs[mod] = (c_mod, c_cfg)
                        break

            if (self.codecs_dir / "mirnov_norm_stats_v3.npz").is_file() or (
                self.codecs_dir / "mirnov_norm_stats_v3.json"
            ).is_file():
                self._mirnov_norm_stats = mv3.load_mirnov_norm_stats(self.codecs_dir)
        except Exception:
            pass

    @staticmethod
    def _decode_flat_fsq(codec: Any, flat_codes: Tensor, device: torch.device, chunk: int = 256) -> np.ndarray:
        import warnings

        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=r".*torch\.jit\.script.*is deprecated.*",
                category=FutureWarning,
            )
            from ... import eval_dynamics as ev

        return ev.decode_flat_chunked(codec, flat_codes.long(), device, chunk=chunk)

    @torch.no_grad()
    def encode_window_inputs(
        self,
        inputs_phys: Mapping[str, np.ndarray],
        n_frames: int,
        *,
        active_modalities: Sequence[str],
        batch_size: int,
        device: torch.device,
        shot_ids: np.ndarray | Sequence[int] | None = None,
    ) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
        """Encode physical input arrays to ``(codes_dict, soft_hi_weight_dict)`` for ``n_frames``."""
        self.ensure_loaded()
        from .. import cache as mast_cache
        from .. import transform as mast_transform

        codes: dict[str, Tensor] = {}
        soft: dict[str, Tensor] = {}
        mod_map = {m.name: m for m in dv3.CANONICAL_MODALITIES_V3}
        win_dur_s = float(n_frames) * tb_v3.DT_FRAME_S

        for m_name in active_modalities:
            m = mod_map[m_name]
            # 1. Fixed ordered-256 soft modalities
            if self._fixed_bundle is not None and m_name in getattr(self._fixed_bundle, "codecs", {}):
                codec = self._fixed_bundle.codecs[m_name]
                if hasattr(codec, "encode_batch_physical"):
                    c_t, w_t = codec.encode_batch_physical(inputs_phys, n_frames=n_frames)
                    codes[m_name] = torch.as_tensor(c_t, device=device, dtype=torch.long)
                    if m.ordered_soft and w_t is not None:
                        soft[m_name] = torch.as_tensor(w_t, device=device, dtype=torch.float32)
                    continue
                if hasattr(codec, "encode_soft") and hasattr(codec, "signals"):
                    # Resolve exact per-signal ChannelStats stored inside this codec (falls back to v1_stats)
                    codec_stats: dict[str, Any] = {}
                    if hasattr(codec, "stats") and isinstance(codec.stats, Mapping):
                        codec_stats = dict(codec.stats)
                    elif hasattr(codec, "blocks"):
                        for blk in codec.blocks:
                            codec_stats[blk.spec.name] = blk.stats
                    codec_slices: Mapping[str, Any] = getattr(codec, "_slices", {})
                    withheld_slices: list[tuple[int, int]] = []
                    for spec in codec.signals:
                        if spec.name not in inputs_phys and spec.name in codec_slices:
                            sl = codec_slices[spec.name]
                            withheld_slices.append((int(sl[0]), int(sl[1])))

                    c_rows: list[Tensor] = []
                    w_rows: list[Tensor] = []
                    for bi in range(batch_size):
                        shot_data: dict[str, Any] = {}
                        for spec in codec.signals:
                            if spec.name not in inputs_phys:
                                shot_data[spec.name] = None
                                continue
                            phys = np.asarray(inputs_phys[spec.name][bi], dtype=np.float32)
                            st = codec_stats.get(spec.name, self._v1_stats.get(spec.name))
                            vals_m = (
                                mast_transform.to_model(phys, st).astype(np.float32)
                                if st is not None
                                else phys
                            )
                            # Right-align signals shorter than the history window (e.g., task_5-2 5ms Thomson in 150ms history!)
                            t_len = int(vals_m.shape[-1])
                            sig_dur_s = float(t_len) * float(spec.dt)
                            t0_sig = max(0.0, win_dur_s - sig_dur_s) if sig_dur_s < win_dur_s - 1e-6 else 0.0
                            shot_data[spec.name] = mast_cache.CachedSignal(
                                values=vals_m, t0=t0_sig, dt=float(spec.dt)
                            )
                        c_i, w_i, _present = codec.encode_soft(
                            shot_data,
                            window_t0=0.0,
                            n_live_frames=n_frames,
                            padded_frames=n_frames,
                            dt_frame=tb_v3.DT_FRAME_S,
                            weight_dtype=np.float32,
                        )
                        c_i = c_i[:n_frames].to(dtype=torch.long)
                        w_i = w_i[:n_frames].to(dtype=torch.float32)
                        # Distinguish withheld task channels ([MASK]=257) from observed-but-NaN sensors (256)
                        for lo_s, hi_s in withheld_slices:
                            c_i[:, lo_s:hi_s] = m.mask_id
                            w_i[:, lo_s:hi_s] = 0.0
                        c_rows.append(c_i)
                        w_rows.append(w_i)
                    codes[m_name] = torch.stack(c_rows, dim=0).to(device)
                    if m.ordered_soft:
                        soft[m_name] = torch.stack(w_rows, dim=0).to(device)
                    continue

            # 2. FastTS 50 kHz learned 5 ms codecs (dalpha, sxr_upper, sxr_lower)
            if m_name in self._fastts_codecs:
                from ... import data as ignite_data
                from . import fastts_data_v3 as fv3
                from . import frame_cache as fc_v3_mod

                sig_name, n_ch = fv3.FASTTS_SIGNALS[m_name]
                if sig_name in inputs_phys:
                    f_codec, f_cfg = self._fastts_codecs[m_name]
                    f_dev = next(f_codec.parameters()).device
                    phys = np.asarray(inputs_phys[sig_name], dtype=np.float32)  # (B, C, T)
                    t_in = int(phys.shape[-1])
                    total = n_frames * _FASTTS_SPF_5MS
                    if t_in > total:
                        phys = phys[..., -total:]
                    elif t_in < total:
                        pad = np.full((batch_size, n_ch, total - t_in), np.nan, dtype=np.float32)
                        phys = np.concatenate([pad, phys], axis=-1)

                    st = self._v1_stats.get(sig_name)
                    if st is not None:
                        flat_p = phys.transpose(1, 0, 2).reshape(n_ch, batch_size * total)
                        flat_z = mast_transform.to_model(flat_p, st)
                        z = flat_z.reshape(n_ch, batch_size, total).transpose(1, 0, 2)
                    else:
                        z = phys
                    fin = np.isfinite(z) & (np.abs(z) < 1e20)
                    z = np.where(fin, z, 0.0).astype(np.float32)
                    dead = self._fastts_dead_ch.get(m_name, ())
                    if dead:
                        z[:, list(dead), :] = 0.0
                        fin[:, list(dead), :] = False

                    z_f = z.reshape(batch_size, n_ch, n_frames, _FASTTS_SPF_5MS).transpose(0, 2, 1, 3)
                    fin_f = fin.reshape(batch_size, n_ch, n_frames, _FASTTS_SPF_5MS).transpose(0, 2, 1, 3)
                    frame_valid = fin_f.any(axis=(2, 3)).reshape(batch_size * n_frames)
                    z_flat = z_f.reshape(batch_size * n_frames, n_ch, _FASTTS_SPF_5MS)

                    c_flat = torch.full((batch_size * n_frames, m.n_tok), m.mask_id, dtype=torch.long, device=device)
                    valid_idx = np.flatnonzero(frame_valid)
                    if valid_idx.size > 0:
                        chunks_out: list[Tensor] = []
                        for lo in range(0, valid_idx.size, 256):
                            sel = valid_idx[lo : lo + 256]
                            x_t = torch.from_numpy(np.ascontiguousarray(z_flat[sel])).to(f_dev, dtype=torch.float32)
                            x_in = ignite_data.fastts_raw_window(x_t, f_cfg)
                            _, digits = f_codec.quantize(f_codec.encode(x_in))
                            chunks_out.append(fc_v3_mod.flatten_fsq_codes(digits, f_codec).to(device=device, dtype=torch.long))
                        c_flat[torch.from_numpy(valid_idx).to(device=device, dtype=torch.long)] = torch.cat(chunks_out, dim=0)
                    codes[m_name] = c_flat.reshape(batch_size, n_frames, m.n_tok)
                    continue

            # 3. Mirnov 500 kHz learned 5 ms codecs (mirnov_omv, mirnov_cc)
            if m_name in self._spectro_codecs:
                from . import frame_cache as fc_v3_mod
                from . import mirnov_data_v3 as mv3

                sig_name = (
                    "magnetics-b_field_pol_probe_omv_voltage"
                    if m_name == "mirnov_omv"
                    else "magnetics-b_field_tor_probe_cc_field"
                )
                if sig_name in inputs_phys:
                    s_codec, s_cfg = self._spectro_codecs[m_name]
                    s_dev = next(s_codec.parameters()).device
                    tm_pow = np.asarray(inputs_phys[sig_name], dtype=np.float32)  # (B, 3, 256, T_tm)
                    n_v3_cols = n_frames * _MIRNOV_COLS_5MS
                    specs_b = np.empty((batch_size, 3, 256, n_v3_cols), dtype=np.float32)
                    valid_b = np.zeros((batch_size, n_frames), dtype=bool)
                    for bi in range(batch_size):
                        sid = int(shot_ids[bi]) if shot_ids is not None else 25_000
                        arr_i = tm_pow[bi]
                        fin_i = np.isfinite(arr_i) & (arr_i >= 0.0)
                        if fin_i.any():
                            # Mirror healthy probe fill on mirnov_cc when 1-2 probes are absent
                            if m_name == "mirnov_cc":
                                ch_ok = fin_i.any(axis=(1, 2))
                                if ch_ok.any() and not ch_ok.all():
                                    arr_i = arr_i.copy()
                                    src_c = int(np.flatnonzero(ch_ok)[0])
                                    for ch in range(3):
                                        if not ch_ok[ch]:
                                            arr_i[ch] = arr_i[src_c]
                            sp_i = mv3.tokamark_4_5_to_v3_stft(
                                arr_i,
                                s_cfg,
                                modality=m_name,
                                shot_id=sid,
                                norm_stats=self._mirnov_norm_stats,
                                n_v3_frames=n_v3_cols,
                            ).astype(np.float32)
                            specs_b[bi] = sp_i
                            # Mark frame valid if corresponding TokaMark segment has any finite value
                            t_tm = arr_i.shape[-1]
                            fin_t = fin_i.any(axis=(0, 1))
                            f_edges = np.linspace(0, t_tm, n_frames + 1).round().astype(int)
                            for fi_k in range(n_frames):
                                lo_e, hi_e = f_edges[fi_k], max(f_edges[fi_k] + 1, f_edges[fi_k + 1])
                                valid_b[bi, fi_k] = bool(fin_t[lo_e : min(hi_e, t_tm)].any())
                        else:
                            specs_b[bi] = 0.0

                    sp_frames = specs_b.reshape(batch_size, 3, 256, n_frames, _MIRNOV_COLS_5MS).transpose(0, 3, 1, 2, 4)
                    sp_flat = sp_frames.reshape(batch_size * n_frames, 3, 256, _MIRNOV_COLS_5MS)
                    valid_idx = np.flatnonzero(valid_b.reshape(-1))
                    c_flat = torch.full((batch_size * n_frames, m.n_tok), m.mask_id, dtype=torch.long, device=device)
                    if valid_idx.size > 0:
                        chunks_out = []
                        for lo in range(0, valid_idx.size, 128):
                            sel = valid_idx[lo : lo + 128]
                            x_t = torch.from_numpy(np.ascontiguousarray(sp_flat[sel])).to(s_dev, dtype=torch.float32)
                            _, digits = s_codec.quantize(s_codec.encode(x_t))
                            chunks_out.append(fc_v3_mod.flatten_fsq_codes(digits, s_codec).to(device=device, dtype=torch.long))
                        c_flat[torch.from_numpy(valid_idx).to(device=device, dtype=torch.long)] = torch.cat(chunks_out, dim=0)
                    codes[m_name] = c_flat.reshape(batch_size, n_frames, m.n_tok)
                    continue

            # Fallback clean masking if a modality codec artifact is absent
            codes[m_name] = torch.full(
                (batch_size, n_frames, m.n_tok), m.mask_id, device=device, dtype=torch.long
            )
            if m.ordered_soft:
                soft[m_name] = torch.zeros(
                    (batch_size, n_frames, m.n_tok), device=device, dtype=torch.float32
                )
        return codes, soft

    @torch.no_grad()
    def decode_output_signals(
        self,
        task: tasks.TaskSpec,
        codes: Mapping[str, Tensor],
        *,
        f_out_start: int,
        f_out_end: int,
        ordered_probs: Mapping[str, Tensor] | None = None,
        shot_ids: np.ndarray | Sequence[int] | None = None,
    ) -> dict[str, np.ndarray]:
        """Decode ``codes`` (or ``ordered_probs`` when given) into physical-unit task targets."""
        self.ensure_loaded()
        from .. import transform as mast_transform

        out_phys: dict[str, np.ndarray] = {}
        n_out_f = int(f_out_end - f_out_start)
        ref = next(iter(codes.values()))
        b = int(ref.shape[0])

        fixed_mod_cache: dict[str, list[dict[str, np.ndarray]]] = {}
        for s in task.outputs:
            m_name = SIGNAL_TO_MODALITY_V3[s.name]
            t_out = task.n_out(s)
            decoded: np.ndarray | None = None
            if self._fixed_bundle is not None and m_name in getattr(self._fixed_bundle, "codecs", {}):
                codec = self._fixed_bundle.codecs[m_name]
                if m_name not in fixed_mod_cache:
                    if ordered_probs is not None and m_name in ordered_probs and hasattr(codec, "decode_expected"):
                        p_slice = ordered_probs[m_name][:, f_out_start:f_out_end].detach().cpu()
                        fixed_mod_cache[m_name] = [
                            codec.decode_expected(p_slice[bi], n_frames=n_out_f, dt_frame=tb_v3.DT_FRAME_S)
                            for bi in range(b)
                        ]
                    elif hasattr(codec, "decode_codes"):
                        c_slice = codes[m_name][:, f_out_start:f_out_end].detach().cpu()
                        fixed_mod_cache[m_name] = [
                            codec.decode_codes(c_slice[bi], n_frames=n_out_f, dt_frame=tb_v3.DT_FRAME_S)
                            for bi in range(b)
                        ]
                if m_name in fixed_mod_cache and s.name in fixed_mod_cache[m_name][0]:
                    rows = [np.asarray(row[s.name], dtype=np.float32) for row in fixed_mod_cache[m_name]]
                    decoded = np.stack(rows, axis=0)
            elif m_name in self._fastts_codecs:
                f_codec, _f_cfg = self._fastts_codecs[m_name]
                f_dev = next(f_codec.parameters()).device
                c_slice = codes[m_name][:, f_out_start:f_out_end].reshape(b * n_out_f, -1).long()
                # Clamp any stray mask_id into valid codebook [0..999]
                c_slice = c_slice.clamp(0, 999)
                dec_std = self._decode_flat_fsq(f_codec, c_slice, f_dev, chunk=256)  # (B*f_out, C, 250)
                n_ch = int(dec_std.shape[1])
                dec_std = dec_std.reshape(b, n_out_f, n_ch, _FASTTS_SPF_5MS).transpose(0, 2, 1, 3).reshape(
                    b, n_ch, n_out_f * _FASTTS_SPF_5MS
                )
                st = self._v1_stats.get(s.name)
                if st is not None:
                    flat = dec_std.transpose(1, 0, 2).reshape(n_ch, b * n_out_f * _FASTTS_SPF_5MS)
                    phys = mast_transform.to_physical(flat, st).reshape(
                        n_ch, b, n_out_f * _FASTTS_SPF_5MS
                    ).transpose(1, 0, 2)
                    decoded = phys.astype(np.float32)
                else:
                    decoded = dec_std.astype(np.float32)
            elif m_name in self._spectro_codecs:
                from . import mirnov_data_v3 as mv3

                s_codec, s_cfg = self._spectro_codecs[m_name]
                s_dev = next(s_codec.parameters()).device
                c_slice = codes[m_name][:, f_out_start:f_out_end].reshape(b * n_out_f, -1).long().clamp(0, 999)
                dec_norm = self._decode_flat_fsq(s_codec, c_slice, s_dev, chunk=128)  # (B*f_out, 3, 256, 20)
                dec_norm = dec_norm.reshape(b, n_out_f, 3, 256, _MIRNOV_COLS_5MS).transpose(0, 2, 3, 1, 4).reshape(
                    b, 3, 256, n_out_f * _MIRNOV_COLS_5MS
                )
                rows_tm = []
                for bi in range(b):
                    sid = int(shot_ids[bi]) if shot_ids is not None else 25_000
                    tm_i = mv3.v3_stft_to_tokamark_4_5(
                        dec_norm[bi],
                        s_cfg,
                        modality=m_name,
                        shot_id=sid,
                        norm_stats=self._mirnov_norm_stats,
                        n_tm_frames=t_out,
                    )
                    rows_tm.append(np.maximum(tm_i, 0.0).astype(np.float32))
                decoded = np.stack(rows_tm, axis=0)

            if decoded is None:
                # Deterministic ordered-bin linear fallback if no codec bundle is present on disk
                if ordered_probs is not None and m_name in ordered_probs:
                    p_sl = ordered_probs[m_name][:, f_out_start:f_out_end].float()
                    grid = torch.linspace(-3.0, 3.0, dv3.ORDERED_N_BINS, device=p_sl.device)
                    val_z = (p_sl * grid.view(1, 1, 1, -1)).sum(dim=-1).mean(dim=-1)  # (B, f_out)
                else:
                    c_sl = codes[m_name][:, f_out_start:f_out_end].float()
                    val_z = ((c_sl / max(1.0, float(dv3.ORDERED_N_BINS - 1))) * 6.0 - 3.0).mean(dim=-1)
                val_phys = (val_z * float(s.std) + float(s.mean)).cpu().numpy()
                decoded = np.broadcast_to(
                    val_phys.reshape(b, *([1] * len(s.values_shape)), n_out_f),
                    (b, *s.values_shape, n_out_f),
                ).copy()
                if decoded.shape[-1] != t_out:
                    decoded = np.repeat(
                        decoded, max(1, int(math.ceil(t_out / max(1, n_out_f)))), axis=-1
                    )[..., :t_out]

            decoded = np.asarray(decoded, dtype=np.float32).reshape(b, *s.values_shape, -1)
            if decoded.shape[-1] > t_out:
                decoded = decoded[..., :t_out]
            elif decoded.shape[-1] < t_out:
                pad_n = t_out - decoded.shape[-1]
                decoded = np.concatenate(
                    [decoded, np.repeat(decoded[..., -1:], pad_n, axis=-1)], axis=-1
                )
            decoded = np.where(np.isfinite(decoded), decoded, np.float32(s.mean)).astype(np.float32)
            out_phys[s.name] = decoded
        return out_phys


# ---------------------------------------------------------------------------
# Mode 1 (--mode unified): Zero-Per-Task-Weights Pretrained World Model Eval
# ---------------------------------------------------------------------------


def _blind_to_targets_any(predict: Callable[[Any], dict[str, np.ndarray]]) -> Callable[[Any], dict[str, np.ndarray]]:
    """Replace ``batch.targets`` with NaNs of identical shape before calling ``predict``."""

    def blind(batch: Any) -> dict[str, np.ndarray]:
        nan_t = {
            name: np.full(a.shape, np.nan, dtype=a.dtype if a.dtype.kind == "f" else np.float32)
            for name, a in batch.targets.items()
        }
        return predict(dataclasses.replace(batch, targets=nan_t))

    return blind


def _score_batches_multi_k(
    task: tasks.TaskSpec,
    batches: Iterable[Any],
    predict_multi_fn: Callable[[Any], dict[str, dict[str, np.ndarray]]],
    out_dir: Path,
    *,
    keys: Sequence[str],
    group5_stats: g5.Group5TargetStats | None = None,
) -> dict[str, Any]:
    """Score multiple prediction variants (e.g. ``k=1,2,4,8,16`` and ``expected_value``) in ONE pass."""
    out_dir = paths.prepare_write_root(Path(out_dir))
    is_g5 = is_group5_task(task.name)

    if is_g5:
        accs: dict[str, Any] = {k: g5.Group5MetricsAccumulator(task=task.name) for k in keys}
    else:
        from tokamark.evaluator import WindowMetricsAccumulator

        accs = {k: WindowMetricsAccumulator(task=task.name) for k in keys}

    seen: set[tuple[int, int]] = set()
    t_start = time.monotonic()
    n_batches = 0
    for batch in batches:
        pairs = list(zip(batch.shot_ids.tolist(), batch.window_indices.tolist()))
        if len(set(pairs)) != len(pairs) or seen.intersection(pairs):
            raise ValueError(f"task {task.name}: duplicate (shot, window) pair delivered")
        seen.update(pairs)

        # Blind targets before calling predictor
        nan_t = {
            name: np.full(a.shape, np.nan, dtype=a.dtype if a.dtype.kind == "f" else np.float32)
            for name, a in batch.targets.items()
        }
        all_preds = predict_multi_fn(dataclasses.replace(batch, targets=nan_t))
        n = len(batch.shot_ids)
        for key in keys:
            preds_k = all_preds[key]
            acc = accs[key]
            for name, target in batch.targets.items():
                p = np.asarray(preds_k[name], dtype=np.float64)
                if p.shape != target.shape:
                    raise ValueError(f"{key}/{name}: pred shape {p.shape} != target {target.shape}")
                bad = np.isfinite(target) & ~np.isfinite(p)
                if bad.any():
                    raise ValueError(f"{key}/{name}: non-finite prediction on finite target")
                if is_g5:
                    acc.add_batch(
                        y_target=target.astype(np.float64),
                        y_pred=p,
                        shot_ids=batch.shot_ids,
                        window_indices=batch.window_indices,
                        feature_name=name,
                    )
                else:
                    acc.add_batch(
                        y_target=target.astype(np.float64).reshape(n, -1),
                        y_pred=p.reshape(n, -1),
                        shot_ids=batch.shot_ids,
                        window_indices=batch.window_indices,
                        feature_name=name,
                    )
        n_batches += 1
        if n_batches == 1 or n_batches % 10 == 0:
            elapsed = max(time.monotonic() - t_start, 1e-6)
            print(
                f"[benchmark_v3] {task.name}: batches={n_batches} windows={len(seen)} "
                f"({len(seen) / elapsed:.1f} win/s, elapsed={elapsed:.1f}s)",
                flush=True,
            )

    if not seen:
        raise ValueError(f"task {task.name}: no windows were scored")

    results: dict[str, Any] = {}
    for key in keys:
        sub_dir = out_dir / key
        if is_g5:
            assert group5_stats is not None, "group5_stats required to score Group 5 tasks"
            res = g5.compute_group5_metrics(task.name, accs[key], group5_stats, out_dir=sub_dir)
            per_shot_vals = res.per_shot["NRMSE"].dropna().to_numpy(dtype=np.float64)
            ci_lo, ci_hi = headroom_table.bootstrap_ci(per_shot_vals)
            results[key] = {
                "nrmse": float(res.task_nrmse),
                "ci_lo": float(ci_lo),
                "ci_hi": float(ci_hi),
                "n_shots": int(len(res.per_shot)),
                "n_windows": int(res.n_windows),
                "per_signal": [
                    {"feature_name": str(r.feature_name), "nrmse": float(r.NRMSE)}
                    for r in res.per_signal.itertuples(index=False)
                ],
                "per_component": [
                    {"feature_name": str(r.feature_name), "nrmse": float(r.NRMSE)}
                    for r in res.per_component.itertuples(index=False)
                ],
            }
        else:
            from tokamark.evaluator import aggregate_windows_metrics, compute_metrics

            table = compute_metrics(
                task=task.name,
                output_dir=sub_dir,
                window_metrics_accumulator=accs[key],
                save_shot_metrics=True,
                save_task_metrics=True,
            )
            task_nrmse = float(table.loc[task.name, "NRMSE_mean"])
            signals = table.drop(index=task.name)["NRMSE_mean"]
            _, shots_table, _ = aggregate_windows_metrics(accs[key].to_dataframe())
            per_shot_vals = shots_table["NRMSE"].dropna().to_numpy(dtype=np.float64)
            ci_lo, ci_hi = headroom_table.bootstrap_ci(per_shot_vals)
            results[key] = {
                "nrmse": task_nrmse,
                "ci_lo": float(ci_lo),
                "ci_hi": float(ci_hi),
                "n_shots": int(len(shots_table)),
                "n_windows": len(seen),
                "per_signal": [
                    {"feature_name": str(k_s), "nrmse": float(v_s)}
                    for k_s, v_s in signals.items()
                ],
            }
    return results


def evaluate_unified_v3(
    task_name: str,
    model: dv3.IGNITEv3Model,
    out_dir: Path | str,
    *,
    codec_adapter: V3CodecAdapter | None = None,
    actuator_stats_path: Path | str | None = DEFAULT_ACTUATOR_STATS_PATH,
    group5_stats: g5.Group5TargetStats | None = None,
    split: str = "val_report",
    allow_sealed_test: bool = False,
    sealed_test_log: Path | str = DEFAULT_SEALED_TEST_LOG,
    history_s: float | None = None,
    k_curve: Sequence[int] = DEFAULT_K_CURVE,
    temperature: float = 1.0,
    gumbel: float | Mapping[str, float] = 3.0,
    cfg_scale: float = 1.0,
    seed_base: int = 0,
    batch_size: int = 32,
    num_workers: int = 8,
    max_shots: int = 0,
    max_windows_per_shot: int = 0,
    device: str | torch.device = "auto",
    batches_override: Iterable[Any] | None = None,
    ckpt_path_label: str | None = None,
) -> dict[str, Any]:
    """Mode 1 (``--mode unified``): Zero-per-task-weights evaluation of a single ``IGNITEv3Model``.

    Outputs:
    - ``nrmse_k1``: Single-sample rollout NRMSE (strictly matched to GenToka's 1 realization)
    - ``nrmse_ensemble_curve``: Physical-space ensemble-mean NRMSE for ``K in k_curve`` (e.g. ``1,2,4,8,16``)
    - ``nrmse_expected_value``: Fast 1-pass deterministic expected-value readout NRMSE (when ordered outputs exist)
    """
    check_sealed_test_guard(
        split,
        task_name=task_name,
        mode="unified",
        allow_sealed_test=allow_sealed_test,
        sealed_test_log=sealed_test_log,
    )
    out_path = paths.prepare_write_root(Path(out_dir))
    dev = (
        torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        if str(device) == "auto"
        else torch.device(device)
    )
    model = model.to(dev).eval()
    adapter = codec_adapter or V3CodecAdapter(DEFAULT_CODECS_DIR, device=dev)

    task = load_benchmark_task_v3(task_name, group5_stats=group5_stats)
    geom = compute_task_frame_geometry_v3(task, history_s=history_s)
    mu_np, sd_np = load_actuator_mu_sd_v3(actuator_stats_path)
    mu_54 = torch.from_numpy(mu_np).to(dev, dtype=torch.float32)
    sd_54 = torch.from_numpy(sd_np).to(dev, dtype=torch.float32)

    k_list = sorted({int(k) for k in k_curve if int(k) >= 1})
    max_k = max(k_list) if k_list else 1
    has_ordered_out = any(
        SIGNAL_TO_MODALITY_V3[s.name] in dv3.ORDERED_SOFT_SET for s in task.outputs
    )
    keys = [f"k{k}" for k in k_list]
    if has_ordered_out:
        keys.append("expected_value")

    in_mods = sorted({SIGNAL_TO_MODALITY_V3[s.name] for s in task.inputs})
    blind_mods = [m.name for m in model.cfg.modalities if m.name not in set(in_mods)]

    def _predict_multi(batch: Any) -> dict[str, dict[str, np.ndarray]]:
        b = len(batch.shot_ids)
        amp_on = dev.type == "cuda"
        if is_group5_task(task.name):
            hist_inputs = dict(batch.history)
            hist_acts = {
                k: torch.from_numpy(np.ascontiguousarray(v)).to(dev, dtype=torch.float32)
                for k, v in batch.history.items()
                if k in TOKAMARK_ACTUATOR_SLOTS_V3
            }
            fut_obs = batch.future_response
            hist_mods = sorted({SIGNAL_TO_MODALITY_V3[k] for k in hist_inputs if k in SIGNAL_TO_MODALITY_V3})
            fut_mods = sorted({SIGNAL_TO_MODALITY_V3[k] for k in fut_obs if k in SIGNAL_TO_MODALITY_V3})
            h_codes, h_soft = adapter.encode_window_inputs(
                hist_inputs,
                geom.f_in,
                active_modalities=hist_mods,
                batch_size=b,
                device=dev,
                shot_ids=batch.shot_ids,
            )
            f_codes, f_soft = adapter.encode_window_inputs(
                fut_obs,
                geom.f_out,
                active_modalities=fut_mods,
                batch_size=b,
                device=dev,
                shot_ids=batch.shot_ids,
            )
            seed_codes = {
                m.name: (
                    h_codes[m.name]
                    if m.name in h_codes
                    else torch.full((b, geom.f_in, m.n_tok), m.mask_id, device=dev, dtype=torch.long)
                )
                for m in model.cfg.modalities
            }
            seed_soft = {
                m.name: (
                    h_soft[m.name]
                    if m.name in h_soft
                    else torch.zeros((b, geom.f_in, m.n_tok), device=dev, dtype=torch.float32)
                )
                for m in model.cfg.modalities
                if m.ordered_soft
            }
            known_codes = {
                m_name: torch.cat([seed_codes[m_name], f_codes[m_name]], dim=1)
                for m_name in fut_mods
            }
            known_soft = {
                m_name: torch.cat([seed_soft[m_name], f_soft[m_name]], dim=1)
                for m_name in fut_mods
                if m_name in f_soft and m_name in seed_soft
            }
            acts_108, _ = build_tokamark_actuator_tensor_v3(
                hist_acts,
                task,
                f_in=geom.f_in,
                f_total=geom.f_total,
                mu_54=mu_54,
                sd_54=sd_54,
                batch_size=b,
                device=dev,
                inverse_zero_future_target=True,
            )
            n_pred = geom.f_out
            eff_blind = [m.name for m in model.cfg.modalities if m.name not in set(hist_mods) | set(fut_mods) | {"actuators_out"}]
        else:
            in_codes, in_soft = adapter.encode_window_inputs(
                batch.inputs,
                geom.f_in,
                active_modalities=in_mods,
                batch_size=b,
                device=dev,
                shot_ids=batch.shot_ids,
            )
            acts_phys = {
                s.name: torch.from_numpy(np.ascontiguousarray(batch.actuators[s.name])).to(
                    dev, dtype=torch.float32
                )
                for s in task.actuators
            }
            acts_108, _ = build_tokamark_actuator_tensor_v3(
                acts_phys,
                task,
                f_in=geom.f_in,
                f_total=geom.f_total,
                mu_54=mu_54,
                sd_54=sd_54,
                batch_size=b,
                device=dev,
                history_s=geom.history_s,
            )
            if geom.in_frame:
                # Group 1 (k0=0, F=1): empty seed prefix, known=input modalities in frame 0
                seed_codes = {
                    m.name: torch.empty((b, 0, m.n_tok), device=dev, dtype=torch.long)
                    for m in model.cfg.modalities
                }
                seed_soft = {
                    m.name: torch.empty((b, 0, m.n_tok), device=dev, dtype=torch.float32)
                    for m in model.cfg.modalities
                    if m.ordered_soft
                }
                known_codes = in_codes
                known_soft = in_soft
                n_pred = geom.f_out
                eff_blind = []
            else:
                seed_codes = {
                    m.name: (
                        in_codes[m.name]
                        if m.name in in_codes
                        else torch.full((b, geom.f_in, m.n_tok), m.mask_id, device=dev, dtype=torch.long)
                    )
                    for m in model.cfg.modalities
                }
                seed_soft = {
                    m.name: (
                        in_soft[m.name]
                        if m.name in in_soft
                        else torch.zeros((b, geom.f_in, m.n_tok), device=dev, dtype=torch.float32)
                    )
                    for m in model.cfg.modalities
                    if m.ordered_soft
                }
                known_codes = None
                known_soft = None
                n_pred = geom.f_out
                eff_blind = blind_mods

        # Auto-size seed chunk so HistoryCacheV3 stays comfortably under ~145 GiB on 280 GiB HBM
        # (leaves safe headroom for start_history_cache FFN activations on f_total=60!)
        bytes_per_seq = max(
            1,
            2 * model.cfg.depth * model.cfg.tokens_per_frame * geom.f_total * model.cfg.d_model * 2,
        )
        max_b_eff = max(b, int((145 * (1024**3)) // bytes_per_seq))
        auto_seed_chunk = max(1, min(max_k, max_b_eff // max(1, b)))
        use_kv_cache = not geom.in_frame

        with torch.inference_mode(), torch.autocast(
            device_type=dev.type, dtype=torch.bfloat16, enabled=amp_on
        ):
            samples_res = model.rollout_samples(
                seed_codes,
                acts_108,
                n_predict=n_pred,
                n_seeds=max_k,
                seed_base=int(seed_base),
                seed_chunk_size=auto_seed_chunk,
                temperature=float(temperature),
                gumbel=gumbel,
                cfg_scale=float(cfg_scale),
                forbid_missing=True,
                history_cache=use_kv_cache,
                seed_soft_hi_weight=seed_soft,
                known_codes=known_codes,
                known_soft_hi_weight=known_soft,
                blind=eff_blind,
            )
            ev_res = (
                model.expected_value_rollout(
                    seed_codes,
                    acts_108,
                    n_predict=n_pred,
                    seed_soft_hi_weight=seed_soft,
                    known_codes=known_codes,
                    known_soft_hi_weight=known_soft,
                    blind=eff_blind,
                    cfg_scale=float(cfg_scale),
                    forbid_missing=True,
                    history_cache=use_kv_cache,
                )
                if has_ordered_out
                else None
            )

        # Decode each sample k in physical space, then form physical-space ensemble means y_bar_K
        decoded_per_seed: list[dict[str, np.ndarray]] = []
        for k_i in range(max_k):
            codes_ki = {m_name: t[k_i] for m_name, t in samples_res.codes.items()}
            decoded_per_seed.append(
                adapter.decode_output_signals(
                    task,
                    codes_ki,
                    f_out_start=geom.f_out_start,
                    f_out_end=geom.f_out_end,
                    shot_ids=batch.shot_ids,
                )
            )

        preds_by_key: dict[str, dict[str, np.ndarray]] = {}
        for k_val in k_list:
            preds_by_key[f"k{k_val}"] = {
                s.name: np.mean([decoded_per_seed[j][s.name] for j in range(k_val)], axis=0).astype(
                    np.float32
                )
                for s in task.outputs
            }
        if has_ordered_out and ev_res is not None:
            preds_by_key["expected_value"] = adapter.decode_output_signals(
                task,
                ev_res.codes,
                f_out_start=geom.f_out_start,
                f_out_end=geom.f_out_end,
                ordered_probs=ev_res.ordered_probs,
                shot_ids=batch.shot_ids,
            )
        return preds_by_key

    if batches_override is not None:
        batches_iter = batches_override
    elif is_group5_task(task.name):
        all_shots = tasks.split_shots(split)
        shots = _evenly_spaced_shots(all_shots, max_shots) if max_shots > 0 else all_shots
        batches_iter = g5.iter_group5_windows(
            task.name,
            shots,
            batch_size=int(batch_size),
            max_windows_per_shot=int(max_windows_per_shot),
        )
    else:
        all_shots = tasks.split_shots(split)
        shots = _evenly_spaced_shots(all_shots, max_shots) if max_shots > 0 else all_shots
        if int(max_windows_per_shot) > 0:
            batches_iter = _iter_tokamark_subsampled_windows(
                task,
                shots,
                history_s=geom.history_s if not task.markovian else None,
                batch_size=int(batch_size),
                num_workers=int(num_workers),
                max_windows_per_shot=int(max_windows_per_shot),
            )
        else:
            batches_iter = harness.iter_windows(
                task,
                shots,
                test_mode=True,
                history_s=geom.history_s if not task.markovian else None,
                batch_size=int(batch_size),
                num_workers=min(int(num_workers), max(1, len(shots))),
            )

    scored = _score_batches_multi_k(
        task,
        batches_iter,
        _predict_multi,
        out_path / f"unified_{split}",
        keys=keys,
        group5_stats=group5_stats,
    )

    curve = {str(k): scored[f"k{k}"]["nrmse"] for k in k_list}
    k_max_key = f"k{max_k}"
    primary = scored[k_max_key]
    record: dict[str, Any] = {
        "task": task.name,
        "mode": "unified",
        "predictor": "ignite_v3_unified",
        "split": split,
        "history_s": geom.history_s,
        "f_in": geom.f_in,
        "f_out": geom.f_out,
        "nrmse_k1": scored["k1"]["nrmse"] if "k1" in scored else None,
        "nrmse_kmax": primary["nrmse"],
        "k_max": max_k,
        "nrmse_ensemble_curve": curve,
        "nrmse_expected_value": (
            scored["expected_value"]["nrmse"] if "expected_value" in scored else None
        ),
        "nrmse": primary["nrmse"],
        "ci_lo": primary["ci_lo"],
        "ci_hi": primary["ci_hi"],
        "n_shots": primary["n_shots"],
        "n_windows": primary["n_windows"],
        "per_variant": scored,
        "temperature": float(temperature),
        "gumbel": gumbel if isinstance(gumbel, Mapping) else float(gumbel),
        "cfg_scale": float(cfg_scale),
        "max_shots": int(max_shots),
        "max_windows_per_shot": int(max_windows_per_shot),
        "ckpt_path": ckpt_path_label,
        "scored_blind": True,
        "date": datetime.now(timezone.utc).isoformat(),
    }
    dv3.save_json_atomic(record, out_path / "score.json", indent=2)

    if split == "test":
        record_sealed_test_done(
            task.name,
            "unified",
            {
                "nrmse_k1": record["nrmse_k1"],
                "nrmse_kmax": record["nrmse_kmax"],
                "nrmse_expected_value": record["nrmse_expected_value"],
                "n_shots": record["n_shots"],
                "n_windows": record["n_windows"],
                "ckpt_path": ckpt_path_label,
            },
            sealed_test_log=sealed_test_log,
        )
    return record


# ---------------------------------------------------------------------------
# Mode 2 (--mode adapt): Per-Task Adaptation (Token-EV & Hybrid + Scratch)
# ---------------------------------------------------------------------------


@dataclass
class BenchmarkAdaptConfigV3:
    """Hyperparameters for IGNITE v3 Mode-2 per-task adaptation (all 17 tasks)."""

    init: str = "pretrained"  # "pretrained" or "scratch"
    ckpt_path: str = str(DEFAULT_CKPT_PATH)
    actuator_stats_path: str = str(DEFAULT_ACTUATOR_STATS_PATH)
    codecs_dir: str = str(DEFAULT_CODECS_DIR)
    readout_mode: str = "hybrid"  # "hybrid" or "token_ev"
    ft_mode: str = "full"  # "full" or "lora"
    lora_rank: int = 32
    lora_alpha: float = 64.0
    lora_dropout: float = 0.05
    batch_size: int = 64
    accum_steps: int = 1
    max_steps: int = 8_000
    stride_s: float = 0.005
    backbone_lr: float = 1e-4
    head_lr: float = 5e-4
    weight_decay: float = 0.05
    beta1: float = 0.9
    beta2: float = 0.95
    warmup_steps: int = 500
    min_lr_ratio: float = 0.05
    grad_clip: float = 1.0
    ema_decay: float = 0.995
    dropout: float = 0.1
    grad_checkpointing: bool = False
    use_act_residual: bool = True
    use_last_valid_skip: bool = True
    use_v3_codec_tokens: bool = True
    # Mode 2 v2 fixes (dataclass defaults keep 100% backwards compat with older best.pt ckpts!)
    loss_type: str = "mse"  # "smooth_nrmse" or "mse"
    huber_delta: float = 4.0
    use_inverse_bidirectional: bool = False
    use_inverse_history_adapter: bool = False
    shuffle_pool_factor: int = 16
    use_compile: bool = False
    val_every: int = 1_000
    val_shots: int = 200
    seed: int = 0
    history_s: float | None = None
    # Scratch-only architecture dimensions when no ckpt_path is loaded
    scratch_d_model: int = 1024
    scratch_depth: int = 16
    scratch_n_heads: int = 16


def default_adapt_config_v3(task_name: str, **overrides: Any) -> BenchmarkAdaptConfigV3:
    """Task-group-tuned defaults: full FT on G1–G3 & G5; LoRA/full + 0.20 s history on G4."""
    bw = tb_v3.BENCHMARK_WINDOWS[task_name]
    init = str(overrides.get("init") or "pretrained")
    if bw.group in (1, 2, 3) and bw.markovian:
        cfg = BenchmarkAdaptConfigV3(
            init=init,
            ft_mode="full",
            batch_size=256 if bw.group == 1 else 128,
            accum_steps=1,
            max_steps=12_000,
            backbone_lr=1e-4,
            head_lr=5e-4,
            history_s=None,
            loss_type="smooth_nrmse",
            use_inverse_bidirectional=True,
            use_inverse_history_adapter=True,
        )
    elif bw.group == 5:
        cfg = BenchmarkAdaptConfigV3(
            init=init,
            ft_mode="full",
            batch_size=128 if bw.markovian else 32,
            accum_steps=1 if bw.markovian else 4,
            max_steps=10_000,
            backbone_lr=1e-4,
            head_lr=5e-4,
            history_s=bw.input_s if not bw.markovian else None,
            loss_type="smooth_nrmse",
            use_inverse_bidirectional=True,
            use_inverse_history_adapter=True,
        )
    else:
        # Group 4 and 3-3 (non-Markovian): full 0.20 s (40 frames @ 5 ms) history!
        ft_mode = "lora" if init == "pretrained" else "full"
        cfg = BenchmarkAdaptConfigV3(
            init=init,
            ft_mode=ft_mode,
            lora_rank=32,
            lora_alpha=64.0,
            batch_size=32,
            accum_steps=4,
            max_steps=8_000,
            backbone_lr=3e-4 if ft_mode == "lora" else 1e-4,
            head_lr=5e-4,
            history_s=0.20,
            grad_checkpointing=True,
            loss_type="smooth_nrmse",
            use_inverse_bidirectional=True,
            use_inverse_history_adapter=True,
        )
    for k, v in overrides.items():
        if v is not None and hasattr(cfg, k):
            setattr(cfg, k, v)
    return cfg


class BenchmarkAdaptModelV3(nn.Module):
    """Per-task adapted ``IGNITEv3Model`` on exact 5 ms windows (all 17 tasks, FA4-safe).

    Supports:
    - ``readout_mode="token_ev"``: differentiates through pretrained ordered-256 classification
      heads via expected bin values (falling back to continuous readout on fast/Mirnov outputs).
    - ``readout_mode="hybrid"``: combines frozen v3 soft/discrete token embeddings with zero-init
      5 ms continuous input residual adapters + lightweight 5 ms readout head + optional
      ``last_valid_skip``.
    """

    def __init__(
        self,
        task: tasks.TaskSpec,
        cfg: BenchmarkAdaptConfigV3,
        *,
        pretrained_model: dv3.IGNITEv3Model | None = None,
    ) -> None:
        super().__init__()
        if cfg.ft_mode not in ("full", "lora"):
            raise ValueError(f"ft_mode must be 'full' or 'lora', got {cfg.ft_mode!r}")
        if cfg.readout_mode not in ("hybrid", "token_ev"):
            raise ValueError(f"readout_mode must be 'hybrid' or 'token_ev', got {cfg.readout_mode!r}")

        self.task = task
        self.cfg = cfg
        self.geom = compute_task_frame_geometry_v3(task, history_s=cfg.history_s)
        active_mods = task_active_modalities_v3(task)

        if pretrained_model is not None:
            self.backbone = pretrained_model.slice_modalities(
                active_mods, dropout=cfg.dropout, grad_checkpointing=cfg.grad_checkpointing
            )
            if cfg.init == "scratch":
                self.backbone = dv3.IGNITEv3Model(self.backbone.cfg)
        elif cfg.init == "pretrained" and cfg.ckpt_path and Path(cfg.ckpt_path).is_file():
            full_m, _, _ = dv3.load_v3_checkpoint(
                cfg.ckpt_path,
                device="cpu",
                dropout=cfg.dropout,
                grad_checkpointing=cfg.grad_checkpointing,
            )
            self.backbone = full_m.slice_modalities(active_mods)
        else:
            if cfg.init == "pretrained" and pretrained_model is None:
                raise FileNotFoundError(f"Pretrained v3 checkpoint not found: {cfg.ckpt_path}")
            sub_specs = tuple(m for m in dv3.CANONICAL_MODALITIES_V3 if m.name in set(active_mods))
            sub_cfg = dv3.IGNITEv3Config(
                modalities=sub_specs,
                d_model=int(cfg.scratch_d_model),
                depth=int(cfg.scratch_depth),
                n_heads=int(cfg.scratch_n_heads),
                dropout=float(cfg.dropout),
                grad_checkpointing=bool(cfg.grad_checkpointing),
            )
            self.backbone = dv3.IGNITEv3Model(sub_cfg)

        if cfg.ft_mode == "lora":
            apply_lora_to_ignite_v3(
                self.backbone,
                rank=cfg.lora_rank,
                alpha=cfg.lora_alpha,
                dropout=cfg.lora_dropout,
                train_heads=(cfg.readout_mode == "token_ev"),
            )

        self.sub_cfg = self.backbone.cfg
        d_model = self.sub_cfg.d_model

        mu_np, sd_np = load_actuator_mu_sd_v3(cfg.actuator_stats_path)
        self.register_buffer("act_mu", torch.from_numpy(mu_np).to(torch.float32), persistent=True)
        self.register_buffer("act_sd", torch.from_numpy(sd_np).to(torch.float32), persistent=True)

        # Input adapters for input modalities (both history and, for Group 5, future observed response)
        self._input_specs_by_mod: dict[str, list[tasks.SignalSpec]] = {}
        for s in task.inputs:
            self._input_specs_by_mod.setdefault(SIGNAL_TO_MODALITY_V3[s.name], []).append(s)

        self.input_adapters = nn.ModuleDict()
        for m_name, specs in self._input_specs_by_mod.items():
            if m_name == "magnetics_slow":
                self.input_adapters[m_name] = _MagneticsSlow5msInputAdapter(specs, d_model)
            elif m_name in ("dalpha", "sxr_lower", "sxr_upper"):
                self.input_adapters[m_name] = _FastTS5msInputAdapter(specs[0], self.geom.f_in, d_model)
            elif m_name in ("mirnov_cc", "mirnov_omv"):
                self.input_adapters[m_name] = _Mirnov5msInputAdapter(specs[0], self.geom.f_in, d_model)
            elif m_name in ("thomson_te", "thomson_ne"):
                self.input_adapters[m_name] = _Thomson5msInputAdapter(specs[0], d_model)
            elif m_name == "efit_shape_psi":
                self.input_adapters[m_name] = _EFITShape5msInputAdapter(specs, d_model)
            else:
                raise ValueError(f"Unsupported input modality {m_name!r} for task {task.name}")

        self._act_adapter_specs: tuple[tasks.SignalSpec, ...] = ()
        if self.geom.inverse and bool(cfg.use_inverse_history_adapter):
            act_out_specs = tuple(
                s for s in task.actuators if s.name in ACTUATORS_OUT_SLICES_V3
            )
            if act_out_specs and any(m.name == "actuators_out" for m in self.sub_cfg.modalities):
                self._act_adapter_specs = act_out_specs
                self.input_adapters["actuators_out"] = _ActuatorsOut5msInputAdapter(
                    act_out_specs, d_model
                )

        self.act_res_proj: nn.Linear | None = None
        if cfg.use_act_residual and len(task.actuators) > 0:
            self.act_res_proj = _zero_linear(
                nn.Linear(_SUBFRAME_BINS_V3 * 2 * _N_COMPACT_ACT, d_model)
            )

        # Output heads: token_ev (ordered-256 expected value) or hybrid continuous readout
        self.output_heads = nn.ModuleDict()
        self.token_ev_heads = nn.ModuleDict()
        self._output_mod_map: dict[str, str] = {}
        self.last_valid_skip = nn.ParameterDict()
        in_names = {s.name for s in task.inputs}
        act_names = {s.name for s in task.actuators}

        fixed_centres_by_mod: dict[str, Tensor] = {}
        if cfg.readout_mode == "token_ev" and cfg.codecs_dir:
            try:
                from . import fixed_codecs as fc_v3

                cdir = Path(cfg.codecs_dir)
                for cand in (cdir / "fixed_codecs", cdir):
                    if (cand / "fixed_codecs_v3.json").is_file() and (cand / "fixed_codecs_v3.npz").is_file():
                        fb = fc_v3.FixedCodecBundleV3.load(cand)
                        for g_name, g_codec in fb.codecs.items():
                            fixed_centres_by_mod[g_name] = torch.from_numpy(
                                fc_v3.ordered_centres(g_codec.grids).astype(np.float32)
                            )
                        break
            except Exception:
                pass

        for s in task.outputs:
            m_name = SIGNAL_TO_MODALITY_V3[s.name]
            self._output_mod_map[s.name] = m_name
            use_tev = cfg.readout_mode == "token_ev" and m_name in dv3.ORDERED_SOFT_SET
            if use_tev:
                self.token_ev_heads[s.name] = _TokenExpectedValueHeadV3(
                    s,
                    m_name,
                    self.geom,
                    task.n_out(s),
                    bin_centres=fixed_centres_by_mod.get(m_name),
                )
            else:
                self.output_heads[s.name] = _SignalReadoutHeadV3(
                    s, m_name, d_model, self.geom, task.n_out(s)
                )
            allow_skip = (
                (s.name in in_names and not self.geom.inverse)
                or (
                    self.geom.inverse
                    and bool(cfg.use_inverse_history_adapter)
                    and (s.name in act_names or s.name in in_names)
                )
            )
            if cfg.use_last_valid_skip and allow_skip:
                self.last_valid_skip[s.name] = nn.Parameter(
                    torch.ones((*s.values_shape, 1), dtype=torch.float32)
                )

    def _run_input_adapter(
        self,
        m_name: str,
        inputs_phys: Mapping[str, Tensor],
        inputs_std: Mapping[str, Tensor],
        b: int,
        n_frames: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tensor:
        adapter = self.input_adapters[m_name]
        if m_name in ("magnetics_slow", "efit_shape_psi"):
            return adapter(inputs_std, b, n_frames, device, dtype)
        sig_name = self._input_specs_by_mod[m_name][0].name
        if m_name in ("mirnov_cc", "mirnov_omv"):
            return adapter(inputs_phys[sig_name], n_frames=n_frames)
        if m_name in ("thomson_te", "thomson_ne"):
            return adapter(inputs_std[sig_name], n_frames=n_frames)
        return adapter(inputs_std[sig_name], n_frames=n_frames)

    def forward(
        self,
        inputs_phys: Mapping[str, Tensor],
        inputs_std: Mapping[str, Tensor],
        actuators_phys: Mapping[str, Tensor],
        last_valid_std: Mapping[str, Tensor] | None = None,
        *,
        future_obs_phys: Mapping[str, Tensor] | None = None,
        future_obs_std: Mapping[str, Tensor] | None = None,
    ) -> dict[str, Tensor]:
        """Forward pass returning TokaMark-standardized predictions ``(B, *values_shape, T_out)``."""
        if inputs_std:
            ref = next(iter(inputs_std.values()))
        elif future_obs_std:
            ref = next(iter(future_obs_std.values()))
        else:
            ref = next(iter(actuators_phys.values()))
        b = int(ref.shape[0])
        device = ref.device
        emb_dtype = self.backbone.tok.modality_embed.weight.dtype

        acts_108, subframe_feat = build_tokamark_actuator_tensor_v3(
            actuators_phys,
            self.task,
            f_in=self.geom.f_in,
            f_total=self.geom.f_total,
            mu_54=self.act_mu,
            sd_54=self.act_sd,
            batch_size=b,
            device=device,
            dtype=emb_dtype,
            return_subframe=(self.act_res_proj is not None),
            history_s=self.geom.history_s,
            inverse_zero_future_target=self.geom.inverse,
        )
        act_res: Tensor | None = None
        if self.act_res_proj is not None and subframe_feat is not None:
            act_res = self.act_res_proj(subframe_feat.to(self.act_res_proj.weight.dtype)).unsqueeze(2).to(emb_dtype)

        f_in = self.geom.f_in
        f_tot = self.geom.f_total
        f_out = self.geom.f_out

        code_part: dict[str, Tensor] = {}
        for m in self.sub_cfg.modalities:
            mask_ids = torch.full((b, f_tot, m.n_tok), m.mask_id, dtype=torch.long, device=device)
            base = self.backbone.tok.code_vectors(m.name, mask_ids)

            if m.name == "actuators_out" and "actuators_out" in self.input_adapters:
                act_hist_std = {
                    s.name: s.standardize(actuators_phys[s.name].float())
                    for s in self._act_adapter_specs
                    if s.name in actuators_phys
                }
                if act_hist_std:
                    res_act = self.input_adapters["actuators_out"](
                        act_hist_std, b, f_in, device, emb_dtype
                    )
                    if f_in == f_tot:
                        base = base + res_act.to(base.dtype)
                    else:
                        pad_t = base.new_zeros((b, f_tot - f_in, m.n_tok, self.sub_cfg.d_model))
                        base = base + torch.cat([res_act.to(base.dtype), pad_t], dim=1)
            elif m.name in self.input_adapters:
                # Populate history frames [0..f_in-1] for signals present in inputs_std
                has_hist = any(s.name in inputs_std for s in self._input_specs_by_mod[m.name])
                if has_hist:
                    res_in = self._run_input_adapter(
                        m.name, inputs_phys, inputs_std, b, f_in, device, emb_dtype
                    )
                    if f_in == f_tot:
                        base = base + res_in.to(base.dtype)
                    else:
                        pad_t = base.new_zeros((b, f_tot - f_in, m.n_tok, self.sub_cfg.d_model))
                        base = base + torch.cat([res_in.to(base.dtype), pad_t], dim=1)

                # Group 5: populate observed future diagnostic frames [f_in..f_tot-1]
                if self.geom.inverse and future_obs_std is not None:
                    has_fut = any(s.name in future_obs_std for s in self._input_specs_by_mod[m.name])
                    if has_fut:
                        res_fut = self._run_input_adapter(
                            m.name,
                            future_obs_phys or {},
                            future_obs_std,
                            b,
                            f_out,
                            device,
                            emb_dtype,
                        )
                        pad_h = base.new_zeros((b, f_in, m.n_tok, self.sub_cfg.d_model))
                        base = base + torch.cat([pad_h, res_fut.to(base.dtype)], dim=1)

            if act_res is not None:
                base = base + act_res
            code_part[m.name] = base

        temporal_causal = not (self.geom.inverse and bool(self.cfg.use_inverse_bidirectional))
        h = self.backbone.encode(code_part, acts_108, temporal_causal=temporal_causal)
        h_out = h[:, self.geom.f_out_start : self.geom.f_out_end, :, :]
        mod_slices = dict(
            zip(
                (m.name for m in self.sub_cfg.modalities),
                self.sub_cfg.modality_token_slices(),
            )
        )

        preds: dict[str, Tensor] = {}
        for s in self.task.outputs:
            m_name = self._output_mod_map[s.name]
            lo, hi = mod_slices[m_name]
            h_mod = h_out[:, :, lo:hi, :]
            if s.name in self.token_ev_heads:
                mod_logits = self.backbone.tok.heads[m_name](h_mod)
                y = self.token_ev_heads[s.name](mod_logits)
            else:
                y = self.output_heads[s.name](h_mod)
            if last_valid_std is not None and s.name in self.last_valid_skip and s.name in last_valid_std:
                lv = last_valid_std[s.name].float()
                lv_clean = torch.where(torch.isfinite(lv), lv, torch.zeros_like(lv))
                y = y + self.last_valid_skip[s.name].float().unsqueeze(0) * lv_clean.unsqueeze(-1)
            preds[s.name] = y
        return preds


def _last_finite_along_time(x: Tensor) -> Tensor:
    """Return the rightmost finite value along axis ``-1`` (``NaN`` where all entries are non-finite)."""
    t_len = int(x.shape[-1])
    if t_len == 0:
        return torch.full(x.shape[:-1], float("nan"), device=x.device, dtype=x.dtype)
    finite = torch.isfinite(x)
    t_idx = torch.arange(t_len, device=x.device, dtype=torch.long).view(
        *([1] * (x.ndim - 1)), t_len
    )
    last_idx = torch.where(finite, t_idx, torch.full_like(t_idx, -1)).amax(dim=-1)
    has_any = last_idx >= 0
    vals = x.gather(-1, last_idx.clamp_min(0).unsqueeze(-1)).squeeze(-1)
    return torch.where(has_any, vals, torch.full_like(vals, float("nan")))


def masked_smooth_nrmse(
    preds: Mapping[str, Tensor],
    targets: Mapping[str, Tensor],
    *,
    huber_delta: float = 4.0,
    eps: float = 1e-6,
) -> Tensor:
    """Per-signal Smooth-NRMSE loss: ``mean_s sqrt(mean_valid(2*Huber_delta(p_s - t_s)) + eps)``.

    Matches TokaMark Eq. 14 equal-signal linear-RMSE weighting while capping gradients from
    rare 10-43 sigma EFIT outliers (``2*Huber_delta(e) == e^2`` for ``|e| <= delta``).
    """
    losses: list[Tensor] = []
    for name, pred in preds.items():
        tgt = targets[name].to(device=pred.device, dtype=torch.float32)
        p = pred.float()
        valid = torch.isfinite(tgt)
        if not bool(valid.any()):
            continue
        diff = torch.where(valid, p - tgt, torch.zeros_like(p))
        err2 = 2.0 * F.huber_loss(
            diff, torch.zeros_like(diff), reduction="none", delta=float(huber_delta)
        )
        w = valid.to(err2.dtype)
        mean_err2 = (err2 * w).sum() / w.sum().clamp_min(1.0)
        losses.append(torch.sqrt(mean_err2 + float(eps)))
    if not losses:
        ref = next(iter(preds.values()))
        return ref.sum() * 0.0
    return torch.stack(losses).mean()


def _batch_to_tensors_v3(
    batch: Any,
    task: tasks.TaskSpec,
    device: torch.device | str,
    *,
    include_targets: bool = True,
) -> tuple[
    dict[str, Tensor],
    dict[str, Tensor],
    dict[str, Tensor],
    dict[str, Tensor],
    dict[str, Tensor],
    dict[str, Tensor] | None,
    dict[str, Tensor] | None,
]:
    dev = torch.device(device)
    in_phys: dict[str, Tensor] = {}
    in_std: dict[str, Tensor] = {}
    lv_std: dict[str, Tensor] = {}
    fut_phys: dict[str, Tensor] | None = None
    fut_std: dict[str, Tensor] | None = None
    out_names = {s.name for s in task.outputs}

    if is_group5_task(task.name):
        fut_phys, fut_std = {}, {}
        for s in task.inputs:
            if s.name in batch.history:
                t = torch.from_numpy(np.ascontiguousarray(batch.history[s.name])).to(
                    dev, dtype=torch.float32
                )
                in_phys[s.name] = t
                in_std[s.name] = s.standardize(t)
            if s.name in batch.future_response:
                tf = torch.from_numpy(np.ascontiguousarray(batch.future_response[s.name])).to(
                    dev, dtype=torch.float32
                )
                fut_phys[s.name] = tf
                fut_std[s.name] = s.standardize(tf)
        acts_phys = {
            s.name: torch.from_numpy(np.ascontiguousarray(batch.history[s.name])).to(
                dev, dtype=torch.float32
            )
            for s in task.actuators
            if s.name in batch.history
        }
        for s in task.outputs:
            if s.name in batch.history:
                h_t = torch.from_numpy(np.ascontiguousarray(batch.history[s.name])).to(
                    dev, dtype=torch.float32
                )
                lv_std[s.name] = s.standardize(_last_finite_along_time(h_t))
    else:
        for s in task.inputs:
            t = torch.from_numpy(np.ascontiguousarray(batch.inputs[s.name])).to(
                dev, dtype=torch.float32
            )
            in_phys[s.name] = t
            in_std[s.name] = s.standardize(t)
            if s.name in out_names and getattr(batch, "last_valid", None) and s.name in batch.last_valid:
                lv = torch.from_numpy(np.ascontiguousarray(batch.last_valid[s.name])).to(
                    dev, dtype=torch.float32
                )
                lv_std[s.name] = s.standardize(lv)
        acts_phys = {
            s.name: torch.from_numpy(np.ascontiguousarray(batch.actuators[s.name])).to(
                dev, dtype=torch.float32
            )
            for s in task.actuators
        }

    targets_std: dict[str, Tensor] = {}
    if include_targets:
        targets_std = {
            s.name: s.standardize(
                torch.from_numpy(np.ascontiguousarray(batch.targets[s.name])).to(
                    dev, dtype=torch.float32
                )
            )
            for s in task.outputs
        }
    return in_phys, in_std, acts_phys, lv_std, targets_std, fut_phys, fut_std


def make_adapt_predict_fn_v3(
    model: BenchmarkAdaptModelV3,
    task: tasks.TaskSpec,
    device: torch.device | str,
) -> Callable[[Any], dict[str, np.ndarray]]:
    dev = torch.device(device)
    is_spectro = task.name == "task_4-5" or any(
        s.name in tasks.SPECTROGRAM_SIGNALS for s in task.outputs
    )

    def predict(batch: Any) -> dict[str, np.ndarray]:
        in_phys, in_std, act_phys, lv_std, _, fut_phys, fut_std = _batch_to_tensors_v3(
            batch, task, dev, include_targets=False
        )
        model.eval()
        with torch.no_grad(), torch.autocast(
            device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")
        ):
            out_std = model(
                in_phys,
                in_std,
                act_phys,
                lv_std,
                future_obs_phys=fut_phys,
                future_obs_std=fut_std,
            )
        out_phys: dict[str, np.ndarray] = {}
        for s in task.outputs:
            phys = s.unstandardize(out_std[s.name].float()).cpu().numpy().astype(np.float32)
            if is_spectro or s.name in tasks.SPECTROGRAM_SIGNALS:
                phys = np.maximum(phys, np.float32(0.0))
            phys = np.where(np.isfinite(phys), phys, np.float32(s.mean)).astype(np.float32)
            out_phys[s.name] = phys
        return out_phys

    return predict


def _build_adapt_optimizer(
    model: BenchmarkAdaptModelV3, cfg: BenchmarkAdaptConfigV3
) -> torch.optim.AdamW:
    bb_decay, bb_no, hd_decay, hd_no = [], [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_bb = name.startswith("backbone.")
        use_wd = p.ndim >= 2 and "norm" not in name and "embed" not in name
        if is_bb:
            (bb_decay if use_wd else bb_no).append(p)
        else:
            (hd_decay if use_wd else hd_no).append(p)
    groups = []
    if bb_decay:
        groups.append({"params": bb_decay, "lr": cfg.backbone_lr, "weight_decay": cfg.weight_decay, "base_lr": cfg.backbone_lr})
    if bb_no:
        groups.append({"params": bb_no, "lr": cfg.backbone_lr, "weight_decay": 0.0, "base_lr": cfg.backbone_lr})
    if hd_decay:
        groups.append({"params": hd_decay, "lr": cfg.head_lr, "weight_decay": cfg.weight_decay, "base_lr": cfg.head_lr})
    if hd_no:
        groups.append({"params": hd_no, "lr": cfg.head_lr, "weight_decay": 0.0, "base_lr": cfg.head_lr})
    return torch.optim.AdamW(groups, betas=(cfg.beta1, cfg.beta2))


def _adapt_lr_mult(step: int, cfg: BenchmarkAdaptConfigV3) -> float:
    if cfg.warmup_steps > 0 and step < cfg.warmup_steps:
        return float(step + 1) / float(cfg.warmup_steps)
    prog = float(step - cfg.warmup_steps) / float(max(1, cfg.max_steps - cfg.warmup_steps))
    cos_v = 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, prog))))
    return float(cfg.min_lr_ratio) + (1.0 - float(cfg.min_lr_ratio)) * cos_v


@torch.no_grad()
def _update_ema(ema: nn.Module, model: nn.Module, decay: float) -> None:
    e = [ep for ep, mp in zip(ema.parameters(), model.parameters()) if mp.requires_grad]
    m = [mp.detach() for mp in model.parameters() if mp.requires_grad]
    if e:
        torch._foreach_lerp_(e, m, 1.0 - decay)


def _evenly_spaced_shots(shots: Sequence[int], max_shots: int) -> list[int]:
    sorted_s = sorted(int(s) for s in shots)
    if max_shots <= 0 or max_shots >= len(sorted_s):
        return sorted_s
    idx = np.linspace(0, len(sorted_s) - 1, num=int(max_shots)).round().astype(int)
    return [sorted_s[int(i)] for i in idx]


def _pack_window_entries(entries: Sequence[dict[str, Any]]) -> harness.WindowBatch:
    """Stack a list of single-window dicts into a :class:`harness.WindowBatch`."""
    in_keys = list(entries[0]["inputs"].keys())
    act_keys = list(entries[0]["actuators"].keys())
    tgt_keys = list(entries[0]["targets"].keys())
    lv_keys = list(entries[0]["last_valid"].keys())
    return harness.WindowBatch(
        shot_ids=np.asarray([e["shot_id"] for e in entries], dtype=np.int64),
        window_indices=np.asarray([e["window_index"] for e in entries], dtype=np.int64),
        inputs={k: np.stack([e["inputs"][k] for e in entries], axis=0) for k in in_keys},
        actuators={k: np.stack([e["actuators"][k] for e in entries], axis=0) for k in act_keys},
        targets={k: np.stack([e["targets"][k] for e in entries], axis=0) for k in tgt_keys},
        last_valid={k: np.stack([e["last_valid"][k] for e in entries], axis=0) for k in lv_keys},
    )


def subsample_window_batches_per_shot(
    batches: Iterable[harness.WindowBatch],
    *,
    max_windows_per_shot: int,
    batch_size: int,
) -> Iterable[harness.WindowBatch]:
    """Deterministically keep up to ``max_windows_per_shot`` evenly-spaced windows per shot."""
    by_shot: dict[int, list[dict[str, Any]]] = {}
    for batch in batches:
        n = len(batch.shot_ids)
        for i in range(n):
            sid = int(batch.shot_ids[i])
            by_shot.setdefault(sid, []).append(
                {
                    "shot_id": sid,
                    "window_index": int(batch.window_indices[i]),
                    "inputs": {k: v[i] for k, v in batch.inputs.items()},
                    "actuators": {k: v[i] for k, v in batch.actuators.items()},
                    "targets": {k: v[i] for k, v in batch.targets.items()},
                    "last_valid": {k: v[i] for k, v in batch.last_valid.items()},
                }
            )
    selected: list[dict[str, Any]] = []
    for sid in sorted(by_shot):
        items = sorted(by_shot[sid], key=lambda e: e["window_index"])
        if max_windows_per_shot > 0 and len(items) > max_windows_per_shot:
            idx = np.unique(
                np.linspace(0, len(items) - 1, num=int(max_windows_per_shot)).round().astype(np.int64)
            )
            items = [items[int(j)] for j in idx]
        selected.extend(items)
    bs = max(1, int(batch_size))
    for off in range(0, len(selected), bs):
        yield _pack_window_entries(selected[off : off + bs])


def _iter_tokamark_subsampled_windows(
    task: tasks.TaskSpec,
    shots: Sequence[int],
    *,
    history_s: float | None,
    batch_size: int,
    num_workers: int,
    max_windows_per_shot: int,
    chunk_shots: int | None = None,
) -> Iterable[harness.WindowBatch]:
    """Stream evenly-spaced official ``test_mode=True`` windows per shot with bounded RAM."""
    shot_list = list(shots)
    if not shot_list:
        return
    c_size = int(chunk_shots) if chunk_shots is not None else (12 if task.name.startswith("task_4-") else 32)
    bs = max(1, int(batch_size))
    carry: list[dict[str, Any]] = []
    for off in range(0, len(shot_list), c_size):
        chunk = shot_list[off : off + c_size]
        raw_iter = harness.iter_windows(
            task,
            chunk,
            test_mode=True,
            history_s=history_s,
            batch_size=max(64, bs),
            num_workers=min(int(num_workers), max(1, len(chunk))),
        )
        for sub_batch in subsample_window_batches_per_shot(
            raw_iter,
            max_windows_per_shot=int(max_windows_per_shot),
            batch_size=max(bs, 256),
        ):
            for i in range(len(sub_batch.shot_ids)):
                carry.append(
                    {
                        "shot_id": int(sub_batch.shot_ids[i]),
                        "window_index": int(sub_batch.window_indices[i]),
                        "inputs": {k: v[i] for k, v in sub_batch.inputs.items()},
                        "actuators": {k: v[i] for k, v in sub_batch.actuators.items()},
                        "targets": {k: v[i] for k, v in sub_batch.targets.items()},
                        "last_valid": {k: v[i] for k, v in sub_batch.last_valid.items()},
                    }
                )
                if len(carry) >= bs:
                    yield _pack_window_entries(carry[:bs])
                    carry = carry[bs:]
    if carry:
        yield _pack_window_entries(carry)


def _save_adapt_ckpt(
    path: Path,
    model: BenchmarkAdaptModelV3,
    cfg: BenchmarkAdaptConfigV3,
    task: tasks.TaskSpec,
    *,
    step: int,
    val_nrmse: float | None,
) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f"{p.name}.{os.getpid()}.tmp")
    try:
        torch.save(
            {
                "format": "ignite_mast_v3_adapt",
                "state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "cfg": asdict(cfg),
                "backbone_cfg": model.backbone.cfg.to_dict(),
                "task": task.name,
                "step": int(step),
                "val_nrmse": val_nrmse,
            },
            tmp,
        )
        os.replace(tmp, p)
    finally:
        tmp.unlink(missing_ok=True)
    return p


def load_adapt_model_v3(
    task: tasks.TaskSpec,
    ckpt_path: Path | str,
    device: str | torch.device,
) -> tuple[BenchmarkAdaptModelV3, BenchmarkAdaptConfigV3, dict[str, Any]]:
    saved = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
    if saved.get("task") != task.name:
        raise ValueError(f"{ckpt_path} belongs to {saved.get('task')!r}, expected {task.name!r}")
    cfg = BenchmarkAdaptConfigV3(**saved["cfg"])
    bb_cfg = dv3.IGNITEv3Config.from_dict(saved["backbone_cfg"])
    shell = dv3.IGNITEv3Model(bb_cfg)
    build_cfg = dataclasses.replace(cfg, init="scratch")
    model = BenchmarkAdaptModelV3(task, build_cfg, pretrained_model=shell)
    model.load_state_dict(saved["state"], strict=True)
    return model.to(device).eval(), cfg, saved


def _stack_group5_dict_entries(entries: Sequence[dict[str, Any]], field: str) -> dict[str, np.ndarray]:
    """Stack ``history`` / ``future_response`` / ``targets`` across mixed-shot Group 5 entries."""
    all_keys: list[str] = []
    seen: set[str] = set()
    for item in entries:
        for k in item[field]:
            if k not in seen:
                seen.add(k)
                all_keys.append(k)
    out: dict[str, np.ndarray] = {}
    for k in all_keys:
        present = [item[field][k] for item in entries if k in item[field]]
        ref_shape = present[0].shape
        max_t = max(int(a.shape[-1]) for a in present)
        target_shape = (*ref_shape[:-1], max_t)
        rows: list[np.ndarray] = []
        for item in entries:
            arr = item[field].get(k)
            if arr is None:
                rows.append(np.full(target_shape, np.nan, dtype=np.float32))
            elif arr.shape == target_shape:
                rows.append(np.asarray(arr, dtype=np.float32))
            elif arr.shape[:-1] == target_shape[:-1]:
                src_t = int(arr.shape[-1])
                if src_t == 1:
                    rows.append(
                        np.broadcast_to(np.asarray(arr, dtype=np.float32), target_shape).copy()
                    )
                else:
                    idx = np.linspace(0, src_t - 1, max_t)
                    lo = np.floor(idx).astype(np.int64)
                    hi = np.minimum(lo + 1, src_t - 1)
                    w = (idx - lo).astype(np.float32)
                    a_f = np.asarray(arr, dtype=np.float32)
                    rows.append((1.0 - w) * a_f[..., lo] + w * a_f[..., hi])
            else:
                rows.append(np.full(target_shape, np.nan, dtype=np.float32))
        out[k] = np.stack(rows, axis=0)
    return out


def _pack_group5_entries(task_name: str, entries: Sequence[dict[str, Any]]) -> g5.Group5WindowBatch:
    return g5.Group5WindowBatch(
        task=task_name,
        shot_ids=np.asarray([e["shot_id"] for e in entries], dtype=np.int64),
        window_indices=np.asarray([e["window_index"] for e in entries], dtype=np.int64),
        cut_times_s=np.asarray([e["cut_time_s"] for e in entries], dtype=np.float64),
        history=_stack_group5_dict_entries(entries, "history"),
        future_response=_stack_group5_dict_entries(entries, "future_response"),
        targets=_stack_group5_dict_entries(entries, "targets"),
    )


def _pop_random_from_pool(
    pool: list[dict[str, Any]], count: int, rng: np.random.Generator
) -> list[dict[str, Any]]:
    picked: list[dict[str, Any]] = []
    n_take = min(int(count), len(pool))
    for _ in range(n_take):
        idx = int(rng.integers(0, len(pool)))
        last = pool.pop()
        if idx < len(pool):
            picked.append(pool[idx])
            pool[idx] = last
        else:
            picked.append(last)
    return picked


def _iter_group5_shuffled_epoch(
    task_name: str,
    shots: Sequence[int],
    *,
    stride_s: float,
    batch_size: int,
    pool_factor: int,
    rng: np.random.Generator,
    max_windows_per_shot: int = 0,
    n_streams: int = 48,
    mini_batch: int = 8,
) -> Iterator[g5.Group5WindowBatch]:
    """Interleave up to ``n_streams`` distinct shots into a reservoir shuffle pool."""
    bs = max(1, int(batch_size))
    if int(pool_factor) <= 1:
        yield from g5.iter_group5_windows(
            task_name,
            shots,
            stride_s=stride_s,
            batch_size=bs,
            max_windows_per_shot=max_windows_per_shot,
        )
        return

    shot_list = list(shots)
    if not shot_list:
        return
    k_streams = max(1, min(int(n_streams), len(shot_list)))
    chunks = [shot_list[i::k_streams] for i in range(k_streams)]
    iters = [
        iter(
            g5.iter_group5_windows(
                task_name,
                chunk,
                stride_s=stride_s,
                batch_size=max(1, int(mini_batch)),
                max_windows_per_shot=max_windows_per_shot,
            )
        )
        for chunk in chunks
        if chunk
    ]
    cap = 512 if task_name == "task_5-2" else 2048
    pool_target = max(bs, min(cap, int(pool_factor) * bs))
    pool: list[dict[str, Any]] = []
    rr = 0
    while iters or len(pool) >= bs:
        while iters and len(pool) < pool_target:
            idx = rr % len(iters)
            try:
                mb = next(iters[idx])
                rr = (idx + 1) % len(iters)
                n_m = len(mb.shot_ids)
                for j in range(n_m):
                    pool.append(
                        {
                            "shot_id": int(mb.shot_ids[j]),
                            "window_index": int(mb.window_indices[j]),
                            "cut_time_s": float(mb.cut_times_s[j]),
                            "history": {k: v[j] for k, v in mb.history.items()},
                            "future_response": {k: v[j] for k, v in mb.future_response.items()},
                            "targets": {k: v[j] for k, v in mb.targets.items()},
                        }
                    )
            except StopIteration:
                iters.pop(idx)
                if iters:
                    rr = idx % len(iters)
        if len(pool) >= bs:
            yield _pack_group5_entries(task_name, _pop_random_from_pool(pool, bs, rng))
        elif not iters:
            break
    if pool:
        yield _pack_group5_entries(task_name, _pop_random_from_pool(pool, len(pool), rng))


def _iter_tokamark_shuffled_epoch(
    task: tasks.TaskSpec,
    shots: Sequence[int],
    *,
    stride_s: float,
    history_s: float | None,
    batch_size: int,
    num_workers: int,
    pool_factor: int,
    rng: np.random.Generator,
) -> Iterator[harness.WindowBatch]:
    """Mix windows across many shots using a bounded sample-level reservoir shuffle pool."""
    bs = max(1, int(batch_size))
    if int(pool_factor) <= 1:
        yield from harness.train_windows(
            task,
            shots=shots,
            stride_s=stride_s,
            shuffle=True,
            history_s=history_s,
            batch_size=bs,
            num_workers=num_workers,
        )
        return

    cap = 4096 if task.markovian else 256
    eff_factor = int(pool_factor) if task.markovian else min(4, int(pool_factor))
    pool_target = max(bs, min(cap, max(2048 if task.markovian else bs, eff_factor * bs)))
    mini_bs = min(32, bs)
    raw = harness.train_windows(
        task,
        shots=shots,
        stride_s=stride_s,
        shuffle=True,
        history_s=history_s,
        batch_size=mini_bs,
        num_workers=max(16, int(num_workers)),
    )
    pool: list[dict[str, Any]] = []
    for mb in raw:
        n_m = len(mb.shot_ids)
        for j in range(n_m):
            pool.append(
                {
                    "shot_id": int(mb.shot_ids[j]),
                    "window_index": int(mb.window_indices[j]),
                    "inputs": {k: v[j] for k, v in mb.inputs.items()},
                    "actuators": {k: v[j] for k, v in mb.actuators.items()},
                    "targets": {k: v[j] for k, v in mb.targets.items()},
                    "last_valid": {k: v[j] for k, v in mb.last_valid.items()},
                }
            )
        while len(pool) >= pool_target:
            yield _pack_window_entries(_pop_random_from_pool(pool, bs, rng))
    while len(pool) >= bs:
        yield _pack_window_entries(_pop_random_from_pool(pool, bs, rng))
    if pool:
        yield _pack_window_entries(_pop_random_from_pool(pool, len(pool), rng))


def _iter_train_batches_endless(
    task: tasks.TaskSpec,
    cfg: BenchmarkAdaptConfigV3,
    *,
    num_workers: int,
    max_windows_per_shot: int = 0,
):
    validate_split_hygiene_v3("train", role="train")
    train_shots = list(tasks.split_shots("train"))
    rng = np.random.default_rng(cfg.seed)
    while True:
        shuffled = rng.permutation(train_shots).tolist()
        delivered = 0
        if is_group5_task(task.name):
            for b in _iter_group5_shuffled_epoch(
                task.name,
                shuffled,
                stride_s=cfg.stride_s,
                batch_size=cfg.batch_size,
                pool_factor=int(cfg.shuffle_pool_factor),
                rng=rng,
                max_windows_per_shot=max_windows_per_shot,
            ):
                delivered += 1
                yield b
        else:
            for b in _iter_tokamark_shuffled_epoch(
                task,
                shuffled,
                stride_s=cfg.stride_s,
                history_s=cfg.history_s,
                batch_size=cfg.batch_size,
                num_workers=num_workers,
                pool_factor=int(cfg.shuffle_pool_factor),
                rng=rng,
            ):
                delivered += 1
                yield b
        if delivered == 0:
            raise RuntimeError(f"Training loader delivered no windows for {task.name}")


def train_adapt_v3(
    task_name: str,
    cfg: BenchmarkAdaptConfigV3,
    out_dir: Path | str,
    device: str | torch.device = "auto",
    *,
    num_workers: int = 16,
    force: bool = False,
    group5_stats: g5.Group5TargetStats | None = None,
    pretrained_model: dv3.IGNITEv3Model | None = None,
) -> Path:
    """Mode 2 training: train strictly on ``train``, select ``best.pt`` on ``val_select``."""
    out_path = paths.prepare_write_root(Path(out_dir))
    best_path = out_path / "best.pt"
    last_path = out_path / "last.pt"
    if best_path.exists() and not force:
        raise FileExistsError(f"{best_path} exists; pass force=True to overwrite")
    if force:
        best_path.unlink(missing_ok=True)
        last_path.unlink(missing_ok=True)

    task = load_benchmark_task_v3(task_name, group5_stats=group5_stats)
    dev = (
        torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        if str(device) == "auto"
        else torch.device(device)
    )
    dv3.save_json_atomic(
        {"task": task.name, "cfg": asdict(cfg), "git_revision": baselines._GIT_REVISION},
        out_path / "config.json",
        indent=2,
    )
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    model = BenchmarkAdaptModelV3(task, cfg, pretrained_model=pretrained_model).to(dev)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    train_forward: Callable[..., dict[str, Tensor]] = model
    if bool(cfg.use_compile) and dev.type == "cuda":
        try:
            train_forward = torch.compile(model)
        except Exception as exc:
            print(f"[adapt_v3] torch.compile disabled (fallback to eager): {exc}", flush=True)
            train_forward = model
    opt = _build_adapt_optimizer(model, cfg)
    params = [p for p in model.parameters() if p.requires_grad]
    accum_steps = max(1, int(cfg.accum_steps))
    loss_type = str(cfg.loss_type or "mse")
    if loss_type not in ("mse", "smooth_nrmse"):
        raise ValueError(f"Unsupported loss_type {loss_type!r}; expected 'smooth_nrmse' or 'mse'")

    log_path = out_path / "train_log.csv"
    with log_path.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["step", "train_loss", "val_nrmse", "seconds"])

    def _validate(step_idx: int) -> float:
        validate_split_hygiene_v3("val_select", role="select")
        val_shots = _evenly_spaced_shots(tasks.split_shots("val_select"), int(cfg.val_shots))
        pred = _blind_to_targets_any(make_adapt_predict_fn_v3(ema, task, dev))
        if is_group5_task(task.name):
            assert group5_stats is not None
            batches_v = g5.iter_group5_windows(task.name, val_shots, batch_size=max(64, cfg.batch_size))
            res = _score_batches_multi_k(
                task,
                batches_v,
                lambda b: {"main": pred(b)},
                out_path / "val" / f"step_{step_idx:06d}",
                keys=("main",),
                group5_stats=group5_stats,
            )
            return float(res["main"]["nrmse"])
        res = harness.score(
            task,
            pred,
            out_path / "val" / f"step_{step_idx:06d}",
            split="val_select",
            shots=val_shots,
            history_s=cfg.history_s if not task.markovian else None,
            num_workers=num_workers,
            batch_size=max(128, cfg.batch_size),
        )
        return float(res.task_nrmse)

    stream = _iter_train_batches_endless(task, cfg, num_workers=num_workers)
    started = time.monotonic()
    best_nrmse = math.inf
    win_loss, win_n = 0.0, 0

    for step in range(1, int(cfg.max_steps) + 1):
        mult = _adapt_lr_mult(step - 1, cfg)
        for pg in opt.param_groups:
            pg["lr"] = pg["base_lr"] * mult

        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        finite = True
        for _ in range(accum_steps):
            batch = next(stream)
            in_phys, in_std, act_phys, lv_std, tgt_std, fut_phys, fut_std = _batch_to_tensors_v3(
                batch, task, dev, include_targets=True
            )
            model.train()
            with torch.autocast(
                device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")
            ):
                pred_std = train_forward(
                    in_phys,
                    in_std,
                    act_phys,
                    lv_std,
                    future_obs_phys=fut_phys,
                    future_obs_std=fut_std,
                )
            if loss_type == "smooth_nrmse":
                loss = masked_smooth_nrmse(
                    pred_std, tgt_std, huber_delta=float(cfg.huber_delta)
                )
            else:
                loss = headroom_direct.masked_mse(pred_std, tgt_std)
            lv = float(loss.detach())
            if not math.isfinite(lv):
                finite = False
            else:
                (loss / float(accum_steps)).backward()
                step_loss += lv / float(accum_steps)

        if finite:
            gn = float(torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip))
            if math.isfinite(gn):
                opt.step()
                win_loss += step_loss
                win_n += 1
            else:
                opt.zero_grad(set_to_none=True)
        else:
            opt.zero_grad(set_to_none=True)

        _update_ema(ema, model, min(cfg.ema_decay, (1 + step) / (10 + step)))

        if step == 1 or step % 200 == 0:
            elapsed_s = max(time.monotonic() - started, 1e-6)
            print(
                f"[adapt_v3] {task.name} ({cfg.init},{cfg.ft_mode}) step={step}/{cfg.max_steps} "
                f"loss={win_loss / max(win_n, 1):.5f} lr={opt.param_groups[0]['lr']:.2e} "
                f"({step / elapsed_s:.2f} step/s, elapsed={elapsed_s:.1f}s)",
                flush=True,
            )

        if (cfg.val_every > 0 and step % cfg.val_every == 0) or step == cfg.max_steps:
            val_nrmse = _validate(step)
            elapsed_s = time.monotonic() - started
            with log_path.open("a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(
                    [step, win_loss / max(win_n, 1), val_nrmse, f"{elapsed_s:.1f}"]
                )
            _save_adapt_ckpt(last_path, ema, cfg, task, step=step, val_nrmse=val_nrmse)
            improved = math.isfinite(val_nrmse) and val_nrmse < best_nrmse
            if improved:
                best_nrmse = val_nrmse
                _save_adapt_ckpt(best_path, ema, cfg, task, step=step, val_nrmse=val_nrmse)
            print(
                f"[adapt_v3] {task.name} VAL step={step}/{cfg.max_steps} "
                f"val_select_nrmse={val_nrmse:.4f} best={best_nrmse:.4f}"
                f"{' *BEST*' if improved else ''} (elapsed={elapsed_s:.1f}s)",
                flush=True,
            )
            win_loss, win_n = 0.0, 0

    if not best_path.exists():
        raise RuntimeError(f"{task.name}: no finite val_select NRMSE observed; best.pt not created")
    return best_path


def eval_adapt_v3(
    task_name: str,
    ckpt_path: Path | str,
    out_dir: Path | str,
    device: str | torch.device = "auto",
    *,
    split: str = "val_report",
    allow_sealed_test: bool = False,
    sealed_test_log: Path | str = DEFAULT_SEALED_TEST_LOG,
    group5_stats: g5.Group5TargetStats | None = None,
    num_workers: int = 16,
    batch_size: int = 64,
    max_shots: int = 0,
    max_windows_per_shot: int = 0,
) -> dict[str, Any]:
    """Mode 2 evaluation of a saved ``best.pt`` checkpoint with strict sealed-test guard."""
    task = load_benchmark_task_v3(task_name, group5_stats=group5_stats)
    dev = (
        torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        if str(device) == "auto"
        else torch.device(device)
    )
    model, cfg, saved = load_adapt_model_v3(task, ckpt_path, dev)
    mode_tag = f"adapt_{cfg.init}_{cfg.readout_mode}_{cfg.ft_mode}"
    check_sealed_test_guard(
        split,
        task_name=task.name,
        mode=mode_tag,
        allow_sealed_test=allow_sealed_test,
        sealed_test_log=sealed_test_log,
    )
    out_path = paths.prepare_write_root(Path(out_dir))
    shots = _evenly_spaced_shots(tasks.split_shots(split), max_shots) if max_shots > 0 else tasks.split_shots(split)
    pred_fn = _blind_to_targets_any(make_adapt_predict_fn_v3(model, task, dev))

    if is_group5_task(task.name):
        assert group5_stats is not None
        batches_v = g5.iter_group5_windows(
            task.name, shots, batch_size=int(batch_size), max_windows_per_shot=int(max_windows_per_shot)
        )
        scored = _score_batches_multi_k(
            task,
            batches_v,
            lambda b: {"main": pred_fn(b)},
            out_path / f"eval_{split}",
            keys=("main",),
            group5_stats=group5_stats,
        )["main"]
    else:
        res = harness.score(
            task,
            pred_fn,
            out_path / f"eval_{split}",
            split=split,
            shots=shots,
            history_s=cfg.history_s if not task.markovian else None,
            num_workers=min(int(num_workers), max(1, len(shots))),
            batch_size=int(batch_size),
        )
        per_shot_vals = res.per_shot["NRMSE"].dropna().to_numpy(dtype=np.float64)
        ci_lo, ci_hi = headroom_table.bootstrap_ci(per_shot_vals)
        scored = {
            "nrmse": float(res.task_nrmse),
            "ci_lo": float(ci_lo),
            "ci_hi": float(ci_hi),
            "n_shots": int(len(res.per_shot)),
            "n_windows": int(res.n_windows),
            "per_signal": [
                {"feature_name": str(r.feature_name), "nrmse": float(r.NRMSE)}
                for r in res.per_signal.itertuples(index=False)
            ],
        }

    ckpt_sha = hashlib.sha256(Path(ckpt_path).read_bytes()).hexdigest()
    record: dict[str, Any] = {
        "task": task.name,
        "mode": "adapt",
        "init": cfg.init,
        "readout_mode": cfg.readout_mode,
        "ft_mode": cfg.ft_mode,
        "predictor": f"ignite_v3_{mode_tag}",
        "split": split,
        "history_s": cfg.history_s,
        "nrmse": scored["nrmse"],
        "ci_lo": scored["ci_lo"],
        "ci_hi": scored["ci_hi"],
        "n_shots": scored["n_shots"],
        "n_windows": scored["n_windows"],
        "per_signal": scored["per_signal"],
        "best_step": int(saved.get("step", 0)),
        "checkpoint_path": str(Path(ckpt_path).resolve()),
        "checkpoint_sha256": ckpt_sha,
        "scored_blind": True,
        "date": datetime.now(timezone.utc).isoformat(),
    }
    dv3.save_json_atomic(record, out_path / "score.json", indent=2)

    if split == "test":
        record_sealed_test_done(
            task.name,
            mode_tag,
            {
                "nrmse": record["nrmse"],
                "n_shots": record["n_shots"],
                "n_windows": record["n_windows"],
                "checkpoint_sha256": ckpt_sha,
            },
            sealed_test_log=sealed_test_log,
        )
    return record


# ---------------------------------------------------------------------------
# Aggregator across all 17 tasks (14 TokaMark + 3 Group 5)
# ---------------------------------------------------------------------------


def _read_json_safe(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
        return doc if isinstance(doc, dict) else None
    except Exception:
        return None


def _fmt_num(val: float | None, digits: int = 4) -> str:
    if val is None or not math.isfinite(float(val)):
        return "—"
    return f"{float(val):.{digits}f}"


def aggregate_benchmark_results_v3(
    *,
    runs_root: Path | str = DEFAULT_RUNS_ROOT,
    eval_dir: Path | str = DEFAULT_EVAL_DIR,
    task_names: Sequence[str] = ALL_BENCHMARK_TASKS,
    output_stem: str = "benchmarks_v3_summary",
) -> dict[str, Any]:
    """Aggregate Mode-1 unified and Mode-2 adapted/scratch scores across all 17 tasks."""
    r_root = Path(runs_root)
    e_dir = paths.prepare_write_root(Path(eval_dir))

    rows: list[dict[str, Any]] = []
    for tname in task_names:
        pub_tm = tasks.PUBLISHED.get(tname, {})
        pub_g5 = g5.PUBLISHED_GROUP5.get(tname, {})
        tokamind_ref = pub_tm.get("tokamind_rerun") or pub_g5.get("tokamind")
        gentoka_ref = pub_tm.get("gentoka") or pub_g5.get("gentoka")

        uni = (
            _read_json_safe(e_dir / tname / "score.json")
            or _read_json_safe(e_dir / "unified" / tname / "score.json")
            or _read_json_safe(r_root / "unified" / tname / "score.json")
            or _read_json_safe(r_root / tname / "score.json")
        )
        ad_pre = _read_json_safe(r_root / "adapt" / tname / "pretrained" / "score.json")
        ad_scr = _read_json_safe(r_root / "adapt" / tname / "scratch" / "score.json")

        gain_pct = None
        if ad_pre and ad_scr and ad_scr.get("nrmse") and float(ad_scr["nrmse"]) > 0:
            gain_pct = 100.0 * (float(ad_scr["nrmse"]) - float(ad_pre["nrmse"])) / float(ad_scr["nrmse"])

        rows.append(
            {
                "task": tname,
                "tokamind_ref": tokamind_ref,
                "gentoka_ref": gentoka_ref,
                "unified_k1": uni.get("nrmse_k1") if uni else None,
                "unified_k16": uni.get("nrmse_kmax") if uni else None,
                "unified_ev": uni.get("nrmse_expected_value") if uni else None,
                "unified_curve": uni.get("nrmse_ensemble_curve") if uni else None,
                "unified_split": uni.get("split") if uni else None,
                "unified_n_shots": uni.get("n_shots") if uni else None,
                "unified_n_windows": uni.get("n_windows") if uni else None,
                "adapt_pretrained": ad_pre.get("nrmse") if ad_pre else None,
                "adapt_scratch": ad_scr.get("nrmse") if ad_scr else None,
                "pretrain_gain_pct": gain_pct,
                "adapt_split": ad_pre.get("split") if ad_pre else None,
            }
        )

    def _macro_avg(subset: list[dict[str, Any]], key: str) -> float | None:
        vals = [float(r[key]) for r in subset if r.get(key) is not None and math.isfinite(float(r[key]))]
        return float(np.mean(vals)) if vals else None

    g14_rows = [r for r in rows if not is_group5_task(r["task"])]
    g5_rows = [r for r in rows if is_group5_task(r["task"])]
    macro = {
        "g1_g4": {
            "n_tasks": len([r for r in g14_rows if r["unified_k16"] is not None or r["adapt_pretrained"] is not None]),
            "tokamind_ref": _macro_avg(g14_rows, "tokamind_ref"),
            "gentoka_ref": _macro_avg(g14_rows, "gentoka_ref"),
            "unified_k1": _macro_avg(g14_rows, "unified_k1"),
            "unified_k16": _macro_avg(g14_rows, "unified_k16"),
            "unified_ev": _macro_avg(g14_rows, "unified_ev"),
            "adapt_pretrained": _macro_avg(g14_rows, "adapt_pretrained"),
            "adapt_scratch": _macro_avg(g14_rows, "adapt_scratch"),
        },
        "g5": {
            "n_tasks": len([r for r in g5_rows if r["unified_k16"] is not None or r["adapt_pretrained"] is not None]),
            "tokamind_ref": _macro_avg(g5_rows, "tokamind_ref"),
            "gentoka_ref": _macro_avg(g5_rows, "gentoka_ref"),
            "unified_k1": _macro_avg(g5_rows, "unified_k1"),
            "unified_k16": _macro_avg(g5_rows, "unified_k16"),
            "unified_ev": _macro_avg(g5_rows, "unified_ev"),
            "adapt_pretrained": _macro_avg(g5_rows, "adapt_pretrained"),
            "adapt_scratch": _macro_avg(g5_rows, "adapt_scratch"),
        },
    }

    payload = {
        "benchmark": "IGNITE MAST v3 (5 ms) — All 14 TokaMark G1–G4 + 3 GenToka G5 Tasks",
        "runs_root": str(r_root),
        "macro_averages": macro,
        "tasks": rows,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    dv3.save_json_atomic(payload, e_dir / f"{output_stem}.json", indent=2)

    lines = [
        "# IGNITE MAST v3 (5 ms) Benchmark Summary (14 TokaMark + 3 Group 5)",
        "",
        "| Task | TokaMind (`test`) | GenToka (`test`) | v3 Unified K=1 | v3 Unified K=16 | v3 Unified EV | v3 Adapt Pretrained | v3 Adapt Scratch | Pretrain Gain |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        gain_s = f"{r['pretrain_gain_pct']:+.1f}%" if r["pretrain_gain_pct"] is not None else "—"
        lines.append(
            "| "
            + " | ".join(
                [
                    r["task"].removeprefix("task_"),
                    _fmt_num(r["tokamind_ref"]),
                    _fmt_num(r["gentoka_ref"]),
                    _fmt_num(r["unified_k1"]),
                    _fmt_num(r["unified_k16"]),
                    _fmt_num(r["unified_ev"]),
                    _fmt_num(r["adapt_pretrained"]),
                    _fmt_num(r["adapt_scratch"]),
                    gain_s,
                ]
            )
            + " |"
        )
    for label, m_dict in (("G1–G4 Macro Avg", macro["g1_g4"]), ("G5 Macro Avg", macro["g5"])):
        lines.append(
            "| "
            + " | ".join(
                [
                    f"**{label}**",
                    _fmt_num(m_dict["tokamind_ref"]),
                    _fmt_num(m_dict["gentoka_ref"]),
                    _fmt_num(m_dict["unified_k1"]),
                    _fmt_num(m_dict["unified_k16"]),
                    _fmt_num(m_dict["unified_ev"]),
                    _fmt_num(m_dict["adapt_pretrained"]),
                    _fmt_num(m_dict["adapt_scratch"]),
                    "—",
                ]
            )
            + " |"
        )
    lines.append("")
    md_path = e_dir / f"{output_stem}.md"
    tmp_md = md_path.with_name(f"{md_path.name}.{os.getpid()}.tmp")
    try:
        tmp_md.write_text("\n".join(lines), encoding="utf-8")
        os.replace(tmp_md, md_path)
    finally:
        tmp_md.unlink(missing_ok=True)
    return payload
