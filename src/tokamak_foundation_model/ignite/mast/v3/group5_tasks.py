"""GenToka Group 5 actuator action inversion tasks (5-1, 5-2, 5-3) matching arXiv:2611.08153 Table 4 & Eq. 14."""

from __future__ import annotations

import functools
import json
import math
import os
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .. import cache, harness, tasks, transform
from . import actuators, timebase

GROUP5_TASKS: tuple[str, ...] = ("task_5-1", "task_5-2", "task_5-3")

GROUP5_PF_CHANNELS: tuple[str, ...] = (
    "XDC_PF_F_P1",
    "XDC_PF_F_P2",
    "XDC_PF_F_P4",
    "XDC_PF_F_P5",
)
GROUP5_VALVE_CHANNELS: tuple[str, ...] = actuators.GROUP5_VALVE_CHANNELS  # G1, G2, G3, G4, G11, G12

GAS_VALVE_G5_SIGNAL: str = "gas_injection-valve_voltage_g5"
PF_VOLTAGE_SIGNAL: str = "pf_active-coil_voltage"
TOKAMARK_ZARR_DEFAULT: Path = Path("/models/mast/tokamark/v1")
TOKAMARK_OUTLIER_YAML_DEFAULT: Path = Path(
    "/models/tokamind/tokamark/src/MAST_tools/metadata/random_split_outlier_metadata.yaml"
)
GROUP5_TARGET_DT: float = 0.00025  # 4 kHz (matches TokaMark actuator grid)
GROUP5_RMS_Z_THRESH_DEFAULT: float = 10.0  # Train-only MAD shot-RMS filter for corrupt MV spikes


def _resolve_outlier_yaml_path(outlier_metadata_file: Path | str | None = None) -> Path | None:
    """Resolve TokaMark's ``random_split_outlier_metadata.yaml`` path if available."""
    if outlier_metadata_file is not None:
        p = Path(outlier_metadata_file)
        return p if p.is_file() else None
    try:
        from MAST_tools.utils.path_utils import RANDOM_SPLIT_OUTLIER_METADATA_FILE

        p = Path(RANDOM_SPLIT_OUTLIER_METADATA_FILE)
        if p.is_file():
            return p
    except Exception:
        pass
    return TOKAMARK_OUTLIER_YAML_DEFAULT if TOKAMARK_OUTLIER_YAML_DEFAULT.is_file() else None


@functools.lru_cache(maxsize=8)
def _load_outlier_map_cached(path_str: str) -> dict[int, frozenset[str]]:
    import yaml

    raw = yaml.safe_load(Path(path_str).read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        return {}
    out: dict[int, frozenset[str]] = {}
    for k, v in raw.items():
        try:
            shot_i = int(k)
        except (TypeError, ValueError):
            continue
        if isinstance(v, (list, tuple, set, frozenset)):
            out[shot_i] = frozenset(str(x) for x in v)
    return out


def load_tokamark_outlier_map(
    outlier_metadata_file: Path | str | None = None,
) -> dict[int, frozenset[str]]:
    """Load TokaMark's per-shot outlier signal map ``{shot_id: frozenset(signals)}``."""
    resolved = _resolve_outlier_yaml_path(outlier_metadata_file)
    if resolved is None:
        return {}
    return _load_outlier_map_cached(str(resolved.resolve()))

# Published Group 5 test NRMSE from GenToka (arXiv:2611.08153 Tables 2, 3, 5).
PUBLISHED_GROUP5: dict[str, dict[str, float]] = {
    "task_5-1": {
        "tokamind": 0.1386,
        "gentoka": 0.0750,
        "scratch": 0.0822,
        "lstm": 0.1431,
        "cnn": 0.2927,
    },
    "task_5-2": {
        "tokamind": 0.3206,
        "gentoka": 0.3065,
        "scratch": 0.3234,
        "lstm": 0.3731,
        "cnn": 0.4603,
    },
    "task_5-3": {
        "tokamind": 0.2503,
        "gentoka": 0.2024,
        "scratch": 0.2335,
        "lstm": 0.3410,
        "cnn": 0.4440,
    },
}

PUBLISHED_GROUP5_COMPONENTS: dict[str, dict[str, dict[str, float]]] = {
    "task_5-1": {
        "XDC_PF_F_P1": {"tokamind": 0.1545, "gentoka": 0.0706},
        "XDC_PF_F_P2": {"tokamind": 0.0710, "gentoka": 0.0360},
        "XDC_PF_F_P4": {"tokamind": 0.1437, "gentoka": 0.0825},
        "XDC_PF_F_P5": {"tokamind": 0.1507, "gentoka": 0.0881},
    },
    "task_5-2": {
        "G1": {"tokamind": 0.2930, "gentoka": 0.2842},
        "G2": {"tokamind": 0.2874, "gentoka": 0.2761},
        "G3": {"tokamind": 0.2921, "gentoka": 0.2808},
        "G4": {"tokamind": 0.2982, "gentoka": 0.2850},
        "G11": {"tokamind": 0.3110, "gentoka": 0.2950},
        "G12": {"tokamind": 0.3130, "gentoka": 0.2960},
    },
    "task_5-3": {
        "G1": {"tokamind": 0.2327, "gentoka": 0.1910},
        "G2": {"tokamind": 0.2304, "gentoka": 0.1863},
        "G3": {"tokamind": 0.2312, "gentoka": 0.1888},
        "G4": {"tokamind": 0.2344, "gentoka": 0.1889},
        "G11": {"tokamind": 0.2444, "gentoka": 0.1918},
        "G12": {"tokamind": 0.2450, "gentoka": 0.1944},
    },
}

_MAG_DIAG_SIGNALS: tuple[str, ...] = (
    "magnetics-flux_loop_flux",
    "magnetics-b_field_pol_probe_ccbv_field",
    "magnetics-b_field_pol_probe_obr_field",
    "magnetics-b_field_pol_probe_obv_field",
    "magnetics-b_field_tor_probe_saddle_voltage",
)
_CURRENTS_SIGNALS: tuple[str, ...] = (
    "pf_active-coil_current",
    "pf_active-solenoid_current",
    "summary-ip",
)
_FUELING_ACT_HISTORY_SIGNALS: tuple[str, ...] = (
    "pulse_schedule-i_plasma",
    "pulse_schedule-n_e_line",
    "summary-power_nbi",
    "gas_injection-total_injected",
    GAS_VALVE_G5_SIGNAL,
)


@dataclass(frozen=True)
class Group5TaskSpec:
    """Exact Table 4 schema for a GenToka Group 5 actuator action inversion task."""

    name: str
    markovian: bool
    history_s: float
    output_s: float
    stride_s: float
    history_signals: tuple[str, ...]
    future_response_signals: tuple[str, ...]
    optional_future_signals: tuple[str, ...]
    target_signal: str
    target_components: tuple[str, ...]
    target_dt: float = GROUP5_TARGET_DT
    thomson_history_s: float | None = None

    @property
    def n_target_steps(self) -> int:
        return int(round(self.output_s / self.target_dt))

    @property
    def n_target_components(self) -> int:
        return len(self.target_components)

    @property
    def history_frames_5ms(self) -> int:
        return int(round(self.history_s / timebase.DT_FRAME_S))

    @property
    def output_frames_5ms(self) -> int:
        return int(round(self.output_s / timebase.DT_FRAME_S))


GROUP5_SPECS: dict[str, Group5TaskSpec] = {
    "task_5-1": Group5TaskSpec(
        name="task_5-1",
        markovian=True,
        history_s=0.005,
        output_s=0.025,
        stride_s=0.001,
        history_signals=(
            *_MAG_DIAG_SIGNALS,
            *_CURRENTS_SIGNALS,
            PF_VOLTAGE_SIGNAL,
            "summary-power_nbi",
        ),
        future_response_signals=(
            "pf_active-coil_current",
            "pf_active-solenoid_current",
            "summary-ip",
        ),
        optional_future_signals=("equilibrium-lcfs_r", "equilibrium-lcfs_z"),
        target_signal=PF_VOLTAGE_SIGNAL,
        target_components=GROUP5_PF_CHANNELS,
        target_dt=GROUP5_TARGET_DT,
    ),
    "task_5-2": Group5TaskSpec(
        name="task_5-2",
        markovian=False,
        history_s=0.150,
        output_s=0.050,
        stride_s=0.001,
        history_signals=(
            *_MAG_DIAG_SIGNALS,
            *_CURRENTS_SIGNALS,
            "interferometer-n_e_line",
            "thomson_scattering-t_e",
            "thomson_scattering-n_e",
            *_FUELING_ACT_HISTORY_SIGNALS,
        ),
        future_response_signals=("thomson_scattering-n_e",),
        optional_future_signals=(),
        target_signal=GAS_VALVE_G5_SIGNAL,
        target_components=GROUP5_VALVE_CHANNELS,
        target_dt=GROUP5_TARGET_DT,
        thomson_history_s=0.005,
    ),
    "task_5-3": Group5TaskSpec(
        name="task_5-3",
        markovian=True,
        history_s=0.005,
        output_s=0.050,
        stride_s=0.001,
        history_signals=(
            "thomson_scattering-t_e",
            "thomson_scattering-n_e",
            "spectrometer_visible-filter_spectrometer_dalpha_voltage",
            "soft_x_rays-horizontal_cam_upper",
            "soft_x_rays-horizontal_cam_lower",
            *_FUELING_ACT_HISTORY_SIGNALS,
        ),
        future_response_signals=(
            "spectrometer_visible-filter_spectrometer_dalpha_voltage",
        ),
        optional_future_signals=(),
        target_signal=GAS_VALVE_G5_SIGNAL,
        target_components=GROUP5_VALVE_CHANNELS,
        target_dt=GROUP5_TARGET_DT,
    ),
}


def get_group5_spec(task_name: str) -> Group5TaskSpec:
    """Return the frozen :class:`Group5TaskSpec` for ``task_5-1``, ``task_5-2``, or ``task_5-3``."""
    if task_name not in GROUP5_SPECS:
        raise ValueError(f"Unknown Group 5 task {task_name!r}; expected one of {GROUP5_TASKS}")
    return GROUP5_SPECS[task_name]


# ---------------------------------------------------------------------------
# FAIR-MAST / TokaMark v1 Gas Valve & PF Voltage Loaders
# ---------------------------------------------------------------------------


def load_g5_gas_valves(
    shot_id: int | str,
    *,
    zarr_root: Path | str = TOKAMARK_ZARR_DEFAULT,
    level2_dir: Path | str = actuators.LEVEL2_DEFAULT,
    target_dt: float = GROUP5_TARGET_DT,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Load the 6 GenToka Group 5 gas-valve voltages ``(G1,G2,G3,G4,G11,G12)`` in Volts.

    Reads ``tokamark/v1/<shot>.zarr/gas_injection/valve_voltage`` (4 kHz) first and falls
    back to ``fairmast/level2/<shot>.zarr/gas_injection/valve_voltage`` (20 kHz, boxcar
    downsampled onto ``target_dt`` if finer than ``target_dt``). Returns ``(values (6, T),
    times (T,))`` float64, or ``None`` if any of the 6 Group 5 valves is absent.
    """
    import zarr

    shot = int(shot_id)
    candidates = [
        Path(zarr_root) / f"{shot}.zarr" / "gas_injection",
        Path(level2_dir) / f"{shot}.zarr" / "gas_injection",
    ]
    for gas_dir in candidates:
        if not gas_dir.is_dir():
            continue
        try:
            grp = zarr.open_group(str(gas_dir), mode="r")
            if "valve_voltage" not in grp or "valve_channel" not in grp or "time" not in grp:
                continue
            vv = np.asarray(grp["valve_voltage"][:], dtype=np.float64)
            t = np.asarray(grp["time"][:], dtype=np.float64).reshape(-1)
            vc_raw = grp["valve_channel"][:]
        except Exception:
            continue

        if vv.ndim != 2 or t.size < 2 or vv.shape[1] != t.size or len(vc_raw) != vv.shape[0]:
            continue

        name_to_idx = {
            actuators.normalize_valve_channel_name(ch): i for i, ch in enumerate(vc_raw)
        }
        if not all(v in name_to_idx for v in GROUP5_VALVE_CHANNELS):
            continue

        sel = np.stack([vv[name_to_idx[v]] for v in GROUP5_VALVE_CHANNELS], axis=0)  # (6, T)
        dt_native = float(np.median(np.diff(t[: min(100, t.size)])))
        if not (math.isfinite(dt_native) and dt_native > 0.0):
            continue

        # If native rate is an integer multiple faster than target_dt (e.g. level2 20 kHz vs 4 kHz),
        # block-average onto target_dt so window sample counts match TokaMark's 4 kHz grid.
        ratio = float(target_dt) / dt_native
        stride = int(round(ratio))
        if stride > 1 and abs(ratio - stride) < 1e-2:
            n_blocks = sel.shape[1] // stride
            if n_blocks < 2:
                continue
            trimmed = sel[:, : n_blocks * stride].reshape(len(GROUP5_VALVE_CHANNELS), n_blocks, stride)
            with np.errstate(invalid="ignore"):
                sel_ds = np.nanmean(trimmed, axis=-1)
            t_ds = t[: n_blocks * stride].reshape(n_blocks, stride).mean(axis=-1)
            return sel_ds, t_ds
        return sel, t
    return None


def load_g5_gas_valves_cached_signal(
    shot_id: int | str,
    *,
    zarr_root: Path | str = TOKAMARK_ZARR_DEFAULT,
    level2_dir: Path | str = actuators.LEVEL2_DEFAULT,
    target_dt: float = GROUP5_TARGET_DT,
) -> cache.CachedSignal | None:
    """Return Group 5 gas valves as a :class:`cache.CachedSignal` ``(6, T)`` in physical Volts."""
    loaded = load_g5_gas_valves(
        shot_id, zarr_root=zarr_root, level2_dir=level2_dir, target_dt=target_dt
    )
    if loaded is None:
        return None
    vals, ts = loaded
    dt = float(np.median(np.diff(ts[: min(100, ts.size)])))
    # CachedSignal uses centre timestamps t0 + (i + 0.5) * dt, so shift t0 by -0.5 * dt.
    return cache.CachedSignal(
        values=vals.astype(np.float32),
        t0=float(ts[0]) - 0.5 * dt,
        dt=dt,
    )


def load_pf_voltages_4ch(
    shot_id: int | str,
    *,
    cache_v1_dir: Path | str = timebase.CACHE_V1_DEFAULT,
    zarr_root: Path | str = TOKAMARK_ZARR_DEFAULT,
    pf_stats: transform.ChannelStats | None = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Load the 4 PF-coil voltage traces (P1, P2, P4, P5) in physical Volts."""
    shot = int(shot_id)
    h5_path = Path(cache_v1_dir) / "shots" / f"{shot}.h5"
    if h5_path.is_file():
        try:
            sd = cache.read_shot(h5_path, [PF_VOLTAGE_SIGNAL])
            cs = sd.get(PF_VOLTAGE_SIGNAL)
            if cs is not None and cs.values.shape[-1] > 0:
                st = pf_stats
                if st is None:
                    st = transform.load_stats(Path(cache_v1_dir) / "stats.npz")[PF_VOLTAGE_SIGNAL]
                phys = transform.to_physical(cs.values, st).astype(np.float64)
                if phys.ndim == 2 and phys.shape[0] == 4:
                    ts = timebase.sample_times(phys.shape[1], cs.t0, cs.dt)
                    return phys, ts
        except Exception:
            pass

    import zarr

    pf_dir = Path(zarr_root) / f"{shot}.zarr" / "pf_active"
    if not pf_dir.is_dir():
        return None
    try:
        grp = zarr.open_group(str(pf_dir), mode="r")
        vv = np.asarray(grp["coil_voltage"][:], dtype=np.float64)
        ts = np.asarray(grp["time"][:], dtype=np.float64).reshape(-1)
        if vv.ndim == 2 and vv.shape[0] >= 4 and vv.shape[1] == ts.size:
            return vv[:4], ts
    except Exception:
        return None
    return None


# ---------------------------------------------------------------------------
# Train-Split Global Target Standard Deviations (NEVER touches test!)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Group5TargetStats:
    """Train-split global target mean/std for Group 5 NRMSE normalization (Eq. 14)."""

    pf_voltage_mean: float
    pf_voltage_std: float
    pf_voltage_component_std: dict[str, float]
    gas_valve_mean: float
    gas_valve_std: float
    gas_valve_component_std: dict[str, float]
    n_train_shots_pf: int
    n_train_shots_gas: int

    def std_for_signal(self, signal_name: str) -> float:
        if signal_name == PF_VOLTAGE_SIGNAL:
            return float(self.pf_voltage_std)
        if signal_name == GAS_VALVE_G5_SIGNAL:
            return float(self.gas_valve_std)
        raise KeyError(f"No Group 5 std for signal {signal_name!r}")

    def std_map(self) -> dict[str, float]:
        return {
            PF_VOLTAGE_SIGNAL: float(self.pf_voltage_std),
            GAS_VALVE_G5_SIGNAL: float(self.gas_valve_std),
            **{c: float(self.pf_voltage_std) for c in GROUP5_PF_CHANNELS},
            **{c: float(self.gas_valve_std) for c in GROUP5_VALVE_CHANNELS},
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "pf_voltage_mean": float(self.pf_voltage_mean),
            "pf_voltage_std": float(self.pf_voltage_std),
            "pf_voltage_component_std": {
                k: float(v) for k, v in self.pf_voltage_component_std.items()
            },
            "gas_valve_mean": float(self.gas_valve_mean),
            "gas_valve_std": float(self.gas_valve_std),
            "gas_valve_component_std": {
                k: float(v) for k, v in self.gas_valve_component_std.items()
            },
            "n_train_shots_pf": int(self.n_train_shots_pf),
            "n_train_shots_gas": int(self.n_train_shots_gas),
        }

    @classmethod
    def from_dict(cls, doc: Mapping[str, Any]) -> Group5TargetStats:
        return cls(
            pf_voltage_mean=float(doc["pf_voltage_mean"]),
            pf_voltage_std=float(doc["pf_voltage_std"]),
            pf_voltage_component_std={
                str(k): float(v) for k, v in doc["pf_voltage_component_std"].items()
            },
            gas_valve_mean=float(doc["gas_valve_mean"]),
            gas_valve_std=float(doc["gas_valve_std"]),
            gas_valve_component_std={
                str(k): float(v) for k, v in doc["gas_valve_component_std"].items()
            },
            n_train_shots_pf=int(doc["n_train_shots_pf"]),
            n_train_shots_gas=int(doc["n_train_shots_gas"]),
        )

    def save(self, path: Path | str) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(f"{p.name}.{os.getpid()}.tmp")
        try:
            tmp.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
            os.replace(tmp, p)
        finally:
            tmp.unlink(missing_ok=True)
        return p

    @classmethod
    def load(cls, path: Path | str) -> Group5TargetStats:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def fit_group5_target_stats(
    train_shots: Sequence[int | str],
    *,
    val_shots: Sequence[int | str] = (),
    test_shots: Sequence[int | str] = (),
    cache_v1_dir: Path | str = timebase.CACHE_V1_DEFAULT,
    zarr_root: Path | str = TOKAMARK_ZARR_DEFAULT,
    level2_dir: Path | str = actuators.LEVEL2_DEFAULT,
    max_shots: int = 0,
    seed: int = 0,
    remove_outliers: bool = True,
    outlier_metadata_file: Path | str | None = None,
    rms_z_thresh: float = GROUP5_RMS_Z_THRESH_DEFAULT,
) -> Group5TargetStats:
    """Compute train-split global target stds for Group 5 (strictly never touches val/test).

    When ``remove_outliers=True`` (default), applies TokaMark's
    ``random_split_outlier_metadata.yaml`` exclusion followed by a train-only robust MAD
    shot-RMS filter (``rms <= median + rms_z_thresh * 1.4826 * MAD`` when ``>= 20`` shots
    are present) so rare corrupt megavolt ADC spikes (e.g. MAST shots 28235/28311/28313/28314
    reaching 0.45–9.96 MV on P4/P5) do not inflate the Eq. 14 NRMSE denominator.
    """
    train_sorted = sorted({int(s) for s in train_shots})
    if not train_sorted:
        raise ValueError("fit_group5_target_stats: train_shots cannot be empty")
    forbidden = {int(s) for s in val_shots} | {int(s) for s in test_shots}
    overlap = set(train_sorted) & forbidden
    if overlap:
        raise ValueError(
            f"fit_group5_target_stats: train_shots overlaps val/test on {len(overlap)} shots"
        )

    if max_shots > 0 and len(train_sorted) > int(max_shots):
        rng = np.random.default_rng(int(seed))
        shots_sel = sorted(
            int(s) for s in rng.choice(train_sorted, size=int(max_shots), replace=False)
        )
    else:
        shots_sel = train_sorted

    outlier_map = (
        load_tokamark_outlier_map(outlier_metadata_file) if remove_outliers else {}
    )

    v1_path = Path(cache_v1_dir)
    pf_stats_v1 = None
    if (v1_path / "stats.npz").is_file():
        pf_stats_v1 = transform.load_stats(v1_path / "stats.npz").get(PF_VOLTAGE_SIGNAL)

    pf_rows: list[tuple[float, np.ndarray, np.ndarray, np.ndarray]] = []
    gas_rows: list[tuple[float, np.ndarray, np.ndarray, np.ndarray]] = []

    for shot in shots_sel:
        flagged = outlier_map.get(shot, frozenset())

        if PF_VOLTAGE_SIGNAL not in flagged:
            pf = load_pf_voltages_4ch(
                shot, cache_v1_dir=v1_path, zarr_root=zarr_root, pf_stats=pf_stats_v1
            )
            if pf is not None:
                vals, _ = pf
                ok = np.isfinite(vals)
                if ok.any():
                    cnt = np.zeros(4, dtype=np.int64)
                    s1 = np.zeros(4, dtype=np.float64)
                    s2 = np.zeros(4, dtype=np.float64)
                    for c in range(4):
                        vc = vals[c, ok[c]]
                        cnt[c] = vc.size
                        s1[c] = float(vc.sum())
                        s2[c] = float((vc * vc).sum())
                    rms = math.sqrt(float(s2.sum()) / max(int(cnt.sum()), 1))
                    pf_rows.append((rms, cnt, s1, s2))

        if GAS_VALVE_G5_SIGNAL not in flagged and "gas_injection-valve_voltage" not in flagged:
            gv = load_g5_gas_valves(shot, zarr_root=zarr_root, level2_dir=level2_dir)
            if gv is not None:
                vals, _ = gv
                ok = np.isfinite(vals)
                if ok.any():
                    cnt = np.zeros(6, dtype=np.int64)
                    s1 = np.zeros(6, dtype=np.float64)
                    s2 = np.zeros(6, dtype=np.float64)
                    for c in range(6):
                        vc = vals[c, ok[c]]
                        cnt[c] = vc.size
                        s1[c] = float(vc.sum())
                        s2[c] = float((vc * vc).sum())
                    rms = math.sqrt(float(s2.sum()) / max(int(cnt.sum()), 1))
                    gas_rows.append((rms, cnt, s1, s2))

    def _aggregate_rows(
        rows: list[tuple[float, np.ndarray, np.ndarray, np.ndarray]],
        n_ch: int,
        names: tuple[str, ...],
    ) -> tuple[float, float, dict[str, float], int]:
        kept = rows
        if remove_outliers and float(rms_z_thresh) > 0.0 and len(rows) >= 20:
            rmss = np.asarray([r[0] for r in rows], dtype=np.float64)
            med = float(np.median(rmss))
            mad_sigma = float(1.4826 * np.median(np.abs(rmss - med)))
            if mad_sigma > 0.0:
                thr = med + float(rms_z_thresh) * mad_sigma
                filtered = [r for r in rows if r[0] <= thr]
                if filtered:
                    kept = filtered
        cnt = np.zeros(n_ch, dtype=np.int64)
        s1 = np.zeros(n_ch, dtype=np.float64)
        s2 = np.zeros(n_ch, dtype=np.float64)
        for _, c_i, sm_i, sq_i in kept:
            cnt += c_i
            s1 += sm_i
            s2 += sq_i
        tot_n = int(cnt.sum())
        if tot_n <= 1:
            return 0.0, 1.0, {n: 1.0 for n in names}, len(kept)
        mu = float(s1.sum() / tot_n)
        var = max(float(s2.sum() / tot_n) - mu * mu, 1e-12)
        comp_sd: dict[str, float] = {}
        for i, n in enumerate(names):
            if cnt[i] > 1:
                m_i = float(s1[i] / cnt[i])
                v_i = max(float(s2[i] / cnt[i]) - m_i * m_i, 1e-12)
                comp_sd[n] = math.sqrt(v_i)
            else:
                comp_sd[n] = math.sqrt(var)
        return mu, math.sqrt(var), comp_sd, len(kept)

    pf_mu, pf_sd, pf_comp, n_pf_shots = _aggregate_rows(pf_rows, 4, GROUP5_PF_CHANNELS)
    gas_mu, gas_sd, gas_comp, n_gas_shots = _aggregate_rows(gas_rows, 6, GROUP5_VALVE_CHANNELS)

    return Group5TargetStats(
        pf_voltage_mean=pf_mu,
        pf_voltage_std=pf_sd,
        pf_voltage_component_std=pf_comp,
        gas_valve_mean=gas_mu,
        gas_valve_std=gas_sd,
        gas_valve_component_std=gas_comp,
        n_train_shots_pf=n_pf_shots,
        n_train_shots_gas=n_gas_shots,
    )


# ---------------------------------------------------------------------------
# Group 5 Window Extraction (left-closed, right-open [t_c, t_c + output_s))
# ---------------------------------------------------------------------------


@dataclass
class Group5WindowBatch:
    """Batch of GenToka Group 5 inverse-control windows in physical units (NaN = missing)."""

    task: str
    shot_ids: np.ndarray                       # (B,) int64
    window_indices: np.ndarray                 # (B,) int64
    cut_times_s: np.ndarray                    # (B,) float64
    history: dict[str, np.ndarray]             # signal -> (B, *shape, T_hist) float32
    future_response: dict[str, np.ndarray]     # signal -> (B, *shape, T_fut) float32
    targets: dict[str, np.ndarray]             # target_signal -> (B, C_tgt, T_out) float32


def _slice_signal_window(
    vals: np.ndarray,
    ts: np.ndarray,
    t_lo: float,
    t_hi: float,
    n_expected: int,
) -> np.ndarray:
    """Extract left-closed, right-open ``[t_lo, t_hi)`` onto exact length ``n_expected``."""
    lead_shape = vals.shape[:-1]
    out = np.full((*lead_shape, n_expected), np.nan, dtype=np.float32)
    i0 = int(np.searchsorted(ts, t_lo, side="left"))
    i1 = int(np.searchsorted(ts, t_hi, side="left"))
    seg = vals[..., i0:i1]
    k = seg.shape[-1]
    if k == 0:
        return out
    if k >= n_expected:
        out[...] = seg[..., :n_expected].astype(np.float32, copy=False)
    else:
        out[..., :k] = seg.astype(np.float32, copy=False)
    return out


def iter_group5_windows(
    task_name: str,
    shots: Sequence[int],
    *,
    cache_v1_dir: Path | str = timebase.CACHE_V1_DEFAULT,
    zarr_root: Path | str = TOKAMARK_ZARR_DEFAULT,
    level2_dir: Path | str = actuators.LEVEL2_DEFAULT,
    stride_s: float | None = None,
    batch_size: int = 64,
    max_windows_per_shot: int = 0,
    remove_outliers: bool = True,
    outlier_metadata_file: Path | str | None = None,
) -> Iterator[Group5WindowBatch]:
    """Yield :class:`Group5WindowBatch` batches for ``task_5-1``, ``task_5-2``, or ``task_5-3``."""
    spec = get_group5_spec(task_name)
    eff_stride = float(stride_s) if stride_s is not None else float(spec.stride_s)
    v1_root = Path(cache_v1_dir)
    all_stats = (
        transform.load_stats(v1_root / "stats.npz")
        if (v1_root / "stats.npz").is_file()
        else {}
    )
    outlier_map = (
        load_tokamark_outlier_map(outlier_metadata_file) if remove_outliers else {}
    )

    h5_needed = sorted(
        {
            s
            for s in (
                *spec.history_signals,
                *spec.future_response_signals,
                *spec.optional_future_signals,
                spec.target_signal,
            )
            if s != GAS_VALVE_G5_SIGNAL
        }
    )

    buf: list[dict[str, Any]] = []

    def _stack_field(field: str) -> dict[str, np.ndarray]:
        all_keys: list[str] = []
        seen: set[str] = set()
        for item in buf:
            for k in item[field]:
                if k not in seen:
                    seen.add(k)
                    all_keys.append(k)
        out: dict[str, np.ndarray] = {}
        for k in all_keys:
            present_arrs = [item[field][k] for item in buf if k in item[field]]
            ref_shape = present_arrs[0].shape
            # Guard against occasional cross-shot T rounding mismatches (e.g. Thomson 240 Hz)
            max_t = max(int(a.shape[-1]) for a in present_arrs)
            target_shape = (*ref_shape[:-1], max_t)
            rows: list[np.ndarray] = []
            for item in buf:
                arr = item[field].get(k)
                if arr is None:
                    rows.append(np.full(target_shape, np.nan, dtype=np.float32))
                elif arr.shape == target_shape:
                    rows.append(np.asarray(arr, dtype=np.float32))
                elif arr.shape[:-1] == target_shape[:-1]:
                    src_t = int(arr.shape[-1])
                    if src_t == 1:
                        rows.append(np.broadcast_to(np.asarray(arr, dtype=np.float32), target_shape).copy())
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

    def _flush() -> Group5WindowBatch:
        batch = Group5WindowBatch(
            task=spec.name,
            shot_ids=np.asarray([x["shot_id"] for x in buf], dtype=np.int64),
            window_indices=np.asarray([x["window_index"] for x in buf], dtype=np.int64),
            cut_times_s=np.asarray([x["cut_time_s"] for x in buf], dtype=np.float64),
            history=_stack_field("history"),
            future_response=_stack_field("future_response"),
            targets={
                spec.target_signal: np.stack(
                    [x["targets"][spec.target_signal] for x in buf], axis=0
                )
            },
        )
        buf.clear()
        return batch

    for shot in shots:
        shot_i = int(shot)
        h5_path = v1_root / "shots" / f"{shot_i}.h5"
        if not h5_path.is_file():
            continue
        sd = cache.read_shot(h5_path, h5_needed)

        # Build physical-unit signal dictionary (vals, ts, dt), honoring TokaMark outlier flags
        flagged = outlier_map.get(shot_i, frozenset())
        sig_arrays: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
        for sn in h5_needed:
            if sn in flagged:
                continue
            cs = sd.get(sn)
            if cs is None or cs.values.shape[-1] == 0:
                continue
            vals = (
                transform.to_physical(cs.values, all_stats[sn]).astype(np.float64)
                if sn in all_stats
                else cs.values.astype(np.float64)
            )
            ts = timebase.sample_times(vals.shape[-1], cs.t0, cs.dt)
            sig_arrays[sn] = (vals, ts, float(cs.dt))

        if (
            GAS_VALVE_G5_SIGNAL in (*spec.history_signals, spec.target_signal)
            and GAS_VALVE_G5_SIGNAL not in flagged
            and "gas_injection-valve_voltage" not in flagged
        ):
            gv = load_g5_gas_valves(
                shot_i,
                zarr_root=zarr_root,
                level2_dir=level2_dir,
                target_dt=spec.target_dt,
            )
            if gv is not None:
                gv_vals, gv_ts = gv
                gv_dt = float(np.median(np.diff(gv_ts[: min(100, gv_ts.size)])))
                sig_arrays[GAS_VALVE_G5_SIGNAL] = (gv_vals, gv_ts, gv_dt)

        if spec.target_signal not in sig_arrays:
            continue
        if not all(r in sig_arrays for r in spec.future_response_signals):
            continue

        tgt_vals, tgt_ts, _ = sig_arrays[spec.target_signal]
        t_min = float(tgt_ts[0]) + spec.history_s
        t_max = float(tgt_ts[-1]) - spec.output_s
        for r in spec.future_response_signals:
            _, r_ts, _ = sig_arrays[r]
            t_min = max(t_min, float(r_ts[0]))
            t_max = min(t_max, float(r_ts[-1]) - spec.output_s)
        if t_max <= t_min:
            continue

        n_cuts = int(math.floor((t_max - t_min) / eff_stride)) + 1
        if max_windows_per_shot > 0 and n_cuts > max_windows_per_shot:
            cut_indices = np.linspace(0, n_cuts - 1, max_windows_per_shot, dtype=np.int64)
        else:
            cut_indices = np.arange(n_cuts, dtype=np.int64)

        for w_idx in cut_indices:
            tc = t_min + float(w_idx) * eff_stride
            tgt_win = _slice_signal_window(
                tgt_vals, tgt_ts, tc, tc + spec.output_s, spec.n_target_steps
            )
            if not np.isfinite(tgt_win).any():
                continue

            fut_dict: dict[str, np.ndarray] = {}
            fut_ok = True
            for sn in (*spec.future_response_signals, *spec.optional_future_signals):
                if sn not in sig_arrays:
                    continue
                v_s, t_s, dt_s = sig_arrays[sn]
                n_s = max(1, int(round(spec.output_s / dt_s)))
                arr_f = _slice_signal_window(v_s, t_s, tc, tc + spec.output_s, n_s)
                if sn in spec.future_response_signals and not np.isfinite(arr_f).any():
                    fut_ok = False
                    break
                fut_dict[sn] = arr_f
            if not fut_ok:
                continue

            hist_dict: dict[str, np.ndarray] = {}
            for sn in spec.history_signals:
                if sn not in sig_arrays:
                    continue
                v_s, t_s, dt_s = sig_arrays[sn]
                h_len_s = (
                    spec.thomson_history_s
                    if (
                        spec.thomson_history_s is not None
                        and sn.startswith("thomson_scattering-")
                    )
                    else spec.history_s
                )
                n_s = max(1, int(round(h_len_s / dt_s)))
                hist_dict[sn] = _slice_signal_window(v_s, t_s, tc - h_len_s, tc, n_s)

            buf.append(
                {
                    "shot_id": shot_i,
                    "window_index": int(w_idx),
                    "cut_time_s": tc,
                    "history": hist_dict,
                    "future_response": fut_dict,
                    "targets": {spec.target_signal: tgt_win},
                }
            )
            if len(buf) >= int(batch_size):
                yield _flush()

    if buf:
        yield _flush()


# ---------------------------------------------------------------------------
# TokaMark-Compatible Group 5 Eq. 14 Accumulator & Shot-Weighted NRMSE Scorer
# ---------------------------------------------------------------------------


class Group5MetricsAccumulator:
    """TokaMark ``WindowMetricsAccumulator``-compatible collector implementing GenToka Eq. 14."""

    def __init__(self, task: str) -> None:
        self.task = str(task)
        self._chunks: list[pd.DataFrame] = []
        self._component_chunks: list[pd.DataFrame] = []

    def add_batch(
        self,
        y_target: np.ndarray,
        y_pred: np.ndarray,
        shot_ids: Sequence[int] | np.ndarray,
        window_indices: Sequence[int] | np.ndarray,
        feature_name: str,
        *,
        component_names: Sequence[str] | None = None,
    ) -> None:
        """Record one batch of physical-unit targets and predictions.

        Supports both ``(B, C, T)`` (tracks pooled signal AND per-component NRMSE as in Table 5)
        and flattened ``(B, N)`` arrays (exact TokaMark ``WindowMetricsAccumulator`` signature).
        """
        yt = np.asarray(y_target, dtype=np.float64)
        yp = np.asarray(y_pred, dtype=np.float64)
        if yt.shape != yp.shape:
            raise ValueError(f"target shape {yt.shape} != pred shape {yp.shape}")
        b = yt.shape[0]
        s_ids = np.asarray(shot_ids, dtype=np.int64).reshape(b)
        w_ids = np.asarray(window_indices, dtype=np.int64).reshape(b)

        def _row_metrics(t_2d: np.ndarray, p_2d: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            diff = t_2d - p_2d
            fin = np.isfinite(t_2d)
            nan_frac = (~fin).mean(axis=1)
            mse = np.full(b, np.nan, dtype=np.float64)
            mae = np.full(b, np.nan, dtype=np.float64)
            for i in range(b):
                m = fin[i]
                if m.any():
                    d_i = diff[i, m]
                    mse[i] = float(np.mean(d_i * d_i))
                    mae[i] = float(np.mean(np.abs(d_i)))
            return np.sqrt(mse), mae, nan_frac

        rmse_all, mae_all, nan_all = _row_metrics(yt.reshape(b, -1), yp.reshape(b, -1))
        self._chunks.append(
            pd.DataFrame(
                {
                    "shot_id": s_ids,
                    "window_index": w_ids,
                    "feature_name": np.asarray([str(feature_name)] * b, dtype=object),
                    "RMSE": rmse_all,
                    "MAE": mae_all,
                    "nan_fraction": nan_all,
                }
            )
        )

        # Optional per-component rows (matches GenToka Table 5!)
        if yt.ndim >= 3:
            n_comp = yt.shape[1]
            c_names = (
                list(component_names)
                if component_names is not None and len(component_names) == n_comp
                else (
                    list(GROUP5_SPECS[self.task].target_components)
                    if self.task in GROUP5_SPECS
                    and len(GROUP5_SPECS[self.task].target_components) == n_comp
                    else [f"{feature_name}[{c}]" for c in range(n_comp)]
                )
            )
            for c_idx, cname in enumerate(c_names):
                rc, mc, nc = _row_metrics(
                    yt[:, c_idx].reshape(b, -1), yp[:, c_idx].reshape(b, -1)
                )
                self._component_chunks.append(
                    pd.DataFrame(
                        {
                            "shot_id": s_ids,
                            "window_index": w_ids,
                            "feature_name": np.asarray([str(cname)] * b, dtype=object),
                            "RMSE": rc,
                            "MAE": mc,
                            "nan_fraction": nc,
                        }
                    )
                )

    def is_empty(self) -> bool:
        return len(self._chunks) == 0

    def to_dataframe(self) -> pd.DataFrame:
        if self.is_empty():
            return pd.DataFrame(
                columns=["shot_id", "window_index", "feature_name", "RMSE", "MAE", "nan_fraction"]
            )
        return pd.concat(self._chunks, ignore_index=True)

    def to_component_dataframe(self) -> pd.DataFrame:
        if not self._component_chunks:
            return pd.DataFrame(
                columns=["shot_id", "window_index", "feature_name", "RMSE", "MAE", "nan_fraction"]
            )
        return pd.concat(self._component_chunks, ignore_index=True)


@dataclass
class Group5ScoreResult:
    """Shot-weighted Eq. 14 evaluation result compatible with :class:`harness.ScoreResult`."""

    task: str
    task_nrmse: float
    per_signal: pd.DataFrame
    per_shot: pd.DataFrame
    per_component: pd.DataFrame
    n_windows: int
    out_dir: Path | None = None


def _aggregate_eq14(
    df: pd.DataFrame,
    std_by_feature: Mapping[str, float],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Exact Eq. 14 & TokaMark ``aggregate_windows_metrics`` shot-weighted NRMSE."""
    if df.empty:
        empty = pd.DataFrame()
        return empty, empty, empty

    work = df.copy()
    work["RMSE"] = pd.to_numeric(work["RMSE"], errors="coerce")
    work["MAE"] = pd.to_numeric(work["MAE"], errors="coerce")
    work = work.dropna(subset=["RMSE", "MAE"])
    if work.empty:
        empty = pd.DataFrame()
        return empty, empty, empty

    # Eq. 14: average MSE across windows per (shot, feature), then sqrt, then / sigma_j.
    work["MSE"] = work["RMSE"] ** 2
    by_shot_feat = (
        work.groupby(["shot_id", "feature_name"], as_index=False)
        .agg(MSE=("MSE", "mean"), MAE=("MAE", "mean"), nan_fraction=("nan_fraction", "mean"))
    )
    by_shot_feat["RMSE"] = np.sqrt(by_shot_feat["MSE"])

    def _lookup_std(fn: str) -> float:
        if fn not in std_by_feature:
            raise KeyError(f"Missing train-split target std for Group 5 feature {fn!r}")
        sd = float(std_by_feature[fn])
        if not (math.isfinite(sd) and sd > 0.0):
            raise ValueError(f"Invalid std={sd} for feature {fn!r}")
        return sd

    stds = by_shot_feat["feature_name"].map(_lookup_std)
    by_shot_feat["NRMSE"] = by_shot_feat["RMSE"] / stds
    by_shot_feat["NMAE"] = by_shot_feat["MAE"] / stds

    per_signal = (
        by_shot_feat.groupby("feature_name", as_index=False)
        .agg(
            NRMSE=("NRMSE", "mean"),
            NRMSE_std_pop=("NRMSE", lambda x: float(np.std(x, ddof=0))),
            NMAE=("NMAE", "mean"),
            RMSE=("RMSE", "mean"),
            MAE=("MAE", "mean"),
            n_shots=("shot_id", "nunique"),
        )
    )
    per_shot = (
        by_shot_feat.groupby("shot_id", as_index=False)
        .agg(NRMSE=("NRMSE", "mean"), NMAE=("NMAE", "mean"), RMSE=("RMSE", "mean"), MAE=("MAE", "mean"))
    )
    return per_signal, per_shot, by_shot_feat


def compute_group5_metrics(
    task: str,
    accumulator: Group5MetricsAccumulator,
    target_stds: Group5TargetStats | Mapping[str, float],
    *,
    out_dir: Path | str | None = None,
) -> Group5ScoreResult:
    """Compute GenToka Eq. 14 shot-weighted NRMSE for a Group 5 task."""
    if accumulator.task != str(task):
        raise ValueError(
            f"accumulator.task ({accumulator.task!r}) != task ({task!r})"
        )
    if accumulator.is_empty():
        raise ValueError(f"No window metrics collected for Group 5 task {task!r}")

    std_map = (
        target_stds.std_map()
        if isinstance(target_stds, Group5TargetStats)
        else {str(k): float(v) for k, v in target_stds.items()}
    )
    win_df = accumulator.to_dataframe()
    per_signal, per_shot, _ = _aggregate_eq14(win_df, std_map)
    if per_shot.empty:
        raise ValueError(f"All collected windows for {task!r} were NaN")
    task_nrmse = float(per_shot["NRMSE"].mean())

    comp_df = accumulator.to_component_dataframe()
    if not comp_df.empty:
        per_component, _, _ = _aggregate_eq14(comp_df, std_map)
    else:
        per_component = pd.DataFrame(columns=["feature_name", "NRMSE", "n_shots"])

    out_path: Path | None = None
    if out_dir is not None:
        out_path = Path(out_dir) / str(task)
        out_path.mkdir(parents=True, exist_ok=True)
        per_signal.to_csv(out_path / "task_metrics.csv", index=False)
        per_shot.to_csv(out_path / "shots_metrics.csv", index=False)
        if not per_component.empty:
            per_component.to_csv(out_path / "component_metrics.csv", index=False)

    n_windows = int(win_df[["shot_id", "window_index"]].drop_duplicates().shape[0])
    return Group5ScoreResult(
        task=str(task),
        task_nrmse=task_nrmse,
        per_signal=per_signal,
        per_shot=per_shot,
        per_component=per_component,
        n_windows=n_windows,
        out_dir=out_path,
    )
