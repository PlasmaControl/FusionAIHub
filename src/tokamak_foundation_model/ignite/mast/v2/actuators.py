"""Actuators v2: multi-source loading, timestamp alignment, global standardization, and missingness."""

from __future__ import annotations

import concurrent.futures
import json
import multiprocessing
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .. import cache, transform
from . import timebase

LEVEL1_ACT_DEFAULT: Path = Path("/models/mast/fairmast/level1_act")
LEVEL2_DEFAULT: Path = Path("/models/mast/fairmast/level2")

# Canonical sorted union of all 33 gas_injection valve_channel names (uppercase).
VALVE_CHANNELS: tuple[str, ...] = (
    "BC11",
    "BC5",
    "G1",
    "G10",
    "G11",
    "G12",
    "G2",
    "G3",
    "G4",
    "G5",
    "G6",
    "G7",
    "G8",
    "G9",
    "HECC",
    "HEOA",
    "HEOB",
    "HL1",
    "HL11",
    "HM12",
    "HM12A",
    "HM12B",
    "HU11",
    "HU6",
    "HU8",
    "IBFLA",
    "IBFLB",
    "IBFUA",
    "IBFUB",
    "IBIL",
    "TC11",
    "TC5A",
    "TC5B",
)
_VALVE_INDEX: dict[str, int] = {name: i for i, name in enumerate(VALVE_CHANNELS)}

PF_VOLTAGE_CHANNELS: tuple[str, ...] = (
    "P1",
    "P2",
    "P4",
    "P5",
    "XPC_FA DRIVE",
)

# Ordered specification of all 18 actuator groups -> 54 channels total.
# tuple: (group_name, source, subpath, n_ch, units, channel_names)
ACTUATOR_GROUPS: tuple[tuple[str, str, str, int, str, tuple[str, ...]], ...] = (
    ("anb/ss_sum_power", "level1_act", "anb/ss_sum_power", 1, "MW", ("ss_sum_power",)),
    ("anb/sw_sum_power", "level1_act", "anb/sw_sum_power", 1, "MW", ("sw_sum_power",)),
    ("anb/tot_sum_power", "level1_act", "anb/tot_sum_power", 1, "MW", ("tot_sum_power",)),
    ("summary/power_nbi", "cache_v1", "summary-power_nbi", 1, "W", ("power_nbi",)),
    ("tf/coil_current", "level2", "tf/coil_current", 1, "A", ("tf_coil_current",)),
    ("gas_injection/inboard_total", "level2", "gas_injection/inboard_total", 1, "cps", ("inboard_total",)),
    ("gas_injection/outboard_total", "level2", "gas_injection/outboard_total", 1, "cps", ("outboard_total",)),
    ("gas_injection/total_injected", "level2", "gas_injection/total_injected", 1, "count", ("total_injected",)),
    ("gas_injection/valve_voltage", "level2", "gas_injection/valve_voltage", len(VALVE_CHANNELS), "V", VALVE_CHANNELS),
    ("pf_active/coil_voltage", "level2", "pf_active/coil_voltage", len(PF_VOLTAGE_CHANNELS), "V", PF_VOLTAGE_CHANNELS),
    ("pulse_schedule/i_plasma", "level2", "pulse_schedule/i_plasma", 1, "A", ("i_plasma",)),
    ("pulse_schedule/n_e_line", "level2", "pulse_schedule/n_e_line", 1, "m^-2", ("n_e_line",)),
    ("pulse_schedule/z_ref", "level2", "pulse_schedule/z_ref", 1, "m", ("z_ref",)),
    ("amc/efps_current", "level1_act", "amc/efps_current", 1, "kA", ("efps_current",)),
    ("amc/error_field_02", "level1_act", "amc/error_field_02", 1, "kA*turn", ("error_field_02",)),
    ("amc/error_field_05", "level1_act", "amc/error_field_05", 1, "kA*turn", ("error_field_05",)),
    ("amc/p6l_current", "level1_act", "amc/p6l_current", 1, "kA*turn", ("p6l_current",)),
    ("amc/p6u_current", "level1_act", "amc/p6u_current", 1, "kA*turn", ("p6u_current",)),
)

D_ACT: int = sum(g[3] for g in ACTUATOR_GROUPS)  # 54
ACTUATOR_NAMES: tuple[str, ...] = tuple(g[0] for g in ACTUATOR_GROUPS)
ACTUATOR_CHANNELS: tuple[int, ...] = tuple(g[3] for g in ACTUATOR_GROUPS)
ACTUATOR_FLAT_CHANNEL_NAMES: tuple[str, ...] = tuple(
    f"{g[0]}:{ch}" for g in ACTUATOR_GROUPS for ch in g[5]
)

_GROUP_SLICES: dict[str, slice] = {}
_off = 0
for _g in ACTUATOR_GROUPS:
    _GROUP_SLICES[_g[0]] = slice(_off, _off + _g[3])
    _off += _g[3]


@dataclass(frozen=True)
class ActuatorStatsV2:
    """Global train-split standardization parameters for Actuators v2 (physical units)."""

    names: tuple[str, ...]
    channels: tuple[int, ...]
    channel_names: tuple[str, ...]
    mu: np.ndarray            # (D_act,) float64
    sd: np.ndarray            # (D_act,) float64
    n_train_shots: int
    n_valid_frames: np.ndarray  # (D_act,) int64

    def __post_init__(self) -> None:
        if len(self.names) != len(self.channels):
            raise ValueError("names and channels length mismatch")
        total = int(sum(self.channels))
        if self.mu.shape != (total,) or self.sd.shape != (total,):
            raise ValueError(f"mu/sd shape mismatch for total={total}")

    @property
    def dim(self) -> int:
        return int(self.mu.shape[0])

    def to_dict(self) -> dict[str, Any]:
        return {
            "names": list(self.names),
            "channels": [int(c) for c in self.channels],
            "channel_names": list(self.channel_names),
            "mu": [float(v) for v in self.mu],
            "sd": [float(v) for v in self.sd],
            "n_train_shots": int(self.n_train_shots),
            "n_valid_frames": [int(v) for v in self.n_valid_frames],
        }

    @classmethod
    def from_dict(cls, doc: Mapping[str, Any]) -> ActuatorStatsV2:
        return cls(
            names=tuple(str(n) for n in doc["names"]),
            channels=tuple(int(c) for c in doc["channels"]),
            channel_names=tuple(str(c) for c in doc["channel_names"]),
            mu=np.asarray(doc["mu"], dtype=np.float64),
            sd=np.asarray(doc["sd"], dtype=np.float64),
            n_train_shots=int(doc["n_train_shots"]),
            n_valid_frames=np.asarray(doc["n_valid_frames"], dtype=np.int64),
        )

    def to_manifest_dict(self) -> dict[str, Any]:
        """Emit manifest dictionary matching ``port/layout.py`` + validity indicator."""
        d = self.dim
        return {
            "names": list(self.names) + ["validity"],
            "channels": [int(c) for c in self.channels] + [d],
            "mu_phys": [float(v) for v in self.mu] + [0.0] * d,
            "sd_phys": [float(v) for v in self.sd] + [1.0] * d,
            "compress": ["none"] * (len(self.names) + 1),
            "channel_names": list(self.channel_names) + [f"valid:{c}" for c in self.channel_names],
        }

    def save(self, out_dir_or_prefix: Path | str, *, stem: str = "actuator_stats_v2") -> tuple[Path, Path]:
        p = Path(out_dir_or_prefix)
        if p.suffix in (".npz", ".json"):
            out_dir = p.parent
            stem = p.stem
        else:
            out_dir = p
        out_dir.mkdir(parents=True, exist_ok=True)
        npz_path = out_dir / f"{stem}.npz"
        json_path = out_dir / f"{stem}.json"

        tmp_npz = npz_path.with_name(f"{npz_path.name}.{os.getpid()}.tmp.npz")
        np.savez(
            tmp_npz,
            mu=self.mu,
            sd=self.sd,
            n_valid_frames=self.n_valid_frames,
            n_train_shots=np.asarray([self.n_train_shots], dtype=np.int64),
        )
        os.replace(tmp_npz, npz_path)

        tmp_json = json_path.with_name(f"{json_path.name}.{os.getpid()}.tmp")
        tmp_json.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n")
        os.replace(tmp_json, json_path)
        return npz_path, json_path

    @classmethod
    def load(cls, path_or_dir: Path | str, *, stem: str = "actuator_stats_v2") -> ActuatorStatsV2:
        p = Path(path_or_dir)
        if p.is_dir():
            json_path = p / f"{stem}.json"
            npz_path = p / f"{stem}.npz"
        elif p.suffix == ".npz":
            npz_path = p
            json_path = p.with_suffix(".json")
        else:
            json_path = p
            npz_path = p.with_suffix(".npz")
        if json_path.is_file():
            return cls.from_dict(json.loads(json_path.read_text()))
        with np.load(npz_path, allow_pickle=False) as z:
            return cls(
                names=ACTUATOR_NAMES,
                channels=ACTUATOR_CHANNELS,
                channel_names=ACTUATOR_FLAT_CHANNEL_NAMES,
                mu=np.asarray(z["mu"], dtype=np.float64),
                sd=np.asarray(z["sd"], dtype=np.float64),
                n_train_shots=int(np.asarray(z["n_train_shots"]).reshape(())),
                n_valid_frames=np.asarray(z["n_valid_frames"], dtype=np.int64),
            )


def _accumulate_frames(
    ts: np.ndarray,
    vals: np.ndarray,
    window_t0: float,
    n_frames: int,
    dt_frame: float = timebase.DT_FRAME_S,
) -> tuple[np.ndarray, np.ndarray]:
    """Average finite samples in ``vals (C, T)`` at timestamps ``ts (T,)`` onto ``(n_frames, C)``."""
    v = np.asarray(vals, dtype=np.float64)
    if v.ndim == 1:
        v = v[None, :]
    t = np.asarray(ts, dtype=np.float64).reshape(-1)
    c = v.shape[0]
    n_f = int(n_frames)
    means = np.full((n_f, c), np.nan, dtype=np.float64)
    valid = np.zeros((n_f, c), dtype=bool)
    if n_f <= 0 or t.size == 0 or v.shape[1] != t.size:
        return means, valid

    t_fin = np.isfinite(t)
    if not t_fin.any():
        return means, valid
    fi = timebase.map_timestamps_to_frames(t, window_t0, dt_frame=dt_frame)
    in_range = t_fin & (fi >= 0) & (fi < n_f)
    if not in_range.any():
        return means, valid

    fi_r = fi[in_range]
    v_r = v[:, in_range]
    ok = np.isfinite(v_r)
    sums = np.zeros((n_f, c), dtype=np.float64)
    counts = np.zeros((n_f, c), dtype=np.int64)
    np.add.at(sums, fi_r, np.where(ok, v_r, 0.0).T)
    np.add.at(counts, fi_r, ok.T.astype(np.int64))
    valid = counts > 0
    np.divide(sums, counts, out=means, where=valid)
    return means, valid


def _open_zarr_group_safe(path: Path) -> Any | None:
    if not path.is_dir():
        return None
    import zarr

    try:
        return zarr.open_group(str(path), mode="r")
    except Exception:
        return None


def _read_1d_or_2d(grp: Any, key: str) -> np.ndarray | None:
    if grp is None or key not in grp:
        return None
    try:
        return np.asarray(grp[key][:], dtype=np.float64)
    except Exception:
        return None


def load_raw_actuator_frames(
    shot_id: int | str,
    window_t0: float,
    n_live_frames: int,
    *,
    level1_act_dir: Path | str = LEVEL1_ACT_DEFAULT,
    level2_dir: Path | str = LEVEL2_DEFAULT,
    cache_v1_dir: Path | str = timebase.CACHE_V1_DEFAULT,
    power_nbi_stats: transform.ChannelStats | None = None,
    dt_frame: float = timebase.DT_FRAME_S,
) -> tuple[np.ndarray, np.ndarray]:
    """Load and timestamp-align all 54 Actuator v2 channels onto ``(n_live_frames, 54)``.

    Opens ``level1_act/<shot>.zarr/anb`` and ``.../amc`` directly (no root ``.zgroup``),
    ``level2/<shot>.zarr``, and ``cache/v1/shots/<shot>.h5`` (``summary-power_nbi`` in W).
    Returns ``(raw_means (F, 54) float64, valid (F, 54) bool)``.
    """
    shot = int(shot_id)
    n_f = int(n_live_frames)
    raw_out = np.full((n_f, D_ACT), np.nan, dtype=np.float64)
    valid_out = np.zeros((n_f, D_ACT), dtype=bool)
    if n_f <= 0:
        return raw_out, valid_out

    l1_root = Path(level1_act_dir) / f"{shot}.zarr"
    l2_root = Path(level2_dir) / f"{shot}.zarr"
    v1_root = Path(cache_v1_dir)

    # 1. level1_act/anb (direct sub-group)
    anb_grp = _open_zarr_group_safe(l1_root / "anb")
    anb_time = _read_1d_or_2d(anb_grp, "time")
    if anb_time is not None:
        for key in ("ss_sum_power", "sw_sum_power", "tot_sum_power"):
            arr = _read_1d_or_2d(anb_grp, key)
            if arr is not None and arr.ndim == 1 and arr.size == anb_time.size:
                m, v = _accumulate_frames(anb_time, arr, window_t0, n_f, dt_frame=dt_frame)
                sl = _GROUP_SLICES[f"anb/{key}"]
                raw_out[:, sl] = m
                valid_out[:, sl] = v

    # 2. level1_act/amc (direct sub-group)
    amc_grp = _open_zarr_group_safe(l1_root / "amc")
    amc_time = _read_1d_or_2d(amc_grp, "time")
    if amc_time is not None:
        for key in ("efps_current", "error_field_02", "error_field_05", "p6l_current", "p6u_current"):
            arr = _read_1d_or_2d(amc_grp, key)
            if arr is not None and arr.ndim == 1 and arr.size == amc_time.size:
                m, v = _accumulate_frames(amc_time, arr, window_t0, n_f, dt_frame=dt_frame)
                sl = _GROUP_SLICES[f"amc/{key}"]
                raw_out[:, sl] = m
                valid_out[:, sl] = v

    # 3. cache/v1 summary-power_nbi in physical W
    shot_h5 = v1_root / "shots" / f"{shot}.h5"
    if shot_h5.is_file():
        try:
            sd = cache.read_shot(shot_h5, ["summary-power_nbi"])
            cs_nbi = sd.get("summary-power_nbi")
            if cs_nbi is not None and cs_nbi.values.shape[-1] > 0:
                st = power_nbi_stats
                if st is None:
                    st = transform.load_stats(v1_root / "stats.npz")["summary-power_nbi"]
                phys = transform.to_physical(cs_nbi.values, st).reshape(1, -1)
                ts = timebase.sample_times(phys.shape[1], cs_nbi.t0, cs_nbi.dt)
                m, v = _accumulate_frames(ts, phys, window_t0, n_f, dt_frame=dt_frame)
                sl = _GROUP_SLICES["summary/power_nbi"]
                raw_out[:, sl] = m
                valid_out[:, sl] = v
        except Exception:
            pass

    # 4. level2/<shot>.zarr
    l2_grp = _open_zarr_group_safe(l2_root)
    if l2_grp is not None:
        # 4a. tf/coil_current
        if "tf" in l2_grp:
            tf_grp = l2_grp["tf"]
            tf_t = _read_1d_or_2d(tf_grp, "time")
            tf_i = _read_1d_or_2d(tf_grp, "coil_current")
            if tf_t is not None and tf_i is not None and tf_i.ndim == 1 and tf_i.size == tf_t.size:
                m, v = _accumulate_frames(tf_t, tf_i, window_t0, n_f, dt_frame=dt_frame)
                sl = _GROUP_SLICES["tf/coil_current"]
                raw_out[:, sl] = m
                valid_out[:, sl] = v

        # 4b. gas_injection
        if "gas_injection" in l2_grp:
            gas_grp = l2_grp["gas_injection"]
            gas_t = _read_1d_or_2d(gas_grp, "time")
            if gas_t is not None:
                for key in ("inboard_total", "outboard_total", "total_injected"):
                    arr = _read_1d_or_2d(gas_grp, key)
                    if arr is not None and arr.ndim == 1 and arr.size == gas_t.size:
                        m, v = _accumulate_frames(gas_t, arr, window_t0, n_f, dt_frame=dt_frame)
                        sl = _GROUP_SLICES[f"gas_injection/{key}"]
                        raw_out[:, sl] = m
                        valid_out[:, sl] = v
                if "valve_voltage" in gas_grp and "valve_channel" in gas_grp:
                    try:
                        vv = np.asarray(gas_grp["valve_voltage"][:], dtype=np.float64)
                        vc_raw = gas_grp["valve_channel"][:]
                        if vv.ndim == 2 and vv.shape[1] == gas_t.size and len(vc_raw) == vv.shape[0]:
                            m_vv, v_vv = _accumulate_frames(
                                gas_t, vv, window_t0, n_f, dt_frame=dt_frame
                            )
                            sl = _GROUP_SLICES["gas_injection/valve_voltage"]
                            for src_idx, ch_raw in enumerate(vc_raw):
                                ch_name = (
                                    ch_raw.decode("utf-8", errors="ignore")
                                    if isinstance(ch_raw, bytes)
                                    else str(ch_raw)
                                ).strip().upper()
                                dst_idx = _VALVE_INDEX.get(ch_name)
                                if dst_idx is not None:
                                    raw_out[:, sl.start + dst_idx] = m_vv[:, src_idx]
                                    valid_out[:, sl.start + dst_idx] = v_vv[:, src_idx]
                    except Exception:
                        pass

        # 4c. pf_active/coil_voltage (5 channels)
        if "pf_active" in l2_grp:
            pf_grp = l2_grp["pf_active"]
            pf_t = _read_1d_or_2d(pf_grp, "time")
            pf_v = _read_1d_or_2d(pf_grp, "coil_voltage")
            if (
                pf_t is not None
                and pf_v is not None
                and pf_v.ndim == 2
                and pf_v.shape[0] == len(PF_VOLTAGE_CHANNELS)
                and pf_v.shape[1] == pf_t.size
            ):
                m, v = _accumulate_frames(pf_t, pf_v, window_t0, n_f, dt_frame=dt_frame)
                sl = _GROUP_SLICES["pf_active/coil_voltage"]
                raw_out[:, sl] = m
                valid_out[:, sl] = v

        # 4d. pulse_schedule
        if "pulse_schedule" in l2_grp:
            ps_grp = l2_grp["pulse_schedule"]
            ps_t = _read_1d_or_2d(ps_grp, "time")
            if ps_t is not None:
                for key in ("i_plasma", "n_e_line", "z_ref"):
                    arr = _read_1d_or_2d(ps_grp, key)
                    if arr is not None and arr.ndim == 1 and arr.size == ps_t.size:
                        m, v = _accumulate_frames(ps_t, arr, window_t0, n_f, dt_frame=dt_frame)
                        sl = _GROUP_SLICES[f"pulse_schedule/{key}"]
                        raw_out[:, sl] = m
                        valid_out[:, sl] = v

    return raw_out, valid_out


def _chan_merge(
    n_a: np.ndarray,
    mean_a: np.ndarray,
    m2_a: np.ndarray,
    n_b: np.ndarray,
    mean_b: np.ndarray,
    m2_b: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Parallel Chan variance/mean merge along channel axis."""
    n_out = n_a + n_b
    mean_out = np.zeros_like(mean_a)
    m2_out = np.zeros_like(m2_a)
    both = (n_a > 0) & (n_b > 0)
    only_a = (n_a > 0) & (n_b == 0)
    only_b = (n_a == 0) & (n_b > 0)
    if only_a.any():
        mean_out[only_a] = mean_a[only_a]
        m2_out[only_a] = m2_a[only_a]
    if only_b.any():
        mean_out[only_b] = mean_b[only_b]
        m2_out[only_b] = m2_b[only_b]
    if both.any():
        delta = mean_b[both] - mean_a[both]
        n1 = n_a[both].astype(np.float64)
        n2 = n_b[both].astype(np.float64)
        nt = n_out[both].astype(np.float64)
        mean_out[both] = mean_a[both] + delta * (n2 / nt)
        m2_out[both] = m2_a[both] + m2_b[both] + (delta * delta) * (n1 * n2 / nt)
    return n_out, mean_out, m2_out


def _act_stats_worker(args: tuple[Any, ...]) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    shot, plasma_range, l1_dir, l2_dir, v1_dir, nbi_stats, dt_frame = args
    if plasma_range is None:
        shot_h5 = Path(v1_dir) / "shots" / f"{int(shot)}.h5"
        if not shot_h5.is_file():
            return (
                np.zeros(D_ACT, dtype=np.int64),
                np.zeros(D_ACT, dtype=np.float64),
                np.zeros(D_ACT, dtype=np.float64),
                False,
            )
        ip_stats = transform.load_stats(Path(v1_dir) / "stats.npz")[timebase.PLASMA_IP_SIGNAL]
        sd = cache.read_shot(shot_h5, [timebase.PLASMA_IP_SIGNAL])
        grid, reason = timebase.plasma_frame_range_25ms(sd, ip_stats, dt_frame=dt_frame)
        if grid is None:
            return (
                np.zeros(D_ACT, dtype=np.int64),
                np.zeros(D_ACT, dtype=np.float64),
                np.zeros(D_ACT, dtype=np.float64),
                False,
            )
        w_t0 = float(grid["window_t0"])
        n_live = int(grid["n_live_frames"])
    else:
        w_t0, n_live = float(plasma_range[0]), int(plasma_range[1])

    raw, valid = load_raw_actuator_frames(
        shot,
        w_t0,
        n_live,
        level1_act_dir=l1_dir,
        level2_dir=l2_dir,
        cache_v1_dir=v1_dir,
        power_nbi_stats=nbi_stats,
        dt_frame=dt_frame,
    )
    cnt = valid.sum(axis=0).astype(np.int64)
    mean = np.zeros(D_ACT, dtype=np.float64)
    m2 = np.zeros(D_ACT, dtype=np.float64)
    for j in range(D_ACT):
        if cnt[j] > 0:
            vals = raw[valid[:, j], j]
            m = float(vals.mean())
            mean[j] = m
            m2[j] = float(((vals - m) ** 2).sum())
    return cnt, mean, m2, True


def fit_actuator_stats(
    train_shots: Sequence[int | str],
    *,
    plasma_ranges: Mapping[int, tuple[float, int]] | Mapping[str, tuple[float, int]] | None = None,
    level1_act_dir: Path | str = LEVEL1_ACT_DEFAULT,
    level2_dir: Path | str = LEVEL2_DEFAULT,
    cache_v1_dir: Path | str = timebase.CACHE_V1_DEFAULT,
    workers: int = 64,
    dt_frame: float = timebase.DT_FRAME_S,
) -> ActuatorStatsV2:
    """Fit global train-split mean/std across all 54 Actuator v2 channels on live plasma frames."""
    v1_path = Path(cache_v1_dir)
    nbi_stats = None
    stats_npz = v1_path / "stats.npz"
    if stats_npz.is_file():
        nbi_stats = transform.load_stats(stats_npz).get("summary-power_nbi")

    jobs: list[tuple[Any, ...]] = []
    for s in sorted(int(x) for x in train_shots):
        pr = None
        if plasma_ranges is not None:
            pr = plasma_ranges.get(s)  # type: ignore[arg-type]
            if pr is None:
                pr = plasma_ranges.get(str(s))  # type: ignore[arg-type]
        jobs.append((s, pr, str(level1_act_dir), str(level2_dir), str(v1_path), nbi_stats, dt_frame))

    acc_n = np.zeros(D_ACT, dtype=np.int64)
    acc_mean = np.zeros(D_ACT, dtype=np.float64)
    acc_m2 = np.zeros(D_ACT, dtype=np.float64)
    n_shots_used = 0

    if workers <= 1 or len(jobs) <= 1:
        results = map(_act_stats_worker, jobs)
        for cnt, mean, m2, ok in results:
            if ok:
                n_shots_used += 1
                acc_n, acc_mean, acc_m2 = _chan_merge(acc_n, acc_mean, acc_m2, cnt, mean, m2)
    else:
        ctx = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=min(int(workers), len(jobs)), mp_context=ctx
        ) as ex:
            for cnt, mean, m2, ok in ex.map(_act_stats_worker, jobs, chunksize=16):
                if ok:
                    n_shots_used += 1
                    acc_n, acc_mean, acc_m2 = _chan_merge(acc_n, acc_mean, acc_m2, cnt, mean, m2)

    if n_shots_used == 0:
        raise RuntimeError("fit_actuator_stats: no training shots with valid plasma windows loaded")

    sd = np.ones(D_ACT, dtype=np.float64)
    has_var = acc_n > 1
    sd[has_var] = np.sqrt(np.maximum(acc_m2[has_var] / acc_n[has_var], 0.0))
    sd = np.where((acc_n > 0) & (sd > 0.0), sd, 1.0)
    mu = np.where(acc_n > 0, acc_mean, 0.0)

    return ActuatorStatsV2(
        names=ACTUATOR_NAMES,
        channels=ACTUATOR_CHANNELS,
        channel_names=ACTUATOR_FLAT_CHANNEL_NAMES,
        mu=mu,
        sd=sd,
        n_train_shots=n_shots_used,
        n_valid_frames=acc_n,
    )


def standardize_actuator_frames(
    raw_means: np.ndarray,
    valid: np.ndarray,
    stats: ActuatorStatsV2,
    *,
    padded_frames: int = timebase.MAX_FRAMES,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Standardize ``(n_live, D_act)`` raw actuator means and pad to ``>= padded_frames``."""
    n_live = int(raw_means.shape[0])
    f_pad = max(int(padded_frames), n_live)
    act_norm = np.zeros((f_pad, stats.dim), dtype=np.float32)
    act_valid = np.zeros((f_pad, stats.dim), dtype=bool)
    if n_live > 0:
        with np.errstate(divide="ignore", invalid="ignore"):
            z = np.where(valid, (raw_means - stats.mu[None, :]) / stats.sd[None, :], 0.0)
        ok = valid & np.isfinite(z)
        act_norm[:n_live] = np.where(ok, z, 0.0).astype(np.float32)
        act_valid[:n_live] = ok
    return torch.from_numpy(act_norm), torch.from_numpy(act_valid)


def load_actuator_frame_tensor(
    shot_id: int | str,
    window_t0: float,
    n_live_frames: int,
    stats: ActuatorStatsV2,
    *,
    padded_frames: int = timebase.MAX_FRAMES,
    level1_act_dir: Path | str = LEVEL1_ACT_DEFAULT,
    level2_dir: Path | str = LEVEL2_DEFAULT,
    cache_v1_dir: Path | str = timebase.CACHE_V1_DEFAULT,
    power_nbi_stats: transform.ChannelStats | None = None,
    dt_frame: float = timebase.DT_FRAME_S,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Load, standardize, and zero-pad Actuators v2 tensors ``(F_pad, 54), (F_pad, 54)``."""
    raw_means, valid = load_raw_actuator_frames(
        shot_id,
        window_t0,
        n_live_frames,
        level1_act_dir=level1_act_dir,
        level2_dir=level2_dir,
        cache_v1_dir=cache_v1_dir,
        power_nbi_stats=power_nbi_stats,
        dt_frame=dt_frame,
    )
    return standardize_actuator_frames(
        raw_means, valid, stats, padded_frames=padded_frames
    )


def pack_actuator_tensor(
    act_norm: torch.Tensor, act_valid: torch.Tensor
) -> torch.Tensor:
    """Pack ``(F, 54)`` standardized values and ``(F, 54)`` validity into ``(F, 108)``."""
    return torch.cat([act_norm, act_valid.to(dtype=act_norm.dtype)], dim=-1)


def check_ignite_act_global_compat(ckpt_path: Path | str | None = None) -> None:
    """Enforce ``IGNITE_ACT_GLOBAL`` vs checkpoint ``cfg_act_global`` compatibility."""
    env_val = os.environ.get("IGNITE_ACT_GLOBAL", "").strip()
    if ckpt_path is None:
        if env_val:
            raise RuntimeError(
                f"IGNITE_ACT_GLOBAL={env_val!r} is set, but MAST v2 stores globally "
                "standardized actuators inside the frame cache (cfg_act_global==''). "
                "Unset IGNITE_ACT_GLOBAL."
            )
        return
    ckpt = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
    trained = str(ckpt.get("cfg_act_global", "") or "")
    if bool(trained) != bool(env_val):
        raise RuntimeError(
            f"actuator normalization mismatch: checkpoint cfg_act_global={trained!r}, "
            f"IGNITE_ACT_GLOBAL={env_val!r}"
        )
