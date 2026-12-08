"""Actuators v4: 5 ms FAIR-MAST 64-ch (128-D packed) multi-source loading and global standardization."""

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
from ..v3 import actuators as actuators_v3
from . import timebase_v4

LEVEL1_DEFAULT: Path = timebase_v4.LEVEL1_DEFAULT
LEVEL1_ACT_DEFAULT: Path = timebase_v4.LEVEL1_ACT_DEFAULT
LEVEL2_DEFAULT: Path = timebase_v4.LEVEL2_DEFAULT

VALVE_CHANNELS: tuple[str, ...] = actuators_v3.VALVE_CHANNELS
_VALVE_INDEX: dict[str, int] = {name: i for i, name in enumerate(VALVE_CHANNELS)}
PF_VOLTAGE_CHANNELS: tuple[str, ...] = actuators_v3.PF_VOLTAGE_CHANNELS
normalize_valve_channel_name = actuators_v3.normalize_valve_channel_name

GAS_PRESSURE_FLOOR: float = 1e15

# Exact v3 18 groups (indices 0..53) + 10 Tier-1 FAIR-MAST v4 actuator groups (indices 54..63) -> 64 ch / 128-D.
ACTUATOR_GROUPS_V4: tuple[tuple[str, str, str, int, str, tuple[str, ...]], ...] = (
    # --- 54 v3 channels (indices 0..53, 100% identical to v3 for TokaMark/G5 masks) ---
    *actuators_v3.ACTUATOR_GROUPS,
    # --- 10 new Tier-1 FAIR-MAST v4 channels (indices 54..63) ---
    ("controllers/zip_proxy", "level2", "controllers/zip_proxy", 1, "m*A", ("zip_proxy",)),
    ("gas_injection/pressure", "level2", "gas_injection/pressure", 1, "log10(m^-3)", ("pressure_log10",)),
    ("anb/ss_full_power", "level1", "anb/ss_full_power", 1, "MW", ("ss_full_power",)),
    ("anb/ss_half_power", "level1", "anb/ss_half_power", 1, "MW", ("ss_half_power",)),
    ("anb/ss_third_power", "level1", "anb/ss_third_power", 1, "MW", ("ss_third_power",)),
    ("anb/sw_full_power", "level1", "anb/sw_full_power", 1, "MW", ("sw_full_power",)),
    ("anb/sw_half_power", "level1", "anb/sw_half_power", 1, "MW", ("sw_half_power",)),
    ("anb/sw_third_power", "level1", "anb/sw_third_power", 1, "MW", ("sw_third_power",)),
    ("xdc/shape_t_drref", "level1", "xdc/shape_t_drref", 1, "cm", ("shape_t_drref",)),
    ("xdc/shape_s_dpsiref", "level1", "xdc/shape_s_dpsiref", 1, "Wb", ("shape_s_dpsiref",)),
)

D_ACT_V4: int = sum(g[3] for g in ACTUATOR_GROUPS_V4)       # 64
D_ACT_PACKED_V4: int = 2 * D_ACT_V4                          # 128 (64 values + 64 validity flags)
ACTUATOR_NAMES_V4: tuple[str, ...] = tuple(g[0] for g in ACTUATOR_GROUPS_V4)
ACTUATOR_CHANNELS_V4: tuple[int, ...] = tuple(g[3] for g in ACTUATOR_GROUPS_V4)
ACTUATOR_FLAT_CHANNEL_NAMES_V4: tuple[str, ...] = tuple(
    f"{g[0]}:{ch}" for g in ACTUATOR_GROUPS_V4 for ch in g[5]
)

_GROUP_SLICES_V4: dict[str, slice] = {}
_off = 0
for _g in ACTUATOR_GROUPS_V4:
    _GROUP_SLICES_V4[_g[0]] = slice(_off, _off + _g[3])
    _off += _g[3]

# Re-export TokaMark / G5 legal actuator index maps (identical indices 0..53; v4 extras 54..63 masked out!)
TOKAMARK_ACTUATOR_INDICES = actuators_v3.TOKAMARK_ACTUATOR_INDICES
GROUP5_VALVE_CHANNELS = actuators_v3.GROUP5_VALVE_CHANNELS
GROUP5_VALVE_INDICES = actuators_v3.GROUP5_VALVE_INDICES
TOKAMARK_TASK_ACTUATOR_INDICES = actuators_v3.TOKAMARK_TASK_ACTUATOR_INDICES


def mask_actuators_to_indices_v4(
    act_packed: torch.Tensor,
    allowed_indices: Sequence[int],
) -> torch.Tensor:
    """Zero out standardized values AND validity flags for channels not in ``allowed_indices``.

    Works on ``(..., 128)`` packed v4 tensors (returns a new tensor without mutating input).
    """
    if act_packed.shape[-1] != D_ACT_PACKED_V4:
        raise ValueError(
            f"Expected packed actuator dim {D_ACT_PACKED_V4}, got {tuple(act_packed.shape)}"
        )
    keep = torch.zeros(D_ACT_V4, dtype=torch.bool, device=act_packed.device)
    if allowed_indices:
        idx = torch.as_tensor(list(allowed_indices), dtype=torch.long, device=act_packed.device)
        if bool((idx < 0).any()) or bool((idx >= D_ACT_V4).any()):
            raise ValueError(
                f"allowed_indices out of bounds [0, {D_ACT_V4}): {list(allowed_indices)}"
            )
        keep[idx] = True
    mask_packed = torch.cat([keep, keep], dim=0).to(dtype=act_packed.dtype)
    return act_packed * mask_packed


@dataclass(frozen=True)
class ActuatorStatsV4:
    """Global train-split standardization parameters for Actuators v4 (5 ms, 64 channels)."""

    names: tuple[str, ...]
    channels: tuple[int, ...]
    channel_names: tuple[str, ...]
    mu: np.ndarray              # (64,) float64
    sd: np.ndarray              # (64,) float64
    n_train_shots: int
    n_valid_frames: np.ndarray  # (64,) int64
    dt_frame: float = timebase_v4.DT_FRAME_S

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
            "dt_frame": float(self.dt_frame),
        }

    @classmethod
    def from_dict(cls, doc: Mapping[str, Any]) -> ActuatorStatsV4:
        return cls(
            names=tuple(str(n) for n in doc["names"]),
            channels=tuple(int(c) for c in doc["channels"]),
            channel_names=tuple(str(c) for c in doc["channel_names"]),
            mu=np.asarray(doc["mu"], dtype=np.float64),
            sd=np.asarray(doc["sd"], dtype=np.float64),
            n_train_shots=int(doc["n_train_shots"]),
            n_valid_frames=np.asarray(doc["n_valid_frames"], dtype=np.int64),
            dt_frame=float(doc.get("dt_frame", timebase_v4.DT_FRAME_S)),
        )

    def to_manifest_dict(self) -> dict[str, Any]:
        d = self.dim
        return {
            "names": list(self.names) + ["validity"],
            "channels": [int(c) for c in self.channels] + [d],
            "mu_phys": [float(v) for v in self.mu] + [0.0] * d,
            "sd_phys": [float(v) for v in self.sd] + [1.0] * d,
            "compress": [
                "log10_floor_1e15" if n == "gas_injection/pressure" else "none"
                for n in self.names
            ]
            + ["none"],
            "channel_names": list(self.channel_names)
            + [f"valid:{c}" for c in self.channel_names],
            "total_dim": 2 * d,
            "dt_frame": float(self.dt_frame),
            "tokamark_actuator_indices": {
                k: list(v) for k, v in TOKAMARK_ACTUATOR_INDICES.items()
            },
            "group5_valve_indices": list(GROUP5_VALVE_INDICES),
        }

    def save(
        self, out_dir_or_prefix: Path | str, *, stem: str = "actuator_stats_v4"
    ) -> tuple[Path, Path]:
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
        tmp_json = json_path.with_name(f"{json_path.name}.{os.getpid()}.tmp")
        try:
            np.savez(
                tmp_npz,
                mu=self.mu,
                sd=self.sd,
                n_valid_frames=self.n_valid_frames,
                n_train_shots=np.asarray([self.n_train_shots], dtype=np.int64),
                dt_frame=np.asarray([self.dt_frame], dtype=np.float64),
            )
            os.replace(tmp_npz, npz_path)

            tmp_json.write_text(
                json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            os.replace(tmp_json, json_path)
        finally:
            tmp_npz.unlink(missing_ok=True)
            tmp_json.unlink(missing_ok=True)
        return npz_path, json_path

    @classmethod
    def load(
        cls, path_or_dir: Path | str, *, stem: str = "actuator_stats_v4"
    ) -> ActuatorStatsV4:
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
            return cls.from_dict(json.loads(json_path.read_text(encoding="utf-8")))
        with np.load(npz_path, allow_pickle=False) as z:
            dt_val = (
                float(np.asarray(z["dt_frame"]).reshape(()))
                if "dt_frame" in z.files
                else timebase_v4.DT_FRAME_S
            )
            return cls(
                names=ACTUATOR_NAMES_V4,
                channels=ACTUATOR_CHANNELS_V4,
                channel_names=ACTUATOR_FLAT_CHANNEL_NAMES_V4,
                mu=np.asarray(z["mu"], dtype=np.float64),
                sd=np.asarray(z["sd"], dtype=np.float64),
                n_train_shots=int(np.asarray(z["n_train_shots"]).reshape(())),
                n_valid_frames=np.asarray(z["n_valid_frames"], dtype=np.int64),
                dt_frame=dt_val,
            )


def _open_zarr_group_safe(path: Path) -> Any | None:
    if not path.is_dir():
        return None
    import zarr

    try:
        return zarr.open_group(str(path), mode="r")
    except Exception:
        return None


def _read_array_f64(grp: Any, key: str) -> np.ndarray | None:
    if grp is None or key not in grp:
        return None
    try:
        return np.asarray(grp[key][:], dtype=np.float64)
    except Exception:
        return None


def _resolve_time_array_for_var(
    grp: Any,
    var_key: str,
    preferred_time_keys: Sequence[str] = ("time",),
) -> np.ndarray | None:
    """Resolve the explicit 1D time array matching ``grp[var_key]`` via attrs or fallback keys."""
    if grp is None or var_key not in grp:
        return None
    try:
        arr_obj = grp[var_key]
        shape = arr_obj.shape
        t_len = int(shape[-1]) if len(shape) >= 1 else 0
        attrs = dict(arr_obj.attrs.asdict()) if hasattr(arr_obj, "attrs") else {}
    except Exception:
        return None
    if t_len <= 0:
        return None

    candidates: list[str] = []
    for attr_name in ("_ARRAY_DIMENSIONS", "dims"):
        dims = attrs.get(attr_name)
        if isinstance(dims, (list, tuple)) and dims:
            last_dim = str(dims[-1])
            if last_dim not in candidates:
                candidates.append(last_dim)
    for k in preferred_time_keys:
        if k not in candidates:
            candidates.append(k)

    for tk in candidates:
        t_arr = _read_array_f64(grp, tk)
        if t_arr is not None and t_arr.ndim == 1 and t_arr.size == t_len:
            return t_arr
    return None


def _bin_or_interp_frames(
    ts: np.ndarray,
    vals: np.ndarray,
    window_t0: float,
    n_frames: int,
    dt_frame: float = timebase_v4.DT_FRAME_S,
) -> tuple[np.ndarray, np.ndarray]:
    """Map explicit ``(ts, vals)`` onto 5 ms frames: bin-average where sampled, else linearly interpolate.

    Never assumes uniform ``dt``. Only interpolates strictly within ``[t_first_finite, t_last_finite]``
    and only across gaps <= ``4 * dt_frame`` (20 ms) so missing periods stay invalid.
    """
    means, valid = actuators_v3._accumulate_frames(
        ts, vals, window_t0, n_frames, dt_frame=dt_frame
    )
    if valid.all():
        return means, valid

    v = np.asarray(vals, dtype=np.float64)
    if v.ndim == 1:
        v = v[None, :]
    t = np.asarray(ts, dtype=np.float64).reshape(-1)
    n_f = int(n_frames)
    if n_f <= 0 or t.size < 2 or v.shape[1] != t.size:
        return means, valid

    frame_centers = float(window_t0) + (np.arange(n_f, dtype=np.float64) + 0.5) * float(dt_frame)
    max_gap_s = 4.0 * float(dt_frame)
    t_fin = np.isfinite(t)
    for ch in range(v.shape[0]):
        if valid[:, ch].all():
            continue
        ok = t_fin & np.isfinite(v[ch])
        if int(ok.sum()) < 2:
            continue
        tc = t[ok]
        vc = v[ch, ok]
        # Ensure ascending order
        if not bool(np.all(np.diff(tc) >= 0.0)):
            order = np.argsort(tc, kind="mergesort")
            tc = tc[order]
            vc = vc[order]
        miss = ~valid[:, ch]
        fc_miss = frame_centers[miss]
        in_span = (fc_miss >= tc[0]) & (fc_miss <= tc[-1])
        if not in_span.any():
            continue
        miss_idx = np.flatnonzero(miss)[in_span]
        fc_q = frame_centers[miss_idx]
        hi = np.searchsorted(tc, fc_q, side="right")
        hi = np.clip(hi, 1, tc.size - 1)
        lo = hi - 1
        gap = tc[hi] - tc[lo]
        within_gap = gap <= max_gap_s
        if within_gap.any():
            q_idx = miss_idx[within_gap]
            interp_vals = np.interp(frame_centers[q_idx], tc, vc)
            means[q_idx, ch] = interp_vals
            valid[q_idx, ch] = True
    return means, valid


def transform_gas_pressure_log10(arr: np.ndarray) -> np.ndarray:
    """Apply ``log10(max(x, 1e15))`` on finite entries of ``gas_injection/pressure``."""
    x = np.asarray(arr, dtype=np.float64)
    out = np.full_like(x, np.nan, dtype=np.float64)
    fin = np.isfinite(x)
    if fin.any():
        out[fin] = np.log10(np.maximum(x[fin], GAS_PRESSURE_FLOOR))
    return out


def load_raw_actuator_frames_v4(
    shot_id: int | str,
    window_t0: float,
    n_live_frames: int,
    *,
    level1_dir: Path | str = LEVEL1_DEFAULT,
    level1_act_dir: Path | str = LEVEL1_ACT_DEFAULT,
    level2_dir: Path | str = LEVEL2_DEFAULT,
    cache_v1_dir: Path | str = timebase_v4.CACHE_V1_DEFAULT,
    power_nbi_stats: transform.ChannelStats | None = None,
    dt_frame: float = timebase_v4.DT_FRAME_S,
) -> tuple[np.ndarray, np.ndarray]:
    """Load and timestamp-align all 64 Actuator v4 channels onto ``(n_live_frames, 64)`` at 5 ms."""
    shot = int(shot_id)
    n_f = int(n_live_frames)
    raw_out = np.full((n_f, D_ACT_V4), np.nan, dtype=np.float64)
    valid_out = np.zeros((n_f, D_ACT_V4), dtype=bool)
    if n_f <= 0:
        return raw_out, valid_out

    l1_root = Path(level1_dir) / f"{shot}.zarr"
    l1_act_root = Path(level1_act_dir) / f"{shot}.zarr"
    l2_root = Path(level2_dir) / f"{shot}.zarr"
    v1_root = Path(cache_v1_dir)

    # 1. Start with all 54 v3 actuator channels at indices 0..53
    raw_v3, valid_v3 = actuators_v3.load_raw_actuator_frames(
        shot,
        window_t0,
        n_f,
        level1_act_dir=level1_act_dir,
        level2_dir=level2_dir,
        cache_v1_dir=cache_v1_dir,
        power_nbi_stats=power_nbi_stats,
        dt_frame=dt_frame,
    )
    raw_out[:, : actuators_v3.D_ACT] = raw_v3
    valid_out[:, : actuators_v3.D_ACT] = valid_v3

    # 2. Direct level1/<shot>.zarr/anb (NEVER read energy-fraction powers from all-NaN level1_act!)
    l1_anb = _open_zarr_group_safe(l1_root / "anb")
    if l1_anb is not None:
        # Also backfill v3 sum_power if missing from level1_act
        for key in ("ss_sum_power", "sw_sum_power", "tot_sum_power"):
            sl = _GROUP_SLICES_V4[f"anb/{key}"]
            if not bool(valid_out[:, sl].any()):
                t_arr = _resolve_time_array_for_var(l1_anb, key, ("time",))
                arr = _read_array_f64(l1_anb, key)
                if t_arr is not None and arr is not None and arr.ndim == 1:
                    m, v = _bin_or_interp_frames(t_arr, arr, window_t0, n_f, dt_frame=dt_frame)
                    raw_out[:, sl] = m
                    valid_out[:, sl] = v
        # New Tier-1 v4 NBI energy-fraction powers (strictly from level1!)
        for key in (
            "ss_full_power",
            "ss_half_power",
            "ss_third_power",
            "sw_full_power",
            "sw_half_power",
            "sw_third_power",
        ):
            t_arr = _resolve_time_array_for_var(l1_anb, key, ("time",))
            arr = _read_array_f64(l1_anb, key)
            if t_arr is not None and arr is not None and arr.ndim == 1:
                m, v = _bin_or_interp_frames(t_arr, arr, window_t0, n_f, dt_frame=dt_frame)
                sl = _GROUP_SLICES_V4[f"anb/{key}"]
                raw_out[:, sl] = m
                valid_out[:, sl] = v

    # 3. Direct level1/<shot>.zarr/amc — prefer level1 for error_field_{02,05} and backfill others
    l1_amc = _open_zarr_group_safe(l1_root / "amc")
    if l1_amc is not None:
        for key in ("error_field_02", "error_field_05"):
            t_arr = _resolve_time_array_for_var(l1_amc, key, ("time",))
            arr = _read_array_f64(l1_amc, key)
            if t_arr is not None and arr is not None and arr.ndim == 1:
                m, v = _bin_or_interp_frames(t_arr, arr, window_t0, n_f, dt_frame=dt_frame)
                if bool(v.any()):
                    sl = _GROUP_SLICES_V4[f"amc/{key}"]
                    raw_out[:, sl] = m
                    valid_out[:, sl] = v
        for key in ("efps_current", "p6l_current", "p6u_current"):
            sl = _GROUP_SLICES_V4[f"amc/{key}"]
            if not bool(valid_out[:, sl].any()):
                t_arr = _resolve_time_array_for_var(l1_amc, key, ("time",))
                arr = _read_array_f64(l1_amc, key)
                if t_arr is not None and arr is not None and arr.ndim == 1:
                    m, v = _bin_or_interp_frames(t_arr, arr, window_t0, n_f, dt_frame=dt_frame)
                    raw_out[:, sl] = m
                    valid_out[:, sl] = v

    # 4. Direct level1/<shot>.zarr/xdc — shape_t_drref & shape_s_dpsiref using time1 (explicit attr/fallback!)
    l1_xdc = _open_zarr_group_safe(l1_root / "xdc")
    if l1_xdc is not None:
        for key in ("shape_t_drref", "shape_s_dpsiref"):
            t_arr = _resolve_time_array_for_var(l1_xdc, key, ("time1", "time"))
            arr = _read_array_f64(l1_xdc, key)
            if t_arr is not None and arr is not None and arr.ndim == 1:
                m, v = _bin_or_interp_frames(t_arr, arr, window_t0, n_f, dt_frame=dt_frame)
                sl = _GROUP_SLICES_V4[f"xdc/{key}"]
                raw_out[:, sl] = m
                valid_out[:, sl] = v

    # 5. level2/<shot>.zarr — controllers/zip_proxy, gas_injection/pressure (log10), and summary/power_nbi fallback
    l2_grp = _open_zarr_group_safe(l2_root)
    if l2_grp is not None:
        if "controllers" in l2_grp:
            ctrl_grp = l2_grp["controllers"]
            t_arr = _resolve_time_array_for_var(ctrl_grp, "zip_proxy", ("time",))
            arr = _read_array_f64(ctrl_grp, "zip_proxy")
            if t_arr is not None and arr is not None and arr.ndim == 1:
                m, v = _bin_or_interp_frames(t_arr, arr, window_t0, n_f, dt_frame=dt_frame)
                sl = _GROUP_SLICES_V4["controllers/zip_proxy"]
                raw_out[:, sl] = m
                valid_out[:, sl] = v

        if "gas_injection" in l2_grp:
            gas_grp = l2_grp["gas_injection"]
            t_arr = _resolve_time_array_for_var(gas_grp, "pressure", ("time",))
            arr = _read_array_f64(gas_grp, "pressure")
            if t_arr is not None and arr is not None and arr.ndim == 1:
                arr_log = transform_gas_pressure_log10(arr)
                m, v = _bin_or_interp_frames(t_arr, arr_log, window_t0, n_f, dt_frame=dt_frame)
                sl = _GROUP_SLICES_V4["gas_injection/pressure"]
                raw_out[:, sl] = m
                valid_out[:, sl] = v

        # Backfill summary/power_nbi from level2 for extra L2 shots that lack cache/v1/<shot>.h5
        sl_nbi = _GROUP_SLICES_V4["summary/power_nbi"]
        if not bool(valid_out[:, sl_nbi].any()) and "summary" in l2_grp:
            sum_grp = l2_grp["summary"]
            t_arr = _resolve_time_array_for_var(sum_grp, "power_nbi", ("time",))
            arr = _read_array_f64(sum_grp, "power_nbi")
            if t_arr is not None and arr is not None and arr.ndim == 1:
                m, v = _bin_or_interp_frames(t_arr, arr, window_t0, n_f, dt_frame=dt_frame)
                raw_out[:, sl_nbi] = m
                valid_out[:, sl_nbi] = v

    return raw_out, valid_out


def _act_v4_stats_worker(
    args: tuple[Any, ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    shot, plasma_range, l1_dir, l1_act_dir, l2_dir, v1_dir, nbi_stats, dt_frame = args
    if plasma_range is None:
        w_t0 = None
        n_live = None
        shot_h5 = Path(v1_dir) / "shots" / f"{int(shot)}.h5"
        if shot_h5.is_file():
            ip_stats = transform.load_stats(Path(v1_dir) / "stats.npz")[timebase_v4.PLASMA_IP_SIGNAL]
            sd = cache.read_shot(shot_h5, [timebase_v4.PLASMA_IP_SIGNAL])
            grid, _ = timebase_v4.shot_window_span_v4(sd, ip_stats, dt_frame=dt_frame)
            if grid is not None:
                w_t0 = float(grid["window_t0"])
                n_live = int(grid["n_live_frames"])
        else:
            # Extra L2 shot fallback: read summary/ip directly from level2
            l2_sum = _open_zarr_group_safe(Path(l2_dir) / f"{int(shot)}.zarr" / "summary")
            t_ip = _resolve_time_array_for_var(l2_sum, "ip", ("time",))
            v_ip = _read_array_f64(l2_sum, "ip")
            if t_ip is not None and v_ip is not None:
                grid, _ = timebase_v4.shot_window_span_from_ip_series(
                    t_ip, v_ip, dt_frame=dt_frame
                )
                if grid is not None:
                    w_t0 = float(grid["window_t0"])
                    n_live = int(grid["n_live_frames"])
        if w_t0 is None or n_live is None:
            return (
                np.zeros(D_ACT_V4, dtype=np.int64),
                np.zeros(D_ACT_V4, dtype=np.float64),
                np.zeros(D_ACT_V4, dtype=np.float64),
                False,
            )
    else:
        w_t0, n_live = float(plasma_range[0]), int(plasma_range[1])

    raw, valid = load_raw_actuator_frames_v4(
        shot,
        w_t0,
        n_live,
        level1_dir=l1_dir,
        level1_act_dir=l1_act_dir,
        level2_dir=l2_dir,
        cache_v1_dir=v1_dir,
        power_nbi_stats=nbi_stats,
        dt_frame=dt_frame,
    )
    cnt = valid.sum(axis=0).astype(np.int64)
    mean = np.zeros(D_ACT_V4, dtype=np.float64)
    m2 = np.zeros(D_ACT_V4, dtype=np.float64)
    for j in range(D_ACT_V4):
        if cnt[j] > 0:
            vals = raw[valid[:, j], j]
            m = float(vals.mean())
            mean[j] = m
            m2[j] = float(((vals - m) ** 2).sum())
    return cnt, mean, m2, True


def fit_actuator_stats_v4(
    train_shots: Sequence[int | str],
    *,
    val_shots: Sequence[int | str] = (),
    test_shots: Sequence[int | str] = (),
    plasma_ranges: Mapping[int, tuple[float, int]] | Mapping[str, tuple[float, int]] | None = None,
    level1_dir: Path | str = LEVEL1_DEFAULT,
    level1_act_dir: Path | str = LEVEL1_ACT_DEFAULT,
    level2_dir: Path | str = LEVEL2_DEFAULT,
    cache_v1_dir: Path | str = timebase_v4.CACHE_V1_DEFAULT,
    workers: int = 64,
    dt_frame: float = timebase_v4.DT_FRAME_S,
) -> ActuatorStatsV4:
    """Fit global train-split mean/std across all 64 Actuator v4 channels at 5 ms.

    Explicitly rejects any overlap with ``val_shots`` or ``test_shots``.
    """
    train_sorted = sorted({int(x) for x in train_shots})
    if not train_sorted:
        raise ValueError("fit_actuator_stats_v4: train_shots cannot be empty")
    forbidden = {int(x) for x in val_shots} | {int(x) for x in test_shots}
    overlap = set(train_sorted) & forbidden
    if overlap:
        raise ValueError(
            f"fit_actuator_stats_v4: train_shots overlaps val/test on {len(overlap)} shots: "
            f"{sorted(overlap)[:5]}"
        )

    v1_path = Path(cache_v1_dir)
    nbi_stats = None
    stats_npz = v1_path / "stats.npz"
    if stats_npz.is_file():
        nbi_stats = transform.load_stats(stats_npz).get("summary-power_nbi")

    jobs: list[tuple[Any, ...]] = []
    for s in train_sorted:
        pr = None
        if plasma_ranges is not None:
            pr = plasma_ranges.get(s)  # type: ignore[arg-type]
            if pr is None:
                pr = plasma_ranges.get(str(s))  # type: ignore[arg-type]
        jobs.append(
            (
                s,
                pr,
                str(level1_dir),
                str(level1_act_dir),
                str(level2_dir),
                str(v1_path),
                nbi_stats,
                float(dt_frame),
            )
        )

    acc_n = np.zeros(D_ACT_V4, dtype=np.int64)
    acc_mean = np.zeros(D_ACT_V4, dtype=np.float64)
    acc_m2 = np.zeros(D_ACT_V4, dtype=np.float64)
    n_shots_used = 0

    if workers <= 1 or len(jobs) <= 1:
        for cnt, mean, m2, ok in map(_act_v4_stats_worker, jobs):
            if ok:
                n_shots_used += 1
                acc_n, acc_mean, acc_m2 = actuators_v3._chan_merge(
                    acc_n, acc_mean, acc_m2, cnt, mean, m2
                )
    else:
        ctx = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=min(int(workers), len(jobs)), mp_context=ctx
        ) as ex:
            for cnt, mean, m2, ok in ex.map(_act_v4_stats_worker, jobs, chunksize=16):
                if ok:
                    n_shots_used += 1
                    acc_n, acc_mean, acc_m2 = actuators_v3._chan_merge(
                        acc_n, acc_mean, acc_m2, cnt, mean, m2
                    )

    if n_shots_used == 0:
        raise RuntimeError(
            "fit_actuator_stats_v4: no training shots with valid 5 ms plasma windows loaded"
        )

    sd = np.ones(D_ACT_V4, dtype=np.float64)
    has_var = acc_n > 1
    sd[has_var] = np.sqrt(np.maximum(acc_m2[has_var] / acc_n[has_var], 0.0))
    sd = np.where((acc_n > 0) & (sd > 0.0), sd, 1.0)
    mu = np.where(acc_n > 0, acc_mean, 0.0)

    return ActuatorStatsV4(
        names=ACTUATOR_NAMES_V4,
        channels=ACTUATOR_CHANNELS_V4,
        channel_names=ACTUATOR_FLAT_CHANNEL_NAMES_V4,
        mu=mu,
        sd=sd,
        n_train_shots=n_shots_used,
        n_valid_frames=acc_n,
        dt_frame=float(dt_frame),
    )


def standardize_actuator_frames_v4(
    raw_means: np.ndarray,
    valid: np.ndarray,
    stats: ActuatorStatsV4,
    *,
    padded_frames: int = timebase_v4.MIN_PADDED_FRAMES,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Standardize ``(n_live, 64)`` raw actuator means and pad to ``>= padded_frames``."""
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


def load_actuator_frame_tensor_v4(
    shot_id: int | str,
    window_t0: float,
    n_live_frames: int,
    stats: ActuatorStatsV4,
    *,
    padded_frames: int = timebase_v4.MIN_PADDED_FRAMES,
    level1_dir: Path | str = LEVEL1_DEFAULT,
    level1_act_dir: Path | str = LEVEL1_ACT_DEFAULT,
    level2_dir: Path | str = LEVEL2_DEFAULT,
    cache_v1_dir: Path | str = timebase_v4.CACHE_V1_DEFAULT,
    power_nbi_stats: transform.ChannelStats | None = None,
    dt_frame: float = timebase_v4.DT_FRAME_S,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Load, standardize, and zero-pad Actuators v4 tensors ``(F_pad, 64), (F_pad, 64)``."""
    raw_means, valid = load_raw_actuator_frames_v4(
        shot_id,
        window_t0,
        n_live_frames,
        level1_dir=level1_dir,
        level1_act_dir=level1_act_dir,
        level2_dir=level2_dir,
        cache_v1_dir=cache_v1_dir,
        power_nbi_stats=power_nbi_stats,
        dt_frame=dt_frame,
    )
    return standardize_actuator_frames_v4(
        raw_means, valid, stats, padded_frames=padded_frames
    )


def pack_actuator_tensor_v4(
    act_norm: torch.Tensor, act_valid: torch.Tensor
) -> torch.Tensor:
    """Pack ``(F, 64)`` standardized values and ``(F, 64)`` validity into ``(F, 128)``."""
    return torch.cat([act_norm, act_valid.to(dtype=act_norm.dtype)], dim=-1)
