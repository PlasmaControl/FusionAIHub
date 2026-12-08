"""MAST v2 (25 ms) dynamics trainer patches, validation guards, and log/metric exporters."""

from __future__ import annotations

import contextlib
import csv
import inspect
import json
import os
import warnings
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

with warnings.catch_warnings():
    warnings.filterwarnings(
        "ignore",
        message=r".*torch\.jit\.script.*is deprecated.*",
        category=FutureWarning,
    )
    from ... import eval_dynamics as ev
    from ... import train_codec as tc
    from ... import train_dynamics as td

from ...dynamics_config import ModalitySpec
from . import actuators, curate_v2, frame_cache, timebase

DEFAULT_CACHE_DIR: Path = frame_cache.DEFAULT_CACHE_DIR
DEFAULT_CODECS_DIR: Path = frame_cache.DEFAULT_CODECS_DIR
DEFAULT_GATE_STATUS_PATH: Path = frame_cache.DEFAULT_GATE_STATUS_PATH
CANONICAL_BEST_METRIC: str = "physical_rollout_composite"

_ORIG: dict[str, Any] = {
    "td_cache_modality_specs": td.cache_modality_specs,
    "td_resolve_split": td.resolve_split,
    "td_build_presence": td.build_presence,
    "td_act_spec": td._ACT_SPEC,
    "td_frame_s": td._FRAME_S,
    "td_dataset_init": td.FrameCodeDataset.__init__,
    "td_all_reduce_gradients": td.Trainer._all_reduce_gradients,
    "td_log_validation": td.Trainer._log_validation,
    "tc_ddp_init": tc._DDPState.__init__,
    "ev_frame_s": ev.FRAME_S,
    "ev_global_actuator_stats": ev._global_actuator_stats,
}

_PATCHED_ACTIVE: bool = False


def load_manifest(cache_dir: Path | str) -> dict[str, Any]:
    """Read and return ``<cache_dir>/_codec_manifest.json``."""
    path = Path(cache_dir) / "_codec_manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"MAST v2 codec manifest not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def modality_specs_from_manifest(cache_dir: Path | str) -> tuple[ModalitySpec, ...]:
    """Return ``ModalitySpec`` tuple in exact manifest key order."""
    manifest = load_manifest(cache_dir)
    entries = manifest["modalities"]
    return tuple(
        ModalitySpec(
            name=str(name),
            family=str(entry["family"]),
            n_tok=int(entry["n_tok"]),
            codebook_size=int(entry["codebook_size"]),
        )
        for name, entry in entries.items()
    )


def actuator_spec_from_manifest(cache_dir: Path | str) -> tuple[tuple[str, int], ...]:
    """Return ``((actuator_name, n_channels), ...)`` from ``_codec_manifest.json``."""
    act = load_manifest(cache_dir)["actuators"]
    return tuple((str(n), int(c)) for n, c in zip(act["names"], act["channels"]))


def load_v2_actuator_stats(
    codecs_dir: Path | str | None = None,
    *,
    cache_dir: Path | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Return ``(mu_108, sd_108)`` float32 tensors for Actuators v2 (54 channels + 54 validity)."""
    if codecs_dir is not None:
        cpath = Path(codecs_dir)
        npz_path = cpath if cpath.suffix == ".npz" else cpath / "actuator_stats_v2.npz"
        if npz_path.is_file():
            st = actuators.ActuatorStatsV2.load(npz_path)
            d = st.dim
            mu = torch.cat(
                [torch.as_tensor(st.mu, dtype=torch.float32), torch.zeros(d, dtype=torch.float32)]
            )
            sd = torch.cat(
                [torch.as_tensor(st.sd, dtype=torch.float32), torch.ones(d, dtype=torch.float32)]
            )
            return mu, sd
    if cache_dir is not None:
        mpath = Path(cache_dir) / "_codec_manifest.json"
        if mpath.is_file():
            act = load_manifest(cache_dir).get("actuators", {})
            mu_phys = act.get("mu_phys")
            sd_phys = act.get("sd_phys")
            if mu_phys is not None and sd_phys is not None:
                return (
                    torch.as_tensor([float(x) for x in mu_phys], dtype=torch.float32),
                    torch.as_tensor([float(x) for x in sd_phys], dtype=torch.float32),
                )
    return None


def validate_v2_train_args(
    *,
    use_live: bool = True,
    k0_seed: int = timebase.K0_SEED,
    n_predict: int = timebase.N_PREDICT,
    max_frames: int = timebase.MAX_FRAMES,
    rollout_horizon: int = 0,
    snapshot_every: int = 1000,
    ckpt_every: int = 1000,
    mask_absent: bool = True,
    mod_weights: Mapping[str, float] | None = None,
    min_mirnov_share: float = 0.0,
    act_cross_attn: bool | int | None = None,
) -> None:
    """Validate mandatory MAST v2 (25 ms) Phase-B training invariants."""
    if not bool(use_live):
        raise ValueError(
            "MAST v2 requires use_live=True because 93.6% of cached shots have < 24 live "
            "frames and are zero-padded on the tail with live=0."
        )
    if not bool(mask_absent):
        raise ValueError("MAST v2 requires mask_absent=True so absent diagnostics are excluded from loss.")
    if int(k0_seed) != timebase.K0_SEED:
        raise ValueError(f"MAST v2 requires k0_seed={timebase.K0_SEED}, got {k0_seed}")
    if int(n_predict) != timebase.N_PREDICT:
        raise ValueError(f"MAST v2 requires n_predict={timebase.N_PREDICT}, got {n_predict}")
    if int(max_frames) != timebase.MAX_FRAMES:
        raise ValueError(f"MAST v2 requires max_frames={timebase.MAX_FRAMES}, got {max_frames}")
    if int(k0_seed) + int(n_predict) != int(max_frames):
        raise ValueError(
            f"k0_seed ({k0_seed}) + n_predict ({n_predict}) must equal max_frames ({max_frames})"
        )
    rh = int(rollout_horizon)
    if rh < 0 or rh > int(n_predict):
        raise ValueError(
            f"rollout_horizon ({rh}) must be in [0, n_predict={n_predict}]"
        )
    se = int(snapshot_every)
    ce = int(ckpt_every)
    if se < 0:
        raise ValueError(f"snapshot_every must be >= 0, got {se}")
    if se > 0 and ce > 0 and se % ce != 0:
        raise ValueError(f"snapshot_every ({se}) must be a multiple of ckpt_every ({ce})")
    if mod_weights is not None:
        if not mod_weights:
            raise ValueError("mod_weights cannot be empty")
        total = sum(float(v) for v in mod_weights.values())
        if total <= 0.0:
            raise ValueError("mod_weights must sum to a positive value")
        if min_mirnov_share > 0.0:
            mirnov_w = float(mod_weights.get("mirnov_omv", 0.0)) + float(
                mod_weights.get("mirnov_cc", 0.0)
            )
            share = mirnov_w / total
            if share < float(min_mirnov_share):
                raise ValueError(
                    f"Mirnov weight share {share:.3f} < required {min_mirnov_share:.3f}"
                )


def resolve_v2_split(
    cache_dir,
    out_dir,
    val_n: int,
    split_seed: int = 0,
    train_cap: int = 0,
    test_n: int = 0,
    pin_val=(),
    pin_train=(),
    pin_both=(),
    write: bool = True,
    log=print,
) -> tuple[list[str], list[str], list[str]]:
    """Load frozen ``splits.json`` filtered to cached numeric ``{shot}.pt`` files; test strictly held out."""
    cache_path = Path(cache_dir)
    splits_path = cache_path / "splits.json"
    if not splits_path.is_file():
        raise FileNotFoundError(f"MAST v2 splits.json not found: {splits_path}")
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    cached = {
        p.stem for p in cache_path.glob("*.pt") if p.stem.isdigit()
    }

    train = [str(int(s)) for s in splits["train"] if str(int(s)) in cached]
    val = [str(int(s)) for s in splits["val"] if str(int(s)) in cached]
    test = [str(int(s)) for s in splits["test"] if str(int(s)) in cached]

    if set(test) & (set(train) | set(val)):
        raise ValueError("splits.json overlaps test with train or val")

    if write and out_dir is not None:
        out_path = Path(out_dir)
        record = {
            "source": str(splits_path.resolve()),
            "cache_dir": str(cache_path.resolve()),
            "split_seed": int(split_seed),
            "val_n": len(val),
            "test_n": len(test),
            "pin_val": list(pin_val),
            "pin_train": list(pin_train),
            "pin_both": list(pin_both),
            "train": train,
            "val": val,
            "test": test,
        }
        target = out_path / "split_shots.json"
        frame_cache.save_json_atomic(record, target, indent=1)
        if log is not None:
            log(
                f"[dynamics_v2] split loaded from {splits_path} -> {target} "
                f"(train {len(train)}/val {len(val)}/test {len(test)} HELD OUT)"
            )
    elif log is not None:
        log(
            f"[dynamics_v2] split loaded from {splits_path} "
            f"(train {len(train)}/val {len(val)}/test {len(test)} HELD OUT)"
        )
    if train_cap:
        train = train[: int(train_cap)]
    return train, val, test


def build_v2_presence(
    cache_dir, out_path=None, log=print
) -> dict[str, dict[str, bool]]:
    """Build exact presence map from ``entry['present']`` stored in MAST v2 cache entries."""
    cdir = Path(cache_dir)
    stems = sorted(p.stem for p in cdir.glob("*.pt") if p.stem.isdigit())
    presence: dict[str, dict[str, bool]] = {}
    fallback_needed = False
    for shot in stems:
        entry = torch.load(cdir / f"{shot}.pt", map_location="cpu", weights_only=False)
        if "present" not in entry:
            fallback_needed = True
            break
        presence[shot] = {str(k): bool(v) for k, v in entry["present"].items()}
    if fallback_needed:
        return _ORIG["td_build_presence"](cache_dir, out_path=out_path, log=log)
    if out_path is not None:
        frame_cache.write_presence_json(presence, Path(out_path).parent)
        if log is not None:
            log(f"[dynamics_v2] presence -> {out_path} ({len(presence)} shots)")
    return presence


def export_train_logs_and_metrics(
    out_dir: Path | str,
    *,
    best_metric: str = CANONICAL_BEST_METRIC,
) -> tuple[Path, Path]:
    """Synthesize ``train_log.csv`` and ``val_metrics.json`` from ``loss_history.jsonl``."""
    run_dir = Path(out_dir)
    hist_path = run_dir / "loss_history.jsonl"
    csv_path = run_dir / "train_log.csv"
    metrics_path = run_dir / "val_metrics.json"
    if not hist_path.is_file():
        raise FileNotFoundError(f"Missing loss_history.jsonl in {run_dir}")

    records: list[dict[str, Any]] = []
    for line in hist_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        records.append(json.loads(s))

    by_step: dict[int, dict[str, Any]] = {}
    mod_names_set: set[str] = set()
    min_val_loss = float("inf")
    min_val_loss_step: int | None = None
    latest_val_record: dict[str, Any] | None = None

    for rec in records:
        step = int(rec.get("step", 0))
        row = by_step.setdefault(step, {"step": step})
        for k in ("loss", "loss_eqw", "rollout_loss", "ss", "grad_norm", "lr"):
            if k in rec and rec[k] is not None:
                row[k] = rec[k]
        if "val_loss" in rec:
            row["val_loss"] = rec["val_loss"]
            row["gen_loss"] = rec.get("gen_loss")
            row["rollout_val_loss"] = rec.get("rollout_val_loss")
            vp = rec.get("val_permod") or {}
            gp = rec.get("gen_permod") or {}
            for m, v in vp.items():
                mod_names_set.add(str(m))
                row[f"masked_ce/{m}"] = v
            for m, v in gp.items():
                mod_names_set.add(str(m))
                row[f"gen_ce/{m}"] = v
            vl = float(rec["val_loss"])
            if vl < min_val_loss:
                min_val_loss = vl
                min_val_loss_step = step
            latest_val_record = rec

    mod_names = sorted(mod_names_set)
    columns = [
        "step",
        "loss",
        "loss_eqw",
        "rollout_loss",
        "lr",
        "ss",
        "grad_norm",
        "val_loss",
        "gen_loss",
        "rollout_val_loss",
    ]
    for m in mod_names:
        columns.append(f"masked_ce/{m}")
    for m in mod_names:
        columns.append(f"gen_ce/{m}")

    tmp_csv = csv_path.with_name(f"{csv_path.name}.{os.getpid()}.tmp")
    try:
        with open(tmp_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=columns)
            writer.writeheader()
            for step in sorted(by_step):
                r = by_step[step]
                writer.writerow({c: r.get(c, "") for c in columns})
        os.replace(tmp_csv, csv_path)
    finally:
        tmp_csv.unlink(missing_ok=True)

    val_doc: dict[str, Any] = {
        "best_metric": str(best_metric),
        "min_val_loss": min_val_loss if min_val_loss_step is not None else None,
        "min_val_loss_step": min_val_loss_step,
    }
    if latest_val_record is not None:
        val_doc["step"] = int(latest_val_record.get("step", 0))
        val_doc["val_loss"] = float(latest_val_record["val_loss"])
        if latest_val_record.get("gen_loss") is not None:
            val_doc["gen_loss"] = float(latest_val_record["gen_loss"])
        if latest_val_record.get("rollout_val_loss") is not None:
            val_doc["rollout_val_loss"] = float(latest_val_record["rollout_val_loss"])
        masked_ce = {
            str(k): float(v)
            for k, v in (latest_val_record.get("val_permod") or {}).items()
        }
        gen_ce = {
            str(k): float(v)
            for k, v in (latest_val_record.get("gen_permod") or {}).items()
        }
        val_doc["masked_ce"] = masked_ce
        val_doc["gen_ce"] = gen_ce
        for m, v in masked_ce.items():
            val_doc[f"masked_ce/{m}"] = v
        for m, v in gen_ce.items():
            val_doc[f"gen_ce/{m}"] = v

    frame_cache.save_json_atomic(val_doc, metrics_path, indent=2)
    return csv_path, metrics_path


def _install_ddp_fallback_and_coalesced_sync(ddp_backend: str = "auto") -> None:
    orig_ddp_init = _ORIG["tc_ddp_init"]
    orig_all_reduce = _ORIG["td_all_reduce_gradients"]
    mode = str(ddp_backend or "auto").strip().lower()

    def _v2_ddp_init(self, backend: str = "nccl", timeout_minutes: float | None = None) -> None:
        req = os.environ.get("IGNITE_DDP_BACKEND", "").strip().lower() or mode
        ws = int(os.environ.get("WORLD_SIZE", "1"))
        if ws <= 1:
            orig_ddp_init(self, backend=backend, timeout_minutes=timeout_minutes)
            self._v2_backend = "none"
            return
        if req == "gloo":
            orig_ddp_init(self, backend="gloo", timeout_minutes=timeout_minutes)
            self._v2_backend = "gloo"
            return
        if req == "nccl":
            orig_ddp_init(self, backend="nccl", timeout_minutes=timeout_minutes)
            self._v2_backend = "nccl"
            return
        # auto: try nccl, fall back to gloo if NVML / NCCL communicator init fails
        try:
            orig_ddp_init(self, backend="nccl", timeout_minutes=timeout_minutes)
            self._v2_backend = "nccl"
        except RuntimeError as exc:
            msg = str(exc)
            if "nvml" not in msg.lower() and "nccl" not in msg.lower() and "mismatch" not in msg.lower():
                raise
            if dist.is_initialized():
                try:
                    dist.destroy_process_group()
                except Exception:
                    pass
            rank = int(os.environ.get("RANK", os.environ.get("SLURM_PROCID", 0)))
            if rank == 0:
                print(
                    f"[dynamics_v2] NCCL init failed ({msg.splitlines()[0]}); "
                    f"falling back to gloo with coalesced gradient sync",
                    flush=True,
                )
            orig_ddp_init(self, backend="gloo", timeout_minutes=timeout_minutes)
            self._v2_backend = "gloo"

    def _v2_all_reduce_gradients(self) -> None:
        world_size = self.ddp.world_size
        if world_size <= 1:
            return
        backend = getattr(self.ddp, "_v2_backend", None)
        if backend is None and dist.is_initialized():
            backend = dist.get_backend()
        if backend != "gloo":
            orig_all_reduce(self)
            return
        grads = [p.grad for p in self.model.parameters() if p.grad is not None]
        if not grads:
            return
        by_dtype: dict[torch.dtype, list[torch.Tensor]] = {}
        for g in grads:
            by_dtype.setdefault(g.dtype, []).append(g)
        for dtype, group in by_dtype.items():
            flat = torch._utils._flatten_dense_tensors(group)
            if flat.dtype in (torch.float32, torch.float64):
                comm = flat.to(torch.bfloat16)
                dist.all_reduce(comm, op=dist.ReduceOp.SUM)
                flat = comm.to(dtype=flat.dtype)
            else:
                dist.all_reduce(flat, op=dist.ReduceOp.SUM)
            flat.div_(float(world_size))
            unflat = torch._utils._unflatten_dense_tensors(flat, group)
            for orig_g, synced_g in zip(group, unflat):
                orig_g.copy_(synced_g)

    tc._DDPState.__init__ = _v2_ddp_init
    td.Trainer._all_reduce_gradients = _v2_all_reduce_gradients


def _install_dataset_timebase_patch(
    *, t0_start: float = 0.0, frame_s: float = timebase.DT_FRAME_S
) -> None:
    """Wrap ``FrameCodeDataset.__init__`` to default ``t0_start=0.0, frame_s=0.025``."""
    orig_init = _ORIG["td_dataset_init"]
    sig = inspect.signature(orig_init)

    def _v2_dataset_init(self, *args: Any, **kwargs: Any) -> None:
        bound = sig.bind_partial(self, *args, **kwargs)
        if "t0_start" not in bound.arguments:
            bound.arguments["t0_start"] = float(t0_start)
        if "frame_s" not in bound.arguments:
            bound.arguments["frame_s"] = float(frame_s)
        orig_init(*bound.args, **bound.kwargs)

    td.FrameCodeDataset.__init__ = _v2_dataset_init


def _install_val_log_hook(best_metric: str = CANONICAL_BEST_METRIC) -> None:
    orig_log_val = _ORIG["td_log_validation"]

    def _v2_log_validation(self, masked, generation, skill) -> None:
        orig_log_val(self, masked, generation, skill)
        if getattr(self, "is_main", True):
            try:
                export_train_logs_and_metrics(self.out_dir, best_metric=best_metric)
            except Exception as exc:
                self.log(f"[dynamics_v2] warning: failed to export train_log.csv/val_metrics.json: {exc}")

    td.Trainer._log_validation = _v2_log_validation


def patch_ignite_v2(
    cache_dir: Path | str | None = None,
    *,
    codecs_dir: Path | str | None = None,
    oversample_parquet: Path | str | None = None,
    train_shots: Iterable[int | str] | None = None,
    ddp_backend: str = "auto",
    best_metric: str = CANONICAL_BEST_METRIC,
    validate_manifest: bool = True,
    log: Any = print,
) -> None:
    """Apply all MAST v2 (25 ms) patches onto ``train_dynamics``, ``train_codec``, and ``eval_dynamics``."""
    global _PATCHED_ACTIVE
    actuators.check_ignite_act_global_compat(None)

    # Ensure clean ordering if curate_v2 was already patched earlier
    if curate_v2._ORIG_DATASET_HOOKS:
        curate_v2.unpatch_combined_oversample()
        curate_v2._ORIG_DATASET_HOOKS.clear()

    cdir = Path(cache_dir) if cache_dir is not None else None
    if cdir is not None and validate_manifest:
        frame_cache.validate_cache_manifest(cdir / "_codec_manifest.json", check_files=False)

    td.cache_modality_specs = modality_specs_from_manifest
    td.resolve_split = resolve_v2_split
    td.build_presence = build_v2_presence
    td._FRAME_S = timebase.DT_FRAME_S
    ev.FRAME_S = timebase.DT_FRAME_S

    if cdir is not None and (cdir / "_codec_manifest.json").is_file():
        td._ACT_SPEC = actuator_spec_from_manifest(cdir)
    stats_pair = load_v2_actuator_stats(codecs_dir=codecs_dir, cache_dir=cdir)
    if stats_pair is not None:
        ev._global_actuator_stats = lambda _s=stats_pair: _s

    _install_ddp_fallback_and_coalesced_sync(ddp_backend=ddp_backend)
    _install_dataset_timebase_patch(t0_start=0.0, frame_s=timebase.DT_FRAME_S)
    _install_val_log_hook(best_metric=best_metric)

    # CRITICAL: curate_v2 MUST wrap AFTER FrameCodeDataset.__init__ has been patched with frame_s=0.025!
    if oversample_parquet is not None:
        pq = Path(oversample_parquet)
        if not pq.is_file():
            raise FileNotFoundError(f"Oversample parquet not found: {pq}")
        if train_shots is None:
            if cdir is None:
                raise ValueError("train_shots or cache_dir required when oversample_parquet is set")
            splits_path = cdir / "splits.json"
            splits_doc = json.loads(splits_path.read_text(encoding="utf-8"))
            train_shots = splits_doc["train"]
        curate_v2.patch_combined_oversample(pq, train_shots, log=log)

    _PATCHED_ACTIVE = True


def unpatch_ignite_v2() -> None:
    """Restore original ``train_dynamics``, ``train_codec``, and ``eval_dynamics`` attributes."""
    global _PATCHED_ACTIVE
    if curate_v2._ORIG_DATASET_HOOKS:
        curate_v2.unpatch_combined_oversample()
        curate_v2._ORIG_DATASET_HOOKS.clear()
    td.cache_modality_specs = _ORIG["td_cache_modality_specs"]
    td.resolve_split = _ORIG["td_resolve_split"]
    td.build_presence = _ORIG["td_build_presence"]
    td._ACT_SPEC = _ORIG["td_act_spec"]
    td._FRAME_S = _ORIG["td_frame_s"]
    td.FrameCodeDataset.__init__ = _ORIG["td_dataset_init"]
    td.Trainer._all_reduce_gradients = _ORIG["td_all_reduce_gradients"]
    td.Trainer._log_validation = _ORIG["td_log_validation"]
    tc._DDPState.__init__ = _ORIG["tc_ddp_init"]
    ev.FRAME_S = _ORIG["ev_frame_s"]
    ev._global_actuator_stats = _ORIG["ev_global_actuator_stats"]
    _PATCHED_ACTIVE = False


@contextlib.contextmanager
def patched_ignite_v2(
    cache_dir: Path | str | None = None,
    **kwargs: Any,
) -> Iterator[None]:
    """Context manager applying :func:`patch_ignite_v2` and restoring cleanly on exit."""
    patch_ignite_v2(cache_dir, **kwargs)
    try:
        yield
    finally:
        unpatch_ignite_v2()
