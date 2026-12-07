#!/usr/bin/env python3
"""Read-only wrapper to evaluate our local TokaMind FT-Base replication on TokaMark `val_report`.

Never modifies `/models/tokamind/` (neither tracked files nor `runs/`). All logs, CSVs,
and provenance JSONs are written strictly under `--out-dir` (default:
`/models/intermediate/mast/v3_5ms/eval/same_split_tokamark_val_report/tokamind`).

Run with TokaMind's own venv so exact TokaMark/MMT dependencies match the original replication:
    CUDA_VISIBLE_DEVICES="" /models/tokamind/.venv/bin/python \
        scripts/mast/v3_eval_tokamind_val_report.py --tasks task_1-2
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd
import torch

TOKAMIND_REPO = Path("/models/tokamind/repo")
FUSION_REPO = Path(__file__).resolve().parents[2]
DEFAULT_OUT_DIR = Path("/models/intermediate/mast/v3_5ms/eval/same_split_tokamark_val_report/tokamind")

ALL_TOKAMARK_TASKS = tuple(
    f"task_{g}-{i}" for g, n in ((1, 3), (2, 3), (3, 3), (4, 5)) for i in range(1, n + 1)
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_sha(repo_dir: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out
    except Exception:
        return "unknown"


def _find_best_ckpt_file(run_dir: Path) -> Path | None:
    best_dir = run_dir / "checkpoints" / "best"
    if best_dir.is_file():
        return best_dir
    if best_dir.is_dir():
        pts = sorted(best_dir.glob("*.pt")) + sorted(best_dir.glob("*.pth"))
        if pts:
            return pts[0]
    pts = sorted((run_dir / "checkpoints").glob("*best*.pt")) if (run_dir / "checkpoints").is_dir() else []
    return pts[0] if pts else None


def eval_single_task(
    task: str,
    *,
    tag: str,
    split: str,
    out_dir: Path,
    num_workers_override: int | None,
    batch_size_override: int | None,
    allow_sealed_test: bool = False,
) -> dict[str, Any]:
    if split == "test" and not allow_sealed_test:
        raise PermissionError("Refusing to evaluate sealed 'test' split without --allow-sealed-test.")
    if split not in ("val_report", "val_select", "val", "test"):
        raise ValueError(f"Unsupported split={split!r}")

    # TokaMind's convention-based config loader resolves relative paths from TOKAMIND_REPO.
    os.chdir(TOKAMIND_REPO)
    if str(TOKAMIND_REPO) not in sys.path:
        sys.path.insert(0, str(TOKAMIND_REPO))
    if str(TOKAMIND_REPO / "scripts_mast") not in sys.path:
        sys.path.insert(0, str(TOKAMIND_REPO / "scripts_mast"))

    from mmt.checkpoints import load_best_weights
    from mmt.data import build_decoders
    from mmt.utils import sdpa_math_only_ctx, validate_config
    from mast_utils import (
        build_model_and_optional_warmstart,
        build_signals_by_role_from_task_definition,
        build_window_data,
        evaluate_benchmark_and_diagnostics,
        extract_signal_stats,
        init_run_context,
        load_experiment_config,
        load_task_definition,
        resolve_eval_embeddings,
    )
    from mast_utils.benchmark_imports import (
        get_task_metadata,
        get_train_test_val_shots,
        initialize_MAST_dataset,
    )
    from mast_utils.tokamark_split import apply_signal_stats_override, resolve_split_assets

    model_run_id = f"ft-{task}-ws-tokamind-base-v2-{tag}"
    cfg_mmt = load_experiment_config(task=task, phase="eval", model=model_run_id)
    validate_config(cfg=cfg_mmt)

    # Redirect ALL output paths strictly under out_dir so /models/tokamind is untouched.
    task_out_dir = (out_dir / task).resolve()
    task_out_dir.mkdir(parents=True, exist_ok=True)
    cfg_mmt.paths["run_dir"] = task_out_dir

    if num_workers_override is not None:
        cfg_mmt.loader["num_workers"] = int(num_workers_override)
    if batch_size_override is not None:
        cfg_mmt.loader["batch_size"] = int(batch_size_override)

    device, _ = init_run_context(cfg_mmt=cfg_mmt, phase="eval")
    cfg_data = cfg_mmt.data
    cfg_eval = cfg_mmt.eval
    amp_enabled = bool(cfg_eval.get("amp", {}).get("enable", True)) and (device.type == "cuda")

    cfg_task = load_task_definition(task_key=task)
    split_name = cfg_mmt.model_source["data_split"]
    split_assets = resolve_split_assets(split=split_name)

    dict_task_metadata = dict(get_task_metadata(config_task=cfg_task, verbose=False))
    apply_signal_stats_override(
        dict_task_metadata=dict_task_metadata,
        stats_metadata_file_path=split_assets["stats_metadata_file_path"],
    )

    _train_shots, test_shots, val_shots = get_train_test_val_shots(
        max_index=cfg_data["subset_of_shots"],
        data_splits_file_path=split_assets["data_splits_file_path"],
    )
    val_sorted = sorted(int(s) for s in val_shots)
    test_sorted = sorted(int(s) for s in test_shots)
    target_shots = {
        "val": val_sorted,
        "val_select": val_sorted[0::2],
        "val_report": val_sorted[1::2],
        "test": test_sorted,
    }[split]

    # Cross-check exact match with IGNITE's tasks.split_shots when available.
    if split == "val_report":
        assert len(target_shots) == 557, f"Expected 557 val_report shots, got {len(target_shots)}"

    local_flag = cfg_data.get("local", True)
    local_path = cfg_data.get("local_path", None)
    store_settings = {"base_local_zarr_path": local_path} if (local_flag and local_path) else None

    mast_eval = initialize_MAST_dataset(
        config_task=cfg_task,
        shots_list=target_shots,
        local_flag=local_flag,
        use_std_scaling=True,
        stats_metadata_file_path=split_assets["stats_metadata_file_path"],
        use_nan_filling=False,
        remove_outliers=True,
        outlier_metadata_file=split_assets["outlier_metadata_file"],
        store_manager_settings=store_settings,
        verbose=False,
    )

    signal_stats = extract_signal_stats(dict_metadata=dict_task_metadata)
    signals_by_role = build_signals_by_role_from_task_definition(
        cfg_task=cfg_task,
        dict_metadata=dict_task_metadata,
    )

    train_run_dir = Path(cfg_mmt.model_source["run_dir"])
    signal_specs, codecs = resolve_eval_embeddings(
        cfg_mmt=cfg_mmt,
        signals_by_role=signals_by_role,
        dict_task_metadata=dict_task_metadata,
        train_run_dir=train_run_dir,
    )

    window_data = build_window_data(
        cfg_mmt=cfg_mmt,
        mast_datasets={"test": mast_eval},
        dict_task_metadata=dict_task_metadata,
        cfg_task=cfg_task,
        signal_specs=signal_specs,
        codecs=codecs,
        phase="eval",
    )
    eval_loader = window_data["test"]["loader"]

    model = build_model_and_optional_warmstart(
        cfg_mmt=cfg_mmt, signal_specs=signal_specs, device=device, skip_warmstart=True
    )
    epoch_best, best_val, _metadata = load_best_weights(
        run_dir=str(train_run_dir), model=model, map_location=str(device)
    )
    model.eval()

    cfg_drop = cfg_eval.get("drop", {}) or {}
    drop_outputs = set(cfg_drop.get("outputs", []) or [])
    output_specs = [spec for spec in signal_specs.specs_for_role("output") if spec.name not in drop_outputs]
    id_to_name = {spec.signal_id: spec.name for spec in output_specs}
    _id_decoders = build_decoders(registry=signal_specs, codecs=codecs, role="output")
    output_decoders = {
        spec.name: _id_decoders[spec.signal_id] for spec in output_specs if spec.signal_id in _id_decoders
    }
    output_stats = {spec.name: signal_stats[spec.name] for spec in output_specs if spec.name in signal_stats}

    # Ensure per_task and per_shot are enabled; disable heavy traces/per_window CSVs.
    cfg_compute_metrics = {
        "per_task": True,
        "per_shot": True,
        "per_window": False,
        "per_timestamp": False,
    }
    cfg_traces = {"enable": False}

    t0 = time.perf_counter()
    with sdpa_math_only_ctx():
        result = evaluate_benchmark_and_diagnostics(
            model=model,
            dataloader=eval_loader,
            device=device,
            stats=output_stats,
            decoders=output_decoders,
            id_to_name=id_to_name,
            run_dir=task_out_dir,
            task_name=task,
            amp_enabled=amp_enabled,
            compute_metrics_cfg=cfg_compute_metrics,
            traces_cfg=cfg_traces,
        )
    elapsed_s = time.perf_counter() - t0

    metrics_dir = task_out_dir / "metrics" / task
    shots_csv = metrics_dir / "shots_metrics.csv"
    task_csv = metrics_dir / "task_metrics.csv"
    shots_df = pd.read_csv(shots_csv, usecols=["shot_id", "NRMSE_mean"])
    per_shot_mean = shots_df.groupby("shot_id")["NRMSE_mean"].mean().dropna()
    nrmse_from_shots = float(per_shot_mean.mean())

    task_df = pd.read_csv(task_csv)
    summary_row = task_df[task_df["feature_name"].astype(str).str.fullmatch(rf"(task_)?{task.replace('task_', '')}")]
    if summary_row.empty:
        summary_row = task_df.tail(1)
    nrmse_task_csv = float(summary_row["NRMSE_mean"].iloc[0])

    ckpt_file = _find_best_ckpt_file(train_run_dir)
    shots_sha256 = hashlib.sha256(",".join(str(s) for s in target_shots).encode()).hexdigest()

    record = {
        "task": task,
        "model_run_id": model_run_id,
        "split": split,
        "n_split_shots": len(target_shots),
        "n_scored_shots": int(per_shot_mean.size),
        "nrmse": nrmse_task_csv,
        "nrmse_from_shots_csv": nrmse_from_shots,
        "abs_diff_task_vs_shots": abs(nrmse_task_csv - nrmse_from_shots),
        "epoch_best": int(epoch_best) if epoch_best is not None else None,
        "best_val_full_during_ft": float(best_val) if best_val is not None else None,
        "selection_caveat": (
            "TokaMind FT-Base checkpoint epoch was selected on full TokaMark val during original "
            "fine-tuning (val_report is the odd-indexed half of val, 557 shots); this slightly favors TokaMind."
        ),
        "device": str(device),
        "elapsed_s": round(elapsed_s, 2),
        "shots_csv": str(shots_csv),
        "task_csv": str(task_csv),
        "shots_list_sha256": shots_sha256,
        "train_run_dir": str(train_run_dir),
        "ckpt_file": str(ckpt_file) if ckpt_file else None,
        "ckpt_sha256": _sha256_file(ckpt_file) if ckpt_file and ckpt_file.is_file() else None,
        "fusion_git_sha": _git_sha(FUSION_REPO),
        "tokamind_git_sha": _git_sha(TOKAMIND_REPO),
        "script_sha256": _sha256_file(Path(__file__).resolve()),
    }
    (task_out_dir / "score.json").write_text(json.dumps(record, indent=2) + "\n")
    logging.getLogger("mmt.Eval").info(
        "[val_report_wrapper] %s (%s): NRMSE=%.4f (shots=%d, %.1fs)",
        task, split, nrmse_task_csv, per_shot_mean.size, elapsed_s,
    )
    return record


def main() -> None:
    ap = argparse.ArgumentParser(description="Read-only TokaMind evaluator on TokaMark val_report (557 shots).")
    ap.add_argument("--tasks", default="all", help="Comma-separated tasks (e.g. task_1-1,task_1-2) or 'all'")
    ap.add_argument("--tag", default="repl", help="TokaMind replication run tag (default: repl)")
    ap.add_argument("--split", default="val_report", choices=("val_report", "val_select", "val", "test"))
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--num-workers", type=int, default=None, help="Override DataLoader num_workers")
    ap.add_argument("--batch-size", type=int, default=None, help="Override DataLoader batch_size")
    ap.add_argument("--skip-done", action="store_true", help="Skip tasks whose score.json already exists")
    ap.add_argument("--allow-sealed-test", action="store_true")
    args = ap.parse_args()

    task_list = list(ALL_TOKAMARK_TASKS) if args.tasks == "all" else [t.strip() for t in args.tasks.split(",") if t.strip()]
    results = []
    for task in task_list:
        score_path = args.out_dir / task / "score.json"
        if args.skip_done and score_path.is_file():
            results.append(json.loads(score_path.read_text()))
            continue
        rec = eval_single_task(
            task,
            tag=args.tag,
            split=args.split,
            out_dir=args.out_dir,
            num_workers_override=args.num_workers,
            batch_size_override=args.batch_size,
            allow_sealed_test=args.allow_sealed_test,
        )
        results.append(rec)
        print(
            f"[OK] {task}: nrmse={rec['nrmse']:.4f} (shots={rec['n_scored_shots']}, "
            f"diff={rec['abs_diff_task_vs_shots']:.2e}, {rec['elapsed_s']:.1f}s)",
            flush=True,
        )

    if len(results) == 14:
        macro = sum(r["nrmse"] for r in results) / 14.0
        summary = {
            "split": args.split,
            "macro_g1_g4": macro,
            "tasks": {r["task"]: r["nrmse"] for r in results},
            "fusion_git_sha": _git_sha(FUSION_REPO),
            "tokamind_git_sha": _git_sha(TOKAMIND_REPO),
        }
        (args.out_dir / "tokamind_val_report_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(f"\n=== TokaMind FT-Base ({args.split}) 14-task G1-G4 Macro: {macro:.4f} ===", flush=True)


if __name__ == "__main__":
    main()
