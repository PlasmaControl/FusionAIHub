#!/usr/bin/env python3
"""Merge multi-node TokaMark eval shard pickles into an exact official score.json."""
from __future__ import annotations

import argparse
import os
import pickle
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from tokamak_foundation_model.ignite.mast import paths
from tokamak_foundation_model.ignite.mast.v3 import benchmark_v3 as bv3
from tokamak_foundation_model.ignite.mast.v3 import dynamics_v3 as dv3
from tokamark.evaluator import WindowMetricsAccumulator, aggregate_windows_metrics, compute_metrics


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--shards", nargs="+", required=True, help="Paths to shard_K_of_M.pkl files")
    p.add_argument("--out_dir", required=True, help="Output directory for official score.json & TokaMark CSVs")
    args = p.parse_args()

    payloads = []
    for sp in args.shards:
        with open(sp, "rb") as f:
            payloads.append(pickle.load(f))

    task_name = payloads[0]["task"]
    split = payloads[0]["split"]
    num_shards = int(payloads[0]["num_shards"])
    seen_idx = sorted(int(pl["shard_idx"]) for pl in payloads)
    assert seen_idx == list(range(num_shards)), f"Incomplete shards: got {seen_idx}, expected 0..{num_shards-1}"
    for pl in payloads:
        assert pl["task"] == task_name and pl["split"] == split, "Mismatched task/split across shards!"

    dfs = [pl["df"] for pl in payloads if pl["df"] is not None and len(pl["df"]) > 0]
    total_windows = sum(int(pl["n_windows"]) for pl in payloads)
    total_gpus = sum(int(pl["world_size"]) for pl in payloads)
    full_df = pd.concat(dfs, ignore_index=True)

    # Verify zero duplicate (shot_id, window_idx, feature_name) rows across shards
    key_cols = [c for c in ("shot_id", "window_index", "window_idx", "feature_name") if c in full_df.columns]
    if len(key_cols) >= 3:
        n_dup = int(full_df.duplicated(subset=key_cols).sum())
        assert n_dup == 0, f"Found {n_dup} duplicate rows across shards!"

    merged_acc = WindowMetricsAccumulator(task=task_name)
    merged_acc._chunks = dfs
    out_path = paths.prepare_write_root(Path(args.out_dir))
    eval_out_dir = paths.prepare_write_root(out_path / f"eval_{split}")
    table = compute_metrics(
        task=task_name,
        output_dir=eval_out_dir,
        window_metrics_accumulator=merged_acc,
        save_shot_metrics=True,
        save_task_metrics=True,
    )
    task_nrmse = float(table.loc[task_name, "NRMSE_mean"])
    signals = table.drop(index=task_name)["NRMSE_mean"]
    assert np.isfinite(task_nrmse), f"Non-finite task_nrmse: {task_nrmse}"

    per_signal = pd.DataFrame({"feature_name": signals.index.astype(str), "NRMSE": signals.to_numpy()})
    _, shots_table, _ = aggregate_windows_metrics(full_df)
    per_shot = pd.DataFrame({"shot_id": shots_table.index.to_numpy(), "NRMSE": shots_table["NRMSE"].to_numpy()})
    shot_mean = float(per_shot["NRMSE"].mean())
    assert abs(shot_mean - task_nrmse) <= 1e-9 * max(1.0, abs(task_nrmse)), (
        f"shot_mean {shot_mean} != task_nrmse {task_nrmse}"
    )
    per_shot_vals = per_shot["NRMSE"].dropna().to_numpy(dtype=np.float64)
    ci_lo, ci_hi = bv3.headroom_table.bootstrap_ci(per_shot_vals)

    pl0 = payloads[0]
    record = {
        "task": task_name,
        "split": split,
        "mode": pl0["mode"],
        "ckpt_path": pl0["ckpt_path"],
        "pretrained_ckpt": pl0["pretrained_ckpt"],
        "step": int(pl0["step"]),
        "val_select_nrmse": float(pl0["val_select_nrmse"]),
        "nrmse": float(task_nrmse),
        "ci_lo": float(ci_lo),
        "ci_hi": float(ci_hi),
        "n_shots": int(len(per_shot)),
        "n_windows": int(total_windows),
        "eval_world_size": int(total_gpus),
        "eval_num_shards": int(num_shards),
        "per_signal": [
            {"feature_name": str(r.feature_name), "nrmse": float(r.NRMSE)}
            for r in per_signal.itertuples(index=False)
        ],
    }
    dv3.save_json_atomic(record, out_path / "score.json", indent=2)
    print(
        f"[merge_eval_shards] {task_name} ({split}, {total_gpus}GPU / {num_shards} shards): "
        f"NRMSE={record['nrmse']:.4f} [{record['ci_lo']:.4f}, {record['ci_hi']:.4f}] "
        f"(shots={record['n_shots']}, windows={record['n_windows']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
