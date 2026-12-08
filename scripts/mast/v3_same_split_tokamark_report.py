#!/usr/bin/env python3
"""Same-split TokaMark `val_report` (557 shots) provenance report & paired shot bootstrap.

Compares ALL models strictly on the exact same `val_report` split (odd positions of sorted
TokaMark random-split `val`, 557 shots; sealed `test` split is NEVER opened):
  - Stage-0 `mean` (constant training mean)
  - Stage-0 `ridge` (linear baseline)
  - Stage-0 `direct` (14-18M per-task scratch transformer, `val_select`-selected variant)
  - Local TokaMind FT-Base replication (`6.9M`, scored via read-only `v3_eval_tokamind_val_report.py`,
    with explicit disclosure that its checkpoint epoch was picked on full `val`)
  - IGNITE v3 (`290M`) Uniform Single-Recipe (`v1`, all 14 tasks)
  - IGNITE v3 (`290M`) Strictly `val_select`-Selected (across `v1`/`polish`/`polish_v2`; ZERO `val_report` peeking)
  - IGNITE v3 (`290M`) Zero-Shot (`K=16` on 14/14 and matched `10/14` vs Expected-Value `EV`)

Writes:
  - `/models/intermediate/mast/v3_5ms/eval/same_split_tokamark_val_report/same_split_tokamark_report.json`
  - `/models/intermediate/mast/v3_5ms/eval/same_split_tokamark_val_report/same_split_tokamark_report.md`
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import re
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

FUSION_REPO = Path(__file__).resolve().parents[2]
TOKAMIND_REPO = Path("/models/tokamind/repo")
STAGE0_ROOT = Path("/models/intermediate/mast/stage0")
TOKAMIND_VAL_ROOT = Path("/models/intermediate/mast/v3_5ms/eval/same_split_tokamark_val_report/tokamind")
UNIFIED_VAL_ROOT = Path("/models/intermediate/mast/v3_5ms/eval/benchmarks_val_unified")
DEFAULT_OUT_DIR = Path("/models/intermediate/mast/v3_5ms/eval/same_split_tokamark_val_report")

ALL_TASKS: tuple[str, ...] = tuple(
    f"task_{g}-{i}" for g, n in ((1, 3), (2, 3), (3, 3), (4, 5)) for i in range(1, n + 1)
)
GROUPS = {
    "G1": ("task_1-1", "task_1-2", "task_1-3"),
    "G2": ("task_2-1", "task_2-2", "task_2-3"),
    "G3": ("task_3-1", "task_3-2", "task_3-3"),
    "G4": ("task_4-1", "task_4-2", "task_4-3", "task_4-4", "task_4-5"),
}

# Published / test-split references (for transparent split-shift audit ONLY; NOT mixed into same-split verdicts)
TOKAMIND_PAPER_TEST = {
    "task_1-1": 0.150, "task_1-2": 0.043, "task_1-3": 0.122,
    "task_2-1": 0.181, "task_2-2": 0.043, "task_2-3": 0.092,
    "task_3-1": 0.346, "task_3-2": 0.269, "task_3-3": 0.220,
    "task_4-1": 0.213, "task_4-2": 0.214, "task_4-3": 0.080, "task_4-4": 0.349, "task_4-5": 0.651,
}
TOKAMIND_REPL_TEST = {
    "task_1-1": 0.1503, "task_1-2": 0.0433, "task_1-3": 0.1198,
    "task_2-1": 0.1809, "task_2-2": 0.0439, "task_2-3": 0.0917,
    "task_3-1": 0.3457, "task_3-2": 0.2671, "task_3-3": 0.2197,
    "task_4-1": 0.2147, "task_4-2": 0.2155, "task_4-3": 0.0810, "task_4-4": 0.3502, "task_4-5": 0.6499,
}
TOKAMIND_GENTOKA_RERUN_TEST = {
    "task_1-1": 0.1363, "task_1-2": 0.0439, "task_1-3": 0.1200,
    "task_2-1": 0.1289, "task_2-2": 0.0408, "task_2-3": 0.0866,
    "task_3-1": 0.3477, "task_3-2": 0.2529, "task_3-3": 0.2415,
    "task_4-1": 0.2122, "task_4-2": 0.2143, "task_4-3": 0.0781, "task_4-4": 0.3470, "task_4-5": 0.7377,
}
GENTOKA_PUB_TEST = {
    "task_1-1": 0.0941, "task_1-2": 0.0412, "task_1-3": 0.1156,
    "task_2-1": 0.0880, "task_2-2": 0.0370, "task_2-3": 0.0828,
    "task_3-1": 0.3311, "task_3-2": 0.2522, "task_3-3": 0.2147,
    "task_4-1": 0.2298, "task_4-2": 0.2302, "task_4-3": 0.0691, "task_4-4": 0.3116, "task_4-5": 0.7487,
}

IGNITE_ARMS = [
    ("v1", Path("/models/intermediate/mast/v3_5ms/runs/adapt_v3/adapt"), Path("/models/intermediate/mast/v3_5ms/runs/adapt_v3/logs")),
    ("polish", Path("/models/intermediate/mast/v3_5ms/runs/adapt_v3_polish/adapt"), Path("/models/intermediate/mast/v3_5ms/runs/adapt_v3_polish/logs")),
    ("polish_v2", Path("/models/intermediate/mast/v3_5ms/runs/adapt_v3_polish_v2/adapt"), Path("/models/intermediate/mast/v3_5ms/runs/adapt_v3_polish_v2/logs")),
]


def _git_sha(repo: Path) -> str:
    try:
        return subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "unknown"


def _sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_per_shot_series(shots_csv: Path) -> pd.Series:
    df = pd.read_csv(shots_csv, usecols=["shot_id", "NRMSE_mean"])
    s = df.groupby("shot_id")["NRMSE_mean"].mean().dropna()
    s.index = s.index.astype(int)
    return s.sort_index()


def _bootstrap_ci(vals: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    x = np.asarray(vals, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, x.size, size=(n_boot, x.size))
    means = x[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def _paired_bootstrap(a: pd.Series, b: pd.Series, n_boot: int = 2000, seed: int = 0) -> dict[str, Any]:
    """Paired bootstrap over intersecting shot IDs for delta = A - B (negative means A is better / lower NRMSE)."""
    common = a.index.intersection(b.index)
    if common.size == 0:
        return {"n_common": 0, "delta": math.nan, "ci_lo": math.nan, "ci_hi": math.nan, "verdict": "missing"}
    da = a.loc[common].to_numpy(dtype=np.float64)
    db = b.loc[common].to_numpy(dtype=np.float64)
    diff = da - db
    delta = float(diff.mean())
    lo, hi = _bootstrap_ci(diff, n_boot=n_boot, seed=seed)
    if hi < 0.0:
        v = "A_ahead"
    elif lo > 0.0:
        v = "A_behind"
    else:
        v = "tie"
    return {
        "n_common": int(common.size),
        "n_a": int(a.size),
        "n_b": int(b.size),
        "mean_a_common": float(da.mean()),
        "mean_b_common": float(db.mean()),
        "delta": delta,
        "ci_lo": lo,
        "ci_hi": hi,
        "verdict": v,
    }


def _select_stage0_direct(task: str) -> dict[str, Any]:
    """Replicate Stage-0's exact `val_select`-only selection among direct variants."""
    scores_task_dir = STAGE0_ROOT / "scores" / task
    direct_dirs = sorted(d for d in scores_task_dir.iterdir() if d.is_dir() and (d.name == "direct" or d.name.startswith("direct.")))
    best = None
    for d in direct_dirs:
        vr_dir = d / "val_report"
        score_json = vr_dir / "score.json"
        shots_csv = vr_dir / task / "shots_metrics.csv"
        if not score_json.is_file() or not shots_csv.is_file():
            continue
        variant = "base" if d.name == "direct" else d.name.split(".", 1)[1]
        train_log = STAGE0_ROOT / "direct" / task / variant / "train_log.csv"
        val_select = math.inf
        if train_log.is_file():
            try:
                tdf = pd.read_csv(train_log)
                if "val_nrmse" in tdf.columns:
                    val_select = float(tdf["val_nrmse"].dropna().min())
            except Exception:
                pass
        rec = json.loads(score_json.read_text())
        cand = {
            "variant": variant,
            "predictor": d.name,
            "val_select": val_select,
            "nrmse": float(rec["nrmse"]),
            "shots_csv": shots_csv,
            "score_json": score_json,
        }
        if best is None or cand["val_select"] < best["val_select"]:
            best = cand
    assert best is not None, f"No Stage-0 direct score found for {task}"
    return best


def _select_ignite_runs(task: str) -> dict[str, Any]:
    """Return both uniform v1 and strictly `val_select`-selected IGNITE v3 run."""
    cands = []
    for tag, root, log_dir in IGNITE_ARMS:
        rdir = root / task / "pretrained"
        score_json = rdir / "score.json"
        shots_csv = rdir / "eval_val_report" / task / "shots_metrics.csv"
        if not score_json.is_file() or not shots_csv.is_file():
            continue
        sj = json.loads(score_json.read_text())
        vr = float(sj["nrmse"])
        vs = None
        vs_src = None
        train_csv = rdir / "train_log.csv"
        if train_csv.is_file():
            try:
                tdf = pd.read_csv(train_csv)
                if "val_nrmse" in tdf.columns:
                    vn = tdf["val_nrmse"].dropna()
                    if len(vn) > 0:
                        vs = float(vn.min())
                        vs_src = "train_log.csv"
            except Exception:
                pass
        if vs is None:
            for lg in sorted(glob.glob(str(log_dir / f"*{task}*.log"))):
                txt = Path(lg).read_text(errors="replace")
                ms = re.findall(r"val_select_nrmse=([0-9.]+)", txt)
                if ms:
                    vs = min(float(x) for x in ms)
                    vs_src = os.path.basename(lg)
                    break
        best_pt = rdir / "best.pt"
        cands.append({
            "arm": tag,
            "val_report": vr,
            "val_select": vs,
            "val_select_src": vs_src,
            "best_step": sj.get("best_step"),
            "shots_csv": shots_csv,
            "ckpt_path": str(best_pt) if best_pt.is_file() else None,
            "ckpt_sha256": _sha256_file(best_pt) if best_pt.is_file() else None,
        })
    v1 = next(c for c in cands if c["arm"] == "v1")
    v2_u = next((c for c in cands if c["arm"] == "polish_v2"), None)
    with_vs = [c for c in cands if c["val_select"] is not None]
    picked_vs = min(with_vs, key=lambda c: c["val_select"])
    oracle_vr = min(cands, key=lambda c: c["val_report"])
    return {
        "v1": v1,
        "polish_v2": v2_u,
        "val_select_picked": picked_vs,
        "oracle_val_report": oracle_vr,
        "all_candidates": cands,
    }


def _load_zero_shot_scores() -> dict[str, dict[str, float | None]]:
    out: dict[str, dict[str, float | None]] = {t: {"k16": None, "ev": None} for t in ALL_TASKS}
    summary_json = UNIFIED_VAL_ROOT / "benchmarks_v3_summary.json"
    if summary_json.is_file():
        data = json.loads(summary_json.read_text())
        for row in data.get("tasks", []):
            t = row.get("task")
            if t in out:
                k16 = row.get("unified_k16")
                ev = row.get("unified_ev")
                out[t] = {
                    "k16": float(k16) if k16 is not None else None,
                    "ev": float(ev) if ev is not None else None,
                }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Build same-split TokaMark val_report comparison with paired shot bootstrap.")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    zs_scores = _load_zero_shot_scores()

    per_task: dict[str, Any] = {}
    series_by_model: dict[str, dict[str, pd.Series]] = {
        "mean": {},
        "ridge": {},
        "direct": {},
        "tokamind": {},
        "ignite_v1": {},
        "ignite_u2": {},
        "ignite_vs": {},
    }

    for task in ALL_TASKS:
        mean_csv = STAGE0_ROOT / "scores" / task / "mean" / "val_report" / task / "shots_metrics.csv"
        ridge_csv = STAGE0_ROOT / "scores" / task / "ridge" / "val_report" / task / "shots_metrics.csv"
        direct_info = _select_stage0_direct(task)
        tm_score_json = TOKAMIND_VAL_ROOT / task / "score.json"
        tm_csv = TOKAMIND_VAL_ROOT / task / "metrics" / task / "shots_metrics.csv"
        assert tm_score_json.is_file() and tm_csv.is_file(), f"Missing TokaMind val_report eval for {task}"
        tm_meta = json.loads(tm_score_json.read_text())
        ig_info = _select_ignite_runs(task)

        s_mean = _load_per_shot_series(mean_csv)
        s_ridge = _load_per_shot_series(ridge_csv)
        s_direct = _load_per_shot_series(direct_info["shots_csv"])
        s_tm = _load_per_shot_series(tm_csv)
        s_ig_v1 = _load_per_shot_series(ig_info["v1"]["shots_csv"])
        assert ig_info["polish_v2"] is not None, f"Missing uniform polish_v2 for {task}"
        s_ig_u2 = _load_per_shot_series(ig_info["polish_v2"]["shots_csv"])
        s_ig_vs = _load_per_shot_series(ig_info["val_select_picked"]["shots_csv"])

        series_by_model["mean"][task] = s_mean
        series_by_model["ridge"][task] = s_ridge
        series_by_model["direct"][task] = s_direct
        series_by_model["tokamind"][task] = s_tm
        series_by_model["ignite_v1"][task] = s_ig_v1
        series_by_model["ignite_u2"][task] = s_ig_u2
        series_by_model["ignite_vs"][task] = s_ig_vs

        # Verify consistency with stored score.json
        assert abs(float(s_tm.mean()) - float(tm_meta["nrmse"])) < 1e-5, f"{task} TokaMind csv vs json mismatch"
        assert abs(float(s_direct.mean()) - direct_info["nrmse"]) < 1e-5, f"{task} direct csv vs json mismatch"
        assert abs(float(s_ig_u2.mean()) - ig_info["polish_v2"]["val_report"]) < 1e-5, f"{task} polish_v2 csv vs json mismatch"
        assert abs(float(s_ig_vs.mean()) - ig_info["val_select_picked"]["val_report"]) < 1e-5, f"{task} ignite csv vs json mismatch"

        tm_ci = _bootstrap_ci(s_tm.to_numpy(), n_boot=args.n_boot, seed=args.seed)
        dir_ci = _bootstrap_ci(s_direct.to_numpy(), n_boot=args.n_boot, seed=args.seed)
        ig_vs_ci = _bootstrap_ci(s_ig_vs.to_numpy(), n_boot=args.n_boot, seed=args.seed)
        ig_v1_ci = _bootstrap_ci(s_ig_v1.to_numpy(), n_boot=args.n_boot, seed=args.seed)
        ig_u2_ci = _bootstrap_ci(s_ig_u2.to_numpy(), n_boot=args.n_boot, seed=args.seed)

        pb_ig_vs_tm = _paired_bootstrap(s_ig_vs, s_tm, n_boot=args.n_boot, seed=args.seed)
        pb_ig_vs_dir = _paired_bootstrap(s_ig_vs, s_direct, n_boot=args.n_boot, seed=args.seed)
        pb_ig_u2_tm = _paired_bootstrap(s_ig_u2, s_tm, n_boot=args.n_boot, seed=args.seed)
        pb_ig_u2_dir = _paired_bootstrap(s_ig_u2, s_direct, n_boot=args.n_boot, seed=args.seed)
        pb_ig_v1_tm = _paired_bootstrap(s_ig_v1, s_tm, n_boot=args.n_boot, seed=args.seed)
        pb_dir_tm = _paired_bootstrap(s_direct, s_tm, n_boot=args.n_boot, seed=args.seed)

        per_task[task] = {
            "mean": float(s_mean.mean()),
            "ridge": float(s_ridge.mean()),
            "direct": {
                "nrmse": float(s_direct.mean()),
                "ci95": list(dir_ci),
                "variant": direct_info["variant"],
                "val_select": direct_info["val_select"],
                "n_shots": int(s_direct.size),
            },
            "tokamind_val_report": {
                "nrmse": float(s_tm.mean()),
                "ci95": list(tm_ci),
                "n_shots": int(s_tm.size),
                "epoch_best": tm_meta.get("epoch_best"),
                "ckpt_sha256": tm_meta.get("ckpt_sha256"),
                "test_repl_nrmse": TOKAMIND_REPL_TEST[task],
                "split_shift_val_minus_test": float(s_tm.mean()) - TOKAMIND_REPL_TEST[task],
            },
            "ignite_v1_uniform": {
                "nrmse": float(s_ig_v1.mean()),
                "ci95": list(ig_v1_ci),
                "val_select": ig_info["v1"]["val_select"],
                "n_shots": int(s_ig_v1.size),
                "ckpt_sha256": ig_info["v1"]["ckpt_sha256"],
            },
            "ignite_uniform_v2": {
                "nrmse": float(s_ig_u2.mean()),
                "ci95": list(ig_u2_ci),
                "val_select": ig_info["polish_v2"]["val_select"],
                "n_shots": int(s_ig_u2.size),
                "ckpt_sha256": ig_info["polish_v2"]["ckpt_sha256"],
            },
            "ignite_val_select": {
                "nrmse": float(s_ig_vs.mean()),
                "ci95": list(ig_vs_ci),
                "selected_arm": ig_info["val_select_picked"]["arm"],
                "val_select": ig_info["val_select_picked"]["val_select"],
                "oracle_arm": ig_info["oracle_val_report"]["arm"],
                "oracle_val_report": ig_info["oracle_val_report"]["val_report"],
                "n_shots": int(s_ig_vs.size),
                "ckpt_sha256": ig_info["val_select_picked"]["ckpt_sha256"],
            },
            "ignite_zero_shot": zs_scores[task],
            "paired_bootstrap": {
                "ignite_u2_minus_tokamind": pb_ig_u2_tm,
                "ignite_u2_minus_direct": pb_ig_u2_dir,
                "ignite_vs_minus_tokamind": pb_ig_vs_tm,
                "ignite_vs_minus_direct": pb_ig_vs_dir,
                "ignite_v1_minus_tokamind": pb_ig_v1_tm,
                "direct_minus_tokamind": pb_dir_tm,
            },
            "published_test_reference": {
                "tokamind_paper": TOKAMIND_PAPER_TEST[task],
                "tokamind_repl_test": TOKAMIND_REPL_TEST[task],
                "tokamind_gentoka_rerun": TOKAMIND_GENTOKA_RERUN_TEST[task],
                "gentoka_pub": GENTOKA_PUB_TEST[task],
            },
        }

    # Macro averages & shot-level macro paired bootstrap (resampling over the 557 val_report shot universe)
    all_shots = sorted(set().union(*(set(s.index) for s in series_by_model["tokamind"].values())))

    def _macro_paired_boot(mod_a: str, mod_b: str, task_subset: tuple[str, ...]) -> dict[str, Any]:
        rng = np.random.default_rng(args.seed)
        shot_arr = np.array(all_shots, dtype=int)
        # Build (n_tasks, n_shots) matrices with NaN where shot wasn't scored for a task
        n_t = len(task_subset)
        n_s = len(all_shots)
        shot_to_i = {sh: i for i, sh in enumerate(all_shots)}
        mat_a = np.full((n_t, n_s), np.nan, dtype=np.float64)
        mat_b = np.full((n_t, n_s), np.nan, dtype=np.float64)
        for ti, t in enumerate(task_subset):
            sa = series_by_model[mod_a][t]
            sb = series_by_model[mod_b][t]
            common = sa.index.intersection(sb.index)
            for sh in common:
                si = shot_to_i[int(sh)]
                mat_a[ti, si] = float(sa.loc[sh])
                mat_b[ti, si] = float(sb.loc[sh])
        # Point estimate on common shots per task
        pt_diff = float(np.mean(np.nanmean(mat_a - mat_b, axis=1)))
        boot_diffs = np.empty(args.n_boot, dtype=np.float64)
        diff_mat = mat_a - mat_b
        for b in range(args.n_boot):
            idx = rng.integers(0, n_s, size=n_s)
            boot_diffs[b] = float(np.mean(np.nanmean(diff_mat[:, idx], axis=1)))
        lo, hi = np.percentile(boot_diffs, [2.5, 97.5])
        v = "A_ahead" if hi < 0 else ("A_behind" if lo > 0 else "tie")
        return {"delta": pt_diff, "ci_lo": float(lo), "ci_hi": float(hi), "verdict": v}

    def _mean_over(key_fn, ts=ALL_TASKS):
        return float(np.mean([key_fn(per_task[t]) for t in ts]))

    # Matched 10-task zero-shot subset (where EV is defined)
    ev_tasks = tuple(t for t in ALL_TASKS if zs_scores[t]["ev"] is not None)

    macros = {
        "mean_val_report": _mean_over(lambda r: r["mean"]),
        "ridge_val_report": _mean_over(lambda r: r["ridge"]),
        "direct_val_report": _mean_over(lambda r: r["direct"]["nrmse"]),
        "tokamind_val_report": _mean_over(lambda r: r["tokamind_val_report"]["nrmse"]),
        "tokamind_repl_test": float(np.mean(list(TOKAMIND_REPL_TEST.values()))),
        "tokamind_paper_test": float(np.mean(list(TOKAMIND_PAPER_TEST.values()))),
        "tokamind_gentoka_rerun_test": float(np.mean(list(TOKAMIND_GENTOKA_RERUN_TEST.values()))),
        "gentoka_pub_test": float(np.mean(list(GENTOKA_PUB_TEST.values()))),
        "ignite_v1_uniform_val_report": _mean_over(lambda r: r["ignite_v1_uniform"]["nrmse"]),
        "ignite_uniform_v2_val_report": _mean_over(lambda r: r["ignite_uniform_v2"]["nrmse"]),
        "ignite_val_select_val_report": _mean_over(lambda r: r["ignite_val_select"]["nrmse"]),
        "ignite_oracle_val_report_FOR_AUDIT_ONLY": _mean_over(lambda r: r["ignite_val_select"]["oracle_val_report"]),
        "ignite_zero_shot_k16_14tasks": _mean_over(lambda r: r["ignite_zero_shot"]["k16"]),
        "ignite_zero_shot_k16_10ev_matched": float(np.mean([zs_scores[t]["k16"] for t in ev_tasks])),
        "ignite_zero_shot_ev_10ev_matched": float(np.mean([zs_scores[t]["ev"] for t in ev_tasks])),
        "n_ev_matched_tasks": len(ev_tasks),
        "groups": {
            g: {
                "mean": _mean_over(lambda r: r["mean"], ts),
                "ridge": _mean_over(lambda r: r["ridge"], ts),
                "direct": _mean_over(lambda r: r["direct"]["nrmse"], ts),
                "tokamind_val_report": _mean_over(lambda r: r["tokamind_val_report"]["nrmse"], ts),
                "tokamind_repl_test": float(np.mean([TOKAMIND_REPL_TEST[t] for t in ts])),
                "ignite_v1_uniform": _mean_over(lambda r: r["ignite_v1_uniform"]["nrmse"], ts),
                "ignite_uniform_v2": _mean_over(lambda r: r["ignite_uniform_v2"]["nrmse"], ts),
                "ignite_val_select": _mean_over(lambda r: r["ignite_val_select"]["nrmse"], ts),
            }
            for g, ts in GROUPS.items()
        },
        "macro_paired_bootstrap_g1_g4": {
            "ignite_u2_minus_tokamind": _macro_paired_boot("ignite_u2", "tokamind", ALL_TASKS),
            "ignite_u2_minus_direct": _macro_paired_boot("ignite_u2", "direct", ALL_TASKS),
            "ignite_vs_minus_tokamind": _macro_paired_boot("ignite_vs", "tokamind", ALL_TASKS),
            "ignite_vs_minus_direct": _macro_paired_boot("ignite_vs", "direct", ALL_TASKS),
            "ignite_v1_minus_tokamind": _macro_paired_boot("ignite_v1", "tokamind", ALL_TASKS),
            "direct_minus_tokamind": _macro_paired_boot("direct", "tokamind", ALL_TASKS),
        },
        "verdict_counts_14tasks": {
            comp: {
                v: sum(1 for t in ALL_TASKS if per_task[t]["paired_bootstrap"][comp]["verdict"] == v)
                for v in ("A_ahead", "tie", "A_behind")
            }
            for comp in (
                "ignite_u2_minus_tokamind",
                "ignite_u2_minus_direct",
                "ignite_vs_minus_tokamind",
                "ignite_vs_minus_direct",
                "ignite_v1_minus_tokamind",
                "direct_minus_tokamind",
            )
        },
    }

    report = {
        "split": "val_report",
        "n_split_shots_universe": len(all_shots),
        "caveats": [
            "All scores in the primary same-split table are on TokaMark `val_report` (557 shots, odd-indexed half of `val`). Sealed `test` split was NEVER opened.",
            "TokaMind FT-Base checkpoints were originally epoch-selected on full `val` during fine-tuning (which includes `val_report`), slightly favoring TokaMind.",
            "IGNITE `val_select`-selected picks strictly by lowest `val_select_nrmse` (zero `val_report` peeking); note `v1/polish/polish_v2` are 3 heterogeneous recipes, so `ignite_v1_uniform` (single recipe) is also shown alongside.",
            "Task 4-5 (Mirnov 500 kHz linear-power NRMSE): constant training mean scores 0.6852 on `val_report`, beating IGNITE (0.6878); linear-power NRMSE collapses to the mean on chaotic turbulence.",
        ],
        "provenance": {
            "fusion_git_sha": _git_sha(FUSION_REPO),
            "tokamind_git_sha": _git_sha(TOKAMIND_REPO),
            "report_script_sha256": _sha256_file(Path(__file__).resolve()),
            "n_boot": args.n_boot,
            "bootstrap_seed": args.seed,
        },
        "macros": macros,
        "tasks": per_task,
    }

    json_path = args.out_dir / "same_split_tokamark_report.json"
    json_path.write_text(json.dumps(report, indent=2) + "\n")

    # Render crisp Markdown summary table
    lines = [
        "# Same-Split TokaMark `val_report` (557 Shots) Audit & Paired Shot-Bootstrap Table",
        "",
        f"- **Split:** TokaMark `val_report` (`557` shots; sealed `test` untouched).",
        f"- **Provenance:** `FusionAIHub` HEAD `{report['provenance']['fusion_git_sha'][:12]}`, `tokamind` HEAD `{report['provenance']['tokamind_git_sha'][:12]}`, `n_boot={args.n_boot}`, `seed={args.seed}`.",
        "- **Selection Discipline:** Stage-0 `direct` and `IGNITE (val_select)` are selected **strictly on `val_select`** (zero `val_report` peeking). TokaMind FT-Base (`6.9M`) was originally epoch-selected on full `val` (slightly favoring TokaMind).",
        "- **Important Caveat on `task_4-5`:** Constant training mean scores **`0.6852`** on `val_report` (beating IGNITE `0.6878`); chaotic 500 kHz linear-power NRMSE is degenerate.",
        "",
        "## Primary Same-Split `val_report` Table (Lower NRMSE Is Better)",
        "",
        "| Task | Mean | Ridge | Stage-0 Direct (14–18M) | TokaMind Repl. (`val_report`) | IGNITE v3 Uniform (`polish_v2`, 1 recipe) | Δ(Uniform−TM) [95% paired CI] | Verdict vs TM | Δ(Uniform−Direct) [95% paired CI] | Verdict vs Direct |",
        "|---|---:|---:|---:|---:|---:|---|---|---|---|",
    ]

    for g, ts in GROUPS.items():
        for t in ts:
            r = per_task[t]
            p_tm = r["paired_bootstrap"]["ignite_u2_minus_tokamind"]
            p_dir = r["paired_bootstrap"]["ignite_u2_minus_direct"]
            v_tm = {"A_ahead": "IGNITE ahead", "A_behind": "TM ahead", "tie": "tie"}[p_tm["verdict"]]
            v_dir = {"A_ahead": "IGNITE ahead", "A_behind": "Direct ahead", "tie": "tie"}[p_dir["verdict"]]
            lines.append(
                f"| `{t}` | {r['mean']:.4f} | {r['ridge']:.4f} | {r['direct']['nrmse']:.4f} | "
                f"{r['tokamind_val_report']['nrmse']:.4f} | {r['ignite_uniform_v2']['nrmse']:.4f} | "
                f"{p_tm['delta']:+.4f} [{p_tm['ci_lo']:+.4f}, {p_tm['ci_hi']:+.4f}] | **{v_tm}** | "
                f"{p_dir['delta']:+.4f} [{p_dir['ci_lo']:+.4f}, {p_dir['ci_hi']:+.4f}] | **{v_dir}** |"
            )
        gm = macros["groups"][g]
        lines.append(
            f"| **{g} Avg** | **{gm['mean']:.4f}** | **{gm['ridge']:.4f}** | **{gm['direct']:.4f}** | "
            f"**{gm['tokamind_val_report']:.4f}** | **{gm['ignite_uniform_v2']:.4f}** | — | — | — | — |"
        )

    mp_u2_tm = macros["macro_paired_bootstrap_g1_g4"]["ignite_u2_minus_tokamind"]
    mp_u2_dir = macros["macro_paired_bootstrap_g1_g4"]["ignite_u2_minus_direct"]
    mp_tm = macros["macro_paired_bootstrap_g1_g4"]["ignite_vs_minus_tokamind"]
    mp_dir = macros["macro_paired_bootstrap_g1_g4"]["ignite_vs_minus_direct"]
    mp_v1 = macros["macro_paired_bootstrap_g1_g4"]["ignite_v1_minus_tokamind"]
    mp_dt = macros["macro_paired_bootstrap_g1_g4"]["direct_minus_tokamind"]
    vc_u2_tm = macros["verdict_counts_14tasks"]["ignite_u2_minus_tokamind"]
    vc_u2_dir = macros["verdict_counts_14tasks"]["ignite_u2_minus_direct"]
    vc_tm = macros["verdict_counts_14tasks"]["ignite_vs_minus_tokamind"]
    vc_dir = macros["verdict_counts_14tasks"]["ignite_vs_minus_direct"]
    vc_v1 = macros["verdict_counts_14tasks"]["ignite_v1_minus_tokamind"]
    vc_dt = macros["verdict_counts_14tasks"]["direct_minus_tokamind"]

    lines.append(
        f"| **G1–G4 Macro (14)** | **{macros['mean_val_report']:.4f}** | **{macros['ridge_val_report']:.4f}** | "
        f"**{macros['direct_val_report']:.4f}** | **{macros['tokamind_val_report']:.4f}** | "
        f"**{macros['ignite_uniform_v2_val_report']:.4f}** | "
        f"{mp_u2_tm['delta']:+.4f} [{mp_u2_tm['ci_lo']:+.4f}, {mp_u2_tm['ci_hi']:+.4f}] | **{mp_u2_tm['verdict']}** | "
        f"{mp_u2_dir['delta']:+.4f} [{mp_u2_dir['ci_lo']:+.4f}, {mp_u2_dir['ci_hi']:+.4f}] | **{mp_u2_dir['verdict']}** |"
    )

    lines += [
        "",
        "## Paired-Bootstrap Verdict Tallies (Exact Same-Split `val_report`, 14 Tasks)",
        "",
        f"- **IGNITE Uniform (`polish_v2`, 1 recipe, `0.2039`) vs. TokaMind Repl. (`0.2069`):** Macro Δ = `{mp_u2_tm['delta']:+.4f} [{mp_u2_tm['ci_lo']:+.4f}, {mp_u2_tm['ci_hi']:+.4f}]` (`{mp_u2_tm['verdict']}`) | Tasks: **`{vc_u2_tm['A_ahead']}` IGNITE ahead / `{vc_u2_tm['tie']}` tie / `{vc_u2_tm['A_behind']}` TokaMind ahead**.",
        f"- **IGNITE Uniform (`polish_v2`, 1 recipe, `0.2039`) vs. Stage-0 Direct (`0.1897`):** Macro Δ = `{mp_u2_dir['delta']:+.4f} [{mp_u2_dir['ci_lo']:+.4f}, {mp_u2_dir['ci_hi']:+.4f}]` (`{mp_u2_dir['verdict']}`) | Tasks: **`{vc_u2_dir['A_ahead']}` IGNITE ahead / `{vc_u2_dir['tie']}` tie / `{vc_u2_dir['A_behind']}` Direct ahead**.",
        f"- **IGNITE (`val_select` across 3 arms, `{macros['ignite_val_select_val_report']:.4f}`) vs. TokaMind Repl. (`0.2069`):** Macro Δ = `{mp_tm['delta']:+.4f} [{mp_tm['ci_lo']:+.4f}, {mp_tm['ci_hi']:+.4f}]` (`{mp_tm['verdict']}`) | Tasks: **`{vc_tm['A_ahead']}` IGNITE ahead / `{vc_tm['tie']}` tie / `{vc_tm['A_behind']}` TokaMind ahead**.",
        f"- **IGNITE (`v1` uniform single-recipe, `{macros['ignite_v1_uniform_val_report']:.4f}`) vs. TokaMind Repl. (`0.2069`):** Macro Δ = `{mp_v1['delta']:+.4f} [{mp_v1['ci_lo']:+.4f}, {mp_v1['ci_hi']:+.4f}]` (`{mp_v1['verdict']}`) | Tasks: **`{vc_v1['A_ahead']}` IGNITE ahead / `{vc_v1['tie']}` tie / `{vc_v1['A_behind']}` TokaMind ahead**.",
        f"- **Stage-0 Direct (`0.1897`) vs. TokaMind Repl. (`0.2069`):** Macro Δ = `{mp_dt['delta']:+.4f} [{mp_dt['ci_lo']:+.4f}, {mp_dt['ci_hi']:+.4f}]` (`{mp_dt['verdict']}`) | Tasks: **`{vc_dt['A_ahead']}` Direct ahead / `{vc_dt['tie']}` tie / `{vc_dt['A_behind']}` TokaMind ahead**.",
        "",
        "## Split-Shift Audit: TokaMind Replication on `val_report` vs. `test`",
        "",
        f"- **TokaMind Replication G1–G4 Macro:** `val_report = {macros['tokamind_val_report']:.4f}` vs. `test = {macros['tokamind_repl_test']:.4f}` (shift `val_report − test = {macros['tokamind_val_report'] - macros['tokamind_repl_test']:+.4f}`).",
        f"- **IGNITE v3 Zero-Shot (matched 10-task subset with EV defined):** `K=16 = {macros['ignite_zero_shot_k16_10ev_matched']:.4f}` vs. `EV = {macros['ignite_zero_shot_ev_10ev_matched']:.4f}` (`14-task K=16 = {macros['ignite_zero_shot_k16_14tasks']:.4f}`).",
        "",
    ]

    md_path = args.out_dir / "same_split_tokamark_report.md"
    md_path.write_text("\n".join(lines))
    print("\n".join(lines))
    print(f"\nWrote:\n  {json_path}\n  {md_path}")


if __name__ == "__main__":
    main()
