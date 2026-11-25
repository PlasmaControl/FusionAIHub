#!/usr/bin/env python
"""Score omnimode TokEye tracks with the 1.67M Causal RoPE-SwiGLU Ring Transformer ensemble.

Reads each shot's TokEye tracks and frames from ``--raw-store`` (written by ``omnimode batch``
with zero EFIT/rotation inputs) and its 21-probe Mirnov waveforms from ``--corpus``, runs the
verified 5-fold x 3-seed Ring Transformer ensemble (``labeler.modes.surrogate``), and writes
``<shot>.tracks.parquet``, ``<shot>.frames.parquet`` and ``<shot>.json`` into ``--out-store``.

Designed to run inside the CPU array task of ``mode_fdp_labels.sbatch`` immediately after
``omnimode batch`` (about 0.2 s per shot on CPU after a single one-time model load).
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from labeler.modes import fetch as F
from labeler.modes import surrogate as S


def read_shots(path: Path) -> list[int]:
    out = []
    for line in Path(path).read_text().splitlines():
        text = line.split("#", 1)[0].strip()
        if text:
            out.append(int(text))
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shots-file", type=Path, required=True)
    p.add_argument("--raw-store", type=Path, required=True)
    p.add_argument("--out-store", type=Path, required=True)
    p.add_argument("--corpus", type=Path, required=True)
    p.add_argument("--weights", type=Path, default=S.DEFAULT_MODELS_DIR)
    p.add_argument("--p-conf", type=float, default=S.DEFAULT_P_CONF)
    p.add_argument("--device", default="cpu")
    p.add_argument("--task-index", type=int, default=0)
    p.add_argument("--task-count", type=int, default=1)
    p.add_argument("--force", action="store_true")
    p.add_argument("--no-verify", action="store_true")
    args = p.parse_args(argv)

    shots = read_shots(args.shots_file)
    mine = shots[args.task_index :: args.task_count]
    if not mine:
        print(f"task {args.task_index}/{args.task_count}: 0 shots", flush=True)
        return 0

    t0 = time.monotonic()
    ensemble = S.RingEnsemble.load(
        args.weights, device=args.device, verify=not args.no_verify
    )
    t_load = time.monotonic() - t0
    print(
        f"task {args.task_index}/{args.task_count}: loaded {len(ensemble.folds)}-fold Ring "
        f"Transformer ({sum(len(v) for v in ensemble.fold_members.values())} ckpts, "
        f"sha256={ensemble.sha256[:12]}) in {t_load:.1f} s; scoring {len(mine)} shots "
        f"(p_conf={args.p_conf:.2f})",
        flush=True,
    )

    counts: Counter = Counter()
    decided = low_conf = missing_feat = 0
    t_run = time.monotonic()
    for shot in mine:
        res = S.score_shot(
            shot,
            args.raw_store,
            args.out_store,
            F.corpus_path(args.corpus, shot),
            ensemble,
            p_conf=args.p_conf,
            force=args.force,
        )
        counts[res["status"]] += 1
        decided += int(res.get("decided", 0))
        low_conf += int(res.get("low_confidence", 0))
        missing_feat += int(res.get("missing_features", 0))

    elapsed = time.monotonic() - t_run
    print(
        f"task {args.task_index}/{args.task_count}: done {len(mine)} shots in {elapsed:.1f} s "
        f"({dict(counts)}; decided={decided}, low_conf={low_conf}, missing_feat={missing_feat})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
