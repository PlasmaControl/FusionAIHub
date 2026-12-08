#!/usr/bin/env python3
"""Lightweight 16-GPU multi-node NCCL NVLink all-reduce benchmark for node0-3 (172.25.231.20-23).

Multi-node launch example (run on each of node0..node3):
    torchrun --nnodes=4 --nproc_per_node=4 --rdzv_backend=c10d \\
        --rdzv_endpoint=172.25.231.20:29500 \\
        scripts/mast/v4_nccl_probe_16gpu.py --json_out /tmp/nccl_probe_16gpu.json
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import time
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="16-GPU multi-node NCCL NVLink all-reduce bandwidth & correctness probe"
    )
    p.add_argument(
        "--sizes_mb",
        default="16,64,256,1024,2048",
        help="Comma-separated payload sizes in MiB to benchmark (2048 MiB ~= 1B bf16 grads)",
    )
    p.add_argument("--dtypes", default="bf16,fp32", help="Comma-separated dtypes: bf16,fp32")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--iters", type=int, default=10)
    p.add_argument("--backend", default="auto", choices=("auto", "nccl", "gloo"))
    p.add_argument("--force_cpu", type=int, default=0)
    p.add_argument("--json_out", default="")
    return p


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _dtype_from_name(name: str) -> torch.dtype:
    k = name.strip().lower()
    if k in ("bf16", "bfloat16"):
        return torch.bfloat16
    if k in ("fp32", "float32"):
        return torch.float32
    if k in ("fp16", "float16"):
        return torch.float16
    raise ValueError(f"Unsupported dtype {name!r}")


def run_probe(argv: list[str] | None = None) -> dict[str, Any]:
    args = _build_parser().parse_args(argv)

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))

    use_cuda = (not bool(int(args.force_cpu))) and torch.cuda.is_available()
    if use_cuda:
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cpu")

    backend = args.backend
    if backend == "auto":
        backend = "nccl" if use_cuda else "gloo"
    elif backend == "nccl" and not use_cuda:
        backend = "gloo"

    we_initialized = False
    if world_size > 1 and not dist.is_initialized():
        dist.init_process_group(backend=backend)
        we_initialized = True

    host = socket.gethostname()
    gpu_name = torch.cuda.get_device_name(device) if use_cuda else "CPU"
    nccl_ver = (
        ".".join(str(x) for x in torch.cuda.nccl.version())
        if (use_cuda and hasattr(torch.cuda, "nccl"))
        else "none"
    )

    # Gather rank topology onto rank 0
    rank_info = {
        "rank": rank,
        "local_rank": local_rank,
        "host": host,
        "device": str(device),
        "gpu_name": gpu_name,
    }
    all_ranks: list[dict[str, Any]] = [rank_info]
    if world_size > 1 and dist.is_initialized():
        gathered: list[Any] = [None] * world_size
        dist.all_gather_object(gathered, rank_info)
        all_ranks = gathered

    # Correctness check: sum of (rank + 1) across all ranks == world_size * (world_size + 1) / 2
    check_t = torch.full((1024,), float(rank + 1), device=device, dtype=torch.float32)
    if world_size > 1 and dist.is_initialized():
        dist.all_reduce(check_t, op=dist.ReduceOp.SUM)
    expected = float(world_size * (world_size + 1) // 2)
    max_err = float((check_t - expected).abs().max().item())
    correctness_ok = max_err < 1e-4

    sizes_mb = [float(s.strip()) for s in str(args.sizes_mb).split(",") if s.strip()]
    dtype_names = [d.strip() for d in str(args.dtypes).split(",") if d.strip()]

    results: list[dict[str, Any]] = []
    for dname in dtype_names:
        dt = _dtype_from_name(dname)
        elem_bytes = torch.tensor([], dtype=dt).element_size()
        for mb in sizes_mb:
            n_bytes = int(round(mb * 1024 * 1024))
            n_elems = max(1, n_bytes // elem_bytes)
            actual_bytes = n_elems * elem_bytes
            buf = torch.ones(n_elems, device=device, dtype=dt)

            for _ in range(max(0, int(args.warmup))):
                if world_size > 1 and dist.is_initialized():
                    dist.all_reduce(buf, op=dist.ReduceOp.SUM)
            _sync(device)
            if world_size > 1 and dist.is_initialized():
                dist.barrier()

            t0 = time.perf_counter()
            n_iters = max(1, int(args.iters))
            for _ in range(n_iters):
                if world_size > 1 and dist.is_initialized():
                    dist.all_reduce(buf, op=dist.ReduceOp.SUM)
            _sync(device)
            elapsed_s = (time.perf_counter() - t0) / float(n_iters)

            algbw_gb_s = (actual_bytes / 1e9) / max(elapsed_s, 1e-12)
            busbw_factor = (2.0 * (world_size - 1) / float(world_size)) if world_size > 1 else 1.0
            busbw_gb_s = algbw_gb_s * busbw_factor

            results.append(
                {
                    "dtype": dname,
                    "size_mb": mb,
                    "bytes": actual_bytes,
                    "latency_ms": round(elapsed_s * 1e3, 3),
                    "algbw_gb_s": round(algbw_gb_s, 2),
                    "busbw_gb_s": round(busbw_gb_s, 2),
                }
            )

    summary: dict[str, Any] = {
        "world_size": world_size,
        "backend": backend if world_size > 1 else "none",
        "torch_version": torch.__version__,
        "nccl_version": nccl_ver,
        "correctness_ok": correctness_ok,
        "max_err": max_err,
        "ranks": all_ranks,
        "benchmarks": results,
    }

    if rank == 0:
        nodes = sorted({r["host"] for r in all_ranks})
        print(
            f"[v4_nccl_probe_16gpu] world={world_size} nodes={nodes} backend={summary['backend']} "
            f"nccl={nccl_ver} correctness={correctness_ok} (max_err={max_err:.2e})",
            flush=True,
        )
        print(
            f"{'dtype':>6} | {'size_MB':>8} | {'lat_ms':>9} | {'algbw_GB/s':>11} | {'busbw_GB/s':>11}",
            flush=True,
        )
        print("-" * 57, flush=True)
        for row in results:
            print(
                f"{row['dtype']:>6} | {row['size_mb']:>8.1f} | {row['latency_ms']:>9.3f} | "
                f"{row['algbw_gb_s']:>11.2f} | {row['busbw_gb_s']:>11.2f}",
                flush=True,
            )
        if str(args.json_out).strip():
            out_p = Path(args.json_out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    if we_initialized and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()

    if not correctness_ok:
        raise RuntimeError(f"NCCL all-reduce correctness check failed: max_err={max_err}")
    return summary


def main(argv: list[str] | None = None) -> int:
    run_probe(argv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
