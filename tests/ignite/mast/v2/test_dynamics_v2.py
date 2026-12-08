"""Unit and integration tests for dynamics_v2.py and scripts/mast/v2_train_dynamics.py."""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tokamak_foundation_model.ignite import eval_dynamics as ev
from tokamak_foundation_model.ignite import train_dynamics as td
from tokamak_foundation_model.ignite.mast.v2 import (
    dynamics_v2,
    frame_cache,
    timebase,
)


def test_validate_v2_train_args_guards():
    # Valid baseline
    dynamics_v2.validate_v2_train_args(
        use_live=True, k0_seed=4, n_predict=20, max_frames=24, rollout_horizon=0
    )
    dynamics_v2.validate_v2_train_args(
        use_live=True, k0_seed=4, n_predict=20, max_frames=24, rollout_horizon=12
    )

    with pytest.raises(ValueError, match="use_live"):
        dynamics_v2.validate_v2_train_args(use_live=False)
    with pytest.raises(ValueError, match="mask_absent"):
        dynamics_v2.validate_v2_train_args(mask_absent=False)
    with pytest.raises(ValueError, match="k0_seed"):
        dynamics_v2.validate_v2_train_args(k0_seed=12, n_predict=20, max_frames=24)
    with pytest.raises(ValueError, match="n_predict"):
        dynamics_v2.validate_v2_train_args(k0_seed=4, n_predict=10, max_frames=24)
    with pytest.raises(ValueError, match="rollout_horizon"):
        dynamics_v2.validate_v2_train_args(rollout_horizon=25)
    with pytest.raises(ValueError, match="snapshot_every"):
        dynamics_v2.validate_v2_train_args(snapshot_every=500, ckpt_every=1000)
    with pytest.raises(ValueError, match="Mirnov weight share"):
        dynamics_v2.validate_v2_train_args(
            mod_weights={"mirnov_omv": 1.0, "mirnov_cc": 1.0, "dalpha": 10.0},
            min_mirnov_share=0.50,
        )


def test_patched_ignite_v2_binds_frame_s_025_before_curate_v2(tmp_path: Path):
    pytest.importorskip("pyarrow")
    import pandas as pd

    cdir = tmp_path / "cache"
    cdir.mkdir()
    mods = {
        m.name: {"family": m.family, "n_tok": m.n_tok, "codebook_size": m.codebook_size}
        for m in frame_cache.CANONICAL_MODALITIES
    }
    art = tmp_path / "dummy.bin"
    art.write_bytes(b"ok")
    manifest = {
        "schema_version": "mast_v2_25ms_cache_v1",
        "dt_frame": 0.025,
        "dt_frame_s": 0.025,
        "max_frames": 24,
        "t0_start": 0.0,
        "modalities": mods,
        "actuators": {
            "names": ["anb/ss_sum_power", "validity"],
            "channels": [54, 54],
            "total_dim": 108,
            "mu_phys": [0.0] * 108,
            "sd_phys": [1.0] * 108,
        },
        "artifacts": {"dummy": {"path": str(art), "sha256": frame_cache.file_sha256(art)}},
    }
    manifest["manifest_sha256"] = frame_cache.compute_manifest_sha256(manifest)
    frame_cache.save_json_atomic(manifest, cdir / "_codec_manifest.json")
    frame_cache.write_splits_json({"train": [11806], "val": [12285], "test": [99999]}, cdir)
    frame_cache.write_live_end_json(
        {"11806": 13.5 * 0.025, "12285": 6.5 * 0.025}, cdir
    )

    for sh, n_live in ((11806, 14), (12285, 7)):
        live = torch.zeros(24, dtype=torch.float32)
        live[:n_live] = 1.0
        codes = {
            m.name: torch.zeros((24, m.n_tok), dtype=torch.int32)
            for m in frame_cache.CANONICAL_MODALITIES
        }
        torch.save(
            {
                "codes": codes,
                "actuators": torch.zeros((24, 108), dtype=torch.float16),
                "n_frames": 24,
                "n_live_frames": n_live,
                "live_mask": live,
            },
            cdir / f"{sh}.pt",
        )

    pq_path = cdir / "tokeye_elm_oversample.parquet"
    pd.DataFrame(
        [
            {
                "shot": 11806,
                "start": 0,
                "n_live": 14,
                "tokeye_active": True,
                "tokeye_active_frames": 4,
                "tokeye_score": 0.1,
                "elm_active": True,
                "elm_active_frames": 2,
                "dalpha_elm_score": 1.0,
                "repeat_factor": 2,
            }
        ]
    ).to_parquet(pq_path, index=False)

    old_env = os.environ.pop("IGNITE_ACT_GLOBAL", None)
    try:
        with dynamics_v2.patched_ignite_v2(cdir, oversample_parquet=pq_path, log=None):
            assert td._FRAME_S == pytest.approx(0.025)
            assert ev.FRAME_S == pytest.approx(0.025)

            specs = td.cache_modality_specs(cdir)
            assert len(specs) == 12
            assert sum(m.n_tok for m in specs) == 1108

            out_dir = tmp_path / "run"
            out_dir.mkdir()
            tr, va, te = td.resolve_split(cdir, out_dir, val_n=0, write=True, log=None)
            assert tr == ["11806"] and va == ["12285"] and te == []
            assert (out_dir / "split_shots.json").is_file()

            cfg = SimpleNamespace(modalities=specs, max_frames=24, k0_seed=4)
            live_end = json.loads((cdir / "live_end.json").read_text())
            # Omit frame_s= intentionally (mimicking Trainer._dataset)!
            ds_tr = td.FrameCodeDataset(cdir, tr, cfg, live_end=live_end, t0_start=0.0)
            ds_va = td.FrameCodeDataset(cdir, va, cfg, live_end=live_end, t0_start=0.0)
            assert ds_tr.frame_s == pytest.approx(0.025)
            assert ds_tr.n_live == [14]
            assert ds_va.n_live == [7]
            assert len(ds_tr.index) == 3  # 1 base + 2 oversample
            assert len(ds_va.index) == 1  # untouched
    finally:
        if old_env is not None:
            os.environ["IGNITE_ACT_GLOBAL"] = old_env


def test_export_train_logs_and_metrics(tmp_path: Path):
    hist = tmp_path / "loss_history.jsonl"
    rows = [
        {"step": 50, "loss": 5.2, "loss_eqw": 5.4, "lr": 5e-4, "ss": 0.02, "grad_norm": 0.8},
        {
            "step": 1000,
            "val_loss": 2.5,
            "gen_loss": 2.9,
            "val_permod": {"mirnov_omv": 1.8, "dalpha": 1.6},
            "gen_permod": {"mirnov_omv": 1.9, "dalpha": 1.7},
        },
        {
            "step": 2000,
            "val_loss": 2.1,
            "gen_loss": 2.4,
            "val_permod": {"mirnov_omv": 1.4, "dalpha": 1.3},
            "gen_permod": {"mirnov_omv": 1.5, "dalpha": 1.4},
        },
    ]
    hist.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    csv_p, val_p = dynamics_v2.export_train_logs_and_metrics(tmp_path)
    assert csv_p.is_file() and val_p.is_file()

    with open(csv_p, newline="", encoding="utf-8") as f:
        csv_rows = list(csv.DictReader(f))
    assert len(csv_rows) == 3
    assert float(csv_rows[-1]["gen_ce/mirnov_omv"]) == pytest.approx(1.5)

    val_doc = json.loads(val_p.read_text(encoding="utf-8"))
    assert val_doc["step"] == 2000
    assert val_doc["min_val_loss_step"] == 2000
    assert val_doc["gen_ce"]["mirnov_omv"] == pytest.approx(1.5)
    assert val_doc["gen_ce/dalpha"] == pytest.approx(1.4)


def test_v2_train_dynamics_rejects_unknown_modality_cli(tmp_path: Path):
    script = Path(__file__).resolve().parents[4] / "scripts" / "mast" / "v2_train_dynamics.py"
    bad_w = tmp_path / "bad_weights.json"
    bad_w.write_text(json.dumps({"bogus_modality": 3.0}), encoding="utf-8")
    res = subprocess.run(
        [sys.executable, str(script), "--mod_weights_json", str(bad_w), "--max_steps", "1"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res.returncode != 0


def test_real_cache_n_live_11806_12285():
    cdir = frame_cache.DEFAULT_CACHE_DIR
    if not (cdir / "_codec_manifest.json").is_file():
        pytest.skip("25 ms frame cache not built on disk")
    old_env = os.environ.pop("IGNITE_ACT_GLOBAL", None)
    try:
        with dynamics_v2.patched_ignite_v2(cdir, validate_manifest=False):
            specs = td.cache_modality_specs(cdir)
            cfg = SimpleNamespace(modalities=specs, max_frames=24, k0_seed=4)
            live_end = json.loads((cdir / "live_end.json").read_text())
            ds = td.FrameCodeDataset(cdir, ["11806", "12285"], cfg, live_end=live_end, t0_start=0.0)
            assert ds.n_live == [14, 7]
    finally:
        if old_env is not None:
            os.environ["IGNITE_ACT_GLOBAL"] = old_env


def test_gloo_half_precision_all_reduce_preserves_dtype_and_divides_after_upcast(monkeypatch):
    import torch.distributed as dist

    dynamics_v2._install_ddp_fallback_and_coalesced_sync(ddp_backend="gloo")
    try:
        model = torch.nn.Linear(4, 3, bias=True)
        for p in model.parameters():
            p.grad = torch.ones_like(p, dtype=torch.float32) * 3.0

        seen_comm_dtypes = []

        def _fake_all_reduce(tensor, op=None):
            seen_comm_dtypes.append(tensor.dtype)
            tensor.mul_(4.0)  # simulate 4-rank SUM

        monkeypatch.setattr(dist, "all_reduce", _fake_all_reduce)
        fake_trainer = SimpleNamespace(
            ddp=SimpleNamespace(world_size=4, _v2_backend="gloo"),
            model=model,
        )
        td.Trainer._all_reduce_gradients(fake_trainer)
        assert seen_comm_dtypes == [torch.bfloat16]
        for p in model.parameters():
            assert p.grad.dtype == torch.float32
            assert torch.allclose(p.grad, torch.full_like(p.grad, 3.0))
    finally:
        dynamics_v2.unpatch_ignite_v2()
