"""Unit and integration tests for frame_cache.py, curate_v2.py, and v2_build_cache.py."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tokamak_foundation_model.ignite import eval_dynamics as ev
from tokamak_foundation_model.ignite import train_dynamics as td
from tokamak_foundation_model.ignite.codec import SpectroCodec
from tokamak_foundation_model.ignite.fastts_codec import FastTSCodec
from tokamak_foundation_model.ignite.mast.v2 import (
    actuators,
    camera_align,
    curate_v2,
    frame_cache,
    mirnov_data,
    phase_a_codecs,
)
from tokamak_foundation_model.ignite.video_codec import VideoCodec


def test_flatten_fsq_codes_matches_encode_flat_and_decode_flat():
    torch.manual_seed(0)

    # 1. SpectroCodec
    scfg = mirnov_data.default_mirnov_spectro_config("mirnov_omv")
    scodec = SpectroCodec(scfg).eval()
    sx = torch.randn(2, 3, 256, 96)
    with torch.no_grad():
        sout = scodec(sx)
        s_flat_ref = td.encode_flat(scodec, sx).cpu()
        s_flat_ours = frame_cache.flatten_fsq_codes(sout["codes"], scodec)
        assert s_flat_ours.dtype == torch.int32
        assert torch.equal(s_flat_ours.long(), s_flat_ref)
        s_dec = ev.decode_flat(scodec, s_flat_ours.long())
        assert torch.allclose(s_dec, sout["recon"], atol=1e-5)

    # 2. FastTSCodec (patch_w=25 -> n_tok=50)
    fcfg = phase_a_codecs.build_fastts_mode_b_config("dalpha")
    fcodec = FastTSCodec(fcfg).eval()
    fx = torch.randn(3, 3, 1250)
    with torch.no_grad():
        fout = fcodec(fx)
        f_flat_ref = td.encode_flat(fcodec, fx).cpu()
        f_flat_ours = frame_cache.flatten_fsq_codes(fout["codes"], fcodec)
        assert f_flat_ours.shape == (3, 50)
        assert f_flat_ours.dtype == torch.int32
        assert int(f_flat_ours.min()) >= 0 and int(f_flat_ours.max()) < 1000
        assert torch.equal(f_flat_ours.long(), f_flat_ref)
        f_dec = ev.decode_flat(fcodec, f_flat_ours.long())
        assert torch.allclose(f_dec, fout["recon"], atol=1e-5)

    # 3. VideoCodec
    vcfg = camera_align.default_video_codec_config()
    vcodec = VideoCodec(vcfg).eval()
    vx = torch.randn(2, 1, 1, 120, 160)
    with torch.no_grad():
        vout = vcodec(vx)
        v_flat_ref = td.encode_flat(vcodec, vx).cpu()
        v_flat_ours = frame_cache.flatten_fsq_codes(vout["codes"], vcodec)
        assert torch.equal(v_flat_ours.long(), v_flat_ref)

    # Out-of-bounds digits must raise ValueError
    bad_digits = torch.tensor([[8, 0, 0, 0]], dtype=torch.int64)
    with pytest.raises(ValueError, match="out of bounds"):
        frame_cache.flatten_fsq_codes(bad_digits, [8, 5, 5, 5])


def test_validate_gate_status_blocks_unapproved_and_accepts_approved(tmp_path: Path):
    missing = tmp_path / "missing_gate.json"
    with pytest.raises(FileNotFoundError):
        frame_cache.validate_gate_status(missing)

    pending = tmp_path / "gate_pending.json"
    pending.write_text(json.dumps({"status": "PENDING_HUMAN_REVIEW"}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="APPROVED"):
        frame_cache.validate_gate_status(pending)

    approved = tmp_path / "gate_ok.json"
    approved.write_text(json.dumps({"status": "APPROVED", "approved_by": "test"}), encoding="utf-8")
    doc = frame_cache.validate_gate_status(approved)
    assert doc["status"] == "APPROVED"

    # CLI integration check: v2_build_cache.py must exit non-zero when gate is PENDING
    script = Path(__file__).resolve().parents[4] / "scripts" / "mast" / "v2_build_cache.py"
    out_dir = tmp_path / "should_not_exist"
    res = subprocess.run(
        [sys.executable, str(script), "--gate_status", str(pending), "--out", str(out_dir)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res.returncode != 0
    assert not out_dir.exists()


def test_validate_cache_manifest_rejects_tampering_and_checks_files(tmp_path: Path):
    art = tmp_path / "dummy.bin"
    art.write_bytes(b"hello-world")
    sha = frame_cache.file_sha256(art)

    mods = {
        m.name: {"family": m.family, "n_tok": m.n_tok, "codebook_size": m.codebook_size}
        for m in frame_cache.CANONICAL_MODALITIES
    }
    doc = {
        "schema_version": "mast_v2_25ms_cache_v1",
        "dt_frame": 0.025,
        "dt_frame_s": 0.025,
        "max_frames": 24,
        "t0_start": 0.0,
        "modalities": mods,
        "actuators": {"total_dim": 2 * actuators.D_ACT, "names": [], "channels": []},
        "artifacts": {"dummy": {"path": str(art), "sha256": sha}},
    }
    doc["manifest_sha256"] = frame_cache.compute_manifest_sha256(doc)
    m_path = frame_cache.save_json_atomic(doc, tmp_path / "_codec_manifest.json")

    validated = frame_cache.validate_cache_manifest(m_path, check_files=True)
    assert validated["actuators"]["total_dim"] == 108

    # Injecting corrupted_sha_test must fail (F11-T2-5)
    tampered = dict(doc)
    tampered["corrupted_sha_test"] = "deadbeef"
    bad_path = frame_cache.save_json_atomic(tampered, tmp_path / "bad_manifest.json")
    with pytest.raises(ValueError):
        frame_cache.validate_cache_manifest(bad_path)

    # Corrupting artifact on disk fails when check_files=True
    art.write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        frame_cache.validate_cache_manifest(m_path, check_files=True)


def test_presence_dual_schema_and_load_cached_shot_25ms(tmp_path: Path):
    pres = {"11766": {"mirnov_omv": False, "mirnov_cc": False, "camera_rgb": False}}
    p_path = frame_cache.write_presence_json(pres, tmp_path)
    loaded_p = json.loads(p_path.read_text(encoding="utf-8"))
    assert loaded_p["presence"]["11766"]["mirnov_omv"] is False
    assert loaded_p["11766"]["mirnov_cc"] is False
    assert loaded_p["11766"]["camera_rgb"] is False

    le_path = frame_cache.write_live_end_json({"11806": 13.5 * 0.025}, tmp_path)
    loaded_le = json.loads(le_path.read_text(encoding="utf-8"))
    assert loaded_le["11806"] == pytest.approx(13.5 * 0.025)

    live = torch.zeros(24, dtype=torch.float32)
    live[:14] = 1.0
    entry = {
        "codes": {"mirnov_omv": torch.zeros((24, 192), dtype=torch.int32)},
        "actuators": torch.zeros((24, 108), dtype=torch.float16),
        "actuator_valid": torch.ones((24, 54), dtype=torch.bool),
        "n_live_frames": 14,
        "n_frames": 24,
        "live_mask": live,
        "live": live,
        "t0": 0.0,
        "live_end_s": 13.5 * 0.025,
        "present": {"mirnov_omv": True},
    }
    frame_cache.save_pt_atomic(entry, tmp_path / "11806.pt")
    loaded_e = frame_cache.load_cached_shot_25ms(tmp_path, 11806)
    assert loaded_e["n_live_frames"] == 14
    assert torch.all(loaded_e["live_mask"][:14] == 1.0)
    assert torch.all(loaded_e["live_mask"][14:] == 0.0)

    # Corrupt live_mask tail must raise ValueError
    entry["live_mask"][20] = 1.0
    frame_cache.save_pt_atomic(entry, tmp_path / "11806.pt")
    with pytest.raises(ValueError, match="padded tail"):
        frame_cache.load_cached_shot_25ms(tmp_path, 11806)


def test_curate_v2_window_activity_and_train_isolation(tmp_path: Path):
    # Short 14-frame shot padded to 24: predicted horizon is [4, 14)
    tok_mode = np.zeros(14, dtype=np.float32)
    tok_mode[5:8] = 0.05  # 3 active frames in [4, 14)
    prom = np.zeros(14, dtype=np.float64)
    prom[10] = 1.2
    spk = np.zeros(14, dtype=np.int64)
    spk[10] = 2

    rows = curate_v2.compute_window_activity(
        1001,
        n_live=14,
        n_frames=24,
        tokeye_mode=tok_mode,
        dalpha_prom=prom,
        dalpha_spikes=spk,
        prom_thresh=0.8,
        mode_coh=0.02,
    )
    assert len(rows) == 1
    r = rows[0]
    assert r["shot"] == 1001 and r["start"] == 0
    assert r["tokeye_active"] is True and r["tokeye_active_frames"] == 3
    assert r["elm_active"] is True and r["elm_active_frames"] == 1
    assert r["repeat_factor"] == 2

    # 30-frame shot yields 7 starts (0..6)
    tok30 = np.zeros(30, dtype=np.float32)
    tok30[26:29] = 0.04  # active only in later starts
    rows30 = curate_v2.compute_window_activity(
        1002,
        n_live=30,
        n_frames=30,
        tokeye_mode=tok30,
        dalpha_prom=np.zeros(30),
        dalpha_spikes=np.zeros(30, dtype=np.int64),
        prom_thresh=0.8,
    )
    assert len(rows30) == 7
    assert rows30[0]["tokeye_active"] is False and rows30[0]["repeat_factor"] == 0
    assert rows30[6]["tokeye_active"] is True and rows30[6]["repeat_factor"] == 1

    # Strict train-only guard in build_oversample_index
    splits = {"train": [1001], "val": [2001], "test": [3001]}
    with pytest.raises(ValueError, match="val/test"):
        curate_v2.build_oversample_index(
            tmp_path, splits=splits, train_shots=[1001, 2001], write_outputs=False
        )
    with pytest.raises(ValueError, match="val/test"):
        curate_v2.build_oversample_index(
            tmp_path, splits=splits, train_shots=[1001, 3001], write_outputs=False
        )


def test_curate_v2_patch_combined_oversample_roundtrip(tmp_path: Path):
    pytest.importorskip("pyarrow")
    import pandas as pd

    df = pd.DataFrame(
        [
            {
                "shot": 1001,
                "start": 0,
                "n_live": 14,
                "tokeye_active": True,
                "tokeye_active_frames": 3,
                "tokeye_score": 0.05,
                "elm_active": True,
                "elm_active_frames": 1,
                "dalpha_elm_score": 1.2,
                "repeat_factor": 2,
            },
            {
                "shot": 2001,  # val shot even if injected in file must be ignored by train_shots filter
                "start": 0,
                "n_live": 14,
                "tokeye_active": True,
                "tokeye_active_frames": 3,
                "tokeye_score": 0.05,
                "elm_active": False,
                "elm_active_frames": 0,
                "dalpha_elm_score": 0.1,
                "repeat_factor": 1,
            },
        ]
    )
    pq_path = tmp_path / "tokeye_elm_oversample.parquet"
    df.to_parquet(pq_path, index=False)

    loaded = curate_v2.load_oversample_windows(pq_path, train_shots=[1001])
    assert loaded == {"1001": [(0, 2)]}

    # Build tiny synthetic cache dir for FrameCodeDataset hook test
    cdir = tmp_path / "cache"
    cdir.mkdir()
    for sh in (1001, 2001):
        torch.save(
            {
                "codes": {"mirnov_omv": torch.zeros((24, 4), dtype=torch.int32)},
                "actuators": torch.zeros((24, 2), dtype=torch.float16),
                "n_frames": 24,
            },
            cdir / f"{sh}.pt",
        )
    cfg = SimpleNamespace(
        modalities=(SimpleNamespace(name="mirnov_omv", family="spectro", n_tok=4, codebook_size=1000),),
        max_frames=24,
        k0_seed=4,
    )
    try:
        curate_v2.patch_combined_oversample(pq_path, train_shots=[1001], log=None)
        ds_train = td.FrameCodeDataset(cdir, ["1001"], cfg)
        assert len(ds_train.index) == 3  # 1 base + 2 extra
        ds_val = td.FrameCodeDataset(cdir, ["2001"], cfg)
        assert len(ds_val.index) == 1  # untouched
    finally:
        curate_v2.unpatch_combined_oversample()


def test_real_cache_disk_spot_checks():
    pytest.importorskip("zarr")
    pytest.importorskip("pyarrow")
    cdir = frame_cache.DEFAULT_CACHE_DIR
    if not (cdir / "_codec_manifest.json").is_file():
        pytest.skip("25 ms frame cache not yet built on disk")

    manifest = frame_cache.validate_cache_manifest(cdir / "_codec_manifest.json", check_files=True)
    assert manifest["actuators"]["total_dim"] == 108
    for sh, exp_live in ((11806, 14), (12285, 7)):
        if (cdir / f"{sh}.pt").is_file():
            entry = frame_cache.load_cached_shot_25ms(cdir, sh)
            assert entry["n_live_frames"] == exp_live
            for mod, c in entry["codes"].items():
                assert c.ndim == 2 and c.shape[0] == 24
                assert c.dtype == torch.int32
