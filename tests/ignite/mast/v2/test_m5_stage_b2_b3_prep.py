"""Unit and integration tests for M5 prep: actuators_out, cache_b2, --act_cross_attn, eval_v2, v2_eval_rollout."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tokamak_foundation_model.ignite.dynamics_config import DynamicsConfig, ModalitySpec
from tokamak_foundation_model.ignite.maskgit import MaskGITDynamics
from tokamak_foundation_model.ignite.mast import cache, transform
from tokamak_foundation_model.ignite.mast.v2 import (
    actuators_out,
    dynamics_v2,
    eval_v2,
    fixed_codecs,
    frame_cache,
)

REPO_ROOT = Path(__file__).resolve().parents[4]


def _load_script_module(rel_path: str, mod_name: str):
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_synthetic_cache_v1_with_actuators(tmp_path: Path, n_shots: int = 12) -> tuple[Path, list[int]]:
    h5py = pytest.importorskip("h5py")
    v1_dir = tmp_path / "cache_v1"
    (v1_dir / "shots").mkdir(parents=True)
    specs = actuators_out._actuator_signal_specs_map()
    ip_spec = fixed_codecs._signal_specs_map()["summary-ip"]
    stats = {}
    for sn in (*actuators_out.ACTUATORS_OUT_SIGNALS, "summary-ip"):
        sp = specs[sn] if sn in specs else ip_spec
        shape = tuple(sp.values_shape)
        if sn == "pf_active-coil_voltage":
            stats[sn] = transform.ChannelStats(
                "asinh",
                np.full(shape, 200.0, dtype=np.float64),
                np.zeros(shape, dtype=np.float64),
                np.ones(shape, dtype=np.float64),
            )
        else:
            stats[sn] = transform.ChannelStats(
                "none",
                np.ones(shape, dtype=np.float64),
                np.zeros(shape, dtype=np.float64),
                np.ones(shape, dtype=np.float64),
            )
    transform.save_stats(stats, v1_dir / "stats.npz")

    rng = np.random.default_rng(42)
    shots = list(range(1000, 1000 + n_shots))
    for i, sh in enumerate(shots):
        with h5py.File(v1_dir / "shots" / f"{sh}.h5", "w") as f:
            status = {}
            t_len = 100 * 4  # 4 frames @ 4 kHz
            ip_ds = f.create_dataset("summary-ip", data=np.full((1, t_len), 250_000.0, dtype=np.float32))
            ip_ds.attrs["t0"] = 0.0
            ip_ds.attrs["dt"] = 0.00025
            ip_ds.attrs["const_channels"] = np.zeros(0, dtype=np.int64)
            status["summary-ip"] = "ok"

            for sn in actuators_out.ACTUATORS_OUT_SIGNALS:
                sp = specs[sn]
                if sn == "gas_injection-total_injected" and i < 2:
                    # Mimic early MAST shots missing gas_injection-total_injected
                    status[sn] = "missing"
                    continue
                t_ax = np.linspace(0.0, 1.0, t_len, dtype=np.float32)
                base = rng.standard_normal((*sp.values_shape, 1)).astype(np.float32)
                arr = base + 0.5 * np.sin(2.0 * np.pi * t_ax)
                ds = f.create_dataset(sn, data=arr)
                ds.attrs["t0"] = 0.0
                ds.attrs["dt"] = float(sp.dt)
                ds.attrs["const_channels"] = np.zeros(0, dtype=np.int64)
                status[sn] = "ok"
            f.attrs["status"] = json.dumps(status)
    return v1_dir, shots


def test_actuators_out_fit_save_load_encode_decode_and_leak_guard(tmp_path: Path):
    v1_dir, shots = _make_synthetic_cache_v1_with_actuators(tmp_path, n_shots=12)

    # Rejects overlap with val/test
    with pytest.raises(ValueError, match="overlaps"):
        actuators_out.fit_actuators_out_codec(
            shots[:8], val_shots=[shots[7]], cache_v1_dir=v1_dir
        )

    codec = actuators_out.fit_actuators_out_codec(
        shots, val_shots=[99998], test_shots=[99999], cache_v1_dir=v1_dir, max_shots=10, seed=0
    )
    assert codec.name == "actuators_out"
    assert codec.n_tok == 32
    assert codec.codebook_size == 65
    assert codec.missing_code == 64

    npz_p, json_p = actuators_out.save_actuators_out_codec(codec, tmp_path / "codecs")
    assert npz_p.name == "actuators_out_codec.npz" and json_p.name == "actuators_out_codec.json"
    loaded = actuators_out.load_actuators_out_codec(tmp_path / "codecs")
    assert loaded.n_tok == 32 and loaded.codebook_size == 65

    # Encode shot with partial missing gas_injection (shot index 0) -> valid codes, padded tail 0
    c_miss, p_miss = actuators_out.encode_actuators_out_shot(
        loaded, v1_dir / "shots" / f"{shots[0]}.h5", 0.0, 4, padded_frames=24
    )
    assert p_miss is True
    assert c_miss.dtype == torch.int32 and c_miss.shape == (24, 32)
    assert (c_miss[4:] == 0).all()
    assert (c_miss[:4, :4] == loaded.missing_code).all()

    # Encode full shot & decode
    c_full, p_full = actuators_out.encode_actuators_out_shot(
        loaded, v1_dir / "shots" / f"{shots[-1]}.h5", 0.0, 4, padded_frames=24
    )
    assert p_full is True
    assert (c_full[:4] < 64).all()
    assert (c_full[4:] == 0).all()
    dec = loaded.decode_to_signals(c_full[:4], n_frames=4)
    assert set(dec.keys()) == set(actuators_out.ACTUATORS_OUT_SIGNALS)
    assert dec["pf_active-coil_voltage"].shape == (4, 400)
    assert np.isfinite(dec["pf_active-coil_voltage"]).all()


def test_validate_cache_manifest_supports_13_modalities_and_actuators_out_codec(tmp_path: Path):
    cdir = tmp_path / "cache_b2"
    cdir.mkdir()
    art_bin = tmp_path / "dummy.bin"
    art_bin.write_bytes(b"abc")
    act_npz = tmp_path / "actuators_out_codec.npz"
    act_json = tmp_path / "actuators_out_codec.json"
    act_npz.write_bytes(b"npz")
    act_json.write_text("{}", encoding="utf-8")

    mods = {
        m.name: {"family": m.family, "n_tok": m.n_tok, "codebook_size": m.codebook_size}
        for m in frame_cache.CANONICAL_MODALITIES
    }
    mods["actuators_out"] = {
        "family": "slowts",
        "n_tok": 32,
        "codebook_size": 65,
        "n_bins": 64,
        "missing_code": 64,
    }
    manifest = {
        "schema_version": "mast_v2_25ms_cache_v1",
        "dt_frame": 0.025,
        "dt_frame_s": 0.025,
        "max_frames": 24,
        "t0_start": 0.0,
        "total_tokens_per_frame": 1140,
        "modalities": mods,
        "actuators": {"total_dim": 108},
        "artifacts": {
            "dummy": {"path": str(art_bin), "sha256": frame_cache.file_sha256(art_bin)},
            "actuators_out_codec": {
                "path": str(act_npz),
                "sha256": frame_cache.bundle_sha256([act_npz, act_json]),
            },
        },
    }
    manifest["manifest_sha256"] = frame_cache.compute_manifest_sha256(manifest)
    mpath = frame_cache.save_json_atomic(manifest, cdir / "_codec_manifest.json")
    doc = frame_cache.validate_cache_manifest(mpath, check_files=True)
    assert len(doc["modalities"]) == 13
    assert doc["total_tokens_per_frame"] == 1140


def test_v2_train_dynamics_act_cross_attn_and_atomic_warm_start(tmp_path: Path, monkeypatch):
    v2_td = _load_script_module("scripts/mast/v2_train_dynamics.py", "v2_train_dynamics_m5_test")
    parser = v2_td._build_v2_parser()
    parsed = parser.parse_args(["--act_cross_attn", "1"])
    assert parsed.act_cross_attn == 1

    cdir = tmp_path / "cache_b2"
    cdir.mkdir()
    mods = {
        m.name: {"family": m.family, "n_tok": m.n_tok, "codebook_size": m.codebook_size}
        for m in frame_cache.CANONICAL_MODALITIES
    }
    mods["actuators_out"] = {"family": "slowts", "n_tok": 32, "codebook_size": 65}
    art = tmp_path / "d.bin"
    art.write_bytes(b"x")
    manifest = {
        "schema_version": "mast_v2_25ms_cache_v1",
        "dt_frame": 0.025,
        "max_frames": 24,
        "t0_start": 0.0,
        "modalities": mods,
        "actuators": {
            "names": ["a", "validity"],
            "channels": [54, 54],
            "total_dim": 108,
            "mu_phys": [0.0] * 108,
            "sd_phys": [1.0] * 108,
        },
        "artifacts": {"d": {"path": str(art), "sha256": frame_cache.file_sha256(art)}},
    }
    manifest["manifest_sha256"] = frame_cache.compute_manifest_sha256(manifest)
    frame_cache.save_json_atomic(manifest, cdir / "_codec_manifest.json")

    gate_p = tmp_path / "gate_status.json"
    frame_cache.save_json_atomic({"status": "APPROVED"}, gate_p)
    warm_src = tmp_path / "b2_best.pt"
    warm_src.write_bytes(b"warm_weights")
    out_dir = tmp_path / "stage_b3_test"

    captured_forwarded = []
    monkeypatch.setattr(v2_td.td, "main", lambda argv: captured_forwarded.extend(argv))
    old_env = os.environ.pop("IGNITE_ACT_GLOBAL", None) if "IGNITE_ACT_GLOBAL" in (import_os := __import__("os")).environ else None
    try:
        rc = v2_td.run(
            [
                "--cache_dir", str(cdir),
                "--codecs_dir", str(tmp_path),
                "--out_dir", str(out_dir),
                "--gate_status", str(gate_p),
                "--no_oversample",
                "--d_model", "1024",
                "--depth", "16",
                "--n_heads", "16",
                "--act_cross_attn", "1",
                "--warm_start", str(warm_src),
                "--rollout_horizon", "8",
                "--steps", "12000",
            ]
        )
        assert rc == 0
    finally:
        if old_env is not None:
            import_os.environ["IGNITE_ACT_GLOBAL"] = old_env

    cfg_doc = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    assert cfg_doc["act_cross_attn"] is True
    assert cfg_doc["warm_start"] == str(warm_src)
    assert cfg_doc["best_metric"] == "physical_rollout_composite"
    assert (out_dir / "dynamics_latest.pt").read_bytes() == b"warm_weights"
    idx = captured_forwarded.index("--act_cross_attn")
    assert captured_forwarded[idx + 1] == "1"

    # Also verify DynamicsConfig(act_cross_attn=True) builds act_cross module
    mcfg = DynamicsConfig(
        modalities=(ModalitySpec("actuators_out", "slowts", 32, 65),),
        d_model=64,
        depth=1,
        n_heads=4,
        k0_seed=4,
        n_predict=20,
        actuator_dim=108,
        act_cross_attn=True,
    )
    model = MaskGITDynamics(mcfg)
    assert hasattr(model.backbone, "act_cross") and model.backbone.act_cross is not None


def test_eval_v2_cache_b2_autoresolve_and_actuators_out_decode(tmp_path: Path):
    v1_dir, shots = _make_synthetic_cache_v1_with_actuators(tmp_path, n_shots=6)
    act_codec = actuators_out.fit_actuators_out_codec(shots, cache_v1_dir=v1_dir, max_shots=6)

    b2_dir = tmp_path / "cache_b2"
    b2_dir.mkdir()
    frame_cache.save_json_atomic(
        {"modalities": {"actuators_out": {"n_tok": 32, "codebook_size": 65}}},
        b2_dir / "_codec_manifest.json",
    )
    run_dir = tmp_path / "runs" / "stage_b2_d1024"
    run_dir.mkdir(parents=True)
    ckpt = run_dir / "stage_b2_best.pt"
    ckpt.write_bytes(b"stub")
    frame_cache.save_json_atomic({"cache_dir": str(b2_dir)}, run_dir / "config.json")

    mods_with_act = (ModalitySpec("mirnov_omv", "spectro", 192, 1000), ModalitySpec("actuators_out", "slowts", 32, 65))
    resolved = eval_v2.resolve_eval_cache_dir(ckpt, eval_v2.DEFAULT_CACHE_DIR, modalities=mods_with_act)
    assert resolved == b2_dir

    # Explicit non-default override is always respected
    explicit = tmp_path / "explicit_cache"
    assert eval_v2.resolve_eval_cache_dir(ckpt, explicit, modalities=mods_with_act) == explicit

    # Decode actuators_out separately without altering 29-signal slow metrics
    class _DummyFixed:
        codecs = {}

        def decode_to_signals(self, codes_dict, *, n_frames=None, **_kwargs):
            n = int(n_frames or 4)
            return {"summary-ip": np.zeros((100 * n,), dtype=np.float32)}

    bundle = eval_v2.V2EvalBundle(
        ckpt_path=ckpt,
        cache_dir=b2_dir,
        codecs_dir=tmp_path,
        cache_v1_dir=v1_dir,
        device=torch.device("cpu"),
        model=None,
        cfg=SimpleNamespace(max_frames=24),
        step=1000,
        manifest={},
        splits={"train": shots, "val": [], "test": []},
        presence={},
        spectro_codecs={},
        fastts_codecs={},
        fixed_bundle=_DummyFixed(),
        mirnov_norm_stats={},
        tokeye_audit={},
        v1_stats={},
        signal_stds=eval_v2._default_signal_stds(),
        actuators_out_codec=act_codec,
    )
    roll_res = {
        "shot": shots[-1],
        "k0": 2,
        "n_frames": 4,
        "n_live_frames": 4,
        "t0": 0.0,
        "present": {"efit_scalars": True, "actuators_out": True},
        "gt_codes": {
            "efit_scalars": torch.zeros((4, 34), dtype=torch.long),
            "actuators_out": torch.zeros((4, 32), dtype=torch.long),
        },
        "pred_codes": {
            "efit_scalars": torch.ones((4, 34), dtype=torch.long),
            "actuators_out": torch.ones((4, 32), dtype=torch.long),
        },
    }
    dec = eval_v2.decode_rollout_to_physical(roll_res, bundle, load_raw_truth=False, load_camera=False)
    assert "summary-ip" in dec["slow"]["rollout"]
    assert "summary-power_nbi" not in dec["slow"]["rollout"]
    assert dec["actuators_out"] is not None
    assert set(dec["actuators_out"]["rollout"].keys()) == set(actuators_out.ACTUATORS_OUT_SIGNALS)
    assert dec["actuators_out"]["rollout"]["pf_active-coil_voltage"].shape == (4, 400)
    assert eval_v2.DEFAULT_PER_MODALITY_GUMBEL["actuators_out"] == pytest.approx(1.0)


def test_v2_eval_rollout_dynamic_panel_d_title_and_clean_defaults(tmp_path: Path):
    v2_er = _load_script_module("scripts/mast/v2_eval_rollout.py", "v2_eval_rollout_m5_test")
    assert v2_er._infer_stage_label("/tmp/runs/stage_b2_d1024") == "Stage B2"
    assert v2_er._infer_stage_label("/tmp/runs/stage_b3_d1024_rollout") == "Stage B3"
    assert v2_er._dashboard_filename("Stage B2") == "stage_b2_dashboard.png"
    assert v2_er._dashboard_filename("Stage B3") == "stage_b3_dashboard.png"

    # Verify show_scores default is False
    import inspect

    assert inspect.signature(v2_er._plot_1d_shot).parameters["show_scores"].default is False
    assert inspect.signature(v2_er._plot_2d_shot).parameters["show_scores"].default is False
    for fn in (v2_er._plot_1d_shot, v2_er._plot_2d_shot, v2_er._plot_camera_shot, v2_er._plot_dashboard):
        assert "stage_label" in inspect.signature(fn).parameters

    # Verify Panel (D) dynamic title for L_common=8 (25–200 ms) without text score boxes
    import matplotlib

    matplotlib.use("Agg")
    scorecard = {
        "step": 2000,
        "shots": [23503],
        "seeds": [0],
        "mirnov": {
            "omv": {
                "rollout": {"vrmse_vs_lead": [0.1] * 8, "jtfs_kad": 5.0, "prdc_fidelity": 0.3, "prdc_diversity": 0.4, "sharpness_2d_ratio": 0.8, "vs_05": 0.1, "f1": 0.35},
                "persistence": {"vrmse_vs_lead": [0.2] * 8, "jtfs_kad": 30.0, "prdc_fidelity": 0.1, "prdc_diversity": 0.1, "f1": 0.05},
                "real_split_ab": {"jtfs_kad": 2.0},
                "blurred_gt": {"jtfs_kad": 40.0, "sharpness_2d_ratio": 0.05},
                "time_shuffled_gt": {"jtfs_kad": 10.0, "vs_05": 0.3},
            },
            "cc": {
                "rollout": {"vrmse_vs_lead": [0.12] * 8, "jtfs_kad": 6.0, "prdc_fidelity": 0.2, "prdc_diversity": 0.3, "sharpness_2d_ratio": 0.7, "vs_05": 0.1, "f1": 0.33},
                "persistence": {"vrmse_vs_lead": [0.22] * 8, "jtfs_kad": 40.0, "prdc_fidelity": 0.1, "prdc_diversity": 0.1, "f1": 0.05},
                "real_split_ab": {"jtfs_kad": 2.0},
                "blurred_gt": {"jtfs_kad": 50.0, "sharpness_2d_ratio": 0.05},
                "time_shuffled_gt": {"jtfs_kad": 12.0, "vs_05": 0.3},
            },
        },
        "impulse": {
            m: {"v2": {"burst_timing_f1": 0.5}, "persistence": {"burst_timing_f1": 0.2}}
            for m in ("dalpha", "sxr_upper", "sxr_lower")
        },
    }
    captured_titles = []
    import matplotlib.axes

    orig_set_title = matplotlib.axes.Axes.set_title

    def _spy_title(self, label, *args, **kwargs):
        captured_titles.append(str(label))
        return orig_set_title(self, label, *args, **kwargs)

    matplotlib.axes.Axes.set_title = _spy_title
    try:
        out_png = v2_er._plot_dashboard(scorecard, tmp_path / "stage_b2_dashboard.png", stage_label="Stage B2")
    finally:
        matplotlib.axes.Axes.set_title = orig_set_title

    assert out_png.is_file()
    assert any("25\u2013200 ms" in t for t in captured_titles), f"Expected 25-200 ms in {captured_titles}"


def test_real_cache_b2_manifest_and_zero_test_leakage():
    b2_dir = frame_cache.DEFAULT_V2_ROOT / "cache_b2"
    mpath = b2_dir / "_codec_manifest.json"
    if not mpath.is_file():
        pytest.skip("cache_b2 not built on disk")
    doc = frame_cache.validate_cache_manifest(mpath, check_files=True)
    assert len(doc["modalities"]) == 13
    assert doc["total_tokens_per_frame"] == 1140
    assert "actuators_out" in doc["modalities"]
    assert doc["modalities"]["actuators_out"]["n_tok"] == 32
    assert doc["modalities"]["actuators_out"]["codebook_size"] == 65

    splits = json.loads((b2_dir / "splits.json").read_text(encoding="utf-8"))
    test_set = {int(s) for s in splits["test"]}
    assert {int(s) for s in splits["train"]}.isdisjoint(test_set)
    assert {int(s) for s in splits["val"]}.isdisjoint(test_set)
    ent = frame_cache.load_cached_shot_25ms(b2_dir, 11806)
    assert ent["codes"]["actuators_out"].shape == (24, 32)
    assert ent["codes"]["actuators_out"].dtype == torch.int32
    assert (ent["codes"]["actuators_out"][14:] == 0).all()
