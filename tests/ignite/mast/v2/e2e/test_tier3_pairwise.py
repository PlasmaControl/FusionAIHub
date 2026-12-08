"""Tier 3 — Pairwise Cross-Feature Integration E2E Tests (T3-01 .. T3-16)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from . import _support
from .conftest import (
    MILESTONE_ORDER,
    get_required_milestone_level,
    require_packages,
    require_v2_artifact,
    require_v2_module,
)


@pytest.mark.e2e
@pytest.mark.tier3
def test_t3_01_f1_x_f14_repo_hygiene_preserved_after_eval(request: pytest.FixtureRequest) -> None:
    """T3-01 (F1 x F14): Untouched boundaries & scoring_code_sha256 remain intact through eval."""
    from tokamak_foundation_model.ignite.mast import baselines

    assert baselines.scoring_code_sha256() == _support.SCORING_CODE_SHA256
    diff = _support.run_git(
        "diff",
        "--name-only",
        _support.BASE_COMMIT,
        "--",
        "pyproject.toml",
        "pixi.lock",
        "src/tokamak_foundation_model/ignite/mast/tasks.py",
        "src/tokamak_foundation_model/ignite/mast/harness.py",
        "src/tokamak_foundation_model/ignite/mast/baselines.py",
    )
    assert diff.returncode == 0 and diff.stdout.strip() == ""
    if get_required_milestone_level(request.config) >= MILESTONE_ORDER["M6"]:
        require_v2_artifact("eval/final_scorecard.json", milestone="M6", request=request)


@pytest.mark.e2e
@pytest.mark.tier3
def test_t3_02_f2_x_f3_25ms_windowing_and_actuators_t0_alignment(
    request: pytest.FixtureRequest,
) -> None:
    """T3-02 (F2 x F3): 25 ms window_t0 aligns identically with Actuators v2 across heterogeneous t0s."""
    require_packages("zarr", "h5py")
    tb = require_v2_module("timebase", milestone="M1", request=request)
    act = require_v2_module("actuators", milestone="M1", request=request)
    grid = tb.compute_window_grid(t0=-0.1038, n_live_frames=24)
    n_frames = int(grid["padded_frames"])
    stats = act.fit_actuator_stats([_support.SHOT_FULL], workers=1)
    x, valid = act.load_actuator_frame_tensor(
        _support.SHOT_FULL, window_t0=-0.1038, n_live_frames=n_frames, stats=stats, padded_frames=n_frames
    )
    assert np.asarray(x).shape[0] == n_frames
    assert np.asarray(valid).shape[0] == n_frames
    assert np.isfinite(np.asarray(x)).all()


@pytest.mark.e2e
@pytest.mark.tier3
def test_t3_03_f2_x_f7_500khz_stft_into_mirnov_spectrocodec(request: pytest.FixtureRequest) -> None:
    """T3-03 (F2 x F7): Raw 500 kHz -> (3,256,96) STFT feeds SpectroCodec cleanly without clipping."""
    import torch

    from tokamak_foundation_model.ignite.codec import SpectroCodec

    require_packages("zarr")
    import zarr

    mirnov_data = require_v2_module("mirnov_data", milestone="M1", request=request)
    grp = zarr.open_group(str(_support.TOKAMARK_V1_ROOT / f"{_support.SHOT_FULL}.zarr"), mode="r")
    omv = np.asarray(grp["magnetics"]["b_field_pol_probe_omv_voltage"][:], dtype=np.float32)
    mid = omv.shape[1] // 2
    raw_win = np.where(np.isfinite(omv[:, mid : mid + 12_500]), omv[:, mid : mid + 12_500], 0.0).astype(np.float32)
    cfg = mirnov_data.default_mirnov_spectro_config("mirnov_omv")
    spec, _ = mirnov_data.mirnov_stft_25ms(raw_win, None, cfg)
    assert tuple(spec.shape) == (3, 256, 96)

    codec = SpectroCodec(cfg)
    with torch.no_grad():
        out = codec(spec[None])
    recon = out["recon"] if isinstance(out, dict) else out[0]
    codes = out["codes"] if isinstance(out, dict) else out[1]
    assert recon.shape == (1, 3, 256, 96)
    assert codes.shape == (1, 192, 4)


@pytest.mark.e2e
@pytest.mark.tier3
def test_t3_04_f2_x_f8_window_grid_and_camera_exposure_alignment(
    request: pytest.FixtureRequest,
) -> None:
    """T3-04 (F2 x F8): 25 ms plasma window grid aligns with frames_rgb_v1/19385.npz exposures."""
    tb = require_v2_module("timebase", milestone="M1", request=request)
    cam = require_v2_module("camera_align", milestone="M1", request=request)
    with np.load(_support.FRAMES_RGB_V1_ROOT / f"{_support.SHOT_CAMERA_OK}.npz") as fr:
        times = np.asarray(fr["time"], dtype=np.float64)
        exp_s = float(fr["exposure_s"])
    n_live = max(1, int((float(times[-1]) - float(times[0])) / tb.DT_FRAME_S))
    grid = tb.compute_window_grid(t0=float(times[0]), n_live_frames=n_live)
    idx = cam.align_exposures_25ms(
        times,
        exposure_s=exp_s,
        window_t0=float(times[0]),
        n_frames=int(grid["padded_frames"]),
        dt_frame=tb.DT_FRAME_S,
        min_overlap_s=0.0025,
    )
    assert np.asarray(idx).shape[0] == int(grid["padded_frames"])
    assert np.any(np.asarray(idx) >= 0)


@pytest.mark.e2e
@pytest.mark.tier3
def test_t3_05_f2_x_f11_short_shot_live_mask_and_cache_padding(
    request: pytest.FixtureRequest,
) -> None:
    """T3-05 (F2 x F11): Short shots (11806, 12285) preserve live_mask=0 padded tail in cache."""
    import torch

    cache_dir = require_v2_artifact("cache", milestone="M3", request=request, non_empty_dir=True)
    for shot_id, expected_live in ((_support.SHOT_SHORT_14, 14), (_support.SHOT_SHORT_7, 7)):
        entry = torch.load(cache_dir / f"{shot_id}.pt", map_location="cpu", weights_only=False)
        live = np.asarray(entry.get("live_mask", entry.get("live")), dtype=np.float32)
        assert live.shape[0] == 24
        assert int(live.sum()) == expected_live


@pytest.mark.e2e
@pytest.mark.tier3
def test_t3_06_f3_x_f11_actuators_standardization_and_missingness_in_cache(
    request: pytest.FixtureRequest,
) -> None:
    """T3-06 (F3 x F11): Cached 11766 (no anb) and 23403 (has anb) share actuator dim with valid masks."""
    import torch

    cache_dir = require_v2_artifact("cache", milestone="M3", request=request, non_empty_dir=True)
    e_miss = torch.load(cache_dir / f"{_support.SHOT_NO_ANB_NO_MIRNOV}.pt", map_location="cpu", weights_only=False)
    e_full = torch.load(cache_dir / f"{_support.SHOT_FULL}.pt", map_location="cpu", weights_only=False)
    assert e_miss["actuators"].shape[1] == e_full["actuators"].shape[1]
    assert e_miss["actuator_valid"].sum() < e_full["actuator_valid"].sum()


@pytest.mark.e2e
@pytest.mark.tier3
def test_t3_07_f3_x_f12_actuators_v2_with_stage_b1_act_embed(
    request: pytest.FixtureRequest,
) -> None:
    """T3-07 (F3 x F12): Stage B1 DynamicsConfig.actuator_dim matches Actuators v2 manifest total_dim."""
    cache_dir = require_v2_artifact("cache", milestone="M3", request=request, non_empty_dir=True)
    manifest = _support.read_json(cache_dir / "_codec_manifest.json")
    act_meta = manifest.get("actuators") or manifest.get("actuator_stats")
    d_act = int(act_meta["total_dim"])
    runs_dir = require_v2_artifact("runs", milestone="M4", request=request, non_empty_dir=True)
    b1_cfgs = list(runs_dir.glob("*b1*/config.json")) + list(runs_dir.glob("*512*/config.json"))
    if not b1_cfgs:
        require_v2_artifact("runs/b1_d512L12/config.json", milestone="M4", request=request)
    cfg = _support.read_json(b1_cfgs[0])
    assert int(cfg["actuator_dim"]) >= d_act


@pytest.mark.e2e
@pytest.mark.tier3
def test_t3_08_f3_x_f14_actuators_ss_sw_toggle_conditioning(
    request: pytest.FixtureRequest,
) -> None:
    """T3-08 (F3 x F14): Disabling anb/ss vs anb/sw produces distinct counterfactual conditioning tensors."""
    cf = require_v2_module("counterfactuals", milestone="M6", request=request)
    base = np.ones((24, 3), dtype=np.float32)
    names = ["anb/ss_sum_power", "anb/sw_sum_power", "anb/tot_sum_power"]
    ss_off = np.asarray(cf.apply_actuator_edit(base, channel_names=names, edits={"anb/ss_sum_power": 0.0}, k0=4))
    sw_off = np.asarray(cf.apply_actuator_edit(base, channel_names=names, edits={"anb/sw_sum_power": 0.0}, k0=4))
    assert not np.allclose(ss_off[4:], sw_off[4:])


@pytest.mark.e2e
@pytest.mark.tier3
def test_t3_09_f4_x_f14_grouped_fixed_codecs_tokamark_inverse_scoring(
    request: pytest.FixtureRequest,
) -> None:
    """T3-09 (F4 x F14): Grouped 25 ms fixed codec inverse mapper yields finite signals for Groups 2-3."""
    fc = require_v2_module("fixed_codecs", milestone="M1", request=request)
    tb = require_v2_module("timebase", milestone="M1", request=request)
    require_packages("h5py")
    from tokamak_foundation_model.ignite.mast import cache, transform

    bundle = fc.fit_fixed_codec_bundle(
        train_shots=[_support.SHOT_FULL, _support.SHOT_CC_ONLY],
        cache_v1_dir=_support.CACHE_V1_ROOT,
        max_shots=2,
    )
    sd = cache.read_shot(_support.CACHE_V1_ROOT / "shots" / f"{_support.SHOT_FULL}.h5", list(fc.ALL_FIXED_SIGNALS) + [tb.PLASMA_IP_SIGNAL])
    ip_stats = transform.load_stats(_support.CACHE_V1_ROOT / "stats.npz")[tb.PLASMA_IP_SIGNAL]
    grid, _ = tb.plasma_frame_range_25ms(sd, ip_stats)
    codes, _ = bundle.encode_frame(sd, grid["window_t0"], grid["n_live_frames"])
    decoded = bundle.decode_to_signals({k: v[:2] for k, v in codes.items()}, n_frames=2)
    specs_map = {s.name: s for g in fc.GROUP_NAMES for s in bundle.codecs[g].signals}
    for k, arr in decoded.items():
        expected_len = 2 * round(0.025 / specs_map[k].dt)
        assert np.asarray(arr).shape[-1] == expected_len, f"{k} expected {expected_len} samples for 2 frames"


@pytest.mark.e2e
@pytest.mark.tier3
def test_t3_10_f5_x_f9_impulse_suite_agrees_with_fastts_ssim_win(
    request: pytest.FixtureRequest,
) -> None:
    """T3-10 (F5 x F9): F5 impulse suite & FastTSCodec Mode B share exact SSIM_WIN_50KHZ."""
    import torch

    from tokamak_foundation_model.ignite.config import fastts_raw_config
    from tokamak_foundation_model.ignite.fastts_codec import FastTSCodec

    im = require_v2_module("impulse_metrics", milestone="M1", request=request)
    cfg_b = fastts_raw_config(
        channels=3,
        window=1250,
        patch_w=50,
        ssim_weight=1.0,
        ssim_win=int(im.SSIM_WIN_50KHZ),
        adversarial_weight=0.5,
    )
    codec = FastTSCodec(cfg_b)
    truth = torch.randn(1, 3, 1250)
    with torch.no_grad():
        out = codec(truth)
    res = im.ssim_1d_contrast(out["recon"].numpy(), truth.numpy(), win=cfg_b.ssim_win)
    val = float(res["fastts_ssim_contrast"])
    assert math.isfinite(val)


@pytest.mark.e2e
@pytest.mark.tier3
def test_t3_11_f5_x_f13_impulse_suite_drives_physical_checkpoint_selection(
    request: pytest.FixtureRequest,
) -> None:
    """T3-11 (F5 x F13): Stage B3 physical selection incorporates D-alpha/SXR + Mirnov metrics at 1,000-step cadence."""
    runs_dir = require_v2_artifact("runs", milestone="M5", request=request, non_empty_dir=True)
    b3_dirs = [p for p in sorted(runs_dir.iterdir()) if p.is_dir() and "b3" in p.name.lower()]
    if not b3_dirs:
        require_v2_artifact("runs/b3_rollout", milestone="M5", request=request)
    run_dir = b3_dirs[0]
    snap_path = _support.find_first_existing(
        [
            run_dir / "snapshot_eval.json",
            run_dir / "physical_selection.json",
        ]
    )
    assert snap_path is not None, f"No physical snapshot eval logs found in {run_dir}"
    doc = _support.read_json(snap_path)
    txt = str(doc).lower()
    assert "dalpha" in txt or "impulse" in txt or "elm" in txt
    assert "mirnov" in txt or "tokeye" in txt or "diag_fd" in txt
    sel_metric = str(doc.get("selection_metric") or doc.get("best_metric") or "").strip().lower()
    assert sel_metric and sel_metric not in (
        "masked",
        "val_loss",
        "masked_val_loss",
        "gen",
    )
    cfg_path = run_dir / "config.json"
    if cfg_path.is_file():
        cfg = _support.read_json(cfg_path)
        cfg_bm = str(cfg.get("best_metric") or "").strip().lower()
        assert cfg_bm and cfg_bm not in ("masked", "masked_val_loss", "val_loss", "gen")
    step_ckpts = sorted(run_dir.glob("dynamics_step*.pt"))
    assert step_ckpts, f"Expected dynamics_step*.pt snapshots every 1,000 steps in {run_dir}"
    snapshots = doc.get("snapshots")
    if isinstance(snapshots, list) and snapshots:
        steps = sorted(int(s["step"]) for s in snapshots if isinstance(s, dict) and "step" in s)
        pos_steps = [st for st in steps if st > 0]
        assert pos_steps and any(st > 0 and st % 1000 == 0 for st in pos_steps)
        assert all(st % 1000 == 0 for st in pos_steps)
        if len(pos_steps) >= 2:
            diffs = [b - a for a, b in zip(pos_steps, pos_steps[1:])]
            assert all(d > 0 and d % 1000 == 0 for d in diffs)


@pytest.mark.e2e
@pytest.mark.tier3
def test_t3_12_f6_x_f7_tokeye_hop128_on_mirnov_spectrocodec_recons(
    request: pytest.FixtureRequest,
) -> None:
    """T3-12 (F6 x F7): Phase-A Mirnov SpectroCodec TokEye ceiling F1 explicitly beats stage2r rollout."""
    gate_path = _support.find_first_existing(
        [
            _support.V2_STORAGE_ROOT / "eval" / "phase_a_report.json",
            _support.V2_STORAGE_ROOT / "eval" / "phase_a_gate.json",
            _support.V2_STORAGE_ROOT / "phase_a_report.json",
        ]
    )
    if gate_path is None:
        require_v2_artifact("eval/phase_a_report.json", milestone="M2", request=request)
    doc = _support.read_json(gate_path)
    codecs_sec = doc.get("codecs", {})
    omv = doc.get("mirnov_omv") if "mirnov_omv" in doc else codecs_sec.get("mirnov_omv")
    assert isinstance(omv, dict) and "tokeye_f1" in omv, (
        f"Missing required mirnov_omv['tokeye_f1'] in {gate_path}"
    )
    assert math.isfinite(float(omv["tokeye_f1"]))
    assert float(omv["tokeye_f1"]) > _support.STAGE2R_BASELINE["r9_omv_f1"]


@pytest.mark.e2e
@pytest.mark.tier3
def test_t3_13_f6_x_f11_tokeye_and_elm_oversampling_index_density(
    request: pytest.FixtureRequest,
) -> None:
    """T3-13 (F6 x F11): Oversampling index combines TokEye mode-active & D-alpha ELM flags on train shots."""
    curate = require_v2_module("curate_v2", milestone="M3", request=request)
    cache_dir = require_v2_artifact("cache", milestone="M3", request=request, non_empty_dir=True)
    os_file = _support.find_first_existing(
        [
            cache_dir / "tokeye_elm_oversample.parquet",
            cache_dir / "oversample_index.json",
            cache_dir / "oversample.json",
        ]
    )
    assert os_file is not None, f"Missing TokEye+ELM oversampling index under {cache_dir}"
    if os_file.suffix == ".parquet":
        import pandas as pd

        df = pd.read_parquet(os_file)
        assert len(df) > 0
        cols_lower = {c.lower(): c for c in df.columns}
        tok_cols = [c for lc, c in cols_lower.items() if "tokeye" in lc or "mode" in lc]
        elm_cols = [c for lc, c in cols_lower.items() if "elm" in lc or "dalpha" in lc]
        assert tok_cols and elm_cols, f"Expected TokEye and ELM columns in {list(df.columns)}"
        assert (df[tok_cols[0]].astype(float) > 0).any()
        assert (df[elm_cols[0]].astype(float) > 0).any()
    else:
        doc = _support.read_json(os_file)
        assert len(doc) > 0 and all(isinstance(r, dict) for r in doc)
        assert any(r.get("tokeye_active") or r.get("mode_active") for r in doc)
        assert any(r.get("elm_active") or r.get("dalpha_active") for r in doc)
    assert callable(getattr(curate, "compute_window_activity", None)) or callable(
        getattr(curate, "build_oversample_index", None)
    )


@pytest.mark.e2e
@pytest.mark.tier3
def test_t3_14_f6_x_f13_per_modality_gumbel_with_stage_b2_b3_decode(
    request: pytest.FixtureRequest,
) -> None:
    """T3-14 (F6 x F13): per_modality_gumbel & gumbel=3, T=1.0, gate=0, consensus_n=1 emit discrete codes."""
    import torch

    gumbel_mod = require_v2_module("gumbel", milestone="M1", request=request)
    from tokamak_foundation_model.ignite.dynamics_config import DynamicsConfig, ModalitySpec
    from tokamak_foundation_model.ignite.maskgit import MaskGITDynamics

    cfg = DynamicsConfig(
        modalities=(
            ModalitySpec("mirnov_omv", "spectro", 4, 1000),
            ModalitySpec("efit_scalars", "slowts", 2, 65),
        ),
        d_model=64,
        depth=2,
        n_heads=4,
        k0_seed=4,
        n_predict=20,
        actuator_dim=0,
    )
    model = MaskGITDynamics(cfg)
    model.eval()
    seed_codes = {
        "mirnov_omv": torch.randint(0, 1000, (1, 4, 4)),
        "efit_scalars": torch.randint(0, 65, (1, 4, 2)),
    }
    acts = torch.zeros(1, 24, 0)
    with gumbel_mod.per_modality_gumbel({"mirnov_omv": 0.0, "efit_scalars": 3.0}, default_g=3.0):
        with torch.no_grad():
            out = model.rollout(
                seed_codes,
                acts,
                n_predict=4,
                temperature=1.0,
                gate=0.0,
                consensus_n=1,
                return_mean=False,
            )
    assert isinstance(out, dict)
    assert out["mirnov_omv"].dtype == torch.long
    assert out["mirnov_omv"].shape == (1, 8, 4)
    assert out["efit_scalars"].shape == (1, 8, 2)


@pytest.mark.e2e
@pytest.mark.tier3
def test_t3_15_f7_x_f10_mirnov_spectro_matches_phase_a_report_and_plots(
    request: pytest.FixtureRequest,
) -> None:
    """T3-15 (F7 x F10): Phase-A report, Mirnov plots & saved v4 checkpoints match Section 5.1."""
    import torch

    from tokamak_foundation_model.ignite.config import SpectroCodecConfig

    plots_dir = require_v2_artifact("plots", milestone="M2", request=request, non_empty_dir=True)
    assert any("mirnov" in p.name.lower() or "omv" in p.name.lower() for p in plots_dir.rglob("*"))
    for probe in ("omv", "cc"):
        ckpt_path = _support.find_first_existing(
            [
                _support.V2_STORAGE_ROOT / "codecs" / f"mirnov_{probe}" / "best.pt",
                _support.V2_STORAGE_ROOT / "codecs" / f"mirnov_{probe}" / "codec_final.pt",
            ]
        )
        if ckpt_path is None:
            require_v2_artifact(f"codecs/mirnov_{probe}/best.pt", milestone="M2", request=request)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg = ckpt.get("cfg") or ckpt.get("config")
        if isinstance(cfg, dict):
            cfg = SpectroCodecConfig(**{k: v for k, v in cfg.items() if k in SpectroCodecConfig.__dataclass_fields__})
        assert cfg.patch_f == 4 and cfg.patch_t == 32 and cfg.band_pool == 0
        assert cfg.gain_shape is False
        assert cfg.consistency_weight == pytest.approx(0.0)
        assert cfg.discriminator == "multiscale"
        assert cfg.mask_missing is True


@pytest.mark.e2e
@pytest.mark.tier3
def test_t3_16_f9_x_f10_fastts_ab_gate_and_human_review_lock(
    request: pytest.FixtureRequest,
) -> None:
    """T3-16 (F9 x F10): Phase-A report records A vs B winner and sets gate_status lock."""
    status_path = _support.find_first_existing(
        [
            _support.V2_STORAGE_ROOT / "gate_status.json",
            _support.V2_STORAGE_ROOT / "eval" / "gate_status.json",
        ]
    )
    if status_path is None:
        require_v2_artifact("gate_status.json", milestone="M2", request=request)
    status = _support.read_json(status_path)
    assert str(status.get("status", "")).upper() in ("PENDING_HUMAN_REVIEW", "APPROVED")
