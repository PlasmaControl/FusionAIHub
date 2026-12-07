"""Unit and integration tests for SimulatorBench v2 (Kinetic Profiles,
DisruptionPy, Tomotok MFR Tomography, TORAX 2.0 EQDSK, raysect/InDiCA geometry).

Runs strictly CPU-only and cleanly under ``pytest -W error``. The bench's packages
live in the locked uv env ``scripts/mast/simbench_env/diag`` (synced to
``/models/envs/simbench_diag_locked``), not in the pixi envs, so the module skips
when they are missing instead of failing collection.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["JAX_PLATFORM_NAME"] = "cpu"

import numpy as np
import pytest

for _mod in ("sklearn", "zarr", "contourpy", "torch", "tomotok", "disruption_py"):
    pytest.importorskip(_mod)

import torch  # noqa: E402
import zarr  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_MAST = REPO_ROOT / "scripts" / "mast"
if str(SCRIPTS_MAST) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_MAST))

import simbench_v2_profiles_tomo as sb2  # noqa: E402

LEVEL2_DIR = Path("/models/level2")
LEVEL2_28308 = LEVEL2_DIR / "28308.zarr"
CACHE_DIR = Path("/models/intermediate/mast/v4_fpp_5ms/cache")
BUNDLE_3K = Path("/tmp/raw_final_3k_bundle.pt")
# Normal termination whose cache stores termination.t_cq_s = None (crashed the loader before 2026-12-07).
SHOT_TCQ_NONE = 11820

needs_28308 = pytest.mark.skipif(
    not (LEVEL2_28308.exists() and (CACHE_DIR / "28308.pt").exists()),
    reason="FAIR-MAST L2 28308.zarr or its v4_fpp cache entry not on disk",
)


def _cache(shot: int) -> dict:
    return torch.load(CACHE_DIR / f"{shot}.pt", map_location="cpu", weights_only=False)


def _l2_frames_28308() -> dict:
    """Per-frame L2 arrays on the 28308 cache timebase, in the REAL decoder layouts."""
    root = zarr.open(str(LEVEL2_28308), mode="r")
    cache = _cache(28308)
    n_f = int(cache["n_frames"])
    t_grid = float(cache["t0_s"]) + np.arange(n_f) * float(cache["dt_s"])
    ts_t = root["thomson_scattering/time"][:]
    b_t = root["bolometer/time"][:]
    s_t = root["soft_x_rays/time"][:]
    i_t = root["interferometer/time"][:]
    n_e_line = root["interferometer/n_e_line"][:]
    sum_t = root["summary/time"][:]

    te = np.zeros((120, n_f))
    ne = np.zeros((120, n_f))
    bolo = np.zeros((n_f, 32))
    sxr_u = np.zeros((n_f, 18, 2))
    sxr_l = np.zeros((n_f, 18, 2))
    nel = np.full(n_f, np.nan)
    for f, tv in enumerate(t_grid):
        it = int(np.argmin(np.abs(ts_t - tv)))
        te[:, f] = root["thomson_scattering/t_e"][:, it]
        ne[:, f] = root["thomson_scattering/n_e"][:, it]
        bolo[f] = root["bolometer/power"][:, int(np.argmin(np.abs(b_t - tv)))]
        for k, half in enumerate(((tv - 0.0025, tv), (tv, tv + 0.0025))):
            i0, i1 = int(np.searchsorted(s_t, half[0])), int(np.searchsorted(s_t, half[1]))
            i1 = max(i1, i0 + 1)
            sxr_u[f, :, k] = sb2._safe_nanmean_axis1(root["soft_x_rays/horizontal_cam_upper"][:, i0:i1])
            sxr_l[f, :, k] = sb2._safe_nanmean_axis1(root["soft_x_rays/horizontal_cam_lower"][:, i0:i1])
        m = (i_t >= tv - 0.0025) & (i_t < tv + 0.0025) & np.isfinite(n_e_line)
        if m.any():
            nel[f] = float(np.mean(n_e_line[m]))
    ip = sb2._interp_1d_safe(sum_t, root["summary/ip"][:], t_grid)
    return {
        "n_f": n_f,
        "t_grid": t_grid,
        # decode_to_signals layout: (*values_shape, T), channel-first, T = n_f * spf
        "te": te,
        "ne": ne,
        "ip": np.repeat(ip, 2)[None, :],  # 2 samples per frame
        "pnbi": sb2._interp_1d_safe(sum_t, root["summary/power_nbi"][:], t_grid)[None, :],
        "ne_line": nel[None, :],
        "frame_idx_ip": np.repeat(np.arange(n_f), 2),
        "bolo": bolo,
        "prad": sb2._interp_1d_safe(sum_t, root["summary/power_radiated"][:], t_grid),
        "sxr_u": sxr_u,
        "sxr_l": sxr_l,
    }


def _bundle_from(fr: dict, *, ro_bolo: np.ndarray, ro_scale: float = 0.95) -> dict:
    truth = {
        "thomson_scattering-t_e": fr["te"],
        "thomson_scattering-n_e": fr["ne"],
        "summary-ip": fr["ip"],
        "summary-power_nbi": fr["pnbi"],
        "interferometer-n_e_line": fr["ne_line"],
    }
    rollout = {
        "thomson_scattering-t_e": fr["te"] * ro_scale,
        "thomson_scattering-n_e": fr["ne"] * 1.03,
        "summary-ip": fr["ip"] * 0.99,
        "summary-power_nbi": fr["pnbi"],
        "interferometer-n_e_line": fr["ne_line"],
    }
    return {
        "shot_data": [
            {
                "shot": 28308,
                "n_frames": fr["n_f"],
                "k0": 20,
                "dec": {
                    "slow": {"truth": truth, "rollout": rollout, "frame_idx": {"summary-ip": fr["frame_idx_ip"]}},
                    "v4_tier1": {
                        "bolometer": {
                            "truth_power": fr["bolo"],
                            "rollout_power": ro_bolo,
                            "truth_total": fr["prad"],
                            "rollout_total": fr["prad"] * 0.92,
                        }
                    },
                    "fastts": {
                        "sxr_upper": {"rollout": fr["sxr_u"] * 0.95},
                        "sxr_lower": {"rollout": fr["sxr_l"] * 0.95},
                    },
                },
            }
        ]
    }


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------


def test_cpu_only_env_enforced() -> None:
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    assert os.environ.get("JAX_PLATFORMS") == "cpu"


def test_install_matrix_honest_statuses() -> None:
    mat = sb2.probe_install_matrix()
    expected_keys = {
        "profiletools", "gptools", "disruption_py", "tomotok", "torax",
        "cherab_raysect", "calcam", "indica", "aurorafusion", "ascot5",
    }
    assert expected_keys.issubset(mat.keys())
    assert mat["disruption_py"]["status"] == "installed_and_verified"
    assert mat["tomotok"]["status"] == "installed_and_verified"
    assert mat["profiletools"]["status"] == "blocked_legacy_py2_scipy"
    assert "no CHERAB plasma emission model runs" in mat["cherab_raysect"]["notes"]


def test_slow_signal_to_frames_decoder_layout() -> None:
    n_f, spf = 5, 3
    # (2 channels, T) channel-first; frame f sample s = 10*f + s on channel 0
    t = np.arange(n_f * spf)
    arr = np.stack([10.0 * (t // spf) + (t % spf), -np.ones(n_f * spf)])
    out = sb2.slow_signal_to_frames(arr, n_f, n_channels=2)
    assert out.shape == (n_f, 2)
    np.testing.assert_allclose(out[:, 0], 10.0 * np.arange(n_f) + 1.0)
    np.testing.assert_allclose(out[:, 1], -1.0)
    # frame_idx grouping and a scalar signal as 1D (T,)
    fi = np.repeat(np.arange(n_f), spf)
    np.testing.assert_allclose(sb2.slow_signal_to_frames(arr[0], n_f, n_channels=1, frame_idx=fi)[:, 0], out[:, 0])
    # A frame-first array is rejected when its leading axis is not the channel count
    with pytest.raises(ValueError, match="channels first"):
        sb2.slow_signal_to_frames(np.zeros((113, 120)), 113, n_channels=120)
    with pytest.raises(ValueError, match="not divisible"):
        sb2.slow_signal_to_frames(np.zeros((2, 11)), 5, n_channels=2)


def test_thomson_core_trace_matches_hero_definition() -> None:
    rng = np.random.default_rng(1)
    arr = rng.uniform(0.0, 1000.0, size=(7, 120))
    arr[3, :] = np.nan
    arr[4, 40:60] = np.nan
    out = sb2.thomson_core_trace(arr)
    for f in (0, 1, 4):
        row = arr[f, 35:85]
        assert math.isclose(out[f], float(np.nanpercentile(row, 90.0)))
    assert np.isnan(out[3])


def test_gibbs_warped_gp_pedestal_and_core_symmetry() -> None:
    rho = np.linspace(0.0, 1.0, 65)
    u = sb2.gibbs_radial_warp(rho)
    assert math.isclose(float(u[0]), 0.0, abs_tol=1e-9)
    assert math.isclose(float(u[-1]), 1.0, abs_tol=1e-9)
    assert np.all(np.diff(u) > 0.0)

    rng = np.random.default_rng(42)
    rho_obs = np.linspace(0.02, 0.99, 55)
    te_true = 1000.0 * (1.0 - 0.35 * rho_obs**2) * 0.5 * (1.0 - np.tanh((rho_obs - 0.90) / 0.04)) + 40.0
    fit = sb2.fit_nonstationary_radial_gp(rho_obs, te_true + rng.normal(0.0, 15.0, rho_obs.shape), rho, random_state=0)
    assert abs(float(fit["dln_drho"][0])) < 0.8
    assert abs(float(fit["mean"][0]) - 1040.0) < 80.0


@pytest.mark.parametrize(
    ("label", "profile", "pedestal"),
    [
        ("parabola", lambda r: 800.0 * (1.0 - r**2) + 20.0, False),
        ("parabola_sq", lambda r: 800.0 * (1.0 - r**2) ** 2 + 20.0, False),
        ("tanh_pedestal", lambda r: 1000.0 * (1.0 - 0.35 * r**2) * 0.5 * (1.0 - np.tanh((r - 0.90) / 0.04)) + 40.0, True),
        ("core_plus_pedestal", lambda r: 600.0 * (1.0 - r**2) + 200.0 * (1.0 - np.tanh((r - 0.92) / 0.03)) + 30.0, True),
    ],
)
def test_pedestal_indicator_discriminates(label: str, profile, pedestal: bool) -> None:
    """The old a/L comparison called a plain parabola 'pedestal steeper than core'."""
    rho = np.linspace(0.0, 1.0, 65)
    rho_obs = np.linspace(0.02, 0.99, 55)
    te = profile(rho_obs) + np.random.default_rng(0).normal(0.0, 15.0, rho_obs.shape)
    fit = sb2.fit_nonstationary_radial_gp(rho_obs, te, rho, random_state=0)
    ratio = sb2.edge_to_core_gradient_ratio(rho, np.maximum(fit["mean"], 0.0))
    assert ratio is not None
    assert (ratio > sb2.PEDESTAL_GRADIENT_RATIO_MIN) is pedestal, f"{label}: ratio={ratio:.2f}"
    if not pedestal:
        # a/L still grows toward the edge for the no-pedestal profiles: not a pedestal test
        core = np.median(fit["dln_drho"][(rho >= 0.25) & (rho <= 0.70)])
        edge = np.median(fit["dln_drho"][(rho >= 0.85) & (rho <= 0.96)])
        assert edge > core


def test_w_th_0d_pair_uses_same_ti_source() -> None:
    te = np.full(4, 1000.0)
    ne = np.full(4, 3e19)
    vol = np.full(4, 8.0)
    ti_gt = np.array([np.nan, 500.0, 500.0, np.nan])
    ti_ro = np.array([800.0, 500.0, np.nan, np.nan])
    w_gt, w_ro, meas = sb2.w_th_0d_pair(te, ne, ti_gt, te, ne, ti_ro, vol, 0.4)
    np.testing.assert_array_equal(meas, [False, True, False, False])
    # Identical T_e/n_e and a shared T_i source give identical energies on every frame
    np.testing.assert_allclose(w_gt, w_ro)


def test_precursor_window_excludes_context_frames() -> None:
    t = np.arange(40) * 0.005
    k0 = 20
    t_cq = float(t[24])  # pre-quench window [t_cq - 50 ms, t_cq + 10 ms] starts at frame 14 < k0
    gt = np.linspace(1000.0, 200.0, 40)
    ro = gt.copy()
    ro[k0:] = 600.0  # rollout flat after k0: no collapse predicted
    res = sb2.disruption_precursor_metrics(t, k0, t_cq, gt_te=gt, ro_te=ro)
    assert res["n_precursor_frames"] == 7  # frames 20..26 only
    # Only the flat post-k0 rollout frames count, so the context copy cannot create correlation
    assert res["tq_te_precursor_pearson_r"] in (None, 0.0)


def test_disruption_py_greenwald_exact_formula() -> None:
    _, _, MastPhysicsMethods, _, _ = sb2._import_disruption_py()
    t = np.linspace(0.1, 0.4, 16)
    n_g_expected = 1.0 / (math.pi * 0.25) * 1.0e20
    res = MastPhysicsMethods._get_densities(
        t, np.full_like(t, 0.5 * n_g_expected), t, np.full_like(t, 1.0e6), t, np.full_like(t, 0.5), t
    )
    assert np.allclose(res["greenwald_fraction"], 0.5, rtol=1e-6)


# ---------------------------------------------------------------------------
# Real FAIR-MAST L2 data
# ---------------------------------------------------------------------------


@needs_28308
def test_tomotok_mfr_phantom_on_real_mast_chords() -> None:
    compute_iso_dmats, sparse_line, RegularGrid, _ = sb2._import_tomotok()
    root = zarr.open(str(LEVEL2_28308), mode="r")
    bolo_geo = sb2._load_real_mast_bolo_geometry(root)
    assert bolo_geo["n_poloidal_live"] >= 10

    wr = np.asarray(root["wall/limiter_r"][:], dtype=np.float64)
    wz = np.asarray(root["wall/limiter_z"][:], dtype=np.float64)
    eq = root["equilibrium"]
    ie = int(np.argmin(np.abs(eq["time"][:] - 0.25)))
    lr, lz = eq["lcfs_r"][:, ie], eq["lcfs_z"][:, ie]
    ml = np.isfinite(lr) & np.isfinite(lz)

    grid = RegularGrid(20, 30, (0.18, 1.92), (-1.85, 1.85))
    wall_mask = grid.is_inside(wr, wz)
    wall_flat = wall_mask.ravel()
    lcfs_flat = grid.is_inside(lr[ml], lz[ml]).ravel()
    gmat_wall = sparse_line(bolo_geo["starts_xyz"], bolo_geo["ends_xyz"], grid, step=3e-3, rmin=0.19)[:, wall_flat].tocsr()
    dmats = compute_iso_dmats(grid, derivatives=[1, 2], mask=wall_mask)

    RR, ZZ = grid.center_mesh
    r0, z0 = float(eq["magnetic_axis_r"][ie]), float(eq["magnetic_axis_z"][ie])
    eps_true = 1.0e5 * np.exp(-(((RR - r0) / 0.30) ** 2 + ((ZZ - z0) / 0.45) ** 2))
    eps_true[~lcfs_flat.reshape(grid.shape)] = 0.0
    inv = sb2.run_tomotok_mfr_inversion(gmat_wall @ eps_true.ravel()[wall_flat], gmat_wall, dmats, grid, wall_flat, lcfs_flat)
    assert inv["valid"] is True
    assert inv["rel_forward_residual"] < 0.08
    assert inv["negative_emissivity_frac"] < 0.05
    assert inv["quality_ok"] is True


@needs_28308
def test_mast_cocos11_eqdsk_builder_accuracy() -> None:
    eq = zarr.open(str(LEVEL2_28308), mode="r")["equilibrium"]
    idx = int(np.argmin(np.abs(eq["time"][:] - 0.25)))
    eqd = sb2.build_mast_cocos11_eqdsk(eq, idx)
    assert eqd["psibdry"] > eqd["psimag"]
    assert eqd["bcentre"] > 0.0 and eqd["cplasma"] > 0.0
    assert np.all(eqd["fpol"] > 0.0) and np.all(eqd["qpsi"] > 0.0)
    assert eqd["psi"].shape == (eqd["nx"], eqd["nz"])
    pn = np.asarray(eq["psi_norm"][:], dtype=np.float64)
    q95_comp = float(np.interp(0.95, pn, eqd["qpsi"]))
    assert abs(q95_comp - float(eq["q95"][idx])) / float(eq["q95"][idx]) < 0.05


@needs_28308
def test_l2_on_missing_array_is_nan_not_error() -> None:
    root = zarr.open(str(LEVEL2_28308), mode="r")
    t = np.linspace(0.1, 0.3, 5)
    assert np.isnan(sb2._l2_on(root, "summary/not_a_signal", t)).all()
    assert np.isfinite(sb2._l2_on(root, "summary/ip", t)).all()


@needs_28308
def test_interferometer_chord_length_and_greenwald_match_disruption_py(tmp_path: Path) -> None:
    """Decoded n_e_line is line-integrated: after division by the L2 chord length, the GT
    Greenwald fraction must match DisruptionPy's own line-averaged value."""
    root = zarr.open(str(LEVEL2_28308), mode="r")
    fr = _l2_frames_28308()
    chord = sb2.interferometer_chord_length_m(root, fr["t_grid"])
    assert 4.5 < float(np.nanmedian(chord)) < 6.5  # 5.2 m measured 2026-12-07

    torch.save(_bundle_from(fr, ro_bolo=fr["bolo"]), tmp_path / "b.pt")
    _, ctxs = sb2._load_input_shots(tmp_path / "b.pt", level2_dir=LEVEL2_DIR, cache_dir=CACHE_DIR)
    g2 = sb2.run_gate2_disruption_invariants(ctxs[0])
    fgw = g2["greenwald_fraction"]
    assert fgw["greenwald_limit_comparable"] is True
    assert fgw["adds_information_beyond_density_trace"] is True
    dp_max = g2["disruption_py_l2_baseline"]["disruption_py_l2_f_GW_line_max"]
    assert abs(fgw["gt_f_GW_max"] - dp_max) / dp_max < 0.10


@needs_28308
def test_frame_first_thomson_layout_rejected(tmp_path: Path) -> None:
    """(n_frames, 120) is not what the decoder emits; it must fail loudly, not run on garbage."""
    fr = _l2_frames_28308()
    bundle = _bundle_from(fr, ro_bolo=fr["bolo"])
    dec_slow = bundle["shot_data"][0]["dec"]["slow"]
    dec_slow["truth"]["thomson_scattering-t_e"] = fr["te"].T
    dec_slow["rollout"]["thomson_scattering-t_e"] = fr["te"].T
    torch.save(bundle, tmp_path / "bad.pt")
    with pytest.raises(ValueError, match="channels first"):
        sb2._load_input_shots(tmp_path / "bad.pt", level2_dir=LEVEL2_DIR, cache_dir=CACHE_DIR)


@needs_28308
def test_full_multichord_real_decoder_layout_and_directory_input(tmp_path: Path) -> None:
    """Real decoder layouts end to end, plus directory auto-discovery. The tomography
    comparison must separate a rescaled rollout from a spatially wrong one."""
    fr = _l2_frames_28308()
    out_dir = tmp_path / "mock_v4_eval_dir"
    out_dir.mkdir()
    torch.save(_bundle_from(fr, ro_bolo=fr["bolo"] * 0.92), out_dir / "decoded_rollouts.pt")

    rep = sb2.evaluate_bundle(out_dir, n_sample_frames=2, skip_torax=True)
    s28 = rep["shots"]["28308"]
    g1 = s28["gate1_kinetic_profiles"]
    assert g1["rollout_spatial_mode"] == "1d_full_radial_profile"
    assert g1["rollout_radial_1d"]["n_valid_slices"] == 2
    assert g1["interpretive_0d_gt_vs_rollout"]["available"] is True
    assert s28["gate2_disruption_invariants"]["ip_source"] == "rollout_magnetics_slow"
    g3 = s28["gate3_tomotok_tomography"]
    assert g3["rollout_tomo_mode"] == "full_multichord_gt_vs_rollout"
    r_scaled = g3["bolometer"]["mean_2d_emissivity_pearson_r"]
    assert r_scaled > 0.99
    assert g3["sxr_horizontal_upper_lower"]["mean_2d_emissivity_pearson_r"] > 0.95
    assert g3["sxr_horizontal_upper_lower"]["emissivity_is_relative"] is True
    rc = s28["gate5_raytracing_and_adapters"]["raysect_wall_chord_check"]
    assert rc["cherab_used"] is False and rc["evaluates_rollout"] is False
    assert rc["tomotok_selfconsistency_pearson_r"] > 0.95
    # tomotok in-wall chord length agrees with the raysect wall hit within one pixel (7 x 10 cm)
    assert rc["tomotok_inwall_length_vs_wall_hit_max_abs_diff_m"] < 0.07

    # Spatially wrong rollout: live poloidal chords in reversed order
    live = sb2._load_real_mast_bolo_geometry(zarr.open(str(LEVEL2_28308), mode="r"))["live_indices"]
    wrong = fr["bolo"].copy()
    wrong[:, live] = fr["bolo"][:, live[::-1]]
    wrong_dir = tmp_path / "wrong"
    wrong_dir.mkdir()
    torch.save(_bundle_from(fr, ro_bolo=wrong), wrong_dir / "decoded_rollouts.pt")
    rep_w = sb2.evaluate_bundle(wrong_dir, n_sample_frames=2, skip_torax=True)
    r_wrong = rep_w["shots"]["28308"]["gate3_tomotok_tomography"]["bolometer"]["mean_2d_emissivity_pearson_r"]
    assert r_wrong < r_scaled - 0.1


@pytest.mark.skipif(
    not ((LEVEL2_DIR / f"{SHOT_TCQ_NONE}.zarr").exists() and (CACHE_DIR / f"{SHOT_TCQ_NONE}.pt").exists()),
    reason=f"shot {SHOT_TCQ_NONE} L2 or cache not on disk",
)
def test_normal_termination_with_null_t_cq_runs(tmp_path: Path) -> None:
    term = _cache(SHOT_TCQ_NONE)["termination"]
    assert term["t_cq_s"] is None and term["regime"] == "normal_termination"
    torch.save({"shot_data": [{"shot": SHOT_TCQ_NONE, "k0": 20}]}, tmp_path / "b.pt")
    rep = sb2.evaluate_bundle(tmp_path / "b.pt", n_sample_frames=2, skip_torax=True)
    sr = rep["shots"][str(SHOT_TCQ_NONE)]
    assert sr["disrupted"] is False
    assert sr["t_plasma_end_s"] == pytest.approx(round(term["t_zero_s"], 4), abs=1e-4)
    assert sr["gate2_disruption_invariants"]["disruption_precursor"]["applicable"] is False
    # 11820 has no Thomson group: gates that need it skip instead of crashing
    assert "thomson_scattering" in sr["missing_l2_groups"]
    assert sr["gate4_torax_transport"]["status"] == "skipped_missing_l2_groups"
    assert sr["gate1_kinetic_profiles"]["gt_radial_1d"]["n_valid_slices"] == 0


@pytest.mark.skipif(not BUNDLE_3K.exists(), reason="/tmp/raw_final_3k_bundle.pt not present")
def test_raw_final_3k_bundle_smoke_skip_torax(tmp_path: Path) -> None:
    out_json = tmp_path / "simbench_v2_3k.json"
    sb2.main(["--input", str(BUNDLE_3K), "--tomo-frames", "2", "--skip-torax", "--out-json", str(out_json)])
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert set(data["shots"].keys()) == {"28308", "29807"}
    for sh in ("28308", "29807"):
        sr = data["shots"][sh]
        assert sr["disrupted"] is True
        assert sr["gate1_kinetic_profiles"]["interpretive_0d_gt_vs_rollout"]["derived_from_core_traces"] is True
        fgw = sr["gate2_disruption_invariants"]["greenwald_fraction"]
        # 0D bundle: Thomson core density, so no Greenwald-limit statistics
        assert fgw["available"] is True and fgw["greenwald_limit_comparable"] is False
        assert fgw["gt_f_GW_max"] is None and fgw["gt_f_GW_gt_1_rate"] is None
        assert sr["gate2_disruption_invariants"]["radiated_power_fraction"]["available"] is True
        assert sr["gate3_tomotok_tomography"]["bolometer"]["gt_mfr"]["n_frames_inverted"] >= 2
        assert sr["gate5_raytracing_and_adapters"]["raysect_wall_chord_check"]["status"] == "completed"
        assert sr["gate5_raytracing_and_adapters"]["indica_los_transform"]["status"] == "smoke_test_los_constructed"


@needs_28308
@pytest.mark.skipif(not BUNDLE_3K.exists(), reason="/tmp/raw_final_3k_bundle.pt not present")
def test_torax_flattop_window_and_sanity_gate() -> None:
    pytest.importorskip("torax")
    _, ctxs = sb2._load_input_shots(BUNDLE_3K, level2_dir=LEVEL2_DIR, cache_dir=CACHE_DIR, shots_filter={28308})
    ctx = ctxs[0]
    win = sb2.flattop_window(ctx)
    assert win["valid"] and win["t_start_s"] > float(ctx["t_grid"][ctx["k0"]])
    g4 = sb2.run_gate4_torax_transport(ctx)
    assert g4["status"] == "completed"
    assert g4["window_s"][0] >= round(win["t_start_s"], 4) - 1e-9
    eqv = g4["eqdsk_cocos11_verification"]
    assert abs(eqv["volume_torax_m3"] - eqv["volume_efit_at_lsf_m3"]) / eqv["volume_efit_at_lsf_m3"] < 0.05
    assert abs(eqv["Ip_torax_at_efit_t_ka"] - eqv["Ip_efit_ka"]) / eqv["Ip_efit_ka"] < 0.03
    assert set(g4["sanity_checks"]) >= {"W_th_le_W_mhd", "te0_within_factor"}
    assert (g4["head_to_head"] is None) is (not g4["baseline_valid"])
