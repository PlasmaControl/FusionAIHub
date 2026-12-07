#!/usr/bin/env python3
"""CPU-only unit tests for the IGNITE-MAST Counterfactual Actuator Perturbation Study."""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts" / "mast"), str(REPO_ROOT / "scripts" / "mast" / "paper_figures")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import run_counterfactual_actuators as cf  # noqa: E402
import fig8_counterfactual_actuators as fig8  # noqa: E402
from tokamak_foundation_model.ignite.mast import tasks  # noqa: E402
from tokamak_foundation_model.ignite.mast.v4 import actuators_v4, fpp_v4  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Schema, Index Mapping & Split Integrity
# ---------------------------------------------------------------------------


def test_actuator_index_mapping_v4_64_and_fpp_76() -> None:
    """Verify exact index alignment across both 64-ch (299M) and 76-ch (951M FPP) actuator schemas."""
    names64 = actuators_v4.ACTUATOR_FLAT_CHANNEL_NAMES_V4
    names76 = fpp_v4.ACTUATOR_FLAT_CHANNEL_NAMES_V4_FPP
    assert len(names64) == 64
    assert len(names76) == 76
    assert names76[:64] == names64

    # Spot-check every named index constant
    assert names76[cf.NBI_SS_SUM_IDX] == "anb/ss_sum_power:ss_sum_power"
    assert names76[cf.NBI_SW_SUM_IDX] == "anb/sw_sum_power:sw_sum_power"
    assert names76[cf.NBI_TOT_SUM_IDX] == "anb/tot_sum_power:tot_sum_power"
    assert names76[cf.NBI_SUMMARY_W_IDX] == "summary/power_nbi:power_nbi"
    assert names76[cf.GAS_INBOARD_IDX] == "gas_injection/inboard_total:inboard_total"
    assert names76[cf.GAS_OUTBOARD_IDX] == "gas_injection/outboard_total:outboard_total"
    assert names76[cf.GAS_TOTAL_INJECTED_IDX] == "gas_injection/total_injected:total_injected"
    assert all(names76[i].startswith("gas_injection/valve_voltage:") for i in cf.GAS_VALVE_INDICES)
    assert names76[cf.PF_P1_IDX] == "pf_active/coil_voltage:P1"
    assert names76[cf.PF_P2_IDX] == "pf_active/coil_voltage:P2"
    assert names76[cf.PF_P4_IDX] == "pf_active/coil_voltage:P4"
    assert names76[cf.PF_P5_IDX] == "pf_active/coil_voltage:P5"
    assert names76[cf.IP_REF_IDX] == "pulse_schedule/i_plasma:i_plasma"
    assert names76[cf.NE_REF_IDX] == "pulse_schedule/n_e_line:n_e_line"
    assert names76[cf.Z_REF_IDX] == "pulse_schedule/z_ref:z_ref"
    assert all(names76[i].startswith("aga/") for i in cf.GAS_AGA_INDICES)
    assert names76[cf.GAS_AGA_OUTBOARD_IDX] == "aga/outboard_total:outboard_total"

    # Protected channels must never appear in external command lists
    assert set(cf.EXTERNAL_COMMAND_INDICES_64).isdisjoint(cf.PROTECTED_INDICES)
    assert set(cf.EXTERNAL_COMMAND_INDICES_76).isdisjoint(cf.PROTECTED_INDICES)
    assert 59 in cf.CORRUPTED_STATS_INDICES and 60 in cf.CORRUPTED_STATS_INDICES
    assert 54 in cf.MEASURED_PROXY_INDICES and 55 in cf.MEASURED_PROXY_INDICES

    # Load live JSON stats for both models
    st64 = cf.UnifiedActuatorStats.load_for_dim(64)
    st76 = cf.UnifiedActuatorStats.load_for_dim(76)
    assert st64.dim == 64 and not st64.is_fpp and tuple(st64.channel_names) == names64
    assert st76.dim == 76 and st76.is_fpp and tuple(st76.channel_names) == names76


def test_default_shots_strictly_val_report_zero_leakage() -> None:
    """All default counterfactual shots must lie strictly in val_report with 0 overlap elsewhere."""
    vr = set(int(s) for s in tasks.split_shots("val_report"))
    vs = set(int(s) for s in tasks.split_shots("val_select"))
    tr = set(int(s) for s in tasks.split_shots("train"))
    te = set(int(s) for s in tasks.split_shots("test"))

    for sh in cf.DEFAULT_COUNTERFACTUAL_SHOTS:
        assert sh in vr, f"Shot #{sh} is not in val_report"
        assert sh not in vs, f"Shot #{sh} overlaps val_select"
        assert sh not in tr, f"Shot #{sh} overlaps train"
        assert sh not in te, f"Shot #{sh} overlaps sealed test"


# ---------------------------------------------------------------------------
# 2. Conditioning Leakage, Protected Channels & Physical Clamping on Real Cache
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("d_act,cache_dir", [
    (64, cf.DEFAULT_V4_CACHE_DIR),
    (76, cf.DEFAULT_FPP_CACHE_DIR),
])
def test_zero_conditioning_leakage_and_protected_channels_real_shots(d_act: int, cache_dir: Path) -> None:
    """Every counterfactual arm must keep t < k0 bit-for-bit identical and never edit protected channels."""
    st = cf.UnifiedActuatorStats.load_for_dim(d_act)
    k0 = 20
    for sh in (27490, 28241):
        pt_file = cache_dir / f"{sh}.pt"
        if not pt_file.is_file():
            pytest.skip(f"Missing cache file {pt_file}")
        entry = torch.load(pt_file, map_location="cpu", weights_only=False)
        n_f = int(entry.get("n_live", entry["actuators"].shape[0]))
        acts = entry["actuators"][:n_f].float()
        phase_id = entry["phase_id"][:n_f].cpu().numpy() if "phase_id" in entry else None
        assert acts.shape == (n_f, 2 * d_act)

        for arm in ("baseline", "noise_floor_ctrl", *cf.ALL_INTERVENTION_ARMS):
            ed, meta = cf.apply_counterfactual_actuators(acts, arm, st, k0=k0, phase_id=phase_id)
            assert ed.shape == acts.shape
            assert torch.isfinite(ed).all(), f"Non-finite values in {arm} (d_act={d_act}, shot={sh})"
            # Strict conditioning-window invariance
            assert torch.equal(ed[:k0], acts[:k0]), f"Conditioning leakage in {arm} (shot={sh})"
            # Protected proxy & corrupted channels untouched everywhere
            for p_idx in cf.PROTECTED_INDICES:
                if p_idx < d_act:
                    assert torch.equal(ed[:, p_idx], acts[:, p_idx])
                    assert torch.equal(ed[:, p_idx + d_act], acts[:, p_idx + d_act])
            # All edited future z-values safely within [-Z_SAFE_CLAMP, +Z_SAFE_CLAMP]
            for e_idx in meta["edited_channels"]:
                z_col = ed[k0:, e_idx]
                assert float(z_col.abs().max()) <= cf.Z_SAFE_CLAMP + 1e-4


def test_nbi_conservation_clamping_and_dose_sweep_single_beam() -> None:
    """Verify beam conservation, hardware clamping, and monotonicity on single-beam Shot #27490."""
    pt_file = cf.DEFAULT_FPP_CACHE_DIR / "27490.pt"
    if not pt_file.is_file():
        pytest.skip("Shot #27490 FPP cache unavailable")
    st = cf.UnifiedActuatorStats.load_for_dim(76)
    entry = torch.load(pt_file, map_location="cpu", weights_only=False)
    n_f = int(entry["n_live"])
    acts = entry["actuators"][:n_f].float()
    k0 = 20

    base_tr = cf.extract_actuator_summary_traces(acts, st)
    ed_cut, _ = cf.apply_counterfactual_actuators(acts, "nbi_cut", st, k0=k0)
    cut_tr = cf.extract_actuator_summary_traces(ed_cut, st)
    ed_bst, _ = cf.apply_counterfactual_actuators(acts, "nbi_boost", st, k0=k0)
    bst_tr = cf.extract_actuator_summary_traces(ed_bst, st)

    # Cut drives future NBI to 0.0 MW
    assert np.nanmax(np.abs(cut_tr["nbi_mw"][k0:])) < 1e-3
    # Boost activates SW beam on 1-beam shot, respects hardware caps, and conserves P_ss + P_sw == P_tot
    assert np.nanmax(bst_tr["nbi_ss_mw"][k0:]) <= cf.PHYS_CLAMP_BOUNDS[0][1] + 1e-3
    assert np.nanmax(bst_tr["nbi_sw_mw"][k0:]) <= cf.PHYS_CLAMP_BOUNDS[1][1] + 1e-3
    assert np.nanmax(bst_tr["nbi_mw"][k0:]) <= cf.PHYS_CLAMP_BOUNDS[2][1] + 1e-3
    assert float(np.nanmean(bst_tr["nbi_sw_mw"][k0:90])) > 1.0, "Second beam SW should activate on 2x boost"
    diff_cons = np.abs(
        np.nan_to_num(bst_tr["nbi_ss_mw"][k0:], nan=0.0)
        + np.nan_to_num(bst_tr["nbi_sw_mw"][k0:], nan=0.0)
        - bst_tr["nbi_mw"][k0:]
    )
    assert float(np.nanmax(diff_cons)) < 0.05

    # Strict monotonic ordering across 5-point dose-response sweep
    means = []
    for fac in (0.0, 0.5, 1.0, 1.5, 2.0):
        ed_f, _ = cf.apply_counterfactual_actuators(acts, "nbi_scale", st, k0=k0, nbi_scale=fac)
        tr_f = cf.extract_actuator_summary_traces(ed_f, st)
        means.append(float(np.nanmean(tr_f["nbi_mw"][k0:90])))
    assert all(means[i] < means[i + 1] for i in range(len(means) - 1)), f"Non-monotonic sweep: {means}"
    assert float(np.nanmean(cut_tr["nbi_mw"][k0:])) < float(np.nanmean(base_tr["nbi_mw"][k0:])) < float(np.nanmean(bst_tr["nbi_mw"][k0:]))


def test_pf_shaping_gas_monotonicity_and_early_ramp_on_28241() -> None:
    """Verify PF bounds, cumulative gas monotonicity + AGA asinh, and ramp-down time shift on #28241."""
    pt_file = cf.DEFAULT_FPP_CACHE_DIR / "28241.pt"
    if not pt_file.is_file():
        pytest.skip("Shot #28241 FPP cache unavailable")
    st = cf.UnifiedActuatorStats.load_for_dim(76)
    entry = torch.load(pt_file, map_location="cpu", weights_only=False)
    n_f = int(entry["n_live"])
    acts = entry["actuators"][:n_f].float()
    phase_id = entry["phase_id"][:n_f].cpu().numpy()
    k0 = 20

    base_tr = cf.extract_actuator_summary_traces(acts, st)

    # PF shaping: -25% < Base < +25% and within empirical Volt/Amp clamps
    ed_dn, _ = cf.apply_counterfactual_actuators(acts, "pf_drive_down", st, k0=k0)
    ed_up, _ = cf.apply_counterfactual_actuators(acts, "pf_drive_up", st, k0=k0)
    dn_tr = cf.extract_actuator_summary_traces(ed_dn, st)
    up_tr = cf.extract_actuator_summary_traces(ed_up, st)
    assert float(np.nanmean(dn_tr["ip_ref_ka"][k0 + 4 :])) < float(np.nanmean(base_tr["ip_ref_ka"][k0 + 4 :])) < float(np.nanmean(up_tr["ip_ref_ka"][k0 + 4 :]))
    assert np.nanmin(up_tr["p1_v"][k0:]) >= cf.PHYS_CLAMP_BOUNDS[41][0] - 1.0
    assert np.nanmax(up_tr["p1_v"][k0:]) <= cf.PHYS_CLAMP_BOUNDS[41][1] + 1.0

    # Gas fueling: gas_cut holds cumulative total_injected flat at k0-1 (never drops backward!)
    ed_gcut, _ = cf.apply_counterfactual_actuators(acts, "gas_cut", st, k0=k0)
    ed_gbst, _ = cf.apply_counterfactual_actuators(acts, "gas_boost", st, k0=k0)
    gcut_tr = cf.extract_actuator_summary_traces(ed_gcut, st)
    gbst_tr = cf.extract_actuator_summary_traces(ed_gbst, st)
    anchor_tot = float(base_tr["gas_tot_e21"][k0 - 1])
    assert np.allclose(gcut_tr["gas_tot_e21"][k0:], anchor_tot, atol=1e-2)
    assert np.nanmax(np.abs(gcut_tr["gas_outb_e21"][k0:])) < 1e-3
    assert np.nanmax(np.abs(gcut_tr["aga_outb_asinh"][k0:])) < 1e-3
    assert float(np.nanmean(gbst_tr["gas_tot_e21"][k0:])) > float(np.nanmean(base_tr["gas_tot_e21"][k0:]))
    assert float(np.nanmean(gbst_tr["aga_outb_asinh"][k0:])) > float(np.nanmean(base_tr["aga_outb_asinh"][k0:]))
    assert np.nanmax(gbst_tr["aga_outb_asinh"][k0:]) <= cf.AGA_ASINH_BOUNDS[1] + 1e-3

    # Early Ramp-Down vs Extended Flattop on normal_termination #28241
    f_ramp = cf.detect_ramp_down_frame(acts, st, k0=k0, phase_id=phase_id)
    assert 80 <= f_ramp <= 105
    ed_early, m_early = cf.apply_counterfactual_actuators(acts, "early_ramp_down", st, k0=k0, phase_id=phase_id)
    ed_ext, m_ext = cf.apply_counterfactual_actuators(acts, "extended_flattop", st, k0=k0, phase_id=phase_id)
    early_tr = cf.extract_actuator_summary_traces(ed_early, st)
    ext_tr = cf.extract_actuator_summary_traces(ed_ext, st)

    # Early ramp-down flips P1 > 0 and drops Ip_ref earlier than baseline
    first_pos_base = int(np.flatnonzero((np.arange(n_f) >= k0 + 20) & (base_tr["p1_v"] > 200.0))[0])
    first_pos_early = int(np.flatnonzero((np.arange(n_f) >= k0 + 20) & (early_tr["p1_v"] > 200.0))[0])
    assert first_pos_early <= first_pos_base - 15, f"Expected P1 reversal >=75ms early: {first_pos_early} vs {first_pos_base}"
    assert m_early["shift_ms"] >= 75.0
    # Extended flattop keeps P1 strongly negative & NBI high through the final frames
    assert float(np.nanmean(ext_tr["p1_v"][-10:])) < -400.0
    assert float(np.nanmean(ext_tr["nbi_mw"][-10:])) > 2.5


# ---------------------------------------------------------------------------
# 3. Quantitative Scoring, Merge & Figure 8 End-to-End CPU Rendering
# ---------------------------------------------------------------------------


def _make_synthetic_bundle(is_fpp: bool, *, seed: int = 0) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    k0, n_f, k_seeds = 20, 110, 4
    t_idx = np.arange(n_f, dtype=np.float64)
    shots_out: dict[int, dict[str, object]] = {}

    R = np.linspace(0.2, 1.5, 32, dtype=np.float32)
    Z = np.linspace(-1.0, 1.0, 32, dtype=np.float32)
    Rg, Zg = np.meshgrid(R, Z)
    theta = np.linspace(0, 2 * math.pi, 40)
    wall_r = (0.85 + 0.55 * np.cos(theta)).astype(np.float32)
    wall_z = (0.90 * np.sin(theta)).astype(np.float32)

    for sh in (27490, 28241):
        arms: dict[str, dict[str, object]] = {}
        ramp_mask = np.clip((t_idx - k0) / 10.0, 0.0, 1.0)
        for arm in ("baseline", "noise_floor_ctrl", *cf.ALL_INTERVENTION_ARMS):
            nbi_mult = 0.0 if arm == "nbi_cut" else (2.0 if arm == "nbi_boost" else 1.0)
            pf_mult = 0.75 if arm == "pf_drive_down" else (1.25 if arm == "pf_drive_up" else 1.0)
            gas_mult = 0.0 if arm == "gas_cut" else (2.5 if arm == "gas_boost" else 1.0)
            eos_shift_f = -24 if arm == "early_ramp_down" else (+20 if arm == "extended_flattop" else 0)

            base_te = 800.0 + 150.0 * ramp_mask
            base_ip = 580.0 * np.where(t_idx < 95 + eos_shift_f, 1.0, np.maximum(0.1, 1.0 - (t_idx - (95 + eos_shift_f)) / 12.0))
            base_ne = 3.5 + 1.0 * ramp_mask
            base_sxr = 1.2 + 0.5 * ramp_mask
            base_mir = -1.5 + 0.4 * ramp_mask
            base_da = 0.8 + 0.4 * ramp_mask
            base_bolo = 0.6 + 0.3 * ramp_mask
            base_cam = 0.5 * np.where(t_idx < 95 + eos_shift_f, 1.0, 0.15)

            d_te = (-300.0 if arm == "nbi_cut" else (+220.0 if arm == "nbi_boost" else (-180.0 if arm == "early_ramp_down" else (+120.0 if arm == "extended_flattop" else 0.0)))) * ramp_mask
            d_ip = (-130.0 if arm == "pf_drive_down" else (+130.0 if arm == "pf_drive_up" else 0.0)) * ramp_mask
            d_ne = (-1.1 if arm == "gas_cut" else (+1.4 if arm == "gas_boost" else 0.0)) * ramp_mask
            d_sxr = (-0.55 if arm == "nbi_cut" else (+0.45 if arm == "nbi_boost" else 0.0)) * ramp_mask
            d_mir = (-0.35 if arm == "nbi_cut" else (+0.30 if arm == "nbi_boost" else 0.0)) * ramp_mask
            d_da = (-0.30 if arm == "gas_cut" else (+0.55 if arm == "gas_boost" else 0.0)) * ramp_mask
            d_bolo = (-0.25 if arm in ("nbi_cut", "gas_cut") else (+0.30 if arm in ("nbi_boost", "gas_boost") else 0.0)) * ramp_mask
            d_edge = (-0.15 if arm == "gas_cut" else (+0.22 if arm == "gas_boost" else 0.0)) * ramp_mask

            def _noisy(vec: np.ndarray, sig: float) -> np.ndarray:
                out = vec[None, :] + rng.normal(0.0, sig, size=(k_seeds, n_f))
                out[:, :k0] = vec[:k0][None, :]
                return out.astype(np.float32)

            tr = {
                "te_ev": _noisy(base_te + d_te, 18.0),
                "cxrs_ti_ev": _noisy(1.6 * (base_te + d_te), 35.0),
                "sxr_core_v": _noisy(np.maximum(0.05, base_sxr + d_sxr), 0.04),
                "mirnov_power": _noisy(base_mir + d_mir, 0.03),
                "ip_ka": _noisy(np.maximum(20.0, base_ip + d_ip), 8.0),
                "flux_loop_rms_wb": _noisy(np.maximum(0.05, 0.35 * (base_ip + d_ip) / 580.0), 0.01),
                "ne_1e19": _noisy(np.maximum(0.2, base_ne + d_ne), 0.08),
                "dalpha": _noisy(np.maximum(0.05, base_da + d_da), 0.03),
                "bolo_prad_mw": _noisy(np.maximum(0.05, base_bolo + d_bolo), 0.02),
                "cam_brightness": _noisy(np.maximum(0.02, base_cam), 0.015),
                "edge_brightness": _noisy(np.maximum(0.02, 0.4 + d_edge), 0.015),
            }
            if is_fpp:
                tr["pf_passive_rms_ka"] = _noisy(np.maximum(0.2, 4.0 * (base_ip + d_ip) / 580.0), 0.1)
                tr["divertor_ir_kj"] = _noisy(np.maximum(0.1, 15.0 + 10.0 * d_bolo), 0.5)
                tr["rbb_brightness"] = tr["cam_brightness"].copy()

            f_eos_arm = 96 + eos_shift_f
            p_eos_mean = 1.0 / (1.0 + np.exp(-0.35 * (t_idx - f_eos_arm)))
            p_eos = np.clip(_noisy(p_eos_mean, 0.02), 0.0, 1.0)
            t_eos_rel = np.clip((f_eos_arm - k0) * 5.0 + rng.normal(0.0, 4.0, size=k_seeds), 50.0, (n_f - k0) * 5.0)

            p1_base = np.where(t_idx < 90 + eos_shift_f, -850.0, +1000.0)
            act_phys = {
                "nbi_mw": np.where(t_idx >= k0, 1.8 * nbi_mult, 1.8),
                "ip_ref_ka": np.where(t_idx >= k0, 580.0 * pf_mult, 580.0),
                "p1_v": p1_base,
                "gas_tot_e21": 0.5 + np.where(t_idx >= k0, np.maximum(0.0, (t_idx - k0) * 0.04 * gas_mult), 0.0),
            }

            gs_obj = None
            if arm in ("baseline", "pf_drive_down", "pf_drive_up"):
                a_r = 0.34 if arm == "pf_drive_down" else (0.44 if arm == "pf_drive_up" else 0.39)
                r0 = 0.84 + (0.03 if arm == "pf_drive_up" else (-0.03 if arm == "pf_drive_down" else 0.0))
                mask = (((Rg - r0) / a_r) ** 2 + (Zg / (1.55 * a_r)) ** 2) <= 1.0
                gs_obj = {
                    "frame_idx": 60,
                    "converged": True,
                    "r_mag": r0,
                    "z_mag": 0.0,
                    "a_minor": a_r,
                    "kappa": 1.55,
                    "ip_fit_ka": 580.0 * pf_mult,
                    "lcfs_mask": mask,
                    "R_grid": R,
                    "Z_grid": Z,
                    "wall_R": wall_r,
                    "wall_Z": wall_z,
                }

            edit_meta = {"intervention": arm, "k0": k0}
            if arm == "early_ramp_down":
                edit_meta["f_edit_start"] = 65
            elif arm == "extended_flattop":
                edit_meta["f_hold_start"] = 85

            arms[arm] = {
                "traces": tr,
                "eos": {"p_eos": p_eos, "t_eos_rel_ms": t_eos_rel},
                "actuators_phys": act_phys,
                "snapshots": {"camera": rng.uniform(0.0, 1.0, size=(3, 24, 32)).astype(np.float32)},
                "gsfit": gs_obj,
                "edit_meta": edit_meta,
            }

        shots_out[sh] = {
            "shot": sh,
            "k0": k0,
            "n_frames": n_f,
            "dt_s": 0.005,
            "termination_gt": {"regime": "normal_termination" if sh == 28241 else "disruption_cq"},
            "arms": arms,
        }

    summary = cf.score_counterfactual_cohort(shots_out, n_boot=200, seed=seed)
    meta = {
        "model_label": "IGNITE-MAST-v1" if is_fpp else "IGNITE-MAST-v1-Small",
        "step": 3500 if is_fpp else 6000,
        "is_fpp": is_fpp,
        "n_seeds": k_seeds,
        "shots": sorted(shots_out.keys()),
    }
    return {"meta": meta, "summary": summary, "shots": shots_out, "nbi_sweep": None}


def test_score_merge_and_render_fig8_single_and_dual(tmp_path: Path) -> None:
    """Verify quantitative SNR scoring, shard merging, and Figure 8 single + dual PNG/PDF rendering."""
    b299 = _make_synthetic_bundle(is_fpp=False, seed=1)
    b951 = _make_synthetic_bundle(is_fpp=True, seed=2)

    # Check high controllability & high causal SNR vs noise floor
    assert b299["summary"]["overall_controllability_score"] == pytest.approx(1.0)
    assert b951["summary"]["overall_controllability_score"] == pytest.approx(1.0)
    assert b951["summary"]["overall_median_causal_snr"] > 5.0
    assert b951["summary"]["per_arm"]["early_ramp_down"]["observables"]["t_eos_ms"]["mean_delta"] < -80.0
    assert b951["summary"]["per_arm"]["extended_flattop"]["observables"]["t_eos_ms"]["mean_delta"] > +50.0

    # Save & test shard merging
    p299 = tmp_path / "b299.pt"
    p951_a = tmp_path / "b951_a.pt"
    p951_b = tmp_path / "b951_b.pt"
    torch.save(b299, p299)
    torch.save({**b951, "shots": {27490: b951["shots"][27490]}}, p951_a)
    torch.save({**b951, "shots": {28241: b951["shots"][28241]}}, p951_b)

    merged_pt, merged_json = cf.merge_counterfactual_bundles([p951_a, p951_b], tmp_path / "merged_951")
    assert merged_pt.is_file() and merged_json.is_file()
    mdoc = json.loads(merged_json.read_text(encoding="utf-8"))
    assert mdoc["summary"]["n_shots"] == 2
    assert mdoc["summary"]["overall_controllability_score"] == pytest.approx(1.0)

    # Render single-model Figure 8 (951M) & dual comparison Figure 8B (299M vs 951M)
    png1, pdf1 = fig8.build_single_model_figure(merged_pt, out_dir=tmp_path / "figs", stem="fig8_test_951m")
    assert png1.is_file() and png1.stat().st_size > 20_000
    assert pdf1.is_file() and pdf1.stat().st_size > 10_000

    png2, pdf2 = fig8.build_dual_model_comparison_figure(p299, merged_pt, out_dir=tmp_path / "figs")
    assert png2.is_file() and png2.stat().st_size > 15_000
    assert pdf2.is_file() and pdf2.stat().st_size > 8_000


def test_zero_tracked_core_files_modified() -> None:
    """Confirm none of the tracked core evaluation/model/style files were edited."""
    out = subprocess.check_output(["git", "status", "-s", "-uno"], cwd=str(REPO_ROOT), text=True)
    modified = [line[3:].strip() for line in out.splitlines() if line.strip()]
    forbidden_core = {
        "scripts/mast/v4_eval_rollout.py",
        "scripts/mast/paper_figures/style.py",
        "src/tokamak_foundation_model/ignite/mast/v3/eval_v3.py",
        "src/tokamak_foundation_model/ignite/mast/v4/actuators_v4.py",
        "src/tokamak_foundation_model/ignite/mast/v4/fpp_v4.py",
        "src/tokamak_foundation_model/ignite/mast/v4/dynamics_v4.py",
    }
    touched_core = sorted(forbidden_core & set(modified))
    assert not touched_core, f"Tracked core files were modified: {touched_core}"
