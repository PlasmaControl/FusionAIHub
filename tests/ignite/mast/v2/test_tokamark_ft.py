"""CPU-only unit tests for IGNITE MAST v2 TokaMark downstream finetuning."""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from tokamak_foundation_model.ignite.dynamics_config import DynamicsConfig
from tokamak_foundation_model.ignite.maskgit import MaskGITDynamics
from tokamak_foundation_model.ignite.mast import cache, harness, tasks, transform
from tokamak_foundation_model.ignite.mast.v2 import fixed_codecs, frame_cache, phase_a_codecs, tokamark_ft

REPO_ROOT = Path(__file__).resolve().parents[4]
REAL_CKPT = tokamark_ft.DEFAULT_CKPT_PATH
REAL_ACT_STATS = tokamark_ft.DEFAULT_ACTUATOR_STATS_PATH
REAL_CODECS_DIR = tokamark_ft.DEFAULT_CODECS_DIR


def _synthetic_batch(
    task: tasks.TaskSpec,
    *,
    batch_size: int = 2,
    seed: int = 0,
    nan_frac: float = 0.1,
    include_last_valid: bool = True,
    history_s: float | None = None,
) -> harness.WindowBatch:
    rng = np.random.default_rng(seed)
    inputs: dict[str, np.ndarray] = {}
    last_valid: dict[str, np.ndarray] = {}
    for s in task.inputs:
        t_in = task.n_in(s, history_s)
        shape = (batch_size, *s.values_shape, t_in)
        if s.name in tasks.SPECTROGRAM_SIGNALS:
            # Extreme heavy-tail positive linear power (1e-17..1e2)
            log_p = rng.uniform(-17.0, 2.0, size=shape)
            arr = (10.0 ** log_p).astype(np.float32)
        else:
            arr = (s.mean + s.std * rng.standard_normal(shape)).astype(np.float32)
        if nan_frac > 0.0:
            mask = rng.random(shape) < nan_frac
            arr[mask] = np.nan
        inputs[s.name] = arr
        if include_last_valid:
            lv = np.full((batch_size, *s.values_shape), s.mean, dtype=np.float32)
            if nan_frac > 0.0:
                lv_mask = rng.random(lv.shape) < nan_frac
                lv[lv_mask] = np.nan
            last_valid[s.name] = lv

    actuators: dict[str, np.ndarray] = {}
    for s in task.actuators:
        t_act = task.n_act(s, history_s)
        shape = (batch_size, *s.values_shape, t_act)
        arr = (s.mean + s.std * rng.standard_normal(shape)).astype(np.float32)
        if nan_frac > 0.0:
            arr[rng.random(shape) < nan_frac] = np.nan
        actuators[s.name] = arr

    targets: dict[str, np.ndarray] = {}
    for s in task.outputs:
        t_out = task.n_out(s)
        shape = (batch_size, *s.values_shape, t_out)
        if s.name in tasks.SPECTROGRAM_SIGNALS:
            log_p = rng.uniform(-15.0, 1.0, size=shape)
            arr = (10.0 ** log_p).astype(np.float32)
        else:
            arr = (s.mean + s.std * rng.standard_normal(shape)).astype(np.float32)
        if nan_frac > 0.0:
            arr[rng.random(shape) < nan_frac] = np.nan
        # Guarantee at least one finite sample per target so evaluator is valid
        arr.reshape(batch_size, -1)[:, 0] = np.float32(s.mean)
        targets[s.name] = arr

    return harness.WindowBatch(
        shot_ids=np.arange(90001, 90001 + batch_size, dtype=np.int64),
        window_indices=np.arange(batch_size, dtype=np.int64),
        inputs=inputs,
        actuators=actuators,
        targets=targets,
        last_valid=last_valid,
    )


def _make_tiny_ckpt(tmp_path: Path) -> Path:
    cfg = DynamicsConfig(
        modalities=tokamark_ft.STAGE_B2_MODALITIES,
        d_model=64,
        depth=2,
        n_heads=4,
        k0_seed=4,
        n_predict=20,
        act_cross_attn=True,
        actuator_dim=108,
        dropout=0.0,
        grad_checkpointing=False,
    )
    torch.manual_seed(123)
    m = MaskGITDynamics(cfg)
    p = tmp_path / "tiny_dynamics.pt"
    torch.save(
        {
            "model": m.state_dict(),
            "step": 42,
            "cfg_d_model": 64,
            "cfg_depth": 2,
            "cfg_n_heads": 4,
            "cfg_k0": 4,
            "cfg_n_predict": 20,
            "cfg_act_cross_attn": True,
            "cfg_fsq_levels": [8, 5, 5, 5],
            "cfg_latent_head": False,
            "modalities": [(x.name, x.family, x.n_tok, x.codebook_size) for x in cfg.modalities],
        },
        p,
    )
    return p


def _load_cli_module():
    path = REPO_ROOT / "scripts" / "mast" / "v2_eval_tokamark.py"
    spec = importlib.util.spec_from_file_location("v2_eval_tokamark_cli", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["v2_eval_tokamark_cli"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def real_ckpt_meta():
    if not REAL_CKPT.is_file():
        pytest.skip(f"Pretrained checkpoint not found on disk: {REAL_CKPT}")
    return torch.load(REAL_CKPT, map_location="cpu", weights_only=False)


# ---------------------------------------------------------------------------
# 1. Exact DynamicsBackbone weight loading & slicing across all STAGE0_TASKS
# ---------------------------------------------------------------------------


def test_load_sliced_backbone_strict_across_all_stage0_tasks(real_ckpt_meta):
    expected_mods = {
        "task_1-1": ("efit_scalars", "magnetics_slow"),
        "task_1-2": ("efit_shape_psi", "magnetics_slow"),
        "task_2-1": ("efit_scalars", "magnetics_slow"),
        "task_3-1": ("thomson_ne", "thomson_te"),
        "task_4-1": ("dalpha", "magnetics_slow", "mirnov_cc", "mirnov_omv", "sxr_lower", "sxr_upper"),
        "task_4-4": ("dalpha", "magnetics_slow", "mirnov_cc", "mirnov_omv", "sxr_lower", "sxr_upper"),
        "task_4-5": ("dalpha", "magnetics_slow", "mirnov_cc", "mirnov_omv", "sxr_lower", "sxr_upper"),
    }
    expected_tok = {
        "task_1-1": 236,
        "task_1-2": 298,
        "task_2-1": 236,
        "task_3-1": 192,
        "task_4-1": 736,
        "task_4-4": 736,
        "task_4-5": 736,
    }
    src_sd = real_ckpt_meta["model"]

    for tname in tasks.STAGE0_TASKS:
        task = tasks.load_task(tname)
        active = tokamark_ft.task_active_modalities(task)
        assert active == expected_mods[tname]
        bb, cfg, meta = tokamark_ft.load_sliced_backbone(
            active, init="pretrained", ckpt_path=REAL_CKPT, dropout=0.0
        )
        assert meta["missing_keys"] == []
        assert meta["unexpected_keys"] == []
        assert cfg.tokens_per_frame == expected_tok[tname]
        assert cfg.d_model == 1024
        assert cfg.depth == 16
        assert cfg.act_cross_attn is True
        assert cfg.actuator_dim == 108

        # Exact tensor checks against source checkpoint
        assert torch.equal(
            bb.tok.modality_embed.weight,
            src_sd["backbone.tok.modality_embed.weight"][meta["orig_indices"]],
        )
        assert torch.equal(
            bb.tok.frame_embed.weight,
            src_sd["backbone.tok.frame_embed.weight"],
        )
        assert torch.equal(bb.act_embed.weight, src_sd["backbone.act_embed.weight"])
        assert torch.equal(bb.act_cross.chan_id, src_sd["backbone.act_cross.chan_id"])
        assert torch.equal(
            bb.blocks[0].spatial.qkv.weight,
            src_sd["backbone.blocks.0.spatial.qkv.weight"],
        )
        for m in cfg.modalities:
            assert torch.equal(
                bb.tok.code_embed[m.name].weight,
                src_sd[f"backbone.tok.code_embed.{m.name}.weight"],
            )
            assert torch.equal(
                bb.tok.pos_embed[m.name].weight,
                src_sd[f"backbone.tok.pos_embed.{m.name}.weight"],
            )
            assert torch.equal(
                bb.tok.heads[m.name].weight,
                src_sd[f"backbone.tok.heads.{m.name}.weight"],
            )


# ---------------------------------------------------------------------------
# 2. Step-0 zero-init equivalence with DynamicsBackbone.encode
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("task_name", ["task_1-1", "task_2-1", "task_3-1", "task_4-4", "task_4-5"])
def test_step0_zero_init_backbone_equivalence(task_name: str, tmp_path: Path):
    ckpt_p = REAL_CKPT if (task_name == "task_1-1" and REAL_CKPT.is_file()) else _make_tiny_ckpt(tmp_path)
    task = tasks.load_task(task_name)

    # (a) Ablation mode use_v2_codec_tokens=False -> pure [MASK] equivalence
    cfg_mask = tokamark_ft.default_ft_config(
        task,
        init="pretrained",
        ckpt_path=str(ckpt_p),
        actuator_stats_path=str(REAL_ACT_STATS),
        use_v2_codec_tokens=False,
        dropout=0.0,
    )
    model_mask = tokamark_ft.TokaMarkFinetuneModel(task, cfg_mask).eval()
    batch = _synthetic_batch(task, batch_size=2, seed=7, history_s=cfg_mask.history_s)
    in_phys, in_std, act_phys, _, _ = tokamark_ft._batch_to_tensors(
        batch, task, "cpu", include_targets=False
    )
    sids = torch.from_numpy(batch.shot_ids)

    with torch.no_grad():
        h_ft_mask = model_mask.encode_hidden(in_phys, in_std, act_phys, shot_ids=sids)
        acts_108, _ = tokamark_ft.build_tokamark_actuator_tensor(
            act_phys,
            task,
            f_in=model_mask.geom.f_in,
            f_total=model_mask.geom.f_total,
            mu_54=model_mask.act_mu,
            sd_54=model_mask.act_sd,
            batch_size=2,
            device=torch.device("cpu"),
            history_s=cfg_mask.history_s,
        )
        mask_codes = {
            m.name: torch.full(
                (2, model_mask.geom.f_total, m.n_tok), m.codebook_size, dtype=torch.long
            )
            for m in model_mask.sub_cfg.modalities
        }
        h_ref_mask = model_mask.backbone.encode(mask_codes, acts_108)
    assert h_ft_mask.shape == h_ref_mask.shape
    assert torch.allclose(h_ft_mask, h_ref_mask, atol=1e-5)

    # (b) Default v2 mode use_v2_codec_tokens=True -> real frozen v2 codec tokens on 0..F_in-1 + LoRA B=0
    cfg_v2 = tokamark_ft.default_ft_config(
        task,
        init="pretrained",
        ckpt_path=str(ckpt_p),
        actuator_stats_path=str(REAL_ACT_STATS),
        use_v2_codec_tokens=True,
        dropout=0.0,
        lora_dropout=0.0,
    )
    model_v2 = tokamark_ft.TokaMarkFinetuneModel(task, cfg_v2).eval()
    with torch.no_grad():
        h_ft_v2 = model_v2.encode_hidden(in_phys, in_std, act_phys, shot_ids=sids)
        expected_codes = {}
        for m in model_v2.sub_cfg.modalities:
            t_ids = torch.full(
                (2, model_v2.geom.f_total, m.n_tok), m.codebook_size, dtype=torch.long
            )
            enc = model_v2._encode_input_tokens(
                m.name, in_phys, 2, model_v2.geom.f_in, shot_ids=sids
            )
            if enc is not None:
                t_ids[:, : model_v2.geom.f_in, :] = enc
                assert not torch.equal(
                    enc, torch.full_like(enc, m.codebook_size)
                ), f"{m.name} produced only [MASK] codes"
            expected_codes[m.name] = t_ids
        h_ref_v2 = model_v2.backbone.encode(expected_codes, acts_108)

    assert h_ft_v2.shape == h_ref_v2.shape
    assert torch.allclose(h_ft_v2, h_ref_v2, atol=1e-5)
    # Real codec tokens must differ from pure [MASK] representation
    assert not torch.allclose(h_ref_v2, h_ref_mask, atol=1e-4)


# ---------------------------------------------------------------------------
# 3. Zero signal leakage & strict actuator slot isolation
# ---------------------------------------------------------------------------


def test_zero_signal_leakage_and_strict_actuator_slots(tmp_path: Path):
    tiny_ckpt = _make_tiny_ckpt(tmp_path)
    allowed_all = set(tokamark_ft.ALLOWED_ACTUATOR_VALUE_INDICES) | set(
        tokamark_ft.ALLOWED_ACTUATOR_VALID_INDICES
    )

    for tname in ("task_1-1", "task_2-1", "task_4-4", "task_4-5"):
        task = tasks.load_task(tname)
        cfg = tokamark_ft.default_ft_config(
            task,
            init="pretrained",
            ckpt_path=str(tiny_ckpt),
            actuator_stats_path=str(REAL_ACT_STATS),
            dropout=0.0,
        )
        model = tokamark_ft.TokaMarkFinetuneModel(task, cfg).eval()
        # Give adapters non-zero weights to ensure any leakage would propagate
        for p in model.parameters():
            if p.requires_grad:
                with torch.no_grad():
                    p.add_(0.01)

        batch = _synthetic_batch(
            task, batch_size=2, seed=11, nan_frac=0.25, history_s=cfg.history_s
        )
        in_phys, in_std, act_phys, lv_std, _ = tokamark_ft._batch_to_tensors(
            batch, task, "cpu", include_targets=False
        )

        # Check actuator tensor isolation
        acts_108, _ = tokamark_ft.build_tokamark_actuator_tensor(
            act_phys,
            task,
            f_in=model.geom.f_in,
            f_total=model.geom.f_total,
            mu_54=model.act_mu,
            sd_54=model.act_sd,
            batch_size=2,
            device=torch.device("cpu"),
            history_s=cfg.history_s,
        )
        assert acts_108[..., 45].abs().max().item() == 0.0  # XPC_FA DRIVE must NEVER be populated
        assert acts_108[..., 99].abs().max().item() == 0.0
        disallowed = [i for i in range(108) if i not in allowed_all]
        assert acts_108[..., disallowed].abs().max().item() == 0.0
        if not task.actuators:
            assert acts_108.abs().max().item() == 0.0

        # Perturb non-task extra keys in inputs/actuators/last_valid -> zero change
        extra_batch = dataclasses.replace(
            batch,
            inputs={**batch.inputs, "equilibrium-psi": np.ones((2, 65, 65, 5), dtype=np.float32) * 999.0},
            actuators={**batch.actuators, "tf-coil_current": np.ones((2, 1, 1000), dtype=np.float32) * 1e6},
            last_valid={**batch.last_valid, "equilibrium-psi": np.ones((2, 65, 65), dtype=np.float32) * 999.0},
        )
        pred_fn = tokamark_ft.make_predict_fn(model, task, "cpu")
        out_a = pred_fn(batch)
        out_b = pred_fn(extra_batch)
        for k in out_a:
            assert np.array_equal(out_a[k], out_b[k])

        # Perturb non-finite (masked/NaN) slots in task.inputs -> zero change
        in_phys_pert = {k: v.clone() for k, v in in_phys.items()}
        in_std_pert = {k: v.clone() for k, v in in_std.items()}
        for k in in_phys_pert:
            non_fin = ~torch.isfinite(in_phys_pert[k])
            in_phys_pert[k] = torch.where(non_fin, torch.full_like(in_phys_pert[k], float("inf")), in_phys_pert[k])
            in_std_pert[k] = torch.where(non_fin, torch.full_like(in_std_pert[k], float("-inf")), in_std_pert[k])
        with torch.no_grad():
            y_a = model(in_phys, in_std, act_phys, lv_std)
            y_b = model(in_phys_pert, in_std_pert, act_phys, lv_std)
        for k in y_a:
            assert torch.equal(y_a[k], y_b[k])


# ---------------------------------------------------------------------------
# 4. --init scratch vs --init pretrained & finite backward gradients
# ---------------------------------------------------------------------------


def test_init_scratch_differs_from_pretrained_and_backpropagates(real_ckpt_meta):
    task = tasks.load_task("task_1-1")
    cfg_pre = tokamark_ft.default_ft_config(
        task, init="pretrained", ckpt_path=str(REAL_CKPT), actuator_stats_path=str(REAL_ACT_STATS)
    )
    cfg_scr = tokamark_ft.default_ft_config(
        task, init="scratch", ckpt_path=str(REAL_CKPT), actuator_stats_path=str(REAL_ACT_STATS)
    )
    m_pre = tokamark_ft.TokaMarkFinetuneModel(task, cfg_pre)
    m_scr = tokamark_ft.TokaMarkFinetuneModel(task, cfg_scr)

    sd_pre = dict(m_pre.named_parameters())
    sd_scr = dict(m_scr.named_parameters())
    assert set(sd_pre.keys()) == set(sd_scr.keys())
    for k in sd_pre:
        assert sd_pre[k].shape == sd_scr[k].shape
    assert sum(p.numel() for p in m_pre.parameters()) == sum(p.numel() for p in m_scr.parameters())
    assert not torch.allclose(
        sd_pre["backbone.blocks.0.spatial.qkv.weight"],
        sd_scr["backbone.blocks.0.spatial.qkv.weight"],
    )

    # Full d1024x16 1-step backward check on CPU (task_1-1 has 236 tok, F=1 -> fast)
    opt = tokamark_ft._build_optimizer(m_scr, cfg_scr)
    batch = _synthetic_batch(task, batch_size=1, seed=3)
    loss_val, grad_norm = tokamark_ft.train_step(m_scr, opt, batch, task, "cpu")
    assert math.isfinite(loss_val)
    assert math.isfinite(grad_norm) and grad_norm > 0.0


# ---------------------------------------------------------------------------
# 5. task_4-5 finite & strictly non-negative physical power outputs
# ---------------------------------------------------------------------------


def test_task_4_5_nonnegative_finite_power_with_extreme_range(tmp_path: Path):
    tiny_ckpt = _make_tiny_ckpt(tmp_path)
    task = tasks.load_task("task_4-5")
    cfg = tokamark_ft.default_ft_config(
        task,
        init="pretrained",
        ckpt_path=str(tiny_ckpt),
        actuator_stats_path=str(REAL_ACT_STATS),
        dropout=0.0,
    )
    model = tokamark_ft.TokaMarkFinetuneModel(task, cfg)
    # Force negative standardized predictions in head bias to verify clamping at >= 0.0 physical
    with torch.no_grad():
        for h in model.output_heads.values():
            h.proj.bias.fill_(-50.0)

    batch = _synthetic_batch(task, batch_size=2, seed=99, nan_frac=0.3, history_s=cfg.history_s)
    # Inject extreme values 1e-17..1e2
    for sig in tasks.SPECTROGRAM_SIGNALS:
        batch.inputs[sig][0, 0, 0, 0] = 1e-17
        batch.inputs[sig][0, 1, 100, 10] = 1e2

    pred_fn = tokamark_ft.make_predict_fn(model, task, "cpu")
    preds = pred_fn(batch)
    assert set(preds.keys()) == set(tasks.SPECTROGRAM_SIGNALS)
    for sig, arr in preds.items():
        assert arr.dtype == np.float32
        assert arr.shape == batch.targets[sig].shape
        assert np.isfinite(arr).all()
        assert float(arr.min()) >= 0.0


# ---------------------------------------------------------------------------
# 6. Split hygiene guards
# ---------------------------------------------------------------------------


def test_split_hygiene_guards(tmp_path: Path):
    for bad_train in ("val", "val_select", "val_report", "test"):
        with pytest.raises(ValueError, match="Split hygiene"):
            tokamark_ft.validate_split_hygiene(bad_train, role="train")

    for bad_sel in ("train", "val_report", "test"):
        with pytest.raises(ValueError, match="Split hygiene"):
            tokamark_ft.validate_split_hygiene(bad_sel, role="select")

    with pytest.raises(ValueError, match="Split hygiene"):
        tokamark_ft.validate_split_hygiene("test", role="eval", allow_test=False)

    tokamark_ft.validate_split_hygiene("test", role="eval", allow_test=True)
    tokamark_ft.validate_split_hygiene("val_report", role="eval", allow_test=False)

    # CLI refuses --split test before touching data or GPU
    cli = _load_cli_module()
    rc = cli.main(["--mode", "eval", "--task", "task_4-4", "--split", "test"])
    assert rc == 2

    # Aggregate detects test split artifacts
    runs_bad = tmp_path / "runs_bad"
    (runs_bad / "task_4-4" / "pretrained").mkdir(parents=True)
    (runs_bad / "task_4-4" / "pretrained" / "score.json").write_text(
        json.dumps({"task": "task_4-4", "split": "test", "nrmse": 0.1})
    )
    with pytest.raises(RuntimeError, match="Split hygiene"):
        tokamark_ft.aggregate_tokamark_results(
            runs_root=runs_bad, eval_dir=tmp_path / "eval_bad"
        )

    # Aggregate produces clean JSON + MD on valid val_report artifacts
    runs_ok = tmp_path / "runs_ok"
    (runs_ok / "task_4-4" / "pretrained").mkdir(parents=True)
    (runs_ok / "task_4-4" / "scratch").mkdir(parents=True)
    (runs_ok / "zeroshot_task_4-4").mkdir(parents=True)
    (runs_ok / "task_4-4" / "pretrained" / "score.json").write_text(
        json.dumps({"task": "task_4-4", "split": "val_report", "nrmse": 0.25, "ci_lo": 0.23, "ci_hi": 0.27})
    )
    (runs_ok / "task_4-4" / "scratch" / "score.json").write_text(
        json.dumps({"task": "task_4-4", "split": "val_report", "nrmse": 0.32, "ci_lo": 0.30, "ci_hi": 0.34})
    )
    (runs_ok / "zeroshot_task_4-4" / "score.json").write_text(
        json.dumps({"task": "task_4-4", "split": "val_report", "nrmse": 0.55, "ci_lo": 0.50, "ci_hi": 0.60, "subset_description": "100/557 evenly spaced val_report shots"})
    )
    eval_ok = tmp_path / "eval_ok"
    payload = tokamark_ft.aggregate_tokamark_results(runs_root=runs_ok, eval_dir=eval_ok)
    assert payload["split_hygiene"]["test_split_untouched"] is True
    assert (eval_ok / "tokamark_ft_b2s5000.json").is_file()
    md_text = (eval_ok / "tokamark_ft_b2s5000.md").read_text()
    assert "val_report" in md_text and "0.2500 [0.2300, 0.2700]" in md_text


# ---------------------------------------------------------------------------
# 7. 1-step synthetic WindowBatch training + score_batches contract
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("task_name", ["task_1-1", "task_2-1", "task_3-1", "task_4-4", "task_4-5"])
def test_one_step_train_and_score_batches_contract(task_name: str, tmp_path: Path):
    tiny_ckpt = _make_tiny_ckpt(tmp_path)
    task = tasks.load_task(task_name)
    cfg = tokamark_ft.default_ft_config(
        task,
        init="pretrained",
        ckpt_path=str(tiny_ckpt),
        actuator_stats_path=str(REAL_ACT_STATS),
        dropout=0.0,
    )
    model = tokamark_ft.TokaMarkFinetuneModel(task, cfg)
    opt = tokamark_ft._build_optimizer(model, cfg)
    batch = _synthetic_batch(task, batch_size=2, seed=17, nan_frac=0.05, history_s=cfg.history_s)

    head0 = model.output_heads[task.outputs[0].name]
    w_param = head0.out_proj.weight if hasattr(head0, "out_proj") else head0.proj.weight
    w_before = w_param.detach().clone()
    loss_val, grad_norm = tokamark_ft.train_step(model, opt, batch, task, "cpu")
    assert math.isfinite(loss_val)
    assert math.isfinite(grad_norm)

    # Verify adapter/head weights updated
    assert not torch.equal(w_before, w_param)
    pred_fn = tokamark_ft._blind_to_targets(
        tokamark_ft.make_predict_fn(model, task, "cpu", history_s=cfg.history_s)
    )
    score_dir = tmp_path / f"score_{task_name}"
    res = harness.score_batches(task.name, [batch], pred_fn, score_dir)
    assert math.isfinite(res.task_nrmse)
    assert res.n_windows == 2
    assert len(res.per_shot) == 2
    assert len(res.per_signal) == len(task.outputs)
    assert (score_dir / task.name / "shots_metrics.csv").is_file()


# ---------------------------------------------------------------------------
# 8. TokaMark FT v2 unit tests: frozen codecs, LoRA, accum_steps, skip=1, Group 4
# ---------------------------------------------------------------------------


def test_fixed_codec_gpu_encoder_matches_bundle_and_edge_hold():
    fixed_dir = REAL_CODECS_DIR / "fixed_codecs"
    v1_stats_p = Path("/models/intermediate/mast/cache/v1/stats.npz")
    if not (fixed_dir / "fixed_codecs.npz").is_file() or not v1_stats_p.is_file():
        pytest.skip("fixed_codecs or v1 stats not on disk")

    bundle = fixed_codecs.FixedCodecBundle.load(fixed_dir)
    v1_stats = transform.load_stats(v1_stats_p)

    # (a) Multi-frame exact equivalence on task_4-4 magnetics_slow (4 frames, all 9 signals)
    t44 = tasks.load_task("task_4-4")
    mag_specs = [s for s in t44.inputs if tokamark_ft.SIGNAL_TO_MODALITY[s.name] == "magnetics_slow"]
    enc_mag = tokamark_ft._FixedGroupCodecEncoder("magnetics_slow", mag_specs, fixed_dir)
    batch44 = _synthetic_batch(t44, batch_size=2, seed=44, nan_frac=0.05, history_s=0.10)
    # Force one full channel of sample 1 to NaN to test missing_code=64
    batch44.inputs["interferometer-n_e_line"][1, :, :] = np.nan

    in_phys = {s.name: torch.from_numpy(batch44.inputs[s.name]) for s in mag_specs}
    got_mag = enc_mag(in_phys, 2, 4)

    mag_codec = bundle.codecs["magnetics_slow"]
    ref_list = []
    for bi in range(2):
        shot_data = {
            s.name: cache.CachedSignal(
                values=transform.to_model(batch44.inputs[s.name][bi], v1_stats[s.name]).astype(np.float32),
                t0=0.0,
                dt=float(s.dt),
            )
            for s in mag_specs
        }
        c_ref, _ = mag_codec.encode_codes(shot_data, window_t0=0.0, n_live_frames=4, padded_frames=4)
        ref_list.append(c_ref)
    ref_mag = torch.stack(ref_list, dim=0)
    assert torch.equal(got_mag, ref_mag)

    # (b) Multi-frame PCA+DCT exact equivalence on thomson_te with partial channel NaNs
    t31 = tasks.load_task("task_3-1")
    te_spec = next(s for s in t31.inputs if s.name == "thomson_scattering-t_e")
    enc_te = tokamark_ft._FixedGroupCodecEncoder("thomson_te", [te_spec], fixed_dir)
    rng = np.random.default_rng(31)
    te_arr = (te_spec.mean + 0.5 * te_spec.std * rng.standard_normal((2, 120, 5))).astype(np.float32)
    te_arr[0, 105:, :] = np.nan  # outer edge NaNs like real shots
    te_arr[1, :, 0] = np.nan  # first sample missing -> partial-NaN interp
    got_te = enc_te({"thomson_scattering-t_e": torch.from_numpy(te_arr)}, 2, 1)

    te_codec = bundle.codecs["thomson_te"]
    ref_te_list = []
    for bi in range(2):
        sd_te = {
            "thomson_scattering-t_e": cache.CachedSignal(
                values=transform.to_model(te_arr[bi], v1_stats["thomson_scattering-t_e"]).astype(np.float32),
                t0=0.0,
                dt=0.005,
            )
        }
        c_te, _ = te_codec.encode_codes(sd_te, window_t0=0.0, n_live_frames=1, padded_frames=1)
        ref_te_list.append(c_te)
    ref_te = torch.stack(ref_te_list, dim=0)
    assert torch.equal(got_te, ref_te)

    # (c) 5ms edge-hold/repeat for task_2-1 (interferometer absent -> missing_code=64; present signals in [0..63])
    t21 = tasks.load_task("task_2-1")
    mag_specs_21 = [s for s in t21.inputs if tokamark_ft.SIGNAL_TO_MODALITY[s.name] == "magnetics_slow"]
    enc_mag_21 = tokamark_ft._FixedGroupCodecEncoder("magnetics_slow", mag_specs_21, fixed_dir)
    batch21 = _synthetic_batch(t21, batch_size=2, seed=21, nan_frac=0.0)
    got_21 = enc_mag_21({s.name: torch.from_numpy(batch21.inputs[s.name]) for s in mag_specs_21}, 2, 1)
    assert got_21.shape == (2, 1, 202)
    lo_ne, hi_ne, _, _ = tokamark_ft.MAGNETICS_SLOW_SLICES["interferometer-n_e_line"]
    assert torch.all(got_21[:, :, lo_ne:hi_ne] == fixed_codecs.FIXED_MISSING_CODE)
    fitted_rest = enc_mag_21.centres_finite[hi_ne:]
    assert torch.all((got_21[:, :, hi_ne:][:, :, fitted_rest] >= 0) & (got_21[:, :, hi_ne:][:, :, fitted_rest] < fixed_codecs.FIXED_N_BINS))


def test_fastts_and_spectro_frozen_encoders_and_zeroshot_flatten():
    if not (REAL_CODECS_DIR / "dalpha" / "best.pt").is_file():
        pytest.skip("Phase-A FastTS/Spectro codecs not on disk")

    t44 = tasks.load_task("task_4-4")
    batch = _synthetic_batch(t44, batch_size=2, seed=55, nan_frac=0.05, history_s=0.10)
    # Inject NaN in all channels of sample 1 for dalpha -> must return [MASK]=1000
    da_sig = "spectrometer_visible-filter_spectrometer_dalpha_voltage"
    batch.inputs[da_sig][1] = np.nan

    enc_da = tokamark_ft._FastTSCodecEncoder(
        "dalpha",
        REAL_CODECS_DIR / "dalpha" / "best.pt",
        Path("/models/intermediate/mast/cache/v1/stats.npz"),
    )
    c_da = enc_da(torch.from_numpy(batch.inputs[da_sig]), f_in=4)
    assert c_da.shape == (2, 4, 50)
    assert torch.all((c_da[0] >= 0) & (c_da[0] < 1000))
    assert torch.all(c_da[1] == 1000)

    # Verify zeroshot flatten helper matches encode_flat on (B*6, 50, 4) -> (B, 6, 50)
    c_4d = torch.randint(0, 5, (12, 50, 4), dtype=torch.long)
    c_4d[:, :, 0] = torch.randint(0, 8, (12, 50))
    flat = frame_cache.flatten_fsq_codes(c_4d, enc_da.codec).reshape(2, 6, -1)
    assert flat.shape == (2, 6, 50)
    assert torch.all((flat >= 0) & (flat < 1000))

    # Spectro encoder + mirnov_cc campaign gain & missing-probe fill
    cc_sig = "magnetics-b_field_tor_probe_cc_field"
    enc_cc = tokamark_ft._SpectroCodecEncoder(
        "mirnov_cc",
        REAL_CODECS_DIR / "mirnov_cc" / "best.pt",
        REAL_CODECS_DIR,
    )
    x_cc = torch.from_numpy(batch.inputs[cc_sig].copy())
    # Make sample 0 have only probe 1 valid (like early <20000 MAST shot)
    x_cc[0, 0] = float("nan")
    x_cc[0, 2] = float("nan")
    sids_early = torch.tensor([14540, 24649], dtype=torch.long)
    sids_late = torch.tensor([24649, 24649], dtype=torch.long)
    c_early = enc_cc(x_cc, f_in=4, shot_ids=sids_early)
    c_late = enc_cc(x_cc, f_in=4, shot_ids=sids_late)
    assert c_early.shape == (2, 4, 192)
    assert torch.all((c_early >= 0) & (c_early < 1000))
    assert torch.equal(c_early[1], c_late[1])  # shot 24649 unchanged
    assert not torch.equal(c_early[0], c_late[0])  # shot 14540 uses campaign gain


def test_group4_defaults_and_lora_rank32_freeze_and_roundtrip(tmp_path: Path):
    tiny_ckpt = _make_tiny_ckpt(tmp_path)
    t44 = tasks.load_task("task_4-4")
    t21 = tasks.load_task("task_2-1")

    cfg44 = tokamark_ft.default_ft_config(t44, ckpt_path=str(tiny_ckpt))
    assert cfg44.history_s == pytest.approx(0.10)
    assert cfg44.ft_mode == "lora"
    assert cfg44.lora_rank == 32
    assert cfg44.batch_size == 32
    assert cfg44.accum_steps == 4
    assert cfg44.max_steps == 8_000
    assert cfg44.backbone_lr == pytest.approx(3e-4)
    assert cfg44.head_lr == pytest.approx(5e-4)
    assert cfg44.ema_decay == pytest.approx(0.995)

    cfg44_scr = tokamark_ft.default_ft_config(t44, init="scratch", ckpt_path=str(tiny_ckpt))
    assert cfg44_scr.ft_mode == "full"

    cfg21 = tokamark_ft.default_ft_config(t21, ckpt_path=str(tiny_ckpt))
    assert cfg21.history_s is None
    assert cfg21.ft_mode == "full"
    assert cfg21.batch_size == 256
    assert cfg21.accum_steps == 1
    assert cfg21.max_steps == 16_000
    assert cfg21.backbone_lr == pytest.approx(1e-4)
    assert cfg21.head_lr == pytest.approx(5e-4)
    assert cfg21.ema_decay == pytest.approx(0.995)

    model = tokamark_ft.TokaMarkFinetuneModel(t44, cfg44)
    assert model.geom.f_in == 4
    assert model.geom.f_out == 4
    assert model.geom.f_total == 8

    # Verify LoRA wrapping & frozen base weights
    assert isinstance(model.backbone.blocks[0].spatial.qkv, tokamark_ft.LoRALinear)
    assert isinstance(model.backbone.blocks[0].ffn.net[0], tokamark_ft.LoRALinear)
    assert isinstance(model.backbone.act_cross.q, tokamark_ft.LoRALinear)
    assert not model.backbone.tok.modality_embed.weight.requires_grad
    assert not model.backbone.act_embed.weight.requires_grad
    assert not model.backbone.blocks[0].spatial.qkv.base.weight.requires_grad
    assert model.backbone.blocks[0].spatial.qkv.lora_A.requires_grad
    assert model.backbone.blocks[0].spatial.qkv.lora_B.requires_grad
    assert model.backbone.out_norm.weight.requires_grad
    assert torch.all(model.backbone.blocks[0].spatial.qkv.lora_B == 0)

    # Verify frozen Phase-A encoders stay in eval() even after model.train()
    model.train()
    for enc in model.v2_fastts_encoders.values():
        assert not enc.training
        assert all(not p.requires_grad for p in enc.parameters())
    for enc in model.v2_spectro_encoders.values():
        assert not enc.training
        assert all(not p.requires_grad for p in enc.parameters())

    # Save & reload LoRA model with strict=True
    ckpt_out = tmp_path / "lora_best.pt"
    tokamark_ft._save_ft_checkpoint(ckpt_out, model, cfg44, t44, step=10, val_nrmse=0.35)
    reloaded, cfg_re, saved = tokamark_ft.load_ft_model(t44, ckpt_out, "cpu")
    assert cfg_re.ft_mode == "lora" and saved["step"] == 10
    assert isinstance(reloaded.backbone.blocks[0].spatial.qkv, tokamark_ft.LoRALinear)


def test_last_valid_skip_init_1_and_nan_safety(tmp_path: Path):
    tiny_ckpt = _make_tiny_ckpt(tmp_path)
    t44 = tasks.load_task("task_4-4")
    cfg = tokamark_ft.default_ft_config(t44, ckpt_path=str(tiny_ckpt), dropout=0.0)
    model = tokamark_ft.TokaMarkFinetuneModel(t44, cfg).eval()
    assert torch.all(model.last_valid_skip["summary-ip"] == 1.0)

    # Zero head output so output equals pure last_valid_skip * lv_clean
    with torch.no_grad():
        head = model.output_heads["summary-ip"]
        head.proj.weight.zero_()
        head.proj.bias.zero_()

    batch = _synthetic_batch(t44, batch_size=2, seed=77, nan_frac=0.0, history_s=0.10)
    ip_spec = next(s for s in t44.outputs if s.name == "summary-ip")
    batch.last_valid["summary-ip"][0, 0] = np.float32(ip_spec.mean + 2.0 * ip_spec.std)
    batch.last_valid["summary-ip"][1, 0] = np.nan

    in_phys, in_std, act_phys, lv_std, _ = tokamark_ft._batch_to_tensors(
        batch, t44, "cpu", include_targets=False
    )
    with torch.no_grad():
        y = model(in_phys, in_std, act_phys, lv_std)["summary-ip"]
    assert torch.isfinite(y).all()
    assert torch.allclose(y[0], torch.full_like(y[0], 2.0), atol=1e-5)
    assert torch.allclose(y[1], torch.zeros_like(y[1]), atol=1e-5)


def test_accum_steps_gradient_equivalence(tmp_path: Path):
    tiny_ckpt = _make_tiny_ckpt(tmp_path)
    t21 = tasks.load_task("task_2-1")
    cfg = tokamark_ft.default_ft_config(
        t21,
        ckpt_path=str(tiny_ckpt),
        dropout=0.0,
        batch_size=2,
        accum_steps=4,
    )
    model_a = tokamark_ft.TokaMarkFinetuneModel(t21, cfg).train()
    model_b = tokamark_ft.TokaMarkFinetuneModel(t21, cfg).train()
    model_b.load_state_dict(model_a.state_dict())

    micro_batches = [
        _synthetic_batch(t21, batch_size=2, seed=100 + i, nan_frac=0.0)
        for i in range(4)
    ]
    full_batch = harness.WindowBatch(
        shot_ids=np.concatenate([b.shot_ids for b in micro_batches], axis=0),
        window_indices=np.concatenate([b.window_indices for b in micro_batches], axis=0),
        inputs={k: np.concatenate([b.inputs[k] for b in micro_batches], axis=0) for k in micro_batches[0].inputs},
        actuators={k: np.concatenate([b.actuators[k] for b in micro_batches], axis=0) for k in micro_batches[0].actuators},
        targets={k: np.concatenate([b.targets[k] for b in micro_batches], axis=0) for k in micro_batches[0].targets},
        last_valid={k: np.concatenate([b.last_valid[k] for b in micro_batches], axis=0) for k in micro_batches[0].last_valid},
    )

    # Model A: 4 microbatches with loss / 4
    model_a.zero_grad(set_to_none=True)
    for mb in micro_batches:
        in_p, in_s, act_p, lv_s, tgt_s = tokamark_ft._batch_to_tensors(mb, t21, "cpu")
        pred = model_a(in_p, in_s, act_p, lv_s, shot_ids=torch.from_numpy(mb.shot_ids))
        loss = tokamark_ft.headroom_direct.masked_mse(pred, tgt_s) / 4.0
        loss.backward()

    # Model B: single concatenated batch of size 8
    model_b.zero_grad(set_to_none=True)
    in_p, in_s, act_p, lv_s, tgt_s = tokamark_ft._batch_to_tensors(full_batch, t21, "cpu")
    pred_b = model_b(in_p, in_s, act_p, lv_s, shot_ids=torch.from_numpy(full_batch.shot_ids))
    loss_b = tokamark_ft.headroom_direct.masked_mse(pred_b, tgt_s)
    loss_b.backward()

    n_checked = 0
    for (na, pa), (nb, pb) in zip(model_a.named_parameters(), model_b.named_parameters()):
        if not pa.requires_grad:
            continue
        assert (pa.grad is None) == (pb.grad is None), f"grad presence mismatch on {na}"
        if pa.grad is not None:
            assert torch.allclose(pa.grad, pb.grad, atol=1e-4, rtol=1e-4), f"grad mismatch on {na}"
            n_checked += 1
    assert n_checked > 0


# ---------------------------------------------------------------------------
# 9. Per-epoch shot permutation & RAM-bounded POOL_FACTOR >= 8
# ---------------------------------------------------------------------------


def test_train_batches_per_epoch_shot_permutation_and_pool_factor(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    assert tokamark_ft.POOL_FACTOR >= 8

    sorted_train = list(range(10000, 10200))
    seen_shots_per_epoch: list[list[int]] = []

    t21 = tasks.load_task("task_2-1")
    synth_b = _synthetic_batch(t21, batch_size=2, seed=5, nan_frac=0.0)

    def fake_split_shots(split: str) -> list[int]:
        assert split == "train"
        return list(sorted_train)

    def fake_train_windows(task, *, shots=None, **kwargs):
        assert shots is not None
        seen_shots_per_epoch.append(list(shots))
        yield synth_b

    monkeypatch.setattr(tasks, "split_shots", fake_split_shots)
    monkeypatch.setattr(harness, "train_windows", fake_train_windows)

    cfg = tokamark_ft.default_ft_config(t21, ckpt_path=str(_make_tiny_ckpt(tmp_path)), seed=42)
    stream = tokamark_ft._TrainBatches._endless(t21, cfg, num_workers=2, loader_batch=2)
    try:
        b0 = next(stream)
        b1 = next(stream)
        b2 = next(stream)
    finally:
        stream.close()

    assert b0 is synth_b and b1 is synth_b and b2 is synth_b
    assert len(seen_shots_per_epoch) == 3

    for ep_shots in seen_shots_per_epoch:
        assert ep_shots != sorted_train
        assert sorted(ep_shots) == sorted_train
        assert len(ep_shots) == len(sorted_train)

    assert seen_shots_per_epoch[0] != seen_shots_per_epoch[1]
    assert seen_shots_per_epoch[1] != seen_shots_per_epoch[2]

    # Verify _compute_pool_size gives 8 * batch_size for lightweight tasks and respects 512 MiB cap for heavy tasks
    pool_t21 = tokamark_ft._compute_pool_size(256, synth_b)
    assert pool_t21 == tokamark_ft.POOL_FACTOR * 256

    t45 = tasks.load_task("task_4-5")
    synth_45 = _synthetic_batch(t45, batch_size=2, seed=6, nan_frac=0.0, history_s=0.10)
    bpw_45 = tokamark_ft._batch_bytes_per_window(synth_45)
    pool_t45 = tokamark_ft._compute_pool_size(32, synth_45)
    assert 2 * 32 <= pool_t45 <= tokamark_ft.POOL_FACTOR * 32
    assert pool_t45 * bpw_45 <= tokamark_ft.POOL_RAM_BUDGET_BYTES + 2 * 32 * bpw_45

