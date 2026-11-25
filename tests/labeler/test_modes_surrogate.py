"""Tests for the equilibrium-free Ring Transformer surrogate pipeline (`labeler.modes.surrogate`,
`cells`, `fdp`, `mode_fdp_label --labeller surrogate-ring`, `mode_all_shots --mode surrogate`).

All unit tests use synthetic waveforms and synthetic checkpoints so they run fast with no network
or real-data dependency; the real-weight SHA256 check runs only when the archived weights folder is
present on disk.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
import torch

from labeler.modes import fdp, suggest
from labeler.modes import fetch as F
from labeler.modes import surrogate as S

from .modes_synth import SHOT, make_shot, write_shot

REPO = Path(__file__).resolve().parents[2]
SCRIPTS = REPO / "scripts/labeler"
sys.path.insert(0, str(SCRIPTS))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _write_synth_corpus(path: Path, n_samples: int = 50_000, fs_hz: float = 500_000.0) -> None:
    t_s = np.arange(n_samples, dtype=np.float64) / fs_hz
    y = np.full((29, n_samples), np.nan, dtype=np.float32)
    f0 = 12_000.0  # 12 kHz coherent mode
    for k, row in enumerate(S.MIR_ALL_ROWS):
        phase = 0.2 * k
        y[row] = (np.sin(2.0 * np.pi * f0 * t_s + phase) + 0.05 * np.cos(2.0 * np.pi * 3_000 * t_s)).astype(
            np.float32
        )
    with h5py.File(path, "w") as h5:
        mg = h5.create_group("mirnov")
        mg.create_dataset("xdata", data=t_s.astype(np.float32))
        mg.create_dataset("ydata", data=y)
        ig = h5.create_group("ip")
        ig.create_dataset("xdata", data=np.linspace(0.0, t_s[-1], 200, dtype=np.float32))
        ig.create_dataset("ydata", data=np.full((1, 200), 1.0e6, dtype=np.float32))


def _write_synth_weights(wdir: Path, folds=(0,)) -> Path:
    wdir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    lines = []
    for f in folds:
        summary = {"fold": f, "alpha": 0.25}
        sp = wdir / f"fold_{f}_summary.json"
        sp.write_text(json.dumps(summary) + "\n")
        lines.append(f"{hashlib.sha256(sp.read_bytes()).hexdigest()}  {sp.name}")
        model = S.CausalModernTransformer(S.FEATURE_DIM, S.N_CLASSES)
        ck = {
            "arch": "transformer",
            "state_dict": model.state_dict(),
            "mu": np.zeros(S.FEATURE_DIM, dtype=np.float32),
            "sd": np.ones(S.FEATURE_DIM, dtype=np.float32),
            "temp": 1.0,
            "fold": f,
            "seed": 0,
        }
        mp = wdir / f"model_f{f}_s0.pt"
        torch.save(ck, mp)
        lines.append(f"{hashlib.sha256(mp.read_bytes()).hexdigest()}  {mp.name}")
    (wdir / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    return wdir


# ------------------------------------------------------------------ model & features


def test_transformer_is_strictly_causal():
    torch.manual_seed(0)
    model = S.CausalModernTransformer(S.FEATURE_DIM, S.N_CLASSES).eval()
    x1 = torch.randn(1, 10, S.FEATURE_DIM)
    x2 = x1.clone()
    x2[:, 5:, :] = torch.randn(1, 5, S.FEATURE_DIM)
    with torch.no_grad():
        y1 = model(x1)
        y2 = model(x2)
    torch.testing.assert_close(y1[:, :5, :], y2[:, :5, :], atol=1e-5, rtol=1e-5)


def test_ring_feature_extraction_zeros_non_mirnov_blocks_and_matches_dim(tmp_path):
    corpus = tmp_path / f"{SHOT}_processed.h5"
    _write_synth_corpus(corpus)
    shot = make_shot(
        eq_tree=None,
        spec=[
            (1, 1, (30, 80), {"status": "no equilibrium", "modelled": False, "why": "no equilibrium"}),
            (2, 2, (30, 80), {"status": "no equilibrium", "harm": True}),
            (3, 1, (30, 80), {"line": True}),
        ],
    )
    seqs = S.extract_ring_sequences(SHOT, shot.tracks, shot.frames, corpus)
    assert len(seqs) == 1 and seqs[0]["family_id"] == 1 and seqs[0]["n"] == 1
    X = seqs[0]["X"]
    assert X.shape[1] == S.FEATURE_DIM
    # Non-ring blocks stay strictly zero (ECE+CO2 162:424, Ip/TS 433:440, BT0 449:451)
    assert np.all(X[:, 162:424] == 0.0)
    assert np.all(X[:, 433:440] == 0.0)
    assert np.all(X[:, 449:451] == 0.0)
    # Coherent 12 kHz synthetic wave yields nonzero Mirnov ring & parity features
    assert np.abs(X[:, 0:156]).max() > 0.1


def test_verify_weights_detects_corruption(tmp_path):
    wdir = _write_synth_weights(tmp_path / "weights")
    sha = S.verify_weights(wdir)
    assert len(sha) == 64
    (wdir / "fold_0_summary.json").write_text('{"fold": 0, "alpha": 0.99}\n')
    with pytest.raises(ValueError, match="sha256 mismatch"):
        S.verify_weights(wdir)


def test_apply_causal_continuity_carries_belief_forward_only():
    p = np.zeros((2, S.N_CLASSES), dtype=np.float64)
    p[0, 1] = 0.95  # 2/1 strong
    p[0, 0] = 0.05
    p[1, 0] = 0.55  # 1/1 mild
    p[1, 1] = 0.45  # 2/1 mild
    seqs = [
        {"shot": 1, "family_id": 1, "n": 1, "n_orig": 10, "t_ms": np.array([100.0, 140.0]), "f_khz": np.array([10.0, 10.0])},
        {"shot": 1, "family_id": 2, "n": 1, "n_orig": 10, "t_ms": np.array([160.0, 200.0]), "f_khz": np.array([10.2, 10.2])},
    ]
    out = S.apply_causal_continuity(seqs, p, alpha=0.5)
    # Track 0 (earlier) must never be altered by Track 1 (future)
    np.testing.assert_allclose(out[0], p[0])
    # Track 1 shifts toward 2/1
    assert out[1, 1] > p[1, 1] and np.isclose(out[1].sum(), 1.0)


def test_score_shot_and_publish_without_equilibrium_with_p_conf_gate(tmp_path):
    corpus = tmp_path / "corpus" / f"{SHOT}_processed.h5"
    corpus.parent.mkdir(parents=True)
    _write_synth_corpus(corpus)
    wdir = _write_synth_weights(tmp_path / "weights")
    ens = S.RingEnsemble.load(wdir, folds=[0])

    # Build a raw shot with zero equilibrium (eq_tree=None) and two candidate tracks
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "surrogate"
    raw_shot = make_shot(
        eq_tree=None,
        spec=[
            (1, 1, (30, 80), {"status": "no equilibrium", "modelled": False, "why": "no equilibrium"}),
            (2, 2, (30, 80), {"status": "no equilibrium", "modelled": False, "why": "no equilibrium", "harm": True}),
        ],
    )
    write_shot(raw_dir, raw_shot)

    res = S.score_shot(SHOT, raw_dir, out_dir, corpus, ens, p_conf=0.0)
    assert res["status"] == "ok" and res["decided"] == 1
    info = json.loads((out_dir / f"{SHOT}.json").read_text())
    assert info["surrogate_mode"] == S.SURROGATE_MODE
    assert info["surrogate_source"] == S.SOURCE

    # Verify cells + fdp publish work with eq_tree=None (zero EFIT!) and record source='surrogate_ring'
    T_df = pd.read_parquet(out_dir / f"{SHOT}.tracks.parquet")
    assert T_df.loc[T_df.family_id == 1, "status"].iloc[0] == "m/n"
    assert T_df.loc[T_df.family_id == 1, "source"].iloc[0] == S.SOURCE
    # Harmonic track 2 stays untouched
    assert bool(T_df.loc[T_df.family_id == 2, "harm"].iloc[0])

    ready, skipped, dropped = suggest.load(out_dir, [SHOT])
    kids = suggest.subcategories(ready)
    db_out = tmp_path / "publish" / "mhd_n1" / "omnimode_surrogate_ring_fdp_1ms"
    label_mod = _load("mode_fdp_label")
    src, note = label_mod.labeller_text("surrogate-ring", ready, ["None"], ["f1"])
    assert "Ring Transformer" in src["labels"] and src["equilibrium"].startswith("none")
    meta = fdp.write(
        db_out,
        "mhd_n1",
        ready,
        kids,
        [SHOT],
        skipped,
        dropped,
        {},
        run="omnimode_surrogate_ring_fdp_1ms",
        source=src,
        rules=["r"],
        repo=REPO,
        note=note,
    )
    spans = pd.read_parquet(db_out / "spans.parquet")
    assert len(spans) >= 2  # parent + subcategory span, with zero EFIT!
    assert (spans["source"] == "surrogate_ring").all()
    assert meta["counts"]["by_source"] == {"surrogate_ring": 1}


def test_low_confidence_surrogate_track_paints_not_observable_bit7(tmp_path):
    # Track 1 decided (p=0.88), Track 2 below threshold (why='low confidence', status='uncertain')
    shot = make_shot(
        eq_tree=None,
        surrogate_mode=S.SURROGATE_MODE,
        surrogate_source=S.SOURCE,
        surrogate_p_conf=0.55,
        spec=[
            (1, 1, (100, 200), {"status": "m/n", "label": "2/1", "p": 0.88, "p_res": 0.88, "why": ""}),
            (2, 1, (400, 480), {"status": "uncertain", "label": "", "p": 0.41, "p_res": 0.41, "why": S.LOW_CONF_WHY}),
        ],
    )
    labels = tmp_path / "labels"
    write_shot(labels, shot)
    ready, skipped, dropped = suggest.load(labels, [SHOT])
    kids = suggest.subcategories(ready)
    built = fdp.build("mhd_n1", ready, kids, [SHOT], skipped, dropped, {})
    a, _, data = built["grid"][SHOT]
    byte = np.frombuffer(data, np.uint8)
    unseen = (byte >> fdp.NOT_OBSERVABLE_BIT) & 1
    # 100..200 present (parent + m2), not unseen
    assert (byte[120 - a : 180 - a] & 1).all() and not unseen[120 - a : 180 - a].any()
    # 400..480 low confidence -> bit 7 not_observable, not present
    assert unseen[400 - a : 480 - a].all() and not (byte[400 - a : 480 - a] & 0x7F).any()
    spans = built["spans"]
    sub = spans[spans.subcategory == "m2"]
    assert len(sub) == 1 and sub.confidence.iloc[0] == pytest.approx(0.88)
    assert sub.source.iloc[0] == "surrogate_ring"


def test_surrogate_staging_takes_21_mirnov_probes_and_ip_with_zero_mdsplus_trees():
    M = _load("mode_all_shots")
    files = {
        "meta/index.json": 10,
        f"ptdata/{SHOT}.MPI": 900,
        f"ptdata/{SHOT}.MPA": 800,
        f"ptdata/{SHOT}.BCI": 700,
        f"ptdata/{SHOT}.ECE": 600,
        f"mdsplus/shots/efit02er_{SHOT}.tree": 1,
        f"mdsplus/shots/efit02er_{SHOT}.characteristics": 1,
        f"mdsplus/shots/zipfit01_{SHOT}.tree": 1,
        f"mdsplus/shots/zipfit01_{SHOT}.characteristics": 1,
    }
    pt = {name: ".MPI" for name in F.RING_POINTS.values()}
    pt[F.RING_POINTS[4]] = ".MPA"  # ring-only probe absent from legacy F.POINTS
    pt[F.IP_POINT] = ".BCI"
    todo, missing = M.wanted(files, {"pointname_ext": pt}, SHOT, surrogate=True)
    assert missing == []
    assert len(F.RING_ROWS) == 21
    assert set(todo) == {f"ptdata/{SHOT}.MPI", f"ptdata/{SHOT}.MPA", f"ptdata/{SHOT}.BCI"}
    # Zero EFIT / ZIPFIT trees staged
    assert not any(k.startswith("mdsplus/") for k in todo)


def test_archived_ring_weights_pass_sha256_verification():
    if not S.DEFAULT_MODELS_DIR.is_dir():
        pytest.skip("archived weights not mounted on this node")
    sha = S.verify_weights(S.DEFAULT_MODELS_DIR)
    assert len(sha) == 64
