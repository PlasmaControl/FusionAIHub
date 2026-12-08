"""Hygiene & CLI smoke checks verifying untouched legacy files and clean v3 imports/scripts."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]

FORBIDDEN_MODIFIED_PREFIXES = (
    "src/tokamak_foundation_model/ignite/mast/v2/",
    "pyproject.toml",
    "pixi.lock",
)

OWNED_V3_SCRIPTS = (
    "scripts/mast/v3_fit_m1.py",
    "scripts/mast/v3_train_spectro.py",
    "scripts/mast/v3_train_fastts.py",
    "scripts/mast/v3_phase_a_report.py",
    "scripts/mast/v3_build_cache.py",
)


def test_legacy_v2_and_core_ignite_files_untouched():
    proc = subprocess.run(
        ["git", "diff", "--name-only", "HEAD"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    modified = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    for path in modified:
        for pref in FORBIDDEN_MODIFIED_PREFIXES:
            assert not path.startswith(pref), f"Forbidden file modified: {path}"
        # Direct files under src/tokamak_foundation_model/ignite/*.py must stay untouched
        if path.startswith("src/tokamak_foundation_model/ignite/") and path.count("/") == 3:
            raise AssertionError(f"Core ignite module modified: {path}")


def test_v3_package_imports_cleanly_and_scripts_have_valid_cli():
    import tokamak_foundation_model.ignite.mast.v3 as v3

    assert v3.DT_FRAME_S == 0.005
    assert v3.TOTAL_TOKENS_PER_FRAME_V3 == 527
    assert len(v3.CANONICAL_MODALITIES_V3) == 13
    assert len(v3.BENCHMARK_WINDOWS) == 17

    for rel in OWNED_V3_SCRIPTS:
        script_path = REPO_ROOT / rel
        assert script_path.is_file(), f"Missing script {rel}"
        proc = subprocess.run(
            [sys.executable, str(script_path), "--help"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, f"{rel} --help failed:\n{proc.stderr}"
        assert "usage:" in proc.stdout.lower()
