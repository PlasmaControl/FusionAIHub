"""Pytest configuration, progressive milestone gates, and environment-safe guards."""

from __future__ import annotations

import importlib
import importlib.util
import os
from pathlib import Path
from typing import Any

import pytest

from . import _support

_E2E_MARKERS = (
    "e2e: opaque-box end-to-end tests for IGNITE on MAST v2 (25 ms)",
    "tier1: Tier 1 core functional and contract tests",
    "tier2: Tier 2 boundary, edge-case, and error-handling tests",
    "tier3: Tier 3 pairwise feature integration tests",
    "tier4: Tier 4 full-workflow real-world application scenarios",
)

MILESTONE_ORDER: dict[str, int] = {
    "DAY0": 0,
    "M1": 1,
    "M2": 2,
    "M3": 3,
    "M4": 4,
    "M5": 5,
    "M6": 6,
}


def pytest_configure(config: pytest.Config) -> None:
    for marker in _E2E_MARKERS:
        config.addinivalue_line("markers", marker)


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("ignite_mast_v2_e2e")
    group.addoption(
        "--require-milestone",
        action="store",
        default=None,
        choices=tuple(MILESTONE_ORDER.keys()),
        help="Fail instead of skipping when deliverables for milestones <= target are missing.",
    )
    group.addoption(
        "--require-phase-a",
        action="store_true",
        default=False,
        help="Alias for --require-milestone=M2 (enforces Phase-A deliverables).",
    )
    group.addoption(
        "--require-final",
        action="store_true",
        default=False,
        help="Alias for --require-milestone=M6 (enforces all M1-M6 deliverables).",
    )


def get_required_milestone_level(config: pytest.Config | None = None) -> int:
    """Determine active strict milestone level from CLI options or environment variables."""
    level = 0
    if config is not None:
        try:
            if config.getoption("--require-final"):
                level = max(level, MILESTONE_ORDER["M6"])
            if config.getoption("--require-phase-a"):
                level = max(level, MILESTONE_ORDER["M2"])
            opt = config.getoption("--require-milestone")
            if opt is not None:
                level = max(level, MILESTONE_ORDER[str(opt).upper()])
        except ValueError:
            pass

    if os.environ.get("IGNITE_E2E_REQUIRE_FINAL", "").strip() in ("1", "true", "TRUE", "yes"):
        level = max(level, MILESTONE_ORDER["M6"])
    if os.environ.get("IGNITE_E2E_REQUIRE_PHASE_A", "").strip() in ("1", "true", "TRUE", "yes"):
        level = max(level, MILESTONE_ORDER["M2"])
    env_ms = os.environ.get("IGNITE_E2E_REQUIRE_MILESTONE", "").strip().upper()
    if env_ms in MILESTONE_ORDER:
        level = max(level, MILESTONE_ORDER[env_ms])
    return level


def gate_or_fail(
    available: bool,
    *,
    milestone: str,
    description: str,
    request: pytest.FixtureRequest | None = None,
) -> None:
    """Proceed if available; skip cleanly before milestone or fail if milestone is required."""
    if available:
        return
    ms = milestone.upper()
    ms_level = MILESTONE_ORDER[ms]
    cfg = request.config if request is not None else None
    active_level = get_required_milestone_level(cfg)
    if active_level >= ms_level:
        pytest.fail(f"[GATE:{ms} STRICT] Required deliverable missing: {description}")
    pytest.skip(f"[GATE:{ms}] Waiting on {ms}: missing {description}")


def require_packages(*names: str) -> None:
    """Guard optional MAST packages (`zarr`, `tokamark`, `MAST_tools`, `h5py`, etc.)."""
    for name in names:
        pytest.importorskip(name)


def v2_module_exists(mod_name: str) -> bool:
    """Safely check if `tokamak_foundation_model.ignite.mast.v2.<mod_name>` exists."""
    pkg = "tokamak_foundation_model.ignite.mast.v2"
    try:
        if importlib.util.find_spec(pkg) is None:
            return False
        return importlib.util.find_spec(f"{pkg}.{mod_name}") is not None
    except ModuleNotFoundError:
        return False


def require_v2_module(
    mod_name: str,
    *,
    milestone: str = "M1",
    request: pytest.FixtureRequest | None = None,
) -> Any:
    """Import and return `ignite.mast.v2.<mod_name>` or gate cleanly."""
    exists = v2_module_exists(mod_name)
    gate_or_fail(
        exists,
        milestone=milestone,
        description=f"module tokamak_foundation_model.ignite.mast.v2.{mod_name}",
        request=request,
    )
    return importlib.import_module(f"tokamak_foundation_model.ignite.mast.v2.{mod_name}")


def require_v2_script(
    script_name: str,
    *,
    milestone: str = "M1",
    request: pytest.FixtureRequest | None = None,
) -> Path:
    """Return path to `scripts/mast/<script_name>` or gate cleanly."""
    p = _support.REPO_ROOT / "scripts" / "mast" / script_name
    gate_or_fail(
        p.is_file(),
        milestone=milestone,
        description=f"script scripts/mast/{script_name}",
        request=request,
    )
    return p


def require_v2_artifact(
    path: Path | str,
    *,
    milestone: str = "M2",
    request: pytest.FixtureRequest | None = None,
    non_empty_dir: bool = False,
) -> Path:
    """Return existing Path under v2_25ms (or absolute) or gate cleanly."""
    p = Path(path)
    if not p.is_absolute():
        p = _support.V2_STORAGE_ROOT / p
    ok = p.exists()
    if ok and non_empty_dir and p.is_dir():
        ok = any(p.iterdir())
    gate_or_fail(
        ok,
        milestone=milestone,
        description=f"artifact {p}",
        request=request,
    )
    return p


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return _support.REPO_ROOT


@pytest.fixture(scope="session")
def v2_storage_root() -> Path:
    return _support.V2_STORAGE_ROOT


@pytest.fixture(scope="session")
def stage2r_root() -> Path:
    return _support.STAGE2R_ROOT


@pytest.fixture(scope="session")
def cache_v1_root() -> Path:
    return _support.CACHE_V1_ROOT
