"""F1 — Branch & Repo Hygiene E2E Tests (Tier 1 & Tier 2).

All F1 tests execute immediately on Day 0 and continue enforcing repo hygiene through M6.
"""

from __future__ import annotations

import ast
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from . import _support


# ---------------------------------------------------------------------------
# Tier 1: Core Hygiene & Boundary Contracts
# ---------------------------------------------------------------------------


@pytest.mark.e2e
@pytest.mark.tier1
def test_f01_t1_git_branch_and_base_ancestor() -> None:
    """F1-T1-1: Branch is nvidia-v2-25ms (or landed on nvidia) off base commit 95ce1a65."""
    branch_res = _support.run_git("rev-parse", "--abbrev-ref", "HEAD")
    assert branch_res.returncode == 0, branch_res.stderr
    branch = branch_res.stdout.strip()
    assert branch in _support.ALLOWED_BRANCHES or branch.startswith(f"{_support.EXPECTED_BRANCH}-"), (
        f"Expected branch in {_support.ALLOWED_BRANCHES!r} (or {_support.EXPECTED_BRANCH}-*), got {branch!r}"
    )

    anc_res = _support.run_git("merge-base", "--is-ancestor", _support.BASE_COMMIT, "HEAD")
    assert anc_res.returncode == 0, (
        f"HEAD is not a descendant of base commit {_support.BASE_COMMIT}: {anc_res.stderr}"
    )


@pytest.mark.e2e
@pytest.mark.tier1
def test_f01_t1_untouched_core_and_stage01_sha256_integrity() -> None:
    """F1-T1-2: All 61 untouched boundary files + scoring/predictor hashes match Day-0 baseline."""
    mismatches: list[str] = []
    for rel_path, expected_sha in _support.UNTOUCHED_FILE_SHA256S.items():
        full_path = _support.REPO_ROOT / rel_path
        if not full_path.is_file():
            mismatches.append(f"MISSING: {rel_path}")
            continue
        actual_sha = _support.sha256_file(full_path)
        if actual_sha != expected_sha:
            mismatches.append(f"MODIFIED: {rel_path} ({actual_sha} != {expected_sha})")
    assert not mismatches, "Untouched boundary files altered:\n" + "\n".join(mismatches)

    diff_res = _support.run_git(
        "diff",
        _support.BASE_COMMIT,
        "--",
        "pyproject.toml",
        "pixi.lock",
        "src/tokamak_foundation_model/ignite/",
    )
    assert diff_res.returncode == 0, diff_res.stderr
    # Only ignite/mast/v2/ may appear if anything under ignite/ changed
    changed = [
        line for line in _support.run_git("diff", "--name-only", _support.BASE_COMMIT).stdout.splitlines() if line
    ]
    for path in changed:
        if path.startswith("src/tokamak_foundation_model/ignite/") and not path.startswith(
            "src/tokamak_foundation_model/ignite/mast/v2/"
        ):
            pytest.fail(f"Forbidden modification under ignite/: {path}")

    from tokamak_foundation_model.ignite.mast import baselines
    from tokamak_foundation_model.ignite.mast.headroom import cheap, direct, floor

    assert baselines.scoring_code_sha256() == _support.SCORING_CODE_SHA256
    assert floor.PREDICTOR_SHA256 == _support.UNTOUCHED_FILE_SHA256S[
        "src/tokamak_foundation_model/ignite/mast/headroom/floor.py"
    ]
    assert cheap.PREDICTOR_SHA256 == _support.UNTOUCHED_FILE_SHA256S[
        "src/tokamak_foundation_model/ignite/mast/headroom/cheap.py"
    ]
    assert direct.PREDICTOR_SHA256 == _support.UNTOUCHED_FILE_SHA256S[
        "src/tokamak_foundation_model/ignite/mast/headroom/direct.py"
    ]


@pytest.mark.e2e
@pytest.mark.tier1
def test_f01_t1_new_code_placement_compliance() -> None:
    """F1-T1-3: Every modified or untracked git file resides strictly within allowed v2 paths."""
    tracked_diff = _support.run_git("diff", "--name-only", _support.BASE_COMMIT)
    assert tracked_diff.returncode == 0, tracked_diff.stderr
    untracked = _support.run_git("ls-files", "--others", "--exclude-standard")
    assert untracked.returncode == 0, untracked.stderr

    all_changed = sorted(
        {
            line.strip()
            for line in (tracked_diff.stdout.splitlines() + untracked.stdout.splitlines())
            if line.strip()
        }
    )
    disallowed = [p for p in all_changed if not _support.is_allowed_v2_relpath(p)]
    assert not disallowed, f"Files changed/added outside allowed v2 boundaries: {disallowed}"


@pytest.mark.e2e
@pytest.mark.tier1
def test_f01_t1_py_sh_isolated_mode_and_nvrtc_preload() -> None:
    """F1-T1-4: scripts/mast/py.sh runs Python in -I isolated mode with NVRTC LD_PRELOAD."""
    code = (
        "import os, sys, tokamak_foundation_model; "
        "print(sys.flags.isolated); "
        "print(os.environ.get('LD_PRELOAD', ''))"
    )
    res = _support.run_py_sh(["-c", code])
    assert res.returncode == 0, f"py.sh failed: {res.stderr}"
    lines = res.stdout.strip().splitlines()
    assert len(lines) >= 2, f"Unexpected output: {res.stdout!r}"
    assert lines[0].strip() == "1", f"Expected sys.flags.isolated == 1, got {lines[0]!r}"
    assert "libnvrtc.so.13" in lines[1], f"Missing NVRTC LD_PRELOAD: {lines[1]!r}"

    # If v2 package already exists, confirm py.sh -I imports it cleanly
    v2_init = _support.REPO_ROOT / "src" / "tokamak_foundation_model" / "ignite" / "mast" / "v2" / "__init__.py"
    if v2_init.is_file():
        res_v2 = _support.run_py_sh(["-c", "import tokamak_foundation_model.ignite.mast.v2; print('ok')"])
        assert res_v2.returncode == 0, res_v2.stderr
        assert res_v2.stdout.strip().endswith("ok")


@pytest.mark.e2e
@pytest.mark.tier1
def test_f01_t1_pixi_collection_compatibility() -> None:
    """F1-T1-5: pixi frozen nvidia env can import e2e helpers without zarr/tokamark."""
    pixi_bin = shutil.which("pixi")
    if pixi_bin is None:
        pytest.skip("pixi binary not found on PATH")
    cmd = [
        pixi_bin,
        "run",
        "--frozen",
        "-e",
        "nvidia",
        "python",
        "-c",
        "import tests.ignite.mast.v2.e2e.conftest as c, tests.ignite.mast.v2.e2e._support as s; print(s.EXPECTED_BRANCH)",
    ]
    res = subprocess.run(cmd, cwd=str(_support.REPO_ROOT), capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, f"pixi frozen nvidia import failed:\n{res.stderr}"
    assert _support.EXPECTED_BRANCH in res.stdout


# ---------------------------------------------------------------------------
# Tier 2: Boundary, Isolation & Negative Repo-Hygiene Checks
# ---------------------------------------------------------------------------


@pytest.mark.e2e
@pytest.mark.tier2
def test_f01_t2_stage2r_read_only_baseline_untouched() -> None:
    """F1-T2-1: Existing stage2r/ and codec_rgb_v2/ baselines remain strictly unmodified."""
    assert _support.STAGE2R_ROOT.is_dir()
    assert _support.CODEC_RGB_V2_PATH.is_file()
    assert _support.sha256_file(_support.CODEC_RGB_V2_PATH) == _support.CODEC_RGB_V2_SHA256
    assert _support.sha256_file(_support.SPLITS_STAGE2R_PATH) == _support.SPLITS_STAGE2R_SHA256

    r8_ckpt = _support.STAGE2R_ROOT / "runs" / "r8_final_eval.pt"
    r9_ckpt = _support.STAGE2R_ROOT / "runs" / "r9_final_eval.pt"
    assert r8_ckpt.is_file() and r8_ckpt.stat().st_size == 660_540_819
    assert r9_ckpt.is_file() and r9_ckpt.stat().st_size == 3_334_471_785

    r8_log = _support.STAGE2R_ROOT / "tokeye" / "cpu_r8_final_forbid_g3" / "mode_fidelity.json"
    assert r8_log.is_file()
    doc = _support.read_json(r8_log)
    assert pytest.approx(doc["omv"]["rollout"]["f1"], rel=1e-6) == _support.STAGE2R_BASELINE["r8_omv_f1"]
    assert pytest.approx(doc["cc"]["rollout"]["f1"], rel=1e-6) == _support.STAGE2R_BASELINE["r8_cc_f1"]


@pytest.mark.e2e
@pytest.mark.tier2
def test_f01_t2_no_forbidden_agent_files_or_code_in_teamwork_dir() -> None:
    """F1-T2-2: No AGENTS.md/GEMINI.md or source/test .py files inside repo .agents/teamwork/."""
    agents_dir = _support.REPO_ROOT / ".agents" / "teamwork"
    if agents_dir.exists():
        bad_names = [
            p
            for p in agents_dir.rglob("*")
            if p.name in ("AGENTS.md", "GEMINI.md") or p.suffix in (".py", ".sh")
        ]
        assert not bad_names, f"Forbidden files in {agents_dir}: {bad_names}"
    # Also ensure no AGENTS.md / GEMINI.md introduced inside v2 directories
    for root in (
        _support.REPO_ROOT / "src" / "tokamak_foundation_model" / "ignite" / "mast" / "v2",
        _support.REPO_ROOT / "tests" / "ignite" / "mast" / "v2",
    ):
        if root.exists():
            found = [p for p in root.rglob("*") if p.name in ("AGENTS.md", "GEMINI.md")]
            assert not found, f"Forbidden agent rule filename in {root}: {found}"


def _expr_contains_models_mast(node: ast.AST | None, str_env: dict[str, str]) -> bool:
    """Heuristically resolve string/Path expressions referencing /models/mast."""
    if node is None:
        return False
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return "/models/mast" in node.value
    if isinstance(node, ast.Name):
        return "/models/mast" in str_env.get(node.id, "")
    if isinstance(node, ast.JoinedStr):
        return any(_expr_contains_models_mast(v, str_env) for v in node.values)
    if isinstance(node, ast.FormattedValue):
        return _expr_contains_models_mast(node.value, str_env)
    if isinstance(node, ast.BinOp):
        return _expr_contains_models_mast(node.left, str_env) or _expr_contains_models_mast(
            node.right, str_env
        )
    if isinstance(node, ast.Call):
        if any(_expr_contains_models_mast(a, str_env) for a in node.args):
            return True
        if any(_expr_contains_models_mast(kw.value, str_env) for kw in node.keywords):
            return True
        if isinstance(node.func, ast.Attribute):
            return _expr_contains_models_mast(node.func.value, str_env)
    if isinstance(node, ast.Attribute):
        return _expr_contains_models_mast(node.value, str_env)
    return False


def _const_str(node: ast.AST | None) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


@pytest.mark.e2e
@pytest.mark.tier2
def test_f01_t2_no_writes_or_chdir_to_models_mast() -> None:
    """F1-T2-3: v2 code & scripts never write to or chdir/exec inside /models/mast/."""
    targets: list[Path] = []
    v2_pkg = _support.REPO_ROOT / "src" / "tokamak_foundation_model" / "ignite" / "mast" / "v2"
    if v2_pkg.is_dir():
        targets.extend(sorted(v2_pkg.rglob("*.py")))
    targets.extend(_support.find_v2_scripts())

    bad_patterns = (
        re.compile(r"""os\.chdir\([^)]*/models/mast"""),
        re.compile(r"""cwd\s*=\s*["'][^"']*/models/mast"""),
        re.compile(r"""open\([^)]*/models/mast[^)]*["'][wa+]"""),
        re.compile(r"""zarr\.open[^(]*\([^)]*/models/mast[^)]*mode\s*=\s*["'][wa]"""),
    )
    path_write_methods = frozenset(
        {"write_text", "write_bytes", "mkdir", "unlink", "rmdir", "rename", "replace", "touch", "chmod"}
    )
    zarr_open_funcs = frozenset({"open", "open_group", "open_array"})
    zarr_write_funcs = frozenset({"save", "save_group", "save_array"})

    violations: list[str] = []
    for file_path in targets:
        text = file_path.read_text(encoding="utf-8")
        for pat in bad_patterns:
            if pat.search(text):
                violations.append(f"{file_path}: matches {pat.pattern}")

        tree = ast.parse(text, filename=str(file_path))
        str_env: dict[str, str] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                if _expr_contains_models_mast(node.value, str_env):
                    for tgt in node.targets:
                        if isinstance(tgt, ast.Name):
                            str_env[tgt.id] = "/models/mast"
            elif isinstance(node, ast.AnnAssign) and node.value is not None:
                if _expr_contains_models_mast(node.value, str_env) and isinstance(node.target, ast.Name):
                    str_env[node.target.id] = "/models/mast"

        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            kw_map = {kw.arg: kw.value for kw in node.keywords if kw.arg}
            # 1. cwd=... pointing to /models/mast
            if "cwd" in kw_map and _expr_contains_models_mast(kw_map["cwd"], str_env):
                violations.append(f"{file_path}:{node.lineno} cwd points to /models/mast")

            # 2. chdir("/models/mast/...")
            func = node.func
            if isinstance(func, ast.Attribute) and func.attr == "chdir":
                if any(_expr_contains_models_mast(a, str_env) for a in node.args):
                    violations.append(f"{file_path}:{node.lineno} os.chdir to /models/mast")
            elif isinstance(func, ast.Name) and func.id == "chdir":
                if any(_expr_contains_models_mast(a, str_env) for a in node.args):
                    violations.append(f"{file_path}:{node.lineno} chdir to /models/mast")

            # 3. Path("/models/mast/...").<write_method>(...) or .open(mode="w"/...)
            if isinstance(func, ast.Attribute):
                if func.attr in path_write_methods and _expr_contains_models_mast(func.value, str_env):
                    violations.append(f"{file_path}:{node.lineno} Path.{func.attr} on /models/mast")
                if func.attr == "open" and _expr_contains_models_mast(func.value, str_env):
                    mode_node = kw_map.get("mode") or (node.args[0] if node.args else None)
                    mode_val = _const_str(mode_node)
                    if mode_val is not None and any(ch in mode_val for ch in ("w", "a", "+", "x")):
                        violations.append(f"{file_path}:{node.lineno} Path.open(mode={mode_val!r}) on /models/mast")

            # 4. builtin open("/models/mast/...", mode)
            if isinstance(func, ast.Name) and func.id == "open":
                path_arg = kw_map.get("file") or (node.args[0] if node.args else None)
                if _expr_contains_models_mast(path_arg, str_env):
                    mode_node = kw_map.get("mode") or (node.args[1] if len(node.args) >= 2 else None)
                    mode_val = _const_str(mode_node)
                    if mode_val is not None and any(ch in mode_val for ch in ("w", "a", "+", "x")):
                        violations.append(f"{file_path}:{node.lineno} open(mode={mode_val!r}) on /models/mast")

            # 5. zarr.open* / zarr.save* / h5py.File on /models/mast with non-read mode
            if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
                mod_name = func.value.id
                if mod_name == "zarr" and func.attr in zarr_write_funcs:
                    if any(_expr_contains_models_mast(a, str_env) for a in node.args):
                        violations.append(f"{file_path}:{node.lineno} zarr.{func.attr} on /models/mast")
                if (mod_name == "zarr" and func.attr in zarr_open_funcs) or (
                    mod_name == "h5py" and func.attr == "File"
                ):
                    path_arg = kw_map.get("store") or kw_map.get("name") or (node.args[0] if node.args else None)
                    if _expr_contains_models_mast(path_arg, str_env):
                        mode_node = kw_map.get("mode") or (node.args[1] if len(node.args) >= 2 else None)
                        mode_val = _const_str(mode_node)
                        # zarr default mode if omitted can be 'a' in some versions; require explicit 'r' or safe check
                        if mode_val is None or mode_val not in ("r", "rb"):
                            violations.append(
                                f"{file_path}:{node.lineno} {mod_name}.{func.attr}(mode={mode_val!r}) on /models/mast"
                            )
    assert not violations, "Forbidden /models/mast/ write or chdir detected:\n" + "\n".join(violations)


@pytest.mark.e2e
@pytest.mark.tier2
def test_f01_t2_pixi_lockfile_strictly_frozen() -> None:
    """F1-T2-4: pyproject.toml & pixi.lock have zero diff vs 95ce1a65 and exact SHA256."""
    res = _support.run_git("diff", _support.BASE_COMMIT, "--", "pyproject.toml", "pixi.lock")
    assert res.returncode == 0, res.stderr
    assert res.stdout.strip() == "", f"pyproject.toml or pixi.lock modified:\n{res.stdout}"
    assert _support.sha256_file(_support.REPO_ROOT / "pyproject.toml") == _support.UNTOUCHED_FILE_SHA256S[
        "pyproject.toml"
    ]
    assert _support.sha256_file(_support.REPO_ROOT / "pixi.lock") == _support.UNTOUCHED_FILE_SHA256S["pixi.lock"]


@pytest.mark.e2e
@pytest.mark.tier2
def test_f01_t2_e2e_suite_has_zero_bare_optional_top_level_imports() -> None:
    """F1-T2-5: No file in tests/ignite/mast/v2/e2e/ bare-imports optional MAST packages or skimage."""
    e2e_dir = Path(__file__).resolve().parent
    forbidden_top = {"zarr", "tokamark", "MAST_tools", "h5py", "cv2", "skimage"}
    violations: list[str] = []

    for py_file in sorted(e2e_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top in forbidden_top or "ignite.mast.v2" in alias.name:
                        violations.append(f"{py_file.name}:{node.lineno} import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                top = mod.split(".")[0]
                if top in forbidden_top or "ignite.mast.v2" in mod:
                    violations.append(f"{py_file.name}:{node.lineno} from {mod} import ...")
        # Also verify skimage is never imported even inside functions in e2e tests
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".")[0] == "skimage":
                        violations.append(f"{py_file.name}:{node.lineno} forbidden skimage import")
            elif isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == "skimage":
                violations.append(f"{py_file.name}:{node.lineno} forbidden skimage import")

    assert not violations, "Top-level optional/forbidden imports detected:\n" + "\n".join(violations)
