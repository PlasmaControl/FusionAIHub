"""Shared constants, SHA256 baselines, and subprocess helpers for MAST v2 E2E tests.

Strictly stdlib-only at module top level so pytest collection never fails in either
`scripts/mast/py.sh` or `pixi run --frozen -e nvidia`.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

REPO_ROOT: Path = Path(__file__).resolve().parents[5]
BASE_COMMIT: str = "95ce1a65382c432742e2da56ac89f7c7543f1510"
EXPECTED_BRANCH: str = "nvidia-v2-25ms"
ALLOWED_BRANCHES: tuple[str, ...] = ("nvidia-v2-25ms", "nvidia", "nathan_dev")

V2_STORAGE_ROOT: Path = Path("/models/intermediate/mast/v2_25ms")
STAGE2R_ROOT: Path = Path("/models/intermediate/mast/stage2r")
CACHE_V1_ROOT: Path = Path("/models/intermediate/mast/cache/v1")
TOKAMARK_V1_ROOT: Path = Path("/models/mast/tokamark/v1")
LEVEL1_ACT_ROOT: Path = Path("/models/mast/fairmast/level1_act")
LEVEL2_ROOT: Path = Path("/models/mast/fairmast/level2")
FRAMES_RGB_V1_ROOT: Path = Path("/models/intermediate/mast/camera/frames_rgb_v1")
CODEC_RGB_V2_PATH: Path = Path("/models/intermediate/mast/camera/codec_rgb_v2/codec_final.pt")
SPLITS_STAGE2R_PATH: Path = Path("/models/intermediate/mast/stage2r/frame_codes_v1b/splits.json")
TOKEYE_CKPT_PATH: Path = Path("/models/tokeye_dl/big_tf_unet/big_tf_unet_251210.pt")

CODEC_RGB_V2_SHA256: str = "4836c37ef5ef0a5252f8483d0cdf547adea543533890a518f0e21858c829d0ee"
CACHE_V1_MANIFEST_SHA256: str = "dfc62f4edb4b9baecf10ed831517eadfb7c99f4d4a4a7ef4dbd6117502deeb67"
CACHE_V1_STATS_SHA256: str = "e90bbf2f149d82f46a0a14bd68b6ca2c078898bb5bb9b875f48457fde1e49e27"
SPLITS_STAGE2R_SHA256: str = "41231939379391976836b6c385f99d091c8a3867c09f3698980f03c20d133524"
SCORING_CODE_SHA256: str = "173e27472c3b7b9c5aea6d6e4ff0bd8e2f079dd8660d864ad499c497051f6573"

# Canonical sample shots verified on disk in cache/v1, tokamark/v1, level1_act, level2, frames_rgb_v1
SHOT_FULL: int = 23403
SHOT_CC_ONLY: int = 11789
SHOT_NO_ANB_NO_MIRNOV: int = 11766
SHOT_SHORT_14: int = 11806
SHOT_SHORT_7: int = 12285
SHOT_LONG_25: int = 17545
SHOT_LONG_26: int = 20126
SHOT_NO_PLASMA: int = 13209
SHOT_CAMERA_OK: int = 19385

# Frozen split sizes
EXPECTED_SPLIT_COUNTS: dict[str, int] = {"train": 8963, "val": 1115, "test": 1110}

# Stage2r baseline reference metrics (Runs 8 & 9, read-only)
STAGE2R_BASELINE: dict[str, float] = {
    "r8_omv_f1": 0.12163582880688309,
    "r8_cc_f1": 0.10832357464045642,
    "r8_med_nrmse": 0.057,
    "r9_omv_f1": 0.20742592022368025,
    "r9_cc_f1": 0.13880265752686996,
    "r9_med_nrmse": 0.061,
    "persist_omv_f1": 0.18884095244640947,
    "persist_cc_f1": 0.13970466272549148,
}

# 61 strictly untouched repository boundary files with Day-0 SHA256s at 95ce1a65
UNTOUCHED_FILE_SHA256S: dict[str, str] = {
    "pyproject.toml": "f55c1aa8c66ae8e4008ae6994a92e8a0deef4c1b30100323f12f578478672ec9",
    "pixi.lock": "99db13c9c21ebc115c3a7a13e7cb39fb5c44e6befc11a69f4ddd5311c21b018a",
    # 34 files under src/tokamak_foundation_model/ignite/*.py
    "src/tokamak_foundation_model/ignite/__init__.py": "2bbf550354bfc30d19b4416aa9086dbcb42f6c24346f24599eb82d45c0cca537",
    "src/tokamak_foundation_model/ignite/attention.py": "fbbadc8f665c4a08b407266ddf606dd4afcd6bd69740111ace326d978ae2b500",
    "src/tokamak_foundation_model/ignite/codec.py": "a1532d6453deee9eab73670891d2717c6b472cbeebc09e85d046662eb8552fb3",
    "src/tokamak_foundation_model/ignite/config.py": "107c26aa6885cb691ef690988c4589f921f8ff48c9233b55ad26f0c4670e264a",
    "src/tokamak_foundation_model/ignite/data.py": "2232e37ff8efd315fe8bf47f0eea174f5fb8e92d54039d63dc2106a4cd986474",
    "src/tokamak_foundation_model/ignite/discriminator.py": "b697ca730e0245fe3f2353c36c98094b0d71cd4cf802092a7def1a399a4fd97e",
    "src/tokamak_foundation_model/ignite/dynamics.py": "fc9ba1352abd7db60fe66bd1093034a1b3c38c561452feaee9d071c6cc5c9c30",
    "src/tokamak_foundation_model/ignite/dynamics_config.py": "dea0ac0d6d68d8a5deec457562c42aa21a9707871c682b3c452f3c93b3160821",
    "src/tokamak_foundation_model/ignite/eval_dynamics.py": "11d4753bcb86867b76649e96ffc75bcfd5875043e3b18812e6b9db9b1bac16ef",
    "src/tokamak_foundation_model/ignite/fastts_codec.py": "a5e570f79a2ea429573b6ed131086b042857428cca4694a52cfd87c6a404284a",
    "src/tokamak_foundation_model/ignite/fastts_discriminator.py": "333feba37f7df0d6ba172244b06f61b2beb1470739dea85366458ab26a3e5d5e",
    "src/tokamak_foundation_model/ignite/fastts_nets.py": "de7631c760c3074c1717381232bde29c7e67476c518a1851606e2a91fde7f208",
    "src/tokamak_foundation_model/ignite/fastts_quantizer.py": "361b4b82484eabe185d638a4958202d722dbc797a1a827733062ef5c57df7259",
    "src/tokamak_foundation_model/ignite/fastts_train.py": "845f93630d4fddada281b69903133083af6c8f57627a3bdd40d2c2c81114ef31",
    "src/tokamak_foundation_model/ignite/frame_layout.py": "ad3ebaad6bf1638c39f4744ef09110b035273a5eec0ffc0522d38a8e612c4baf",
    "src/tokamak_foundation_model/ignite/gate.py": "18ce51cdf27d0282ca37c33e1ff9b7f61283f104500cdf782f37f5c789d86fed",
    "src/tokamak_foundation_model/ignite/losses.py": "9095bd8343f537c3f4eb536fad56172a6a575d5e7d63e6a77d4bffefc2e2ca51",
    "src/tokamak_foundation_model/ignite/maskgit.py": "eb5a6716617bb1dbc787903c69ada16384cae39e1d9cfb6585fa4117722e5632",
    "src/tokamak_foundation_model/ignite/nets.py": "4fc6a51cbbee72922f68fb4e8ccd745eb9cedc843f60add8951a6d77e1ef032b",
    "src/tokamak_foundation_model/ignite/quantizer.py": "9859c65332cd0540a81c69c554fdef6496c5d31950f64c68e524242ea95f2a5e",
    "src/tokamak_foundation_model/ignite/sampling.py": "397b97d2e6621b6e5eae6e45d51e4ba5f14baf532462c4bee147b0c3c89cd9e5",
    "src/tokamak_foundation_model/ignite/scoring.py": "8acdbc44307c2e2cea0d2f674564a815ec5d2406dc421f84b2b7451281a90255",
    "src/tokamak_foundation_model/ignite/selfforce.py": "6691cf399a15412e7d5197c661bac6ea9749acbeb0aa3f5abade1e65f7f8c64c",
    "src/tokamak_foundation_model/ignite/slow_ts_codec.py": "1dac8aedfc6f2b3596fdf2dd5c6a78f858e0c7c7fee27df537f627f79007432f",
    "src/tokamak_foundation_model/ignite/slow_ts_nets.py": "df70724d61c55faae061bbaad5ff611a5905486356604b9382ea1b082605d694",
    "src/tokamak_foundation_model/ignite/slow_ts_quantizer.py": "21eea2434a68b49ed02a970eb8a4be197ecc0b56dc82f176719562a10660ea79",
    "src/tokamak_foundation_model/ignite/spike.py": "370335bdba8d672533fb4063106bec51250b861a588bfba9e6c0d4292de9a105",
    "src/tokamak_foundation_model/ignite/text_embed.py": "518bcc799bf354f65addc64ca076db3995fc979d392cb544ea39275e264e6fb7",
    "src/tokamak_foundation_model/ignite/train_codec.py": "8716bf018610168ef856b768320199b86f3869250eeadbaaf6228b204fd9a44d",
    "src/tokamak_foundation_model/ignite/train_dynamics.py": "b061ce8859d58c1d176d4c2cc13b01e3ac0156a1fd1522c6e6b7ae95f1dd4916",
    "src/tokamak_foundation_model/ignite/video_codec.py": "3ce5895e31e90bad1cd0bc5851f8ab9800b7df76590d2e139f8ff0b09822bf8d",
    "src/tokamak_foundation_model/ignite/video_discriminator.py": "7b07f23dec0da990d3f0434c68f8185b5d5f17cca9dda7dc61bd55b52854de64",
    "src/tokamak_foundation_model/ignite/video_nets.py": "571884a3678758443b58027a7e117cf9f3cf88ca6a578c8b3140b10143569c1a",
    "src/tokamak_foundation_model/ignite/video_quantizer.py": "5dd880b06c55c65c795bb37e7aaf6ec6fdc65ba85ef8894ff0a503197b1a22e7",
    # 25 Stage-0 & Stage-1 files under src/tokamak_foundation_model/ignite/mast/
    "src/tokamak_foundation_model/ignite/mast/harness.py": "8c0ce3f317c073b57dc74dc1a1a74efa62ef136dc3a4b9b12a0d267ef5253ff1",
    "src/tokamak_foundation_model/ignite/mast/tasks.py": "88656a13f60580b3291a7155958bc4d842844618e7bd2dcaad91cab26bb6c520",
    "src/tokamak_foundation_model/ignite/mast/baselines.py": "6361feef238af0a59a9bbdf8aeba16f10719f2a467ca78135f80b50d6166eb2a",
    "src/tokamak_foundation_model/ignite/mast/headroom/floor.py": "829bccf5a6eb44419f18f702488da1262706d398259ae040deb31c12066ed171",
    "src/tokamak_foundation_model/ignite/mast/headroom/cheap.py": "7d97c8a7be9f44db5cdf5cfe6c3de6bd2e0c7e2c54572022167bd27fcee55f7a",
    "src/tokamak_foundation_model/ignite/mast/headroom/direct.py": "b13327d2bf9aca3aa6298d005a69f76d5e132de06e9b6797c2c4e076d782a61c",
    "src/tokamak_foundation_model/ignite/mast/tokenizers/__init__.py": "c43c2b25f893d7e5ff82406e17f0f36e6f5168ddebd7d7085e8eef9083374757",
    "src/tokamak_foundation_model/ignite/mast/tokenizers/assign.py": "8def239e64b0b3e8b4511784f27dcb79b966821d3356b2b4b2e12dc706021090",
    "src/tokamak_foundation_model/ignite/mast/tokenizers/codecs.py": "9fdd2b31615cc2ef20413765f9b6808d2c2aaa9ca761b9c55883fa370dc9b712",
    "src/tokamak_foundation_model/ignite/mast/tokenizers/fit.py": "0f5db017509b4a223a03ba7338fe4ccb806b1380ab16b8da98873b4d90b91f03",
    "src/tokamak_foundation_model/ignite/mast/tokenizers/floor.py": "e56d314dca3e28cd97028edde970337fddac8d43cf254815df94258107f0b339",
    "src/tokamak_foundation_model/ignite/mast/tokenizers/frames.py": "343c94d06042fb9fd1f74f9f58e60738736ff769d04d7a773b31ea27d178dd5a",
    "src/tokamak_foundation_model/ignite/mast/tokenizers/gate.py": "2e3aff5bcc46c882ec34ddaf584ab3618a74c7c348eca72f2b00c11d72a2d033",
    "src/tokamak_foundation_model/ignite/mast/tokenizers/grid.py": "7ef3d9d2283ef3461dc08fda286550e4e30d30653782331000abcb8fcd44f859",
    "src/tokamak_foundation_model/ignite/mast/tokenizers/ladder.py": "1f66871d30fc4cb93c0ab6a4c045ec93fac8ae399a94622e5115c818d8668b7b",
    "src/tokamak_foundation_model/ignite/mast/tokenizers/learned/__init__.py": "daf5157584cc4ed20ac0b4efdf580b359a93844cd2c792a474825ad0df52ccd4",
    "src/tokamak_foundation_model/ignite/mast/tokenizers/learned/build.py": "1d1811580ffd8151b4847e4d471dda09a778cec4f59742e507d25000517b544f",
    "src/tokamak_foundation_model/ignite/mast/tokenizers/learned/compare.py": "79d2ee32fdee1a5725a311a0a033bac613255ea84359f98cf9405083a5d64768",
    "src/tokamak_foundation_model/ignite/mast/tokenizers/learned/fluct.py": "218f78d494cf32fff889a909cd47f0c7aa68cd778c93744d5b7c565f9654ff16",
    "src/tokamak_foundation_model/ignite/mast/tokenizers/learned/identity.py": "68fcc69b59c0866c23458c70c68e3343c413879599aec8771204eb1613dd747a",
    "src/tokamak_foundation_model/ignite/mast/tokenizers/learned/nets.py": "ba82392c9049e39e7e343e04b4991f1e582cf2872a24f41d1c8eb071cc98ea64",
    "src/tokamak_foundation_model/ignite/mast/tokenizers/learned/quantizer.py": "2be324e39f3e5d288f379a26d0724767fb6f4d97e6d094e8b523b2cb376c7a58",
    "src/tokamak_foundation_model/ignite/mast/tokenizers/learned/recode.py": "96fdd97c288b505662ad378dcf1c6070e8217b27b0563fd82a24da4f3f7d87e6",
    "src/tokamak_foundation_model/ignite/mast/tokenizers/learned/store.py": "d8f9ed28d0f2607d82e300cf262d1c31a0401bdb05cb94d2e2772dc873f4a3fb",
    "src/tokamak_foundation_model/ignite/mast/tokenizers/learned/train.py": "add1f68f81198aa4b0318e9faa3ffcdba491446a001e6732940a94eba57d9f93",
}


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(Path(path), "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def run_git(*args: str, timeout: float = 30.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(REPO_ROOT), *args],
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def run_py_sh(
    args: Sequence[str],
    *,
    timeout: float = 60.0,
    env_extra: Mapping[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)
    return subprocess.run(
        ["bash", str(REPO_ROOT / "scripts" / "mast" / "py.sh"), *args],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=timeout,
        env=env,
    )


def read_json(path: Path | str) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_frozen_splits() -> dict[str, list[int]]:
    """Return frozen MAST splits from v2 cache if materialized, else stage2r baseline."""
    v2_splits = V2_STORAGE_ROOT / "cache" / "splits.json"
    src = v2_splits if v2_splits.is_file() else SPLITS_STAGE2R_PATH
    raw = read_json(src)
    return {k: [int(s) for s in raw[k]] for k in ("train", "val", "test")}


def find_v2_scripts(prefix: str = "v2_") -> list[Path]:
    scripts_dir = REPO_ROOT / "scripts" / "mast"
    if not scripts_dir.is_dir():
        return []
    return sorted(p for p in scripts_dir.glob(f"{prefix}*.py") if p.is_file())


def find_first_existing(candidates: Sequence[Path | str]) -> Path | None:
    for item in candidates:
        p = Path(item)
        if p.exists():
            return p
    return None


def is_allowed_v2_relpath(rel_path: str) -> bool:
    """Verify whether a changed git path stays within v2 boundaries."""
    norm = rel_path.replace("\\", "/").lstrip("./")
    if norm.startswith("src/tokamak_foundation_model/ignite/mast/v2/"):
        return True
    if norm.startswith("scripts/mast/v2_") and norm.endswith(".py"):
        return True
    if norm.startswith("tests/ignite/mast/v2/"):
        return True
    if norm in ("mkdocs.yml", "docs/models/ignite-mast-handoff.md"):
        return True
    if norm.startswith("docs/models/ignite-mast-v2") and norm.endswith(".md"):
        return True
    return False
