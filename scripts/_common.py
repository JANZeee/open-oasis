from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/fixed_f02.yaml"
ASSET_MANIFEST = ROOT / "reproduction/fixed_f02/MANIFEST.sha256"


def config_path(path: str | Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else ROOT / value


def load_config(path: str | Path = CONFIG) -> dict:
    # JSON is a strict subset of YAML, so the config needs no YAML dependency.
    return json.loads(config_path(path).read_text(encoding="utf-8"))


def runtime_environment(
        config_path: str | Path = CONFIG, **updates: str) -> dict[str, str]:
    config = load_config(config_path)
    environment = os.environ.copy()
    environment.update({
        "OPEN_OASIS_ROOT": str(ROOT),
        "OASIS_CHECKPOINT": str(ROOT / config["base_weights"]["oasis"]),
        "OASIS_VAE_CHECKPOINT": str(ROOT / config["base_weights"]["vae"]),
    })
    environment.update({key: str(value) for key, value in updates.items()})
    return environment


def verify_bundled_assets() -> None:
    failures = []
    for line in ASSET_MANIFEST.read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        expected, relative = line.split("  ", 1)
        path = ROOT / relative
        if not path.is_file():
            failures.append(f"missing: {relative}")
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != expected:
            failures.append(f"checksum mismatch: {relative}")
    if failures:
        raise RuntimeError("\n".join(failures))


def check_base_weights(
        required: bool, config_path: str | Path = CONFIG) -> bool:
    config = load_config(config_path)
    paths = [
        ROOT / config["base_weights"]["oasis"],
        ROOT / config["base_weights"]["vae"],
    ]
    present = all(path.is_file() for path in paths)
    if required and not present:
        missing = ", ".join(str(path.name) for path in paths if not path.is_file())
        raise FileNotFoundError(
            f"missing base weights: {missing}; run scripts/download_weights.py")
    return present


def run(module: str, environment: dict[str, str]) -> None:
    environment = environment.copy()
    source_root = str(ROOT / "src")
    existing_path = environment.get("PYTHONPATH")
    environment["PYTHONPATH"] = (
        source_root if not existing_path
        else source_root + os.pathsep + existing_path
    )
    subprocess.run(
        [sys.executable, "-m", module],
        cwd=ROOT,
        env=environment,
        check=True,
    )
