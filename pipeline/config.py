"""Shared path and runtime configuration for the Dahlia pipeline orchestrator."""

from __future__ import annotations

import os
import shutil
from pathlib import Path


def get_repo_root() -> Path:
    env_root = os.environ.get("DAHLIA_REPO_ROOT")
    if env_root and Path(env_root).is_dir():
        return Path(env_root).resolve()
    return Path(__file__).resolve().parents[1]


def find_pytorch_python() -> Path | None:
    env_py = os.environ.get("DAHLIA_PYTORCH_PYTHON")
    if env_py and Path(env_py).is_file():
        return Path(env_py)
    home = Path.home()
    for cand in (
        home / "anaconda3" / "envs" / "doom311" / "python.exe",
        home / "miniconda3" / "envs" / "doom311" / "python.exe",
        get_repo_root() / "external_engines" / "Hunyuan3D-2" / ".venv" / "Scripts" / "python.exe",
    ):
        if cand.is_file():
            return cand
    found = shutil.which("python")
    return Path(found) if found else None
