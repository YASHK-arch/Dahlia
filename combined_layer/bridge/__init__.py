"""Unified dependency, path, and Character DNA bridge for Dahlia Studio."""

from .dependency_manager import (
    check_environment,
    detect_active_character_prefix,
    detect_legacy_module_conflicts,
    resolve_engine_script,
    resolve_output_dir,
    resolve_pytorch_python,
    resolve_repo_root,
)

__all__ = [
    "check_environment",
    "detect_active_character_prefix",
    "detect_legacy_module_conflicts",
    "resolve_engine_script",
    "resolve_output_dir",
    "resolve_pytorch_python",
    "resolve_repo_root",
]
