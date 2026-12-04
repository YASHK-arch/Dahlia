"""Runtime environment, repo root, CUDA interpreter, and Character DNA detection."""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path
from typing import Any

import bpy

_MARKER_CONFIG_FILE = Path.home() / ".dahlia_repo_root"


def _is_valid_repo_root(path: Path | None) -> bool:
    if path is None or not path.is_dir():
        return False
    return (path / "engines" / "facial_micro_tuning").is_dir() and (
        path / "engines" / "im2haircut_metahuman"
    ).is_dir()


def resolve_repo_root(preferred: str | Path | None = None) -> Path:
    """Locate the consolidated Dahlia repository root cleanly across repo or installed extension runs."""
    candidates: list[Path] = []
    if preferred:
        candidates.append(Path(bpy.path.abspath(str(preferred))))

    scene = getattr(bpy.context, "scene", None)
    if scene is not None and hasattr(scene, "dahlia_pipeline"):
        dp = scene.dahlia_pipeline
        if getattr(dp, "repo_root", ""):
            candidates.append(Path(bpy.path.abspath(dp.repo_root)))

    env_root = os.environ.get("DAHLIA_REPO_ROOT")
    if env_root:
        candidates.append(Path(env_root))

    if _MARKER_CONFIG_FILE.is_file():
        try:
            saved = _MARKER_CONFIG_FILE.read_text(encoding="utf-8").strip()
            if saved:
                candidates.append(Path(saved))
        except OSError:
            pass

    here = Path(__file__).resolve()
    candidates.extend(here.parents)
    candidates.extend(
        [
            Path.home() / "Desktop" / "Lifelike_reconstruction",
            Path.home() / "Desktop" / "Dahlia",
        ]
    )

    for cand in candidates:
        if _is_valid_repo_root(cand):
            return cand

    # Last-resort fallback to parent of combined_layer if running from source layout.
    if len(here.parents) >= 3:
        return here.parents[2]
    return Path.cwd()


def resolve_engine_script(engine_name: str, script_name: str, preferred_root: str | Path | None = None) -> Path:
    """Resolve `<repo_root>/engines/<engine_name>/scripts/<script_name>`."""
    root = resolve_repo_root(preferred_root)
    return root / "engines" / engine_name / "scripts" / script_name


def resolve_output_dir(subdir: str = "", preferred_root: str | Path | None = None) -> Path:
    """Resolve `<repo_root>/outputs/<subdir>`."""
    root = resolve_repo_root(preferred_root)
    out = root / "outputs"
    return out / subdir if subdir else out


def resolve_pytorch_python(preferred: str | Path | None = None) -> Path | None:
    """Locate a CUDA-capable Python executable for external neural engines."""
    candidates: list[Path] = []
    if preferred:
        candidates.append(Path(bpy.path.abspath(str(preferred))))

    scene = getattr(bpy.context, "scene", None)
    if scene is not None and hasattr(scene, "dahlia_pipeline"):
        p = getattr(scene.dahlia_pipeline, "pytorch_python_exe", "")
        if p:
            candidates.append(Path(bpy.path.abspath(p)))

    env_py = os.environ.get("DAHLIA_PYTORCH_PYTHON")
    if env_py:
        candidates.append(Path(env_py))

    home = Path.home()
    candidates.extend(
        [
            home / "anaconda3" / "envs" / "doom311" / "python.exe",
            home / "miniconda3" / "envs" / "doom311" / "python.exe",
            home / "anaconda3" / "envs" / "doom311" / "bin" / "python",
            resolve_repo_root(None) / "external_engines" / "Hunyuan3D-2" / ".venv" / "Scripts" / "python.exe",
        ]
    )

    which_py = shutil.which("python")
    if which_py:
        candidates.append(Path(which_py))

    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def detect_active_character_prefix(preferred: str | None = None) -> str | None:
    """Detect the active MetaHuman `<char>_head_lod0_mesh` prefix in the current Blender scene."""
    if preferred and bpy.data.objects.get(f"{preferred}_head_lod0_mesh") is not None:
        return preferred

    active = getattr(bpy.context, "active_object", None)
    if active is not None:
        for suffix in ("_head_lod0_mesh", "_body_lod0_mesh", "_face_gui", "_hair", "_i2h_hair", "_head_rig"):
            if active.name.endswith(suffix):
                cand = active.name[: -len(suffix)]
                if bpy.data.objects.get(f"{cand}_head_lod0_mesh") is not None:
                    return cand

    for obj in bpy.data.objects:
        if obj.type == "MESH" and obj.name.endswith("_head_lod0_mesh"):
            return obj.name[: -len("_head_lod0_mesh")]
    return None


def detect_legacy_module_conflicts() -> list[str]:
    """Detect legacy standalone extensions that share Scene properties with Dahlia Studio."""
    conflicts: list[str] = []
    legacy_scene_props = {
        "character_assembly": "character_assembly",
        "facial_micro_tuning": "facial_micro_tuning",
        "im2haircut_metahuman": "im2haircut_metahuman",
    }
    scene = getattr(bpy.context, "scene", None)
    for mod_key, prop_name in legacy_scene_props.items():
        if scene is not None and hasattr(scene, prop_name):
            conflicts.append(mod_key)
            continue
        for loaded_name in sys.modules:
            if (
                loaded_name.endswith(f".{mod_key}")
                and "dahlia_studio" not in loaded_name
                and "combined_layer" not in loaded_name
            ):
                conflicts.append(mod_key)
                break
    return sorted(set(conflicts))


def check_environment(scene: bpy.types.Scene | None = None) -> dict[str, Any]:
    """Return a structured environment & dependency status report for UI and MCP agents."""
    from ..modules.character_assembly.dna_bridge import (
        get_character_dna_module,
        is_character_dna_available,
        list_rig_instances,
    )

    scene = scene or getattr(bpy.context, "scene", None)
    repo_root = resolve_repo_root()
    py_exe = resolve_pytorch_python()
    dna_mod = get_character_dna_module()
    dna_version = None
    if dna_mod is not None and hasattr(dna_mod, "bl_info"):
        ver = dna_mod.bl_info.get("version")
        dna_version = ".".join(str(x) for x in ver) if isinstance(ver, (tuple, list)) else str(ver)

    active_char = detect_active_character_prefix()
    ext_dir = repo_root / "external_engines"
    return {
        "blender_version": ".".join(str(v) for v in bpy.app.version),
        "repo_root": str(repo_root),
        "repo_root_valid": _is_valid_repo_root(repo_root),
        "character_dna_available": is_character_dna_available(),
        "character_dna_version": dna_version,
        "rig_instances": [inst.name for inst in list_rig_instances(scene)],
        "active_character": active_char,
        "pytorch_python": str(py_exe) if py_exe else None,
        "pytorch_available": py_exe is not None,
        "engines": {
            "facial_micro_tuning": (
                repo_root / "engines" / "facial_micro_tuning" / "scripts" / "03_run_inverse_tuning.py"
            ).is_file(),
            "im2haircut_metahuman": (
                repo_root / "engines" / "im2haircut_metahuman" / "scripts" / "02_reconstruct_ponytail_groom.py"
            ).is_file(),
            "hunyuan3d_2_local": (ext_dir / "Hunyuan3D-2").is_dir(),
            "fashioncraft_local": (ext_dir / "fashioncraft").is_dir(),
            "cloth2tex_local": (ext_dir / "Cloth2Tex").is_dir(),
        },
        "mcp_bridge_active": "dahlia_mcp" in bpy.app.driver_namespace,
    }
