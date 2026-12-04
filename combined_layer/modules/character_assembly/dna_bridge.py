"""Integration bridge between Character Assembly and the Character DNA addon."""

from __future__ import annotations

import contextlib
import logging
import sys
from collections.abc import Generator
from pathlib import Path
from types import ModuleType
from typing import Any

import bpy


logger = logging.getLogger(__name__)

DNA_ADDON_NAMES = ("character_dna", "character_dna_pro")


def get_character_dna_module() -> ModuleType | None:
    """Locate the loaded character_dna addon/extension module in sys.modules."""
    for mod_name, mod in list(sys.modules.items()):
        if mod is None:
            continue
        leaf = mod_name.rsplit(".", 1)[-1]
        if leaf in DNA_ADDON_NAMES and hasattr(mod, "bl_info"):
            return mod
    for mod_name, mod in list(sys.modules.items()):
        if mod is None:
            continue
        if mod_name in DNA_ADDON_NAMES or any(mod_name.endswith(f".{n}") for n in DNA_ADDON_NAMES):
            return mod
    return None


def is_character_dna_available() -> bool:
    """Return True if Character DNA is installed, enabled, and exposes its scene properties."""
    scene = getattr(bpy.context, "scene", None)
    if scene is not None and any(hasattr(scene, name) for name in DNA_ADDON_NAMES):
        return True
    return hasattr(bpy.ops, "character_dna") and hasattr(bpy.ops.character_dna, "import_dna")


def get_dna_scene_properties(scene: bpy.types.Scene | None = None) -> Any | None:
    """Return Character DNA's scene PropertyGroup (`scene.character_dna` or `scene.character_dna_pro`)."""
    scene = scene or getattr(bpy.context, "scene", None)
    if scene is None:
        return None
    for name in DNA_ADDON_NAMES:
        props = getattr(scene, name, None)
        if props is not None and hasattr(props, "rig_instance_list"):
            return props
    return None


def get_dna_wm_properties() -> Any | None:
    """Return Character DNA's WindowManager PropertyGroup."""
    wm = getattr(bpy.context, "window_manager", None)
    if wm is None:
        return None
    for name in DNA_ADDON_NAMES:
        props = getattr(wm, name, None)
        if props is not None:
            return props
    return None


@contextlib.contextmanager
def suspend_dna_evaluation() -> Generator[None, None, None]:
    """Temporarily pause Character DNA dependency-graph evaluation during assembly mutations."""
    wm_props = get_dna_wm_properties()
    prev = getattr(wm_props, "evaluate_dependency_graph", True) if wm_props else True
    if wm_props is not None and hasattr(wm_props, "evaluate_dependency_graph"):
        wm_props.evaluate_dependency_graph = False
    try:
        yield
    finally:
        if wm_props is not None and hasattr(wm_props, "evaluate_dependency_graph"):
            wm_props.evaluate_dependency_graph = prev


def list_rig_instances(scene: bpy.types.Scene | None = None) -> list[Any]:
    """Return all Character DNA RigInstances in the scene."""
    props = get_dna_scene_properties(scene)
    if props is None:
        return []
    return list(props.rig_instance_list)


def find_rig_instance(name: str, scene: bpy.types.Scene | None = None) -> Any | None:
    """Find an existing Character DNA RigInstance by character name."""
    for inst in list_rig_instances(scene):
        if inst.name == name:
            return inst
    return None


def get_active_rig_instance(scene: bpy.types.Scene | None = None) -> Any | None:
    """Return the currently active RigInstance from Character DNA."""
    props = get_dna_scene_properties(scene)
    if props is None or len(props.rig_instance_list) == 0:
        return None
    idx = max(0, min(props.rig_instance_list_active_index, len(props.rig_instance_list) - 1))
    return props.rig_instance_list[idx]


def ensure_dna_imported(
    character_name: str,
    head_dna_path: Path | None,
    body_dna_path: Path | None,
    import_face_board: bool = True,
    maps_folder: Path | None = None,
) -> Any | None:
    """Ensure the character's Head and Body DNA are imported via Character DNA, or reuse existing RigInstance."""
    existing = find_rig_instance(character_name)
    if existing is not None and (existing.head_mesh or existing.body_mesh):
        logger.info(f"Reusing existing Character DNA RigInstance '{character_name}'")
        return existing

    # Fallback: check if objects `<character_name>_head_lod0_mesh` already exist in scene even if RigInstance list varies
    head_obj = bpy.data.objects.get(f"{character_name}_head_lod0_mesh")
    body_obj = bpy.data.objects.get(f"{character_name}_body_lod0_mesh")
    if head_obj is not None or body_obj is not None:
        for inst in list_rig_instances():
            if inst.head_mesh == head_obj or inst.body_mesh == body_obj:
                return inst

    if not is_character_dna_available():
        raise RuntimeError(
            "Character DNA addon is not enabled in Blender. Please enable 'Character DNA' first."
        )

    # Ensure object mode and unit scale 1.0 before invoking character_dna.import_dna
    if bpy.context.mode != "OBJECT":
        with contextlib.suppress(Exception):
            bpy.ops.object.mode_set(mode="OBJECT")

    if bpy.context.scene and round(bpy.context.scene.unit_settings.scale_length, 2) != 1.0:
        bpy.context.scene.unit_settings.scale_length = 1.0

    primary_dna = head_dna_path if (head_dna_path and head_dna_path.is_file()) else body_dna_path
    if primary_dna is None or not primary_dna.is_file():
        raise FileNotFoundError(f"Could not find valid DNA file for '{character_name}'.")

    kwargs: dict[str, Any] = {
        "filepath": str(primary_dna),
        "import_mesh": True,
        "import_bones": True,
        "import_vertex_groups": True,
        "import_bone_collections": True,
        "import_vertex_colors": True,
        "import_materials": True,
        "import_face_board": import_face_board,
        "include_body": bool(body_dna_path and body_dna_path.is_file()),
        "preserve_viewport_shading": True,
    }
    if maps_folder and maps_folder.is_dir():
        kwargs["alternate_maps_folder"] = str(maps_folder)

    # Filter kwargs against the installed Character DNA version's RNA properties (supports 0.14.x and 0.15.x+)
    try:
        valid_props = {p.identifier for p in bpy.ops.character_dna.import_dna.get_rna_type().properties}
        kwargs = {k: v for k, v in kwargs.items() if k in valid_props}
    except Exception:
        kwargs.pop("preserve_viewport_shading", None)

    logger.info(f"Importing DNA via character_dna.import_dna: {primary_dna}")
    result = bpy.ops.character_dna.import_dna("EXEC_DEFAULT", **kwargs)
    if "FINISHED" not in result:
        raise RuntimeError(f"Character DNA import failed for '{primary_dna}' (result={result})")

    inst = find_rig_instance(character_name) or get_active_rig_instance()
    return inst


def force_evaluate_dna() -> None:
    """Trigger Character DNA's force_evaluate operator safely if available."""
    if hasattr(bpy.ops, "character_dna") and hasattr(bpy.ops.character_dna, "force_evaluate"):
        with contextlib.suppress(Exception):
            bpy.ops.character_dna.force_evaluate("EXEC_DEFAULT")


def find_head_texture_logic_node(material: bpy.types.Material | None) -> bpy.types.ShaderNodeGroup | None:
    """Locate Character DNA's OpenRigLogic-driven Head Texture Logic node group inside head_shader."""
    if material is None or material.node_tree is None:
        return None
    for node in material.node_tree.nodes:
        if node.type == "GROUP" and node.node_tree is not None:
            nt_name = node.node_tree.name.lower()
            n_name = node.name.lower()
            if "head_texture_logic" in nt_name or "head texture logic" in nt_name or "head_texture_logic" in n_name:
                return node  # type: ignore[return-value]
            if any(inp.name.startswith("wm1.") for inp in node.inputs):
                return node  # type: ignore[return-value]
    return None


def find_body_texture_logic_node(material: bpy.types.Material | None) -> bpy.types.ShaderNodeGroup | None:
    """Locate Character DNA's Body Texture Logic node group inside body_shader."""
    if material is None or material.node_tree is None:
        return None
    for node in material.node_tree.nodes:
        if node.type == "GROUP" and node.node_tree is not None:
            nt_name = node.node_tree.name.lower()
            n_name = node.name.lower()
            if "body_texture_logic" in nt_name or "body_shader_logic" in nt_name or "body_texture_logic" in n_name:
                return node  # type: ignore[return-value]
    return None


def register_dna_callbacks(callback: Any) -> None:
    """Subscribe to Character DNA's post_setup_scene_callbacks list if present."""
    mod = get_character_dna_module()
    if mod is not None and hasattr(mod, "post_setup_scene_callbacks"):
        callbacks = mod.post_setup_scene_callbacks
        if callback not in callbacks:
            callbacks.append(callback)


def unregister_dna_callbacks(callback: Any) -> None:
    """Unsubscribe from Character DNA's post_setup_scene_callbacks."""
    mod = get_character_dna_module()
    if mod is not None and hasattr(mod, "post_setup_scene_callbacks"):
        callbacks = mod.post_setup_scene_callbacks
        if callback in callbacks:
            callbacks.remove(callback)
