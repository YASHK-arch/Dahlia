"""End-to-end MetaHuman Character Assembly orchestrator."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import bpy

from .camera_render import (
    apply_cinematic_render_settings,
    compute_character_eye_focus_point,
    setup_cinematic_camera,
)
from .clothing import apply_skin_culling, import_manifest_outfits
from .dna_bridge import ensure_dna_imported, force_evaluate_dna, suspend_dna_evaluation
from .grooms import build_collision_proxies, import_manifest_grooms
from .lighting import (
    build_three_point_studio_lights,
    download_polyhaven_hdri,
    get_cached_hdri_path,
    setup_world_environment,
)
from .manifest import load_assembly_manifest
from .materials import apply_manifest_materials


logger = logging.getLogger(__name__)


@dataclass
class AssemblyOptions:
    include_dna: bool = True
    include_grooms: bool = True
    include_clothing: bool = True
    include_materials: bool = True
    include_lighting: bool = True
    include_camera: bool = True
    only_add_camera_if_missing: bool = False
    collision_source: str = "BODY_HEAD_OUTFIT"
    skin_culling: str = "AUTO_BAKE_MIN"
    apply_scene_settings: bool = True
    render_preset: str = "CYCLES_BALANCED"
    apply_render_preferences: bool = False
    camera_preset: str = "PORTRAIT_85"
    camera_aspect: str = "PORTRAIT_WALKTHROUGH"
    lighting_mode: str = "POLYHAVEN"  # "POLYHAVEN" | "PROCEDURAL"
    polyhaven_id: str = "studio_small_09"
    polyhaven_res: str = "2k"
    add_three_point_lights: bool = False


@dataclass
class AssemblyReport:
    character_name: str
    manifest_path: Path
    groom_count: int = 0
    outfit_count: int = 0
    material_count: int = 0
    culled_vertices: int = 0
    hdri_used: str = ""
    warnings: list[str] = field(default_factory=list)


def _ensure_character_collection(scene: bpy.types.Scene, character_name: str) -> bpy.types.Collection:
    col = bpy.data.collections.get(character_name)
    if col is None:
        col = bpy.data.collections.new(character_name)
    if col.name not in scene.collection.children:
        scene.collection.children.link(col)
    return col


def assemble_from_manifest(
    context: bpy.types.Context,
    manifest_path: str | Path,
    options: AssemblyOptions,
) -> AssemblyReport:
    """Assemble or re-apply a complete MetaHuman character from `CharacterAssemblyManifest.json`."""
    scene = context.scene
    manifest = load_assembly_manifest(manifest_path)
    char_name = manifest.name
    report = AssemblyReport(character_name=char_name, manifest_path=manifest.manifest_path)
    report.warnings.extend(manifest.diagnostics)

    # 1. Head & Body DNA via Character DNA addon (or reuse existing RigInstance)
    rig_instance: Any = None
    if options.include_dna:
        rig_instance = ensure_dna_imported(
            character_name=char_name,
            head_dna_path=manifest.head_dna_path,
            body_dna_path=manifest.body_dna_path,
            import_face_board=True,
            maps_folder=manifest.maps_dir,
        )

    head_mesh = (
        getattr(rig_instance, "head_mesh", None)
        if rig_instance is not None
        else None
    ) or bpy.data.objects.get(f"{char_name}_head_lod0_mesh")
    body_mesh = (
        getattr(rig_instance, "body_mesh", None)
        if rig_instance is not None
        else None
    ) or bpy.data.objects.get(f"{char_name}_body_lod0_mesh")
    head_rig = (
        getattr(rig_instance, "head_rig", None)
        if rig_instance is not None
        else None
    ) or bpy.data.objects.get(f"{char_name}_head_rig")
    body_rig = (
        getattr(rig_instance, "body_rig", None)
        if rig_instance is not None
        else None
    ) or bpy.data.objects.get(f"{char_name}_body_rig")

    char_collection = _ensure_character_collection(scene, char_name)

    with suspend_dna_evaluation():
        # 2. Full PBR & OpenRigLogic Wrinkle Materials
        built_materials: dict[str, bpy.types.Material] = {}
        if options.include_materials:
            scene_props = getattr(scene, "character_assembly", None)
            sss_scale = getattr(scene_props, "skin_sss_scale", 0.008) if scene_props else 0.008
            pore_strength = getattr(scene_props, "detail_normal_strength", 0.28) if scene_props else 0.28
            built_materials = apply_manifest_materials(
                manifest=manifest,
                rig_instance=rig_instance,
                hide_placeholder_lashes=options.include_grooms,
                sss_scale=sss_scale,
                detail_normal_strength=pore_strength,
            )
            report.material_count = len(built_materials)

        # 3. Clothing / Outfits (FBX & Alembic) + DNA Rig Weight Rebinding
        outfit_meshes: list[bpy.types.Object] = []
        if options.include_clothing:
            outfit_meshes, outfit_notes = import_manifest_outfits(
                manifest=manifest,
                char_collection=char_collection,
                built_materials=built_materials,
                body_rig=body_rig,
                head_rig=head_rig,
            )
            report.outfit_count = len(outfit_meshes)
            report.warnings.extend(outfit_notes)
        else:
            outfit_col = bpy.data.collections.get(f"{char_name}_outfit")
            if outfit_col is not None:
                outfit_meshes = [o for o in outfit_col.objects if o.type == "MESH"]

        # 4. Outfit Occlusion Culling (Skin Culling)
        report.culled_vertices = apply_skin_culling(
            body_mesh=body_mesh,
            outfit_meshes=outfit_meshes,
            mode=options.skin_culling,
        )

        # 5. Proxy Collision Objects + Alembic Grooms with XPBD Hair Dynamics
        if options.include_grooms:
            proxy_col = build_collision_proxies(
                character_name=char_name,
                char_collection=char_collection,
                head_mesh=head_mesh,
                body_mesh=body_mesh,
                outfit_meshes=outfit_meshes,
                collision_source=options.collision_source,
            )
            groom_objs = import_manifest_grooms(
                manifest=manifest,
                char_collection=char_collection,
                built_materials=built_materials,
                head_mesh=head_mesh,
                body_mesh=body_mesh,
                proxy_collection=proxy_col,
            )
            report.groom_count = len(groom_objs)

    # Re-evaluate Character DNA RigLogic after geometry & shader changes
    force_evaluate_dna()

    # 6. Environment Lighting (Poly Haven HDRI or Procedural Studio)
    if options.include_lighting:
        scene_props = getattr(scene, "character_assembly", None)
        rot_deg = getattr(scene_props, "hdri_rotation", 0.0) if scene_props else 0.0
        strength = getattr(scene_props, "hdri_strength", 1.0) if scene_props else 1.0
        dark_bg = getattr(scene_props, "dark_studio_backdrop", True) if scene_props else True
        bg_strength = getattr(scene_props, "backdrop_strength", 0.03) if scene_props else 0.03

        hdri_file: Path | None = None
        if options.lighting_mode == "POLYHAVEN" and options.polyhaven_id:
            # Prefer cached HDRI; download if permitted
            hdri_file = get_cached_hdri_path(options.polyhaven_id, options.polyhaven_res)
            if hdri_file is None:
                try:
                    hdri_file = download_polyhaven_hdri(options.polyhaven_id, options.polyhaven_res)
                except Exception as exc:
                    logger.warning(f"Poly Haven download failed ({exc}); using Procedural Studio dome.")
                    report.warnings.append(f"Offline fallback lighting used ({exc})")

        setup_world_environment(
            scene=scene,
            hdri_path=hdri_file,
            rotation_deg=rot_deg,
            strength=strength,
            dark_studio_backdrop=dark_bg,
            backdrop_strength=bg_strength,
        )
        report.hdri_used = hdri_file.name if hdri_file else "Procedural 3-Point Studio"

        if options.add_three_point_lights:
            eye_pt = compute_character_eye_focus_point(char_name)
            build_three_point_studio_lights(scene, eye_pt, enabled=True)

    # 7. Cinematic Portrait Camera & Focus Target
    if options.include_camera:
        setup_cinematic_camera(
            scene=scene,
            character_name=char_name,
            preset_key=options.camera_preset,
            aspect_key=options.camera_aspect,
            only_if_missing=options.only_add_camera_if_missing,
        )

    # 8. Cinematic Render & Optimization Settings
    if options.apply_scene_settings:
        apply_cinematic_render_settings(
            scene=scene,
            preset=options.render_preset,
            configure_gpu=options.apply_render_preferences,
        )

    # 9. Persist assembly metadata on Scene.character_assembly for Re-apply Manifest & N-panel
    scene_props = getattr(scene, "character_assembly", None)
    if scene_props is not None:
        entry = next((item for item in scene_props.characters if item.name == char_name), None)
        if entry is None:
            entry = scene_props.characters.add()
            entry.name = char_name
            scene_props.active_character_index = len(scene_props.characters) - 1
        entry.manifest_path = str(manifest.manifest_path)
        entry.skin_culling = options.skin_culling
        entry.collision_source = options.collision_source

    context.view_layer.update()
    return report
