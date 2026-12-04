"""Operators and 3D Viewport Drag-and-Drop FileHandler for Character Assembly."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import bpy
from bpy_extras.io_utils import ImportHelper

from .assembler import AssemblyOptions, assemble_from_manifest
from .camera_render import (
    apply_cinematic_render_settings,
    configure_cycles_gpu_device,
    setup_cinematic_camera,
)
from .clothing import apply_skin_culling
from .constants import ADDON_ID, CAMERA_ASPECT_ITEMS, GROOM_GN_MODIFIER, SKIN_CULL_VGROUP
from .dna_bridge import find_rig_instance, get_active_rig_instance
from .grooms import build_collision_proxies
from .lighting import (
    download_polyhaven_hdri,
    fetch_polyhaven_catalog,
    setup_world_environment,
)
from .manifest import load_assembly_manifest
from .materials import apply_manifest_materials
from .properties import (
    CAMERA_PRESET_ITEMS,
    COLLISION_SOURCE_ITEMS,
    RENDER_PRESET_ITEMS,
    SKIN_CULLING_ITEMS,
)


logger = logging.getLogger(__name__)


class CHARACTER_ASSEMBLY_OT_import_manifest(bpy.types.Operator, ImportHelper):
    """Import and assemble a complete MetaHuman from CharacterAssemblyManifest.json"""

    bl_idname = f"{ADDON_ID}.import_manifest"
    bl_label = "Assemble MetaHuman (.json)"
    bl_options = {"REGISTER", "UNDO"}

    filename_ext = ".json"
    filter_glob: bpy.props.StringProperty(default="*.json", options={"HIDDEN"})
    directory: bpy.props.StringProperty(subtype="DIR_PATH", options={"SKIP_SAVE", "HIDDEN"})
    files: bpy.props.CollectionProperty(type=bpy.types.OperatorFileListElement, options={"SKIP_SAVE", "HIDDEN"})

    include_dna: bpy.props.BoolProperty(
        name="Head & Body (DNA)",
        description="Import Head and Body DNA via Character DNA (or reuse existing rig instance)",
        default=True,
    )
    include_grooms: bpy.props.BoolProperty(
        name="Hair & Grooms (.abc)",
        description="Import Alembic grooms as native Blender curves with XPBD hair physics",
        default=True,
    )
    include_clothing: bpy.props.BoolProperty(
        name="Clothing / Outfit (.fbx)",
        description="Import outfit meshes and bind weights to the Character DNA body rig",
        default=True,
    )
    include_materials: bpy.props.BoolProperty(
        name="Render-Ready PBR Materials",
        description="Build skin, wrinkle, eye, teeth, hair, and fabric shaders",
        default=True,
    )
    collision_source: bpy.props.EnumProperty(
        name="Collision Source",
        items=COLLISION_SOURCE_ITEMS,
        default="BODY_HEAD_OUTFIT",
    )
    skin_culling: bpy.props.EnumProperty(
        name="Skin Culling",
        items=SKIN_CULLING_ITEMS,
        default="AUTO_BAKE_MIN",
    )
    include_lighting: bpy.props.BoolProperty(
        name="Environment Lighting",
        description="Set up HDRI look-dev lighting with rotation & dark studio backdrop controls",
        default=True,
    )
    lighting_mode: bpy.props.EnumProperty(
        name="Lighting Source",
        items=[
            ("POLYHAVEN", "Poly Haven Studio HDRI", "Download/use cached Poly Haven Studio Small 09 EXR"),
            ("PROCEDURAL", "Procedural 3-Point Studio (Offline)", "Zero-download procedural softbox dome"),
        ],
        default="POLYHAVEN",
    )
    include_camera: bpy.props.BoolProperty(
        name="Portrait Camera & Focus",
        description="Add a cinematic portrait camera and eye-level DOF focus object",
        default=True,
    )
    camera_aspect: bpy.props.EnumProperty(
        name="Aspect Ratio",
        items=list(CAMERA_ASPECT_ITEMS),
        default="PORTRAIT_WALKTHROUGH",
    )
    camera_preset: bpy.props.EnumProperty(
        name="Camera Lens",
        items=CAMERA_PRESET_ITEMS,
        default="PORTRAIT_85",
    )
    apply_scene_settings: bpy.props.BoolProperty(
        name="Apply Scene Render Settings",
        description="Configure AgX look, hair ribbon optimization, OIDN denoising, and ray bounces",
        default=True,
    )
    render_preset: bpy.props.EnumProperty(
        name="Render Template",
        items=RENDER_PRESET_ITEMS,
        default="CYCLES_BALANCED",
    )
    apply_render_preferences: bpy.props.BoolProperty(
        name="Apply GPU Render Preferences",
        description="Auto-configure Blender's global Cycles GPU compute device (OPTIX / CUDA / HIP / METAL)",
        default=False,
    )

    def _resolved_filepath(self) -> Path | None:
        if self.filepath:
            p = Path(bpy.path.abspath(self.filepath))
            if p.is_file():
                return p
        if self.directory and len(self.files) > 0:
            p = Path(self.directory) / self.files[0].name
            if p.is_file():
                self.filepath = str(p)
                return p
        return None

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        # Default camera toggle follows whether scene already has a camera (matchingPoly Hammer UX)
        if context.scene and context.scene.camera is not None:
            self.include_camera = False
        else:
            self.include_camera = True

        dropped = self._resolved_filepath()
        if dropped is not None and dropped.suffix.lower() == ".json":
            return context.window_manager.invoke_props_dialog(self, width=430)

        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        if layout is None:
            return

        dropped = self._resolved_filepath()
        if dropped is not None:
            box = layout.box()
            box.label(text=f"Manifest: {dropped.name}", icon="FILE_TEXT")
            box.label(text=f"Character Folder: {dropped.parent.name}", icon="OUTLINER_OB_ARMATURE")

        box_comp = layout.box()
        box_comp.label(text="Components", icon="GROUP_BONE")
        col = box_comp.column(align=True)
        col.prop(self, "include_dna")
        col.prop(self, "include_grooms")
        col.prop(self, "include_clothing")
        col.prop(self, "include_materials")

        box_phys = layout.box()
        box_phys.label(text="Physics & Occlusion", icon="PHYSICS")
        box_phys.prop(self, "collision_source")
        box_phys.prop(self, "skin_culling")

        box_scn = layout.box()
        box_scn.label(text="Look-Dev Scene & Render", icon="SCENE")
        box_scn.prop(self, "include_lighting")
        if self.include_lighting:
            box_scn.prop(self, "lighting_mode", text="HDRI")
        row_cam = box_scn.row()
        row_cam.prop(self, "include_camera")
        if self.include_camera:
            box_scn.prop(self, "camera_aspect", text="Frame")
            box_scn.prop(self, "camera_preset", text="Lens")
        box_scn.prop(self, "apply_scene_settings")
        if self.apply_scene_settings:
            box_scn.prop(self, "render_preset", text="Preset")
        box_scn.prop(self, "apply_render_preferences")

    def execute(self, context: bpy.types.Context) -> set[str]:
        manifest_file = self._resolved_filepath()
        if manifest_file is None:
            self.report({"ERROR"}, "Please select a valid CharacterAssemblyManifest.json file.")
            return {"CANCELLED"}

        scene_props = getattr(context.scene, ADDON_ID, None)
        ph_id = getattr(scene_props, "polyhaven_asset", "studio_small_09") or "studio_small_09"
        ph_res = getattr(scene_props, "polyhaven_resolution", "2k") or "2k"

        opts = AssemblyOptions(
            include_dna=self.include_dna,
            include_grooms=self.include_grooms,
            include_clothing=self.include_clothing,
            include_materials=self.include_materials,
            include_lighting=self.include_lighting,
            include_camera=self.include_camera,
            only_add_camera_if_missing=False,
            collision_source=self.collision_source,
            skin_culling=self.skin_culling,
            apply_scene_settings=self.apply_scene_settings,
            render_preset=self.render_preset,
            apply_render_preferences=self.apply_render_preferences,
            camera_preset=self.camera_preset,
            camera_aspect=self.camera_aspect,
            lighting_mode=self.lighting_mode,
            polyhaven_id=ph_id,
            polyhaven_res=ph_res,
        )

        try:
            rep = assemble_from_manifest(context, manifest_file, opts)
        except Exception as exc:
            logger.exception("Character Assembly failed")
            self.report({"ERROR"}, f"Assembly failed: {exc}")
            return {"CANCELLED"}

        msg = (
            f"Assembled '{rep.character_name}': {rep.groom_count} grooms, "
            f"{rep.outfit_count} outfits, {rep.material_count} materials"
        )
        if rep.culled_vertices:
            msg += f", {rep.culled_vertices} culled verts"
        self.report({"INFO"}, msg)
        return {"FINISHED"}


class CA_FH_import_manifest(bpy.types.FileHandler):
    """Enables dragging and dropping CharacterAssemblyManifest.json directly into the 3D Viewport."""

    bl_idname = "CA_FH_import_manifest"
    bl_label = "MetaHuman Character Assembly Manifest (.json)"
    bl_import_operator = f"{ADDON_ID}.import_manifest"
    bl_file_extensions = ".json"

    @classmethod
    def poll_drop(cls, context: bpy.types.Context) -> bool:
        return (
            context.region is not None
            and context.region.type == "WINDOW"
            and context.area is not None
            and context.area.ui_type == "VIEW_3D"
        )


class CHARACTER_ASSEMBLY_OT_reapply_manifest(bpy.types.Operator):
    """Re-apply CharacterAssemblyManifest.json on the active character (rebuilds materials, grooms, and outfits)"""

    bl_idname = f"{ADDON_ID}.reapply_manifest"
    bl_label = "Re-apply Manifest"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        props = getattr(context.scene, ADDON_ID, None)
        if props is None:
            return False
        active = props.active_character
        if active and active.manifest_path and Path(bpy.path.abspath(active.manifest_path)).is_file():
            return True
        # Also allow if active DNA rig instance has CharacterAssemblyManifest.json next to head.dna!
        dna_inst = get_active_rig_instance(context.scene)
        if dna_inst and getattr(dna_inst, "head_dna_file_path", ""):
            candidate = Path(bpy.path.abspath(dna_inst.head_dna_file_path)).parent / "CharacterAssemblyManifest.json"
            return candidate.is_file()
        return False

    def execute(self, context: bpy.types.Context) -> set[str]:
        props = getattr(context.scene, ADDON_ID)
        active = props.active_character
        manifest_path: Path | None = None
        skin_culling = "AUTO_BAKE_MIN"
        collision_source = "BODY_HEAD_OUTFIT"

        if active and active.manifest_path:
            manifest_path = Path(bpy.path.abspath(active.manifest_path))
            skin_culling = active.skin_culling
            collision_source = active.collision_source
        else:
            dna_inst = get_active_rig_instance(context.scene)
            if dna_inst and getattr(dna_inst, "head_dna_file_path", ""):
                manifest_path = Path(bpy.path.abspath(dna_inst.head_dna_file_path)).parent / "CharacterAssemblyManifest.json"

        if manifest_path is None or not manifest_path.is_file():
            self.report({"ERROR"}, "CharacterAssemblyManifest.json not found for active character.")
            return {"CANCELLED"}

        opts = AssemblyOptions(
            include_dna=True,
            include_grooms=True,
            include_clothing=True,
            include_materials=True,
            include_lighting=False,
            include_camera=False,
            collision_source=collision_source,
            skin_culling=skin_culling,
            apply_scene_settings=False,
        )
        rep = assemble_from_manifest(context, manifest_path, opts)
        self.report(
            {"INFO"},
            f"Re-applied manifest for '{rep.character_name}' ({rep.groom_count} grooms, {rep.outfit_count} outfits).",
        )
        return {"FINISHED"}


class CHARACTER_ASSEMBLY_OT_rebuild_materials(bpy.types.Operator):
    """Rebuild full PBR & OpenRigLogic wrinkle materials from the manifest"""

    bl_idname = f"{ADDON_ID}.rebuild_materials"
    bl_label = "Rebuild PBR Materials"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        props = getattr(context.scene, ADDON_ID)
        active = props.active_character
        manifest_path: Path | None = None
        if active and active.manifest_path:
            manifest_path = Path(bpy.path.abspath(active.manifest_path))
        else:
            dna_inst = get_active_rig_instance(context.scene)
            if dna_inst and getattr(dna_inst, "head_dna_file_path", ""):
                manifest_path = Path(bpy.path.abspath(dna_inst.head_dna_file_path)).parent / "CharacterAssemblyManifest.json"

        if manifest_path is None or not manifest_path.is_file():
            self.report({"ERROR"}, "No CharacterAssemblyManifest.json linked to rebuild materials.")
            return {"CANCELLED"}

        manifest = load_assembly_manifest(manifest_path)
        rig_inst = find_rig_instance(manifest.name, context.scene)
        mats = apply_manifest_materials(
            manifest=manifest,
            rig_instance=rig_inst,
            sss_scale=props.skin_sss_scale,
            detail_normal_strength=props.detail_normal_strength,
        )
        self.report({"INFO"}, f"Rebuilt {len(mats)} MetaHuman PBR materials.")
        return {"FINISHED"}


class CHARACTER_ASSEMBLY_OT_update_skin_culling(bpy.types.Operator):
    """Recompute the CA_SkinCulling occlusion mask on the character's body mesh"""

    bl_idname = f"{ADDON_ID}.update_skin_culling"
    bl_label = "Update Skin Culling Mask"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        props = getattr(context.scene, ADDON_ID)
        active = props.active_character
        char_name = props.active_character_name
        if not char_name:
            self.report({"ERROR"}, "No active MetaHuman character found.")
            return {"CANCELLED"}

        body_mesh = bpy.data.objects.get(f"{char_name}_body_lod0_mesh")
        outfit_col = bpy.data.collections.get(f"{char_name}_outfit")
        outfit_meshes = [o for o in outfit_col.objects if o.type == "MESH"] if outfit_col else []
        mode = active.skin_culling if active else "AUTO_BAKE_MIN"

        culled = apply_skin_culling(body_mesh, outfit_meshes, mode=mode)
        self.report({"INFO"}, f"Skin Culling ({mode}): masked {culled} vertices on {char_name}.")
        return {"FINISHED"}


class CHARACTER_ASSEMBLY_OT_paint_skin_culling(bpy.types.Operator):
    """Enter Weight Paint mode on the CA_SkinCulling vertex group to manually refine outfit occlusion"""

    bl_idname = f"{ADDON_ID}.paint_skin_culling"
    bl_label = "Weight Paint Skin Mask"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        props = getattr(context.scene, ADDON_ID)
        char_name = props.active_character_name
        body_mesh = bpy.data.objects.get(f"{char_name}_body_lod0_mesh")
        if body_mesh is None:
            self.report({"ERROR"}, "Body mesh not found for active character.")
            return {"CANCELLED"}

        if bpy.context.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")

        for obj in context.view_layer.objects:
            obj.select_set(False)
        body_mesh.hide_set(False)
        body_mesh.select_set(True)
        context.view_layer.objects.active = body_mesh

        vg = body_mesh.vertex_groups.get(SKIN_CULL_VGROUP)
        if vg is None:
            vg = body_mesh.vertex_groups.new(name=SKIN_CULL_VGROUP)
        body_mesh.vertex_groups.active_index = vg.index

        bpy.ops.object.mode_set(mode="WEIGHT_PAINT")
        return {"FINISHED"}


class CHARACTER_ASSEMBLY_OT_rebuild_colliders(bpy.types.Operator):
    """Rebuild XPBD hair collision proxy meshes for the active character"""

    bl_idname = f"{ADDON_ID}.rebuild_colliders"
    bl_label = "Rebuild Collision Proxies"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        props = getattr(context.scene, ADDON_ID)
        active = props.active_character
        char_name = props.active_character_name
        if not char_name:
            self.report({"ERROR"}, "No active MetaHuman character found.")
            return {"CANCELLED"}

        char_col = bpy.data.collections.get(char_name) or context.scene.collection
        head_mesh = bpy.data.objects.get(f"{char_name}_head_lod0_mesh")
        body_mesh = bpy.data.objects.get(f"{char_name}_body_lod0_mesh")
        outfit_col = bpy.data.collections.get(f"{char_name}_outfit")
        outfit_meshes = [o for o in outfit_col.objects if o.type == "MESH"] if outfit_col else []
        source = active.collision_source if active else "BODY_HEAD_OUTFIT"

        proxy_col = build_collision_proxies(
            character_name=char_name,
            char_collection=char_col,
            head_mesh=head_mesh,
            body_mesh=body_mesh,
            outfit_meshes=outfit_meshes,
            collision_source=source,
        )

        # Re-link proxy collection into every groom's modifier
        groom_col = bpy.data.collections.get(f"{char_name}_grooms")
        if groom_col is not None:
            for g_obj in groom_col.objects:
                mod = g_obj.modifiers.get(GROOM_GN_MODIFIER)
                sock_ids = g_obj.get("ca_groom_socket_ids")
                if mod is not None and sock_ids and "colliders" in sock_ids:
                    mod[sock_ids["colliders"]] = proxy_col

        count = len(proxy_col.objects) if proxy_col else 0
        self.report({"INFO"}, f"Rebuilt {count} XPBD collision proxy object(s) ({source}).")
        return {"FINISHED"}


class CHARACTER_ASSEMBLY_OT_apply_polyhaven_hdri(bpy.types.Operator):
    """Download (if needed) and apply the selected Poly Haven CC0 HDRI environment"""

    bl_idname = f"{ADDON_ID}.apply_polyhaven_hdri"
    bl_label = "Download & Apply Poly Haven HDRI"
    bl_options = {"REGISTER", "UNDO"}

    use_procedural: bpy.props.BoolProperty(default=False, options={"SKIP_SAVE", "HIDDEN"})
    use_custom_file: bpy.props.BoolProperty(default=False, options={"SKIP_SAVE", "HIDDEN"})

    def execute(self, context: bpy.types.Context) -> set[str]:
        props = getattr(context.scene, ADDON_ID)
        hdri_path: Path | None = None

        if self.use_procedural:
            hdri_path = None
        elif self.use_custom_file:
            if not props.custom_hdri_path:
                self.report({"ERROR"}, "Select a custom .exr or .hdr file first.")
                return {"CANCELLED"}
            hdri_path = Path(bpy.path.abspath(props.custom_hdri_path))
            if not hdri_path.is_file():
                self.report({"ERROR"}, f"HDRI file not found: {hdri_path}")
                return {"CANCELLED"}
        else:
            asset_id = props.polyhaven_asset
            res = props.polyhaven_resolution
            try:
                hdri_path = download_polyhaven_hdri(asset_id, res)
            except Exception as exc:
                self.report({"ERROR"}, f"Poly Haven download failed: {exc}")
                return {"CANCELLED"}

        setup_world_environment(
            scene=context.scene,
            hdri_path=hdri_path,
            rotation_deg=props.hdri_rotation,
            strength=props.hdri_strength,
            dark_studio_backdrop=props.dark_studio_backdrop,
            backdrop_strength=props.backdrop_strength,
        )
        label = hdri_path.name if hdri_path else "Procedural 3-Point Studio"
        self.report({"INFO"}, f"Applied environment lighting: {label}")
        return {"FINISHED"}


class CHARACTER_ASSEMBLY_OT_refresh_polyhaven_catalog(bpy.types.Operator):
    """Fetch the latest 700+ CC0 HDRI catalog from Poly Haven"""

    bl_idname = f"{ADDON_ID}.refresh_polyhaven_catalog"
    bl_label = "Refresh Poly Haven Catalog"

    def execute(self, context: bpy.types.Context) -> set[str]:
        catalog = fetch_polyhaven_catalog(force_refresh=True)
        self.report({"INFO"}, f"Loaded {len(catalog)} HDRIs from Poly Haven.")
        return {"FINISHED"}


class CHARACTER_ASSEMBLY_OT_setup_camera(bpy.types.Operator):
    """Create or re-frame the cinematic portrait camera and focus target on the character's eyes"""

    bl_idname = f"{ADDON_ID}.setup_camera"
    bl_label = "Frame Cinematic Camera"
    bl_options = {"REGISTER", "UNDO"}

    enter_rendered_view: bpy.props.BoolProperty(default=False, options={"SKIP_SAVE", "HIDDEN"})

    def execute(self, context: bpy.types.Context) -> set[str]:
        props = getattr(context.scene, ADDON_ID)
        char_name = props.active_character_name or "metahuman"
        cam_obj, _focus = setup_cinematic_camera(
            scene=context.scene,
            character_name=char_name,
            preset_key=props.camera_preset,
            aspect_key=props.camera_aspect,
            only_if_missing=False,
        )
        if self.enter_rendered_view:
            apply_cinematic_render_settings(
                scene=context.scene,
                preset=props.render_preset,
                configure_gpu=True,
            )

        # Switch active 3D Viewport to camera view (and optionally Cycles Rendered view + clean overlays)
        if context.area and context.area.type == "VIEW_3D":
            for space in context.area.spaces:
                if space.type == "VIEW_3D":
                    if space.region_3d:
                        space.region_3d.view_perspective = "CAMERA"
                    if self.enter_rendered_view:
                        space.shading.type = "RENDERED"
                        space.shading.use_scene_lights_render = True
                        space.shading.use_scene_world_render = True
                        space.overlay.show_overlays = False

        res_str = f"{context.scene.render.resolution_x}×{context.scene.render.resolution_y}"
        self.report({"INFO"}, f"Framed '{cam_obj.name if cam_obj else 'Camera'}' ({props.camera_preset}, {res_str}).")
        return {"FINISHED"}


class CHARACTER_ASSEMBLY_OT_apply_render_preset(bpy.types.Operator):
    """Apply the selected cinematic render & optimization preset to the scene"""

    bl_idname = f"{ADDON_ID}.apply_render_preset"
    bl_label = "Apply Render Settings"
    bl_options = {"REGISTER", "UNDO"}

    configure_gpu: bpy.props.BoolProperty(default=False, options={"SKIP_SAVE", "HIDDEN"})

    def execute(self, context: bpy.types.Context) -> set[str]:
        props = getattr(context.scene, ADDON_ID)
        apply_cinematic_render_settings(
            scene=context.scene,
            preset=props.render_preset,
            configure_gpu=self.configure_gpu,
        )
        if self.configure_gpu:
            dev = configure_cycles_gpu_device(context.scene)
            self.report({"INFO"}, f"Applied '{props.render_preset}' with GPU device: {dev}")
        else:
            self.report({"INFO"}, f"Applied cinematic render preset: {props.render_preset}")
        return {"FINISHED"}


CLASSES = (
    CHARACTER_ASSEMBLY_OT_import_manifest,
    CA_FH_import_manifest,
    CHARACTER_ASSEMBLY_OT_reapply_manifest,
    CHARACTER_ASSEMBLY_OT_rebuild_materials,
    CHARACTER_ASSEMBLY_OT_update_skin_culling,
    CHARACTER_ASSEMBLY_OT_paint_skin_culling,
    CHARACTER_ASSEMBLY_OT_rebuild_colliders,
    CHARACTER_ASSEMBLY_OT_apply_polyhaven_hdri,
    CHARACTER_ASSEMBLY_OT_refresh_polyhaven_catalog,
    CHARACTER_ASSEMBLY_OT_setup_camera,
    CHARACTER_ASSEMBLY_OT_apply_render_preset,
)
