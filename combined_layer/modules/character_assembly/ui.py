"""3D Viewport Sidebar (`Character Assembly` tab) and File > Import menu UI."""

from __future__ import annotations

import bpy

from .constants import ADDON_ID, CAMERA_FOCUS_NAME, CAMERA_NAME, GROOM_GN_MODIFIER, UI_CATEGORY
from .dna_bridge import is_character_dna_available, list_rig_instances
from .lighting import get_cached_hdri_path


class CHARACTER_ASSEMBLY_UL_characters(bpy.types.UIList):
    def draw_item(
        self,
        context: bpy.types.Context,
        layout: bpy.types.UILayout,
        data: object,
        item: object,
        icon: int,
        active_data: object,
        active_propname: str,
    ) -> None:
        name = getattr(item, "name", "Character")
        layout.label(text=name, icon="OUTLINER_OB_ARMATURE")


class BaseAssemblyPanel(bpy.types.Panel):
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = UI_CATEGORY


class CHARACTER_ASSEMBLY_PT_main(BaseAssemblyPanel):
    bl_label = "Character Assembly"
    bl_idname = "CHARACTER_ASSEMBLY_PT_main"
    bl_order = 0

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        if layout is None or context.scene is None:
            return

        if not is_character_dna_available():
            box = layout.box()
            box.alert = True
            box.label(text="Character DNA addon is not enabled!", icon="ERROR")
            box.label(text="Enable Character DNA in Preferences > Extensions.")

        props = getattr(context.scene, ADDON_ID)

        row = layout.row(align=True)
        row.scale_y = 1.35
        row.operator(f"{ADDON_ID}.import_manifest", text="Import Assembly Manifest", icon="IMPORT")

        row_re = layout.row(align=True)
        row_re.operator(f"{ADDON_ID}.reapply_manifest", text="Re-apply Manifest", icon="FILE_REFRESH")

        if len(props.characters) > 0:
            layout.separator(factor=0.5)
            layout.label(text="Assembled Characters:", icon="ARMATURE_DATA")
            layout.template_list(
                "CHARACTER_ASSEMBLY_UL_characters",
                "",
                props,
                "characters",
                props,
                "active_character_index",
                rows=min(3, max(1, len(props.characters))),
            )
        else:
            dna_rigs = list_rig_instances(context.scene)
            if dna_rigs:
                box = layout.box()
                box.label(text=f"DNA Rig Detected: {dna_rigs[0].name}", icon="CHECKMARK")
                box.label(text="Drop CharacterAssemblyManifest.json in viewport")


class CHARACTER_ASSEMBLY_PT_components(BaseAssemblyPanel):
    bl_label = "Components & Skin Culling"
    bl_idname = "CHARACTER_ASSEMBLY_PT_components"
    bl_order = 10

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        if layout is None or context.scene is None:
            return
        props = getattr(context.scene, ADDON_ID)
        char_name = props.active_character_name

        if not char_name:
            layout.label(text="Import a character manifest first.", icon="INFO")
            return

        groom_col = bpy.data.collections.get(f"{char_name}_grooms")
        if groom_col and len(groom_col.objects) > 0:
            box = layout.box()
            box.label(text="Grooms (Alembic Curves)", icon="CURVES")
            for obj in groom_col.objects:
                row = box.row(align=True)
                row.label(text=obj.get("ca_groom_role", obj.name), icon="OUTLINER_OB_CURVES")
                row.prop(obj, "hide_viewport", text="", emboss=False)
                row.prop(obj, "hide_render", text="", emboss=False)

        outfit_col = bpy.data.collections.get(f"{char_name}_outfit")
        if outfit_col and len(outfit_col.objects) > 0:
            box = layout.box()
            box.label(text="Outfit / Clothing", icon="MATCLOTH")
            for obj in outfit_col.objects:
                if obj.type != "MESH":
                    continue
                row = box.row(align=True)
                row.label(text=obj.name.removeprefix(f"{char_name}_"), icon="MESH_DATA")
                row.prop(obj, "hide_viewport", text="", emboss=False)
                row.prop(obj, "hide_render", text="", emboss=False)

        box_occ = layout.box()
        box_occ.label(text="Outfit Occlusion (Skin Culling)", icon="MOD_MASK")
        active = props.active_character
        if active is not None:
            box_occ.prop(active, "skin_culling", text="Mode")
        row = box_occ.row(align=True)
        row.operator(f"{ADDON_ID}.update_skin_culling", text="Recalculate Mask", icon="FILE_REFRESH")
        row.operator(f"{ADDON_ID}.paint_skin_culling", text="Paint Mask", icon="BRUSH_DATA")


class CHARACTER_ASSEMBLY_PT_materials(BaseAssemblyPanel):
    bl_label = "Materials & Look-Dev"
    bl_idname = "CHARACTER_ASSEMBLY_PT_materials"
    bl_order = 20
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        if layout is None or context.scene is None:
            return
        props = getattr(context.scene, ADDON_ID)

        layout.operator(f"{ADDON_ID}.rebuild_materials", icon="MATERIAL")
        col = layout.column(align=True)
        col.prop(props, "skin_sss_scale")
        col.prop(props, "detail_normal_strength")
        layout.separator(factor=0.5)
        col_eye = layout.column(align=True)
        col_eye.prop(props, "eye_iris_exposure")
        col_eye.prop(props, "eye_vein_strength")


class CHARACTER_ASSEMBLY_PT_physics(BaseAssemblyPanel):
    bl_label = "Hair Physics (XPBD)"
    bl_idname = "CHARACTER_ASSEMBLY_PT_physics"
    bl_order = 30

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        if layout is None or context.scene is None:
            return
        props = getattr(context.scene, ADDON_ID)
        char_name = props.active_character_name
        active = props.active_character

        if active is not None:
            layout.prop(active, "collision_source")
        layout.operator(f"{ADDON_ID}.rebuild_colliders", icon="MESH_CAPSULE")

        groom_col = bpy.data.collections.get(f"{char_name}_grooms") if char_name else None
        if groom_col is None or len(groom_col.objects) == 0:
            layout.label(text="No groom curves in scene.", icon="INFO")
            return

        for obj in groom_col.objects:
            mod = obj.modifiers.get(GROOM_GN_MODIFIER)
            sock_ids = obj.get("ca_groom_socket_ids")
            if mod is None or not sock_ids:
                continue
            box = layout.box()
            header = box.row(align=True)
            role_title = str(obj.get("ca_groom_role", obj.name)).replace("_", " ").title()
            header.label(text=role_title, icon="FORCE_WIND")
            if "enable_sim" in sock_ids:
                header.prop(mod, f'["{sock_ids["enable_sim"]}"]', text="Simulate", toggle=True)

            col = box.column(align=True)
            if "radius_scale" in sock_ids:
                col.prop(mod, f'["{sock_ids["radius_scale"]}"]', text="Strand Thickness")
            if "enable_sim" in sock_ids and mod.get(sock_ids["enable_sim"]):
                if "sim_all" in sock_ids:
                    col.prop(mod, f'["{sock_ids["sim_all"]}"]', text="Simulate All Strands")
                row_s = col.row(align=True)
                if "substeps" in sock_ids:
                    row_s.prop(mod, f'["{sock_ids["substeps"]}"]', text="Substeps")
                if "constraint_steps" in sock_ids:
                    row_s.prop(mod, f'["{sock_ids["constraint_steps"]}"]', text="Iterations")
                if "bendiness" in sock_ids:
                    col.prop(mod, f'["{sock_ids["bendiness"]}"]', text="Bendiness")
                if "damping" in sock_ids:
                    col.prop(mod, f'["{sock_ids["damping"]}"]', text="Air Drag / Damping")

        # Built-in Blender 5.2 Geometry Nodes Simulation Bake shortcuts
        if hasattr(bpy.ops.object, "simulation_nodes_cache_bake"):
            row_bake = layout.row(align=True)
            row_bake.operator("object.simulation_nodes_cache_bake", text="Bake Sim", icon="REC")
            row_bake.operator("object.simulation_nodes_cache_delete", text="Clear Cache", icon="TRASH")


class CHARACTER_ASSEMBLY_PT_lighting(BaseAssemblyPanel):
    bl_label = "Lighting & Poly Haven HDRIs"
    bl_idname = "CHARACTER_ASSEMBLY_PT_lighting"
    bl_order = 40

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        if layout is None or context.scene is None:
            return
        props = getattr(context.scene, ADDON_ID)

        box_ph = layout.box()
        row_hdr = box_ph.row(align=True)
        row_hdr.label(text="Poly Haven CC0 HDRIs", icon="WORLD")
        row_hdr.operator(f"{ADDON_ID}.refresh_polyhaven_catalog", text="", icon="FILE_REFRESH")

        box_ph.prop(props, "polyhaven_category", text="Filter")
        box_ph.prop(props, "polyhaven_search", text="", icon="VIEWZOOM")
        box_ph.prop(props, "polyhaven_asset", text="HDRI")
        box_ph.prop(props, "polyhaven_resolution", text="Res")

        cached = get_cached_hdri_path(props.polyhaven_asset, props.polyhaven_resolution)
        btn_label = "Apply Cached HDRI" if cached is not None else "Download & Apply HDRI"
        btn_icon = "CHECKMARK" if cached is not None else "URL"
        row_apply = box_ph.row(align=True)
        row_apply.scale_y = 1.25
        op_ph = row_apply.operator(f"{ADDON_ID}.apply_polyhaven_hdri", text=btn_label, icon=btn_icon)
        op_ph.use_procedural = False
        op_ph.use_custom_file = False

        row_alt = box_ph.row(align=True)
        op_proc = row_alt.operator(f"{ADDON_ID}.apply_polyhaven_hdri", text="Procedural Studio", icon="SHADING_RENDERED")
        op_proc.use_procedural = True
        op_proc.use_custom_file = False

        # Custom local HDRI file row
        row_cust = box_ph.row(align=True)
        row_cust.prop(props, "custom_hdri_path", text="")
        op_cust = row_cust.operator(f"{ADDON_ID}.apply_polyhaven_hdri", text="Load", icon="FILE_IMAGE")
        op_cust.use_procedural = False
        op_cust.use_custom_file = True

        # Live Environment Controls (Rotation slider, Exposure, Backdrop)
        box_ctrl = layout.box()
        box_ctrl.label(text="Look-Dev Controls", icon="LIGHT_SUN")
        col = box_ctrl.column(align=True)
        col.prop(props, "hdri_rotation", slider=True)
        col.prop(props, "hdri_strength")
        col.prop(props, "dark_studio_backdrop")
        if not props.dark_studio_backdrop:
            col.prop(props, "backdrop_strength")
        col.prop(props, "use_studio_lights")


class CHARACTER_ASSEMBLY_PT_camera_render(BaseAssemblyPanel):
    bl_label = "Camera & Render Settings"
    bl_idname = "CHARACTER_ASSEMBLY_PT_camera_render"
    bl_order = 50

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        if layout is None or context.scene is None:
            return
        props = getattr(context.scene, ADDON_ID)

        box_cam = layout.box()
        box_cam.label(text="Cinematic Portrait Camera", icon="CAMERA_DATA")
        box_cam.prop(props, "camera_aspect", text="Aspect")
        box_cam.prop(props, "camera_preset", text="Lens")

        row_cam_btns = box_cam.row(align=True)
        op_frame = row_cam_btns.operator(f"{ADDON_ID}.setup_camera", text="Frame Camera", icon="VIEW_CAMERA")
        op_frame.enter_rendered_view = False

        row_cin = box_cam.row(align=True)
        row_cin.scale_y = 1.25
        op_cin = row_cin.operator(
            f"{ADDON_ID}.setup_camera",
            text="Match Walkthrough Look (Cycles View)",
            icon="SHADING_RENDERED",
        )
        op_cin.enter_rendered_view = True

        cam_obj = bpy.data.objects.get(CAMERA_NAME) or context.scene.camera
        if cam_obj is not None and cam_obj.type == "CAMERA":
            cam_data = cam_obj.data
            col_c = box_cam.column(align=True)
            col_c.prop(cam_data, "lens", text="Focal Length (mm)")
            col_c.prop(cam_data.dof, "use_dof", text="Depth of Field")
            if cam_data.dof.use_dof:
                col_c.prop(cam_data.dof, "aperture_fstop", text="Aperture f-Stop")
            focus_obj = bpy.data.objects.get(CAMERA_FOCUS_NAME)
            if focus_obj is not None:
                col_c.prop(focus_obj, "location", index=2, text="Focus Height (Z)")

        box_ren = layout.box()
        box_ren.label(text="Render Speed & Quality", icon="SCENE")
        box_ren.prop(props, "render_preset", text="Preset")
        row_r = box_ren.row(align=True)
        op_r = row_r.operator(f"{ADDON_ID}.apply_render_preset", text="Apply Preset", icon="RENDER_STILL")
        op_r.configure_gpu = False
        op_gpu = row_r.operator(f"{ADDON_ID}.apply_render_preset", text="Apply + GPU", icon="PREFERENCES")
        op_gpu.configure_gpu = True


def menu_func_import(self: bpy.types.Menu, context: bpy.types.Context) -> None:
    if self.layout is not None:
        self.layout.operator(
            f"{ADDON_ID}.import_manifest",
            text="MetaHuman Assembly Manifest (.json)",
        )


CLASSES = (
    CHARACTER_ASSEMBLY_UL_characters,
    CHARACTER_ASSEMBLY_PT_main,
    CHARACTER_ASSEMBLY_PT_components,
    CHARACTER_ASSEMBLY_PT_materials,
    CHARACTER_ASSEMBLY_PT_physics,
    CHARACTER_ASSEMBLY_PT_lighting,
    CHARACTER_ASSEMBLY_PT_camera_render,
)
