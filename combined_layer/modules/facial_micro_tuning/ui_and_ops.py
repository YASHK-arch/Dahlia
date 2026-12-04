"""Blender Operators and N-Panel Sidebar UI for Facial Micro-Tuning."""

from __future__ import annotations

from pathlib import Path
import subprocess
import bpy
from bpy.types import Operator, Panel

from .apply_tuning import (
    MOD_MICRO_SCULPT,
    MOD_MULTIRES,
    apply_complete_tuning_bundle,
    apply_mood_controls,
    set_bald_reference_mode,
    update_micro_sculpt_strength,
)


class FMT_OT_apply_bundle(Operator):
    bl_idname = "fmt.apply_bundle"
    bl_label = "Apply Tuning Bundle"
    bl_description = "Load 4K biophysical PBR maps, rest-space GeometryNodes ΔV, FaceBoard mood, and studio optics"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        props = context.scene.facial_micro_tuning  # type: ignore[attr-defined]
        bundle_dir = Path(bpy.path.abspath(props.tuning_bundle_dir))
        if not (bundle_dir / "TuningBundleManifest.json").is_file():
            self.report({"ERROR"}, f"TuningBundleManifest.json not found in: {bundle_dir}")
            return {"CANCELLED"}

        info = apply_complete_tuning_bundle(
            scene=context.scene,
            bundle_dir=bundle_dir,
            character_name=props.character_name,
            sculpt_strength=props.sculpt_strength,
            mood_strength=props.mood_strength,
            detail_pore_strength=props.detail_pore_strength,
            sss_scale=props.sss_scale,
            apply_studio_mood=props.match_studio_mood,
            bald_mode=props.bald_reference_mode,
            enable_physical_multires=props.enable_physical_multires,
            physical_relief_scale=props.physical_relief_scale,
        )
        self.report(
            {"INFO"},
            f"Applied Micro-Tuning ({info['textures_updated']} maps, {info.get('sculpt_verts', 0):,} sculpt verts, {info['focal_mm']}mm lens)",
        )
        return {"FINISHED"}


class FMT_OT_reset_to_vanilla(Operator):
    bl_idname = "fmt.reset_to_vanilla"
    bl_label = "Reset to Vanilla MetaHuman"
    bl_description = "Zero micro-sculpt strength, reset FaceBoard controls, and restore original MetaHuman texture filepaths"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        props = context.scene.facial_micro_tuning  # type: ignore[attr-defined]
        props.sculpt_strength = 0.0
        props.mood_strength = 0.0
        update_micro_sculpt_strength(props.character_name, 0.0)
        head_obj = bpy.data.objects.get(f"{props.character_name}_head_lod0_mesh")
        if head_obj is not None and MOD_MULTIRES in head_obj.modifiers:
            head_obj.modifiers.remove(head_obj.modifiers[MOD_MULTIRES])
        apply_mood_controls(props.character_name, {}, mood_strength=0.0)
        set_bald_reference_mode(props.character_name, False)

        restored = 0
        for img in bpy.data.images:
            if "fmt_orig_filepath" in img:
                img.filepath = str(img["fmt_orig_filepath"])
                img.reload()
                restored += 1

        self.report({"INFO"}, f"Reset '{props.character_name}' to vanilla MetaHuman ({restored} textures restored).")
        return {"FINISHED"}


class FMT_OT_run_pytorch_solver(Operator):
    bl_idname = "fmt.run_pytorch_solver"
    bl_label = "Re-Run Neural Multi-View Solver"
    bl_description = "Invoke local CUDA PyTorch inverse-rendering + 4K biophysical PBR pipeline and auto-reload bundle"

    def execute(self, context: bpy.types.Context) -> set[str]:
        from ...bridge.dependency_manager import (
            resolve_engine_script,
            resolve_output_dir,
            resolve_pytorch_python,
            resolve_repo_root,
        )

        props = context.scene.facial_micro_tuning  # type: ignore[attr-defined]
        py_exe = resolve_pytorch_python(props.pytorch_python_exe or None)
        if py_exe is None or not py_exe.is_file():
            self.report({"ERROR"}, f"PyTorch Python executable not found: {props.pytorch_python_exe}")
            return {"CANCELLED"}

        repo_root = resolve_repo_root()
        ref_dir = Path(bpy.path.abspath(props.reference_images_dir)) if props.reference_images_dir else (repo_root / "test_face")
        bundle_dir = resolve_output_dir("dahlia_micro_tuned", repo_root)

        for script_name in ("02_extract_reference_features.py", "03_run_inverse_tuning.py", "04_enhance_pbr_and_eyes.py"):
            script_p = resolve_engine_script("facial_micro_tuning", script_name, repo_root)
            if not script_p.is_file():
                self.report({"ERROR"}, f"Engine script not found: {script_p}")
                return {"CANCELLED"}
            cmd = [str(py_exe), str(script_p)]
            if script_name == "02_extract_reference_features.py" and ref_dir.is_dir():
                cmd.extend(["--ref_dir", str(ref_dir)])
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0:
                self.report({"ERROR"}, f"{script_name} failed: {res.stderr[-240:]}")
                return {"CANCELLED"}

        props.tuning_bundle_dir = str(bundle_dir)
        return bpy.ops.fmt.apply_bundle("EXEC_DEFAULT")  # type: ignore[return-value]


class FMT_PT_main_panel(Panel):
    bl_label = "Facial Micro-Tuning"
    bl_idname = "FMT_PT_main_panel"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Facial Micro-Tuning"

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        props = context.scene.facial_micro_tuning  # type: ignore[attr-defined]

        col = layout.column(align=True)
        col.prop(props, "character_name")
        col.prop(props, "tuning_bundle_dir")

        row = layout.row(align=True)
        row.scale_y = 1.35
        row.operator("fmt.apply_bundle", icon="MOD_DISPLACE")
        row.operator("fmt.reset_to_vanilla", text="", icon="LOOP_BACK")

        box_live = layout.box()
        box_live.label(text="Live Likeness & Mood Controls", icon="OUTLINER_OB_ARMATURE")
        box_live.prop(props, "sculpt_strength", slider=True)
        box_live.prop(props, "enable_physical_multires")
        box_live.prop(props, "physical_relief_scale", slider=True)
        box_live.prop(props, "mood_strength", slider=True)
        box_live.prop(props, "detail_pore_strength", slider=True)
        box_live.prop(props, "sss_scale")
        box_live.prop(props, "bald_reference_mode", toggle=True, icon="OUTLINER_OB_CURVES")
        box_live.prop(props, "match_studio_mood")

        box_ml = layout.box()
        box_ml.label(text="CUDA Multi-View Neural Solver", icon="SHADERFX")
        box_ml.prop(props, "reference_images_dir")
        box_ml.prop(props, "pytorch_python_exe")
        box_ml.operator("fmt.run_pytorch_solver", icon="PLAY")
