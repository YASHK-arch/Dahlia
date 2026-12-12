"""Blender 5.2+/5.3 N-Panel UI & Operators for Im2Haircut & Hybrid MetaHuman Hair Editor (Stage 4B)."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess

import bpy
from bpy.types import Operator, Panel, UIList

from .groom_attacher import (
    attach_groom_bundle_to_metahuman,
    detect_active_metahuman_prefix,
)
from .hair_component_manager import (
    analyze_scene_hair_components,
    capture_multi_axis_component_views,
    execute_hybrid_hair_edit,
    find_scene_metahuman_objects,
    prepare_multiview_reference_guides,
    revert_hair_to_baseline,
    set_component_highlight_mode,
    verify_hair_integrity,
)


def _export_active_metahuman_cache(out_dir: Path, preferred_char: str | None) -> Path:
    """Export current Blender scene's active MetaHuman head/body/anchors into `out_dir/active_metahuman.npz`."""
    import sys

    from ...bridge.dependency_manager import resolve_repo_root

    scripts_dir = resolve_repo_root() / "engines" / "im2haircut_metahuman" / "scripts"
    if scripts_dir.is_dir() and str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    try:
        from importlib import import_module

        mod = import_module("01_extract_active_metahuman")
        mod.extract_active_metahuman_to_dir(out_dir, character_prefix=preferred_char)
        return out_dir / "active_metahuman.npz"
    except Exception:
        import numpy as np

        out_dir.mkdir(parents=True, exist_ok=True)
        prefix = detect_active_metahuman_prefix(preferred_char)
        head_obj = bpy.data.objects[f"{prefix}_head_lod0_mesh"]
        body_obj = bpy.data.objects.get(f"{prefix}_body_lod0_mesh")
        eye_l_obj = bpy.data.objects.get(f"{prefix}_eyeLeft_lod0_mesh")
        eye_r_obj = bpy.data.objects.get(f"{prefix}_eyeRight_lod0_mesh")

        dg = bpy.context.evaluated_depsgraph_get()
        eh = head_obj.evaluated_get(dg)
        hm = eh.data
        nv = len(hm.vertices)
        hv = np.empty(nv * 3, dtype=np.float32)
        hm.vertices.foreach_get("co", hv)
        hmw = np.array(eh.matrix_world, dtype=np.float32)
        hvw = (np.hstack([hv.reshape(-1, 3), np.ones((nv, 1), dtype=np.float32)]) @ hmw.T)[:, :3]
        hn = np.empty(nv * 3, dtype=np.float32)
        hm.vertices.foreach_get("normal", hn)
        hnw = hn.reshape(-1, 3) @ hmw[:3, :3].T
        hnw /= np.linalg.norm(hnw, axis=-1, keepdims=True) + 1e-8

        bvw = np.zeros((0, 3), dtype=np.float32)
        if body_obj is not None:
            eb = body_obj.evaluated_get(dg)
            bm = eb.data
            nb = len(bm.vertices)
            bv = np.empty(nb * 3, dtype=np.float32)
            bm.vertices.foreach_get("co", bv)
            bmw = np.array(eb.matrix_world, dtype=np.float32)
            bvw = (np.hstack([bv.reshape(-1, 3), np.ones((nb, 1), dtype=np.float32)]) @ bmw.T)[:, :3]
            bvw = bvw[bvw[:, 2] >= float(hvw[:, 2].min()) - 0.32]

        el = np.mean([(eye_l_obj.matrix_world @ v.co)[:] for v in eye_l_obj.data.vertices], axis=0) if eye_l_obj else np.array([0.032, -0.09, float(hvw[:, 2].max()) - 0.125])
        er = np.mean([(eye_r_obj.matrix_world @ v.co)[:] for v in eye_r_obj.data.vertices], axis=0) if eye_r_obj else np.array([-0.032, -0.09, float(hvw[:, 2].max()) - 0.125])
        mid = (np.abs(hvw[:, 0]) < 0.008) & (hvw[:, 1] < -0.06)
        n_reg = mid & (hvw[:, 2] < float(el[2]) - 0.015) & (hvw[:, 2] > float(el[2]) - 0.065)
        ntip = hvw[n_reg][np.argmin(hvw[n_reg, 1])] if np.any(n_reg) else np.array([0.0, -0.14, float(el[2]) - 0.03])
        c_reg = mid & (hvw[:, 2] < float(ntip[2]) - 0.055) & (hvw[:, 2] > float(ntip[2]) - 0.105)
        chin = hvw[c_reg][np.argmin(hvw[c_reg, 1])] if np.any(c_reg) else np.array([0.0, -0.11, float(el[2]) - 0.10])
        crown = hvw[np.argmax(hvw[:, 2])]
        occ_r = (np.abs(hvw[:, 0]) < 0.015) & (hvw[:, 1] > 0.02) & (hvw[:, 2] > float(el[2]) - 0.01) & (hvw[:, 2] < float(crown[2]) - 0.02)
        occ = hvw[occ_r][np.argmax(hvw[occ_r, 1])] if np.any(occ_r) else np.array([0.0, 0.085, float(crown[2]) - 0.065])
        ear_l_z = (hvw[:, 0] > 0.068) & (np.abs(hvw[:, 2] - float(el[2]) + 0.015) < 0.025)
        ear_r_z = (hvw[:, 0] < -0.068) & (np.abs(hvw[:, 2] - float(el[2]) + 0.015) < 0.025)
        ear_l = np.mean(hvw[ear_l_z], axis=0) if np.any(ear_l_z) else np.array([0.075, -0.02, float(el[2]) - 0.01])
        ear_r = np.mean(hvw[ear_r_z], axis=0) if np.any(ear_r_z) else np.array([-0.075, -0.02, float(el[2]) - 0.01])

        np.savez_compressed(
            out_dir / "active_metahuman.npz",
            head_v=hvw.astype(np.float32),
            head_n=hnw.astype(np.float32),
            body_upper_v=bvw.astype(np.float32),
            eye_l=np.asarray(el, dtype=np.float32),
            eye_r=np.asarray(er, dtype=np.float32),
            nose_tip=np.asarray(ntip, dtype=np.float32),
            chin=np.asarray(chin, dtype=np.float32),
            ear_l=np.asarray(ear_l, dtype=np.float32),
            ear_r=np.asarray(ear_r, dtype=np.float32),
            crown_top=np.asarray(crown, dtype=np.float32),
            occipital=np.asarray(occ, dtype=np.float32),
            head_center=np.asarray([0.5 * (el[0] + er[0]), 0.5 * (crown[1] + occ[1]), 0.5 * (crown[2] + chin[2])], dtype=np.float32),
        )
        return out_dir / "active_metahuman.npz"


# ==============================================================================
# Stage 4B: Hybrid MetaHuman Hair Component Analyzer & Prompt Modification Ops
# ==============================================================================


class I2H_UL_HairComponents(UIList):
    """Checklist UI displaying all ML-detected unique hair components with color swatches."""

    bl_idname = "I2H_UL_hair_components"

    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index=0):
        if self.layout_type in {"DEFAULT", "COMPACT"}:
            row = layout.row(align=True)
            row.prop(item, "selected", text="")
            col_box = row.row()
            col_box.scale_x = 0.28
            col_box.prop(item, "color", text="")
            row.label(text=f"{item.name}")
            row.label(text=f"{item.strand_count:,}")
        elif self.layout_type == "GRID":
            layout.alignment = "CENTER"
            layout.prop(item, "selected", text=item.name)


class I2H_OT_AnalyzeHairComponents(Operator):
    bl_idname = "i2h.analyze_hair_components"
    bl_label = "Analyze & Label Hair Components (ML)"
    bl_description = "Inspect imported MetaHuman hair materials, cluster strands into uniquely named components, and color-mark them"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: bpy.types.Context):
        props = context.scene.im2haircut_metahuman
        try:
            res = analyze_scene_hair_components(
                scene=context.scene,
                hair_name=props.target_hair_object or None,
                enable_highlight=props.highlight_components,
                pytorch_python=props.pytorch_python_exe or None,
            )
            names = [c["name"] for c in res["components"]]
            self.report({"INFO"}, f"Detected {len(names)} components: {', '.join(names)}")
            return {"FINISHED"}
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}


class I2H_OT_CaptureHairViews(Operator):
    bl_idname = "i2h.capture_hair_views"
    bl_label = "Capture Multi-Axis Labeled Screenshots"
    bl_description = "Render 6-axis viewport previews of color-marked hair components and export an annotated atlas"
    bl_options = {"REGISTER"}

    def execute(self, context: bpy.types.Context):
        props = context.scene.im2haircut_metahuman
        try:
            res = capture_multi_axis_component_views(
                scene=context.scene,
                hair_name=props.target_hair_object or None,
                highlight_components=True,
                pytorch_python=props.pytorch_python_exe or None,
            )
            props.last_atlas_path = res.get("atlas_path", "")
            self.report({"INFO"}, f"Captured {len(res['captured_axes'])} views -> {props.last_atlas_path or res['views_dir']}")
            return {"FINISHED"}
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}


class I2H_OT_PrepareMultiViewGuides(Operator):
    bl_idname = "i2h.prepare_multiview_guides"
    bl_label = "Capture 4-View Camera Guides"
    bl_description = "Render calibrated Front/Back/Left/Right base head guides & cameras for multi-view reference image generation"
    bl_options = {"REGISTER"}

    def execute(self, context: bpy.types.Context):
        props = context.scene.im2haircut_metahuman
        try:
            res = prepare_multiview_reference_guides(
                scene=context.scene,
                hair_name=props.target_hair_object or None,
                front_reference_image=props.reference_image_path or None,
            )
            props.multiview_refs_dir = res["multiview_dir"]
            self.report({"INFO"}, f"Saved 4-view camera guides -> {res['multiview_dir']}")
            return {"FINISHED"}
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}


class I2H_OT_ApplyHairPrompt(Operator):
    bl_idname = "i2h.apply_hair_prompt"
    bl_label = "Apply Prompt Edit to Selected Components"
    bl_description = "Remove, modify, or regenerate selected MetaHuman hair components via Hybrid Im2Haircut while inheriting materials, rig, and XPBD physics"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: bpy.types.Context):
        props = context.scene.im2haircut_metahuman
        selected = [item.name for item in props.hair_components if item.selected]
        if not selected:
            self.report({"ERROR"}, "Select at least one detected hair component first (click 'Analyze & Label Hair Components').")
            return {"CANCELLED"}

        overrides = {
            "auto_detect_side": bool(props.auto_detect_side),
            "side_sweep_x": float(props.side_sweep_x),
            "height_bias": float(props.ponytail_height_bias),
            "length_scale": float(props.tail_length_scale),
            "fullness_scale": float(props.tail_fullness_scale),
            "volume_scale": float(props.tail_fullness_scale),
            "wave_amp": float(props.tail_wave_amp),
            "wispiness": float(props.tail_wispiness),
            "wrap_tie_collar": bool(props.wrap_tie_collar),
            "auto_research_hairstyle": bool(props.auto_research_hairstyle),
            "optimize_for_render_budget": bool(props.optimize_for_render_budget),
            "inherit_reference_frizz": bool(props.inherit_reference_frizz),
            "frizz_level": float(props.frizz_level),
            "flyaway_ratio": float(props.flyaway_ratio),
            "frizz_frequency": float(props.frizz_frequency),
            "strand_count": int(props.hybrid_strand_count),
            "pts_per_strand": int(props.hybrid_pts_per_strand),
        }

        res = execute_hybrid_hair_edit(
            selected_components=selected,
            operation=props.edit_operation,
            prompt=props.edit_prompt,
            reference_image=props.reference_image_path or None,
            multiview_dir=props.multiview_refs_dir or None,
            overrides=overrides,
            scene=context.scene,
            hair_name=props.target_hair_object or None,
            pytorch_python=props.pytorch_python_exe or None,
            inherit_original_material=props.inherit_original_material,
        )
        if not res.get("ok"):
            self.report({"ERROR"}, str(res.get("error") or res.get("verification", {}).get("issues")))
            return {"CANCELLED"}

        props.highlight_components = False
        props.last_integrity_summary = json.dumps(res.get("verification", {}), default=str)[:1024]
        app = res["applied"]
        self.report(
            {"INFO"},
            f"Applied '{props.edit_operation}' on {selected}: {app['total_curves']:,} curves "
            f"(kept {app['kept_baseline_curves']:,} + gen {app['generated_curves']:,}), "
            f"material='{app['inherited_material']}'",
        )
        return {"FINISHED"}


class I2H_OT_RevertHairBaseline(Operator):
    bl_idname = "i2h.revert_hair_baseline"
    bl_label = "Revert to Original MetaHuman Hair"
    bl_description = "Restore the pristine pre-edit MetaHuman hair groom and original material"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: bpy.types.Context):
        props = context.scene.im2haircut_metahuman
        res = revert_hair_to_baseline(context.scene, props.target_hair_object or None)
        if not res.get("ok"):
            self.report({"ERROR"}, str(res.get("error", "Revert failed.")))
            return {"CANCELLED"}
        props.highlight_components = False
        self.report({"INFO"}, f"Restored baseline MetaHuman hair ({res['restored_curves']:,} curves).")
        return {"FINISHED"}


class I2H_OT_VerifyHairIntegrity(Operator):
    bl_idname = "i2h.verify_hair_integrity"
    bl_label = "Verify Hair Integrity"
    bl_description = "Verify scalp root attachment, NaN safety, inherited MetaHuman materials, rig surface binding, and XPBD physics"

    def execute(self, context: bpy.types.Context):
        props = context.scene.im2haircut_metahuman
        res = verify_hair_integrity(context.scene, props.target_hair_object or None)
        props.last_integrity_summary = json.dumps(res, default=str)[:1024]
        if res["ok"]:
            m = res["metrics"]
            self.report(
                {"INFO"},
                f"Hair Integrity OK | {m['evaluated_curves']:,} eval curves | "
                f"root p95={m['p95_root_to_scalp_mm']}mm | mat='{m['active_material']}'",
            )
        else:
            self.report({"WARNING"}, f"Hair issues: {'; '.join(res['issues'])}")
        return {"FINISHED"}


class I2H_PT_HybridHairEditorPanel(Panel):
    bl_label = "Hybrid MetaHuman Hair Editor (Stage 4B)"
    bl_idname = "I2H_PT_hybrid_hair_editor"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Im2Haircut"
    bl_order = 0

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        props = context.scene.im2haircut_metahuman
        found = find_scene_metahuman_objects(context.scene, props.target_hair_object or None)
        hair_obj = found["hair"]

        box = layout.box()
        box.label(
            text=f"Baseline Groom: {hair_obj.name if hair_obj else '(none detected)'}",
            icon="OUTLINER_OB_CURVES",
        )
        box.prop(props, "target_hair_object")
        row = box.row(align=True)
        row.scale_y = 1.2
        row.operator("i2h.analyze_hair_components", icon="VIEWZOOM")
        row2 = box.row(align=True)
        row2.prop(props, "highlight_components", toggle=True, icon="COLOR")
        row2.operator("i2h.capture_hair_views", text="Multi-Axis Atlas", icon="RENDER_STILL")

        # Component list
        box_c = layout.box()
        box_c.label(text=f"Detected Components ({len(props.hair_components)})", icon="PRESET")
        box_c.template_list(
            "I2H_UL_hair_components",
            "",
            props,
            "hair_components",
            props,
            "active_component_index",
            rows=5,
        )

        # Prompt & Edit Controls
        box_p = layout.box()
        box_p.label(text="Multi-View References & Prompt", icon="MOD_PARTICLE_INSTANCE")
        box_p.prop(props, "edit_operation")
        box_p.prop(props, "edit_prompt")
        box_p.prop(props, "reference_image_path")
        box_p.prop(props, "multiview_refs_dir")
        box_p.operator("i2h.prepare_multiview_guides", icon="CAMERA_DATA")

        box_f = layout.box()
        box_f.label(text="Hairstyle Research, Frizz & Render Budget", icon="HAIR")
        box_f.prop(props, "auto_research_hairstyle")
        box_f.prop(props, "optimize_for_render_budget")
        box_f.prop(props, "inherit_reference_frizz")
        box_f.prop(props, "frizz_level")
        box_f.prop(props, "flyaway_ratio")
        box_f.prop(props, "frizz_frequency")
        box_f.prop(props, "hybrid_pts_per_strand")

        col = box_p.column(align=True)
        col.prop(props, "inherit_original_material")
        col.prop(props, "wrap_tie_collar")
        col.prop(props, "auto_detect_side")
        if not props.auto_detect_side:
            col.prop(props, "side_sweep_x")
        col.prop(props, "ponytail_height_bias")
        col.prop(props, "tail_length_scale")
        col.prop(props, "tail_fullness_scale")
        col.prop(props, "tail_wave_amp")
        col.prop(props, "tail_wispiness")
        col.prop(props, "hybrid_strand_count")

        run_col = layout.column(align=True)
        run_col.scale_y = 1.3
        run_col.operator("i2h.apply_hair_prompt", icon="PLAY")

        util_row = layout.row(align=True)
        util_row.operator("i2h.verify_hair_integrity", text="Verify Integrity", icon="CHECKMARK")
        util_row.operator("i2h.revert_hair_baseline", text="Revert Baseline", icon="LOOP_BACK")


# ==============================================================================
# Stage 4A: Full-Scalp Im2Haircut Operators & Panel (Preserved)
# ==============================================================================


class I2H_OT_AttachGroomBundle(Operator):
    bl_idname = "i2h.attach_bundle"
    bl_label = "Attach Hair Groom Bundle"
    bl_description = "Load an Im2Haircut strand bundle and attach it natively to the active MetaHuman's scalp DiffuseUV + XPBD Dynamics"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: bpy.types.Context):
        props = context.scene.im2haircut_metahuman
        bdir = Path(bpy.path.abspath(props.groom_bundle_dir))
        if not (bdir / "GroomBundleManifest.json").is_file():
            self.report({"ERROR"}, f"Missing GroomBundleManifest.json in {bdir}")
            return {"CANCELLED"}
        try:
            res = attach_groom_bundle_to_metahuman(
                bundle_dir=bdir,
                character_name=props.character_name or None,
                hide_original_hair=props.hide_original_hair,
                radius_scale=props.radius_scale,
                enable_simulation=props.enable_simulation,
                show_guides=props.show_guides,
                surface_deform=props.surface_deform,
                bendiness=props.bendiness,
                damping=props.damping,
            )
            manifest = json.loads((bdir / "GroomBundleManifest.json").read_text(encoding="utf-8"))
            hc = manifest.get("hair_color", {})
            props.character_name = res["character_prefix"]
            props.melanin = float(hc.get("melanin", props.melanin))
            props.melanin_redness = float(hc.get("melanin_redness", props.melanin_redness))
            self.report(
                {"INFO"},
                f"Attached '{res['groom_object']}' -> {res['bind_surface']} ({res['render_curves']:,} render + {res['guides']} guides)",
            )
            return {"FINISHED"}
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}


class I2H_OT_ReconstructAndAttachFromImage(Operator):
    bl_idname = "i2h.reconstruct_from_image"
    bl_label = "Reconstruct & Auto-Attach from Image (CUDA)"
    bl_description = "Extract active MetaHuman scalp, run Im2Haircut CUDA strand reconstruction from Reference Hair Image, and attach natively"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: bpy.types.Context):
        from ...bridge.dependency_manager import (
            resolve_engine_script,
            resolve_output_dir,
            resolve_pytorch_python,
            resolve_repo_root,
        )

        props = context.scene.im2haircut_metahuman
        ref_img = Path(bpy.path.abspath(props.reference_image_path))
        if not ref_img.is_file():
            self.report({"ERROR"}, f"Reference hair image not found: {ref_img}")
            return {"CANCELLED"}
        py_exe = resolve_pytorch_python(props.pytorch_python_exe or None)
        if py_exe is None or not py_exe.is_file():
            self.report({"ERROR"}, f"PyTorch Python not found: {props.pytorch_python_exe}")
            return {"CANCELLED"}

        repo_root = resolve_repo_root()
        bdir = (
            Path(bpy.path.abspath(props.groom_bundle_dir))
            if props.groom_bundle_dir
            else resolve_output_dir("live_groom", repo_root)
        )
        solver_script = resolve_engine_script("im2haircut_metahuman", "02_reconstruct_ponytail_groom.py", repo_root)
        if not solver_script.is_file():
            self.report({"ERROR"}, f"Cannot find 02_reconstruct_ponytail_groom.py at {solver_script}")
            return {"CANCELLED"}

        mh_cache_dir = bdir / "_mh_cache"
        _export_active_metahuman_cache(mh_cache_dir, props.character_name or None)

        cmd = [
            str(py_exe),
            str(solver_script),
            "--image", str(ref_img),
            "--metahuman_npz", str(mh_cache_dir / "active_metahuman.npz"),
            "--out_dir", str(bdir),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            self.report({"ERROR"}, f"CUDA Solver failed: {proc.stderr[-300:]}")
            return {"CANCELLED"}

        props.groom_bundle_dir = str(bdir)
        return bpy.ops.i2h.attach_bundle("EXEC_DEFAULT")


class I2H_PT_MainPanel(Panel):
    bl_label = "Im2Haircut Full-Scalp (Stage 4A)"
    bl_idname = "I2H_PT_main_panel"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Im2Haircut"
    bl_order = 10
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        props = context.scene.im2haircut_metahuman

        try:
            detected = detect_active_metahuman_prefix(props.character_name or None)
        except Exception:
            detected = "(none detected)"

        box = layout.box()
        box.label(text=f"Active MetaHuman: {detected}", icon="ARMATURE_DATA")
        box.prop(props, "character_name")
        box.prop(props, "reference_image_path")
        box.prop(props, "groom_bundle_dir")
        box.prop(props, "pytorch_python_exe")

        col = layout.column(align=True)
        col.scale_y = 1.25
        col.operator("i2h.reconstruct_from_image", icon="OUTLINER_OB_CURVES")
        col.operator("i2h.attach_bundle", icon="IMPORT")

        box2 = layout.box()
        box2.label(text="MetaHuman Groom & XPBD Dynamics", icon="CURVES_DATA")
        box2.prop(props, "hide_original_hair")
        box2.prop(props, "surface_deform")
        box2.prop(props, "enable_simulation")
        box2.prop(props, "show_guides")
        box2.prop(props, "radius_scale")
        box2.prop(props, "bendiness")
        box2.prop(props, "damping")

        box3 = layout.box()
        box3.label(text="Principled Hair Shader (CHIANG)", icon="MATERIAL")
        box3.prop(props, "melanin")
        box3.prop(props, "melanin_redness")
        box3.prop(props, "hair_roughness")
        box3.prop(props, "hair_coat")
        box3.prop(props, "hair_tint")


CLASSES = (
    I2H_UL_HairComponents,
    I2H_OT_AnalyzeHairComponents,
    I2H_OT_CaptureHairViews,
    I2H_OT_PrepareMultiViewGuides,
    I2H_OT_ApplyHairPrompt,
    I2H_OT_RevertHairBaseline,
    I2H_OT_VerifyHairIntegrity,
    I2H_PT_HybridHairEditorPanel,
    I2H_OT_AttachGroomBundle,
    I2H_OT_ReconstructAndAttachFromImage,
    I2H_PT_MainPanel,
)
