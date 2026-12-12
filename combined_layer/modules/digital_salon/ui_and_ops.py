"""Blender 5.2+/5.3 Sidebar Panel & Operators for Digital Salon Physics & Agentic Copilot."""

from __future__ import annotations

import bpy

from .salon_bridge import (
    digital_salon_auto_refine,
    digital_salon_chat,
    digital_salon_reset_bun,
    digital_salon_simulate,
)


def _collect_ui_overrides(ds) -> dict[str, object]:
    return {
        "gravity": float(ds.gravity),
        "edge_k": float(ds.edge_k),
        "bend_k": float(ds.bend_k),
        "torsion_k": float(ds.torsion_k),
        "gravity_k": float(ds.gravity_k),
        "damping": float(ds.damping),
        "friction": float(ds.friction),
        "flip_weight": float(ds.flip_weight),
        "solid_collision": bool(ds.solid_collision),
        "hair_collision": bool(ds.hair_collision),
        "wind_x": float(ds.wind_x),
        "wind_y": float(ds.wind_y),
        "wind_z": float(ds.wind_z),
        "tie_radius_m": float(ds.tie_radius_mm) * 0.001,
        "exit_pitch_deg": float(ds.exit_pitch_deg),
        "sweep_x_m": float(ds.sweep_x_cm) * 0.01,
        "posterior_depth_m": float(ds.posterior_depth_cm) * 0.01,
        "tail_length_m": float(ds.tail_length_cm) * 0.01,
        "perm_wave_amp_m": float(ds.perm_wave_mm) * 0.001,
        "perm_wave_freq": float(ds.perm_wave_freq),
        "spiral_rad": float(ds.spiral_rad_mm) * 0.001,
        "spiral_impact": float(ds.spiral_impact),
        "lock_spacing": float(ds.lock_spacing),
        "ribbon_aspect": float(ds.ribbon_aspect),
        "clump_coherence": float(ds.clump_coherence),
        "interpolate_ratio": float(ds.interpolate_ratio),
        "parting_impact": float(ds.parting_impact),
        "dir_noise": float(ds.dir_noise),
        "grav_noise": float(ds.grav_noise_mm) * 0.001,
        "hair_thickness_scale": float(ds.hair_thickness_scale),
        "layer_feather": float(ds.layer_feather),
        "micro_frizz_mm": float(ds.micro_frizz_mm),
        "flyaway_ratio": float(ds.flyaway_ratio),
    }


class DS_OT_send_copilot_chat(bpy.types.Operator):
    bl_idname = "dahlia_salon.send_chat"
    bl_label = "Send to Tony Sensei Copilot"
    bl_description = "Execute a conversational fine-control instruction with Digital Salon CUDA physics"

    def execute(self, context):
        sc = context.scene
        ds = sc.dahlia_digital_salon
        try:
            res = digital_salon_chat(
                message=ds.chat_prompt,
                scene=sc,
                hair_name=ds.target_hair_object or None,
                multiview_dir=ds.multiview_refs_dir or None,
                components=ds.target_components,
                sim_steps=ds.sim_steps,
                pytorch_python=ds.pytorch_python_exe or None,
            )
            self.report({"INFO"}, f"Digital Salon Turn {res.get('last_turn', {}).get('turn', '?')} applied.")
            return {"FINISHED"}
        except Exception as exc:
            self.report({"ERROR"}, f"Digital Salon chat failed: {exc}")
            return {"CANCELLED"}


class DS_OT_auto_refine_multiview(bpy.types.Operator):
    bl_idname = "dahlia_salon.auto_refine_multiview"
    bl_label = "Auto-Refine From 4-View Refs"
    bl_description = "Run automated Stylist <-> Tony Sensei conversation starting from hair bun using 4-view references"

    def execute(self, context):
        sc = context.scene
        ds = sc.dahlia_digital_salon
        try:
            res = digital_salon_auto_refine(
                multiview_dir=ds.multiview_refs_dir or None,
                max_turns=ds.auto_refine_turns,
                reset_from_bun=ds.reset_from_bun_on_auto,
                scene=sc,
                hair_name=ds.target_hair_object or None,
                components=ds.target_components,
                pytorch_python=ds.pytorch_python_exe or None,
            )
            em = res.get("manifest", {}).get("eval_metrics", {})
            self.report({"INFO"}, f"Auto-Refine finished! score={em.get('combined_score', 0):.3f}")
            return {"FINISHED"}
        except Exception as exc:
            self.report({"ERROR"}, f"Auto-Refine failed: {exc}")
            return {"CANCELLED"}


class DS_OT_simulate_physics(bpy.types.Operator):
    bl_idname = "dahlia_salon.simulate_physics"
    bl_label = "Run Digital Salon Physics"
    bl_description = "Apply current physics/groom sliders and settle strands with Implicit + SDF + FLIP/PIC CUDA solver"

    def execute(self, context):
        sc = context.scene
        ds = sc.dahlia_digital_salon
        try:
            res = digital_salon_simulate(
                sim_steps=ds.sim_steps,
                overrides=_collect_ui_overrides(ds),
                scene=sc,
                hair_name=ds.target_hair_object or None,
                multiview_dir=ds.multiview_refs_dir or None,
                components=ds.target_components,
                pytorch_python=ds.pytorch_python_exe or None,
            )
            self.report({"INFO"}, f"Simulated {ds.sim_steps} steps ({res.get('manifest', {}).get('total_curves', 0):,} curves).")
            return {"FINISHED"}
        except Exception as exc:
            self.report({"ERROR"}, f"Physics simulation failed: {exc}")
            return {"CANCELLED"}


class DS_OT_reset_to_bun(bpy.types.Operator):
    bl_idname = "dahlia_salon.reset_to_bun"
    bl_label = "Reset to Hair Bun Baseline"
    bl_description = "Revert the MetaHuman hair and Digital Salon session cleanly back to the original top_bun"

    def execute(self, context):
        sc = context.scene
        ds = sc.dahlia_digital_salon
        try:
            digital_salon_reset_bun(
                scene=sc,
                hair_name=ds.target_hair_object or None,
                pytorch_python=ds.pytorch_python_exe or None,
            )
            self.report({"INFO"}, "Reverted hair to original MetaHuman hair bun baseline.")
            return {"FINISHED"}
        except Exception as exc:
            self.report({"ERROR"}, f"Reset failed: {exc}")
            return {"CANCELLED"}


class VIEW3D_PT_dahlia_digital_salon(bpy.types.Panel):
    bl_label = "Stage 4C: Digital Salon Physics & Copilot"
    bl_idname = "VIEW3D_PT_dahlia_digital_salon"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Dahlia Pipeline"
    bl_order = 46

    def draw(self, context):
        layout = self.layout
        ds = context.scene.dahlia_digital_salon

        box_chat = layout.box()
        box_chat.label(text="Tony Sensei Agentic Copilot", icon="OUTLINER_OB_CURVES")
        box_chat.prop(ds, "target_components")
        box_chat.prop(ds, "multiview_refs_dir")
        box_chat.prop(ds, "chat_prompt")
        row = box_chat.row(align=True)
        row.operator("dahlia_salon.send_chat", icon="PLAY")
        row.operator("dahlia_salon.reset_to_bun", text="Reset Bun", icon="LOOP_BACK")

        row_auto = box_chat.row(align=True)
        row_auto.prop(ds, "auto_refine_turns")
        row_auto.prop(ds, "reset_from_bun_on_auto", text="From Bun")
        box_chat.operator("dahlia_salon.auto_refine_multiview", icon="SHADERFX")

        if ds.last_copilot_reply:
            box_chat.label(text=ds.last_copilot_reply[:92])
        if ds.last_metrics_summary:
            box_chat.label(text=ds.last_metrics_summary[:92], icon="CHECKMARK")

        box_phys = layout.box()
        box_phys.label(text="CUDA Physics (Implicit + FLIP/PIC + SDF)", icon="PHYSICS")
        col = box_phys.column(align=True)
        col.prop(ds, "sim_steps")
        col.prop(ds, "gravity")
        col.prop(ds, "edge_k")
        col.prop(ds, "bend_k")
        col.prop(ds, "torsion_k")
        col.prop(ds, "gravity_k")
        col.prop(ds, "damping")
        col.prop(ds, "friction")
        col.prop(ds, "flip_weight")
        row_t = col.row(align=True)
        row_t.prop(ds, "solid_collision", text="Head SDF")
        row_t.prop(ds, "hair_collision", text="FLIP/PIC")
        row_w = col.row(align=True)
        row_w.prop(ds, "wind_x", text="Wx")
        row_w.prop(ds, "wind_y", text="Wy")
        row_w.prop(ds, "wind_z", text="Wz")

        box_g = layout.box()
        box_g.label(text="Salon Grooming & Perm Controls", icon="BRUSH_DATA")
        col_g = box_g.column(align=True)
        col_g.prop(ds, "tie_radius_mm")
        col_g.prop(ds, "exit_pitch_deg")
        col_g.prop(ds, "sweep_x_cm")
        col_g.prop(ds, "posterior_depth_cm")
        col_g.prop(ds, "tail_length_cm")
        col_g.prop(ds, "perm_wave_mm")
        col_g.prop(ds, "perm_wave_freq")
        col_g.prop(ds, "spiral_rad_mm")
        col_g.prop(ds, "spiral_impact")
        col_g.prop(ds, "lock_spacing")
        col_g.prop(ds, "ribbon_aspect")
        col_g.prop(ds, "clump_coherence")
        col_g.prop(ds, "interpolate_ratio")
        col_g.prop(ds, "parting_impact")
        col_g.prop(ds, "dir_noise")
        col_g.prop(ds, "grav_noise_mm")
        col_g.prop(ds, "hair_thickness_scale")
        col_g.prop(ds, "layer_feather")
        col_g.prop(ds, "micro_frizz_mm")
        col_g.prop(ds, "flyaway_ratio")
        box_g.operator("dahlia_salon.simulate_physics", icon="MOD_PHYSICS")


_CLASSES = (
    DS_OT_send_copilot_chat,
    DS_OT_auto_refine_multiview,
    DS_OT_simulate_physics,
    DS_OT_reset_to_bun,
    VIEW3D_PT_dahlia_digital_salon,
)


def register() -> None:
    for cls in _CLASSES:
        bpy.utils.register_class(cls)


def unregister() -> None:
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
