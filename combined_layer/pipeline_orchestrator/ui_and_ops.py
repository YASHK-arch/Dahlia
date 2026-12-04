"""Blender 5.2+ Sidebar UI & Operators for the unified Dahlia Pipeline & Future Stub Nodes."""

from __future__ import annotations

import json
from typing import ClassVar

import bpy
from bpy.props import StringProperty
from bpy.types import Operator, Panel

from ..bridge.dependency_manager import check_environment
from .mcp_automation import auto_heal_scene, dahlia_status, run_pipeline, run_stage
from .registry import PIPELINE_STAGES
from .stubs import execute_stub_node


class DAHLIA_OT_check_environment(Operator):
    bl_idname = "dahlia.check_environment"
    bl_label = "Check Environment & MCP"
    bl_description = "Verify Character DNA, CUDA PyTorch, Repo Root, and Blender MCP bridge status"

    def execute(self, context: bpy.types.Context) -> set[str]:
        status = dahlia_status()
        env = status["environment"]
        msg = (
            f"DNA={'OK' if env['character_dna_available'] else 'MISSING'} | "
            f"PyTorch={'OK' if env['pytorch_available'] else 'MISSING'} | "
            f"Char={status['character_name'] or 'none'} | "
            f"MCP={'READY' if env['mcp_bridge_active'] else 'OFF'}"
        )
        if context.scene and hasattr(context.scene, "dahlia_pipeline"):
            context.scene.dahlia_pipeline.last_run_summary = json.dumps(status, default=str)[:4096]
        self.report({"INFO"}, msg)
        return {"FINISHED"}


class DAHLIA_OT_run_stage(Operator):
    bl_idname = "dahlia.run_stage"
    bl_label = "Run Pipeline Stage"
    bl_description = "Execute a single Dahlia pipeline stage (or inspect a future stub node safely)"
    bl_options: ClassVar[set[str]] = {"REGISTER", "UNDO"}

    stage_id: StringProperty(name="Stage ID", default="stage1_character_assembly")

    def execute(self, context: bpy.types.Context) -> set[str]:
        res = run_stage(self.stage_id)
        if res.get("status") == "NOT_IMPLEMENTED_STUB":
            self.report({"INFO"}, res.get("message", "Future stub node (no-op)"))
            return {"FINISHED"}
        if not res.get("ok"):
            self.report({"ERROR"}, f"{self.stage_id}: {res.get('error', res.get('status'))}")
            return {"CANCELLED"}
        self.report({"INFO"}, f"{self.stage_id} completed successfully.")
        return {"FINISHED"}


class DAHLIA_OT_run_automated_pipeline(Operator):
    bl_idname = "dahlia.run_automated_pipeline"
    bl_label = "Run Automated Pipeline"
    bl_description = "Execute implemented pipeline stages in sequence with automatic scene verification"
    bl_options: ClassVar[set[str]] = {"REGISTER", "UNDO"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        res = run_pipeline(include_future_stubs=False, stop_on_error=True)
        if not res.get("ok"):
            last = res["results"][-1] if res["results"] else {}
            err_detail = last.get("error", last.get("status"))
            self.report({"ERROR"}, f"Pipeline stopped at {last.get('stage_id')}: {err_detail}")
            return {"CANCELLED"}
        self.report({"INFO"}, f"Executed {len(res['executed_stages'])} stages cleanly.")
        return {"FINISHED"}


class DAHLIA_OT_verify_and_heal(Operator):
    bl_idname = "dahlia.verify_and_heal"
    bl_label = "Verify & Auto-Heal Scene"
    bl_description = "Check modifier order, unit scale, camera, and RigLogic drivers and fix recoverable issues"
    bl_options: ClassVar[set[str]] = {"REGISTER", "UNDO"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        char = context.scene.dahlia_pipeline.character_name if context.scene else None
        res = auto_heal_scene(char or None)
        healed = ", ".join(res["healed"]) if res["healed"] else "none"
        if res["ok"]:
            self.report({"INFO"}, f"Scene verified OK (healed: {healed}).")
        else:
            self.report({"WARNING"}, f"Remaining issues: {'; '.join(res['remaining_issues'])}")
        return {"FINISHED"}


class DAHLIA_OT_inspect_stub_node(Operator):
    bl_idname = "dahlia.inspect_stub_node"
    bl_label = "Inspect Planned Node"
    bl_description = "Query future stub node IO contract safely without mutating the scene"

    stage_id: StringProperty(name="Stage ID", default="stage0_rl_autosolve")

    def execute(self, context: bpy.types.Context) -> set[str]:
        res = execute_stub_node(self.stage_id)
        if context.scene and hasattr(context.scene, "dahlia_pipeline"):
            context.scene.dahlia_pipeline.last_run_summary = json.dumps(res, default=str)[:4096]
        self.report({"INFO"}, f"[STUB] {res.get('title')}: inputs={res.get('planned_inputs')}")
        return {"FINISHED"}


class BaseDahliaPanel(Panel):
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Dahlia Pipeline"


class DAHLIA_PT_pipeline_main(BaseDahliaPanel):
    bl_label = "Dahlia Studio & MCP Bridge"
    bl_idname = "DAHLIA_PT_pipeline_main"
    bl_order = 0

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        if layout is None or context.scene is None:
            return
        dp = context.scene.dahlia_pipeline
        env = check_environment(context.scene)

        box = layout.box()
        box.label(text="Environment & Dependencies", icon="TOOL_SETTINGS")
        dna_status = f"Ready ({env['character_dna_version']})" if env["character_dna_available"] else "Not Enabled"
        box.label(
            text=f"Character DNA: {dna_status}",
            icon="CHECKMARK" if env["character_dna_available"] else "ERROR",
        )
        box.label(
            text=f"CUDA PyTorch: {'Ready' if env['pytorch_available'] else 'Set Path'}",
            icon="CHECKMARK" if env["pytorch_available"] else "INFO",
        )
        box.label(
            text=f"MCP Bridge: {'dahlia_mcp Active' if env['mcp_bridge_active'] else 'Inactive'}",
            icon="LINKED" if env["mcp_bridge_active"] else "UNLINKED",
        )
        box.label(
            text=f"Active Character: {env['active_character'] or '(none)'}",
            icon="ARMATURE_DATA",
        )

        col = layout.column(align=True)
        col.prop(dp, "character_name")
        col.prop(dp, "repo_root")
        col.prop(dp, "pytorch_python_exe")

        row = layout.row(align=True)
        row.operator("dahlia.check_environment", icon="FILE_REFRESH")
        row.operator("dahlia.verify_and_heal", icon="CHECKMARK")


class DAHLIA_PT_pipeline_stages(BaseDahliaPanel):
    bl_label = "Automated Pipeline Stages"
    bl_idname = "DAHLIA_PT_pipeline_stages"
    bl_order = 10

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        if layout is None or context.scene is None:
            return
        dp = context.scene.dahlia_pipeline

        col = layout.column(align=True)
        col.prop(dp, "manifest_path")
        col.prop(dp, "face_reference_dir")
        col.prop(dp, "tuning_bundle_dir")
        col.prop(dp, "hair_reference_image")
        col.prop(dp, "groom_bundle_dir")
        col.prop(dp, "auto_verify_after_stage")
        col.prop(dp, "human_feedback_gate")

        run_row = layout.row(align=True)
        run_row.scale_y = 1.35
        run_row.operator("dahlia.run_automated_pipeline", icon="PLAY")

        box = layout.box()
        box.label(text="Individual Implemented Stages", icon="NODETREE")
        for spec in PIPELINE_STAGES:
            if spec.status != "IMPLEMENTED":
                continue
            r = box.row(align=True)
            op = r.operator("dahlia.run_stage", text=spec.title, icon="TRIA_RIGHT")
            op.stage_id = spec.stage_id


class DAHLIA_PT_future_stubs(BaseDahliaPanel):
    bl_label = "Planned Future Nodes (Stubs)"
    bl_idname = "DAHLIA_PT_future_stubs"
    bl_order = 20
    bl_options: ClassVar[set[str]] = {"DEFAULT_CLOSED"}

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        if layout is None or context.scene is None:
            return
        dp = context.scene.dahlia_pipeline

        layout.prop(dp, "dress_concept_image")
        box = layout.box()
        box.label(text="Bland Nodes (Non-Breaking Roadmapped Engines)", icon="INFO")
        for spec in PIPELINE_STAGES:
            if spec.status != "FUTURE_STUB":
                continue
            row = box.row(align=True)
            row.label(text=spec.title, icon="NODE")
            op = row.operator("dahlia.inspect_stub_node", text="Contract", icon="QUESTION")
            op.stage_id = spec.stage_id


CLASSES = (
    DAHLIA_OT_check_environment,
    DAHLIA_OT_run_stage,
    DAHLIA_OT_run_automated_pipeline,
    DAHLIA_OT_verify_and_heal,
    DAHLIA_OT_inspect_stub_node,
    DAHLIA_PT_pipeline_main,
    DAHLIA_PT_pipeline_stages,
    DAHLIA_PT_future_stubs,
)
