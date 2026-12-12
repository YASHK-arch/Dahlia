"""Agent-MCP automation, scene verification, and error-recovery engine for Dahlia Studio."""

from __future__ import annotations

import json
import logging
import traceback
from pathlib import Path
from typing import Any

import bpy

from ..bridge.dependency_manager import (
    check_environment,
    detect_active_character_prefix,
    resolve_output_dir,
    resolve_pytorch_python,
    resolve_repo_root,
)
from .registry import STAGE_MAP, list_stages
from .stubs import execute_stub_node

logger = logging.getLogger("dahlia_studio.mcp")


def _record_summary(scene: bpy.types.Scene | None, payload: dict[str, Any]) -> None:
    if scene is not None and hasattr(scene, "dahlia_pipeline"):
        try:
            scene.dahlia_pipeline.last_run_summary = json.dumps(payload, default=str)[:4096]
        except (AttributeError, TypeError, ValueError) as exc:
            logger.debug("Could not record pipeline summary: %s", exc)


def dahlia_status(character_name: str | None = None) -> dict[str, Any]:
    """Return full environment, active character, stage readiness, and MCP bridge status."""
    scene = getattr(bpy.context, "scene", None)
    env = check_environment(scene)
    char = character_name or env.get("active_character")
    if not char and scene is not None and hasattr(scene, "dahlia_pipeline"):
        char = scene.dahlia_pipeline.character_name or None
    verification = verify_scene_state(char) if char else {"ok": False, "issues": ["No active MetaHuman in scene"]}
    return {
        "environment": env,
        "character_name": char,
        "verification": verification,
        "stages": list_stages(include_stubs=True),
    }


def verify_scene_state(character_name: str | None = None) -> dict[str, Any]:
    """Inspect active MetaHuman meshes, modifier ordering, shaders, grooms, and camera."""
    scene = getattr(bpy.context, "scene", None)
    char = detect_active_character_prefix(character_name)
    issues: list[str] = []
    auto_fixable: list[str] = []
    metrics: dict[str, Any] = {"character_name": char}

    if scene is None:
        return {"ok": False, "issues": ["No active Blender scene"], "auto_fixable": [], "metrics": metrics}

    if round(scene.unit_settings.scale_length, 3) != 1.0:
        issues.append(f"Scene unit scale is {scene.unit_settings.scale_length} (expected 1.0 meters)")
        auto_fixable.append("reset_unit_scale")

    if not char:
        issues.append("No `<char>_head_lod0_mesh` detected in scene")
        return {"ok": False, "issues": issues, "auto_fixable": auto_fixable, "metrics": metrics}

    head_obj = bpy.data.objects.get(f"{char}_head_lod0_mesh")
    body_obj = bpy.data.objects.get(f"{char}_body_lod0_mesh")
    face_gui = bpy.data.objects.get(f"{char}_face_gui")
    metrics["has_head"] = head_obj is not None
    metrics["has_body"] = body_obj is not None
    metrics["has_face_gui"] = face_gui is not None

    if head_obj is not None:
        mod_names = [m.name for m in head_obj.modifiers]
        metrics["head_modifiers"] = mod_names
        if (
            "FMT_MicroSculpt" in mod_names
            and "Armature" in mod_names
            and mod_names.index("FMT_MicroSculpt") > mod_names.index("Armature")
        ):
            issues.append("FMT_MicroSculpt is ordered after Armature; expressions may mis-deform")
            auto_fixable.append("reorder_fmt_micro_sculpt")

    head_mat = bpy.data.materials.get(f"{char}_head_shader")
    metrics["has_head_shader"] = head_mat is not None
    if head_mat and head_mat.node_tree:
        metrics["has_detail_normal_node"] = head_mat.node_tree.nodes.get("CA_DetailNormalMix") is not None

    i2h_hair = bpy.data.objects.get(f"{char}_i2h_hair")
    metrics["has_i2h_hair"] = i2h_hair is not None
    if i2h_hair is not None and i2h_hair.type == "CURVES":
        metrics["i2h_curve_count"] = len(i2h_hair.data.curves)
        metrics["i2h_has_surface_uv"] = "surface_uv_coordinate" in i2h_hair.data.attributes

    metrics["has_active_camera"] = scene.camera is not None
    if scene.camera is None and bpy.data.objects.get("CA_Portrait_Camera") is not None:
        issues.append("CA_Portrait_Camera exists but is not assigned as active scene camera")
        auto_fixable.append("assign_portrait_camera")

    return {
        "ok": len(issues) == 0,
        "issues": issues,
        "auto_fixable": auto_fixable,
        "metrics": metrics,
    }


def auto_heal_scene(character_name: str | None = None) -> dict[str, Any]:
    """Automatically fix common recoverable Blender scene issues."""
    scene = getattr(bpy.context, "scene", None)
    char = detect_active_character_prefix(character_name)
    healed: list[str] = []

    if scene is not None and round(scene.unit_settings.scale_length, 3) != 1.0:
        scene.unit_settings.scale_length = 1.0
        healed.append("reset_unit_scale")

    if scene is not None and scene.camera is None:
        cam = bpy.data.objects.get("CA_Portrait_Camera")
        if cam is not None:
            scene.camera = cam
            healed.append("assign_portrait_camera")

    if char:
        head_obj = bpy.data.objects.get(f"{char}_head_lod0_mesh")
        if head_obj is not None:
            mod_names = [m.name for m in head_obj.modifiers]
            if "FMT_MicroSculpt" in mod_names and "Armature" in mod_names:
                ms_idx = mod_names.index("FMT_MicroSculpt")
                arm_idx = mod_names.index("Armature")
                if ms_idx > arm_idx:
                    with bpy.context.temp_override(object=head_obj):
                        bpy.ops.object.modifier_move_to_index(modifier="FMT_MicroSculpt", index=arm_idx)
                    healed.append("reorder_fmt_micro_sculpt")

    if hasattr(bpy.ops, "character_dna") and hasattr(bpy.ops.character_dna, "force_evaluate"):
        try:
            bpy.ops.character_dna.force_evaluate("EXEC_DEFAULT")
            healed.append("force_evaluate_dna")
        except (RuntimeError, AttributeError) as exc:
            logger.debug("character_dna.force_evaluate skipped: %s", exc)

    post_check = verify_scene_state(char)
    result = {
        "ok": post_check["ok"],
        "healed": healed,
        "remaining_issues": post_check["issues"],
        "metrics": post_check["metrics"],
    }
    _record_summary(scene, result)
    return result


def _run_stage1_assembly(scene: bpy.types.Scene, kwargs: dict[str, Any]) -> dict[str, Any]:
    dp = scene.dahlia_pipeline
    manifest = kwargs.get("manifest_path") or dp.manifest_path
    if not manifest:
        return {
            "ok": False,
            "status": "MISSING_INPUT",
            "stage_id": "stage1_character_assembly",
            "error": "No CharacterAssemblyManifest.json path supplied.",
            "recovery_hint": "Set `scene.dahlia_pipeline.manifest_path` or pass `manifest_path=...`.",
        }
    manifest_p = Path(bpy.path.abspath(str(manifest)))
    if not manifest_p.is_file():
        return {
            "ok": False,
            "status": "FILE_NOT_FOUND",
            "stage_id": "stage1_character_assembly",
            "error": f"Manifest file not found: {manifest_p}",
            "recovery_hint": "Verify Unreal Interchange export folder and manifest filename.",
        }
    res = bpy.ops.character_assembly.import_manifest("EXEC_DEFAULT", filepath=str(manifest_p))
    return {
        "ok": "FINISHED" in res,
        "status": "COMPLETED" if "FINISHED" in res else "FAILED",
        "stage_id": "stage1_character_assembly",
        "operator_result": list(res),
        "manifest_path": str(manifest_p),
    }


def _run_stage2_micro_tuning(scene: bpy.types.Scene, kwargs: dict[str, Any]) -> dict[str, Any]:
    dp = scene.dahlia_pipeline
    fmt = scene.facial_micro_tuning
    char = kwargs.get("character_name") or dp.character_name or detect_active_character_prefix() or "dahlia_char"
    fmt.character_name = char

    bundle_dir = kwargs.get("tuning_bundle_dir") or dp.tuning_bundle_dir or fmt.tuning_bundle_dir
    if not bundle_dir:
        cand = resolve_output_dir("dahlia_micro_tuned")
        if (cand / "TuningBundleManifest.json").is_file():
            bundle_dir = str(cand)

    run_solver = bool(kwargs.get("run_solver", False))
    manifest_missing = (
        not bundle_dir or not (Path(bpy.path.abspath(str(bundle_dir))) / "TuningBundleManifest.json").is_file()
    )
    if run_solver or manifest_missing:
        py_pref = kwargs.get("pytorch_python_exe") or dp.pytorch_python_exe or fmt.pytorch_python_exe or None
        py_exe = resolve_pytorch_python(py_pref)
        if py_exe is None:
            return {
                "ok": False,
                "status": "MISSING_DEPENDENCY",
                "stage_id": "stage2_facial_micro_tuning",
                "error": "No CUDA PyTorch Python found and no existing TuningBundleManifest.json available.",
                "recovery_hint": "Set `pytorch_python_exe` or provide an existing `tuning_bundle_dir`.",
            }
        fmt.pytorch_python_exe = str(py_exe)
        if dp.face_reference_dir:
            fmt.reference_images_dir = dp.face_reference_dir
        res = bpy.ops.fmt.run_pytorch_solver("EXEC_DEFAULT")
    else:
        fmt.tuning_bundle_dir = str(bundle_dir)
        res = bpy.ops.fmt.apply_bundle("EXEC_DEFAULT")

    return {
        "ok": "FINISHED" in res,
        "status": "COMPLETED" if "FINISHED" in res else "FAILED",
        "stage_id": "stage2_facial_micro_tuning",
        "character_name": char,
        "tuning_bundle_dir": fmt.tuning_bundle_dir,
        "operator_result": list(res),
    }


def _run_stage4_im2haircut(scene: bpy.types.Scene, kwargs: dict[str, Any]) -> dict[str, Any]:
    dp = scene.dahlia_pipeline
    i2h = scene.im2haircut_metahuman
    char = kwargs.get("character_name") or dp.character_name or detect_active_character_prefix() or ""
    if char:
        i2h.character_name = char

    bundle_dir = kwargs.get("groom_bundle_dir") or dp.groom_bundle_dir or i2h.groom_bundle_dir
    if not bundle_dir:
        cand = resolve_output_dir("dahlia_ponytail")
        if (cand / "GroomBundleManifest.json").is_file():
            bundle_dir = str(cand)

    ref_img = kwargs.get("hair_reference_image") or dp.hair_reference_image or i2h.reference_image_path
    run_solver = bool(kwargs.get("run_solver", False))
    groom_missing = (
        not bundle_dir or not (Path(bpy.path.abspath(str(bundle_dir))) / "GroomBundleManifest.json").is_file()
    )
    if run_solver or groom_missing:
        if not ref_img or not Path(bpy.path.abspath(str(ref_img))).is_file():
            return {
                "ok": False,
                "status": "MISSING_INPUT",
                "stage_id": "stage4_im2haircut_groom",
                "error": "No GroomBundleManifest.json and no valid reference hair image supplied.",
                "recovery_hint": "Set `hair_reference_image` or `groom_bundle_dir`.",
            }
        py_pref = kwargs.get("pytorch_python_exe") or dp.pytorch_python_exe or i2h.pytorch_python_exe or None
        py_exe = resolve_pytorch_python(py_pref)
        if py_exe is None:
            return {
                "ok": False,
                "status": "MISSING_DEPENDENCY",
                "stage_id": "stage4_im2haircut_groom",
                "error": "No CUDA PyTorch Python found for Im2Haircut solver.",
                "recovery_hint": "Set `pytorch_python_exe`.",
            }
        i2h.reference_image_path = str(ref_img)
        i2h.pytorch_python_exe = str(py_exe)
        if bundle_dir:
            i2h.groom_bundle_dir = str(bundle_dir)
        res = bpy.ops.i2h.reconstruct_from_image("EXEC_DEFAULT")
    else:
        i2h.groom_bundle_dir = str(bundle_dir)
        res = bpy.ops.i2h.attach_bundle("EXEC_DEFAULT")

    return {
        "ok": "FINISHED" in res,
        "status": "COMPLETED" if "FINISHED" in res else "FAILED",
        "stage_id": "stage4_im2haircut_groom",
        "character_name": i2h.character_name,
        "groom_bundle_dir": i2h.groom_bundle_dir,
        "operator_result": list(res),
    }


def _run_stage4b_hybrid_groom(scene: bpy.types.Scene, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Run Stage 4B: Hybrid MetaHuman Base Groom Component Analysis & Selective Im2Haircut Modification."""
    from ..modules.im2haircut_metahuman.hair_component_manager import (
        analyze_scene_hair_components,
        capture_multi_axis_component_views,
        execute_hybrid_hair_edit,
    )

    dp = scene.dahlia_pipeline
    i2h = scene.im2haircut_metahuman
    hair_name = kwargs.get("hair_name") or i2h.target_hair_object or None
    py_exe = kwargs.get("pytorch_python_exe") or dp.pytorch_python_exe or i2h.pytorch_python_exe or None
    ref_img = (
        kwargs.get("reference_image")
        or kwargs.get("hair_reference_image")
        or dp.hair_reference_image
        or i2h.reference_image_path
        or None
    )

    selected = kwargs.get("components")
    if isinstance(selected, str):
        selected = [c.strip() for c in selected.split(",") if c.strip()]
    if not selected:
        selected = [item.name for item in i2h.hair_components if item.selected]

    # Always ensure components are analyzed if none selected yet
    if not selected:
        analysis = analyze_scene_hair_components(scene=scene, hair_name=hair_name, pytorch_python=py_exe)
        selected = [c["name"] for c in analysis["components"] if c["name"] in ("top_bun", "occipital_bun")]
        if not selected and analysis["components"]:
            selected = [analysis["components"][0]["name"]]

    if kwargs.get("capture_views", False):
        capture_multi_axis_component_views(scene=scene, hair_name=hair_name, pytorch_python=py_exe)

    operation = str(kwargs.get("operation") or i2h.edit_operation or "regenerate")
    prompt = str(kwargs.get("prompt") or i2h.edit_prompt or "")
    overrides = kwargs.get("overrides")

    res = execute_hybrid_hair_edit(
        selected_components=list(selected),
        operation=operation,
        prompt=prompt,
        reference_image=ref_img,
        multiview_dir=kwargs.get("multiview_dir") or i2h.multiview_refs_dir or None,
        overrides=overrides,
        scene=scene,
        hair_name=hair_name,
        pytorch_python=py_exe,
        inherit_original_material=bool(kwargs.get("inherit_original_material", i2h.inherit_original_material)),
    )
    return {
        "ok": bool(res.get("ok")),
        "status": "COMPLETED" if res.get("ok") else "FAILED",
        "stage_id": "stage4b_hybrid_groom_modifier",
        "selected_components": list(selected),
        "operation": operation,
        "result": res,
    }


def _run_stage4c_digital_salon(scene: bpy.types.Scene, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Run Stage 4C: Digital Salon CUDA Hair Physics & Agentic Multi-View Conversational Refinement."""
    from ..modules.digital_salon.salon_bridge import (
        digital_salon_auto_refine,
        digital_salon_chat,
        digital_salon_simulate,
    )

    dp = scene.dahlia_pipeline
    ds = getattr(scene, "dahlia_digital_salon", None)
    py_exe = kwargs.get("pytorch_python_exe") or dp.pytorch_python_exe or (ds.pytorch_python_exe if ds else "") or None
    hair_name = kwargs.get("hair_name") or (ds.target_hair_object if ds else "") or None
    mv_dir = kwargs.get("multiview_dir") or (ds.multiview_refs_dir if ds else "") or None
    comps = kwargs.get("components") or (ds.target_components if ds else "top_bun")
    mode = str(kwargs.get("mode", "auto_refine")).lower()

    if mode == "chat":
        res = digital_salon_chat(
            message=str(kwargs.get("message") or (ds.chat_prompt if ds else "Refine ponytail physics")),
            overrides=kwargs.get("overrides"),
            scene=scene,
            hair_name=hair_name,
            multiview_dir=mv_dir,
            components=comps,
            sim_steps=int(kwargs.get("sim_steps", ds.sim_steps if ds else 28)),
            pytorch_python=py_exe,
        )
    elif mode == "simulate":
        res = digital_salon_simulate(
            sim_steps=int(kwargs.get("sim_steps", ds.sim_steps if ds else 28)),
            overrides=kwargs.get("overrides"),
            scene=scene,
            hair_name=hair_name,
            multiview_dir=mv_dir,
            components=comps,
            pytorch_python=py_exe,
        )
    else:
        res = digital_salon_auto_refine(
            multiview_dir=mv_dir,
            max_turns=int(kwargs.get("max_turns", ds.auto_refine_turns if ds else 7)),
            reset_from_bun=bool(kwargs.get("reset_from_bun", ds.reset_from_bun_on_auto if ds else True)),
            scene=scene,
            hair_name=hair_name,
            components=comps,
            pytorch_python=py_exe,
        )

    return {
        "ok": bool(res.get("ok")),
        "status": "COMPLETED" if res.get("ok") else "FAILED",
        "stage_id": "stage4c_digital_salon_physics",
        "mode": mode,
        "result": res,
    }


def run_stage(stage_id: str, **kwargs: Any) -> dict[str, Any]:
    """Execute any pipeline stage (implemented or future stub) with structured error handling."""
    scene = getattr(bpy.context, "scene", None)
    spec = STAGE_MAP.get(stage_id)
    if spec is None:
        return {"ok": False, "status": "UNKNOWN_STAGE", "stage_id": stage_id}

    if spec.status == "FUTURE_STUB":
        res = execute_stub_node(stage_id, kwargs)
        _record_summary(scene, res)
        return res

    if scene is None:
        return {"ok": False, "status": "NO_SCENE", "stage_id": stage_id}

    try:
        if stage_id == "stage1_character_assembly":
            res = _run_stage1_assembly(scene, kwargs)
        elif stage_id == "stage2_facial_micro_tuning":
            res = _run_stage2_micro_tuning(scene, kwargs)
        elif stage_id == "stage4_im2haircut_groom":
            res = _run_stage4_im2haircut(scene, kwargs)
        elif stage_id == "stage4b_hybrid_groom_modifier":
            res = _run_stage4b_hybrid_groom(scene, kwargs)
        elif stage_id == "stage4c_digital_salon_physics":
            res = _run_stage4c_digital_salon(scene, kwargs)
        else:
            res = {"ok": False, "status": "UNHANDLED_STAGE", "stage_id": stage_id}

        if res.get("ok") and getattr(scene.dahlia_pipeline, "auto_verify_after_stage", True):
            res["verification"] = verify_scene_state(res.get("character_name"))
    except Exception as exc:
        res = {
            "ok": False,
            "status": "EXCEPTION",
            "stage_id": stage_id,
            "error": str(exc),
            "traceback": traceback.format_exc()[-1200:],
            "recovery_hint": "Run `auto_heal_scene()` and inspect scene rig/modifier state.",
        }

    _record_summary(scene, res)
    return res


def run_pipeline(
    stages: list[str] | None = None,
    include_future_stubs: bool = False,
    stop_on_error: bool = True,
    **kwargs: Any,
) -> dict[str, Any]:
    """Execute an ordered sequence of Dahlia pipeline stages in a single MCP call."""
    if stages is None:
        target_stages = [
            s.stage_id
            for s in sorted(STAGE_MAP.values(), key=lambda x: x.order)
            if include_future_stubs or s.status == "IMPLEMENTED"
        ]
    else:
        target_stages = list(stages)

    results: list[dict[str, Any]] = []
    overall_ok = True
    for sid in target_stages:
        stage_res = run_stage(sid, **kwargs)
        results.append(stage_res)
        if not stage_res.get("ok"):
            overall_ok = False
            if stop_on_error:
                break

    summary = {
        "ok": overall_ok,
        "repo_root": str(resolve_repo_root()),
        "executed_stages": [r.get("stage_id") for r in results],
        "results": results,
    }
    _record_summary(getattr(bpy.context, "scene", None), summary)
    return summary


def get_mcp_namespace() -> dict[str, Any]:
    """Expose a clean dict of MCP helper callables for `bpy.app.driver_namespace['dahlia_mcp']`."""
    from ..modules.digital_salon.salon_bridge import (
        digital_salon_auto_refine,
        digital_salon_chat,
        digital_salon_reset_bun,
        digital_salon_simulate,
        digital_salon_status,
    )
    from ..modules.im2haircut_metahuman.hair_component_manager import (
        analyze_scene_hair_components,
        capture_multi_axis_component_views,
        execute_hybrid_hair_edit,
        prepare_multiview_reference_guides,
        revert_hair_to_baseline,
        set_component_highlight_mode,
        verify_hair_integrity,
    )

    return {
        "status": dahlia_status,
        "verify": verify_scene_state,
        "heal": auto_heal_scene,
        "run_stage": run_stage,
        "run_pipeline": run_pipeline,
        "list_stages": list_stages,
        # Stage 4B: Antigravity Agent Multi-View Hair & Frizz Refinement MCP Tools
        "analyze_hair_components": analyze_scene_hair_components,
        "capture_hair_views": capture_multi_axis_component_views,
        "prepare_multiview_guides": prepare_multiview_reference_guides,
        "toggle_hair_highlights": set_component_highlight_mode,
        "apply_hair_prompt": execute_hybrid_hair_edit,
        "refine_hair_component": execute_hybrid_hair_edit,
        "verify_hair_integrity": verify_hair_integrity,
        "revert_hair_baseline": revert_hair_to_baseline,
        # Stage 4C: Digital Salon Physics-Based Hair Simulation & Agentic Copilot MCP Tools
        "digital_salon_chat": digital_salon_chat,
        "digital_salon_simulate": digital_salon_simulate,
        "digital_salon_auto_refine": digital_salon_auto_refine,
        "digital_salon_reset_bun": digital_salon_reset_bun,
        "digital_salon_status": digital_salon_status,
    }
