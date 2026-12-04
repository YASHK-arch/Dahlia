"""Non-breaking bland stub nodes for future planned Dahlia pipeline stages."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from .registry import STAGE_MAP

StubHook = Callable[[dict[str, Any]], dict[str, Any]]
_REGISTERED_HOOKS: dict[str, StubHook] = {}


def register_future_node_hook(stage_id: str, handler: StubHook) -> None:
    """Allow future extensions or scripts to attach an implementation to a bland stub node."""
    if stage_id not in STAGE_MAP:
        raise KeyError(f"Unknown pipeline stage_id: {stage_id}")
    _REGISTERED_HOOKS[stage_id] = handler


def unregister_future_node_hook(stage_id: str) -> None:
    _REGISTERED_HOOKS.pop(stage_id, None)


_PLANNED_IO_CONTRACTS: dict[str, dict[str, Any]] = {
    "stage0_rl_autosolve": {
        "planned_inputs": ["multi_view_head_images", "base_head_mesh", "human_feedback_signal"],
        "planned_outputs": ["solved_head.dna", "rl_policy_weights.pt"],
        "reference_doc": "docs/dahlia_report.txt (Stage 0 / Deep RL Auto-Solve)",
    },
    "stage3a_concept_classifier": {
        "planned_inputs": ["dress_concept_image"],
        "planned_outputs": ["garment_crops[]", "hard_surface_crops[]", "component_manifest.json"],
        "reference_doc": "docs/dahlia_report.txt (Stage 3 Multi-Engine Classifier)",
    },
    "stage3b_fashioncraft_garment": {
        "planned_inputs": ["garment_crops[]", "body_mesh_obj"],
        "planned_outputs": ["draped_garment.obj", "cloth_sim_cache"],
        "reference_doc": "https://github.com/opopina/fashioncraft.git",
    },
    "stage3c_hunyuan_hardsurface": {
        "planned_inputs": ["hard_surface_crops[]"],
        "planned_outputs": ["refined_props/*.glb", "micro_sculpt_maps/"],
        "reference_doc": "external_engines/Hunyuan3D-2",
    },
    "stage3d_asset_library_search": {
        "planned_inputs": ["component_query", "license_filter='free'"],
        "planned_outputs": ["candidate_gallery[]", "selected_asset_paths[]"],
        "reference_doc": "Sketchfab API + https://z-emotion.com/asset-library",
    },
    "stage3e_predrape_preview_gate": {
        "planned_inputs": ["unclothed_render.png", "selected_garment_assets[]"],
        "planned_outputs": ["tryon_preview.png", "human_approved: bool"],
        "reference_doc": "docs/dahlia_report.txt (Pre-Drape Image Approval Gate)",
    },
    "stage4b_hybrid_groom_modifier": {
        "planned_inputs": ["base_metahuman_groom", "target_hair_reference.jpg", "edit_region_mask"],
        "planned_outputs": ["hybrid_groom_bundle/"],
        "reference_doc": "docs/dahlia_report.txt (Hybrid MetaHuman + Im2Haircut Pipeline)",
    },
    "stage5_expression_verifier": {
        "planned_inputs": ["expression_preset_or_prompt", "active_camera_render"],
        "planned_outputs": ["wink_fold_maps", "mcp_visual_qa_report.json"],
        "reference_doc": "docs/dahlia_report.txt (Expression Micro-Details & MCP Loop)",
    },
}


def execute_stub_node(stage_id: str, context_payload: dict[str, Any] | None = None) -> dict[str, Any]:
    """Safely execute a future stub node (or invoke a registered hook if later implemented)."""
    spec = STAGE_MAP.get(stage_id)
    if spec is None:
        return {
            "ok": False,
            "status": "UNKNOWN_STAGE",
            "stage_id": stage_id,
            "message": f"Unknown stage '{stage_id}'.",
        }

    payload = dict(context_payload or {})
    if stage_id in _REGISTERED_HOOKS:
        return _REGISTERED_HOOKS[stage_id](payload)

    contract = _PLANNED_IO_CONTRACTS.get(stage_id, {})
    return {
        "ok": True,
        "safe_noop": True,
        "status": "NOT_IMPLEMENTED_STUB",
        "stage_id": stage_id,
        "title": spec.title,
        "engine": spec.engine,
        "human_gate": spec.human_gate,
        "message": (
            f"'{spec.title}' is a planned bland stub node ({spec.engine}). "
            "No scene mutations performed; pipeline continues cleanly."
        ),
        "planned_inputs": contract.get("planned_inputs", []),
        "planned_outputs": contract.get("planned_outputs", []),
        "reference_doc": contract.get("reference_doc", ""),
        "received_keys": sorted(payload.keys()),
    }
