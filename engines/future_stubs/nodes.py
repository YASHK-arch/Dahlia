"""Planned future bland nodes mapped from docs/dahlia_report.txt."""

from __future__ import annotations

from .base_node import FutureStubNode


class Stage0RLAutoSolveNode(FutureStubNode):
    stage_id = "stage0_rl_autosolve"
    title = "MetaHuman Head Auto-Solve + Human-Feedback Deep RL Refiner"
    planned_engine = "Unreal MetaHuman Auto-Solve + Deep RL Policy Loop"
    planned_inputs = ("multi_view_head_images", "base_head_mesh", "human_feedback_reward")
    planned_outputs = ("solved_head_dna", "updated_rl_weights")


class Stage3ConceptClassifierNode(FutureStubNode):
    stage_id = "stage3a_concept_classifier"
    title = "Concept Reference Classifier (Garments vs. Hard-Surface Props)"
    planned_engine = "VLM Component Extractor & Classifier"
    planned_inputs = ("dress_concept_image",)
    planned_outputs = ("garment_crops", "hard_surface_crops", "component_manifest")


class Stage3FashionCraftNode(FutureStubNode):
    stage_id = "stage3b_fashioncraft_garment"
    title = "FashionCraft Local Garment Part Assembler & Cloth Physics"
    planned_engine = "https://github.com/opopina/fashioncraft.git"
    planned_inputs = ("garment_crops", "body_mesh")
    planned_outputs = ("assembled_garment_mesh", "draped_cloth_cache")


class Stage3HunyuanHardSurfaceNode(FutureStubNode):
    stage_id = "stage3c_hunyuan_hardsurface"
    title = "Hunyuan3D-2 Hard-Surface Prop Generator & Micro-Sculpt Refiner"
    planned_engine = "external_engines/Hunyuan3D-2 + Texture/Sculpt Refiner Agent"
    planned_inputs = ("hard_surface_crops",)
    planned_outputs = ("prop_meshes_glb", "refined_pbr_maps")


class Stage3AssetLibrariesNode(FutureStubNode):
    stage_id = "stage3d_asset_library_search"
    title = "Sketchfab & Z-Emotion Free Asset Search & Visual Picker"
    planned_engine = "Sketchfab API + https://z-emotion.com/asset-library"
    planned_inputs = ("component_query",)
    planned_outputs = ("visual_candidate_gallery", "selected_free_assets")


class Stage3PreDrapePreviewNode(FutureStubNode):
    stage_id = "stage3e_predrape_preview_gate"
    title = "Pre-Drape Image-Gen Try-On Preview & Human Approval Gate"
    planned_engine = "Image-Gen Overlay + MCP Physical Attachment Gate"
    planned_inputs = ("unclothed_character_render", "selected_garment_assets")
    planned_outputs = ("tryon_preview_image", "human_approved")


class Stage4HybridGroomNode(FutureStubNode):
    stage_id = "stage4b_hybrid_groom_modifier"
    title = "Hybrid MetaHuman Base Groom + Selective Im2Haircut Modifier"
    planned_engine = "Native MetaHuman Groom + Im2Haircut Delta Solver"
    planned_inputs = ("base_metahuman_groom", "target_hair_reference", "edit_region_mask")
    planned_outputs = ("modified_groom_bundle",)


class Stage5ExpressionVerifierNode(FutureStubNode):
    stage_id = "stage5_expression_verifier"
    title = "Expression Micro-Detail (Wink/Skin Stretch) & MCP Visual QA Loop"
    planned_engine = "OpenRigLogic + Blender MCP `look` Verification Loop"
    planned_inputs = ("expression_spec", "active_camera_render")
    planned_outputs = ("wink_fold_maps", "qa_verification_report")


ALL_FUTURE_NODES: dict[str, FutureStubNode] = {
    node.stage_id: node
    for node in (
        Stage0RLAutoSolveNode(),
        Stage3ConceptClassifierNode(),
        Stage3FashionCraftNode(),
        Stage3HunyuanHardSurfaceNode(),
        Stage3AssetLibrariesNode(),
        Stage3PreDrapePreviewNode(),
        Stage4HybridGroomNode(),
        Stage5ExpressionVerifierNode(),
    )
}
