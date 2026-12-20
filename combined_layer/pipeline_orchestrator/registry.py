"""Declarative stage registry for the Dahlia reconstruction pipeline (implemented + future stubs)."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class StageSpec:
    stage_id: str
    order: int
    title: str
    status: str  # "IMPLEMENTED" | "FUTURE_STUB"
    engine: str
    description: str
    depends_on: tuple[str, ...] = ()
    human_gate: bool = False

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


PIPELINE_STAGES: tuple[StageSpec, ...] = (
    StageSpec(
        stage_id="stage0_rl_autosolve",
        order=0,
        title="Stage 0: Auto-Solve + Deep RL Likeness",
        status="FUTURE_STUB",
        engine="UE MetaHuman + Human-Feedback RL (Planned)",
        description=(
            "Auto-solve generated base head to MetaHuman topology and iteratively tune weights "
            "via human positive/negative RL feedback."
        ),
        depends_on=(),
        human_gate=True,
    ),
    StageSpec(
        stage_id="stage1_character_assembly",
        order=10,
        title="Stage 1: Character Assembly (DNA + PBR + HDRI)",
        status="IMPLEMENTED",
        engine="character_dna + character_assembly",
        description=(
            "Import CharacterAssemblyManifest.json over Character DNA with OpenRigLogic drivers, "
            "Alembic grooms, XPBD dynamics, outfit skin culling, PBR shaders, and Poly Haven HDRIs."
        ),
        depends_on=(),
        human_gate=False,
    ),
    StageSpec(
        stage_id="stage2_facial_micro_tuning",
        order=20,
        title="Stage 2: Facial Micro-Tuning (CUDA + 4K PBR)",
        status="IMPLEMENTED",
        engine="facial_micro_tuning + fmt_core",
        description=(
            "Multi-view differentiable inverse rendering, resting FaceBoard mood transfer, "
            "rest-space GeometryNodes delta-V, Multires pore/lip sculpt, and 4K biophysical PBR."
        ),
        depends_on=("stage1_character_assembly",),
        human_gate=True,
    ),
    StageSpec(
        stage_id="stage3a_concept_classifier",
        order=30,
        title="Stage 3A: Concept Classifier & Splitter",
        status="IMPLEMENTED",
        engine="fashioncraft_atelier + concept_extractor",
        description=(
            "Split reference outfit concepts into deformable garments, hard-surface props, "
            "programmatic cloth strips, and headwear refinements with extracted crops."
        ),
        depends_on=("stage1_character_assembly",),
        human_gate=False,
    ),
    StageSpec(
        stage_id="stage3b_fashioncraft_garment",
        order=32,
        title="Stage 3B: FashionCraft Garment & Cloth Sim",
        status="IMPLEMENTED",
        engine="FashionCraft v0.2.7 Headless MCP + 2D Pattern Unwrapper",
        description=(
            "Unwrap cloth assets into 2D sewing patterns, sew garments in FashionCraft, "
            "and drape with VBD/OGC cloth physics directly onto the MetaHuman body."
        ),
        depends_on=("stage3a_concept_classifier",),
        human_gate=False,
    ),
    StageSpec(
        stage_id="stage3c_hunyuan_hardsurface",
        order=34,
        title="Stage 3C: Hunyuan3D Hard-Surface + Refiner",
        status="IMPLEMENTED",
        engine="Hunyuan3D-2 Local CUDA + Cycles PBR Refiner",
        description=(
            "Generate rigid accessories/props locally with Hunyuan3D-2 and refine PBR "
            "materials, scale, and rig attachment on the character."
        ),
        depends_on=("stage3a_concept_classifier",),
        human_gate=False,
    ),
    StageSpec(
        stage_id="stage3d_asset_library_search",
        order=36,
        title="Stage 3D: Sketchfab & Z-Emotion Asset Search",
        status="FUTURE_STUB",
        engine="Sketchfab + Z-Emotion Catalog (Planned)",
        description=(
            "Search free downloadable 3D garments/props online and present visual candidates "
            "for human selection before regeneration."
        ),
        depends_on=("stage3a_concept_classifier",),
        human_gate=True,
    ),
    StageSpec(
        stage_id="stage3e_predrape_preview_gate",
        order=38,
        title="Stage 3E: Pre-Drape Visual Approval Gate",
        status="FUTURE_STUB",
        engine="Image-Gen Try-On Preview + MCP Attach (Planned)",
        description=(
            "Render a 2D preview of selected garments/props over the unclothed character for "
            "human approval before MCP attachment and cloth simulation."
        ),
        depends_on=("stage3b_fashioncraft_garment", "stage3c_hunyuan_hardsurface", "stage3d_asset_library_search"),
        human_gate=True,
    ),
    StageSpec(
        stage_id="stage4_im2haircut_groom",
        order=40,
        title="Stage 4: Im2Haircut MetaHuman Groom",
        status="IMPLEMENTED",
        engine="im2haircut_metahuman + i2h_metahuman",
        description=(
            "Reconstruct 3D hair strands from single-view portrait via CUDA Gabor + differentiable "
            "rasterization and attach native DiffuseUV CURVES with XPBD dynamics."
        ),
        depends_on=("stage1_character_assembly",),
        human_gate=True,
    ),
    StageSpec(
        stage_id="stage4b_hybrid_groom_modifier",
        order=45,
        title="Stage 4B: Hybrid Base Groom + Im2Haircut",
        status="IMPLEMENTED",
        engine="ML Component Analyzer + Selective Hybrid Im2Haircut + MCP Refiner",
        description=(
            "Start from the imported MetaHuman scalp groom, ML-segment and visually label unique "
            "hair components across multi-axis previews, and selectively remove/modify/regenerate "
            "components (e.g., top_bun -> ponytail) while inheriting materials, rigs, and XPBD physics."
        ),
        depends_on=("stage1_character_assembly",),
        human_gate=True,
    ),
    StageSpec(
        stage_id="stage4c_digital_salon_physics",
        order=46,
        title="Stage 4C: Digital Salon Physics & Agentic Copilot",
        status="IMPLEMENTED",
        engine="Digital Salon CUDA (Implicit Elastic + Volumetric SDF + FLIP/PIC + Tony Sensei Copilot)",
        description=(
            "Physics-based hair simulation and conversational fine-control grooming ported from Digital Salon: "
            "uncoils MetaHuman components (e.g., top_bun) through physical elastic ties, implicit bend/torsion "
            "springs, 3D head/shoulder SDF friction, FLIP/PIC volume, and automated multi-view agent conversations."
        ),
        depends_on=("stage1_character_assembly",),
        human_gate=True,
    ),
    StageSpec(
        stage_id="stage5_expression_verifier",
        order=50,
        title="Stage 5: Expression Micro-Detail & MCP Verify",
        status="FUTURE_STUB",
        engine="OpenRigLogic + MCP Look-Dev Verifier (Planned)",
        description=(
            "Apply micro-expression skin folds (e.g., wink tension, wrinkle maps) and run an "
            "automated MCP visual render verification + human feedback loop."
        ),
        depends_on=("stage2_facial_micro_tuning", "stage4_im2haircut_groom"),
        human_gate=True,
    ),
)

STAGE_MAP: dict[str, StageSpec] = {s.stage_id: s for s in PIPELINE_STAGES}


def list_stages(include_stubs: bool = True) -> list[dict[str, object]]:
    stages = PIPELINE_STAGES if include_stubs else [s for s in PIPELINE_STAGES if s.status == "IMPLEMENTED"]
    return [s.to_dict() for s in stages]
