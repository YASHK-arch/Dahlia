"""Scene PropertyGroup for the unified Dahlia Pipeline orchestrator."""

from __future__ import annotations

import bpy
from bpy.props import BoolProperty, StringProperty
from bpy.types import PropertyGroup


class DahliaPipelineProperties(PropertyGroup):
    character_name: StringProperty(
        name="Character Prefix",
        description="Active MetaHuman prefix (blank = auto-detect in scene)",
        default="",
    )
    repo_root: StringProperty(
        name="Dahlia Repo Root",
        description="Path to consolidated Dahlia repository containing engines/ and pipeline/ (blank = auto-detect)",
        subtype="DIR_PATH",
        default="",
    )
    pytorch_python_exe: StringProperty(
        name="CUDA PyTorch Python",
        description="Path to CUDA-enabled Python interpreter (blank = auto-detect)",
        subtype="FILE_PATH",
        default="",
    )
    manifest_path: StringProperty(
        name="Assembly Manifest",
        description="Stage 1 CharacterAssemblyManifest.json path",
        subtype="FILE_PATH",
        default="",
    )
    face_reference_dir: StringProperty(
        name="Face Reference Dir",
        description="Stage 2 multi-view facial reference images folder",
        subtype="DIR_PATH",
        default="",
    )
    tuning_bundle_dir: StringProperty(
        name="Tuning Bundle Dir",
        description="Stage 2 TuningBundleManifest.json folder (blank = auto-detect in outputs/)",
        subtype="DIR_PATH",
        default="",
    )
    hair_reference_image: StringProperty(
        name="Hair Reference Image",
        description="Stage 4 single-view hairstyle reference image",
        subtype="FILE_PATH",
        default="",
    )
    groom_bundle_dir: StringProperty(
        name="Groom Bundle Dir",
        description="Stage 4 GroomBundleManifest.json folder (blank = auto-detect in outputs/)",
        subtype="DIR_PATH",
        default="",
    )
    dress_concept_image: StringProperty(
        name="Dress Concept (Future)",
        description="Stage 3 future stub input: multi-component garment & prop concept image",
        subtype="FILE_PATH",
        default="",
    )
    auto_verify_after_stage: BoolProperty(
        name="Auto-Verify Scene After Stage",
        description="Run structural & modifier-order verification automatically after each stage",
        default=True,
    )
    human_feedback_gate: BoolProperty(
        name="Pause at Human Approval Gates",
        description="Pause automated pipeline runs at visual review gates (e.g., Stage 2 / Stage 4)",
        default=True,
    )
    show_future_stubs: BoolProperty(
        name="Show Planned Future Nodes",
        description="Display non-breaking stub nodes planned in dahlia_report.txt",
        default=True,
    )
    last_run_summary: StringProperty(
        name="Last Run Summary",
        description="JSON summary of the most recent pipeline / MCP verification run",
        default="",
    )


CLASSES = (DahliaPipelineProperties,)


def register() -> None:
    for cls in CLASSES:
        if not getattr(cls, "is_registered", False):
            bpy.utils.register_class(cls)
    if not hasattr(bpy.types.Scene, "dahlia_pipeline"):
        bpy.types.Scene.dahlia_pipeline = bpy.props.PointerProperty(type=DahliaPipelineProperties)  # type: ignore[attr-defined]


def unregister() -> None:
    if hasattr(bpy.types.Scene, "dahlia_pipeline"):
        del bpy.types.Scene.dahlia_pipeline  # type: ignore[attr-defined]
    for cls in reversed(CLASSES):
        if hasattr(cls, "bl_rna"):
            bpy.utils.unregister_class(cls)
