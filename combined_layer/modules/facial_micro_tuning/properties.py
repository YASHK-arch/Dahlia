"""Scene PropertyGroup for live interactive Facial Micro-Tuning controls in Blender 5.2+."""

from __future__ import annotations

from pathlib import Path
import bpy
from bpy.props import BoolProperty, FloatProperty, StringProperty
from bpy.types import PropertyGroup

from .apply_tuning import (
    apply_mood_controls,
    set_bald_reference_mode,
    update_micro_sculpt_strength,
)


def _on_sculpt_strength_update(self: "FMTSceneProperties", context: bpy.types.Context) -> None:
    update_micro_sculpt_strength(self.character_name, self.sculpt_strength)


def _on_mood_strength_update(self: "FMTSceneProperties", context: bpy.types.Context) -> None:
    bundle = Path(bpy.path.abspath(self.tuning_bundle_dir))
    manifest_p = bundle / "TuningBundleManifest.json"
    if manifest_p.is_file():
        import json
        data = json.loads(manifest_p.read_text(encoding="utf-8"))
        pose_dict = data.get("solved_summary", {}).get("face_gui_pose_bones", {})
        apply_mood_controls(self.character_name, pose_dict, mood_strength=self.mood_strength)


def _on_shader_param_update(self: "FMTSceneProperties", context: bpy.types.Context) -> None:
    head_mat = bpy.data.materials.get(f"{self.character_name}_head_shader")
    if head_mat and head_mat.node_tree:
        nt = head_mat.node_tree
        det_mix = nt.nodes.get("CA_DetailNormalMix")
        if det_mix and "Factor" in det_mix.inputs:
            det_mix.inputs["Factor"].default_value = float(self.detail_pore_strength)
        bsdf = nt.nodes.get("CA_SkinPrincipled")
        if bsdf and "Subsurface Scale" in bsdf.inputs:
            bsdf.inputs["Subsurface Scale"].default_value = float(self.sss_scale)


def _on_bald_mode_update(self: "FMTSceneProperties", context: bpy.types.Context) -> None:
    set_bald_reference_mode(self.character_name, self.bald_reference_mode)


class FMTSceneProperties(PropertyGroup):
    character_name: StringProperty(
        name="Character Name",
        description="Character DNA prefix (e.g. dahlia_char)",
        default="dahlia_char",
    )
    tuning_bundle_dir: StringProperty(
        name="Tuning Bundle",
        description="Folder containing TuningBundleManifest.json and 4K Maps/",
        subtype="DIR_PATH",
        default="",
    )
    reference_images_dir: StringProperty(
        name="Reference Views",
        description="Folder with multi-view reference portraits (0°, +90°, -90°, 180°)",
        subtype="DIR_PATH",
        default="",
    )
    pytorch_python_exe: StringProperty(
        name="PyTorch Python",
        description="CUDA-enabled Python interpreter used to run the multi-view neural refiner (blank = auto-detect)",
        subtype="FILE_PATH",
        default="",
    )
    sculpt_strength: FloatProperty(
        name="Micro-Sculpt Strength",
        description="Rest-space neutral ΔV blend factor (applied prior to OpenRigLogic Armature)",
        default=1.0,
        min=0.0,
        max=1.5,
        subtype="FACTOR",
        update=_on_sculpt_strength_update,
    )
    mood_strength: FloatProperty(
        name="Mood & Gaze Weight",
        description="Scale of solved resting FaceBoard expression & eyelid/pupil mood controls",
        default=1.0,
        min=0.0,
        max=1.5,
        subtype="FACTOR",
        update=_on_mood_strength_update,
    )
    detail_pore_strength: FloatProperty(
        name="Micro-Pore Crispness",
        description="Tiled micro-pore DetailNormal blend weight on head shader",
        default=0.34,
        min=0.0,
        max=1.0,
        subtype="FACTOR",
        update=_on_shader_param_update,
    )
    sss_scale: FloatProperty(
        name="Biophysical SSS Scale",
        description="Random Walk (Skin) subsurface scattering scale in meters",
        default=0.0082,
        min=0.001,
        max=0.025,
        step=0.05,
        precision=4,
        update=_on_shader_param_update,
    )
    match_studio_mood: BoolProperty(
        name="Match Reference Optics & Studio Lighting",
        description="Apply solved portrait focal length, pure-black backdrop, and key+rim studio lights",
        default=True,
    )
    bald_reference_mode: BoolProperty(
        name="Bald Reference View (Hide Scalp Hair)",
        description="Hide scalp hair updo while keeping eyebrows & eyelashes to inspect 1:1 cranial & facial likeness",
        default=False,
        update=_on_bald_mode_update,
    )
    enable_physical_multires: BoolProperty(
        name="Physical Multires Lip & Pore Sculpt (1.54M Verts)",
        description="Bake 16-bit 4K vertical lip sulci and micro-pores into a real Level-3 Multiresolution modifier for Sculpt Mode",
        default=True,
    )
    physical_relief_scale: FloatProperty(
        name="Physical Sculpt Depth",
        description="Multiplier on physical 3D lip-sulci & micro-pore displacement baked into Multires Level 3",
        default=1.0,
        min=0.0,
        max=3.0,
    )
