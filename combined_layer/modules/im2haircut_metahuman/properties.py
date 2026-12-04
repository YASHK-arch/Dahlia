"""Scene properties and live viewport update callbacks for Im2Haircut -> MetaHuman."""

from __future__ import annotations

import bpy
from bpy.props import BoolProperty, FloatProperty, FloatVectorProperty, StringProperty
from bpy.types import PropertyGroup

from .groom_attacher import (
    toggle_original_scalp_hair,
    update_groom_modifier_inputs,
    update_hair_shader_params,
)


def _on_groom_param_update(self: "I2HSceneProperties", context: bpy.types.Context) -> None:
    update_groom_modifier_inputs(
        character_name=self.character_name or None,
        radius_scale=self.radius_scale,
        enable_simulation=self.enable_simulation,
        show_guides=self.show_guides,
        surface_deform=self.surface_deform,
        bendiness=self.bendiness,
        damping=self.damping,
    )


def _on_shader_update(self: "I2HSceneProperties", context: bpy.types.Context) -> None:
    update_hair_shader_params(
        character_name=self.character_name or None,
        melanin=self.melanin,
        redness=self.melanin_redness,
        roughness=self.hair_roughness,
        coat=self.hair_coat,
        tint=tuple(self.hair_tint),
    )


def _on_replace_orig_update(self: "I2HSceneProperties", context: bpy.types.Context) -> None:
    toggle_original_scalp_hair(
        character_name=self.character_name or None,
        hide_original=self.hide_original_hair,
    )


class I2HSceneProperties(PropertyGroup):
    character_name: StringProperty(
        name="Character Prefix",
        description="Active MetaHuman prefix (blank = auto-detect `<char>_head_lod0_mesh` in workspace)",
        default="",
    )
    reference_image_path: StringProperty(
        name="Reference Hair Image",
        description="Single-view portrait image of the target hairstyle",
        subtype="FILE_PATH",
        default="",
    )
    groom_bundle_dir: StringProperty(
        name="Groom Bundle Folder",
        description="Directory containing GroomBundleManifest.json and strands.npz",
        subtype="DIR_PATH",
        default="",
    )
    pytorch_python_exe: StringProperty(
        name="PyTorch Python",
        description="CUDA-enabled Python interpreter for Im2Haircut neural strand reconstruction (blank = auto-detect)",
        subtype="FILE_PATH",
        default="",
    )
    hide_original_hair: BoolProperty(
        name="Replace Existing Scalp Hair",
        description="Hide the MetaHuman's original scalp hair object when attaching the reconstructed groom (keeps eyebrows & lashes)",
        default=True,
        update=_on_replace_orig_update,
    )
    surface_deform: BoolProperty(
        name="Deform Curves on Surface",
        description="Bind strand roots onto the active MetaHuman head DiffuseUV surface for expression & rig follow",
        default=True,
        update=_on_groom_param_update,
    )
    enable_simulation: BoolProperty(
        name="XPBD Ponytail Dynamics",
        description="Enable Blender 5.2 XPBD Hair Dynamics on dynamic ponytail strands (`groom_group_id == 1`)",
        default=True,
        update=_on_groom_param_update,
    )
    show_guides: BoolProperty(
        name="Show Guide Strands Only Debug",
        description="Render groom_guide == 1 control strands as well as dense strands",
        default=False,
        update=_on_groom_param_update,
    )
    radius_scale: FloatProperty(
        name="Strand Thickness Scale",
        description="Global multiplier on physical 52um->20um root-to-tip MetaHuman strand radius",
        default=1.0,
        min=0.25,
        max=3.0,
        update=_on_groom_param_update,
    )
    bendiness: FloatProperty(
        name="Tail Bendiness",
        description="XPBD Hair Dynamics bending compliance for cascading ponytail lock motion",
        default=0.14,
        min=0.01,
        max=0.60,
        update=_on_groom_param_update,
    )
    damping: FloatProperty(
        name="Air Damping",
        description="XPBD linear drag damping",
        default=2.4,
        min=0.1,
        max=15.0,
        update=_on_groom_param_update,
    )
    melanin: FloatProperty(
        name="Hair Melanin",
        description="Principled Hair BSDF melanin concentration (`0` = blonde, `0.6` = rich brunette, `1.0` = jet black)",
        default=0.60,
        min=0.02,
        max=1.0,
        update=_on_shader_update,
    )
    melanin_redness: FloatProperty(
        name="Pheomelanin Warmth",
        description="Warm golden/chestnut redness component in Principled Hair BSDF",
        default=0.18,
        min=0.0,
        max=1.0,
        update=_on_shader_update,
    )
    hair_roughness: FloatProperty(
        name="Cuticle Roughness",
        description="Longitudinal hair cuticle roughness",
        default=0.26,
        min=0.06,
        max=0.75,
        update=_on_shader_update,
    )
    hair_coat: FloatProperty(
        name="Silk Specular Coat",
        description="Smooth outer lipid cuticle coat weight for silky studio highlights",
        default=0.34,
        min=0.0,
        max=1.0,
        update=_on_shader_update,
    )
    hair_tint: FloatVectorProperty(
        name="Highlight Tint",
        subtype="COLOR",
        size=3,
        min=0.0,
        max=1.0,
        default=(1.0, 0.94, 0.88),
        update=_on_shader_update,
    )
