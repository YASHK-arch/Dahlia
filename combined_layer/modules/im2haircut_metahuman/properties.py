"""Scene properties and live viewport update callbacks for Im2Haircut -> MetaHuman & Hybrid Hair Editor (Stage 4B)."""

from __future__ import annotations

import bpy
from bpy.props import (
    BoolProperty,
    CollectionProperty,
    EnumProperty,
    FloatProperty,
    FloatVectorProperty,
    IntProperty,
    StringProperty,
)
from bpy.types import PropertyGroup

from .groom_attacher import (
    toggle_original_scalp_hair,
    update_groom_modifier_inputs,
    update_hair_shader_params,
)
from .hair_component_manager import set_component_highlight_mode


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


def _on_highlight_update(self: "I2HSceneProperties", context: bpy.types.Context) -> None:
    try:
        set_component_highlight_mode(
            enable=bool(self.highlight_components),
            scene=context.scene,
            hair_name=self.target_hair_object or None,
        )
    except Exception:
        pass


class I2HHairComponentItem(PropertyGroup):
    """Single ML-detected hair component in the active MetaHuman groom."""

    component_id: IntProperty(name="ID", default=0)
    name: StringProperty(name="Component Name", default="")
    display_label: StringProperty(name="Label", default="")
    strand_count: IntProperty(name="Strands", default=0)
    guide_count: IntProperty(name="Guides", default=0)
    mean_length_cm: FloatProperty(name="Mean Length (cm)", default=0.0)
    tortuosity: FloatProperty(name="Tortuosity", default=1.0)
    color: FloatVectorProperty(
        name="Mark Color",
        subtype="COLOR",
        size=3,
        min=0.0,
        max=1.0,
        default=(0.9, 0.3, 0.2),
    )
    selected: BoolProperty(
        name="Select for Edit",
        description="Include this uniquely named hair component in the prompt edit operation",
        default=False,
    )


class I2HSceneProperties(PropertyGroup):
    character_name: StringProperty(
        name="Character Prefix",
        description="Active MetaHuman prefix (blank = auto-detect `<char>_head_lod0_mesh` in workspace)",
        default="",
    )
    target_hair_object: StringProperty(
        name="Target Hair Object",
        description="Specific MetaHuman hair object in current scene (blank = auto-detect active scene scalp hair)",
        default="",
    )
    reference_image_path: StringProperty(
        name="Front Reference Image",
        description="Front-view portrait image of the target hairstyle (e.g. docs/images/dahlia_ponytail.png)",
        subtype="FILE_PATH",
        default="",
    )
    multiview_refs_dir: StringProperty(
        name="4-View References Folder",
        description="Directory containing calibrated front/back/left/right reference images & multiview_cameras.json (blank = auto-detect)",
        subtype="DIR_PATH",
        default="",
    )
    auto_research_hairstyle: BoolProperty(
        name="Auto-Research Hairstyle & Frizz",
        description="Research the demanded hairstyle archetype + measure true MetaHuman micro-frizz to calibrate crisp realistic frizz and clumping automatically",
        default=True,
    )
    optimize_for_render_budget: BoolProperty(
        name="Optimize Render Budget (MetaHuman)",
        description="Match generated strand count and control points/curve (14-18 pts) to the original MetaHuman groom so Cycles render time stays fast",
        default=True,
    )
    inherit_reference_frizz: BoolProperty(
        name="Inherit Reference Hair Frizz",
        description="Modulate researched frizz profile with the 4-view reference images and original MetaHuman groom",
        default=True,
    )
    frizz_level: FloatProperty(
        name="Hair Frizz Level",
        description="Calibrated MetaHuman frizz intensity (0.0 = smooth, 0.30 = 1.0x researched natural MetaHuman realism, 0.70 = high frizz)",
        default=0.30,
        min=0.0,
        max=1.00,
    )
    flyaway_ratio: FloatProperty(
        name="Flyaway Strand Ratio",
        description="Fraction of outer strands converted into crisp individual rim-lit stray hairs (MetaHuman standard ~3.5%)",
        default=0.036,
        min=0.0,
        max=0.14,
    )
    frizz_frequency: FloatProperty(
        name="Frizz Wave Freq",
        description="Smooth organic frizz wave cycles along strand length (3-5 avoids noisy zig-zag blur)",
        default=3.8,
        min=2.0,
        max=8.0,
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

    # --- Stage 4B: Hybrid MetaHuman Hair Editor (Component Analyzer + Prompt System) ---
    hair_components: CollectionProperty(type=I2HHairComponentItem)
    active_component_index: IntProperty(name="Active Component Index", default=0)
    highlight_components: BoolProperty(
        name="Visual Component Highlights",
        description="Visually mark detected hair components with unique vivid colors (non-destructive)",
        default=False,
        update=_on_highlight_update,
    )
    edit_operation: EnumProperty(
        name="Operation",
        description="Action to apply over the selected hair component(s)",
        items=[
            ("regenerate", "Remove & Regenerate (Im2Haircut)", "Remove selected component(s) and regenerate in a new style inheriting MetaHuman materials, rig & XPBD physics"),
            ("modify", "Modify Selected Component", "Parametrically reshape selected component(s) while keeping scalp roots anchored"),
            ("remove", "Remove Selected Component", "Cleanly delete selected component(s) while keeping all other MetaHuman hair untouched"),
        ],
        default="regenerate",
    )
    edit_prompt: StringProperty(
        name="Hair Edit Prompt",
        description="Describe the desired modification or new hairstyle for the selected component(s)",
        default="Replace top_bun with high swept side-draping ponytail matching reference image",
    )
    inherit_original_material: BoolProperty(
        name="Inherit MetaHuman Material",
        description="Preserve the exact original MetaHuman hair material (Principled Hair BSDF + EEVEE) on generated hair",
        default=True,
    )
    auto_detect_side: BoolProperty(
        name="Auto-Detect Side Sweep from Reference",
        description="Automatically infer ponytail lateral drape direction from the reference image delta silhouette",
        default=True,
    )
    side_sweep_x: FloatProperty(
        name="Side Sweep X (m)",
        description="Manual lateral drape offset (-X = viewer left / character right, +X = viewer right / character left)",
        default=-0.10,
        min=-0.22,
        max=0.22,
    )
    ponytail_height_bias: FloatProperty(
        name="Height / Crown Lift",
        description="Vertical gather bias (-1 = low nape, +1 = high crown)",
        default=0.55,
        min=-1.0,
        max=1.0,
    )
    tail_length_scale: FloatProperty(
        name="Length Scale",
        description="Length multiplier for regenerated or modified hair component",
        default=1.0,
        min=0.45,
        max=1.80,
    )
    tail_fullness_scale: FloatProperty(
        name="Fullness / Volume",
        description="Cross-sectional fullness multiplier for regenerated or modified hair component",
        default=1.05,
        min=0.45,
        max=1.80,
    )
    tail_wave_amp: FloatProperty(
        name="Wave / Curl Amplitude",
        description="Organic lock wave amplitude in meters",
        default=0.015,
        min=0.0,
        max=0.045,
    )
    tail_wispiness: FloatProperty(
        name="Feathered Wispiness",
        description="Tip feathering and silhouette stray wisp amount",
        default=0.28,
        min=0.0,
        max=0.80,
    )
    wrap_tie_collar: BoolProperty(
        name="Hair-Wrapped Tie Collar",
        description="Generate a neat hair-wrapped elastic collar around the ponytail gather base",
        default=True,
    )
    hybrid_strand_count: IntProperty(
        name="Generated Strands",
        description="Render strand count for regenerated component (12,500 matches MetaHuman top_bun density & Cycles render speed)",
        default=12500,
        min=2000,
        max=30000,
    )
    hybrid_pts_per_strand: IntProperty(
        name="Points / Strand",
        description="Control points per generated curve (14-18 optimal for Cycles BVH speed & smooth MetaHuman shading)",
        default=16,
        min=8,
        max=32,
    )
    last_atlas_path: StringProperty(
        name="Last Multi-Axis Atlas",
        default="",
        subtype="FILE_PATH",
    )
    last_integrity_summary: StringProperty(
        name="Last Integrity Report",
        default="",
    )

    # --- Stage 4A: Full-Scalp Im2Haircut Properties ---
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
