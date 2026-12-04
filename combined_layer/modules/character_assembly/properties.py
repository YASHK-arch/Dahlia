"""Blender PropertyGroups stored on Scene (`scene.character_assembly`) and WindowManager."""

from __future__ import annotations

from typing import Any

import bpy

from .constants import ADDON_ID, CAMERA_ASPECT_ITEMS, CURATED_POLYHAVEN_HDRIS
from .lighting import build_three_point_studio_lights, search_polyhaven_hdris, update_world_parameters


_DYNAMIC_HDRI_ITEMS_CACHE: list[tuple[str, str, str]] = list(CURATED_POLYHAVEN_HDRIS)


def _update_world_live(self: Any, context: bpy.types.Context) -> None:
    if context.scene is None:
        return
    update_world_parameters(
        scene=context.scene,
        rotation_deg=self.hdri_rotation,
        strength=self.hdri_strength,
        dark_studio_backdrop=self.dark_studio_backdrop,
        backdrop_strength=self.backdrop_strength,
    )


def _update_studio_lights_live(self: Any, context: bpy.types.Context) -> None:
    if context.scene is None:
        return
    from .camera_render import compute_character_eye_focus_point

    char_name = self.active_character_name or ""
    center = compute_character_eye_focus_point(char_name)
    build_three_point_studio_lights(context.scene, center, enabled=self.use_studio_lights)


def _update_camera_framing_live(self: Any, context: bpy.types.Context) -> None:
    if context.scene is None or context.scene.camera is None:
        return
    from .camera_render import setup_cinematic_camera

    char_name = self.active_character_name or "metahuman"
    setup_cinematic_camera(
        scene=context.scene,
        character_name=char_name,
        preset_key=self.camera_preset,
        aspect_key=self.camera_aspect,
        only_if_missing=False,
    )


def _update_skin_shader_live(self: Any, context: bpy.types.Context) -> None:
    for mat in bpy.data.materials:
        if mat.node_tree is None or not mat.get("ca_shader_type"):
            continue
        stype = mat.get("ca_shader_type")
        if stype in {"head", "body"}:
            bsdf = mat.node_tree.nodes.get("CA_SkinPrincipled")
            if bsdf is not None and "Subsurface Scale" in bsdf.inputs:
                bsdf.inputs["Subsurface Scale"].default_value = self.skin_sss_scale
            det_mix = mat.node_tree.nodes.get("CA_DetailNormalMix")
            if det_mix is not None and "Factor" in det_mix.inputs:
                mult = 1.0 if stype == "head" else 0.55
                det_mix.inputs["Factor"].default_value = self.detail_normal_strength * mult
        elif stype == "eye_ball":
            hsv = mat.node_tree.nodes.get("CA_IrisExposure")
            if hsv is not None and "Value" in hsv.inputs:
                hsv.inputs["Value"].default_value = self.eye_iris_exposure
            vein = mat.node_tree.nodes.get("CA_EyeVeinBoost")
            if vein is not None and "Factor" in vein.inputs:
                vein.inputs["Factor"].default_value = self.eye_vein_strength


def _get_polyhaven_enum_items(self: Any, context: bpy.types.Context | None) -> list[tuple[str, str, str]]:
    global _DYNAMIC_HDRI_ITEMS_CACHE
    cat = getattr(self, "polyhaven_category", "CURATED")
    query = getattr(self, "polyhaven_search", "").strip()
    if cat == "CURATED" and not query:
        _DYNAMIC_HDRI_ITEMS_CACHE = list(CURATED_POLYHAVEN_HDRIS)
        return _DYNAMIC_HDRI_ITEMS_CACHE

    api_cat = "ALL" if cat == "CURATED" else cat
    items = search_polyhaven_hdris(category=api_cat, query=query, limit=45)
    if not items:
        items = list(CURATED_POLYHAVEN_HDRIS)
    _DYNAMIC_HDRI_ITEMS_CACHE = items
    return _DYNAMIC_HDRI_ITEMS_CACHE


SKIN_CULLING_ITEMS = [
    (
        "AUTO_BAKE_MIN",
        "Auto Bake + Min",
        "Cull skin beneath outfits while keeping a clean safety margin near sleeves, collars, and hems (Default)",
    ),
    (
        "AUTO_BAKED",
        "Auto Baked",
        "Cull skin strictly from clothing surface coverage",
    ),
    (
        "NONE",
        "None",
        "Keep all body skin unmasked",
    ),
]

COLLISION_SOURCE_ITEMS = [
    ("BODY_HEAD_OUTFIT", "Body, Head and Outfit", "Generate XPBD collision proxies from head, body, and clothing"),
    ("BODY_HEAD", "Body and Head", "Generate XPBD collision proxies from head and body"),
    ("HEAD_ONLY", "Head Only", "Generate XPBD collision proxy from head mesh only"),
    ("NONE", "None", "Disable proxy collision generation"),
]

CAMERA_PRESET_ITEMS = [
    ("PORTRAIT_85", "85mm Portrait Close-Up (f/2.0)", "Classic cinematic 85mm shallow-DOF facial portrait"),
    ("MACRO_135", "135mm Tight Macro (f/2.8)", "Compression-rich 135mm tight headshot for skin & eye detail"),
    ("BUST_50", "50mm Medium Bust (f/2.8)", "Natural 50mm head-and-shoulders framing"),
    ("FULL_35", "35mm Full Body (f/4.0)", "Full-length character & outfit showcase framing"),
]

RENDER_PRESET_ITEMS = [
    (
        "CYCLES_BALANCED",
        "Cycles Cinematic (Optimized)",
        "Cinematic AgX look with rounded hair ribbons, adaptive sampling, OIDN, and tuned bounces for fast renders",
    ),
    (
        "CYCLES_FAST",
        "Cycles Fast Look-Dev",
        "Rapid look-dev preview settings with aggressive adaptive sampling",
    ),
    (
        "CYCLES_ULTRA",
        "Cycles Ultra Production",
        "Maximum 3D curve geometry and high ray bounces for final hero stills",
    ),
    (
        "EEVEE_CINEMATIC",
        "EEVEE Realtime Raytraced",
        "Realtime EEVEE viewport/render configuration with raytracing",
    ),
]


class AssembledCharacterItem(bpy.types.PropertyGroup):
    name: bpy.props.StringProperty(name="Character Name", default="")
    manifest_path: bpy.props.StringProperty(
        name="Manifest File",
        default="",
        subtype="FILE_PATH",
    )
    skin_culling: bpy.props.EnumProperty(
        name="Skin Culling",
        items=SKIN_CULLING_ITEMS,
        default="AUTO_BAKE_MIN",
    )
    collision_source: bpy.props.EnumProperty(
        name="Collision Source",
        items=COLLISION_SOURCE_ITEMS,
        default="BODY_HEAD_OUTFIT",
    )


class CharacterAssemblySceneProperties(bpy.types.PropertyGroup):
    characters: bpy.props.CollectionProperty(type=AssembledCharacterItem)
    active_character_index: bpy.props.IntProperty(name="Active Character", default=0)

    # Look-dev Material Controls
    skin_sss_scale: bpy.props.FloatProperty(
        name="Skin SSS Scale",
        description="Physical subsurface scattering scale in meters for head and body skin",
        default=0.008,
        min=0.0,
        max=0.05,
        step=1,
        precision=4,
        update=_update_skin_shader_live,
    )
    detail_normal_strength: bpy.props.FloatProperty(
        name="Pore Detail Strength",
        description="Micro-skin pore normal map blend factor",
        default=0.28,
        min=0.0,
        max=1.0,
        subtype="FACTOR",
        update=_update_skin_shader_live,
    )
    eye_iris_exposure: bpy.props.FloatProperty(
        name="Iris Brightness",
        description="Multiplier on eyeball iris & sclera base color",
        default=1.12,
        min=0.2,
        max=3.0,
        update=_update_skin_shader_live,
    )
    eye_vein_strength: bpy.props.FloatProperty(
        name="Sclera Veins",
        description="Blend factor for sclera vascularity texture",
        default=0.20,
        min=0.0,
        max=1.0,
        subtype="FACTOR",
        update=_update_skin_shader_live,
    )

    # Poly Haven & Environment Lighting Controls
    polyhaven_category: bpy.props.EnumProperty(
        name="Category",
        items=[
            ("CURATED", "Curated Portrait Presets", "Hand-picked Poly Haven HDRIs for MetaHuman look-dev"),
            ("studio", "Studio (Poly Haven)", "All studio HDRIs on Poly Haven"),
            ("indoor", "Indoor (Poly Haven)", "All indoor HDRIs on Poly Haven"),
            ("outdoor", "Outdoor (Poly Haven)", "All outdoor HDRIs on Poly Haven"),
            ("sunset-sunrise", "Golden Hour / Sunset", "Sunrise and sunset HDRIs on Poly Haven"),
            ("night", "Night / Urban", "Night environments on Poly Haven"),
            ("ALL", "All 700+ Poly Haven HDRIs", "Search across the complete Poly Haven catalog"),
        ],
        default="CURATED",
    )
    polyhaven_search: bpy.props.StringProperty(
        name="Search HDRIs",
        description="Filter Poly Haven HDRIs by keyword (e.g. 'loft', 'alley', 'cinema')",
        default="",
    )
    polyhaven_asset: bpy.props.EnumProperty(
        name="Poly Haven HDRI",
        description="Select a CC0 HDRI environment from Poly Haven",
        items=_get_polyhaven_enum_items,
    )
    polyhaven_resolution: bpy.props.EnumProperty(
        name="Resolution",
        items=[
            ("1k", "1K (Fast)", "Lightweight 1K EXR (~1.6 MB) — instant download"),
            ("2k", "2K (Recommended)", "Crisp 2K EXR (~6 MB) — ideal for portrait reflections"),
            ("4k", "4K (High Detail)", "High-resolution 4K EXR (~22 MB) — sharp visible backgrounds"),
            ("8k", "8K (Ultra)", "Production 8K EXR dome"),
        ],
        default="2k",
    )
    custom_hdri_path: bpy.props.StringProperty(
        name="Custom HDRI",
        description="Path to a local .exr or .hdr environment texture",
        default="",
        subtype="FILE_PATH",
    )
    hdri_rotation: bpy.props.FloatProperty(
        name="HDRI Rotation",
        description="Rotate environment lighting around Z axis (degrees)",
        default=0.0,
        min=-360.0,
        max=360.0,
        step=100,
        precision=1,
        update=_update_world_live,
    )
    hdri_strength: bpy.props.FloatProperty(
        name="Environment Strength",
        description="World HDRI light intensity",
        default=1.0,
        min=0.0,
        max=10.0,
        update=_update_world_live,
    )
    dark_studio_backdrop: bpy.props.BoolProperty(
        name="Dark Studio Backdrop",
        description="Render a clean dark studio background to camera rays while keeping full HDRI illumination on the character",
        default=True,
        update=_update_world_live,
    )
    backdrop_strength: bpy.props.FloatProperty(
        name="Backdrop Brightness",
        description="Visible HDRI background brightness when Dark Studio Backdrop is off",
        default=0.15,
        min=0.0,
        max=5.0,
        update=_update_world_live,
    )
    use_studio_lights: bpy.props.BoolProperty(
        name="3-Point Rim/Key Lights",
        description="Add a subtle 3-point Area Light rig (Key, Fill, Hair Rim) around the active character",
        default=False,
        update=_update_studio_lights_live,
    )

    # Camera & Render Presets
    camera_aspect: bpy.props.EnumProperty(
        name="Aspect Ratio",
        description="Output frame aspect ratio and resolution; camera distance auto-adjusts so hair and shoulders never clip",
        items=list(CAMERA_ASPECT_ITEMS),
        default="PORTRAIT_WALKTHROUGH",
        update=_update_camera_framing_live,
    )
    camera_preset: bpy.props.EnumProperty(
        name="Framing Preset",
        items=CAMERA_PRESET_ITEMS,
        default="PORTRAIT_85",
        update=_update_camera_framing_live,
    )
    render_preset: bpy.props.EnumProperty(
        name="Render Preset",
        items=RENDER_PRESET_ITEMS,
        default="CYCLES_BALANCED",
    )

    @property
    def active_character(self) -> AssembledCharacterItem | None:
        if len(self.characters) == 0:
            return None
        idx = max(0, min(self.active_character_index, len(self.characters) - 1))
        return self.characters[idx]

    @property
    def active_character_name(self) -> str:
        item = self.active_character
        if item is not None and item.name:
            return item.name
        from .dna_bridge import get_active_rig_instance

        dna_inst = get_active_rig_instance()
        return dna_inst.name if dna_inst is not None else ""


CLASSES = (
    AssembledCharacterItem,
    CharacterAssemblySceneProperties,
)


def register() -> None:
    for cls in CLASSES:
        if not getattr(cls, "is_registered", False):
            bpy.utils.register_class(cls)
    if not hasattr(bpy.types.Scene, ADDON_ID):
        setattr(bpy.types.Scene, ADDON_ID, bpy.props.PointerProperty(type=CharacterAssemblySceneProperties))


def unregister() -> None:
    if hasattr(bpy.types.Scene, ADDON_ID):
        delattr(bpy.types.Scene, ADDON_ID)
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
