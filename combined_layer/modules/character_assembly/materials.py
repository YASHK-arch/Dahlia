"""Full MetaHuman PBR Material & Shader Builder for Cycles and EEVEE.

Builds photorealistic shaders from `CharacterAssemblyManifest.json` exported textures:
- Head & Body Skin: Preserves Character DNA's `Head Texture Logic` (41 OpenRigLogic
  animated wrinkle/color masks) while upgrading to Random Walk (Skin) SSS driven by
  `Scatter`, `SRMF` (Specular, Roughness, Metallic/Cavity, Fuzz/Sheen), and tiled
  micro-pore `DetailNormal` with DirectX-to-OpenGL normal conversion.
- Eyes: Multi-layered `eye_ball` (Sclera + Veins + Iris + Limbus + Sclera/Iris Normals),
  refractive/glossy `eye_shell` cornea with shadow-ray bypass, and wet `eye_edge`
  lacrimal tearline meniscus.
- Teeth: Enamel vs Gum SSS + saliva clearcoat driven by `Teeth_Mask001` & `Teeth_Mask002`.
- Grooms (Hair, Eyebrows, Eyelashes, Beard, Peach Fuzz): Dual Cycles `Principled Hair BSDF`
  (Chiang melanin + root-to-tip / variation / white strand ColorRamps + highlight mask)
  and EEVEE strand fallback.
- Clothing / Fabric: Full PBR + Microfiber Velvet Sheen shader.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import bpy

from .constants import UV_MAP_NAME
from .dna_bridge import find_body_texture_logic_node, find_head_texture_logic_node
from .manifest import AssemblyManifest, ColorStop, HairColorSpec, MaterialSpec, TextureBinding


logger = logging.getLogger(__name__)


def _set_colorspace(image: bpy.types.Image, color_space: str) -> None:
    """Safely assign color space across Standard/AgX/ACES OCIO configs."""
    is_non_color = color_space.lower() in {"non-color", "raw", "linear", "data"}
    candidates = ("Non-Color", "Raw", "Utility - Raw", "Generic Data") if is_non_color else ("sRGB", "sRGB - Display", "Utility - sRGB - Texture")
    for name in candidates:
        try:
            image.colorspace_settings.name = name
            return
        except TypeError:
            continue


def _load_image(tex: TextureBinding | None, prefix: str = "") -> bpy.types.Image | None:
    """Load or reuse an image datablock with proper colorspace."""
    if tex is None or tex.abs_path is None or not tex.abs_path.is_file():
        return None
    resolved = str(tex.abs_path.resolve())
    for img in bpy.data.images:
        if not img.library and img.filepath:
            try:
                if Path(bpy.path.abspath(img.filepath)).resolve() == tex.abs_path.resolve():
                    _set_colorspace(img, tex.color_space)
                    return img
            except OSError:
                pass
    img = bpy.data.images.load(resolved, check_existing=True)
    if prefix and not img.name.startswith(f"{prefix}_"):
        img.name = f"{prefix}_{tex.abs_path.name}"
    _set_colorspace(img, tex.color_space)
    return img


def _set_input(node: bpy.types.Node, names: tuple[str, ...] | str, value: Any) -> bpy.types.NodeSocket | None:
    """Set the first matching input socket on a shader node."""
    if isinstance(names, str):
        names = (names,)
    for name in names:
        sock = node.inputs.get(name)
        if sock is not None:
            try:
                sock.default_value = value
            except Exception:
                pass
            return sock
    return None


def _get_input(node: bpy.types.Node, names: tuple[str, ...] | str) -> bpy.types.NodeSocket | None:
    if isinstance(names, str):
        names = (names,)
    for name in names:
        sock = node.inputs.get(name)
        if sock is not None:
            return sock
    return None


def _clear_non_preserved_nodes(
    nt: bpy.types.NodeTree,
    preserve: set[bpy.types.Node],
) -> None:
    for node in list(nt.nodes):
        if node not in preserve:
            nt.nodes.remove(node)


def _add_uv_node(nt: bpy.types.NodeTree, loc: tuple[float, float], uv_name: str = UV_MAP_NAME) -> bpy.types.Node:
    uv = nt.nodes.new("ShaderNodeUVMap")
    uv.location = loc
    uv.uv_map = uv_name
    return uv


def _add_tex_node(
    nt: bpy.types.NodeTree,
    image: bpy.types.Image | None,
    label: str,
    loc: tuple[float, float],
    uv_sock: bpy.types.NodeSocket | None = None,
) -> bpy.types.ShaderNodeTexImage:
    tex_node = nt.nodes.new("ShaderNodeTexImage")
    tex_node.location = loc
    tex_node.label = label
    tex_node.name = f"CA_{label}"
    if image is not None:
        tex_node.image = image
    if uv_sock is not None:
        nt.links.new(uv_sock, tex_node.inputs["Vector"])
    return tex_node  # type: ignore[return-value]


def _add_dx_normal_chain(
    nt: bpy.types.NodeTree,
    color_sock: bpy.types.NodeSocket,
    strength: float,
    loc: tuple[float, float],
    uv_name: str = UV_MAP_NAME,
    flip_green: bool = True,
) -> bpy.types.Node:
    """Convert Unreal DirectX tangent-space normal RGB -> OpenGL world Normal vector."""
    nm = nt.nodes.new("ShaderNodeNormalMap")
    nm.location = (loc[0] + 360, loc[1])
    nm.uv_map = uv_name
    nm.inputs["Strength"].default_value = strength

    if flip_green:
        sep = nt.nodes.new("ShaderNodeSeparateColor")
        sep.location = loc
        inv = nt.nodes.new("ShaderNodeMath")
        inv.operation = "SUBTRACT"
        inv.inputs[0].default_value = 1.0
        inv.location = (loc[0] + 120, loc[1] - 40)
        comb = nt.nodes.new("ShaderNodeCombineColor")
        comb.location = (loc[0] + 240, loc[1])

        nt.links.new(color_sock, sep.inputs["Color"])
        nt.links.new(sep.outputs["Red"], comb.inputs["Red"])
        nt.links.new(sep.outputs["Green"], inv.inputs[1])
        nt.links.new(inv.outputs["Value"], comb.inputs["Green"])
        nt.links.new(sep.outputs["Blue"], comb.inputs["Blue"])
        nt.links.new(comb.outputs["Color"], nm.inputs["Color"])
    else:
        nt.links.new(color_sock, nm.inputs["Color"])

    return nm


def _blend_world_normals(
    nt: bpy.types.NodeTree,
    base_normal_sock: bpy.types.NodeSocket,
    detail_normal_sock: bpy.types.NodeSocket,
    detail_weight: float,
    loc: tuple[float, float],
) -> bpy.types.NodeSocket:
    """Blend base world-space normal with micro-pore detail world-space normal and normalize."""
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "VECTOR"
    mix.location = loc
    mix.label = "Detail Pore Normal Blend"
    mix.name = "CA_DetailNormalMix"
    mix.inputs["Factor"].default_value = detail_weight
    nt.links.new(base_normal_sock, mix.inputs["A"])
    nt.links.new(detail_normal_sock, mix.inputs["B"])

    norm_vec = nt.nodes.new("ShaderNodeVectorMath")
    norm_vec.operation = "NORMALIZE"
    norm_vec.location = (loc[0] + 180, loc[1])
    nt.links.new(mix.outputs["Result"], norm_vec.inputs[0])
    return norm_vec.outputs["Vector"]


def _populate_color_ramp(ramp_node: bpy.types.ShaderNodeValToRGB, stops: list[ColorStop]) -> None:
    if not stops:
        return
    cr = ramp_node.color_ramp
    sorted_stops = sorted(stops, key=lambda s: s.position)
    # Reuse first two elements, add more if needed, remove extras
    while len(cr.elements) > len(sorted_stops) and len(cr.elements) > 1:
        cr.elements.remove(cr.elements[-1])
    for idx, stop in enumerate(sorted_stops):
        if idx < len(cr.elements):
            elem = cr.elements[idx]
            elem.position = stop.position
        else:
            elem = cr.elements.new(stop.position)
        elem.color = (stop.color[0], stop.color[1], stop.color[2], 1.0)


def _apply_body_nail_shader(
    nt: bpy.types.NodeTree,
    bsdf: bpy.types.Node,
    uv_sock: bpy.types.NodeSocket,
    base_color_sock: bpy.types.NodeSocket,
    base_normal_sock: bpy.types.NodeSocket | None,
    detail_normal_sock: bpy.types.NodeSocket | None,
    sep_srmf: bpy.types.Node,
    spec_sock: bpy.types.NodeSocket,
    rough_sock: bpy.types.NodeSocket,
    skin_sss_radius_sock: bpy.types.NodeSocket | None,
    sheen_sock: bpy.types.NodeSocket | None,
    skin_coat_weight: float = 0.06,
    skin_coat_roughness: float = 0.22,
) -> None:
    """Separate body fingernails & toenails from skin using the baked SRMF.R nail mask.

    MetaHuman `Body_SRMF.png` encodes 1.0 in the Red (Specular) channel exclusively on
    finger/toe nail plates. Using that mask removes tiled skin-pore `DetailNormal` bumps
    and vellus sheen from the nails while giving them keratin SSS, smooth roughness,
    and glossy clearcoat reflection.
    """
    nail_mask = nt.nodes.new("ShaderNodeMapRange")
    nail_mask.name = "CA_NailMask"
    nail_mask.label = "Nail Mask (SRMF.R)"
    nail_mask.location = (-180, -480)
    nail_mask.clamp = True
    nail_mask.inputs["From Min"].default_value = 0.88
    nail_mask.inputs["From Max"].default_value = 0.97
    nail_mask.inputs["To Min"].default_value = 0.0
    nail_mask.inputs["To Max"].default_value = 1.0
    nt.links.new(sep_srmf.outputs["Red"], nail_mask.inputs["Value"])
    nm_sock = nail_mask.outputs["Result"]

    # 1. Strip tiled skin-pore DetailNormal on nails so only smooth Body_Normal remains
    clean_normal_sock = detail_normal_sock
    if detail_normal_sock is not None and base_normal_sock is not None and detail_normal_sock != base_normal_sock:
        nail_norm_mix = nt.nodes.new("ShaderNodeMix")
        nail_norm_mix.data_type = "VECTOR"
        nail_norm_mix.name = "CA_NailNormalMix"
        nail_norm_mix.label = "Nail Smooth Normal"
        nail_norm_mix.location = (40, -220)
        nt.links.new(nm_sock, nail_norm_mix.inputs["Factor"])
        nt.links.new(detail_normal_sock, nail_norm_mix.inputs["A"])
        nt.links.new(base_normal_sock, nail_norm_mix.inputs["B"])

        nail_norm_norm = nt.nodes.new("ShaderNodeVectorMath")
        nail_norm_norm.operation = "NORMALIZE"
        nail_norm_norm.name = "CA_NailNormalNormalize"
        nail_norm_norm.location = (180, -220)
        nt.links.new(nail_norm_mix.outputs["Result"], nail_norm_norm.inputs[0])
        clean_normal_sock = nail_norm_norm.outputs["Vector"]

    if clean_normal_sock is not None:
        nt.links.new(clean_normal_sock, bsdf.inputs["Normal"])
        if "Coat Normal" in bsdf.inputs:
            nt.links.new(clean_normal_sock, bsdf.inputs["Coat Normal"])

    # 2. Natural keratin nail base color (preserves painted lunula & pale free-edge tip)
    nail_hsv = nt.nodes.new("ShaderNodeHueSaturation")
    nail_hsv.name = "CA_NailColorAdjust"
    nail_hsv.location = (-260, 480)
    nail_hsv.inputs["Saturation"].default_value = 0.86
    nail_hsv.inputs["Value"].default_value = 1.18
    nt.links.new(base_color_sock, nail_hsv.inputs["Color"])

    nail_tint = nt.nodes.new("ShaderNodeMix")
    nail_tint.data_type = "RGBA"
    nail_tint.name = "CA_NailKeratinTint"
    nail_tint.location = (-80, 480)
    nail_tint.inputs["Factor"].default_value = 0.18
    nt.links.new(nail_hsv.outputs["Color"], nail_tint.inputs["A"])
    nail_tint.inputs["B"].default_value = (0.60, 0.42, 0.38, 1.0)

    nail_col_mix = nt.nodes.new("ShaderNodeMix")
    nail_col_mix.data_type = "RGBA"
    nail_col_mix.name = "CA_NailColorMix"
    nail_col_mix.location = (80, 440)
    nt.links.new(nm_sock, nail_col_mix.inputs["Factor"])
    nt.links.new(base_color_sock, nail_col_mix.inputs["A"])
    nt.links.new(nail_tint.outputs["Result"], nail_col_mix.inputs["B"])
    nt.links.new(nail_col_mix.outputs["Result"], bsdf.inputs["Base Color"])

    # 3. Keratin subsurface scattering (vascular nail bed without deep skin-dermis bleed)
    sss_w_sock = _get_input(bsdf, ("Subsurface Weight", "Subsurface"))
    if sss_w_sock is not None:
        nail_sss_w = nt.nodes.new("ShaderNodeMix")
        nail_sss_w.data_type = "FLOAT"
        nail_sss_w.name = "CA_NailSSSWeightMix"
        nail_sss_w.location = (60, 220)
        nt.links.new(nm_sock, nail_sss_w.inputs["Factor"])
        nail_sss_w.inputs["A"].default_value = 0.85
        nail_sss_w.inputs["B"].default_value = 0.35
        nt.links.new(nail_sss_w.outputs["Result"], sss_w_sock)

    sss_r_sock = _get_input(bsdf, "Subsurface Radius")
    if sss_r_sock is not None:
        nail_sss_r = nt.nodes.new("ShaderNodeMix")
        nail_sss_r.data_type = "VECTOR"
        nail_sss_r.name = "CA_NailSSSRadiusMix"
        nail_sss_r.location = (60, 80)
        nt.links.new(nm_sock, nail_sss_r.inputs["Factor"])
        if skin_sss_radius_sock is not None:
            nt.links.new(skin_sss_radius_sock, nail_sss_r.inputs["A"])
        else:
            nail_sss_r.inputs["A"].default_value = (1.0, 0.36, 0.22)
        nail_sss_r.inputs["B"].default_value = (0.65, 0.28, 0.22)
        nt.links.new(nail_sss_r.outputs["Result"], sss_r_sock)

    # 4. Nail roughness: SRMF.G-guided + subtle procedural keratin micro-variation
    nail_noise = nt.nodes.new("ShaderNodeTexNoise")
    nail_noise.name = "CA_NailKeratinNoise"
    nail_noise.location = (-460, -680)
    nail_noise.inputs["Scale"].default_value = 320.0
    nail_noise.inputs["Detail"].default_value = 4.0
    nail_noise.inputs["Roughness"].default_value = 0.65
    nt.links.new(uv_sock, nail_noise.inputs["Vector"])

    nail_rough_srmf = nt.nodes.new("ShaderNodeMapRange")
    nail_rough_srmf.name = "CA_NailRoughnessFromSRMF"
    nail_rough_srmf.location = (-220, -640)
    nail_rough_srmf.clamp = True
    nail_rough_srmf.inputs["From Min"].default_value = 0.48
    nail_rough_srmf.inputs["From Max"].default_value = 0.85
    nail_rough_srmf.inputs["To Min"].default_value = 0.16
    nail_rough_srmf.inputs["To Max"].default_value = 0.34
    nt.links.new(sep_srmf.outputs["Green"], nail_rough_srmf.inputs["Value"])

    nail_noise_var = nt.nodes.new("ShaderNodeMapRange")
    nail_noise_var.name = "CA_NailRoughnessJitter"
    nail_noise_var.location = (-220, -820)
    nail_noise_var.clamp = True
    nail_noise_var.inputs["From Min"].default_value = 0.3
    nail_noise_var.inputs["From Max"].default_value = 0.7
    nail_noise_var.inputs["To Min"].default_value = -0.025
    nail_noise_var.inputs["To Max"].default_value = 0.025
    nt.links.new(nail_noise.outputs["Fac"], nail_noise_var.inputs["Value"])

    nail_rough_val = nt.nodes.new("ShaderNodeMath")
    nail_rough_val.operation = "ADD"
    nail_rough_val.name = "CA_NailRoughnessFinal"
    nail_rough_val.location = (-40, -720)
    nt.links.new(nail_rough_srmf.outputs["Result"], nail_rough_val.inputs[0])
    nt.links.new(nail_noise_var.outputs["Result"], nail_rough_val.inputs[1])

    nail_rough = nt.nodes.new("ShaderNodeMix")
    nail_rough.data_type = "FLOAT"
    nail_rough.name = "CA_NailRoughnessMix"
    nail_rough.location = (80, -360)
    nt.links.new(nm_sock, nail_rough.inputs["Factor"])
    nt.links.new(rough_sock, nail_rough.inputs["A"])
    nt.links.new(nail_rough_val.outputs["Value"], nail_rough.inputs["B"])
    nt.links.new(nail_rough.outputs["Result"], bsdf.inputs["Roughness"])

    # 5. Nail Specular & Clearcoat (keratin IOR ~1.52)
    bsdf_spec_sock = _get_input(bsdf, ("Specular IOR Level", "Specular"))
    if bsdf_spec_sock is not None:
        nail_spec = nt.nodes.new("ShaderNodeMix")
        nail_spec.data_type = "FLOAT"
        nail_spec.name = "CA_NailSpecMix"
        nail_spec.location = (80, -100)
        nt.links.new(nm_sock, nail_spec.inputs["Factor"])
        nt.links.new(spec_sock, nail_spec.inputs["A"])
        nail_spec.inputs["B"].default_value = 0.68
        nt.links.new(nail_spec.outputs["Result"], bsdf_spec_sock)

    for cname, mname, skin_val, nail_val, yloc in (
        ("Coat Weight", "CA_NailCoatWeightMix", skin_coat_weight, 0.62, -500),
        ("Coat Roughness", "CA_NailCoatRoughnessMix", skin_coat_roughness, 0.09, -640),
        ("Coat IOR", "CA_NailCoatIORMix", 1.38, 1.52, -780),
    ):
        csock = _get_input(bsdf, cname)
        if csock is not None:
            cmix = nt.nodes.new("ShaderNodeMix")
            cmix.data_type = "FLOAT"
            cmix.name = mname
            cmix.location = (80, yloc)
            nt.links.new(nm_sock, cmix.inputs["Factor"])
            cmix.inputs["A"].default_value = skin_val
            cmix.inputs["B"].default_value = nail_val
            nt.links.new(cmix.outputs["Result"], csock)

    # 6. Zero vellus fuzz sheen on nails
    bsdf_sheen_sock = _get_input(bsdf, "Sheen Weight")
    if bsdf_sheen_sock is not None and sheen_sock is not None:
        inv_nail = nt.nodes.new("ShaderNodeMath")
        inv_nail.operation = "SUBTRACT"
        inv_nail.name = "CA_NailSheenInv"
        inv_nail.location = (-160, -960)
        inv_nail.inputs[0].default_value = 1.0
        nt.links.new(nm_sock, inv_nail.inputs[1])

        nail_sheen = nt.nodes.new("ShaderNodeMath")
        nail_sheen.operation = "MULTIPLY"
        nail_sheen.name = "CA_NailSheenMask"
        nail_sheen.location = (80, -920)
        nt.links.new(sheen_sock, nail_sheen.inputs[0])
        nt.links.new(inv_nail.outputs["Value"], nail_sheen.inputs[1])
        nt.links.new(nail_sheen.outputs["Value"], bsdf_sheen_sock)


def build_skin_material(
    material: bpy.types.Material,
    spec: MaterialSpec,
    character_name: str,
    is_head: bool = True,
    sss_scale: float = 0.008,
    detail_normal_strength: float = 0.28,
    detail_normal_tiling: float = 42.0 if True else 32.0,
) -> bpy.types.Material:
    """Upgrade Head or Body material to full MetaHuman PBR while keeping RigLogic wrinkle drivers intact."""
    nt = material.node_tree
    if nt is None:
        return material

    logic_node = find_head_texture_logic_node(material) if is_head else find_body_texture_logic_node(material)
    preserve: set[bpy.types.Node] = {logic_node} if logic_node is not None else set()
    _clear_non_preserved_nodes(nt, preserve)

    uv = _add_uv_node(nt, (-1400, 200), UV_MAP_NAME)
    uv_sock = uv.outputs["UV"]

    # Load core maps
    base_img = _load_image(spec.textures.get("base_color"), character_name)
    norm_img = _load_image(spec.textures.get("normal"), character_name)
    srmf_img = _load_image(spec.textures.get("srmf"), character_name)
    scatter_img = _load_image(spec.textures.get("scatter"), character_name)
    detail_img = _load_image(spec.textures.get("detail_normal"), character_name)

    base_tex = _add_tex_node(nt, base_img, "BaseColor", (-1100, 500), uv_sock)
    norm_tex = _add_tex_node(nt, norm_img, "Normal", (-1100, 220), uv_sock)

    # Wire Head/Body Texture Logic if present (preserves all 41 OpenRigLogic drivers on head!)
    if logic_node is not None:
        logic_node.location = (-620, 380)
        if "Color_MAIN" in logic_node.inputs:
            nt.links.new(base_tex.outputs["Color"], logic_node.inputs["Color_MAIN"])
        if "Normal_MAIN" in logic_node.inputs:
            nt.links.new(norm_tex.outputs["Color"], logic_node.inputs["Normal_MAIN"])

        if is_head:
            # Animated Color (CM1..3) and Wrinkle Normal (WM1..3) maps
            for idx in (1, 2, 3):
                cm_bind = spec.textures.get(f"base_color_animated_cm{idx}_full") or spec.textures.get(f"base_color_animated_cm{idx}")
                wm_bind = spec.textures.get(f"normal_animated_wm{idx}_full") or spec.textures.get(f"normal_animated_wm{idx}")
                cm_img = _load_image(cm_bind, character_name) or base_img
                wm_img = _load_image(wm_bind, character_name) or norm_img

                cm_node = _add_tex_node(nt, cm_img, f"Color_CM{idx}", (-1100, 500 - idx * 240), uv_sock)
                wm_node = _add_tex_node(nt, wm_img, f"Normal_WM{idx}", (-1400, -150 - idx * 240), uv_sock)

                if f"Color_CM{idx}" in logic_node.inputs:
                    nt.links.new(cm_node.outputs["Color"], logic_node.inputs[f"Color_CM{idx}"])
                if f"Normal_WM{idx}" in logic_node.inputs:
                    nt.links.new(wm_node.outputs["Color"], logic_node.inputs[f"Normal_WM{idx}"])

        base_color_sock = logic_node.outputs[0]
        base_normal_sock = logic_node.outputs[1] if len(logic_node.outputs) > 1 else None
    else:
        base_color_sock = base_tex.outputs["Color"]
        nm_main = _add_dx_normal_chain(nt, norm_tex.outputs["Color"], 1.0, (-750, 180), UV_MAP_NAME, flip_green=True)
        base_normal_sock = nm_main.outputs["Normal"]

    # Tiled Detail Pore Normal
    final_normal_sock = base_normal_sock
    det_nm: bpy.types.Node | None = None
    if detail_img is not None and base_normal_sock is not None:
        mapping = nt.nodes.new("ShaderNodeMapping")
        mapping.location = (-1180, -520)
        mapping.name = "CA_DetailNormalTiling"
        # Body UV covers ~3.34x more world area per UV unit than Head UV (1420mm vs 425mm)
        tiling = 48.0 if is_head else 260.0
        mapping.inputs["Scale"].default_value = (tiling, tiling, tiling)
        nt.links.new(uv_sock, mapping.inputs["Vector"])

        det_tex = _add_tex_node(nt, detail_img, "DetailNormal", (-960, -520), mapping.outputs["Vector"])
        det_nm = _add_dx_normal_chain(nt, det_tex.outputs["Color"], 1.0, (-680, -520), UV_MAP_NAME, flip_green=True)
        det_nm.name = "CA_DetailNormalMap"
        final_normal_sock = _blend_world_normals(
            nt,
            base_normal_sock,
            det_nm.outputs["Normal"],
            detail_weight=detail_normal_strength,
            loc=(-160, -220),
        )

    # Principled BSDF configured for Random Walk (Skin)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (260, 300)
    bsdf.name = "CA_SkinPrincipled"
    if hasattr(bsdf, "subsurface_method"):
        try:
            bsdf.subsurface_method = "RANDOM_WALK_SKIN"
        except TypeError:
            bsdf.subsurface_method = "RANDOM_WALK"

    nt.links.new(base_color_sock, bsdf.inputs["Base Color"])
    if final_normal_sock is not None:
        nt.links.new(final_normal_sock, bsdf.inputs["Normal"])

    # Subsurface Scattering from Scatter texture + anatomical dermis radius
    _set_input(bsdf, ("Subsurface Weight", "Subsurface"), 0.85)
    _set_input(bsdf, "Subsurface Scale", sss_scale)
    _set_input(bsdf, "Subsurface IOR", 1.4)
    _set_input(bsdf, "Subsurface Anisotropy", 0.8)
    _set_input(bsdf, "IOR", 1.40)

    skin_sss_radius_sock: bpy.types.NodeSocket | None = None
    if scatter_img is not None:
        scat_tex = _add_tex_node(nt, scatter_img, "Scatter", (-580, 40), uv_sock)
        # Multiply scatter map by anatomical skin mean-free-path profile (R > G > B)
        rad_mul = nt.nodes.new("ShaderNodeVectorMath")
        rad_mul.operation = "MULTIPLY"
        rad_mul.location = (-220, 40)
        rad_mul.inputs[1].default_value = (1.0, 0.36, 0.22)
        nt.links.new(scat_tex.outputs["Color"], rad_mul.inputs[0])
        skin_sss_radius_sock = rad_mul.outputs["Vector"]
        rad_sock = _get_input(bsdf, "Subsurface Radius")
        if rad_sock is not None:
            nt.links.new(skin_sss_radius_sock, rad_sock)
    else:
        _set_input(bsdf, "Subsurface Radius", (1.0, 0.36, 0.22))

    # SRMF (R=Specular, G=Roughness, B=Metallic/Cavity, Alpha=Fuzz/Sheen)
    if srmf_img is not None:
        srmf_tex = _add_tex_node(nt, srmf_img, "SRMF", (-580, -220), uv_sock)
        sep_srmf = nt.nodes.new("ShaderNodeSeparateColor")
        sep_srmf.location = (-300, -220)
        nt.links.new(srmf_tex.outputs["Color"], sep_srmf.inputs["Color"])

        # Specular IOR Level (remap around 0.45..0.65 for realistic facial lipid layer)
        spec_map = nt.nodes.new("ShaderNodeMapRange")
        spec_map.location = (-80, -140)
        spec_map.inputs["From Min"].default_value = 0.0
        spec_map.inputs["From Max"].default_value = 1.0
        spec_map.inputs["To Min"].default_value = 0.32
        spec_map.inputs["To Max"].default_value = 0.68
        nt.links.new(sep_srmf.outputs["Red"], spec_map.inputs["Value"])
        spec_sock = _get_input(bsdf, ("Specular IOR Level", "Specular"))
        if spec_sock is not None:
            nt.links.new(spec_map.outputs["Result"], spec_sock)

        # Roughness (remap slightly so skin pores retain crisp dual-lobe specular)
        rough_map = nt.nodes.new("ShaderNodeMapRange")
        rough_map.location = (-80, -320)
        rough_map.inputs["From Min"].default_value = 0.0
        rough_map.inputs["From Max"].default_value = 1.0
        rough_map.inputs["To Min"].default_value = 0.18
        rough_map.inputs["To Max"].default_value = 0.72
        nt.links.new(sep_srmf.outputs["Green"], rough_map.inputs["Value"])
        nt.links.new(rough_map.outputs["Result"], bsdf.inputs["Roughness"])

        # Subtle lipid Clearcoat for dual-lobe skin specular
        skin_coat_weight = 0.12 if is_head else 0.06
        skin_coat_roughness = 0.22
        _set_input(bsdf, "Coat Weight", skin_coat_weight)
        _set_input(bsdf, "Coat Roughness", skin_coat_roughness)
        _set_input(bsdf, "Coat IOR", 1.38)
        if final_normal_sock is not None and "Coat Normal" in bsdf.inputs:
            nt.links.new(final_normal_sock, bsdf.inputs["Coat Normal"])

        # Micro-vellus sheen from SRMF Alpha
        sheen_sock = _get_input(bsdf, "Sheen Weight")
        sheen_val_sock: bpy.types.NodeSocket | None = None
        if sheen_sock is not None:
            sheen_mul = nt.nodes.new("ShaderNodeMath")
            sheen_mul.operation = "MULTIPLY"
            sheen_mul.location = (-80, -500)
            sheen_mul.inputs[1].default_value = 0.25
            nt.links.new(srmf_tex.outputs["Alpha"], sheen_mul.inputs[0])
            sheen_val_sock = sheen_mul.outputs["Value"]
            nt.links.new(sheen_val_sock, sheen_sock)
        _set_input(bsdf, "Sheen Roughness", 0.65)

        if not is_head:
            # Mask body DetailNormal by SRMF.Alpha so palms & volar finger pads keep pure 8K friction ridges
            if det_nm is not None:
                amask = nt.nodes.new("ShaderNodeMapRange")
                amask.name = "CA_BodyDetailAlphaMask"
                amask.label = "Detail Alpha Mask (No Palm/Pad Pores)"
                amask.location = (-860, -700)
                amask.clamp = True
                amask.inputs["From Min"].default_value = 0.05
                amask.inputs["From Max"].default_value = 0.45
                amask.inputs["To Min"].default_value = 0.0
                amask.inputs["To Max"].default_value = 1.0
                nt.links.new(srmf_tex.outputs["Alpha"], amask.inputs["Value"])
                nt.links.new(amask.outputs["Result"], det_nm.inputs["Strength"])

            _apply_body_nail_shader(
                nt=nt,
                bsdf=bsdf,
                uv_sock=uv_sock,
                base_color_sock=base_color_sock,
                base_normal_sock=base_normal_sock,
                detail_normal_sock=final_normal_sock,
                sep_srmf=sep_srmf,
                spec_sock=spec_map.outputs["Result"],
                rough_sock=rough_map.outputs["Result"],
                skin_sss_radius_sock=skin_sss_radius_sock,
                sheen_sock=sheen_val_sock,
                skin_coat_weight=skin_coat_weight,
                skin_coat_roughness=skin_coat_roughness,
            )
    else:
        _set_input(bsdf, "Roughness", 0.42)
        _set_input(bsdf, ("Specular IOR Level", "Specular"), 0.5)

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (620, 300)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    material["ca_shader_type"] = "head" if is_head else "body"
    return material


def build_eye_ball_material(
    material: bpy.types.Material,
    spec: MaterialSpec,
    character_name: str,
) -> bpy.types.Material:
    """Build anatomical MetaHuman eyeball shader (Sclera + Veins + Iris + Limbus + Sclera/Iris Normals)."""
    nt = material.node_tree
    if nt is None:
        return material
    _clear_non_preserved_nodes(nt, set())

    uv = _add_uv_node(nt, (-1200, 200), UV_MAP_NAME)
    uv_sock = uv.outputs["UV"]

    # Radial UV mask centered at (0.5, 0.5) separating Iris from Sclera in MetaHuman eye UV space
    dist_node = nt.nodes.new("ShaderNodeVectorMath")
    dist_node.operation = "DISTANCE"
    dist_node.location = (-950, 620)
    dist_node.inputs[1].default_value = (0.5, 0.5, 0.0)
    nt.links.new(uv_sock, dist_node.inputs[0])

    # Iris radius in MetaHuman DiffuseUV is ~0.138 around (0.5, 0.5) with soft limbus transition
    iris_mask = nt.nodes.new("ShaderNodeMapRange")
    iris_mask.location = (-740, 620)
    iris_mask.clamp = True
    iris_mask.inputs["From Min"].default_value = 0.128
    iris_mask.inputs["From Max"].default_value = 0.148
    iris_mask.inputs["To Min"].default_value = 1.0  # 1 = Iris, 0 = Sclera
    iris_mask.inputs["To Max"].default_value = 0.0
    nt.links.new(dist_node.outputs["Value"], iris_mask.inputs["Value"])

    sclera_img = _load_image(spec.textures.get("sclera_base_color"), character_name)
    veins_img = _load_image(spec.textures.get("veins"), character_name)
    iris_img = _load_image(spec.textures.get("iris_base_color"), character_name)
    combined_col_img = _load_image(spec.textures.get("eyes_color_combined"), character_name)
    sclera_norm_img = _load_image(spec.textures.get("sclera_normal"), character_name)
    iris_norm_img = _load_image(spec.textures.get("iris_normal"), character_name)
    combined_norm_img = _load_image(spec.textures.get("eyes_normal_combined"), character_name)

    # Prefer baked combined Eyes_Color.png if present (exact UE MetaHuman Creator iris/limbus composite),
    # while blending extra Veins & Iris gain controls when separate maps are available!
    if combined_col_img is not None:
        comb_tex = _add_tex_node(nt, combined_col_img, "Eyes_Color", (-720, 320), uv_sock)
        base_col_sock = comb_tex.outputs["Color"]
        if veins_img is not None:
            veins_tex = _add_tex_node(nt, veins_img, "Eyes_Veins", (-720, 60), uv_sock)
            vein_mix = nt.nodes.new("ShaderNodeMix")
            vein_mix.data_type = "RGBA"
            vein_mix.blend_type = "MULTIPLY"
            vein_mix.location = (-400, 260)
            vein_mix.name = "CA_EyeVeinBoost"
            vein_mix.inputs["Factor"].default_value = 0.20
            nt.links.new(base_col_sock, vein_mix.inputs["A"])
            nt.links.new(veins_tex.outputs["Color"], vein_mix.inputs["B"])
            base_col_sock = vein_mix.outputs["Result"]
    elif sclera_img is not None and iris_img is not None:
        scl_tex = _add_tex_node(nt, sclera_img, "Sclera_Color", (-950, 340), uv_sock)
        scl_sock = scl_tex.outputs["Color"]
        if veins_img is not None:
            veins_tex = _add_tex_node(nt, veins_img, "Eyes_Veins", (-950, 80), uv_sock)
            vmix = nt.nodes.new("ShaderNodeMix")
            vmix.data_type = "RGBA"
            vmix.blend_type = "MIX"
            vmix.location = (-680, 220)
            vmix.name = "CA_EyeVeinBoost"
            vmix.inputs["Factor"].default_value = 0.45
            nt.links.new(scl_sock, vmix.inputs["A"])
            nt.links.new(veins_tex.outputs["Color"], vmix.inputs["B"])
            scl_sock = vmix.outputs["Result"]

        iris_tex = _add_tex_node(nt, iris_img, "Iris_Color", (-950, -180), uv_sock)
        eye_mix = nt.nodes.new("ShaderNodeMix")
        eye_mix.data_type = "RGBA"
        eye_mix.location = (-400, 260)
        nt.links.new(iris_mask.outputs["Result"], eye_mix.inputs["Factor"])
        nt.links.new(scl_sock, eye_mix.inputs["A"])
        nt.links.new(iris_tex.outputs["Color"], eye_mix.inputs["B"])
        base_col_sock = eye_mix.outputs["Result"]
    else:
        base_col_sock = None

    # Normals
    norm_sock = None
    if sclera_norm_img is not None and iris_norm_img is not None:
        sn_tex = _add_tex_node(nt, sclera_norm_img, "Sclera_Normal", (-950, -450), uv_sock)
        in_tex = _add_tex_node(nt, iris_norm_img, "Iris_Normal", (-950, -700), uv_sock)
        nmix = nt.nodes.new("ShaderNodeMix")
        nmix.data_type = "RGBA"
        nmix.location = (-660, -540)
        nt.links.new(iris_mask.outputs["Result"], nmix.inputs["Factor"])
        nt.links.new(sn_tex.outputs["Color"], nmix.inputs["A"])
        nt.links.new(in_tex.outputs["Color"], nmix.inputs["B"])
        nm_node = _add_dx_normal_chain(nt, nmix.outputs["Result"], 0.85, (-440, -540), UV_MAP_NAME, flip_green=True)
        norm_sock = nm_node.outputs["Normal"]
    elif combined_norm_img is not None:
        cn_tex = _add_tex_node(nt, combined_norm_img, "Eyes_Normal", (-720, -450), uv_sock)
        nm_node = _add_dx_normal_chain(nt, cn_tex.outputs["Color"], 0.85, (-440, -450), UV_MAP_NAME, flip_green=True)
        norm_sock = nm_node.outputs["Normal"]

    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (180, 260)
    bsdf.name = "CA_EyeBallPrincipled"
    if hasattr(bsdf, "subsurface_method"):
        with_skin = "RANDOM_WALK"
        try:
            bsdf.subsurface_method = with_skin
        except TypeError:
            pass

    if base_col_sock is not None:
        # Iris brightness multiplier node for look-dev control
        hsv = nt.nodes.new("ShaderNodeHueSaturation")
        hsv.location = (-120, 300)
        hsv.name = "CA_IrisExposure"
        hsv.inputs["Value"].default_value = 1.12
        hsv.inputs["Saturation"].default_value = 1.05
        nt.links.new(base_col_sock, hsv.inputs["Color"])
        nt.links.new(hsv.outputs["Color"], bsdf.inputs["Base Color"])

    if norm_sock is not None:
        nt.links.new(norm_sock, bsdf.inputs["Normal"])

    # Sclera gets soft subsurface scattering; Iris gets 0 SSS so fibers stay razor sharp!
    inv_iris = nt.nodes.new("ShaderNodeMath")
    inv_iris.operation = "SUBTRACT"
    inv_iris.location = (-120, 80)
    inv_iris.inputs[0].default_value = 1.0
    nt.links.new(iris_mask.outputs["Result"], inv_iris.inputs[1])

    sss_sock = _get_input(bsdf, ("Subsurface Weight", "Subsurface"))
    if sss_sock is not None:
        nt.links.new(inv_iris.outputs["Value"], sss_sock)
    _set_input(bsdf, "Subsurface Scale", 0.006)
    _set_input(bsdf, "Subsurface Radius", (1.0, 0.45, 0.35))
    _set_input(bsdf, "Roughness", 0.06)
    _set_input(bsdf, "IOR", 1.376)

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (520, 260)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    material["ca_shader_type"] = "eye_ball"
    return material


def build_eye_shell_material(material: bpy.types.Material) -> bpy.types.Material:
    """Build physical cornea / eyeShell shader: crisp wet specular catchlights without darkening the iris."""
    nt = material.node_tree
    if nt is None:
        return material
    _clear_non_preserved_nodes(nt, set())

    # Cornea uses Fresnel-weighted Glossy + Transparent so shadow & diffuse rays pass cleanly to eyeLeft/eyeRight
    lp = nt.nodes.new("ShaderNodeLightPath")
    lp.location = (-520, 360)

    fresnel = nt.nodes.new("ShaderNodeFresnel")
    fresnel.location = (-520, 100)
    fresnel.inputs["IOR"].default_value = 1.376

    # Attenuate fresnel on grazing angles slightly and zero it out for shadow/diffuse rays
    max_ray = nt.nodes.new("ShaderNodeMath")
    max_ray.operation = "MAXIMUM"
    max_ray.location = (-300, 340)
    nt.links.new(lp.outputs["Is Shadow Ray"], max_ray.inputs[0])
    nt.links.new(lp.outputs["Is Diffuse Ray"], max_ray.inputs[1])

    inv_ray = nt.nodes.new("ShaderNodeMath")
    inv_ray.operation = "SUBTRACT"
    inv_ray.location = (-120, 340)
    inv_ray.inputs[0].default_value = 1.0
    nt.links.new(max_ray.outputs["Value"], inv_ray.inputs[1])

    fac_mul = nt.nodes.new("ShaderNodeMath")
    fac_mul.operation = "MULTIPLY"
    fac_mul.location = (60, 180)
    nt.links.new(fresnel.outputs["Fac"], fac_mul.inputs[0])
    nt.links.new(inv_ray.outputs["Value"], fac_mul.inputs[1])

    transp = nt.nodes.new("ShaderNodeBsdfTransparent")
    transp.location = (60, 40)

    glossy = nt.nodes.new("ShaderNodeBsdfGlossy" if hasattr(bpy.types, "ShaderNodeBsdfGlossy") else "ShaderNodeBsdfPrincipled")
    glossy.location = (60, -120)
    _set_input(glossy, "Roughness", 0.012)
    _set_input(glossy, ("Color", "Base Color"), (1.0, 1.0, 1.0, 1.0))

    mix_sh = nt.nodes.new("ShaderNodeMixShader")
    mix_sh.location = (300, 120)
    nt.links.new(fac_mul.outputs["Value"], mix_sh.inputs["Fac"])
    nt.links.new(transp.outputs["BSDF"], mix_sh.inputs[1])
    nt.links.new(glossy.outputs["BSDF"], mix_sh.inputs[2])

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (520, 120)
    nt.links.new(mix_sh.outputs["Shader"], out.inputs["Surface"])

    if hasattr(material, "surface_render_method"):
        with_blended = "BLENDED"
        try:
            material.surface_render_method = with_blended
        except Exception:
            pass

    material["ca_shader_type"] = "eye_shell"
    return material


def build_eye_edge_material(material: bpy.types.Material) -> bpy.types.Material:
    """Build wet lacrimal tearline meniscus (`eyeEdge`) shader."""
    nt = material.node_tree
    if nt is None:
        return material
    _clear_non_preserved_nodes(nt, set())

    lp = nt.nodes.new("ShaderNodeLightPath")
    lp.location = (-460, 300)

    fresnel = nt.nodes.new("ShaderNodeFresnel")
    fresnel.location = (-460, 60)
    fresnel.inputs["IOR"].default_value = 1.336

    inv_shad = nt.nodes.new("ShaderNodeMath")
    inv_shad.operation = "SUBTRACT"
    inv_shad.location = (-220, 260)
    inv_shad.inputs[0].default_value = 1.0
    nt.links.new(lp.outputs["Is Shadow Ray"], inv_shad.inputs[1])

    fac = nt.nodes.new("ShaderNodeMath")
    fac.operation = "MULTIPLY"
    fac.location = (-20, 140)
    nt.links.new(fresnel.outputs["Fac"], fac.inputs[0])
    nt.links.new(inv_shad.outputs["Value"], fac.inputs[1])

    transp = nt.nodes.new("ShaderNodeBsdfTransparent")
    transp.location = (-20, 0)

    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (-20, -180)
    _set_input(bsdf, "Base Color", (0.98, 0.92, 0.92, 1.0))
    _set_input(bsdf, "Roughness", 0.025)
    _set_input(bsdf, "IOR", 1.336)
    _set_input(bsdf, ("Transmission Weight", "Transmission"), 0.85)

    mix_sh = nt.nodes.new("ShaderNodeMixShader")
    mix_sh.location = (280, 80)
    nt.links.new(fac.outputs["Value"], mix_sh.inputs["Fac"])
    nt.links.new(transp.outputs["BSDF"], mix_sh.inputs[1])
    nt.links.new(bsdf.outputs["BSDF"], mix_sh.inputs[2])

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (500, 80)
    nt.links.new(mix_sh.outputs["Shader"], out.inputs["Surface"])

    if hasattr(material, "surface_render_method"):
        try:
            material.surface_render_method = "BLENDED"
        except Exception:
            pass

    material["ca_shader_type"] = "eye_edge"
    return material


def build_teeth_material(
    material: bpy.types.Material,
    spec: MaterialSpec,
    character_name: str,
) -> bpy.types.Material:
    """Build MetaHuman Teeth & Gums shader with enamel/gingiva SSS and wet saliva coat."""
    nt = material.node_tree
    if nt is None:
        return material
    _clear_non_preserved_nodes(nt, set())

    uv = _add_uv_node(nt, (-1050, 200), UV_MAP_NAME)
    uv_sock = uv.outputs["UV"]

    col_img = _load_image(spec.textures.get("base_color"), character_name)
    norm_img = _load_image(spec.textures.get("normal"), character_name)
    mask1_img = _load_image(spec.textures.get("teeth_mask_001"), character_name)

    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (220, 260)
    if hasattr(bsdf, "subsurface_method"):
        try:
            bsdf.subsurface_method = "RANDOM_WALK"
        except TypeError:
            pass

    if col_img is not None:
        col_tex = _add_tex_node(nt, col_img, "Teeth_Color", (-760, 340), uv_sock)
        nt.links.new(col_tex.outputs["Color"], bsdf.inputs["Base Color"])

    if norm_img is not None:
        norm_tex = _add_tex_node(nt, norm_img, "Teeth_Normal", (-760, 40), uv_sock)
        nm = _add_dx_normal_chain(nt, norm_tex.outputs["Color"], 0.9, (-460, 40), UV_MAP_NAME, flip_green=True)
        nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])

    if mask1_img is not None:
        m1_tex = _add_tex_node(nt, mask1_img, "Teeth_Mask001", (-760, -240), uv_sock)
        sep = nt.nodes.new("ShaderNodeSeparateColor")
        sep.location = (-460, -240)
        nt.links.new(m1_tex.outputs["Color"], sep.inputs["Color"])
        # Blend SSS radius between pearlescent enamel and vascular gums
        rad_mix = nt.nodes.new("ShaderNodeMix")
        rad_mix.data_type = "VECTOR"
        rad_mix.location = (-160, -220)
        rad_mix.inputs["A"].default_value = (0.95, 0.42, 0.30)  # Gingiva
        rad_mix.inputs["B"].default_value = (0.55, 0.52, 0.44)  # Enamel
        nt.links.new(sep.outputs["Red"], rad_mix.inputs["Factor"])
        rad_sock = _get_input(bsdf, "Subsurface Radius")
        if rad_sock is not None:
            nt.links.new(rad_mix.outputs["Result"], rad_sock)
    else:
        _set_input(bsdf, "Subsurface Radius", (0.75, 0.48, 0.38))

    _set_input(bsdf, ("Subsurface Weight", "Subsurface"), 0.65)
    _set_input(bsdf, "Subsurface Scale", 0.006)
    _set_input(bsdf, "Roughness", 0.14)
    _set_input(bsdf, "IOR", 1.52)
    _set_input(bsdf, "Coat Weight", 0.45)
    _set_input(bsdf, "Coat Roughness", 0.05)
    _set_input(bsdf, "Coat IOR", 1.336)

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (540, 260)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    material["ca_shader_type"] = "teeth"
    return material


def build_hidden_material(material: bpy.types.Material) -> bpy.types.Material:
    """Build zero-cost transparent M_Hide material for hidden placeholder slots."""
    nt = material.node_tree
    if nt is None:
        return material
    _clear_non_preserved_nodes(nt, set())

    transp = nt.nodes.new("ShaderNodeBsdfTransparent")
    transp.location = (0, 100)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (240, 100)
    nt.links.new(transp.outputs["BSDF"], out.inputs["Surface"])
    material["ca_shader_type"] = "hidden"
    return material


def build_hair_groom_material(
    material: bpy.types.Material,
    spec: MaterialSpec,
    character_name: str,
) -> bpy.types.Material:
    """Build dual Cycles Principled Hair BSDF (Chiang) + EEVEE strand shader from manifest `hair_color`."""
    nt = material.node_tree
    if nt is None:
        return material
    _clear_non_preserved_nodes(nt, set())

    hc = spec.hair_color or HairColorSpec()
    is_peach_fuzz = "fuzz" in spec.mat_type.lower() or "fuzz" in spec.display_name.lower()

    # Curves Info node provides Intercept (root-to-tip 0..1) and Random (0..1 per strand)
    cinfo = nt.nodes.new("ShaderNodeHairInfo")
    cinfo.location = (-1000, 300)

    # Root-to-Tip ColorRamp
    rt_ramp = nt.nodes.new("ShaderNodeValToRGB")
    rt_ramp.location = (-720, 460)
    rt_ramp.label = "Root to Tip"
    if "root_to_tip" in hc.ramps:
        _populate_color_ramp(rt_ramp, hc.ramps["root_to_tip"])
    else:
        _populate_color_ramp(rt_ramp, [ColorStop(0.0, hc.color), ColorStop(1.0, hc.color)])
    nt.links.new(cinfo.outputs["Intercept"], rt_ramp.inputs["Fac"])

    # Per-Strand Variation ColorRamp
    var_ramp = nt.nodes.new("ShaderNodeValToRGB")
    var_ramp.location = (-720, 180)
    var_ramp.label = "Strand Variation"
    if "variation" in hc.ramps:
        _populate_color_ramp(var_ramp, hc.ramps["variation"])
    else:
        _populate_color_ramp(var_ramp, [ColorStop(0.0, hc.color), ColorStop(1.0, hc.color)])
    nt.links.new(cinfo.outputs["Random"], var_ramp.inputs["Fac"])

    # Blend Root-to-Tip with Strand Variation
    strand_col = nt.nodes.new("ShaderNodeMix")
    strand_col.data_type = "RGBA"
    strand_col.location = (-400, 340)
    strand_col.inputs["Factor"].default_value = 0.45
    nt.links.new(rt_ramp.outputs["Color"], strand_col.inputs["A"])
    nt.links.new(var_ramp.outputs["Color"], strand_col.inputs["B"])

    final_dye_sock = strand_col.outputs["Result"]

    # Optional White Strands mix when white_amount > 0
    if hc.white_amount > 0.001:
        white_thresh = nt.nodes.new("ShaderNodeMath")
        white_thresh.operation = "LESS_THAN"
        white_thresh.location = (-400, 60)
        white_thresh.inputs[1].default_value = hc.white_amount
        nt.links.new(cinfo.outputs["Random"], white_thresh.inputs[0])

        white_mix = nt.nodes.new("ShaderNodeMix")
        white_mix.data_type = "RGBA"
        white_mix.location = (-180, 260)
        white_mix.inputs["B"].default_value = (0.72, 0.70, 0.67, 1.0)
        nt.links.new(white_thresh.outputs["Value"], white_mix.inputs["Factor"])
        nt.links.new(final_dye_sock, white_mix.inputs["A"])
        final_dye_sock = white_mix.outputs["Result"]

    # 1. Cycles Output: Principled Hair BSDF (MELANIN physical scattering!)
    hair_bsdf = nt.nodes.new("ShaderNodeBsdfHairPrincipled")
    hair_bsdf.location = (180, 360)
    hair_bsdf.name = "CA_PrincipledHair"
    if hasattr(hair_bsdf, "model"):
        try:
            hair_bsdf.model = "CHIANG"
        except Exception:
            pass
    if hasattr(hair_bsdf, "parametrization"):
        try:
            hair_bsdf.parametrization = "MELANIN"
        except Exception:
            pass

    melanin_val = 0.08 if is_peach_fuzz else max(0.02, min(1.0, hc.melanin * (1.0 - hc.white_amount * 0.85)))
    _set_input(hair_bsdf, "Melanin", melanin_val)
    _set_input(hair_bsdf, "Melanin Redness", hc.redness)
    _set_input(hair_bsdf, "Tint", (hc.tint[0], hc.tint[1], hc.tint[2], 1.0))
    _set_input(hair_bsdf, "Roughness", max(0.08, min(0.95, hc.roughness)))
    _set_input(hair_bsdf, "Radial Roughness", min(0.95, hc.roughness * 1.15))
    _set_input(hair_bsdf, "Coat", 0.22)
    _set_input(hair_bsdf, "IOR", 1.55)
    _set_input(hair_bsdf, "Random Color", 0.14)
    _set_input(hair_bsdf, "Random Roughness", 0.10)
    if "Color" in hair_bsdf.inputs:
        nt.links.new(final_dye_sock, hair_bsdf.inputs["Color"])

    out_cycles = nt.nodes.new("ShaderNodeOutputMaterial")
    out_cycles.location = (520, 380)
    out_cycles.target = "CYCLES"
    nt.links.new(hair_bsdf.outputs["BSDF"], out_cycles.inputs["Surface"])

    # 2. EEVEE Output: Principled BSDF with rich sheen & anisotropic-like specular for realtime viewport!
    eevee_bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    eevee_bsdf.location = (180, -40)
    eevee_bsdf.name = "CA_HairEEVEE"
    # Boost dark linear hair color slightly for EEVEE diffuse/sheen readability
    eevee_gamma = nt.nodes.new("ShaderNodeGamma")
    eevee_gamma.location = (-40, -20)
    eevee_gamma.inputs["Gamma"].default_value = 0.75
    nt.links.new(final_dye_sock, eevee_gamma.inputs["Color"])
    nt.links.new(eevee_gamma.outputs["Color"], eevee_bsdf.inputs["Base Color"])
    _set_input(eevee_bsdf, "Roughness", hc.roughness)
    _set_input(eevee_bsdf, "Sheen Weight", 0.45)
    _set_input(eevee_bsdf, "Sheen Roughness", 0.35)
    _set_input(eevee_bsdf, "Coat Weight", 0.20)
    _set_input(eevee_bsdf, "Coat Roughness", 0.18)

    out_eevee = nt.nodes.new("ShaderNodeOutputMaterial")
    out_eevee.location = (520, -40)
    out_eevee.target = "EEVEE"
    nt.links.new(eevee_bsdf.outputs["BSDF"], out_eevee.inputs["Surface"])

    material.diffuse_color = (
        min(1.0, hc.color[0] * 3.0 + 0.03),
        min(1.0, hc.color[1] * 3.0 + 0.02),
        min(1.0, hc.color[2] * 3.0 + 0.015),
        1.0,
    )
    material["ca_shader_type"] = "hair"
    return material


def build_fabric_material(
    material: bpy.types.Material,
    spec: MaterialSpec,
    character_name: str,
) -> bpy.types.Material:
    """Build PBR + Microfiber Velvet Sheen shader for MetaHuman outfit/clothing components."""
    nt = material.node_tree
    if nt is None:
        return material
    _clear_non_preserved_nodes(nt, set())

    uv = nt.nodes.new("ShaderNodeTexCoord")
    uv.location = (-1050, 200)
    uv_sock = uv.outputs["UV"]

    base_img = _load_image(
        spec.textures.get("base_color") or spec.textures.get("albedo") or spec.textures.get("diffuse"),
        character_name,
    )
    norm_img = _load_image(spec.textures.get("normal"), character_name)
    orm_img = _load_image(
        spec.textures.get("orm") or spec.textures.get("srmf") or spec.textures.get("roughness"),
        character_name,
    )
    alpha_img = _load_image(spec.textures.get("opacity") or spec.textures.get("mask"), character_name)

    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (220, 260)
    bsdf.name = "CA_FabricPrincipled"

    if base_img is not None:
        b_tex = _add_tex_node(nt, base_img, "Fabric_BaseColor", (-740, 360), uv_sock)
        nt.links.new(b_tex.outputs["Color"], bsdf.inputs["Base Color"])
    else:
        _set_input(bsdf, "Base Color", (0.18, 0.18, 0.20, 1.0))

    if norm_img is not None:
        n_tex = _add_tex_node(nt, norm_img, "Fabric_Normal", (-740, 60), uv_sock)
        nm = _add_dx_normal_chain(nt, n_tex.outputs["Color"], 1.0, (-440, 60), "", flip_green=True)
        nm.uv_map = ""
        nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])

    if orm_img is not None:
        o_tex = _add_tex_node(nt, orm_img, "Fabric_ORM", (-740, -240), uv_sock)
        sep = nt.nodes.new("ShaderNodeSeparateColor")
        sep.location = (-440, -240)
        nt.links.new(o_tex.outputs["Color"], sep.inputs["Color"])
        nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
        nt.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])
    else:
        _set_input(bsdf, "Roughness", 0.68)

    if alpha_img is not None:
        a_tex = _add_tex_node(nt, alpha_img, "Fabric_Opacity", (-740, -500), uv_sock)
        nt.links.new(a_tex.outputs["Color"], bsdf.inputs["Alpha"])

    # Cloth microfiber sheen
    _set_input(bsdf, "Sheen Weight", 0.55)
    _set_input(bsdf, "Sheen Roughness", 0.55)

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (540, 260)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    material["ca_shader_type"] = "fabric"
    return material


def _ensure_material(name: str) -> bpy.types.Material:
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name=name)
        if bpy.app.version < (5, 0, 0) and hasattr(mat, "use_nodes"):
            mat.use_nodes = True
    return mat


def apply_manifest_materials(
    manifest: AssemblyManifest,
    rig_instance: Any | None = None,
    hide_placeholder_lashes: bool = True,
    sss_scale: float = 0.008,
    detail_normal_strength: float = 0.28,
) -> dict[str, bpy.types.Material]:
    """Build/upgrade all DNA + Groom + Outfit materials for the character and assign them to meshes."""
    char_name = manifest.name
    built: dict[str, bpy.types.Material] = {}

    # Map DNA shader slots (`head_shader_shader` -> `<char>_head_shader`)
    slot_to_dna_mat_suffix = {
        "head_shader_shader": "head_shader",
        "body_shader_shader": "body_shader",
        "teeth_shader_shader": "teeth_shader",
        "saliva_shader_shader": "saliva_shader",
        "eyeLeft_shader_shader": "eyeLeft_shader",
        "eyeRight_shader_shader": "eyeRight_shader",
        "eyeshell_shader_shader": "eyeshell_shader",
        "eyelashes_shader_shader": "eyelashes_shader",
        "eyeEdge_shader_shader": "eyeEdge_shader",
        "cartilage_shader_shader": "cartilage_shader",
    }

    has_eyelash_groom = any("eyelash" in c.name.lower() for c in manifest.groom_components)

    for mat_id, spec in manifest.materials.items():
        dna_suffix = slot_to_dna_mat_suffix.get(spec.slot)
        if dna_suffix:
            # Prefer RigInstance's exact head_material / body_material so OpenRigLogic drivers stay bound!
            target_mat = None
            if dna_suffix == "head_shader" and rig_instance is not None and getattr(rig_instance, "head_material", None):
                target_mat = rig_instance.head_material
            elif dna_suffix == "body_shader" and rig_instance is not None and getattr(rig_instance, "body_material", None):
                target_mat = rig_instance.body_material
            if target_mat is None:
                target_mat = _ensure_material(f"{char_name}_{dna_suffix}")
        else:
            clean_disp = spec.display_name or spec.name
            target_mat = _ensure_material(f"{char_name}_{clean_disp}")

        if spec.profile == "hidden" or (
            dna_suffix == "eyelashes_shader" and hide_placeholder_lashes and has_eyelash_groom
        ):
            build_hidden_material(target_mat)
        elif spec.mat_type == "head":
            build_skin_material(
                target_mat,
                spec,
                char_name,
                is_head=True,
                sss_scale=sss_scale,
                detail_normal_strength=detail_normal_strength,
            )
            if rig_instance is not None:
                rig_instance.head_material = target_mat
        elif spec.mat_type == "body":
            build_skin_material(
                target_mat,
                spec,
                char_name,
                is_head=False,
                sss_scale=sss_scale,
                detail_normal_strength=detail_normal_strength * 0.55,
            )
            if rig_instance is not None:
                rig_instance.body_material = target_mat
        elif spec.mat_type == "eye_ball":
            build_eye_ball_material(target_mat, spec, char_name)
        elif spec.mat_type == "eye_shell":
            build_eye_shell_material(target_mat)
        elif spec.mat_type == "eye_edge":
            build_eye_edge_material(target_mat)
        elif spec.mat_type == "teeth":
            build_teeth_material(target_mat, spec, char_name)
        elif spec.mat_type in {"hair", "eyebrows", "eyelashes_groom", "beard", "peach_fuzz"} or spec.hair_color is not None:
            build_hair_groom_material(target_mat, spec, char_name)
        else:
            build_fabric_material(target_mat, spec, char_name)

        built[mat_id] = target_mat

    # Ensure DNA mesh objects get their upgraded materials assigned & hidden meshes hidden cleanly
    mesh_prefix_map = {
        "head_shader_shader": "head_lod",
        "body_shader_shader": "body_lod",
        "teeth_shader_shader": "teeth_lod",
        "saliva_shader_shader": "saliva_lod",
        "eyeLeft_shader_shader": "eyeLeft_lod",
        "eyeRight_shader_shader": "eyeRight_lod",
        "eyeshell_shader_shader": "eyeshell_lod",
        "eyelashes_shader_shader": "eyelashes_lod",
        "eyeEdge_shader_shader": "eyeEdge_lod",
        "cartilage_shader_shader": "cartilage_lod",
    }

    for role_specs in manifest.dna_meshes.values():
        for mspec in role_specs:
            mat = built.get(mspec.mat_name)
            prefix = mesh_prefix_map.get(mspec.slot)
            if not prefix:
                continue
            target_obj_prefix = f"{char_name}_{prefix}{mspec.lod}"
            for obj in bpy.data.objects:
                if obj.type == "MESH" and obj.name.startswith(target_obj_prefix):
                    if mat is not None:
                        if len(obj.data.materials) == 0:
                            obj.data.materials.append(mat)
                        else:
                            obj.data.materials[0] = mat
                    is_hidden_slot = mspec.profile == "hidden" or (
                        prefix == "eyelashes_lod" and hide_placeholder_lashes and has_eyelash_groom
                    )
                    if is_hidden_slot:
                        obj.hide_render = True
                        if mspec.lod == 0:
                            obj.hide_viewport = True

    return built
