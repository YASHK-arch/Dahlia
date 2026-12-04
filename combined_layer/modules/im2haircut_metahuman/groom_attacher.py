"""MetaHuman-Compatible Hair Groom Attacher for Blender 5.2+.

Converts reconstructed Im2Haircut strand arrays into native Blender `CURVES` objects with:
  - `groom_group_id` (INT CURVE): `0` = sleek wrap tie collar, `1` = flowing ponytail + wisps
  - `groom_guide` (INT CURVE): `1` = ~420 control guides, `0` = dense silky render strands
  - `groom_id` (INT CURVE), `groom_color` (FLOAT_VECTOR POINT)
  - `surface_uv_coordinate` (FLOAT2 CURVE) via exact `BVHTree` + barycentric `DiffuseUV` lookup
  - `rest_position` POINT attribute on target surface (respecting `FMT_GroomSurfaceProxy` when Multires Sculpt is present!)
  - `I2H_GroomAssembly` Geometry Nodes modifier (`Deform Curves on Surface`, selective guide cull,
    physical tapered hair radius, and selective XPBD `Hair Dynamics` + `Collider` proxies)
  - Physical `Principled Hair BSDF` (`CHIANG` Melanin + Pheomelanin + Silk Coat) & EEVEE shader!
"""

from __future__ import annotations

import contextlib
import json
from pathlib import Path
from typing import Any

import bmesh
import bpy
import mathutils
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree
import numpy as np


I2H_GROOM_MOD = "I2H_GroomAssembly"
I2H_COLLIDER_MOD = "I2H_Collider"
UV_MAP_NAME = "DiffuseUV"


def detect_active_metahuman_prefix(preferred_prefix: str | None = None) -> str:
    """Find active `<char>_head_lod0_mesh` character prefix in the workspace."""
    if preferred_prefix and bpy.data.objects.get(f"{preferred_prefix}_head_lod0_mesh") is not None:
        return preferred_prefix
    active = bpy.context.active_object
    if active is not None:
        for suffix in ("_head_lod0_mesh", "_body_lod0_mesh", "_face_gui", "_i2h_hair", "_hair", "_head_rig"):
            if active.name.endswith(suffix):
                cand = active.name[: -len(suffix)]
                if bpy.data.objects.get(f"{cand}_head_lod0_mesh") is not None:
                    return cand
    for obj in bpy.data.objects:
        if obj.type == "MESH" and obj.name.endswith("_head_lod0_mesh"):
            return obj.name[: -len("_head_lod0_mesh")]
    raise RuntimeError("No active MetaHuman (`*_head_lod0_mesh`) found in Blender workspace.")


def _get_surface_for_groom_binding(head_obj: bpy.types.Object) -> bpy.types.Object:
    """Use `FMT_GroomSurfaceProxy` when present (so Multires L3 sculpt never shears Deform Curves on Surface)."""
    proxy = bpy.data.objects.get("FMT_GroomSurfaceProxy")
    if proxy is not None and proxy.type == "MESH" and proxy.data == head_obj.data:
        return proxy
    return head_obj


def ensure_surface_rest_position(surface_obj: bpy.types.Object) -> None:
    """Author `rest_position` POINT attribute so `Deform Curves on Surface` follows Character DNA rigs cleanly."""
    if surface_obj.type != "MESH" or not isinstance(surface_obj.data, bpy.types.Mesh):
        return
    mesh = surface_obj.data
    n_verts = len(mesh.vertices)
    if n_verts == 0:
        return
    coords = np.empty(n_verts * 3, dtype=np.float32)
    if mesh.shape_keys and mesh.shape_keys.key_blocks:
        mesh.shape_keys.key_blocks[0].data.foreach_get("co", coords)
    else:
        mesh.vertices.foreach_get("co", coords)

    attr = mesh.attributes.get("rest_position")
    if attr is not None and (attr.domain != "POINT" or attr.data_type != "FLOAT_VECTOR"):
        mesh.attributes.remove(attr)
        attr = None
    if attr is None:
        attr = mesh.attributes.new(name="rest_position", type="FLOAT_VECTOR", domain="POINT")
    attr.data.foreach_set("vector", coords)


def _compute_surface_attachment_uvs(
    curves_data: bpy.types.Curves,
    surface_obj: bpy.types.Object,
    uv_map_name: str = UV_MAP_NAME,
) -> bool:
    """Compute exact `surface_uv_coordinate` (FLOAT2 on CURVE) via BVHTree + barycentric polygon fan projection."""
    if surface_obj.type != "MESH" or not isinstance(surface_obj.data, bpy.types.Mesh):
        return False
    mesh = surface_obj.data
    uv_layer = mesh.uv_layers.get(uv_map_name) or mesh.uv_layers.active
    if uv_layer is None or len(mesh.polygons) == 0 or len(curves_data.curves) == 0:
        return False

    n_verts = len(mesh.vertices)
    raw_co = np.empty(n_verts * 3, dtype=np.float32)
    if mesh.shape_keys and mesh.shape_keys.key_blocks:
        mesh.shape_keys.key_blocks[0].data.foreach_get("co", raw_co)
    else:
        mesh.vertices.foreach_get("co", raw_co)
    verts_list = [Vector(raw_co[i * 3 : i * 3 + 3]) for i in range(n_verts)]
    polys_list = [tuple(p.vertices) for p in mesh.polygons]
    bvh = BVHTree.FromPolygons(verts_list, polys_list, all_triangles=False)

    loop_uvs = np.empty(len(mesh.loops) * 2, dtype=np.float32)
    uv_layer.data.foreach_get("uv", loop_uvs)
    loop_uvs_2d = loop_uvs.reshape(-1, 2)

    poly_loop_starts = np.empty(len(mesh.polygons), dtype=np.int32)
    poly_loop_totals = np.empty(len(mesh.polygons), dtype=np.int32)
    mesh.polygons.foreach_get("loop_start", poly_loop_starts)
    mesh.polygons.foreach_get("loop_total", poly_loop_totals)

    loop_vert_idx = np.empty(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", loop_vert_idx)

    n_curves = len(curves_data.curves)
    n_points = len(curves_data.points)
    offsets = np.empty(n_curves, dtype=np.int32)
    curves_data.curves.foreach_get("first_point_index", offsets)

    pts_flat = np.empty(n_points * 3, dtype=np.float32)
    curves_data.points.foreach_get("position", pts_flat)
    pts_3d = pts_flat.reshape(-1, 3)

    surf_inv = surface_obj.matrix_world.inverted_safe()
    uv_out = np.zeros((n_curves, 2), dtype=np.float32)

    for c_idx in range(n_curves):
        root_co = surf_inv @ Vector(pts_3d[int(offsets[c_idx])])
        loc, _norm, poly_idx, _dist = bvh.find_nearest(root_co)
        if poly_idx is None or loc is None:
            continue

        l_start = int(poly_loop_starts[poly_idx])
        l_total = int(poly_loop_totals[poly_idx])
        v0_co = verts_list[int(loop_vert_idx[l_start])]
        uv0 = loop_uvs_2d[l_start]

        best_uv = uv0
        best_err = float("inf")
        for k in range(1, l_total - 1):
            vk_loop = l_start + k
            vk1_loop = l_start + k + 1
            vk_co = verts_list[int(loop_vert_idx[vk_loop])]
            vk1_co = verts_list[int(loop_vert_idx[vk1_loop])]
            weights = mathutils.interpolate.poly_3d_calc((v0_co, vk_co, vk1_co), loc)
            neg_err = sum(-w for w in weights if w < 0.0)
            if neg_err < best_err:
                best_err = neg_err
                best_uv = weights[0] * uv0 + weights[1] * loop_uvs_2d[vk_loop] + weights[2] * loop_uvs_2d[vk1_loop]
                if neg_err <= 1e-5:
                    break
        uv_out[c_idx] = best_uv

    attr = curves_data.attributes.get("surface_uv_coordinate")
    if attr is not None and (attr.domain != "CURVE" or attr.data_type != "FLOAT2"):
        curves_data.attributes.remove(attr)
        attr = None
    if attr is None:
        attr = curves_data.attributes.new(name="surface_uv_coordinate", type="FLOAT2", domain="CURVE")
    attr.data.foreach_set("vector", uv_out.ravel())

    curves_data.surface = surface_obj
    curves_data.surface_uv_map = uv_layer.name
    return True


def _ensure_dynamics_node_groups() -> tuple[bpy.types.NodeTree | None, bpy.types.NodeTree | None]:
    """Load Blender 5.2 built-in `Hair Dynamics` and `Collider` Geometry Node groups."""
    hair_dyn = bpy.data.node_groups.get("Hair Dynamics")
    collider = bpy.data.node_groups.get("Collider")
    if hair_dyn is not None and collider is not None:
        return hair_dyn, collider

    nodes_dir = Path(bpy.utils.resource_path("LOCAL")) / "datafiles" / "assets" / "nodes"
    dyn_blend = nodes_dir / "geometry_nodes_dynamics_assets.blend"
    if not dyn_blend.is_file():
        return hair_dyn, collider

    needed = [n for n in ("Hair Dynamics", "Collider") if bpy.data.node_groups.get(n) is None]
    if needed:
        with bpy.data.libraries.load(str(dyn_blend), link=False) as (src, dst):
            dst.node_groups = [n for n in needed if n in src.node_groups]
    return bpy.data.node_groups.get("Hair Dynamics"), bpy.data.node_groups.get("Collider")


def _ensure_collision_proxies(character_name: str, char_col: bpy.types.Collection) -> bpy.types.Collection | None:
    """Reuse existing `<char>_collision_proxies` or create lightweight Head+Body XPBD Collider proxies."""
    col_name = f"{character_name}_collision_proxies"
    existing = bpy.data.collections.get(col_name)
    if existing is not None and len(existing.objects) > 0:
        return existing

    _, collider_ng = _ensure_dynamics_node_groups()
    if collider_ng is None:
        return None

    proxy_col = existing or bpy.data.collections.new(col_name)
    if proxy_col.name not in char_col.children:
        char_col.children.link(proxy_col)

    wrap_name = "I2H_XPBD_Collider_Wrapper"
    old_w = bpy.data.node_groups.get(wrap_name)
    if old_w is not None:
        bpy.data.node_groups.remove(old_w)
    w_ng = bpy.data.node_groups.new(wrap_name, "GeometryNodeTree")
    s_in = w_ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    w_ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    n_in = w_ng.nodes.new("NodeGroupInput")
    n_col = w_ng.nodes.new("GeometryNodeGroup")
    n_col.node_tree = collider_ng
    if "Margin" in n_col.inputs:
        n_col.inputs["Margin"].default_value = 0.0012
    if "Friction" in n_col.inputs:
        n_col.inputs["Friction"].default_value = 0.16
    if "Deforming" in n_col.inputs:
        n_col.inputs["Deforming"].default_value = True
    n_out = w_ng.nodes.new("NodeGroupOutput")
    w_ng.links.new(n_in.outputs[s_in.identifier], n_col.inputs["Geometry"])
    w_ng.links.new(n_col.outputs["Geometry"], n_out.inputs["Geometry"])

    head_src = bpy.data.objects.get(f"{character_name}_head_lod1_mesh") or bpy.data.objects.get(f"{character_name}_head_lod0_mesh")
    body_src = bpy.data.objects.get(f"{character_name}_body_lod2_mesh") or bpy.data.objects.get(f"{character_name}_body_lod0_mesh")

    for suffix, src in (("head_collider", head_src), ("body_collider", body_src)):
        if src is None:
            continue
        pmesh = src.data.copy()
        pmesh.materials.clear()
        pobj = bpy.data.objects.new(f"{character_name}_i2h_{suffix}", pmesh)
        pobj.matrix_world = src.matrix_world.copy()
        pobj.parent = src.parent
        pobj.matrix_parent_inverse = src.matrix_parent_inverse.copy()
        proxy_col.objects.link(pobj)
        for m in src.modifiers:
            if m.type == "ARMATURE" and m.object is not None:
                am = pobj.modifiers.new(name=m.name, type="ARMATURE")
                am.object = m.object
                am.use_vertex_groups = m.use_vertex_groups
        gn = pobj.modifiers.new(name=I2H_COLLIDER_MOD, type="NODES")
        gn.node_group = w_ng
        pobj.hide_render = True
        for attr in ("visible_camera", "visible_diffuse", "visible_glossy", "visible_transmission", "visible_shadow"):
            if hasattr(pobj, attr):
                setattr(pobj, attr, False)
        pobj.hide_set(True)

    proxy_col.hide_render = True
    return proxy_col


def build_i2h_hair_material(
    mat_name: str,
    melanin: float = 0.60,
    redness: float = 0.18,
    roughness: float = 0.26,
    coat: float = 0.34,
    tint: tuple[float, float, float] = (1.0, 0.94, 0.88),
    root_rgb: tuple[float, float, float] = (0.12, 0.08, 0.05),
    mid_rgb: tuple[float, float, float] = (0.28, 0.20, 0.14),
    tip_rgb: tuple[float, float, float] = (0.44, 0.35, 0.25),
) -> bpy.types.Material:
    """Create a physically based MetaHuman `Principled Hair BSDF` (`CHIANG` Melanin + root-to-tip warmth) with EEVEE support."""
    mat = bpy.data.materials.get(mat_name) or bpy.data.materials.new(name=mat_name)
    if bpy.app.version < (5, 0, 0) and hasattr(mat, "use_nodes"):
        mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    cinfo = nt.nodes.new("ShaderNodeHairInfo")
    cinfo.location = (-860, 260)

    rt_ramp = nt.nodes.new("ShaderNodeValToRGB")
    rt_ramp.location = (-580, 320)
    rt_ramp.label = "Root to Tip Warmth"
    rt_ramp.name = "I2H_RootTipRamp"
    cr = rt_ramp.color_ramp
    cr.elements[0].position = 0.0
    cr.elements[0].color = (root_rgb[0], root_rgb[1], root_rgb[2], 1.0)
    mid_el = cr.elements.new(0.42)
    mid_el.color = (mid_rgb[0], mid_rgb[1], mid_rgb[2], 1.0)
    cr.elements[-1].position = 1.0
    cr.elements[-1].color = (tip_rgb[0], tip_rgb[1], tip_rgb[2], 1.0)
    nt.links.new(cinfo.outputs["Intercept"], rt_ramp.inputs["Fac"])

    # Blend curve attribute `groom_color` when present with intercept ramp
    attr_col = nt.nodes.new("ShaderNodeAttribute")
    attr_col.attribute_name = "groom_color"
    attr_col.location = (-580, 60)

    mix_col = nt.nodes.new("ShaderNodeMix")
    mix_col.data_type = "RGBA"
    mix_col.location = (-280, 240)
    mix_col.inputs["Factor"].default_value = 0.55
    nt.links.new(rt_ramp.outputs["Color"], mix_col.inputs["A"])
    nt.links.new(attr_col.outputs["Color"], mix_col.inputs["B"])

    bsdf = nt.nodes.new("ShaderNodeBsdfHairPrincipled")
    bsdf.location = (160, 320)
    bsdf.name = "I2H_PrincipledHair"
    if hasattr(bsdf, "model"):
        with contextlib.suppress(Exception):
            bsdf.model = "CHIANG"
    if hasattr(bsdf, "parametrization"):
        with contextlib.suppress(Exception):
            bsdf.parametrization = "MELANIN"

    for sname, val in (
        ("Melanin", float(melanin)),
        ("Melanin Redness", float(redness)),
        ("Tint", (tint[0], tint[1], tint[2], 1.0)),
        ("Roughness", float(roughness)),
        ("Radial Roughness", min(0.95, float(roughness) * 1.18)),
        ("Coat", float(coat)),
        ("IOR", 1.55),
        ("Random Color", 0.22),
        ("Random Roughness", 0.14),
    ):
        if sname in bsdf.inputs:
            bsdf.inputs[sname].default_value = val

    out_cy = nt.nodes.new("ShaderNodeOutputMaterial")
    out_cy.location = (480, 320)
    out_cy.target = "CYCLES"
    nt.links.new(bsdf.outputs["BSDF"], out_cy.inputs["Surface"])

    # EEVEE realtime fallback with rich anisotropic sheen
    ev = nt.nodes.new("ShaderNodeBsdfPrincipled")
    ev.location = (160, -80)
    ev.name = "I2H_HairEEVEE"
    nt.links.new(mix_col.outputs["Result"], ev.inputs["Base Color"])
    for sname, val in (("Roughness", float(roughness)), ("Sheen Weight", 0.45), ("Coat Weight", float(coat)), ("Coat Roughness", 0.16)):
        if sname in ev.inputs:
            ev.inputs[sname].default_value = val
    out_ev = nt.nodes.new("ShaderNodeOutputMaterial")
    out_ev.location = (480, -80)
    out_ev.target = "EEVEE"
    nt.links.new(ev.outputs["BSDF"], out_ev.inputs["Surface"])

    mat.diffuse_color = (mid_rgb[0], mid_rgb[1], mid_rgb[2], 1.0)
    return mat


def _build_i2h_groom_gn_tree(
    tree_name: str,
    proxy_collection: bpy.types.Collection | None,
    material: bpy.types.Material,
    radius_scale: float = 1.0,
    enable_simulation: bool = True,
    show_guides: bool = False,
    surface_deform: bool = True,
    bendiness: float = 0.14,
    damping: float = 2.4,
) -> tuple[bpy.types.NodeTree, dict[str, str]]:
    """Build MetaHuman-compatible `I2H_GroomAssembly` GN modifier: guide filter -> tapered radius -> surface deform -> XPBD."""
    old = bpy.data.node_groups.get(tree_name)
    if old is not None:
        bpy.data.node_groups.remove(old)

    ng = bpy.data.node_groups.new(tree_name, "GeometryNodeTree")
    hair_dyn_ng, _ = _ensure_dynamics_node_groups()

    s_geo = ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    s_def = ng.interface.new_socket("Surface Deform", in_out="INPUT", socket_type="NodeSocketBool")
    s_def.default_value = bool(surface_deform)
    s_sim = ng.interface.new_socket("Enable Simulation", in_out="INPUT", socket_type="NodeSocketBool")
    s_sim.default_value = bool(enable_simulation)
    s_guides = ng.interface.new_socket("Show Guides", in_out="INPUT", socket_type="NodeSocketBool")
    s_guides.default_value = bool(show_guides)
    s_rad = ng.interface.new_socket("Radius Scale", in_out="INPUT", socket_type="NodeSocketFloat")
    s_rad.default_value = float(radius_scale)
    s_rad.min_value = 0.1
    s_rad.max_value = 5.0
    s_bend = ng.interface.new_socket("Bendiness", in_out="INPUT", socket_type="NodeSocketFloat")
    s_bend.default_value = float(bendiness)
    s_bend.min_value = 0.0
    s_bend.max_value = 1.0
    s_damp = ng.interface.new_socket("Damping", in_out="INPUT", socket_type="NodeSocketFloat")
    s_damp.default_value = float(damping)
    s_damp.min_value = 0.0
    s_damp.max_value = 30.0
    s_col = ng.interface.new_socket("Collision Collection", in_out="INPUT", socket_type="NodeSocketCollection")
    if proxy_collection is not None:
        s_col.default_value = proxy_collection
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")

    sock_ids = {
        "surface_deform": s_def.identifier,
        "enable_sim": s_sim.identifier,
        "show_guides": s_guides.identifier,
        "radius_scale": s_rad.identifier,
        "bendiness": s_bend.identifier,
        "damping": s_damp.identifier,
        "colliders": s_col.identifier,
    }

    n_in = ng.nodes.new("NodeGroupInput")
    n_in.location = (-1300, 0)

    # 1. Cull invisible UE guide strands (`groom_guide == 1`) unless `Show Guides` is checked!
    g_attr = ng.nodes.new("GeometryNodeInputNamedAttribute")
    g_attr.data_type = "INT"
    g_attr.inputs["Name"].default_value = "groom_guide"
    g_attr.location = (-1100, -240)

    cmp_g = ng.nodes.new("FunctionNodeCompare")
    cmp_g.data_type = "INT"
    cmp_g.operation = "EQUAL"
    cmp_g.inputs["B"].default_value = 1
    cmp_g.location = (-920, -240)
    ng.links.new(g_attr.outputs["Attribute"], cmp_g.inputs["A"])

    not_show = ng.nodes.new("FunctionNodeBooleanMath")
    not_show.operation = "NOT"
    not_show.location = (-920, -400)
    ng.links.new(n_in.outputs[s_guides.identifier], not_show.inputs[0])

    del_mask = ng.nodes.new("FunctionNodeBooleanMath")
    del_mask.operation = "AND"
    del_mask.location = (-740, -280)
    ng.links.new(cmp_g.outputs["Result"], del_mask.inputs[0])
    ng.links.new(not_show.outputs["Boolean"], del_mask.inputs[1])

    del_g = ng.nodes.new("GeometryNodeDeleteGeometry")
    del_g.domain = "CURVE"
    del_g.location = (-560, 60)
    ng.links.new(n_in.outputs[s_geo.identifier], del_g.inputs["Geometry"])
    ng.links.new(del_mask.outputs["Boolean"], del_g.inputs["Selection"])

    # 2. Physical tapered MetaHuman hair strand radius (`60 um` root -> `24 um` tip)
    sp = ng.nodes.new("GeometryNodeSplineParameter")
    sp.location = (-560, -260)

    taper = ng.nodes.new("ShaderNodeMix")
    taper.data_type = "FLOAT"
    taper.location = (-360, -260)
    taper.inputs["A"].default_value = 0.000060
    taper.inputs["B"].default_value = 0.000024
    ng.links.new(sp.outputs["Factor"], taper.inputs["Factor"])

    rad_mul = ng.nodes.new("ShaderNodeMath")
    rad_mul.operation = "MULTIPLY"
    rad_mul.location = (-180, -260)
    ng.links.new(taper.outputs["Result"], rad_mul.inputs[0])
    ng.links.new(n_in.outputs[s_rad.identifier], rad_mul.inputs[1])

    set_rad = ng.nodes.new("GeometryNodeSetCurveRadius")
    set_rad.location = (-40, 60)
    r_in = set_rad.inputs.get("Curves") or set_rad.inputs[0]
    r_out = set_rad.outputs.get("Curves") or set_rad.outputs[0]
    ng.links.new(del_g.outputs["Geometry"], r_in)
    ng.links.new(rad_mul.outputs["Value"], set_rad.inputs["Radius"])

    # 3. Deform Curves on Surface (`DiffuseUV` + `rest_position` -> follows OpenRigLogic expressions & head bone!)
    def_node = ng.nodes.new("GeometryNodeDeformCurvesOnSurface")
    def_node.location = (180, -80)
    d_in = def_node.inputs.get("Curves") or def_node.inputs[0]
    d_out = def_node.outputs.get("Curves") or def_node.outputs[0]
    ng.links.new(r_out, d_in)

    sw_def = ng.nodes.new("GeometryNodeSwitch")
    sw_def.input_type = "GEOMETRY"
    sw_def.location = (380, 60)
    ng.links.new(n_in.outputs[s_def.identifier], sw_def.inputs["Switch"])
    ng.links.new(r_out, sw_def.inputs["False"])
    ng.links.new(d_out, sw_def.inputs["True"])
    cur_geo = sw_def.outputs["Output"]

    # 4. Selective XPBD Hair Dynamics on dynamic strands (`groom_group_id == 1`, keeping wrap collar group `0` locked!)
    if hair_dyn_ng is not None:
        grp_attr = ng.nodes.new("GeometryNodeInputNamedAttribute")
        grp_attr.data_type = "INT"
        grp_attr.inputs["Name"].default_value = "groom_group_id"
        grp_attr.location = (380, -280)

        is_dyn = ng.nodes.new("FunctionNodeCompare")
        is_dyn.data_type = "INT"
        is_dyn.operation = "EQUAL"
        is_dyn.inputs["B"].default_value = 1
        is_dyn.location = (560, -280)
        ng.links.new(grp_attr.outputs["Attribute"], is_dyn.inputs["A"])

        sep_dyn = ng.nodes.new("GeometryNodeSeparateGeometry")
        sep_dyn.domain = "CURVE"
        sep_dyn.location = (640, 20)
        ng.links.new(cur_geo, sep_dyn.inputs["Geometry"])
        ng.links.new(is_dyn.outputs["Result"], sep_dyn.inputs["Selection"])

        hd = ng.nodes.new("GeometryNodeGroup")
        hd.node_tree = hair_dyn_ng
        hd.name = "I2H_XPBD_HairDynamics"
        hd.location = (880, -80)
        ng.links.new(sep_dyn.outputs["Selection"], hd.inputs["Hair"])
        if "Substeps" in hd.inputs:
            hd.inputs["Substeps"].default_value = 10
        if "Constraint Steps" in hd.inputs:
            hd.inputs["Constraint Steps"].default_value = 16
        if "Bendiness" in hd.inputs:
            ng.links.new(n_in.outputs[s_bend.identifier], hd.inputs["Bendiness"])
        if "Root Bendiness" in hd.inputs:
            hd.inputs["Root Bendiness"].default_value = 0.025
        if "Linear" in hd.inputs:
            ng.links.new(n_in.outputs[s_damp.identifier], hd.inputs["Linear"])
        if "Angular" in hd.inputs:
            hd.inputs["Angular"].default_value = 2.8
        if "Effectors Collection" in hd.inputs:
            ng.links.new(n_in.outputs[s_col.identifier], hd.inputs["Effectors Collection"])

        join_dyn = ng.nodes.new("GeometryNodeJoinGeometry")
        join_dyn.location = (1140, 20)
        ng.links.new(sep_dyn.outputs["Inverted"], join_dyn.inputs["Geometry"])
        ng.links.new(hd.outputs["Hair"], join_dyn.inputs["Geometry"])

        sw_sim = ng.nodes.new("GeometryNodeSwitch")
        sw_sim.input_type = "GEOMETRY"
        sw_sim.location = (1340, 80)
        ng.links.new(n_in.outputs[s_sim.identifier], sw_sim.inputs["Switch"])
        ng.links.new(cur_geo, sw_sim.inputs["False"])
        ng.links.new(join_dyn.outputs["Geometry"], sw_sim.inputs["True"])
        cur_geo = sw_sim.outputs["Output"]

    set_mat = ng.nodes.new("GeometryNodeSetMaterial")
    set_mat.location = (1540, 80)
    set_mat.inputs["Material"].default_value = material
    ng.links.new(cur_geo, set_mat.inputs["Geometry"])

    n_out = ng.nodes.new("NodeGroupOutput")
    n_out.location = (1740, 80)
    ng.links.new(set_mat.outputs["Geometry"], n_out.inputs["Geometry"])
    return ng, sock_ids


def toggle_original_scalp_hair(character_name: str | None = None, hide_original: bool = True) -> None:
    prefix = detect_active_metahuman_prefix(character_name)
    orig = bpy.data.objects.get(f"{prefix}_hair")
    if orig is not None:
        orig.hide_set(hide_original)
        orig.hide_render = hide_original


def update_groom_modifier_inputs(
    character_name: str | None = None,
    radius_scale: float = 1.0,
    enable_simulation: bool = True,
    show_guides: bool = False,
    surface_deform: bool = True,
    bendiness: float = 0.14,
    damping: float = 2.4,
) -> None:
    prefix = detect_active_metahuman_prefix(character_name)
    hair_obj = bpy.data.objects.get(f"{prefix}_i2h_hair")
    if hair_obj is None:
        return
    mod = hair_obj.modifiers.get(I2H_GROOM_MOD)
    sids = hair_obj.get("i2h_socket_ids")
    if mod is None or not sids:
        return
    vals = {
        "surface_deform": bool(surface_deform),
        "enable_sim": bool(enable_simulation),
        "show_guides": bool(show_guides),
        "radius_scale": float(radius_scale),
        "bendiness": float(bendiness),
        "damping": float(damping),
    }
    for key, val in vals.items():
        sid = sids.get(key)
        if sid and sid in mod:
            mod[sid] = val
    hair_obj.update_tag()


def update_hair_shader_params(
    character_name: str | None = None,
    melanin: float = 0.60,
    redness: float = 0.18,
    roughness: float = 0.26,
    coat: float = 0.34,
    tint: tuple[float, float, float] = (1.0, 0.94, 0.88),
) -> None:
    prefix = detect_active_metahuman_prefix(character_name)
    mat = bpy.data.materials.get(f"{prefix}_i2h_hair_mat")
    if mat is None or mat.node_tree is None:
        return
    bsdf = mat.node_tree.nodes.get("I2H_PrincipledHair")
    if bsdf is not None:
        for sname, val in (
            ("Melanin", float(melanin)),
            ("Melanin Redness", float(redness)),
            ("Roughness", float(roughness)),
            ("Radial Roughness", min(0.95, float(roughness) * 1.18)),
            ("Coat", float(coat)),
            ("Tint", (tint[0], tint[1], tint[2], 1.0)),
        ):
            if sname in bsdf.inputs:
                bsdf.inputs[sname].default_value = val


def attach_groom_bundle_to_metahuman(
    bundle_dir: Path,
    character_name: str | None = None,
    hide_original_hair: bool = True,
    radius_scale: float = 1.0,
    enable_simulation: bool = True,
    show_guides: bool = False,
    surface_deform: bool = True,
    bendiness: float = 0.14,
    damping: float = 2.4,
) -> dict[str, Any]:
    """Attach an Im2Haircut-generated strand bundle natively to the active MetaHuman in the Blender workspace."""
    manifest_p = bundle_dir / "GroomBundleManifest.json"
    npz_p = bundle_dir / "strands.npz"
    if not manifest_p.is_file() or not npz_p.is_file():
        raise FileNotFoundError(f"GroomBundleManifest.json / strands.npz not found in {bundle_dir}")

    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    data = np.load(npz_p)
    curves_xyz = data["curves_xyz"].astype(np.float32)       # [N, P, 3]
    grp_ids = data["groom_group_id"].astype(np.int32)
    guide_ids = data["groom_guide"].astype(np.int32)
    groom_ids = data["groom_id"].astype(np.int32)
    groom_colors = data["groom_color"].astype(np.float32)    # [N, P, 3]

    N_c, P_c, _ = curves_xyz.shape
    prefix = detect_active_metahuman_prefix(character_name)
    head_obj = bpy.data.objects[f"{prefix}_head_lod0_mesh"]
    bind_surface = _get_surface_for_groom_binding(head_obj)

    # Ensure `rest_position` is authored on both `head_obj` & `bind_surface`
    ensure_surface_rest_position(head_obj)
    if bind_surface != head_obj:
        ensure_surface_rest_position(bind_surface)

    char_col = bpy.data.collections.get(prefix) or (head_obj.users_collection[0] if head_obj.users_collection else bpy.context.scene.collection)
    groom_col_name = f"{prefix}_grooms"
    groom_col = bpy.data.collections.get(groom_col_name)
    if groom_col is None:
        groom_col = bpy.data.collections.new(groom_col_name)
        if groom_col.name not in char_col.children:
            char_col.children.link(groom_col)

    obj_name = f"{prefix}_i2h_hair"
    old_obj = bpy.data.objects.get(obj_name)
    if old_obj is not None:
        old_db = old_obj.data
        bpy.data.objects.remove(old_obj, do_unlink=True)
        if isinstance(old_db, bpy.types.Curves) and old_db.users == 0:
            bpy.data.hair_curves.remove(old_db)

    # Create Blender 5.2 native `Curves` datablock via `add_curves([P_c, ...])`!
    curves_db = bpy.data.hair_curves.new(name=f"{obj_name}_curves")
    curves_db.add_curves([int(P_c)] * int(N_c))
    curves_db.points.foreach_set("position", curves_xyz.reshape(-1).astype(np.float32))

    # Populate MetaHuman / Unreal Groom attributes (`groom_group_id`, `groom_guide`, `groom_id`, `groom_color`)
    for aname, arr in (("groom_group_id", grp_ids), ("groom_guide", guide_ids), ("groom_id", groom_ids)):
        attr = curves_db.attributes.new(name=aname, type="INT", domain="CURVE")
        attr.data.foreach_set("value", arr.ravel())

    col_attr = curves_db.attributes.new(name="groom_color", type="FLOAT_VECTOR", domain="POINT")
    col_attr.data.foreach_set("vector", groom_colors.reshape(-1).astype(np.float32))

    hair_obj = bpy.data.objects.new(obj_name, curves_db)
    groom_col.objects.link(hair_obj)
    hair_obj.matrix_world = Matrix.Identity(4)

    # Compute exact `DiffuseUV` attachment coordinates + parent onto `bind_surface`
    _compute_surface_attachment_uvs(curves_db, bind_surface, UV_MAP_NAME)
    hair_obj.parent = bind_surface
    hair_obj.matrix_parent_inverse = bind_surface.matrix_world.inverted_safe()

    # Build MetaHuman Hair Material matched to reference photo's hair colorimetry
    hc = manifest.get("hair_color", {})
    mat = build_i2h_hair_material(
        mat_name=f"{prefix}_i2h_hair_mat",
        melanin=float(hc.get("melanin", 0.60)),
        redness=float(hc.get("melanin_redness", 0.18)),
        root_rgb=tuple(hc.get("root_srgb", (0.14, 0.09, 0.06))),
        mid_rgb=tuple(hc.get("mid_srgb", (0.28, 0.20, 0.14))),
        tip_rgb=tuple(hc.get("tip_srgb", (0.45, 0.36, 0.25))),
    )
    curves_db.materials.clear()
    curves_db.materials.append(mat)

    proxy_col = _ensure_collision_proxies(prefix, char_col)
    gn, sock_ids = _build_i2h_groom_gn_tree(
        tree_name=f"{obj_name}_GN",
        proxy_collection=proxy_col,
        material=mat,
        radius_scale=radius_scale,
        enable_simulation=enable_simulation,
        show_guides=show_guides,
        surface_deform=surface_deform,
        bendiness=bendiness,
        damping=damping,
    )
    gn_mod = hair_obj.modifiers.new(name=I2H_GROOM_MOD, type="NODES")
    gn_mod.node_group = gn
    hair_obj["i2h_socket_ids"] = sock_ids
    hair_obj["i2h_bundle_dir"] = str(bundle_dir)

    toggle_original_scalp_hair(prefix, hide_original=hide_original_hair)
    if bpy.context.view_layer:
        bpy.context.view_layer.update()

    return {
        "character_prefix": prefix,
        "groom_object": hair_obj.name,
        "bind_surface": bind_surface.name,
        "total_curves": int(N_c),
        "points_per_curve": int(P_c),
        "guides": int(guide_ids.sum()),
        "render_curves": int(N_c - guide_ids.sum()),
    }
