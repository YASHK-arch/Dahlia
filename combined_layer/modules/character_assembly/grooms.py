"""Alembic Groom Importer, Surface Attachment, Proxy Colliders, and XPBD Hair Dynamics.

Imports MetaHuman `.abc` grooms (`hair`, `eyebrows`, `eyelashes`, `beard`, `peach_fuzz`)
as native Blender `CURVES` objects, extracts Unreal Engine Groom attributes (`groom_group_id`,
`groom_guide`, `groom_id`, `groom_color`), binds roots to the Character DNA head/body surface
with sub-millimeter precision (`Deform Curves on Surface`), builds proxy collision meshes,
and wires Blender 5.2's native XPBD `Hair Dynamics` solver per groom physics group.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import bmesh
import bpy
import mathutils
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

from .abctypes import read_ue_groom_attributes
from .constants import (
    COLLIDER_GN_MODIFIER,
    GROOM_GN_MODIFIER,
    UNREAL_TO_BLENDER_SCALE,
    UV_MAP_NAME,
    get_blender_datafiles_nodes_dir,
)
from .manifest import AssemblyComponent, AssemblyManifest, GroomPhysicsSpec, GroomWidthSpec


logger = logging.getLogger(__name__)


def _ensure_dynamics_node_groups() -> tuple[bpy.types.NodeTree | None, bpy.types.NodeTree | None]:
    """Load Blender 5.2's built-in `Hair Dynamics` and `Collider` Geometry Node groups."""
    hair_dyn = bpy.data.node_groups.get("Hair Dynamics")
    collider = bpy.data.node_groups.get("Collider")
    if hair_dyn is not None and collider is not None:
        return hair_dyn, collider

    dyn_blend = get_blender_datafiles_nodes_dir() / "geometry_nodes_dynamics_assets.blend"
    if not dyn_blend.is_file():
        logger.warning(f"Blender 5.2 dynamics asset file not found at {dyn_blend}")
        return hair_dyn, collider

    needed = [name for name in ("Hair Dynamics", "Collider") if bpy.data.node_groups.get(name) is None]
    if needed:
        with bpy.data.libraries.load(str(dyn_blend), link=False) as (src, dst):
            dst.node_groups = [name for name in needed if name in src.node_groups]

    return bpy.data.node_groups.get("Hair Dynamics"), bpy.data.node_groups.get("Collider")


def _get_or_create_subcollection(
    parent_col: bpy.types.Collection,
    col_name: str,
) -> bpy.types.Collection:
    col = bpy.data.collections.get(col_name)
    if col is None:
        col = bpy.data.collections.new(col_name)
    if col.name not in parent_col.children:
        parent_col.children.link(col)
    return col


def ensure_surface_rest_position(surface_obj: bpy.types.Object) -> None:
    """Author `rest_position` POINT attribute on surface mesh from Basis vertices.

    Blender's `GeometryNodeDeformCurvesOnSurface` requires `rest_position` on the
    target surface mesh so curve roots follow both RigLogic Shape Keys and Armature bones.
    """
    if surface_obj.type != "MESH" or not isinstance(surface_obj.data, bpy.types.Mesh):
        return
    mesh: bpy.types.Mesh = surface_obj.data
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
    """Compute exact rest-pose `surface_uv_coordinate` (FLOAT2 on CURVE) via BVHTree + barycentric UV."""
    if surface_obj.type != "MESH" or not isinstance(surface_obj.data, bpy.types.Mesh):
        return False
    mesh: bpy.types.Mesh = surface_obj.data
    uv_layer = mesh.uv_layers.get(uv_map_name) or mesh.uv_layers.active
    if uv_layer is None or len(mesh.polygons) == 0 or len(curves_data.curves) == 0:
        return False

    # Build BVHTree strictly in undeformed Basis object space
    n_verts = len(mesh.vertices)
    raw_co = np.empty(n_verts * 3, dtype=np.float32)
    if mesh.shape_keys and mesh.shape_keys.key_blocks:
        mesh.shape_keys.key_blocks[0].data.foreach_get("co", raw_co)
    else:
        mesh.vertices.foreach_get("co", raw_co)
    verts_list = [Vector(raw_co[i * 3 : i * 3 + 3]) for i in range(n_verts)]
    polys_list = [tuple(p.vertices) for p in mesh.polygons]
    bvh = BVHTree.FromPolygons(verts_list, polys_list, all_triangles=False)

    # Pre-cache polygon loop indices & UVs for fast lookup
    loop_uvs = np.empty(len(mesh.loops) * 2, dtype=np.float32)
    uv_layer.data.foreach_get("uv", loop_uvs)
    loop_uvs_2d = loop_uvs.reshape(-1, 2)

    poly_loop_starts = np.empty(len(mesh.polygons), dtype=np.int32)
    poly_loop_totals = np.empty(len(mesh.polygons), dtype=np.int32)
    mesh.polygons.foreach_get("loop_start", poly_loop_starts)
    mesh.polygons.foreach_get("loop_total", poly_loop_totals)

    loop_vert_idx = np.empty(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", loop_vert_idx)

    # Read curve first-point indices and point positions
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
        p_idx = int(offsets[c_idx])
        root_co = surf_inv @ Vector(pts_3d[p_idx])
        loc, _norm, poly_idx, _dist = bvh.find_nearest(root_co)
        if poly_idx is None or loc is None:
            continue

        l_start = int(poly_loop_starts[poly_idx])
        l_total = int(poly_loop_totals[poly_idx])
        # Fan triangulate polygon (0, k, k+1) and pick best barycentric triangle
        v0_loop = l_start
        v0_co = verts_list[int(loop_vert_idx[v0_loop])]
        uv0 = loop_uvs_2d[v0_loop]

        best_uv = uv0
        best_err = float("inf")
        for k in range(1, l_total - 1):
            vk_loop = l_start + k
            vk1_loop = l_start + k + 1
            vk_co = verts_list[int(loop_vert_idx[vk_loop])]
            vk1_co = verts_list[int(loop_vert_idx[vk1_loop])]
            weights = mathutils.interpolate.poly_3d_calc((v0_co, vk_co, vk1_co), loc)
            # Check how close weights are to inside-triangle (all >= 0)
            neg_err = sum(-w for w in weights if w < 0.0)
            if neg_err < best_err:
                best_err = neg_err
                uvk = loop_uvs_2d[vk_loop]
                uvk1 = loop_uvs_2d[vk1_loop]
                best_uv = weights[0] * uv0 + weights[1] * uvk + weights[2] * uvk1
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


def build_collision_proxies(
    character_name: str,
    char_collection: bpy.types.Collection,
    head_mesh: bpy.types.Object | None,
    body_mesh: bpy.types.Object | None,
    outfit_meshes: list[bpy.types.Object],
    collision_source: str = "BODY_HEAD_OUTFIT",
) -> bpy.types.Collection | None:
    """Create lightweight deforming XPBD collision proxy meshes in `<char>_collision_proxies`."""
    proxy_col_name = f"{character_name}_collision_proxies"
    existing_col = bpy.data.collections.get(proxy_col_name)
    if existing_col is not None:
        for obj in list(existing_col.objects):
            mesh_data = obj.data if obj.type == "MESH" else None
            bpy.data.objects.remove(obj, do_unlink=True)
            if mesh_data and mesh_data.users == 0:
                bpy.data.meshes.remove(mesh_data)

    if collision_source == "NONE":
        return None

    _hair_dyn_ng, collider_ng = _ensure_dynamics_node_groups()
    if collider_ng is None:
        return None

    proxy_col = _get_or_create_subcollection(char_collection, proxy_col_name)

    sources: list[tuple[str, bpy.types.Object, float]] = []
    if head_mesh is not None:
        # Keep head collider undecimated so forehead bangs & side wisps never get pushed off by coarse facets
        lod1_head = bpy.data.objects.get(f"{character_name}_head_lod1_mesh") or head_mesh
        sources.append(("head_collider", lod1_head, 1.0))

    if collision_source in {"BODY_HEAD", "BODY_HEAD_OUTFIT"} and body_mesh is not None:
        lod2_body = bpy.data.objects.get(f"{character_name}_body_lod2_mesh") or body_mesh
        ratio = 1.0 if lod2_body != body_mesh else 0.18
        sources.append(("body_collider", lod2_body, ratio))

    if collision_source == "BODY_HEAD_OUTFIT":
        for idx, out_obj in enumerate(outfit_meshes):
            if out_obj.type == "MESH":
                sources.append((f"outfit_{idx}_collider", out_obj, 0.25))

    # Build a shared GeometryNodeTree wrapper that runs Blender 5.2's `Collider` group
    wrapper_name = "CA_XPBD_Collider_Wrapper"
    old_wrapper = bpy.data.node_groups.get(wrapper_name)
    if old_wrapper is not None:
        bpy.data.node_groups.remove(old_wrapper)
    wrapper_ng = bpy.data.node_groups.new(wrapper_name, "GeometryNodeTree")
    # Dedent wrapper construction now that wrapper_ng is always freshly created
    in_sock = wrapper_ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    margin_sock = wrapper_ng.interface.new_socket("Margin", in_out="INPUT", socket_type="NodeSocketFloat")
    margin_sock.default_value = 0.0004
    fric_sock = wrapper_ng.interface.new_socket("Friction", in_out="INPUT", socket_type="NodeSocketFloat")
    fric_sock.default_value = 0.18
    wrapper_ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")

    n_in = wrapper_ng.nodes.new("NodeGroupInput")
    n_in.location = (-300, 0)
    n_col = wrapper_ng.nodes.new("GeometryNodeGroup")
    n_col.node_tree = collider_ng
    n_col.location = (0, 0)
    if "Deforming" in n_col.inputs:
        n_col.inputs["Deforming"].default_value = True
    if "Edge Contacts" in n_col.inputs:
        n_col.inputs["Edge Contacts"].default_value = False
    n_out = wrapper_ng.nodes.new("NodeGroupOutput")
    n_out.location = (300, 0)

    wrapper_ng.links.new(n_in.outputs[in_sock.identifier], n_col.inputs["Geometry"])
    if "Margin" in n_col.inputs:
        wrapper_ng.links.new(n_in.outputs[margin_sock.identifier], n_col.inputs["Margin"])
    if "Friction" in n_col.inputs:
        wrapper_ng.links.new(n_in.outputs[fric_sock.identifier], n_col.inputs["Friction"])
    wrapper_ng.links.new(n_col.outputs["Geometry"], n_out.inputs["Geometry"])

    for suffix, src_obj, decimate_ratio in sources:
        proxy_mesh = src_obj.data.copy()
        proxy_mesh.name = f"{character_name}_{suffix}_mesh"
        # Strip materials and shape keys on collider copy for speed if body/outfit
        proxy_mesh.materials.clear()
        if proxy_mesh.shape_keys and "head" not in suffix:
            proxy_obj_tmp = bpy.data.objects.new(f"{character_name}_{suffix}", proxy_mesh)
        else:
            proxy_obj_tmp = bpy.data.objects.new(f"{character_name}_{suffix}", proxy_mesh)

        proxy_obj = proxy_obj_tmp
        proxy_obj.matrix_world = src_obj.matrix_world.copy()
        proxy_obj.parent = src_obj.parent
        proxy_obj.matrix_parent_inverse = src_obj.matrix_parent_inverse.copy()
        proxy_col.objects.link(proxy_obj)

        # Copy Armature modifiers from source mesh so collider follows rig pose!
        for mod in src_obj.modifiers:
            if mod.type == "ARMATURE" and mod.object is not None:
                arm_mod = proxy_obj.modifiers.new(name=mod.name, type="ARMATURE")
                arm_mod.object = mod.object
                arm_mod.use_vertex_groups = mod.use_vertex_groups

        # For head_collider: remove interior eye/mouth bags or decimate cleanly if no shape keys
        if decimate_ratio < 0.99 and not proxy_mesh.shape_keys:
            bm = bmesh.new()
            bm.from_mesh(proxy_mesh)
            if hasattr(bmesh.ops, "dissolve_degenerate"):
                bmesh.ops.dissolve_degenerate(bm, dist=1e-5, edges=bm.edges)
            bm.to_mesh(proxy_mesh)
            bm.free()
            dec_mod = proxy_obj.modifiers.new(name="CA_DecimateProxy", type="DECIMATE")
            dec_mod.ratio = decimate_ratio

        # Add XPBD Collider Geometry Nodes modifier
        gn_mod = proxy_obj.modifiers.new(name=COLLIDER_GN_MODIFIER, type="NODES")
        gn_mod.node_group = wrapper_ng

        # Hide collider proxy from viewport & renders while keeping it evaluable for Collection Effector!
        proxy_obj.display_type = "WIRE"
        proxy_obj.hide_render = True
        proxy_obj.visible_camera = False
        proxy_obj.visible_diffuse = False
        proxy_obj.visible_glossy = False
        proxy_obj.visible_transmission = False
        proxy_obj.visible_shadow = False
        proxy_obj["ca_is_collision_proxy"] = True

    # Hide proxy collection in viewport/render outliner eye while keeping view_layer enabled so GN Collection Info reads it
    proxy_col.hide_render = True
    for obj in proxy_col.objects:
        obj.hide_set(True)

    return proxy_col


def _map_ue_physics_to_xpbd(phys: GroomPhysicsSpec) -> dict[str, Any]:
    """Translate Unreal Engine Niagara Groom physics parameters to Blender 5.2 XPBD Hair Dynamics."""
    substeps = max(6, min(24, phys.sub_steps))
    constraint_steps = max(8, min(24, phys.iteration_count * 3))
    # Blender 5.2 Hair Dynamics Bendiness uses a logarithmic compliance curve where ~0.12..0.22
    # preserves styled fringe/curl memory while allowing natural secondary motion & sway.
    bendiness = max(0.05, min(0.35, 0.24 / (1.0 + phys.bend_stiffness * 75.0)))
    root_bendiness = max(0.02, min(0.12, bendiness * 0.28))
    linear_damping = max(0.5, min(15.0, 1.2 + phys.air_drag * 10.0))
    angular_damping = max(0.5, min(15.0, 1.8 + phys.bend_damping * 350.0))
    gx, gy, gz = phys.gravity_cm_s2
    gravity_m = (gx * UNREAL_TO_BLENDER_SCALE, -gy * UNREAL_TO_BLENDER_SCALE, gz * UNREAL_TO_BLENDER_SCALE)
    return {
        "substeps": substeps,
        "constraint_steps": constraint_steps,
        "bendiness": bendiness,
        "root_bendiness": root_bendiness,
        "linear_damping": linear_damping,
        "angular_damping": angular_damping,
        "gravity": gravity_m,
    }


def _build_groom_geometry_nodes_tree(
    tree_name: str,
    comp: AssemblyComponent,
    proxy_collection: bpy.types.Collection | None,
    material: bpy.types.Material | None = None,
) -> tuple[bpy.types.NodeTree, dict[str, str]]:
    """Build per-groom Geometry Nodes modifier graph:
    1. Filter out invisible UE guide curves (`groom_guide == 1`)
    2. Set physical root-to-tip curve radius from manifest `width`, `root_scale`, `tip_scale`
    3. Deform Curves on Surface (tracks facial expressions + head rig)
    4. Optional per-group XPBD `Hair Dynamics` simulation + Proxy Collision Collection!
    """
    old_ng = bpy.data.node_groups.get(tree_name)
    if old_ng is not None:
        bpy.data.node_groups.remove(old_ng)

    ng = bpy.data.node_groups.new(tree_name, "GeometryNodeTree")
    hair_dyn_ng, _ = _ensure_dynamics_node_groups()

    # Determine default width & physics from manifest
    w_spec = comp.groom or GroomWidthSpec()
    sim_group_ids = [gg.group_id for gg in comp.groom_groups if gg.physics.simulate]
    has_sim_default = len(sim_group_ids) > 0
    primary_phys = next(
        (gg.physics for gg in comp.groom_groups if gg.physics.simulate),
        comp.groom_groups[0].physics if comp.groom_groups else GroomPhysicsSpec(),
    )
    xpbd = _map_ue_physics_to_xpbd(primary_phys)

    # Interface Sockets (exposed in Blender's Modifier UI & Character Assembly N-panel!)
    s_geo_in = ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    s_deform = ng.interface.new_socket("Surface Deform", in_out="INPUT", socket_type="NodeSocketBool")
    s_deform.default_value = True
    s_enable_sim = ng.interface.new_socket("Enable Simulation", in_out="INPUT", socket_type="NodeSocketBool")
    s_enable_sim.default_value = has_sim_default
    s_sim_all = ng.interface.new_socket("Simulate All Groups", in_out="INPUT", socket_type="NodeSocketBool")
    s_sim_all.default_value = not has_sim_default
    s_radius_scale = ng.interface.new_socket("Radius Scale", in_out="INPUT", socket_type="NodeSocketFloat")
    s_radius_scale.default_value = 1.0
    s_radius_scale.min_value = 0.05
    s_radius_scale.max_value = 10.0
    s_substeps = ng.interface.new_socket("Substeps", in_out="INPUT", socket_type="NodeSocketInt")
    s_substeps.default_value = xpbd["substeps"]
    s_substeps.min_value = 1
    s_substeps.max_value = 32
    s_csteps = ng.interface.new_socket("Constraint Steps", in_out="INPUT", socket_type="NodeSocketInt")
    s_csteps.default_value = xpbd["constraint_steps"]
    s_csteps.min_value = 1
    s_csteps.max_value = 32
    s_bend = ng.interface.new_socket("Bendiness", in_out="INPUT", socket_type="NodeSocketFloat")
    s_bend.default_value = xpbd["bendiness"]
    s_bend.min_value = 0.0
    s_bend.max_value = 1.0
    s_damping = ng.interface.new_socket("Damping", in_out="INPUT", socket_type="NodeSocketFloat")
    s_damping.default_value = xpbd["linear_damping"]
    s_damping.min_value = 0.0
    s_damping.max_value = 30.0
    s_colliders = ng.interface.new_socket("Collision Collection", in_out="INPUT", socket_type="NodeSocketCollection")
    if proxy_collection is not None:
        s_colliders.default_value = proxy_collection

    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")

    sock_ids = {
        "surface_deform": s_deform.identifier,
        "enable_sim": s_enable_sim.identifier,
        "sim_all": s_sim_all.identifier,
        "radius_scale": s_radius_scale.identifier,
        "substeps": s_substeps.identifier,
        "constraint_steps": s_csteps.identifier,
        "bendiness": s_bend.identifier,
        "damping": s_damping.identifier,
        "colliders": s_colliders.identifier,
    }

    n_in = ng.nodes.new("NodeGroupInput")
    n_in.location = (-1300, 0)

    # Step 1: Delete invisible UE simulation guide curves (`groom_guide == 1`)
    guide_attr = ng.nodes.new("GeometryNodeInputNamedAttribute")
    guide_attr.data_type = "INT"
    guide_attr.inputs["Name"].default_value = "groom_guide"
    guide_attr.location = (-1100, -240)

    is_guide = ng.nodes.new("FunctionNodeCompare")
    is_guide.data_type = "INT"
    is_guide.operation = "EQUAL"
    is_guide.inputs["B"].default_value = 1
    is_guide.location = (-920, -240)
    ng.links.new(guide_attr.outputs["Attribute"], is_guide.inputs["A"])

    del_guides = ng.nodes.new("GeometryNodeDeleteGeometry")
    del_guides.domain = "CURVE"
    del_guides.location = (-740, 60)
    ng.links.new(n_in.outputs[s_geo_in.identifier], del_guides.inputs["Geometry"])
    ng.links.new(is_guide.outputs["Result"], del_guides.inputs["Selection"])

    # Step 2: Set Hair Curve Radius Profile from manifest width (cm -> m radius = width * 0.005)
    base_radius_m = max(1e-5, w_spec.width * 0.005)
    sp_param = ng.nodes.new("GeometryNodeSplineParameter")
    sp_param.location = (-740, -260)

    taper_mix = ng.nodes.new("ShaderNodeMix")
    taper_mix.data_type = "FLOAT"
    taper_mix.location = (-540, -260)
    taper_mix.inputs["A"].default_value = base_radius_m * w_spec.root_scale
    taper_mix.inputs["B"].default_value = base_radius_m * w_spec.tip_scale
    ng.links.new(sp_param.outputs["Factor"], taper_mix.inputs["Factor"])

    rad_mul = ng.nodes.new("ShaderNodeMath")
    rad_mul.operation = "MULTIPLY"
    rad_mul.location = (-360, -260)
    ng.links.new(taper_mix.outputs["Result"], rad_mul.inputs[0])
    ng.links.new(n_in.outputs[s_radius_scale.identifier], rad_mul.inputs[1])

    set_rad = ng.nodes.new("GeometryNodeSetCurveRadius")
    set_rad.location = (-180, 60)
    rad_geo_in = set_rad.inputs.get("Curves") or set_rad.inputs.get("Geometry") or set_rad.inputs[0]
    rad_geo_out = set_rad.outputs.get("Curves") or set_rad.outputs.get("Geometry") or set_rad.outputs[0]
    ng.links.new(del_guides.outputs["Geometry"], rad_geo_in)
    ng.links.new(rad_mul.outputs["Value"], set_rad.inputs["Radius"])

    # Step 3: Deform Curves on Surface (optional toggle via Switch)
    deform_node = ng.nodes.new("GeometryNodeDeformCurvesOnSurface")
    deform_node.location = (40, -80)
    def_geo_in = deform_node.inputs.get("Curves") or deform_node.inputs.get("Geometry") or deform_node.inputs[0]
    def_geo_out = deform_node.outputs.get("Curves") or deform_node.outputs.get("Geometry") or deform_node.outputs[0]
    ng.links.new(rad_geo_out, def_geo_in)

    sw_deform = ng.nodes.new("GeometryNodeSwitch")
    sw_deform.input_type = "GEOMETRY"
    sw_deform.location = (240, 60)
    ng.links.new(n_in.outputs[s_deform.identifier], sw_deform.inputs["Switch"])
    ng.links.new(rad_geo_out, sw_deform.inputs["False"])
    ng.links.new(def_geo_out, sw_deform.inputs["True"])

    current_geo_sock = sw_deform.outputs["Output"]

    # Step 4: XPBD Hair Dynamics (selective per-group or full groom!)
    if hair_dyn_ng is not None:
        # Build selection for simulated groups: `Simulate All Groups OR (groom_group_id in sim_group_ids)`
        grp_attr = ng.nodes.new("GeometryNodeInputNamedAttribute")
        grp_attr.data_type = "INT"
        grp_attr.inputs["Name"].default_value = "groom_group_id"
        grp_attr.location = (240, -300)

        sim_sel_sock = None
        for gid in sim_group_ids:
            cmp_g = ng.nodes.new("FunctionNodeCompare")
            cmp_g.data_type = "INT"
            cmp_g.operation = "EQUAL"
            cmp_g.inputs["B"].default_value = int(gid)
            cmp_g.location = (440, -300 - gid * 140)
            ng.links.new(grp_attr.outputs["Attribute"], cmp_g.inputs["A"])
            if sim_sel_sock is None:
                sim_sel_sock = cmp_g.outputs["Result"]
            else:
                or_node = ng.nodes.new("FunctionNodeBooleanMath")
                or_node.operation = "OR"
                or_node.location = (600, -300)
                ng.links.new(sim_sel_sock, or_node.inputs[0])
                ng.links.new(cmp_g.outputs["Result"], or_node.inputs[1])
                sim_sel_sock = or_node.outputs["Boolean"]

        if sim_sel_sock is not None:
            final_sel = ng.nodes.new("FunctionNodeBooleanMath")
            final_sel.operation = "OR"
            final_sel.location = (620, -180)
            ng.links.new(n_in.outputs[s_sim_all.identifier], final_sel.inputs[0])
            ng.links.new(sim_sel_sock, final_sel.inputs[1])
            sel_sock = final_sel.outputs["Boolean"]
        else:
            sel_sock = n_in.outputs[s_sim_all.identifier]

        sep_sim = ng.nodes.new("GeometryNodeSeparateGeometry")
        sep_sim.domain = "CURVE"
        sep_sim.location = (540, 20)
        ng.links.new(current_geo_sock, sep_sim.inputs["Geometry"])
        ng.links.new(sel_sock, sep_sim.inputs["Selection"])

        hd_node = ng.nodes.new("GeometryNodeGroup")
        hd_node.node_tree = hair_dyn_ng
        hd_node.name = "CA_XPBD_HairDynamics"
        hd_node.location = (780, -80)

        ng.links.new(sep_sim.outputs["Selection"], hd_node.inputs["Hair"])
        ng.links.new(n_in.outputs[s_substeps.identifier], hd_node.inputs["Substeps"])
        ng.links.new(n_in.outputs[s_csteps.identifier], hd_node.inputs["Constraint Steps"])
        ng.links.new(n_in.outputs[s_bend.identifier], hd_node.inputs["Bendiness"])
        if "Root Bendiness" in hd_node.inputs:
            hd_node.inputs["Root Bendiness"].default_value = xpbd["root_bendiness"]
        if "Linear" in hd_node.inputs:
            ng.links.new(n_in.outputs[s_damping.identifier], hd_node.inputs["Linear"])
        if "Angular" in hd_node.inputs:
            hd_node.inputs["Angular"].default_value = xpbd["angular_damping"]
        if "Effectors Collection" in hd_node.inputs:
            ng.links.new(n_in.outputs[s_colliders.identifier], hd_node.inputs["Effectors Collection"])

        # Set vector Gravity socket explicitly by checking type == 'VECTOR'
        for inp in hd_node.inputs:
            if inp.name == "Gravity" and inp.type == "VECTOR":
                inp.default_value = xpbd["gravity"]
            elif inp.name == "Gravity" and inp.type == "BOOLEAN":
                inp.default_value = True

        join_sim = ng.nodes.new("GeometryNodeJoinGeometry")
        join_sim.location = (1040, 40)
        ng.links.new(sep_sim.outputs["Inverted"], join_sim.inputs["Geometry"])
        ng.links.new(hd_node.outputs["Hair"], join_sim.inputs["Geometry"])

        sw_sim = ng.nodes.new("GeometryNodeSwitch")
        sw_sim.input_type = "GEOMETRY"
        sw_sim.location = (1240, 120)
        ng.links.new(n_in.outputs[s_enable_sim.identifier], sw_sim.inputs["Switch"])
        ng.links.new(current_geo_sock, sw_sim.inputs["False"])
        ng.links.new(join_sim.outputs["Geometry"], sw_sim.inputs["True"])
        current_geo_sock = sw_sim.outputs["Output"]

    # Step 5: Re-assign material on output geometry if present so joined XPBD curves retain hair shader
    if material is not None:
        set_mat = ng.nodes.new("GeometryNodeSetMaterial")
        set_mat.location = (1380, 120)
        set_mat.inputs["Material"].default_value = material
        ng.links.new(current_geo_sock, set_mat.inputs["Geometry"])
        current_geo_sock = set_mat.outputs["Geometry"]

    n_out = ng.nodes.new("NodeGroupOutput")
    n_out.location = (1580, 120)
    ng.links.new(current_geo_sock, n_out.inputs["Geometry"])

    return ng, sock_ids


def import_manifest_grooms(
    manifest: AssemblyManifest,
    char_collection: bpy.types.Collection,
    built_materials: dict[str, bpy.types.Material],
    head_mesh: bpy.types.Object | None,
    body_mesh: bpy.types.Object | None,
    proxy_collection: bpy.types.Collection | None,
) -> list[bpy.types.Object]:
    """Import all Alembic grooms from the manifest, align to scalp, bind surface UVs, and configure XPBD."""
    char_name = manifest.name
    groom_col_name = f"{char_name}_grooms"
    existing_col = bpy.data.collections.get(groom_col_name)
    if existing_col is not None:
        for obj in list(existing_col.objects):
            curves_db = obj.data
            bpy.data.objects.remove(obj, do_unlink=True)
            if isinstance(curves_db, bpy.types.Curves) and curves_db.users == 0:
                bpy.data.hair_curves.remove(curves_db)

    groom_components = manifest.groom_components
    if not groom_components:
        return []

    if head_mesh is not None:
        ensure_surface_rest_position(head_mesh)
    if body_mesh is not None:
        ensure_surface_rest_position(body_mesh)

    groom_col = _get_or_create_subcollection(char_collection, groom_col_name)
    imported_grooms: list[bpy.types.Object] = []

    for comp in groom_components:
        if comp.abs_path is None or not comp.abs_path.is_file():
            logger.warning(f"Skipping missing groom Alembic: {comp.rel_path}")
            continue

        before_objs = set(bpy.data.objects.keys())
        res = bpy.ops.wm.alembic_import(
            filepath=str(comp.abs_path),
            scale=1.0,
            set_frame_range=False,
            is_sequence=False,
            as_background_job=False,
        )
        if "FINISHED" not in res:
            logger.warning(f"Alembic import failed for {comp.abs_path}: {res}")
            continue

        new_names = sorted(set(bpy.data.objects.keys()) - before_objs)
        for idx, raw_name in enumerate(new_names):
            obj = bpy.data.objects[raw_name]
            if obj.type != "CURVES" or not isinstance(obj.data, bpy.types.Curves):
                continue

            suffix = comp.name if idx == 0 else f"{comp.name}_{idx}"
            clean_name = f"{char_name}_{suffix}"
            obj.name = clean_name
            obj.data.name = f"{clean_name}_curves"

            # Remove MeshSequenceCache modifiers if any were attached so rest coordinates stay static
            for mod in list(obj.modifiers):
                if mod.type == "MESH_SEQUENCE_CACHE":
                    obj.modifiers.remove(mod)

            curves: bpy.types.Curves = obj.data
            n_curves = len(curves.curves)
            n_points = len(curves.points)

            # Transform Alembic coordinates (x_abc, y_abc, z_abc) -> Blender Z-up meters (0.01*x, -0.01*z, -0.01*y)
            pts_raw = np.empty(n_points * 3, dtype=np.float32)
            curves.points.foreach_get("position", pts_raw)
            pts_3d = pts_raw.reshape(-1, 3)

            pts_blender = np.empty_like(pts_3d)
            pts_blender[:, 0] = pts_3d[:, 0] * UNREAL_TO_BLENDER_SCALE
            pts_blender[:, 1] = -pts_3d[:, 2] * UNREAL_TO_BLENDER_SCALE
            pts_blender[:, 2] = -pts_3d[:, 1] * UNREAL_TO_BLENDER_SCALE
            curves.points.foreach_set("position", pts_blender.ravel())

            # Reset object transform to clean Identity
            obj.matrix_world = Matrix.Identity(4)

            # Extract UE Groom Ogawa attributes (groom_group_id, groom_guide, groom_id, groom_color)
            ue_attrs = read_ue_groom_attributes(comp.abs_path, n_curves, n_points)
            for attr_name in ("groom_group_id", "groom_guide", "groom_id"):
                if attr_name in ue_attrs:
                    arr = ue_attrs[attr_name]
                    attr = curves.attributes.get(attr_name)
                    if attr is None:
                        attr = curves.attributes.new(name=attr_name, type="INT", domain="CURVE")
                    attr.data.foreach_set("value", arr.ravel())

            if "groom_color" in ue_attrs:
                col_arr = ue_attrs["groom_color"]
                domain = "POINT" if len(col_arr) == n_points else "CURVE"
                attr = curves.attributes.get("groom_color")
                if attr is None:
                    attr = curves.attributes.new(name="groom_color", type="FLOAT_VECTOR", domain=domain)
                attr.data.foreach_set("vector", col_arr.ravel())

            # Attach to target DNA surface (`head_lod0_mesh` or `body_lod0_mesh`)
            target_surface = body_mesh if comp.attach_to == "body" and body_mesh is not None else head_mesh
            if target_surface is not None:
                _compute_surface_attachment_uvs(curves, target_surface, UV_MAP_NAME)
                obj.parent = target_surface
                obj.matrix_parent_inverse = target_surface.matrix_world.inverted_safe()

            # Assign groom hair material
            curves.materials.clear()
            assigned_mat = None
            for mref in comp.materials:
                if mref.mat_name in built_materials:
                    assigned_mat = built_materials[mref.mat_name]
                    break
            if assigned_mat is not None:
                curves.materials.append(assigned_mat)

            # Build & attach CA_GroomAssembly Geometry Nodes modifier (Deform + Radius + XPBD Physics)
            ng, sock_ids = _build_groom_geometry_nodes_tree(
                tree_name=f"{clean_name}_GN",
                comp=comp,
                proxy_collection=proxy_collection,
                material=assigned_mat,
            )
            gn_mod = obj.modifiers.new(name=GROOM_GN_MODIFIER, type="NODES")
            gn_mod.node_group = ng
            obj["ca_groom_socket_ids"] = sock_ids
            obj["ca_groom_role"] = comp.name

            # Move exclusively into `<char>_grooms` collection
            for c in list(obj.users_collection):
                c.objects.unlink(obj)
            groom_col.objects.link(obj)
            obj.hide_set(not comp.visible)
            obj.hide_render = not comp.visible

            imported_grooms.append(obj)
            logger.info(
                f"Assembled groom '{clean_name}': {n_curves} curves ({n_points} pts), "
                f"sim_groups={[gg.group_id for gg in comp.groom_groups if gg.physics.simulate]}"
            )

    return imported_grooms
