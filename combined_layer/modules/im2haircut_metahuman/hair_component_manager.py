"""Blender 5.2+/5.3 Hybrid MetaHuman Hair Component Manager, Multi-Axis Visualizer & Inheritance Engine.

Connects live Blender scenes (including duplicated scenes like `Scene 3.5` with suffixed
MetaHuman names) to the ML component analyzer and baseline-inheriting Hybrid Im2Haircut CUDA
solver while guaranteeing 100% inheritance of original MetaHuman materials, `DiffuseUV` surface
binding, Character DNA rigs, and XPBD `Hair Dynamics`.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import bpy
import mathutils
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree
import numpy as np

from ...bridge.dependency_manager import (
    resolve_engine_script,
    resolve_output_dir,
    resolve_pytorch_python,
    resolve_repo_root,
)
from .groom_attacher import UV_MAP_NAME, ensure_surface_rest_position

HIGHLIGHT_MAT_NAME = "I2H_ComponentHighlight_Mat"

COMPONENT_PALETTE_RGB: tuple[tuple[float, float, float], ...] = (
    (0.96, 0.26, 0.21),
    (0.13, 0.59, 0.95),
    (0.30, 0.69, 0.31),
    (1.00, 0.76, 0.03),
    (0.61, 0.15, 0.69),
    (0.00, 0.74, 0.83),
    (1.00, 0.44, 0.26),
    (0.91, 0.12, 0.39),
    (0.55, 0.76, 0.29),
    (0.47, 0.33, 0.28),
    (0.38, 0.49, 0.55),
    (0.99, 0.85, 0.21),
)


def find_scene_metahuman_objects(
    scene: bpy.types.Scene | None = None,
    preferred_hair_name: str | None = None,
) -> dict[str, bpy.types.Object | None]:
    """Scene-aware discovery of active MetaHuman hair, head, bind surface proxy, eyes, body, and camera."""
    sc = scene or bpy.context.scene
    objs = list(sc.objects) if sc is not None else list(bpy.data.objects)

    hair_obj: bpy.types.Object | None = None
    if preferred_hair_name:
        cand = bpy.data.objects.get(preferred_hair_name)
        if cand is not None and cand in objs:
            hair_obj = cand

    if hair_obj is None:
        # Prefer native MetaHuman CURVES scalp hair (excluding eyebrows, eyelashes, backup copies)
        for o in objs:
            nl = o.name.lower()
            if (
                o.type == "CURVES"
                and "hair" in nl
                and "eyebrow" not in nl
                and "eyelash" not in nl
                and "backup" not in nl
                and not o.hide_render
            ):
                hair_obj = o
                break
    if hair_obj is None:
        for o in objs:
            nl = o.name.lower()
            if o.type in ("CURVES", "MESH") and "hair" in nl and "eyebrow" not in nl and "eyelash" not in nl and "backup" not in nl:
                hair_obj = o
                break

    head_obj = next((o for o in objs if o.type == "MESH" and "_head_lod0_mesh" in o.name), None)
    if head_obj is None and hair_obj is not None and hair_obj.parent is not None and hair_obj.parent.type == "MESH":
        head_obj = hair_obj.parent

    bind_surface: bpy.types.Object | None = None
    if hair_obj is not None and hair_obj.type == "CURVES" and getattr(hair_obj.data, "surface", None) is not None:
        bind_surface = hair_obj.data.surface
    if bind_surface is None:
        bind_surface = next((o for o in objs if o.type == "MESH" and "GroomSurfaceProxy" in o.name), None) or head_obj

    body_obj = next((o for o in objs if o.type == "MESH" and "_body_lod0_mesh" in o.name), None)
    eye_l_obj = next((o for o in objs if o.type == "MESH" and "_eyeLeft_lod0_mesh" in o.name), None)
    eye_r_obj = next((o for o in objs if o.type == "MESH" and "_eyeRight_lod0_mesh" in o.name), None)
    head_rig = next((o for o in objs if o.type == "ARMATURE" and "_head_rig" in o.name), None)

    return {
        "hair": hair_obj,
        "head": head_obj,
        "bind_surface": bind_surface,
        "body": body_obj,
        "eye_l": eye_l_obj,
        "eye_r": eye_r_obj,
        "head_rig": head_rig,
        "camera": sc.camera if sc is not None else None,
    }


def _get_original_hair_material(hair_obj: bpy.types.Object) -> bpy.types.Material | None:
    """Resolve the true inherited MetaHuman material (ignoring any temporary highlight overlay)."""
    saved_name = hair_obj.get("i2h_original_material")
    if saved_name:
        mat = bpy.data.materials.get(str(saved_name))
        if mat is not None:
            return mat
    if hair_obj.data and hasattr(hair_obj.data, "materials"):
        for mat in hair_obj.data.materials:
            if mat is not None and mat.name != HIGHLIGHT_MAT_NAME:
                hair_obj["i2h_original_material"] = mat.name
                return mat
    # Also inspect Set Material node inside Geometry Nodes modifier
    for mod in hair_obj.modifiers:
        if mod.type == "NODES" and mod.node_group:
            for node in mod.node_group.nodes:
                if node.type == "SET_MATERIAL":
                    m = node.inputs["Material"].default_value
                    if m is not None and m.name != HIGHLIGHT_MAT_NAME:
                        hair_obj["i2h_original_material"] = m.name
                        return m
    return None


def inspect_hair_object(
    scene: bpy.types.Scene | None = None,
    hair_name: str | None = None,
) -> dict[str, Any]:
    """Inspect imported MetaHuman hair object's materials, modifiers, surface binding, and attributes."""
    found = find_scene_metahuman_objects(scene, hair_name)
    hair_obj = found["hair"]
    if hair_obj is None:
        raise RuntimeError("No MetaHuman hair object found in active scene.")

    orig_mat = _get_original_hair_material(hair_obj)
    mat_meta: dict[str, Any] = {
        "groom_object": hair_obj.name,
        "object_type": hair_obj.type,
        "material_name": orig_mat.name if orig_mat else "None",
        "melanin": None,
        "melanin_redness": None,
        "roughness": None,
        "coat": None,
        "has_cycles_hair_bsdf": False,
        "has_eevee_bsdf": False,
        "modifiers": [m.name for m in hair_obj.modifiers],
        "parent": hair_obj.parent.name if hair_obj.parent else None,
        "surface": hair_obj.data.surface.name if (hair_obj.type == "CURVES" and hair_obj.data.surface) else None,
        "surface_uv_map": hair_obj.data.surface_uv_map if hair_obj.type == "CURVES" else None,
    }

    if orig_mat is not None and orig_mat.node_tree is not None:
        for node in orig_mat.node_tree.nodes:
            if node.type == "BSDF_HAIR_PRINCIPLED":
                mat_meta["has_cycles_hair_bsdf"] = True
                for key, sock in (
                    ("melanin", "Melanin"),
                    ("melanin_redness", "Melanin Redness"),
                    ("roughness", "Roughness"),
                    ("coat", "Coat"),
                ):
                    if sock in node.inputs and not node.inputs[sock].is_linked:
                        mat_meta[key] = round(float(node.inputs[sock].default_value), 4)
            elif node.type == "BSDF_PRINCIPLED":
                mat_meta["has_eevee_bsdf"] = True

    if hair_obj.type == "CURVES":
        mat_meta["curve_count"] = len(hair_obj.data.curves)
        mat_meta["point_count"] = len(hair_obj.data.points)
        mat_meta["attributes"] = [a.name for a in hair_obj.data.attributes]
    elif hair_obj.type == "MESH":
        mat_meta["vertex_count"] = len(hair_obj.data.vertices)
        mat_meta["face_count"] = len(hair_obj.data.polygons)

    return mat_meta


def _compute_rigid_procrustes(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute rigid rotation R [3,3] and translation t [3] minimizing ||(src @ R.T + t) - dst||^2."""
    c_src = src.mean(axis=0)
    c_dst = dst.mean(axis=0)
    a = src - c_src[None, :]
    b = dst - c_dst[None, :]
    H = a.T @ b
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1.0
        R = Vt.T @ U.T
    t = c_dst - (R @ c_src)
    return R.astype(np.float32), t.astype(np.float32)


def _extract_blender_camera_matrices(
    cam_obj: bpy.types.Object | None,
) -> dict[str, Any]:
    """Extract camera-space `(R_w2c, cam_pos, focal_mm, sensor_w_mm)` matching `hybrid_hair_solver`."""
    if cam_obj is None or cam_obj.type != "CAMERA":
        return {}
    mw = cam_obj.matrix_world
    cam_pos = np.array(mw.translation, dtype=np.float32)
    # In Blender camera local space: +X = right, +Y = up, -Z = forward; image-down is -Y!
    right = np.array(mw.to_3x3() @ Vector((1.0, 0.0, 0.0)), dtype=np.float32)
    up = np.array(mw.to_3x3() @ Vector((0.0, 1.0, 0.0)), dtype=np.float32)
    fwd = np.array(mw.to_3x3() @ Vector((0.0, 0.0, -1.0)), dtype=np.float32)
    right /= np.linalg.norm(right) + 1e-8
    up /= np.linalg.norm(up) + 1e-8
    fwd /= np.linalg.norm(fwd) + 1e-8
    R_w2c = np.stack([right, -up, fwd], axis=0).astype(np.float32)
    return {
        "scene_cam_R_w2c": R_w2c,
        "scene_cam_pos": cam_pos,
        "scene_cam_focal_mm": np.float32(cam_obj.data.lens),
        "scene_cam_sensor_w_mm": np.float32(cam_obj.data.sensor_width),
        "scene_cam_sensor_h_mm": np.float32(cam_obj.data.sensor_height),
        "scene_cam_sensor_fit": np.array(str(cam_obj.data.sensor_fit)),
        "scene_cam_shift_x": np.float32(cam_obj.data.shift_x),
        "scene_cam_shift_y": np.float32(cam_obj.data.shift_y),
    }


def export_scene_hair_and_metahuman(
    work_dir: Path,
    scene: bpy.types.Scene | None = None,
    hair_name: str | None = None,
) -> dict[str, Path]:
    """Export active scene's MetaHuman rest/posed geometry + base groom curves into `work_dir`."""
    work_dir.mkdir(parents=True, exist_ok=True)
    sc = scene or bpy.context.scene
    found = find_scene_metahuman_objects(sc, hair_name)
    hair_obj = found["hair"]
    bind_surf = found["bind_surface"]
    head_obj = found["head"] or bind_surf
    body_obj = found["body"]
    eye_l_obj = found["eye_l"]
    eye_r_obj = found["eye_r"]
    cam_obj = found["camera"]

    if hair_obj is None or bind_surf is None:
        raise RuntimeError("Could not find both MetaHuman hair object and head/proxy surface in active scene.")

    dg = bpy.context.evaluated_depsgraph_get()

    # 1. REST head/proxy vertices & normals
    rest_mesh = bind_surf.data
    n_v = len(rest_mesh.vertices)
    hv_rest = np.empty(n_v * 3, dtype=np.float32)
    if rest_mesh.shape_keys and rest_mesh.shape_keys.key_blocks:
        rest_mesh.shape_keys.key_blocks[0].data.foreach_get("co", hv_rest)
    else:
        rest_mesh.vertices.foreach_get("co", hv_rest)
    hv_rest = hv_rest.reshape(-1, 3)

    hn_rest = np.empty(n_v * 3, dtype=np.float32)
    rest_mesh.vertices.foreach_get("normal", hn_rest)
    hn_rest = hn_rest.reshape(-1, 3)

    mw_rest = np.array(bind_surf.matrix_world, dtype=np.float32)
    hv_rest_w = (np.hstack([hv_rest, np.ones((n_v, 1), dtype=np.float32)]) @ mw_rest.T)[:, :3]
    hn_rest_w = hn_rest @ mw_rest[:3, :3].T
    hn_rest_w /= np.linalg.norm(hn_rest_w, axis=-1, keepdims=True) + 1e-8

    # 2. POSED evaluated proxy vertices (exact same vertex count as rest_mesh -> exact cranial Procrustes!)
    ev_surf = bind_surf.evaluated_get(dg)
    ev_mesh = ev_surf.data
    hv_posed = np.empty(len(ev_mesh.vertices) * 3, dtype=np.float32)
    ev_mesh.vertices.foreach_get("co", hv_posed)
    mw_posed = np.array(ev_surf.matrix_world, dtype=np.float32)
    hv_posed_w = (np.hstack([hv_posed.reshape(-1, 3), np.ones((len(ev_mesh.vertices), 1), dtype=np.float32)]) @ mw_posed.T)[:, :3]

    # Fit rigid cranial transform on superior rigid skull vertices (top 35% of skull vault, unaffected by facial expressions!)
    z_skull_cut = float(hv_rest_w[:, 2].max()) - 0.11
    cranial_mask = hv_rest_w[:, 2] >= z_skull_cut
    if len(hv_posed_w) == len(hv_rest_w) and int(cranial_mask.sum()) > 100:
        R_rp, t_rp = _compute_rigid_procrustes(hv_rest_w[cranial_mask], hv_posed_w[cranial_mask])
    else:
        R_rp = np.eye(3, dtype=np.float32)
        t_rp = np.zeros(3, dtype=np.float32)

    # 3. POSED upper body vertices (shoulders/neck/chest for collision SDF!)
    bvw_posed = np.zeros((0, 3), dtype=np.float32)
    if body_obj is not None:
        eb = body_obj.evaluated_get(dg)
        bm = eb.data
        nb = len(bm.vertices)
        bv = np.empty(nb * 3, dtype=np.float32)
        bm.vertices.foreach_get("co", bv)
        bmw = np.array(eb.matrix_world, dtype=np.float32)
        bvw = (np.hstack([bv.reshape(-1, 3), np.ones((nb, 1), dtype=np.float32)]) @ bmw.T)[:, :3]
        bvw_posed = bvw[bvw[:, 2] >= float(hv_posed_w[:, 2].min()) - 0.32].astype(np.float32)

    # 4. Compute anatomical landmarks in REST and POSED space
    def _eye_center(obj: bpy.types.Object | None, fallback: np.ndarray, evaluated: bool) -> np.ndarray:
        if obj is None:
            return fallback
        src = obj.evaluated_get(dg) if evaluated else obj
        m = src.data
        v = np.empty(len(m.vertices) * 3, dtype=np.float32)
        m.vertices.foreach_get("co", v)
        mw = np.array(src.matrix_world, dtype=np.float32)
        vw = (np.hstack([v.reshape(-1, 3), np.ones((len(m.vertices), 1), dtype=np.float32)]) @ mw.T)[:, :3]
        return vw.mean(axis=0).astype(np.float32)

    crown_rest = hv_rest_w[np.argmax(hv_rest_w[:, 2])].astype(np.float32)
    el_rest = _eye_center(eye_l_obj, np.array([0.032, -0.09, float(crown_rest[2]) - 0.125], dtype=np.float32), False)
    er_rest = _eye_center(eye_r_obj, np.array([-0.032, -0.09, float(crown_rest[2]) - 0.125], dtype=np.float32), False)
    mid_m = (np.abs(hv_rest_w[:, 0]) < 0.008) & (hv_rest_w[:, 1] < -0.06)
    n_reg = mid_m & (hv_rest_w[:, 2] < float(el_rest[2]) - 0.015) & (hv_rest_w[:, 2] > float(el_rest[2]) - 0.065)
    ntip_rest = hv_rest_w[n_reg][np.argmin(hv_rest_w[n_reg, 1])] if np.any(n_reg) else np.array([0.0, -0.14, float(el_rest[2]) - 0.03], dtype=np.float32)
    c_reg = mid_m & (hv_rest_w[:, 2] < float(ntip_rest[2]) - 0.055) & (hv_rest_w[:, 2] > float(ntip_rest[2]) - 0.105)
    chin_rest = hv_rest_w[c_reg][np.argmin(hv_rest_w[c_reg, 1])] if np.any(c_reg) else np.array([0.0, -0.11, float(el_rest[2]) - 0.10], dtype=np.float32)
    occ_r = (np.abs(hv_rest_w[:, 0]) < 0.015) & (hv_rest_w[:, 1] > 0.02) & (hv_rest_w[:, 2] > float(el_rest[2]) - 0.01) & (hv_rest_w[:, 2] < float(crown_rest[2]) - 0.02)
    occ_rest = hv_rest_w[occ_r][np.argmax(hv_rest_w[occ_r, 1])] if np.any(occ_r) else np.array([0.0, 0.085, float(crown_rest[2]) - 0.065], dtype=np.float32)
    ear_lz = (hv_rest_w[:, 0] > 0.068) & (np.abs(hv_rest_w[:, 2] - float(el_rest[2]) + 0.015) < 0.025)
    ear_rz = (hv_rest_w[:, 0] < -0.068) & (np.abs(hv_rest_w[:, 2] - float(el_rest[2]) + 0.015) < 0.025)
    ear_l_rest = hv_rest_w[ear_lz].mean(axis=0).astype(np.float32) if np.any(ear_lz) else np.array([0.075, -0.02, float(el_rest[2]) - 0.01], dtype=np.float32)
    ear_r_rest = hv_rest_w[ear_rz].mean(axis=0).astype(np.float32) if np.any(ear_rz) else np.array([-0.075, -0.02, float(el_rest[2]) - 0.01], dtype=np.float32)

    def _xf(p: np.ndarray) -> np.ndarray:
        return ((p @ R_rp.T) + t_rp).astype(np.float32)

    mh_payload: dict[str, Any] = {
        "head_v": hv_rest_w.astype(np.float32),
        "head_n": hn_rest_w.astype(np.float32),
        "head_posed_v": hv_posed_w.astype(np.float32),
        "body_upper_v": bvw_posed,
        "body_posed_v": bvw_posed,
        "R_rest_to_posed": R_rp,
        "t_rest_to_posed": t_rp,
        "eye_l": el_rest,
        "eye_r": er_rest,
        "nose_tip": ntip_rest.astype(np.float32),
        "chin": chin_rest.astype(np.float32),
        "ear_l": ear_l_rest,
        "ear_r": ear_r_rest,
        "crown_top": crown_rest,
        "occipital": occ_rest.astype(np.float32),
        "eye_l_posed": _eye_center(eye_l_obj, _xf(el_rest), True),
        "eye_r_posed": _eye_center(eye_r_obj, _xf(er_rest), True),
        "ear_l_posed": _xf(ear_l_rest),
        "ear_r_posed": _xf(ear_r_rest),
        "crown_top_posed": _xf(crown_rest),
        "occipital_posed": _xf(occ_rest.astype(np.float32)),
        **_extract_blender_camera_matrices(cam_obj),
    }
    mh_npz_path = work_dir / "active_metahuman.npz"
    np.savez_compressed(mh_npz_path, **mh_payload)

    # 5. Export base groom curves in REST space
    if hair_obj.type != "CURVES":
        raise RuntimeError(f"Expected CURVES MetaHuman groom object, got {hair_obj.type} ({hair_obj.name}).")
    cdata: bpy.types.Curves = hair_obj.data
    n_c = len(cdata.curves)
    n_p = len(cdata.points)
    pts_raw = np.empty(n_p * 3, dtype=np.float32)
    cdata.points.foreach_get("position", pts_raw)
    starts = np.empty(n_c, dtype=np.int32)
    lens = np.empty(n_c, dtype=np.int32)
    cdata.curves.foreach_get("first_point_index", starts)
    cdata.curves.foreach_get("points_length", lens)

    def _read_int_attr(name: str, default: int = 0) -> np.ndarray:
        a = cdata.attributes.get(name)
        if a is not None and len(a.data) == n_c:
            arr = np.empty(n_c, dtype=np.int32)
            a.data.foreach_get("value", arr)
            return arr
        return np.full((n_c,), default, dtype=np.int32)

    gids = _read_int_attr("groom_group_id", 0)
    guides = _read_int_attr("groom_guide", 0)
    groom_ids = _read_int_attr("groom_id", 0)
    if not np.any(groom_ids):
        groom_ids = np.arange(n_c, dtype=np.int32)

    groom_payload: dict[str, Any] = {
        "pts_xyz": pts_raw.reshape(-1, 3).astype(np.float32),
        "starts": starts,
        "lens": lens,
        "groom_group_id": gids,
        "groom_guide": guides,
        "groom_id": groom_ids,
    }
    uv_attr = cdata.attributes.get("surface_uv_coordinate")
    if uv_attr is not None and len(uv_attr.data) == n_c:
        uv_arr = np.empty(n_c * 2, dtype=np.float32)
        uv_attr.data.foreach_get("vector", uv_arr)
        groom_payload["surface_uv_coordinate"] = uv_arr.reshape(-1, 2)

    groom_npz_path = work_dir / "base_groom_export.npz"
    np.savez_compressed(groom_npz_path, **groom_payload)
    return {
        "metahuman_npz": mh_npz_path,
        "base_groom_npz": groom_npz_path,
    }


def _write_component_attributes_to_curves(
    hair_obj: bpy.types.Object,
    component_ids: np.ndarray,
    components_meta: list[dict[str, Any]],
) -> None:
    """Author `groom_component_id` (INT CURVE) and `groom_component_color` (FLOAT_COLOR CURVE) for visual marking."""
    cdata: bpy.types.Curves = hair_obj.data
    n_c = len(cdata.curves)
    if len(component_ids) != n_c:
        return

    id_attr = cdata.attributes.get("groom_component_id")
    if id_attr is not None and (id_attr.domain != "CURVE" or id_attr.data_type != "INT"):
        cdata.attributes.remove(id_attr)
        id_attr = None
    if id_attr is None:
        id_attr = cdata.attributes.new(name="groom_component_id", type="INT", domain="CURVE")
    id_attr.data.foreach_set("value", component_ids.astype(np.int32).ravel())

    # Map each component_id -> distinct RGBA color for Blender viewport/material visualization
    max_cid = max(int(component_ids.max()), max((int(c["component_id"]) for c in components_meta), default=0))
    lut = np.ones((max_cid + 1, 4), dtype=np.float32)
    for ci in range(max_cid + 1):
        rgb = COMPONENT_PALETTE_RGB[ci % len(COMPONENT_PALETTE_RGB)]
        lut[ci, :3] = rgb
    for comp in components_meta:
        cid = int(comp["component_id"])
        if 0 <= cid <= max_cid and "color_rgb" in comp:
            lut[cid, :3] = np.asarray(comp["color_rgb"], dtype=np.float32)

    rgba = lut[np.clip(component_ids, 0, max_cid)]
    col_attr = cdata.attributes.get("groom_component_color")
    if col_attr is not None and (col_attr.domain != "CURVE" or col_attr.data_type != "FLOAT_COLOR"):
        cdata.attributes.remove(col_attr)
        col_attr = None
    if col_attr is None:
        col_attr = cdata.attributes.new(name="groom_component_color", type="FLOAT_COLOR", domain="CURVE")
    col_attr.data.foreach_set("color", rgba.ravel())


def _get_or_create_highlight_material() -> bpy.types.Material:
    """Create vivid color-coded component preview material reading `groom_component_color`."""
    mat = bpy.data.materials.get(HIGHLIGHT_MAT_NAME)
    if mat is None:
        mat = bpy.data.materials.new(name=HIGHLIGHT_MAT_NAME)
    if bpy.app.version < (5, 0, 0) and hasattr(mat, "use_nodes"):
        mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    attr = nt.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = "groom_component_color"
    attr.location = (-340, 120)

    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (-40, 140)
    bsdf.inputs["Roughness"].default_value = 0.45
    if "Emission Strength" in bsdf.inputs:
        bsdf.inputs["Emission Strength"].default_value = 0.25
    nt.links.new(attr.outputs["Color"], bsdf.inputs["Base Color"])
    if "Emission Color" in bsdf.inputs:
        nt.links.new(attr.outputs["Color"], bsdf.inputs["Emission Color"])

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (260, 140)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def set_component_highlight_mode(
    enable: bool,
    scene: bpy.types.Scene | None = None,
    hair_name: str | None = None,
) -> dict[str, Any]:
    """Toggle non-destructive color-coded hair component marking in Blender, always preserving original material."""
    found = find_scene_metahuman_objects(scene, hair_name)
    hair_obj = found["hair"]
    if hair_obj is None:
        raise RuntimeError("No MetaHuman hair object found.")

    orig_mat = _get_original_hair_material(hair_obj)
    target_mat = _get_or_create_highlight_material() if enable else orig_mat
    if target_mat is None:
        return {"ok": False, "error": "No target material available."}

    hair_obj.data.materials.clear()
    hair_obj.data.materials.append(target_mat)
    # Also update any GeometryNodeSetMaterial node inside the groom modifier
    for mod in hair_obj.modifiers:
        if mod.type == "NODES" and mod.node_group:
            for node in mod.node_group.nodes:
                if node.type == "SET_MATERIAL":
                    node.inputs["Material"].default_value = target_mat

    hair_obj["i2h_highlight_active"] = bool(enable)
    hair_obj.update_tag()
    return {
        "ok": True,
        "highlight_active": bool(enable),
        "active_material": target_mat.name,
        "original_material": orig_mat.name if orig_mat else None,
    }


def _populate_scene_component_list(
    scene: bpy.types.Scene,
    components: list[dict[str, Any]],
) -> None:
    """Populate `scene.im2haircut_metahuman.hair_components` UIList from analyzed manifest."""
    if not hasattr(scene, "im2haircut_metahuman"):
        return
    props = scene.im2haircut_metahuman
    if not hasattr(props, "hair_components"):
        return
    # Preserve any existing selection flags by name
    prev_sel = {item.name: item.selected for item in props.hair_components}
    props.hair_components.clear()
    for comp in components:
        item = props.hair_components.add()
        item.component_id = int(comp["component_id"])
        item.name = str(comp["name"])
        item.display_label = str(comp.get("display_label", comp["name"]))
        item.strand_count = int(comp.get("render_strand_count", comp.get("strand_count", 0)))
        item.guide_count = int(comp.get("guide_count", 0))
        item.mean_length_cm = float(comp.get("mean_arc_length_m", 0.0)) * 100.0
        item.tortuosity = float(comp.get("median_tortuosity", 1.0))
        rgb = comp.get("color_rgb", [0.8, 0.3, 0.3])
        item.color = (float(rgb[0]), float(rgb[1]), float(rgb[2]))
        item.selected = prev_sel.get(item.name, item.name == "top_bun")
    props.active_component_index = 0


def analyze_scene_hair_components(
    scene: bpy.types.Scene | None = None,
    hair_name: str | None = None,
    work_dir: Path | None = None,
    enable_highlight: bool = False,
    pytorch_python: str | None = None,
) -> dict[str, Any]:
    """Run ML hair component segmentation & unique labeling on the active scene's MetaHuman groom."""
    sc = scene or bpy.context.scene
    found = find_scene_metahuman_objects(sc, hair_name)
    hair_obj = found["hair"]
    if hair_obj is None:
        raise RuntimeError("No MetaHuman hair object found in active scene.")

    # Save pristine original material before touching anything
    mat_info = inspect_hair_object(sc, hair_obj.name)
    repo_root = resolve_repo_root()
    wdir = work_dir or resolve_output_dir(f"hair_editor_{sc.name.replace(' ', '_')}", repo_root)
    exported = export_scene_hair_and_metahuman(wdir, sc, hair_obj.name)

    py_exe = resolve_pytorch_python(pytorch_python)
    analyzer_script = resolve_engine_script("im2haircut_metahuman", "04_analyze_hair_components.py", repo_root)

    ran_external = False
    if py_exe is not None and analyzer_script.is_file():
        cmd = [
            str(py_exe),
            str(analyzer_script),
            "--groom_npz", str(exported["base_groom_npz"]),
            "--metahuman_npz", str(exported["metahuman_npz"]),
            "--out_dir", str(wdir),
        ]
        proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
        if proc.returncode == 0 and (wdir / "HairComponentManifest.json").is_file():
            ran_external = True

    if not ran_external:
        # Pure-Python/NumPy in-process fallback directly inside Blender!
        engine_dir = repo_root / "engines" / "im2haircut_metahuman"
        if str(engine_dir) not in sys.path:
            sys.path.insert(0, str(engine_dir))
        from i2h_metahuman.groom_component_analyzer import segment_groom_components_ml

        g_data = np.load(exported["base_groom_npz"])
        mh_data = np.load(exported["metahuman_npz"])
        eye_mid = 0.5 * (mh_data["eye_l"].astype(np.float32) + mh_data["eye_r"].astype(np.float32))
        res = segment_groom_components_ml(
            pts_xyz=g_data["pts_xyz"],
            starts=g_data["starts"],
            lens=g_data["lens"],
            head_v=mh_data["head_v"].astype(np.float32),
            eye_mid=eye_mid,
            crown_top=mh_data["crown_top"].astype(np.float32),
            groom_group_id=g_data["groom_group_id"],
            groom_guide=g_data["groom_guide"],
        )
        R_rp = mh_data["R_rest_to_posed"].astype(np.float32)
        t_rp = mh_data["t_rest_to_posed"].astype(np.float32)
        for comp in res["components"]:
            c_rest = np.asarray(comp["centroid"], dtype=np.float32)
            comp["posed_centroid"] = [round(float(v), 5) for v in ((c_rest @ R_rp.T) + t_rp)]
        np.savez_compressed(wdir / "component_labels.npz", component_ids=res["component_ids"])
        (wdir / "HairComponentManifest.json").write_text(
            json.dumps(
                {
                    "total_curves": res["total_curves"],
                    "head_center": res["head_center"],
                    "crown_z": res["crown_z"],
                    "components": res["components"],
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    manifest = json.loads((wdir / "HairComponentManifest.json").read_text(encoding="utf-8"))
    comp_ids = np.load(wdir / "component_labels.npz")["component_ids"]
    _write_component_attributes_to_curves(hair_obj, comp_ids, manifest["components"])
    _populate_scene_component_list(sc, manifest["components"])

    hair_obj["i2h_work_dir"] = str(wdir)
    if enable_highlight:
        set_component_highlight_mode(True, sc, hair_obj.name)

    return {
        "ok": True,
        "work_dir": str(wdir),
        "hair_object": hair_obj.name,
        "material_info": mat_info,
        "components": manifest["components"],
        "manifest_path": str(wdir / "HairComponentManifest.json"),
    }


def capture_multi_axis_component_views(
    scene: bpy.types.Scene | None = None,
    hair_name: str | None = None,
    work_dir: Path | None = None,
    highlight_components: bool = True,
    resolution: int = 512,
    pytorch_python: str | None = None,
) -> dict[str, Any]:
    """Capture 6-axis Blender preview renders of the visually marked hair components and build an annotated atlas."""
    sc = scene or bpy.context.scene
    found = find_scene_metahuman_objects(sc, hair_name)
    hair_obj = found["hair"]
    bind_surf = found["bind_surface"]
    if hair_obj is None or bind_surf is None:
        raise RuntimeError("No MetaHuman hair / surface found in active scene.")

    wdir = work_dir or Path(hair_obj.get("i2h_work_dir") or resolve_output_dir(f"hair_editor_{sc.name.replace(' ', '_')}"))
    manifest_p = wdir / "HairComponentManifest.json"
    if not manifest_p.is_file():
        analyze_scene_hair_components(sc, hair_obj.name, wdir, enable_highlight=False, pytorch_python=pytorch_python)
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    mat_info = inspect_hair_object(sc, hair_obj.name)

    # Frame tightly on the posed cranial center
    mh_npz = wdir / "active_metahuman.npz"
    mh_data = np.load(mh_npz)
    head_posed = mh_data["head_posed_v"].astype(np.float32)
    crown_p = mh_data["crown_top_posed"].astype(np.float32)
    target = Vector(
        (
            float(np.median(head_posed[:, 0])),
            float(np.median(head_posed[:, 1])) + 0.01,
            float(crown_p[2]) - 0.055,
        )
    )
    dist = 0.62

    axis_dirs: list[tuple[str, tuple[float, float, float]]] = [
        ("front", (0.0, -1.0, 0.08)),
        ("three_quarter", (-0.68, -0.72, 0.14)),
        ("left", (1.0, 0.0, 0.08)),
        ("right", (-1.0, 0.0, 0.08)),
        ("back", (0.0, 1.0, 0.12)),
        ("top", (0.0, -0.22, 1.0)),
    ]

    views_dir = wdir / "multi_axis_views"
    views_dir.mkdir(parents=True, exist_ok=True)

    # Save scene settings to restore cleanly
    prev_cam = sc.camera
    prev_engine = sc.render.engine
    prev_res_x = sc.render.resolution_x
    prev_res_y = sc.render.resolution_y
    prev_res_pct = sc.render.resolution_percentage
    prev_filepath = sc.render.filepath
    prev_highlight = bool(hair_obj.get("i2h_highlight_active", False))
    prev_proxy_hide = bind_surf.hide_render if bind_surf != found["head"] else False

    cam_data = bpy.data.cameras.new("I2H_TempAxisCam")
    cam_data.lens = 55.0
    cam_data.sensor_width = 36.0
    cam_obj = bpy.data.objects.new("I2H_TempAxisCam", cam_data)
    sc.collection.objects.link(cam_obj)

    views_info: list[dict[str, Any]] = []
    try:
        if highlight_components:
            set_component_highlight_mode(True, sc, hair_obj.name)
        if bind_surf != found["head"]:
            bind_surf.hide_render = True

        # Use EEVEE for fast shaded preview renders with material attribute colors!
        for eng_cand in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE", "CYCLES"):
            try:
                sc.render.engine = eng_cand
                break
            except TypeError:
                continue

        sc.camera = cam_obj
        sc.render.resolution_x = int(resolution)
        sc.render.resolution_y = int(resolution)
        sc.render.resolution_percentage = 100
        if sc.render.engine == "CYCLES":
            sc.cycles.samples = 16

        for axis_name, dvec in axis_dirs:
            v = Vector(dvec).normalized()
            cam_pos = target + v * dist
            cam_obj.location = cam_pos
            direction = (target - cam_pos).normalized()
            cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
            bpy.context.view_layer.update()

            out_img = views_dir / f"axis_{axis_name}.png"
            sc.render.filepath = str(out_img)
            bpy.ops.render.render(write_still=True)

            mw = cam_obj.matrix_world
            c_right = np.array(mw.to_3x3() @ Vector((1.0, 0.0, 0.0)), dtype=np.float32)
            c_up = np.array(mw.to_3x3() @ Vector((0.0, 1.0, 0.0)), dtype=np.float32)
            c_fwd = np.array(mw.to_3x3() @ Vector((0.0, 0.0, -1.0)), dtype=np.float32)
            fov_x = 2.0 * math.atan(0.5 * cam_data.sensor_width / cam_data.lens)

            views_info.append(
                {
                    "axis": axis_name,
                    "image_path": str(out_img),
                    "cam_pos": [float(cam_pos.x), float(cam_pos.y), float(cam_pos.z)],
                    "cam_right": c_right.tolist(),
                    "cam_up": c_up.tolist(),
                    "cam_fwd": c_fwd.tolist(),
                    "fov_x_rad": float(fov_x),
                }
            )
    finally:
        sc.camera = prev_cam
        sc.render.engine = prev_engine
        sc.render.resolution_x = prev_res_x
        sc.render.resolution_y = prev_res_y
        sc.render.resolution_percentage = prev_res_pct
        sc.render.filepath = prev_filepath
        if bind_surf != found["head"]:
            bind_surf.hide_render = prev_proxy_hide
        bpy.data.objects.remove(cam_obj, do_unlink=True)
        bpy.data.cameras.remove(cam_data)
        set_component_highlight_mode(prev_highlight, sc, hair_obj.name)

    views_json = wdir / "multi_axis_views.json"
    views_json.write_text(
        json.dumps({"views": views_info, "material_info": mat_info}, indent=2),
        encoding="utf-8",
    )

    # Compose annotated labeled atlas via external Python (PIL) or in-process
    atlas_path = wdir / "component_atlas_annotated.png"
    py_exe = resolve_pytorch_python(pytorch_python)
    repo_root = resolve_repo_root()
    analyzer_script = resolve_engine_script("im2haircut_metahuman", "04_analyze_hair_components.py", repo_root)
    if py_exe is not None and analyzer_script.is_file():
        cmd = [
            str(py_exe),
            str(analyzer_script),
            "--groom_npz", str(wdir / "base_groom_export.npz"),
            "--metahuman_npz", str(wdir / "active_metahuman.npz"),
            "--out_dir", str(wdir),
            "--views_json", str(views_json),
        ]
        subprocess.run(cmd, check=False, capture_output=True, text=True)

    return {
        "ok": True,
        "views_dir": str(views_dir),
        "views_json": str(views_json),
        "atlas_path": str(atlas_path) if atlas_path.is_file() else "",
        "captured_axes": [v["axis"] for v in views_info],
    }


def _ensure_baseline_backup(hair_obj: bpy.types.Object) -> str:
    """Create a hidden non-destructive backup copy of the pristine original MetaHuman groom curves."""
    bkp_name = hair_obj.get("i2h_baseline_backup_data")
    if bkp_name and bpy.data.hair_curves.get(str(bkp_name)) is not None:
        return str(bkp_name)
    bkp_db = hair_obj.data.copy()
    bkp_db.name = f"{hair_obj.name}__baseline_backup_curves"
    bkp_db.use_fake_user = True
    hair_obj["i2h_baseline_backup_data"] = bkp_db.name
    return bkp_db.name


def revert_hair_to_baseline(
    scene: bpy.types.Scene | None = None,
    hair_name: str | None = None,
) -> dict[str, Any]:
    """Restore the MetaHuman hair object to its pristine original pre-edit baseline curves and material."""
    sc = scene or bpy.context.scene
    found = find_scene_metahuman_objects(sc, hair_name)
    hair_obj = found["hair"]
    if hair_obj is None:
        return {"ok": False, "error": "No MetaHuman hair object found."}
    bkp_name = hair_obj.get("i2h_baseline_backup_data")
    bkp_db = bpy.data.hair_curves.get(str(bkp_name)) if bkp_name else None
    if bkp_db is None:
        return {"ok": False, "error": "No baseline backup datablock stored on this hair object."}

    old_db = hair_obj.data
    restored = bkp_db.copy()
    restored.name = f"{hair_obj.name}_curves"
    hair_obj.data = restored
    if old_db != bkp_db and old_db.users == 0:
        bpy.data.hair_curves.remove(old_db)

    set_component_highlight_mode(False, sc, hair_obj.name)
    hair_obj.update_tag()
    if bpy.context.view_layer:
        bpy.context.view_layer.update()
    return {"ok": True, "hair_object": hair_obj.name, "restored_curves": len(restored.curves)}


def _compute_barycentric_uvs_for_roots(
    roots_world: np.ndarray,
    surface_obj: bpy.types.Object,
    uv_map_name: str = UV_MAP_NAME,
) -> np.ndarray:
    """Compute exact barycentric `DiffuseUV` coordinates on `surface_obj` (Basis rest space) for a list of root points."""
    mesh: bpy.types.Mesh = surface_obj.data
    uv_layer = mesh.uv_layers.get(uv_map_name) or mesh.uv_layers.active
    n_q = len(roots_world)
    uv_out = np.zeros((n_q, 2), dtype=np.float32)
    if uv_layer is None or n_q == 0 or len(mesh.polygons) == 0:
        return uv_out

    n_v = len(mesh.vertices)
    raw_co = np.empty(n_v * 3, dtype=np.float32)
    if mesh.shape_keys and mesh.shape_keys.key_blocks:
        mesh.shape_keys.key_blocks[0].data.foreach_get("co", raw_co)
    else:
        mesh.vertices.foreach_get("co", raw_co)
    verts_list = [Vector(raw_co[i * 3 : i * 3 + 3]) for i in range(n_v)]
    polys_list = [tuple(p.vertices) for p in mesh.polygons]
    bvh = BVHTree.FromPolygons(verts_list, polys_list, all_triangles=False)

    loop_uvs = np.empty(len(mesh.loops) * 2, dtype=np.float32)
    uv_layer.data.foreach_get("uv", loop_uvs)
    loop_uvs_2d = loop_uvs.reshape(-1, 2)

    poly_starts = np.empty(len(mesh.polygons), dtype=np.int32)
    poly_totals = np.empty(len(mesh.polygons), dtype=np.int32)
    mesh.polygons.foreach_get("loop_start", poly_starts)
    mesh.polygons.foreach_get("loop_total", poly_totals)

    loop_vidx = np.empty(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", loop_vidx)

    surf_inv = surface_obj.matrix_world.inverted_safe()
    for i in range(n_q):
        root_co = surf_inv @ Vector(roots_world[i])
        loc, _norm, poly_idx, _dist = bvh.find_nearest(root_co)
        if poly_idx is None or loc is None:
            continue
        ls = int(poly_starts[poly_idx])
        lt = int(poly_totals[poly_idx])
        v0_co = verts_list[int(loop_vidx[ls])]
        uv0 = loop_uvs_2d[ls]
        best_uv = uv0
        best_err = float("inf")
        for k in range(1, lt - 1):
            vk_l = ls + k
            vk1_l = ls + k + 1
            w = mathutils.interpolate.poly_3d_calc(
                (v0_co, verts_list[int(loop_vidx[vk_l])], verts_list[int(loop_vidx[vk1_l])]),
                loc,
            )
            neg = sum(-x for x in w if x < 0.0)
            if neg < best_err:
                best_err = neg
                best_uv = w[0] * uv0 + w[1] * loop_uvs_2d[vk_l] + w[2] * loop_uvs_2d[vk1_l]
                if neg <= 1e-5:
                    break
        uv_out[i] = best_uv
    return uv_out


def apply_hybrid_groom_bundle(
    bundle_dir: Path,
    scene: bpy.types.Scene | None = None,
    hair_name: str | None = None,
    inherit_original_material: bool = True,
) -> dict[str, Any]:
    """Apply a HybridGroomBundle onto the active MetaHuman hair object with 100% material, rig & XPBD inheritance."""
    sc = scene or bpy.context.scene
    found = find_scene_metahuman_objects(sc, hair_name)
    hair_obj = found["hair"]
    bind_surf = found["bind_surface"]
    if hair_obj is None or bind_surf is None:
        raise RuntimeError("No MetaHuman hair object or bind surface found in active scene.")

    npz_p = bundle_dir / "hybrid_strands.npz"
    man_p = bundle_dir / "HybridGroomManifest.json"
    if not npz_p.is_file() or not man_p.is_file():
        raise FileNotFoundError(f"Missing hybrid_strands.npz / HybridGroomManifest.json in {bundle_dir}")

    _ensure_baseline_backup(hair_obj)
    orig_mat = _get_original_hair_material(hair_obj)
    ensure_surface_rest_position(bind_surf)

    data = np.load(npz_p)
    manifest = json.loads(man_p.read_text(encoding="utf-8"))

    pts_xyz = data["pts_xyz"].astype(np.float32)
    starts = data["starts"].astype(np.int32)
    lens = data["lens"].astype(np.int32)
    gids = data["groom_group_id"].astype(np.int32)
    guides = data["groom_guide"].astype(np.int32)
    groom_ids = data["groom_id"].astype(np.int32)
    comp_ids = data["groom_component_id"].astype(np.int32)
    is_gen = data["is_generated"].astype(np.int32)
    surf_uv = data["surface_uv_coordinate"].astype(np.float32).copy()

    n_c = len(lens)
    # Compute exact barycentric DiffuseUV coordinates for newly generated strands (or any zero UV)!
    need_uv = (is_gen == 1) | ((np.abs(surf_uv[:, 0]) < 1e-7) & (np.abs(surf_uv[:, 1]) < 1e-7))
    if np.any(need_uv):
        gen_roots = pts_xyz[starts[need_uv]]
        surf_uv[need_uv] = _compute_barycentric_uvs_for_roots(gen_roots, bind_surf, UV_MAP_NAME)

    # Create fresh Blender 5.2+/5.3 Curves datablock preserving variable curve lengths verbatim!
    new_db = bpy.data.hair_curves.new(name=f"{hair_obj.name}_hybrid_curves")
    new_db.add_curves(lens.tolist())
    new_db.points.foreach_set("position", pts_xyz.ravel())

    for aname, arr in (
        ("groom_group_id", gids),
        ("groom_guide", guides),
        ("groom_id", groom_ids),
        ("groom_component_id", comp_ids),
        ("i2h_is_generated", is_gen),
    ):
        attr = new_db.attributes.new(name=aname, type="INT", domain="CURVE")
        attr.data.foreach_set("value", arr.ravel())

    uv_attr = new_db.attributes.new(name="surface_uv_coordinate", type="FLOAT2", domain="CURVE")
    uv_attr.data.foreach_set("vector", surf_uv.ravel())

    # Bind identically to original surface (`FMT_GroomSurfaceProxy*` + `DiffuseUV`)
    uv_layer = bind_surf.data.uv_layers.get(UV_MAP_NAME) or bind_surf.data.uv_layers.active
    new_db.surface = bind_surf
    if uv_layer is not None:
        new_db.surface_uv_map = uv_layer.name

    # Inherit exact original MetaHuman material!
    if inherit_original_material and orig_mat is not None:
        new_db.materials.clear()
        new_db.materials.append(orig_mat)

    # Swap datablock on the existing MetaHuman hair object so parent, rig, collections, and CA_GroomAssembly modifiers are 100% preserved!
    old_db = hair_obj.data
    bkp_name = hair_obj.get("i2h_baseline_backup_data")
    hair_obj.data = new_db
    if old_db is not None and old_db.name != bkp_name and old_db.users == 0:
        bpy.data.hair_curves.remove(old_db)

    # Author component visualization colors onto the new datablock too
    _write_component_attributes_to_curves(hair_obj, comp_ids, [])

    # Ensure highlight overlay is OFF and original MetaHuman material is wired into CA_GroomAssembly SetMaterial
    if inherit_original_material and orig_mat is not None:
        set_component_highlight_mode(False, sc, hair_obj.name)

    hair_obj["i2h_last_hybrid_bundle"] = str(bundle_dir)
    hair_obj["i2h_last_prompt"] = str(manifest.get("prompt", ""))
    hair_obj.update_tag()
    if bpy.context.view_layer:
        bpy.context.view_layer.update()

    return {
        "ok": True,
        "hair_object": hair_obj.name,
        "bind_surface": bind_surf.name,
        "inherited_material": orig_mat.name if orig_mat else None,
        "total_curves": int(n_c),
        "generated_curves": int(is_gen.sum()),
        "kept_baseline_curves": int((is_gen == 0).sum()),
        "modifiers_preserved": [m.name for m in hair_obj.modifiers],
    }


def verify_hair_integrity(
    scene: bpy.types.Scene | None = None,
    hair_name: str | None = None,
) -> dict[str, Any]:
    """Verify hair curves do not break and properly inherit materials, physics, surface UVs, and rigs."""
    sc = scene or bpy.context.scene
    found = find_scene_metahuman_objects(sc, hair_name)
    hair_obj = found["hair"]
    bind_surf = found["bind_surface"]
    if hair_obj is None:
        return {"ok": False, "issues": ["No MetaHuman hair object found."]}

    issues: list[str] = []
    cdata: bpy.types.Curves = hair_obj.data
    n_c = len(cdata.curves)
    n_p = len(cdata.points)

    pts = np.empty(n_p * 3, dtype=np.float32)
    cdata.points.foreach_get("position", pts)
    pts = pts.reshape(-1, 3)
    has_nan = bool(not np.all(np.isfinite(pts)))
    if has_nan:
        issues.append("NaN or Inf coordinates detected in hair curve points.")

    starts = np.empty(n_c, dtype=np.int32)
    cdata.curves.foreach_get("first_point_index", starts)

    # Check root-to-scalp attachment distance on non-collar generated & baseline curves
    max_root_dist_mm = 0.0
    p95_root_dist_mm = 0.0
    if bind_surf is not None and n_c > 0:
        mesh = bind_surf.data
        nv = len(mesh.vertices)
        hv = np.empty(nv * 3, dtype=np.float32)
        if mesh.shape_keys and mesh.shape_keys.key_blocks:
            mesh.shape_keys.key_blocks[0].data.foreach_get("co", hv)
        else:
            mesh.vertices.foreach_get("co", hv)
        hv = hv.reshape(-1, 3)
        kd = mathutils.kdtree.KDTree(len(hv))
        for vi, co in enumerate(hv):
            kd.insert(Vector((float(co[0]), float(co[1]), float(co[2]))), vi)
        kd.balance()
        roots = pts[starts]
        # Exclude wrap collar (group 0 generated curves) from scalp-root check since wrap sits around tie apex
        is_gen_attr = cdata.attributes.get("i2h_is_generated")
        gid_attr = cdata.attributes.get("groom_group_id")
        check_m = np.ones(n_c, dtype=bool)
        if is_gen_attr is not None and gid_attr is not None and len(is_gen_attr.data) == n_c:
            ig = np.empty(n_c, dtype=np.int32)
            gg = np.empty(n_c, dtype=np.int32)
            is_gen_attr.data.foreach_get("value", ig)
            gid_attr.data.foreach_get("value", gg)
            check_m = ~((ig == 1) & (gg == 0))
        check_roots = roots[check_m]
        # Sample up to 8000 roots uniformly for instant verification
        r_step = max(1, len(check_roots) // 8000)
        d_roots = np.array(
            [kd.find(Vector((float(r[0]), float(r[1]), float(r[2]))))[2] for r in check_roots[::r_step]],
            dtype=np.float32,
        )
        max_root_dist_mm = float(d_roots.max() * 1000.0) if len(d_roots) else 0.0
        p95_root_dist_mm = float(np.percentile(d_roots, 95) * 1000.0) if len(d_roots) else 0.0
        if p95_root_dist_mm > 6.0:
            issues.append(f"p95 root-to-scalp distance is high ({p95_root_dist_mm:.2f} mm).")

    # Check material inheritance
    orig_mat = _get_original_hair_material(hair_obj)
    cur_mat = cdata.materials[0] if len(cdata.materials) > 0 else None
    mat_inherited = (orig_mat is not None) and (cur_mat == orig_mat)
    if not mat_inherited:
        issues.append(f"Material mismatch: expected '{orig_mat.name if orig_mat else None}', got '{cur_mat.name if cur_mat else None}'.")

    # Check surface binding & attributes
    has_surf = cdata.surface is not None
    has_uv_attr = cdata.attributes.get("surface_uv_coordinate") is not None
    has_rest = bind_surf is not None and bind_surf.data.attributes.get("rest_position") is not None
    if not has_surf:
        issues.append("Curves datablock has no bound surface object.")
    if not has_uv_attr:
        issues.append("Missing `surface_uv_coordinate` CURVE attribute.")
    if not has_rest:
        issues.append("Bind surface missing `rest_position` POINT attribute.")

    # Check modifier & XPBD physics preservation
    has_groom_mod = any(m.type == "NODES" for m in hair_obj.modifiers)
    has_deform_node = False
    has_xpbd_node = False
    for m in hair_obj.modifiers:
        if m.type == "NODES" and m.node_group:
            for n in m.node_group.nodes:
                if n.type == "DEFORM_CURVES_ON_SURFACE":
                    has_deform_node = True
                if n.type == "GROUP" and n.node_tree and "Hair Dynamics" in n.node_tree.name:
                    has_xpbd_node = True
    if not has_groom_mod or not has_deform_node:
        issues.append("Missing GeometryNodes modifier with Deform Curves on Surface.")

    # Check evaluated depsgraph output is non-empty!
    dg = bpy.context.evaluated_depsgraph_get()
    ev_hair = hair_obj.evaluated_get(dg)
    ev_curves = len(ev_hair.data.curves) if hasattr(ev_hair.data, "curves") else 0
    if ev_curves == 0:
        issues.append("Evaluated hair object has 0 curves after modifiers!")

    return {
        "ok": len(issues) == 0,
        "issues": issues,
        "metrics": {
            "hair_object": hair_obj.name,
            "raw_curves": int(n_c),
            "raw_points": int(n_p),
            "evaluated_curves": int(ev_curves),
            "has_nan": has_nan,
            "p95_root_to_scalp_mm": round(p95_root_dist_mm, 3),
            "max_root_to_scalp_mm": round(max_root_dist_mm, 3),
            "material_inherited": mat_inherited,
            "active_material": cur_mat.name if cur_mat else None,
            "surface_bound": cdata.surface.name if cdata.surface else None,
            "surface_uv_map": cdata.surface_uv_map,
            "has_surface_uv_attr": has_uv_attr,
            "has_rest_position": has_rest,
            "has_deform_curves_on_surface": has_deform_node,
            "has_xpbd_hair_dynamics": has_xpbd_node,
            "parent_object": hair_obj.parent.name if hair_obj.parent else None,
        },
    }


def prepare_multiview_reference_guides(
    scene: bpy.types.Scene | None = None,
    hair_name: str | None = None,
    front_reference_image: str | Path | None = None,
    work_dir: Path | None = None,
    resolution: int = 640,
) -> dict[str, Any]:
    """Capture calibrated Front/Back/Left/Right Blender camera metadata and clean base head guides for multi-view image generation."""
    import shutil

    sc = scene or bpy.context.scene
    found = find_scene_metahuman_objects(sc, hair_name)
    hair_obj = found["hair"]
    bind_surf = found["bind_surface"]
    if hair_obj is None or bind_surf is None:
        raise RuntimeError("No MetaHuman hair / surface found in active scene.")

    repo_root = resolve_repo_root()
    wdir = work_dir or Path(hair_obj.get("i2h_work_dir") or resolve_output_dir(f"hair_editor_{sc.name.replace(' ', '_')}", repo_root))
    if not (wdir / "active_metahuman.npz").is_file():
        export_scene_hair_and_metahuman(wdir, sc, hair_obj.name)

    mv_dir = wdir / "multiview_refs"
    guides_dir = mv_dir / "blender_guides"
    mv_dir.mkdir(parents=True, exist_ok=True)
    guides_dir.mkdir(parents=True, exist_ok=True)

    if front_reference_image:
        f_src = Path(bpy.path.abspath(str(front_reference_image)))
        if f_src.is_file():
            shutil.copy2(f_src, mv_dir / "front.png")

    mh = np.load(wdir / "active_metahuman.npz")
    head_p = mh["head_posed_v"].astype(np.float32)
    crown_p = mh["crown_top_posed"].astype(np.float32)
    eye_mid_p = 0.5 * (mh["eye_l_posed"].astype(np.float32) + mh["eye_r_posed"].astype(np.float32))
    target = Vector((float(eye_mid_p[0]), float(np.median(head_p[:, 1])) + 0.015, float(crown_p[2]) - 0.105))
    dist = 0.85

    cameras_meta: dict[str, Any] = {}
    if sc.camera is not None:
        fc = _extract_blender_camera_matrices(sc.camera)
        cameras_meta["front"] = {
            "image": str(mv_dir / "front.png"),
            "R_w2c": fc["scene_cam_R_w2c"].tolist(),
            "cam_pos": fc["scene_cam_pos"].tolist(),
            "focal_mm": float(fc["scene_cam_focal_mm"]),
            "sensor_w_mm": float(fc["scene_cam_sensor_w_mm"]),
            "sensor_h_mm": float(fc["scene_cam_sensor_h_mm"]),
            "sensor_fit": str(fc["scene_cam_sensor_fit"]),
            "shift_x": float(fc["scene_cam_shift_x"]),
            "shift_y": float(fc["scene_cam_shift_y"]),
            "weight": 1.0,
        }

    prev_cam = sc.camera
    prev_rx, prev_ry, prev_rp = sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage
    prev_eng = sc.render.engine
    prev_fp = sc.render.filepath

    cam_data = bpy.data.cameras.new("I2H_MVGuideCam")
    cam_data.lens = 56.0
    cam_data.sensor_width = 36.0
    cam_data.sensor_height = 24.0
    cam_data.sensor_fit = "HORIZONTAL"
    cam_obj = bpy.data.objects.new("I2H_MVGuideCam", cam_data)
    sc.collection.objects.link(cam_obj)

    view_specs = [
        ("back", (0.0, 1.0, 0.05)),
        ("left", (1.0, 0.0, 0.05)),
        ("right", (-1.0, 0.0, 0.05)),
    ]
    try:
        sc.camera = cam_obj
        sc.render.resolution_x = int(resolution)
        sc.render.resolution_y = int(resolution)
        sc.render.resolution_percentage = 100
        for eng in ("CYCLES", "BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):
            try:
                sc.render.engine = eng
                break
            except TypeError:
                continue
        if sc.render.engine == "CYCLES":
            sc.cycles.samples = 16

        for vname, dvec in view_specs:
            v = Vector(dvec).normalized()
            cpos = target + v * dist
            cam_obj.location = cpos
            cam_obj.rotation_euler = (target - cpos).normalized().to_track_quat("-Z", "Y").to_euler()
            bpy.context.view_layer.update()

            gp = guides_dir / f"base_{vname}.png"
            sc.render.filepath = str(gp)
            bpy.ops.render.render(write_still=True)

            mw = cam_obj.matrix_world
            r_v = np.array(mw.to_3x3() @ Vector((1.0, 0.0, 0.0)), dtype=np.float32)
            u_v = np.array(mw.to_3x3() @ Vector((0.0, 1.0, 0.0)), dtype=np.float32)
            fw_v = np.array(mw.to_3x3() @ Vector((0.0, 0.0, -1.0)), dtype=np.float32)
            r_v /= np.linalg.norm(r_v) + 1e-8
            u_v /= np.linalg.norm(u_v) + 1e-8
            fw_v /= np.linalg.norm(fw_v) + 1e-8
            cameras_meta[vname] = {
                "image": str(mv_dir / f"{vname}.png"),
                "guide_image": str(gp),
                "R_w2c": np.stack([r_v, -u_v, fw_v], axis=0).tolist(),
                "cam_pos": [float(cpos.x), float(cpos.y), float(cpos.z)],
                "focal_mm": float(cam_data.lens),
                "sensor_w_mm": float(cam_data.sensor_width),
                "sensor_h_mm": float(cam_data.sensor_height),
                "sensor_fit": str(cam_data.sensor_fit),
                "shift_x": 0.0,
                "shift_y": 0.0,
                "weight": 0.85,
            }
    finally:
        sc.camera = prev_cam
        sc.render.resolution_x = prev_rx
        sc.render.resolution_y = prev_ry
        sc.render.resolution_percentage = prev_rp
        sc.render.engine = prev_eng
        sc.render.filepath = prev_fp
        bpy.data.objects.remove(cam_obj, do_unlink=True)
        bpy.data.cameras.remove(cam_data)

    cam_json = mv_dir / "multiview_cameras.json"
    cam_json.write_text(json.dumps(cameras_meta, indent=2), encoding="utf-8")
    return {
        "ok": True,
        "multiview_dir": str(mv_dir),
        "cameras_json": str(cam_json),
        "guides": {k: v.get("guide_image", v.get("image")) for k, v in cameras_meta.items()},
    }


def execute_hybrid_hair_edit(
    selected_components: list[str],
    operation: str = "regenerate",
    prompt: str = "",
    reference_image: str | Path | None = None,
    multiview_dir: str | Path | None = None,
    overrides: dict[str, Any] | None = None,
    scene: bpy.types.Scene | None = None,
    hair_name: str | None = None,
    work_dir: Path | None = None,
    pytorch_python: str | None = None,
    inherit_original_material: bool = True,
) -> dict[str, Any]:
    """End-to-end execution: ensure baseline export & labels -> run CUDA hybrid solver -> apply with full inheritance -> verify."""
    sc = scene or bpy.context.scene
    found = find_scene_metahuman_objects(sc, hair_name)
    hair_obj = found["hair"]
    if hair_obj is None:
        return {"ok": False, "error": "No MetaHuman hair object found in active scene."}

    repo_root = resolve_repo_root()
    wdir = work_dir or Path(hair_obj.get("i2h_work_dir") or resolve_output_dir(f"hair_editor_{sc.name.replace(' ', '_')}", repo_root))
    wdir.mkdir(parents=True, exist_ok=True)

    # Always operate from the pristine baseline backup if already edited before!
    if hair_obj.get("i2h_baseline_backup_data") and not (wdir / "base_groom_export.npz").is_file():
        revert_hair_to_baseline(sc, hair_obj.name)

    if not (wdir / "HairComponentManifest.json").is_file() or not (wdir / "base_groom_export.npz").is_file():
        analyze_scene_hair_components(sc, hair_obj.name, wdir, enable_highlight=False, pytorch_python=pytorch_python)

    py_exe = resolve_pytorch_python(pytorch_python)
    solver_script = resolve_engine_script("im2haircut_metahuman", "05_hybrid_modify_groom.py", repo_root)
    if py_exe is None or not py_exe.is_file():
        return {"ok": False, "error": "CUDA PyTorch Python executable not found."}
    if not solver_script.is_file():
        return {"ok": False, "error": f"Hybrid solver script missing: {solver_script}"}

    bundle_dir = wdir / "hybrid_bundle"
    bundle_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        str(py_exe),
        str(solver_script),
        "--base_groom_npz", str(wdir / "base_groom_export.npz"),
        "--component_labels_npz", str(wdir / "component_labels.npz"),
        "--component_manifest", str(wdir / "HairComponentManifest.json"),
        "--metahuman_npz", str(wdir / "active_metahuman.npz"),
        "--components", ",".join(selected_components),
        "--operation", str(operation),
        "--prompt", str(prompt),
        "--out_dir", str(bundle_dir),
    ]
    if reference_image:
        ref_p = Path(bpy.path.abspath(str(reference_image)))
        if ref_p.is_file():
            cmd.extend(["--reference_image", str(ref_p)])
    # Auto-detect sibling `multiview_refs` folder inside `wdir` if not explicitly specified!
    mv_path = Path(bpy.path.abspath(str(multiview_dir))) if multiview_dir else (wdir / "multiview_refs")
    if mv_path.is_dir():
        cmd.extend(["--multiview_dir", str(mv_path)])
    if overrides:
        ov_p = bundle_dir / "agent_overrides.json"
        ov_p.write_text(json.dumps(overrides, indent=2), encoding="utf-8")
        cmd.extend(["--overrides_json", str(ov_p)])

    proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if proc.returncode != 0:
        return {
            "ok": False,
            "error": f"Hybrid CUDA solver failed (rc={proc.returncode}): {proc.stderr[-800:]}",
            "stdout": proc.stdout[-800:],
        }

    applied = apply_hybrid_groom_bundle(
        bundle_dir=bundle_dir,
        scene=sc,
        hair_name=hair_obj.name,
        inherit_original_material=inherit_original_material,
    )
    verification = verify_hair_integrity(sc, hair_obj.name)
    manifest = json.loads((bundle_dir / "HybridGroomManifest.json").read_text(encoding="utf-8"))

    return {
        "ok": applied["ok"] and verification["ok"],
        "bundle_dir": str(bundle_dir),
        "applied": applied,
        "verification": verification,
        "solver_manifest": manifest,
        "diag_image": str(bundle_dir / "diag_hybrid_groom.png") if (bundle_dir / "diag_hybrid_groom.png").is_file() else "",
    }
