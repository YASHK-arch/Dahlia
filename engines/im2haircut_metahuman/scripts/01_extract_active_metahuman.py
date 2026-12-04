"""Extract active MetaHuman head, body, scalp dome, DiffuseUV, and 3D anatomical anchors from any Blender scene.

Can be executed standalone via Blender 5.2 CLI:
  blender -b <scene.blend> -P scripts/01_extract_active_metahuman.py -- --out workspace_data/active_metahuman
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import bpy
from mathutils import Vector
import numpy as np


def detect_active_metahuman_prefix(preferred_prefix: str | None = None) -> str:
    """Auto-detect the active MetaHuman character prefix (`<char>_head_lod0_mesh`) in the current scene."""
    if preferred_prefix and bpy.data.objects.get(f"{preferred_prefix}_head_lod0_mesh") is not None:
        return preferred_prefix

    active = bpy.context.active_object
    if active is not None:
        for suffix in ("_head_lod0_mesh", "_body_lod0_mesh", "_face_gui", "_hair", "_i2h_hair", "_head_rig"):
            if active.name.endswith(suffix):
                cand = active.name[: -len(suffix)]
                if bpy.data.objects.get(f"{cand}_head_lod0_mesh") is not None:
                    return cand

    for obj in bpy.data.objects:
        if obj.type == "MESH" and obj.name.endswith("_head_lod0_mesh"):
            return obj.name[: -len("_head_lod0_mesh")]
    raise RuntimeError("No MetaHuman `<char>_head_lod0_mesh` found in the active Blender scene.")


def extract_active_metahuman_to_dir(
    out_dir: Path,
    character_prefix: str | None = None,
) -> dict[str, object]:
    """Extract world-space head/body geometry, DiffuseUV, existing hairline anchors & facial rig landmarks."""
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = detect_active_metahuman_prefix(character_prefix)

    head_obj = bpy.data.objects[f"{prefix}_head_lod0_mesh"]
    body_obj = bpy.data.objects.get(f"{prefix}_body_lod0_mesh")
    eye_l_obj = bpy.data.objects.get(f"{prefix}_eyeLeft_lod0_mesh")
    eye_r_obj = bpy.data.objects.get(f"{prefix}_eyeRight_lod0_mesh")
    orig_hair_obj = bpy.data.objects.get(f"{prefix}_hair")

    # Temporarily evaluate head at base level (`FMT_MultiresSculpt` level 0 or base mesh + Armature) so topology stays 24k
    mr = head_obj.modifiers.get("FMT_MultiresSculpt")
    old_lvl = (mr.levels, mr.render_levels) if mr is not None else None
    if mr is not None:
        mr.levels = 0
        mr.render_levels = 0
    bpy.context.view_layer.update()

    dg = bpy.context.evaluated_depsgraph_get()
    eval_head = head_obj.evaluated_get(dg)
    h_mesh = eval_head.data

    n_hv = len(h_mesh.vertices)
    h_v = np.empty(n_hv * 3, dtype=np.float32)
    h_mesh.vertices.foreach_get("co", h_v)
    h_v = h_v.reshape(-1, 3)
    h_mw = np.array(eval_head.matrix_world, dtype=np.float32)
    h_v_w = (np.hstack([h_v, np.ones((n_hv, 1), dtype=np.float32)]) @ h_mw.T)[:, :3]

    h_n = np.empty(n_hv * 3, dtype=np.float32)
    h_mesh.vertices.foreach_get("normal", h_n)
    h_n_w = (h_n.reshape(-1, 3) @ h_mw[:3, :3].T)
    h_n_w /= np.linalg.norm(h_n_w, axis=-1, keepdims=True) + 1e-8

    h_mesh.calc_loop_triangles()
    n_ht = len(h_mesh.loop_triangles)
    h_f = np.empty(n_ht * 3, dtype=np.int32)
    h_f_loops = np.empty(n_ht * 3, dtype=np.int32)
    h_mesh.loop_triangles.foreach_get("vertices", h_f)
    h_mesh.loop_triangles.foreach_get("loops", h_f_loops)
    h_f = h_f.reshape(-1, 3)
    h_f_loops = h_f_loops.reshape(-1, 3)

    uv_layer = h_mesh.uv_layers.get("DiffuseUV") or h_mesh.uv_layers.active
    n_hl = len(h_mesh.loops)
    loop_uv = np.zeros(n_hl * 2, dtype=np.float32)
    if uv_layer is not None:
        uv_layer.data.foreach_get("uv", loop_uv)
    loop_uv = loop_uv.reshape(-1, 2)
    h_v_uv = np.zeros((n_hv, 2), dtype=np.float32)
    h_v_uv[h_f.ravel()] = loop_uv[h_f_loops.ravel()]

    if mr is not None and old_lvl is not None:
        mr.levels, mr.render_levels = old_lvl

    # Extract upper torso / neck / shoulders from body mesh for shoulder & neck SDF collision!
    if body_obj is not None:
        eval_body = body_obj.evaluated_get(dg)
        b_mesh = eval_body.data
        n_bv = len(b_mesh.vertices)
        b_v = np.empty(n_bv * 3, dtype=np.float32)
        b_mesh.vertices.foreach_get("co", b_v)
        b_mw = np.array(eval_body.matrix_world, dtype=np.float32)
        b_v_w = (np.hstack([b_v.reshape(-1, 3), np.ones((n_bv, 1), dtype=np.float32)]) @ b_mw.T)[:, :3]
        b_mesh.calc_loop_triangles()
        n_bt = len(b_mesh.loop_triangles)
        b_f = np.empty(n_bt * 3, dtype=np.int32)
        b_mesh.loop_triangles.foreach_get("vertices", b_f)
        b_f = b_f.reshape(-1, 3)
    else:
        b_v_w = np.zeros((0, 3), dtype=np.float32)
        b_f = np.zeros((0, 3), dtype=np.int32)

    # Filter upper body vertices (chest/shoulders/neck above Z_min = head_min_z - 0.32m) for fast collision checks
    z_top = float(h_v_w[:, 2].max())
    z_bot_head = float(h_v_w[:, 2].min())
    upper_mask = b_v_w[:, 2] >= (z_bot_head - 0.32) if len(b_v_w) else np.zeros((0,), dtype=bool)
    b_upper_v = b_v_w[upper_mask].astype(np.float32)

    # Extract existing `<char>_hair` root cloud if present (helps localize natural MetaHuman hairline dome across rigs!)
    if orig_hair_obj is not None and orig_hair_obj.type == "CURVES" and len(orig_hair_obj.data.curves) > 0:
        c_data = orig_hair_obj.data
        offs = np.empty(len(c_data.curves), dtype=np.int32)
        c_data.curves.foreach_get("first_point_index", offs)
        pts = np.empty(len(c_data.points) * 3, dtype=np.float32)
        c_data.points.foreach_get("position", pts)
        hmw = np.array(orig_hair_obj.matrix_world, dtype=np.float32)
        r_loc = pts.reshape(-1, 3)[offs[:: max(1, len(offs) // 4000)]]
        ref_roots_w = (np.hstack([r_loc, np.ones((len(r_loc), 1), dtype=np.float32)]) @ hmw.T)[:, :3].astype(np.float32)
    else:
        ref_roots_w = np.zeros((0, 3), dtype=np.float32)

    # Compute exact 3D facial anchors on the active MetaHuman for reliable single-image PnP alignment!
    eye_l_c = np.mean([(eye_l_obj.matrix_world @ v.co)[:] for v in eye_l_obj.data.vertices], axis=0) if eye_l_obj else np.array([0.032, -0.09, z_top - 0.125])
    eye_r_c = np.mean([(eye_r_obj.matrix_world @ v.co)[:] for v in eye_r_obj.data.vertices], axis=0) if eye_r_obj else np.array([-0.032, -0.09, z_top - 0.125])

    # Midface geometric landmarks detected directly from rest head geometry (independent of UV layout!)
    mid_band = np.abs(h_v_w[:, 0]) < 0.008
    front_face = mid_band & (h_v_w[:, 1] < -0.06)
    nose_region = front_face & (h_v_w[:, 2] < float(eye_l_c[2]) - 0.015) & (h_v_w[:, 2] > float(eye_l_c[2]) - 0.065)
    nose_tip = h_v_w[nose_region][np.argmin(h_v_w[nose_region, 1])] if np.any(nose_region) else np.array([0.0, -0.145, z_top - 0.155])

    chin_region = front_face & (h_v_w[:, 2] < float(nose_tip[2]) - 0.055) & (h_v_w[:, 2] > float(nose_tip[2]) - 0.105)
    chin_pt = h_v_w[chin_region][np.argmin(h_v_w[chin_region, 1])] if np.any(chin_region) else np.array([0.0, -0.115, z_top - 0.23])

    l_ear_zone = (h_v_w[:, 0] > 0.068) & (np.abs(h_v_w[:, 2] - float(eye_l_c[2]) + 0.015) < 0.025)
    r_ear_zone = (h_v_w[:, 0] < -0.068) & (np.abs(h_v_w[:, 2] - float(eye_r_c[2]) + 0.015) < 0.025)
    ear_l_pt = np.mean(h_v_w[l_ear_zone], axis=0) if np.any(l_ear_zone) else np.array([0.075, -0.02, float(eye_l_c[2]) - 0.01])
    ear_r_pt = np.mean(h_v_w[r_ear_zone], axis=0) if np.any(r_ear_zone) else np.array([-0.075, -0.02, float(eye_r_c[2]) - 0.01])

    # Estimate crown & occipital points automatically
    crown_top = h_v_w[np.argmax(h_v_w[:, 2])]
    occ_region = (np.abs(h_v_w[:, 0]) < 0.015) & (h_v_w[:, 1] > 0.02) & (h_v_w[:, 2] > float(eye_l_c[2]) - 0.01) & (h_v_w[:, 2] < float(crown_top[2]) - 0.02)
    occ_back = h_v_w[occ_region][np.argmax(h_v_w[occ_region, 1])] if np.any(occ_region) else np.array([0.0, 0.085, float(crown_top[2]) - 0.065])

    # Facial skin core mask vs. cranial scalp mask using both anatomical planes & DiffuseUV
    # Notice in MetaHuman DiffuseUV: `u ~ 0.5, v_top ~ 0.30..0.70` is face; cranial scalp is top (`v > 0.68` or `|u - 0.5| > 0.20`) and upper/back skull!
    # We compute anatomical cranial scalp directly in 3D head-local normalized coords so it works on EVERY MetaHuman!
    head_center = np.array([
        0.5 * float(eye_l_c[0] + eye_r_c[0]),
        float(0.5 * (float(crown_top[1]) + float(occ_back[1]))),
        float(0.5 * (float(crown_top[2]) + float(chin_pt[2]))),
    ], dtype=np.float32)

    npz_path = out_dir / "active_metahuman.npz"
    np.savez_compressed(
        npz_path,
        head_v=h_v_w.astype(np.float32),
        head_n=h_n_w.astype(np.float32),
        head_f=h_f.astype(np.int32),
        head_v_uv=h_v_uv.astype(np.float32),
        body_upper_v=b_upper_v.astype(np.float32),
        ref_hair_roots=ref_roots_w.astype(np.float32),
        eye_l=np.asarray(eye_l_c, dtype=np.float32),
        eye_r=np.asarray(eye_r_c, dtype=np.float32),
        nose_tip=np.asarray(nose_tip, dtype=np.float32),
        chin=np.asarray(chin_pt, dtype=np.float32),
        ear_l=np.asarray(ear_l_pt, dtype=np.float32),
        ear_r=np.asarray(ear_r_pt, dtype=np.float32),
        crown_top=np.asarray(crown_top, dtype=np.float32),
        occipital=np.asarray(occ_back, dtype=np.float32),
        head_center=head_center.astype(np.float32),
    )

    meta = {
        "character_prefix": prefix,
        "head_object": head_obj.name,
        "body_object": body_obj.name if body_obj else None,
        "head_vertex_count": int(n_hv),
        "head_triangle_count": int(n_ht),
        "body_upper_vertex_count": int(len(b_upper_v)),
        "ref_hair_roots_count": int(len(ref_roots_w)),
        "crown_top_world": [round(float(x), 4) for x in crown_top],
        "occipital_world": [round(float(x), 4) for x in occ_back],
        "eye_l_world": [round(float(x), 4) for x in eye_l_c],
        "eye_r_world": [round(float(x), 4) for x in eye_r_c],
        "nose_tip_world": [round(float(x), 4) for x in nose_tip],
        "chin_world": [round(float(x), 4) for x in chin_pt],
    }
    meta_path = out_dir / "active_metahuman_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[I2H Extract] Exported '{prefix}' -> {npz_path} ({n_hv} verts, {len(b_upper_v)} upper-body pts)")
    return meta


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        default=str(Path(__file__).resolve().parents[3] / "outputs" / "workspace_data" / "active_metahuman"),
    )
    parser.add_argument("--char", default=None)
    args = parser.parse_args(argv)
    extract_active_metahuman_to_dir(Path(args.out), character_prefix=args.char)


if __name__ == "__main__":
    main()
