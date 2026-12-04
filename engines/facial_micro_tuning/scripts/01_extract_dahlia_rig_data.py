"""Extract neutral MetaHuman head/eye geometry, UV layout, seam masks, and OpenRigLogic Jacobian from Blender 5.2."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import bpy
import bmesh
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = REPO_ROOT / "outputs" / "workspace_data" / "rig_cache"

# Key symmetric & asymmetric FaceBoard controls covering resting mood, eyelid weight, gaze, brow poise, lip volume/poise, and jaw
KEY_CONTROLS: list[tuple[str, list[tuple[str, str, float]], tuple[float, float]]] = [
    # (basis_name, [(pose_bone_name, axis, scale), ...], (min_val, max_val))
    ("blink_sym", [("CTRL_L_eye_blink", "y", 1.0), ("CTRL_R_eye_blink", "y", 1.0)], (-0.25, 0.65)),
    ("blink_asym", [("CTRL_L_eye_blink", "y", 1.0), ("CTRL_R_eye_blink", "y", -1.0)], (-0.20, 0.20)),
    ("eyelid_upper_sym", [("CTRL_L_eye_eyelidU", "y", 1.0), ("CTRL_R_eye_eyelidU", "y", 1.0)], (-0.60, 0.60)),
    ("eyelid_lower_sym", [("CTRL_L_eye_eyelidD", "y", 1.0), ("CTRL_R_eye_eyelidD", "y", 1.0)], (-0.50, 0.60)),
    ("squint_inner_sym", [("CTRL_L_eye_squintInner", "y", 1.0), ("CTRL_R_eye_squintInner", "y", 1.0)], (0.0, 0.65)),
    ("cheek_raise_sym", [("CTRL_L_eye_cheekRaise", "y", 1.0), ("CTRL_R_eye_cheekRaise", "y", 1.0)], (0.0, 0.50)),
    ("pupil_sym", [("CTRL_L_eye_pupil", "y", 1.0), ("CTRL_R_eye_pupil", "y", 1.0)], (-0.60, 0.80)),
    ("eye_gaze_x", [("CTRL_C_eye", "x", 1.0)], (-0.35, 0.35)),
    ("eye_gaze_y", [("CTRL_C_eye", "y", 1.0)], (-0.35, 0.35)),
    ("brow_down_sym", [("CTRL_L_brow_down", "y", 1.0), ("CTRL_R_brow_down", "y", 1.0)], (0.0, 0.65)),
    ("brow_raise_in_sym", [("CTRL_L_brow_raiseIn", "y", 1.0), ("CTRL_R_brow_raiseIn", "y", 1.0)], (0.0, 0.65)),
    ("brow_raise_out_sym", [("CTRL_L_brow_raiseOut", "y", 1.0), ("CTRL_R_brow_raiseOut", "y", 1.0)], (0.0, 0.65)),
    ("brow_lateral_sym", [("CTRL_L_brow_lateral", "y", 1.0), ("CTRL_R_brow_lateral", "y", 1.0)], (0.0, 0.55)),
    ("mouth_corner_pull_sym", [("CTRL_L_mouth_cornerPull", "y", 1.0), ("CTRL_R_mouth_cornerPull", "y", 1.0)], (0.0, 0.45)),
    ("mouth_corner_pull_asym", [("CTRL_L_mouth_cornerPull", "y", 1.0), ("CTRL_R_mouth_cornerPull", "y", -1.0)], (-0.20, 0.20)),
    ("mouth_corner_depress_sym", [("CTRL_L_mouth_cornerDepress", "y", 1.0), ("CTRL_R_mouth_cornerDepress", "y", 1.0)], (0.0, 0.45)),
    ("mouth_press_u_sym", [("CTRL_L_mouth_lipsPressU", "y", 1.0), ("CTRL_R_mouth_lipsPressU", "y", 1.0)], (0.0, 0.55)),
    ("mouth_thickness_u_sym", [("CTRL_L_mouth_thicknessU", "y", 1.0), ("CTRL_R_mouth_thicknessU", "y", 1.0)], (-0.85, 0.50)),
    ("mouth_thickness_d_sym", [("CTRL_L_mouth_thicknessD", "y", 1.0), ("CTRL_R_mouth_thicknessD", "y", 1.0)], (-0.85, 0.50)),
    ("mouth_thickness_in_u", [("CTRL_L_mouth_thicknessInwardU", "y", 1.0), ("CTRL_R_mouth_thicknessInwardU", "y", 1.0)], (-0.60, 0.60)),
    ("mouth_thickness_in_d", [("CTRL_L_mouth_thicknessInwardD", "y", 1.0), ("CTRL_R_mouth_thicknessInwardD", "y", 1.0)], (-0.60, 0.60)),
    ("mouth_roll_u", [("CTRL_L_mouth_lipsRollU", "y", 1.0), ("CTRL_R_mouth_lipsRollU", "y", 1.0)], (-0.65, 0.55)),
    ("mouth_roll_d", [("CTRL_L_mouth_lipsRollD", "y", 1.0), ("CTRL_R_mouth_lipsRollD", "y", 1.0)], (-0.65, 0.55)),
    ("mouth_push_pull_u", [("CTRL_L_mouth_pushPullU", "y", 1.0), ("CTRL_R_mouth_pushPullU", "y", 1.0)], (-0.60, 0.60)),
    ("mouth_push_pull_d", [("CTRL_L_mouth_pushPullD", "y", 1.0), ("CTRL_R_mouth_pushPullD", "y", 1.0)], (-0.60, 0.60)),
    ("mouth_stretch_sym", [("CTRL_L_mouth_stretch", "y", 1.0), ("CTRL_R_mouth_stretch", "y", 1.0)], (0.0, 0.45)),
    ("mouth_purse_sym", [("CTRL_L_mouth_purseU", "y", 1.0), ("CTRL_R_mouth_purseU", "y", 1.0), ("CTRL_L_mouth_purseD", "y", 1.0), ("CTRL_R_mouth_purseD", "y", 1.0)], (0.0, 0.45)),
    ("jaw_open", [("CTRL_C_jaw", "y", 1.0)], (0.0, 0.25)),
    ("jaw_chin_compress", [("CTRL_L_jaw_chinCompress", "y", 1.0), ("CTRL_R_jaw_chinCompress", "y", 1.0)], (0.0, 0.55)),
]


def _triangulate_mesh_with_uv(obj: bpy.types.Object, dg: bpy.types.Depsgraph) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return `(verts_world [N,3], faces_v [F,3], uv_coords [U,2], faces_uv [F,3])`."""
    eval_obj = obj.evaluated_get(dg)
    mesh = eval_obj.to_mesh()
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.triangulate(bm, faces=bm.faces[:], quad_method="BEAUTY", ngon_method="BEAUTY")
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    mw = np.array(eval_obj.matrix_world, dtype=np.float32)
    verts_local = np.array([v.co[:] for v in bm.verts], dtype=np.float32)
    ones = np.ones((len(verts_local), 1), dtype=np.float32)
    verts_world = (np.hstack([verts_local, ones]) @ mw.T)[:, :3]

    uv_layer = bm.loops.layers.uv.get("DiffuseUV") or bm.loops.layers.uv.active
    faces_v = np.zeros((len(bm.faces), 3), dtype=np.int32)
    faces_uv = np.zeros((len(bm.faces), 3), dtype=np.int32)
    uv_list: list[tuple[float, float]] = []
    uv_map_dict: dict[tuple[int, float, float], int] = {}

    for fi, f in enumerate(bm.faces):
        for li, loop in enumerate(f.loops):
            vi = loop.vert.index
            faces_v[fi, li] = vi
            if uv_layer is not None:
                uv = loop[uv_layer].uv
                key = (vi, round(float(uv.x), 6), round(float(uv.y), 6))
            else:
                key = (vi, 0.0, 0.0)
            uvi = uv_map_dict.get(key)
            if uvi is None:
                uvi = len(uv_list)
                uv_map_dict[key] = uvi
                uv_list.append((key[1], key[2]))
            faces_uv[fi, li] = uvi

    uv_coords = np.array(uv_list, dtype=np.float32)
    bm.free()
    eval_obj.to_mesh_clear()
    return verts_world, faces_v, uv_coords, faces_uv


def _eval_world_verts(obj: bpy.types.Object, dg: bpy.types.Depsgraph) -> np.ndarray:
    eval_obj = obj.evaluated_get(dg)
    n = len(eval_obj.data.vertices)
    buf = np.zeros(n * 3, dtype=np.float32)
    eval_obj.data.vertices.foreach_get("co", buf)
    pts = buf.reshape(n, 3)
    mw = np.array(eval_obj.matrix_world, dtype=np.float32)
    return (np.hstack([pts, np.ones((n, 1), dtype=np.float32)]) @ mw.T)[:, :3]


def _force_eval() -> bpy.types.Depsgraph:
    bpy.context.view_layer.update()
    if hasattr(bpy.ops, "character_dna") and hasattr(bpy.ops.character_dna, "force_evaluate"):
        try:
            bpy.ops.character_dna.force_evaluate("EXEC_DEFAULT")
        except Exception:
            pass
    bpy.context.view_layer.update()
    return bpy.context.evaluated_depsgraph_get()


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    gui = bpy.data.objects["dahlia_char_face_gui"]
    head = bpy.data.objects["dahlia_char_head_lod0_mesh"]
    body = bpy.data.objects["dahlia_char_body_lod0_mesh"]
    eye_l = bpy.data.objects["dahlia_char_eyeLeft_lod0_mesh"]
    eye_r = bpy.data.objects["dahlia_char_eyeRight_lod0_mesh"]

    # Zero all FaceBoard controls first
    for pb in gui.pose.bones:
        pb.location = (0.0, 0.0, 0.0)

    dg = _force_eval()
    head_v0, head_f, head_uv, head_f_uv = _triangulate_mesh_with_uv(head, dg)
    eye_l_v0, eye_l_f, eye_l_uv, eye_l_f_uv = _triangulate_mesh_with_uv(eye_l, dg)
    eye_r_v0, eye_r_f, eye_r_uv, eye_r_f_uv = _triangulate_mesh_with_uv(eye_r, dg)
    body_v0 = _eval_world_verts(body, dg)

    # Rest-space head vertices (local space before Armature)
    rest_buf = np.zeros(len(head.data.vertices) * 3, dtype=np.float32)
    head.data.vertices.foreach_get("co", rest_buf)
    head_rest_local = rest_buf.reshape(-1, 3)
    head_mw = np.array(head.matrix_world, dtype=np.float32)

    # Identify neck-seam vertices where head meets body (< 2.5 mm to body_lod0_mesh) using Blender's native C KDTree
    from mathutils.kdtree import KDTree
    kd = KDTree(len(body_v0))
    for bi, bco in enumerate(body_v0):
        kd.insert(bco, bi)
    kd.balance()
    dists_to_body = np.array([kd.find(hco)[2] for hco in head_v0], dtype=np.float32)
    neck_seam_mask = (dists_to_body < 0.0025).astype(np.float32)

    # Identify inner-mouth / eye-socket / nostril interior vertices via UV & geometry
    # Per vertex primary UV (average of loops, or first loop)
    vert_uv = np.zeros((len(head_v0), 2), dtype=np.float32)
    vert_uv_counts = np.zeros(len(head_v0), dtype=np.int32)
    for fi in range(len(head_f)):
        for k in range(3):
            vi = head_f[fi, k]
            uvi = head_f_uv[fi, k]
            vert_uv[vi] += head_uv[uvi]
            vert_uv_counts[vi] += 1
    vert_uv /= np.maximum(1, vert_uv_counts[:, None])

    # In MetaHuman DiffuseUV, inner mouth bag & eye socket caps sit in upper left/right corners:
    # (u < 0.14 or u > 0.86) and v > 0.80
    mouth_socket_cap_mask = (((vert_uv[:, 0] < 0.145) | (vert_uv[:, 0] > 0.855)) & (vert_uv[:, 1] > 0.78)).astype(np.float32)

    # Sample OpenRigLogic finite-difference Jacobians for each control
    # Some controls are bidirectional (-1..1), others unidirectional (0..1)
    K = len(KEY_CONTROLS)
    basis_pos_head = np.zeros((K, len(head_v0), 3), dtype=np.float32)
    basis_neg_head = np.zeros((K, len(head_v0), 3), dtype=np.float32)
    basis_pos_eyel = np.zeros((K, len(eye_l_v0), 3), dtype=np.float32)
    basis_neg_eyel = np.zeros((K, len(eye_l_v0), 3), dtype=np.float32)
    basis_pos_eyer = np.zeros((K, len(eye_r_v0), 3), dtype=np.float32)
    basis_neg_eyer = np.zeros((K, len(eye_r_v0), 3), dtype=np.float32)

    ctrl_meta = []
    step = 0.5
    for ki, (cname, bindings, bounds) in enumerate(KEY_CONTROLS):
        # Positive probe
        if bounds[1] > 1e-4:
            probe = min(step, bounds[1])
            for bname, axis, scale in bindings:
                pb = gui.pose.bones.get(bname)
                if pb is not None:
                    setattr(pb.location, axis, probe * scale)
            dg_p = _force_eval()
            basis_pos_head[ki] = (_eval_world_verts(head, dg_p) - head_v0) / probe
            basis_pos_eyel[ki] = (_eval_world_verts(eye_l, dg_p) - eye_l_v0) / probe
            basis_pos_eyer[ki] = (_eval_world_verts(eye_r, dg_p) - eye_r_v0) / probe
            for bname, axis, _ in bindings:
                pb = gui.pose.bones.get(bname)
                if pb is not None:
                    setattr(pb.location, axis, 0.0)

        # Negative probe
        if bounds[0] < -1e-4:
            probe = max(-step, bounds[0])  # negative value
            for bname, axis, scale in bindings:
                pb = gui.pose.bones.get(bname)
                if pb is not None:
                    setattr(pb.location, axis, probe * scale)
            dg_n = _force_eval()
            # Store dV / d(-c) so V(c) = V0 + max(c,0)*basis_pos + max(-c,0)*basis_neg
            basis_neg_head[ki] = (_eval_world_verts(head, dg_n) - head_v0) / abs(probe)
            basis_neg_eyel[ki] = (_eval_world_verts(eye_l, dg_n) - eye_l_v0) / abs(probe)
            basis_neg_eyer[ki] = (_eval_world_verts(eye_r, dg_n) - eye_r_v0) / abs(probe)
            for bname, axis, _ in bindings:
                pb = gui.pose.bones.get(bname)
                if pb is not None:
                    setattr(pb.location, axis, 0.0)

        max_disp_mm = float(max(np.max(np.linalg.norm(basis_pos_head[ki], axis=-1)), np.max(np.linalg.norm(basis_neg_head[ki], axis=-1))) * 1000.0)
        ctrl_meta.append({
            "index": ki,
            "name": cname,
            "bindings": bindings,
            "bounds": list(bounds),
            "max_disp_mm_per_unit": round(max_disp_mm, 3),
        })
        print(f"  [RigLogic Basis {ki:02d}] {cname:26s} max_disp={max_disp_mm:.2f} mm/unit")

    # Reset and evaluate once more
    _force_eval()

    # Extract facial bone positions on dahlia_char_head_rig to automatically anchor anatomical landmarks!
    head_rig = bpy.data.objects["dahlia_char_head_rig"]
    rig_mw = head_rig.matrix_world
    bone_positions: dict[str, list[float]] = {}
    for pb in head_rig.pose.bones:
        wpos = rig_mw @ pb.head
        bone_positions[pb.name] = [float(wpos.x), float(wpos.y), float(wpos.z)]

    # Save texture paths from dahlia_assembled.blend
    tex_paths: dict[str, str] = {}
    for img in bpy.data.images:
        if img.filepath:
            abs_p = Path(bpy.path.abspath(img.filepath))
            if abs_p.is_file():
                tex_paths[img.name] = str(abs_p.resolve())

    np.savez_compressed(
        OUT_DIR / "dahlia_rig_data.npz",
        head_v0=head_v0,
        head_rest_local=head_rest_local,
        head_mw=head_mw,
        head_f=head_f,
        head_uv=head_uv,
        head_f_uv=head_f_uv,
        vert_uv=vert_uv,
        neck_seam_mask=neck_seam_mask,
        mouth_socket_cap_mask=mouth_socket_cap_mask,
        dists_to_body=dists_to_body.astype(np.float32),
        eye_l_v0=eye_l_v0,
        eye_l_f=eye_l_f,
        eye_l_uv=eye_l_uv,
        eye_l_f_uv=eye_l_f_uv,
        eye_r_v0=eye_r_v0,
        eye_r_f=eye_r_f,
        eye_r_uv=eye_r_uv,
        eye_r_f_uv=eye_r_f_uv,
        basis_pos_head=basis_pos_head,
        basis_neg_head=basis_neg_head,
        basis_pos_eyel=basis_pos_eyel,
        basis_neg_eyel=basis_neg_eyel,
        basis_pos_eyer=basis_pos_eyer,
        basis_neg_eyer=basis_neg_eyer,
    )

    meta = {
        "head_vertex_count": int(len(head_v0)),
        "head_face_count": int(len(head_f)),
        "neck_seam_vertex_count": int(np.sum(neck_seam_mask > 0.5)),
        "controls": ctrl_meta,
        "bone_positions": bone_positions,
        "texture_paths": tex_paths,
    }
    (OUT_DIR / "dahlia_rig_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved rig cache -> {OUT_DIR / 'dahlia_rig_data.npz'} (seam_verts={meta['neck_seam_vertex_count']})")


if __name__ == "__main__":
    main()
