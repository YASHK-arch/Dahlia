"""Core Blender applicator for Facial Micro-Tuning bundles (non-destructive GeometryNodes ΔV, RigLogic Mood, 4K PBR, & Studio Optics)."""

from __future__ import annotations

import contextlib
import json
import math
from pathlib import Path
from typing import Any

import bpy
from mathutils import Vector
from mathutils.kdtree import KDTree
import numpy as np


ATTR_ORIG_CO = "fmt_orig_rest_co"
ATTR_DELTA_V = "fmt_delta_v"
MOD_MICRO_SCULPT = "FMT_MicroSculpt"
MOD_MULTIRES = "FMT_MultiresSculpt"
NG_MICRO_SCULPT = "FMT_RestSpaceMicroSculpt"
LIGHT_COL_NAME = "CA_Studio_Lights"


def _set_colorspace(image: bpy.types.Image, is_non_color: bool) -> None:
    candidates = ("Non-Color", "Raw", "Utility - Raw", "Generic Data") if is_non_color else ("sRGB", "sRGB - Display", "Utility - sRGB - Texture")
    for name in candidates:
        try:
            image.colorspace_settings.name = name
            return
        except TypeError:
            continue


def ensure_micro_sculpt_node_group() -> bpy.types.GeometryNodeTree:
    """Create or return `FMT_RestSpaceMicroSculpt` Geometry Nodes tree: `Pos + NamedAttr('fmt_delta_v') * Strength`."""
    ng = bpy.data.node_groups.get(NG_MICRO_SCULPT)
    if ng is not None and ng.bl_idname == "GeometryNodeTree":
        return ng  # type: ignore[return-value]

    ng = bpy.data.node_groups.new(NG_MICRO_SCULPT, "GeometryNodeTree")
    iface = ng.interface
    iface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    s_in = iface.new_socket(name="Strength", in_out="INPUT", socket_type="NodeSocketFloat")
    s_in.default_value = 1.0
    s_in.min_value = 0.0
    s_in.max_value = 2.0
    iface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")

    nodes = ng.nodes
    links = ng.links
    nodes.clear()

    n_in = nodes.new("NodeGroupInput")
    n_in.location = (-460, 0)

    n_attr = nodes.new("GeometryNodeInputNamedAttribute")
    n_attr.location = (-460, -180)
    n_attr.data_type = "FLOAT_VECTOR"
    n_attr.inputs["Name"].default_value = ATTR_DELTA_V
    attr_vec_out = next(s for s in n_attr.outputs if s.type == "VECTOR")

    n_scale = nodes.new("ShaderNodeVectorMath")
    n_scale.location = (-180, -140)
    n_scale.operation = "SCALE"
    scale_vec_in = next(s for s in n_scale.inputs if s.type == "VECTOR")
    scale_fac_in = next(s for s in n_scale.inputs if s.type == "VALUE")
    scale_vec_out = next(s for s in n_scale.outputs if s.type == "VECTOR")
    links.new(attr_vec_out, scale_vec_in)
    links.new(n_in.outputs["Strength"], scale_fac_in)

    n_setpos = nodes.new("GeometryNodeSetPosition")
    n_setpos.location = (100, 0)
    links.new(n_in.outputs["Geometry"], n_setpos.inputs["Geometry"])
    links.new(scale_vec_out, n_setpos.inputs["Offset"])

    n_out = nodes.new("NodeGroupOutput")
    n_out.location = (340, 0)
    links.new(n_setpos.outputs["Geometry"], n_out.inputs["Geometry"])
    return ng  # type: ignore[return-value]


def _find_strength_socket_id(ng: bpy.types.NodeTree) -> str:
    for item in ng.interface.items_tree:
        if getattr(item, "item_type", "") == "SOCKET" and getattr(item, "in_out", "") == "INPUT" and item.name == "Strength":
            return item.identifier
    return "Socket_2"


def _attach_delta_attribute_and_modifier(obj: bpy.types.Object, delta_local: np.ndarray, strength: float) -> None:
    """Apply rest-space ΔV directly to `mesh.vertices` (backed up in `fmt_orig_rest_co`) so Multires Sculpt Mode works natively!"""
    mesh = obj.data
    if not isinstance(mesh, bpy.types.Mesh) or len(mesh.vertices) != len(delta_local):
        return

    # Remove legacy GeometryNodes modifier if present so Sculpt Mode has a pure [Armature, Multires] stack!
    old_mod = obj.modifiers.get(MOD_MICRO_SCULPT)
    if old_mod is not None:
        obj.modifiers.remove(old_mod)

    n_v = len(mesh.vertices)
    orig_attr = mesh.attributes.get(ATTR_ORIG_CO)
    if orig_attr is None:
        cur_co = np.zeros(n_v * 3, dtype=np.float32)
        mesh.vertices.foreach_get("co", cur_co)
        orig_attr = mesh.attributes.new(name=ATTR_ORIG_CO, type="FLOAT_VECTOR", domain="POINT")
        orig_attr.data.foreach_set("vector", cur_co)
    else:
        cur_co = np.zeros(n_v * 3, dtype=np.float32)
        orig_attr.data.foreach_get("vector", cur_co)

    dv_attr = mesh.attributes.get(ATTR_DELTA_V)
    if dv_attr is None:
        dv_attr = mesh.attributes.new(name=ATTR_DELTA_V, type="FLOAT_VECTOR", domain="POINT")
    dv_flat = delta_local.astype(np.float32).reshape(-1)

    # Groom-root protection: eyebrow/eyelash curves are bound with Deform Curves on Surface; a mm-scale ΔV gradient under
    # their roots shears/buries strands (thin, frayed brows). Fade ΔV to ~8% within ~13 mm of any brow/lash root.
    dv3 = dv_flat.reshape(-1, 3)
    root_pts = []
    for cobj in bpy.data.objects:
        if cobj.type == "CURVES" and (cobj.name.endswith("_eyebrows") or cobj.name.endswith("_eyelashes")):
            n_p = len(cobj.data.points)
            buf = np.zeros(n_p * 3, dtype=np.float32)
            cobj.data.attributes["position"].data.foreach_get("vector", buf)
            mw = np.array(cobj.matrix_world, dtype=np.float32)
            w = (np.hstack([buf.reshape(-1, 3), np.ones((n_p, 1), np.float32)]) @ mw.T)[:, :3]
            root_pts.append(w[::2])
    if root_pts:
        pts = np.concatenate(root_pts, axis=0)
        kd = KDTree(len(pts))
        for i, p in enumerate(pts):
            kd.insert(Vector(p.tolist()), i)
        kd.balance()
        hw = np.array(obj.matrix_world, dtype=np.float32)
        vloc = cur_co.reshape(-1, 3)
        vworld = (np.hstack([vloc, np.ones((n_v, 1), np.float32)]) @ hw.T)[:, :3]
        sigma = 0.0075
        fade = np.ones(n_v, dtype=np.float32)
        for i in range(n_v):
            _, _, d = kd.find(Vector(vworld[i].tolist()))
            fade[i] = 1.0 - 0.92 * math.exp(-(d * d) / (2.0 * sigma * sigma))
        dv3 = dv3 * fade[:, None]
        dv_flat = dv3.reshape(-1).astype(np.float32)

    dv_attr.data.foreach_set("vector", dv_flat)

    new_co = cur_co + float(strength) * dv_flat
    mesh.vertices.foreach_set("co", new_co.astype(np.float32))
    mesh.update()


PROXY_NAME = "FMT_GroomSurfaceProxy"


def rebind_groom_to_lowpoly_proxy(scene: bpy.types.Scene, head_obj: bpy.types.Object) -> None:
    """Bind eyebrow/lash/hair curves (Deform Curves on Surface) to an invisible Armature-only twin of the head.

    The 1.5M-vertex Multires surface changes the surface the groom was bound to, which shears brow strands.
    The proxy shares the head's mesh datablock (so rig + micro-sculpt ΔV still drive it) but has NO Multires.
    """
    proxy = bpy.data.objects.get(PROXY_NAME)
    if proxy is None:
        proxy = bpy.data.objects.new(PROXY_NAME, head_obj.data)
        for col in head_obj.users_collection:
            col.objects.link(proxy)
            break
        else:
            scene.collection.objects.link(proxy)
    proxy.parent = head_obj.parent
    proxy.matrix_world = head_obj.matrix_world.copy()
    for m in list(proxy.modifiers):
        proxy.modifiers.remove(m)
    for m in head_obj.modifiers:
        if m.type == "ARMATURE":
            pm = proxy.modifiers.new(name=m.name, type="ARMATURE")
            pm.object = m.object
            pm.use_vertex_groups = m.use_vertex_groups
    # Fully invisible to every ray type, but still evaluated (not hide_render / hide_viewport)
    for attr in ("visible_camera", "visible_diffuse", "visible_glossy", "visible_transmission", "visible_volume_scatter", "visible_shadow"):
        if hasattr(proxy, attr):
            setattr(proxy, attr, False)
    proxy.hide_select = True
    with contextlib.suppress(Exception):
        proxy.hide_set(True)

    for obj in bpy.data.objects:
        if obj.type == "CURVES" and obj.data.surface == head_obj:
            obj.data.surface = proxy


def apply_physical_multires_sculpt(
    scene: bpy.types.Scene,
    head_obj: bpy.types.Object,
    disp_png_path: Path,
    levels: int = 3,
    relief_scale: float = 1.0,
) -> int:
    """Bake 16-bit 4K lip sulci & micro-pores into a real 1.54M-vertex `MULTIRES` modifier for native Sculpt Mode!"""
    if not disp_png_path.is_file() or not isinstance(head_obj.data, bpy.types.Mesh):
        return 0

    if bpy.context.mode != "OBJECT":
        with contextlib.suppress(Exception):
            bpy.ops.object.mode_set(mode="OBJECT")

    # Remove existing Multires first so base rest-space ΔV cleanly propagates into fresh subdivision grids
    old_mr = head_obj.modifiers.get(MOD_MULTIRES)
    if old_mr is not None:
        head_obj.modifiers.remove(old_mr)

    # 1. Load 16-bit displacement map as Non-Color Blender Texture
    disp_img = bpy.data.images.load(str(disp_png_path.resolve()), check_existing=True)
    _set_colorspace(disp_img, is_non_color=True)

    tex = bpy.data.textures.new(name="TMP_FMT_MicroSculptTex", type="IMAGE")
    tex.image = disp_img
    if hasattr(tex, "extension"):
        tex.extension = "EXTEND"

    # 2. Build temporary un-rigged copy of head mesh with identical Catmull-Clark Subsurf + UV Displace
    tmp_mesh = head_obj.data.copy()
    tmp_obj = bpy.data.objects.new("TMP_FMT_HighPolySource", tmp_mesh)
    tmp_obj.matrix_world = head_obj.matrix_world.copy()
    scene.collection.objects.link(tmp_obj)

    sub = tmp_obj.modifiers.new(name="Subsurf", type="SUBSURF")
    sub.subdivision_type = "CATMULL_CLARK"
    sub.levels = levels
    sub.render_levels = levels

    disp = tmp_obj.modifiers.new(name="MicroRelief", type="DISPLACE")
    disp.texture = tex
    disp.texture_coords = "UV"
    disp.uv_layer = "DiffuseUV"
    disp.mid_level = 0.5
    # +/- 1.0 mm full range encoded in 16-bit PNG -> 0.0020m * relief_scale
    disp.strength = 0.0020 * float(relief_scale)

    if bpy.context.view_layer:
        bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    baked_high_mesh = bpy.data.meshes.new_from_object(tmp_obj.evaluated_get(dg))
    baked_high_obj = bpy.data.objects.new("TMP_FMT_BakedHigh", baked_high_mesh)
    baked_high_obj.matrix_world = head_obj.matrix_world.copy()
    scene.collection.objects.link(baked_high_obj)

    # 3. Create `FMT_MultiresSculpt` on `head_obj` (placed AFTER `Armature`) & reshape from `baked_high_obj`!
    mr = head_obj.modifiers.new(name=MOD_MULTIRES, type="MULTIRES")
    mr.show_only_control_edges = True

    bpy.ops.object.select_all(action="DESELECT")
    if bpy.context.view_layer:
        bpy.context.view_layer.objects.active = head_obj
    head_obj.select_set(True)
    for _ in range(levels):
        bpy.ops.object.multires_subdivide(modifier=MOD_MULTIRES, mode="CATMULL_CLARK")

    baked_high_obj.select_set(True)
    head_obj.select_set(True)
    if bpy.context.view_layer:
        bpy.context.view_layer.objects.active = head_obj
    bpy.ops.object.multires_reshape(modifier=MOD_MULTIRES)

    mr.levels = levels
    mr.sculpt_levels = levels
    mr.render_levels = levels
    vert_count = len(baked_high_mesh.vertices)

    rebind_groom_to_lowpoly_proxy(scene, head_obj)

    # 4. Clean up temporary helper objects, meshes, and legacy texture datablock
    bpy.ops.object.select_all(action="DESELECT")
    head_obj.select_set(True)
    bpy.data.objects.remove(baked_high_obj, do_unlink=True)
    bpy.data.meshes.remove(baked_high_mesh)
    bpy.data.objects.remove(tmp_obj, do_unlink=True)
    bpy.data.meshes.remove(tmp_mesh)
    bpy.data.textures.remove(tex)

    if bpy.context.view_layer:
        bpy.context.view_layer.update()
    return vert_count


def _transfer_head_delta_to_accessory_mesh(
    head_obj: bpy.types.Object,
    head_delta_world: np.ndarray,
    target_obj: bpy.types.Object,
    sigma_m: float = 0.006,
) -> np.ndarray:
    """Smooth Gaussian KNN interpolation of world-space ΔV from head mesh onto tearline (`eyeEdge`), `cartilage`, `eyelashes_lod0`, or `collider`."""
    h_mesh = head_obj.data
    h_n = len(h_mesh.vertices)
    h_buf = np.zeros(h_n * 3, dtype=np.float32)
    h_mesh.vertices.foreach_get("co", h_buf)
    h_mw = np.array(head_obj.matrix_world, dtype=np.float32)
    h_world = (np.hstack([h_buf.reshape(-1, 3), np.ones((h_n, 1), dtype=np.float32)]) @ h_mw.T)[:, :3]

    kd = KDTree(h_n)
    for i, co in enumerate(h_world):
        kd.insert(co, i)
    kd.balance()

    t_mesh = target_obj.data
    t_n = len(t_mesh.vertices)
    t_buf = np.zeros(t_n * 3, dtype=np.float32)
    t_mesh.vertices.foreach_get("co", t_buf)
    t_mw = np.array(target_obj.matrix_world, dtype=np.float32)
    t_world = (np.hstack([t_buf.reshape(-1, 3), np.ones((t_n, 1), dtype=np.float32)]) @ t_mw.T)[:, :3]

    out_world = np.zeros((t_n, 3), dtype=np.float32)
    inv_2s2 = 1.0 / (2.0 * sigma_m * sigma_m)
    for ti, tco in enumerate(t_world):
        hits = kd.find_n(tco, 8)
        w_sum = 0.0
        dv_acc = np.zeros(3, dtype=np.float32)
        min_d = hits[0][2] if hits else 1.0
        if min_d > 0.025:
            continue
        for _, hi, dist in hits:
            w = math.exp(-(dist * dist) * inv_2s2)
            dv_acc += w * head_delta_world[hi]
            w_sum += w
        if w_sum > 1e-8:
            out_world[ti] = dv_acc / w_sum

    r_inv = np.linalg.inv(t_mw[:3, :3]).astype(np.float32)
    return (out_world @ r_inv.T).astype(np.float32)


def update_micro_sculpt_strength(character_name: str, strength: float) -> None:
    """Live non-destructive update of rest-space ΔV across head and follower meshes."""
    suffixes = ("head_lod0_mesh", "head_collider", "eyeEdge_lod0_mesh", "cartilage_lod0_mesh", "eyelashes_lod0_mesh")
    for suf in suffixes:
        obj = bpy.data.objects.get(f"{character_name}_{suf}")
        if obj is None or not isinstance(obj.data, bpy.types.Mesh):
            continue
        mesh = obj.data
        orig_attr = mesh.attributes.get(ATTR_ORIG_CO)
        dv_attr = mesh.attributes.get(ATTR_DELTA_V)
        if orig_attr is not None and dv_attr is not None:
            n_v = len(mesh.vertices)
            orig_co = np.zeros(n_v * 3, dtype=np.float32)
            dv_co = np.zeros(n_v * 3, dtype=np.float32)
            orig_attr.data.foreach_get("vector", orig_co)
            dv_attr.data.foreach_get("vector", dv_co)
            mesh.vertices.foreach_set("co", (orig_co + float(strength) * dv_co).astype(np.float32))
            mesh.update()
            obj.update_tag()


def apply_mood_controls(character_name: str, pose_bones_dict: dict[str, dict[str, float]], mood_strength: float = 1.0) -> None:
    """Apply solved resting expression & mood controls onto `<char>_face_gui` and force OpenRigLogic evaluation."""
    gui = bpy.data.objects.get(f"{character_name}_face_gui")
    if gui is None or gui.pose is None:
        return

    # Reset all controls cleanly first so repeated dialing never accumulates
    for pb in gui.pose.bones:
        pb.location = (0.0, 0.0, 0.0)

    for bname, axes in pose_bones_dict.items():
        pb = gui.pose.bones.get(bname)
        if pb is None:
            continue
        pb.location.x = float(axes.get("x", 0.0)) * mood_strength
        pb.location.y = float(axes.get("y", 0.0)) * mood_strength
        pb.location.z = float(axes.get("z", 0.0)) * mood_strength

    if bpy.context.view_layer:
        bpy.context.view_layer.update()
    if hasattr(bpy.ops, "character_dna") and hasattr(bpy.ops.character_dna, "force_evaluate"):
        with contextlib.suppress(Exception):
            bpy.ops.character_dna.force_evaluate("EXEC_DEFAULT")
    if bpy.context.view_layer:
        bpy.context.view_layer.update()


def swap_material_textures(character_name: str, maps_dir: Path, detail_pore_strength: float = 0.46, sss_scale: float = 0.0072) -> int:
    """Hot-swap 4K biophysical skin, animated CM/WM, SRMF, Scatter, DetailNormal, Body seam-matched, and Eye maps."""
    replacements = {
        f"{character_name}_Head_Basecolor.png": ("Head_Basecolor.png", False),
        f"{character_name}_Body_Basecolor.png": ("Body_Basecolor.png", False),
        f"{character_name}_Head_Basecolor_Animated_CM1.png": ("Head_Basecolor_Animated_CM1.png", False),
        f"{character_name}_Head_Basecolor_Animated_CM2.png": ("Head_Basecolor_Animated_CM2.png", False),
        f"{character_name}_Head_Basecolor_Animated_CM3.png": ("Head_Basecolor_Animated_CM3.png", False),
        f"{character_name}_Head_Normal.png": ("Head_Normal.png", True),
        f"{character_name}_Head_Normal_Animated_WM1.png": ("Head_Normal_Animated_WM1.png", True),
        f"{character_name}_Head_Normal_Animated_WM2.png": ("Head_Normal_Animated_WM2.png", True),
        f"{character_name}_Head_Normal_Animated_WM3.png": ("Head_Normal_Animated_WM3.png", True),
        f"{character_name}_Head_SRMF.png": ("Head_SRMF.png", True),
        f"{character_name}_Head_Scatter.png": ("Head_Scatter.png", True),
        f"{character_name}_Head_DetailNormal.png": ("Head_DetailNormal.png", True),
        f"{character_name}_Body_DetailNormal.png": ("Body_DetailNormal.png", True),
        f"{character_name}_Eyes_Color.png": ("Eyes_Color.png", False),
        f"{character_name}_Eyes_IrisBasecolor.png": ("Eyes_IrisBasecolor.png", False),
    }

    updated = 0
    for img_name, (fname, is_non_color) in replacements.items():
        fpath = maps_dir / fname
        if not fpath.is_file():
            continue
        img = bpy.data.images.get(img_name)
        if img is None:
            # Fallback match by suffix
            for cand in bpy.data.images:
                if cand.name.endswith(fname):
                    img = cand
                    break
        if img is not None:
            # Backup original path once on custom prop for non-destructive reset!
            if "fmt_orig_filepath" not in img and img.filepath:
                img["fmt_orig_filepath"] = img.filepath
            img.filepath = str(fpath.resolve())
            img.reload()
            _set_colorspace(img, is_non_color)
            updated += 1

    # Fine-tune Head & Eye shader parameters for pore crispness & realistic upper-eyelid shadow/cornea mood
    head_mat = bpy.data.materials.get(f"{character_name}_head_shader")
    if head_mat and head_mat.node_tree:
        nt = head_mat.node_tree
        det_mix = nt.nodes.get("CA_DetailNormalMix")
        if det_mix and "Factor" in det_mix.inputs:
            det_mix.inputs["Factor"].default_value = float(detail_pore_strength)
        bsdf = nt.nodes.get("CA_SkinPrincipled") or next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf:
            if "Subsurface Scale" in bsdf.inputs:
                bsdf.inputs["Subsurface Scale"].default_value = float(sss_scale)
            if "Coat Weight" in bsdf.inputs:
                bsdf.inputs["Coat Weight"].default_value = 0.03
            if "Coat Roughness" in bsdf.inputs:
                bsdf.inputs["Coat Roughness"].default_value = 0.24

    # Match body shader SSS, Coat, & DetailNormal to head shader so chest/neck transition is seamless!
    body_mat = bpy.data.materials.get(f"{character_name}_body_shader")
    if body_mat and body_mat.node_tree:
        b_nt = body_mat.node_tree
        b_til = b_nt.nodes.get("CA_DetailNormalTiling")
        if b_til and "Scale" in b_til.inputs:
            b_til.inputs["Scale"].default_value = (260.0, 260.0, 260.0)
        b_det = b_nt.nodes.get("CA_DetailNormalMix")
        if b_det and "Factor" in b_det.inputs:
            b_det.inputs["Factor"].default_value = float(detail_pore_strength) * 0.48
        b_bsdf = b_nt.nodes.get("CA_SkinPrincipled") or next((n for n in b_nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if b_bsdf:
            if "Subsurface Scale" in b_bsdf.inputs:
                b_bsdf.inputs["Subsurface Scale"].default_value = float(sss_scale)
            nail_cw = b_nt.nodes.get("CA_NailCoatWeightMix")
            if nail_cw and "A" in nail_cw.inputs:
                nail_cw.inputs["A"].default_value = 0.03
            elif "Coat Weight" in b_bsdf.inputs:
                b_bsdf.inputs["Coat Weight"].default_value = 0.03
            nail_cr = b_nt.nodes.get("CA_NailCoatRoughnessMix")
            if nail_cr and "A" in nail_cr.inputs:
                nail_cr.inputs["A"].default_value = 0.24
            elif "Coat Roughness" in b_bsdf.inputs:
                b_bsdf.inputs["Coat Roughness"].default_value = 0.24

    return updated


def aim_eyes_directly_at_camera(scene: bpy.types.Scene, character_name: str = "dahlia_char") -> None:
    """Converge and pitch `<char>_face_gui` eye gaze (`CTRL_C_eye`) so both pupils lock 0.0 deg directly onto the active camera lens."""
    gui = bpy.data.objects.get(f"{character_name}_face_gui")
    cam_obj = bpy.data.objects.get("CA_Portrait_Camera") or scene.camera
    eye_l = bpy.data.objects.get(f"{character_name}_eyeLeft_lod0_mesh")
    eye_r = bpy.data.objects.get(f"{character_name}_eyeRight_lod0_mesh")
    if gui is None or gui.pose is None or cam_obj is None or eye_l is None or eye_r is None:
        return

    pb_c = gui.pose.bones.get("CTRL_C_eye")
    if pb_c is None:
        return

    # Compute world vector from eye midpoint to active camera origin
    el_c = sum((eye_l.matrix_world @ v.co for v in eye_l.data.vertices), Vector()) / len(eye_l.data.vertices)
    er_c = sum((eye_r.matrix_world @ v.co for v in eye_r.data.vertices), Vector()) / len(eye_r.data.vertices)
    eye_mid = 0.5 * (el_c + er_c)
    to_cam = (cam_obj.matrix_world.translation - eye_mid)
    dist = to_cam.length
    if dist < 1e-4:
        return
    to_cam_dir = to_cam / dist

    # Only aim at camera when camera is in front hemisphere (`to_cam_dir.y < -0.5` for frontal portrait shots!)
    if to_cam_dir.y < -0.75:
        # Calibrated directly against OpenRigLogic `dahlia_char` Jacobian:
        # gaze_z(y=0) = +0.0056, d(gaze_z)/dy = 0.514 -> y = (to_cam_dir.z - 0.0056) / 0.514
        ctrl_y = float(max(-0.65, min(0.65, (to_cam_dir.z - 0.0056) / 0.514)))
        ctrl_x = float(max(-0.50, min(0.50, to_cam_dir.x / 0.48)))
        pb_c.location.x = ctrl_x
        pb_c.location.y = ctrl_y

        # Slight gentle lid poise so looking up +12 deg into high camera keeps full expressive iris contact
        for side in ("L", "R"):
            pb_b = gui.pose.bones.get(f"CTRL_{side}_eye_blink")
            if pb_b is not None:
                pb_b.location.y = -0.03

        if bpy.context.view_layer:
            bpy.context.view_layer.update()
        if hasattr(bpy.ops, "character_dna") and hasattr(bpy.ops.character_dna, "force_evaluate"):
            with contextlib.suppress(Exception):
                bpy.ops.character_dna.force_evaluate("EXEC_DEFAULT")
        if bpy.context.view_layer:
            bpy.context.view_layer.update()


def set_camera_from_solved_view(
    scene: bpy.types.Scene,
    R_w2c_view: np.ndarray,
    cam_pos_view: np.ndarray,
    focal_mm: float,
    character_name: str = "dahlia_char",
) -> None:
    """Apply exact solved 6-DoF pinhole camera (`R_w2c`, `cam_pos`, `focal_mm`) directly to Blender's camera."""
    from mathutils import Matrix
    cam_obj = bpy.data.objects.get("CA_Portrait_Camera") or scene.camera
    if cam_obj is None or cam_obj.type != "CAMERA":
        return

    # Mute any TRACK_TO constraint so Blender preserves exact solved 6-DoF pitch, roll, yaw, and framing!
    for con in cam_obj.constraints:
        if con.type in {"TRACK_TO", "DAMPED_TRACK", "LOCKED_TRACK"}:
            con.mute = True

    # Convert PyTorch pinhole w2c (X=right, Y=down, Z=forward) -> Blender c2w (X=right, Y=up, -Z=forward)
    r_right = R_w2c_view[0]
    r_up = -R_w2c_view[1]
    r_back = -R_w2c_view[2]
    mat = Matrix((
        (float(r_right[0]), float(r_up[0]), float(r_back[0]), float(cam_pos_view[0])),
        (float(r_right[1]), float(r_up[1]), float(r_back[1]), float(cam_pos_view[1])),
        (float(r_right[2]), float(r_up[2]), float(r_back[2]), float(cam_pos_view[2])),
        (0.0, 0.0, 0.0, 1.0),
    ))
    cam_obj.matrix_world = mat
    cam_obj.data.sensor_fit = "HORIZONTAL"
    cam_obj.data.sensor_width = 36.0
    cam_obj.data.lens = float(focal_mm)
    cam_obj.data.dof.use_dof = True
    cam_obj.data.dof.aperture_fstop = 5.6

    # Keep focus object on eyes for subtle natural portrait sharpness
    eye_l = bpy.data.objects.get(f"{character_name}_eyeLeft_lod0_mesh")
    eye_r = bpy.data.objects.get(f"{character_name}_eyeRight_lod0_mesh")
    focus_obj = bpy.data.objects.get("CA_Camera_Focus")
    if focus_obj is not None and eye_l is not None and eye_r is not None:
        el_c = sum((eye_l.matrix_world @ v.co for v in eye_l.data.vertices), Vector()) / len(eye_l.data.vertices)
        er_c = sum((eye_r.matrix_world @ v.co for v in eye_r.data.vertices), Vector()) / len(eye_r.data.vertices)
        mid = 0.5 * (el_c + er_c)
        focus_obj.location = Vector((mid.x, mid.y - 0.010, mid.z))


def apply_reference_studio_optics_and_lighting(
    scene: bpy.types.Scene,
    character_name: str,
    solved_summary: dict[str, Any],
    solved_npz: dict[str, np.ndarray] | None = None,
) -> None:
    """Match exact solved 6-DoF portrait camera, pure-black backdrop, and balanced studio lighting."""
    focal_mm = float(solved_summary.get("solved_focal_length_mm", 116.0))
    if solved_npz is not None and "R_w2c" in solved_npz and "cam_pos" in solved_npz:
        set_camera_from_solved_view(
            scene,
            solved_npz["R_w2c"][0],
            solved_npz["cam_pos"][0],
            float(solved_npz["focal_mm"][0]),
            character_name=character_name,
        )
    else:
        cam_obj = bpy.data.objects.get("CA_Portrait_Camera") or scene.camera
        if cam_obj and cam_obj.type == "CAMERA":
            cam_obj.data.lens = focal_mm
            cam_obj.data.dof.use_dof = True
            cam_obj.data.dof.aperture_fstop = 5.6

    # Pure pitch-black camera backdrop (`(0.002, 0.002, 0.0025)`) + low-fill rotated HDRI (`0.11`) so right side holds soft shadow!
    world = scene.world
    if world and world.node_tree:
        nt = world.node_tree
        bg_cam = nt.nodes.get("CA_Env_Backdrop")
        if bg_cam and "Color" in bg_cam.inputs:
            for lk in list(bg_cam.inputs["Color"].links):
                nt.links.remove(lk)
            bg_cam.inputs["Color"].default_value = (0.002, 0.002, 0.0025, 1.0)
        bg_light = nt.nodes.get("CA_Env_Lighting")
        if bg_light and "Strength" in bg_light.inputs:
            bg_light.inputs["Strength"].default_value = 0.11
        mapping = nt.nodes.get("CA_HDRI_Mapping")
        if mapping and "Rotation" in mapping.inputs:
            mapping.inputs["Rotation"].default_value = (0.0, 0.0, math.radians(-52.0))

    # Directional loop/Rembrandt studio portrait rig matching `test_face`:
    # Key light on viewer's LEFT (`-X_world`) casting a soft gradual shadow across the viewer's RIGHT cheek, nose side, & neck (`+X_world`)!
    head = bpy.data.objects.get(f"{character_name}_head_lod0_mesh")
    center = Vector((0.0, -0.04, 1.65))
    if head is not None and len(head.data.vertices) > 0:
        verts = head.data.vertices
        pts = [head.matrix_world @ verts[i].co for i in range(0, len(verts), 8)]
        if pts:
            center = sum(pts, Vector()) / len(pts)

    col = bpy.data.collections.get(LIGHT_COL_NAME)
    if col is None:
        col = bpy.data.collections.new(LIGHT_COL_NAME)
    if col.name not in scene.collection.children:
        scene.collection.children.link(col)
    col.hide_viewport = False
    col.hide_render = False

    for obj in list(col.objects):
        ldata = obj.data
        bpy.data.objects.remove(obj, do_unlink=True)
        if isinstance(ldata, bpy.types.Light) and ldata.users == 0:
            bpy.data.lights.remove(ldata)

    # Viewer's Left (-X) Key softbox + ultra-gentle Right (+X) shadow bounce + far-back silhouette rims (no spill into right-cheek shadow!)
    light_specs = (
        ("FMT_Beauty_Key_Left", Vector((-0.72, -0.88, 0.44)), (1.0, 0.95, 0.89), 4.15, 0.52, 78.0),
        ("FMT_Soft_Shadow_Fill_Right", Vector((0.95, -1.05, 0.05)), (0.98, 0.94, 0.89), 0.38, 1.35, 95.0),
        ("FMT_Rim_ViewerLeft", Vector((-0.82, 0.85, 0.30)), (1.0, 0.95, 0.89), 1.35, 0.38, 55.0),
        ("FMT_Rim_ViewerRight", Vector((0.86, 0.92, 0.24)), (0.97, 0.95, 0.92), 0.85, 0.34, 48.0),
    )
    for lname, offset, color, energy, size, spread_deg in light_specs:
        ldata = bpy.data.lights.new(name=lname, type="AREA")
        ldata.color = color
        ldata.energy = energy
        ldata.shape = "DISK"
        ldata.size = size
        if hasattr(ldata, "spread"):
            ldata.spread = math.radians(spread_deg)
        lobj = bpy.data.objects.new(name=lname, object_data=ldata)
        lobj.location = center + offset
        lobj.rotation_euler = (center - lobj.location).normalized().to_track_quat("-Z", "Y").to_euler("XYZ")
        col.objects.link(lobj)


def set_bald_reference_mode(character_name: str, bald_mode: bool) -> None:
    """Toggle scalp hair groom visibility (`<char>_hair`) while keeping eyebrows and eyelashes visible!"""
    hair_obj = bpy.data.objects.get(f"{character_name}_hair")
    if hair_obj is not None:
        hair_obj.hide_viewport = bool(bald_mode)
        hair_obj.hide_render = bool(bald_mode)


def apply_complete_tuning_bundle(
    scene: bpy.types.Scene,
    bundle_dir: Path,
    character_name: str = "dahlia_char",
    sculpt_strength: float = 1.0,
    mood_strength: float = 1.0,
    detail_pore_strength: float = 0.34,
    sss_scale: float = 0.0072,
    apply_studio_mood: bool = True,
    bald_mode: bool = False,
    enable_physical_multires: bool = True,
    physical_relief_scale: float = 1.35,
    multires_levels: int = 3,
) -> dict[str, Any]:
    """Load and apply an entire Facial Micro-Tuning bundle onto an assembled MetaHuman in Blender."""
    manifest_path = bundle_dir / "TuningBundleManifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"TuningBundleManifest.json not found in {bundle_dir}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    npz_path = bundle_dir / manifest["shape_and_mood_npz"]
    solved = np.load(npz_path)
    summary = manifest["solved_summary"]

    head_obj = bpy.data.objects.get(f"{character_name}_head_lod0_mesh")
    if head_obj is None:
        raise RuntimeError(f"Could not find '{character_name}_head_lod0_mesh' in scene.")

    dv_local = solved["delta_v_local"]
    dv_world = solved["delta_v_world"]

    # 1. Apply rest-space ΔV on head + smooth KNN transfer onto tearline, cartilage, lashes, & collider!
    _attach_delta_attribute_and_modifier(head_obj, dv_local, sculpt_strength)
    for follower_suf in ("head_collider", "eyeEdge_lod0_mesh", "cartilage_lod0_mesh", "eyelashes_lod0_mesh"):
        f_obj = bpy.data.objects.get(f"{character_name}_{follower_suf}")
        if f_obj is not None and f_obj.type == "MESH":
            f_dv_local = _transfer_head_delta_to_accessory_mesh(head_obj, dv_world, f_obj)
            _attach_delta_attribute_and_modifier(f_obj, f_dv_local, sculpt_strength)

    # 1b. Physically sculpt 16-bit 4K lip sulci & skin micro-pores into a real 1.54M-vertex Multires modifier!
    maps_dir = bundle_dir / "Maps"
    sculpt_verts = 0
    disp_path = maps_dir / "Head_SculptDisplacement_16bit.png"
    if enable_physical_multires and disp_path.is_file():
        sculpt_verts = apply_physical_multires_sculpt(
            scene=scene,
            head_obj=head_obj,
            disp_png_path=disp_path,
            levels=multires_levels,
            relief_scale=physical_relief_scale,
        )

    # 2. Apply resting expression & mood controls onto FaceBoard
    apply_mood_controls(character_name, summary.get("face_gui_pose_bones", {}), mood_strength=mood_strength)

    # 3. Swap 4K biophysical PBR & Eye maps
    tex_count = swap_material_textures(character_name, maps_dir, detail_pore_strength=detail_pore_strength, sss_scale=sss_scale)

    # 4. Apply solved 6-DoF camera matrix, reference studio lighting mood, & direct camera eye contact!
    if apply_studio_mood:
        apply_reference_studio_optics_and_lighting(scene, character_name, summary, solved_npz=solved)
        aim_eyes_directly_at_camera(scene, character_name)

    # 5. Optional bald reference comparison mode
    set_bald_reference_mode(character_name, bald_mode)

    if bpy.context.view_layer:
        bpy.context.view_layer.update()

    return {
        "textures_updated": tex_count,
        "sculpt_verts": sculpt_verts,
        "focal_mm": summary.get("solved_focal_length_mm"),
        "max_sculpt_mm": summary.get("micro_sculpt_stats_mm", {}).get("max_displacement_mm"),
    }
