"""Joint Multi-View Camera, Studio Lighting, OpenRigLogic Mood/Expression, and Topology-Preserving ΔV Optimizer.

Implements a 3-phase coarse-to-fine differentiable inverse-rendering solver on CUDA:
  Phase A: Multi-view camera intrinsics (portrait focal length mm) + 4-view extrinsics + SH/Specular studio lighting.
  Phase B: Sparse OpenRigLogic FaceBoard expression/mood fitting (calm heavy-lidded gaze, inner squint, gaze convergence,
           brow poise, subtle lip/chin poise) disentangled from permanent neutral anatomy.
  Phase C: Multi-scale Laplacian-preconditioned ("Large Steps in Inverse Rendering") neutral mesh micro-sculpting ΔV
           locked at the neck seam and inner mouth/socket caps, driven by 4-view horizon silhouettes, profile midline
           curves, self-consistent 68 FAN landmarks, and multi-view shading-gradient photometric loss.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any
import cv2
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
import torch
import torch.nn as nn
import torch.nn.functional as F

from .diff_renderer import (
    DifferentiableSkinLightingModel,
    build_edge_adjacency,
    compute_horizon_silhouette_loss,
    compute_vertex_normals,
    make_orbit_camera_matrices,
    project_points,
    render_differentiable_attributes,
)
from .landmarks_and_masks import detect_landmarks_fan, linear_to_srgb, srgb_to_linear


# 68-landmark bilateral symmetry pairs (0-indexed)
LM68_SYM_PAIRS = [
    (0, 16), (1, 15), (2, 14), (3, 13), (4, 12), (5, 11), (6, 10), (7, 9),
    (17, 26), (18, 25), (19, 24), (20, 23), (21, 22),
    (31, 35), (32, 34),
    (36, 45), (37, 44), (38, 43), (39, 42), (40, 47), (41, 46),
    (48, 54), (49, 53), (50, 52), (59, 55), (58, 56),
    (60, 64), (61, 63), (67, 65),
]
LM68_MIDLINE = [8, 27, 28, 29, 30, 33, 51, 57, 62, 66]

# Controls allowed in resting expression/mood (anatomical lip thickness stays in neutral ΔV!)
MOOD_ACTIVE_CONTROL_NAMES = {
    "blink_sym",
    "blink_asym",
    "eyelid_upper_sym",
    "eyelid_lower_sym",
    "squint_inner_sym",
    "cheek_raise_sym",
    "eye_gaze_x",
    "eye_gaze_y",
    "brow_down_sym",
    "brow_raise_in_sym",
    "brow_raise_out_sym",
    "brow_lateral_sym",
    "mouth_corner_pull_sym",
    "mouth_corner_pull_asym",
    "mouth_corner_depress_sym",
    "mouth_press_u_sym",
    "jaw_chin_compress",
}


def build_normalized_adjacency(num_verts: int, faces: np.ndarray, device: torch.device) -> torch.Tensor:
    """Build row-normalized sparse diffusion matrix `G = D^{-1}(A + I)` on GPU for smooth geometry preconditioning."""
    edges = np.vstack([
        faces[:, [0, 1]], faces[:, [1, 0]],
        faces[:, [1, 2]], faces[:, [2, 1]],
        faces[:, [2, 0]], faces[:, [0, 2]],
        np.stack([np.arange(num_verts), np.arange(num_verts)], axis=1),
    ])
    edges_u = np.unique(edges, axis=0)
    row = edges_u[:, 0]
    col = edges_u[:, 1]
    deg = np.bincount(row, minlength=num_verts).astype(np.float32)
    vals = 1.0 / np.maximum(1.0, deg[row])
    indices = torch.tensor(np.vstack([row, col]), dtype=torch.long, device=device)
    values = torch.tensor(vals, dtype=torch.float32, device=device)
    return torch.sparse_coo_tensor(indices, values, (num_verts, num_verts)).coalesce()


def diffuse_field(G: torch.Tensor, x: torch.Tensor, steps: int) -> torch.Tensor:
    out = x
    for _ in range(steps):
        out = torch.sparse.mm(G, out)
    return out


def build_vertex_symmetry_map(head_v0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Find mirrored vertex index `sym_idx[i]` across `X = 0` plane and validity mask."""
    mirrored = head_v0.copy()
    mirrored[:, 0] *= -1.0
    tree = cKDTree(head_v0)
    dists, idx = tree.query(mirrored, k=1)
    valid = (dists < 0.004).astype(np.float32)
    return idx.astype(np.int64), valid


def find_self_consistent_68_mesh_landmarks(
    head_v0: torch.Tensor,
    head_f: torch.Tensor,
    head_uv: torch.Tensor,
    head_f_uv: torch.Tensor,
    eye_l_v0: torch.Tensor,
    eye_l_f: torch.Tensor,
    eye_l_uv: torch.Tensor,
    eye_l_f_uv: torch.Tensor,
    eye_r_v0: torch.Tensor,
    eye_r_f: torch.Tensor,
    eye_r_uv: torch.Tensor,
    eye_r_f_uv: torch.Tensor,
    head_tex_lin: torch.Tensor,
    eye_tex_lin: torch.Tensor,
    img_w: int,
    img_h: int,
    out_dir: Path,
) -> np.ndarray:
    """Render Dahlia's neutral head+eyes in front portrait view, run FAN 68 detector, and unproject to symmetric mesh vertex IDs."""
    device = head_v0.device
    # Combine head + eyes for clean textured portrait render so FAN sees realistic eyes & lips
    n_h = head_v0.shape[0]
    n_el = eye_l_v0.shape[0]
    comb_v = torch.cat([head_v0, eye_l_v0, eye_r_v0], dim=0).unsqueeze(0)
    comb_f = torch.cat([head_f, eye_l_f + n_h, eye_r_f + n_h + n_el], dim=0)
    comb_n = compute_vertex_normals(comb_v, comb_f)

    # Frame head tightly like test_face front portrait
    head_np = head_v0.detach().cpu().numpy()
    z_min, z_max = float(head_np[:, 2].min()), float(head_np[:, 2].max())
    target = torch.tensor([0.0, -0.02, 0.5 * (z_min + z_max) + 0.015], device=device)
    R_w2c, cam_pos = make_orbit_camera_matrices(
        torch.tensor([0.0], device=device),
        torch.zeros((1, 3), device=device),
        torch.tensor([1.05], device=device),
        torch.zeros((1, 3), device=device),
        target,
    )
    focal = torch.tensor([95.0], device=device)

    # Rasterize head alone for exact vertex lookup, and head+eyes for RGB appearance
    rast_h = render_differentiable_attributes(
        head_v0.unsqueeze(0),
        compute_vertex_normals(head_v0.unsqueeze(0), head_f),
        head_f,
        head_uv,
        head_f_uv,
        R_w2c,
        cam_pos,
        focal,
        img_w,
        img_h,
    )

    # Sample Head_Basecolor (note Blender UV v=0 is bottom of image, PIL image row 0 is top -> flip v!)
    uv_h = rast_h["uv"]                                       # [1, H, W, 2]
    grid_h = torch.stack([uv_h[..., 0] * 2.0 - 1.0, (1.0 - uv_h[..., 1]) * 2.0 - 1.0], dim=-1)
    alb_h = F.grid_sample(head_tex_lin.permute(2, 0, 1).unsqueeze(0), grid_h, mode="bilinear", align_corners=False).permute(0, 2, 3, 1)

    # Also rasterize eyes on top where closer
    rast_el = render_differentiable_attributes(
        eye_l_v0.unsqueeze(0), compute_vertex_normals(eye_l_v0.unsqueeze(0), eye_l_f),
        eye_l_f, eye_l_uv, eye_l_f_uv, R_w2c, cam_pos, focal, img_w, img_h,
    )
    rast_er = render_differentiable_attributes(
        eye_r_v0.unsqueeze(0), compute_vertex_normals(eye_r_v0.unsqueeze(0), eye_r_f),
        eye_r_f, eye_r_uv, eye_r_f_uv, R_w2c, cam_pos, focal, img_w, img_h,
    )
    for r_eye in (rast_el, rast_er):
        uv_e = r_eye["uv"]
        grid_e = torch.stack([uv_e[..., 0] * 2.0 - 1.0, (1.0 - uv_e[..., 1]) * 2.0 - 1.0], dim=-1)
        alb_e = F.grid_sample(eye_tex_lin.permute(2, 0, 1).unsqueeze(0), grid_e, mode="bilinear", align_corners=False).permute(0, 2, 3, 1)
        # Eye visible where head mask is 0 (inside eye socket opening!)
        eye_vis = (r_eye["mask"] > 0.5) & ((rast_h["mask"] < 0.5) | (r_eye["pos_w"][..., 1] < rast_h["pos_w"][..., 1]))
        alb_h = torch.where(eye_vis.unsqueeze(-1), alb_e, alb_h)

    total_mask = torch.clamp(rast_h["mask"] + rast_el["mask"] + rast_er["mask"], 0.0, 1.0)
    n_comb = torch.where((rast_h["mask"] > 0.5).unsqueeze(-1), rast_h["norm_w"], rast_el["norm_w"] + rast_er["norm_w"])
    light = DifferentiableSkinLightingModel(num_views=1).to(device)
    with torch.no_grad():
        shaded_lin, _, _ = light(
            alb_h,
            torch.full_like(alb_h[..., :1], 0.42),
            torch.full_like(alb_h[..., :1], 0.04),
            n_comb,
            rast_h["pos_w"],
            R_w2c,
            cam_pos,
            total_mask,
        )
    srgb_np = (linear_to_srgb(shaded_lin[0].detach().cpu().numpy()) * 255.0).clip(0, 255).astype(np.uint8)
    lm68_dahlia = detect_landmarks_fan(srgb_np)
    if lm68_dahlia is None:
        raise RuntimeError("FAN failed to detect landmarks on neutral Dahlia front render.")

    # Map each of the 68 2D points onto the nearest valid 3D surface point on `head_v0`!
    pos_map = rast_h["pos_w"][0].detach().cpu().numpy()       # [H, W, 3]
    mask_map = rast_h["mask"][0].detach().cpu().numpy() > 0.5
    valid_ys, valid_xs = np.where(mask_map)
    valid_2d = np.stack([valid_xs.astype(np.float32) + 0.5, valid_ys.astype(np.float32) + 0.5], axis=1)
    valid_3d = pos_map[valid_ys, valid_xs]
    tree_2d = cKDTree(valid_2d)

    #Note: For eyelid margin landmarks (36..47) and inner lip (60..67), `valid_2d` on `head_lod0_mesh` automatically
    # snaps to the exact eyelid rim / lip rim around the eye/mouth opening!
    _, nn_pix = tree_2d.query(lm68_dahlia[:, :2], k=1)
    pts3d_raw = valid_3d[nn_pix].copy()

    # Symmetrize 3D landmark targets across X=0 before snapping to `head_v0` vertices!
    # In front image: viewer's left (-X_w) is landmarks 0..7, 17..21, 36..41, 48..50, 58..59, 60..61, 67
    # viewer's right (+X_w) is landmarks 9..16, 22..26, 42..47, 52..54, 55..56, 63..64, 65
    pts3d_sym = pts3d_raw.copy()
    for l_i, r_i in LM68_SYM_PAIRS:
        pl = pts3d_raw[l_i].copy()
        pr = pts3d_raw[r_i].copy()
        avg_x = 0.5 * (abs(pl[0]) + abs(pr[0]))
        avg_y = 0.5 * (pl[1] + pr[1])
        avg_z = 0.5 * (pl[2] + pr[2])
        pts3d_sym[l_i] = np.array([-avg_x, avg_y, avg_z], dtype=np.float32)
        pts3d_sym[r_i] = np.array([+avg_x, avg_y, avg_z], dtype=np.float32)
    for m_i in LM68_MIDLINE:
        pts3d_sym[m_i, 0] = 0.0

    # Snap to nearest surface vertices on head_v0 (excluding inner mouth bag!)
    tree_3d = cKDTree(head_np)
    _, lm68_vid = tree_3d.query(pts3d_sym, k=1)

    # Save diagnostic verification of Dahlia's 68 mesh anchors
    vis = srgb_np.copy()
    pts_proj = rast_h["pts_px"][0, torch.tensor(lm68_vid, device=device)].detach().cpu().numpy()
    for px, py in pts_proj:
        cv2.circle(vis, (int(round(px)), int(round(py))), 2, (80, 255, 120), -1)
    Image.fromarray(vis).save(out_dir / "diagnostic_dahlia_68_anchors.png")
    return lm68_vid.astype(np.int64)


def _sobel_edges(img_bchw: torch.Tensor) -> torch.Tensor:
    kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=img_bchw.device).view(1, 1, 3, 3) / 8.0
    ky = kx.transpose(2, 3)
    c = img_bchw.shape[1]
    gx = F.conv2d(img_bchw, kx.expand(c, 1, 3, 3), padding=1, groups=c)
    gy = F.conv2d(img_bchw, ky.expand(c, 1, 3, 3), padding=1, groups=c)
    return torch.sqrt(gx * gx + gy * gy + 1e-6)


def run_shape_and_mood_optimization(
    rig_npz_path: Path,
    rig_meta_path: Path,
    ref_npz_path: Path,
    ref_meta_path: Path,
    out_dir: Path,
) -> dict[str, Any]:
    """Run full 3-phase multi-view geometry, camera, lighting, and OpenRigLogic mood optimization."""
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[FMT Solver] Running on device: {device}")

    rig = np.load(rig_npz_path)
    rig_meta = json.loads(rig_meta_path.read_text(encoding="utf-8"))
    ref = np.load(ref_npz_path)
    ref_meta = json.loads(ref_meta_path.read_text(encoding="utf-8"))

    head_v0 = torch.tensor(rig["head_v0"], dtype=torch.float32, device=device)
    head_f = torch.tensor(rig["head_f"], dtype=torch.long, device=device)
    head_uv = torch.tensor(rig["head_uv"], dtype=torch.float32, device=device)
    head_f_uv = torch.tensor(rig["head_f_uv"], dtype=torch.long, device=device)
    vert_uv = torch.tensor(rig["vert_uv"], dtype=torch.float32, device=device)
    dists_to_body = torch.tensor(rig["dists_to_body"], dtype=torch.float32, device=device)
    mouth_cap_mask = torch.tensor(rig["mouth_socket_cap_mask"], dtype=torch.float32, device=device)

    eye_l_v0 = torch.tensor(rig["eye_l_v0"], dtype=torch.float32, device=device)
    eye_l_f = torch.tensor(rig["eye_l_f"], dtype=torch.long, device=device)
    eye_l_uv = torch.tensor(rig["eye_l_uv"], dtype=torch.float32, device=device)
    eye_l_f_uv = torch.tensor(rig["eye_l_f_uv"], dtype=torch.long, device=device)
    eye_r_v0 = torch.tensor(rig["eye_r_v0"], dtype=torch.float32, device=device)
    eye_r_f = torch.tensor(rig["eye_r_f"], dtype=torch.long, device=device)
    eye_r_uv = torch.tensor(rig["eye_r_uv"], dtype=torch.float32, device=device)
    eye_r_f_uv = torch.tensor(rig["eye_r_f_uv"], dtype=torch.long, device=device)

    basis_pos_h = torch.tensor(rig["basis_pos_head"], dtype=torch.float32, device=device)
    basis_neg_h = torch.tensor(rig["basis_neg_head"], dtype=torch.float32, device=device)
    basis_pos_el = torch.tensor(rig["basis_pos_eyel"], dtype=torch.float32, device=device)
    basis_neg_el = torch.tensor(rig["basis_neg_eyel"], dtype=torch.float32, device=device)
    basis_pos_er = torch.tensor(rig["basis_pos_eyer"], dtype=torch.float32, device=device)
    basis_neg_er = torch.tensor(rig["basis_neg_eyer"], dtype=torch.float32, device=device)

    # Load initial Dahlia Basecolor & Eyes_Color (downsampled to 1024 for fast differentiable rendering)
    tex_paths = rig_meta["texture_paths"]
    head_bc_path = tex_paths.get("dahlia_char_Head_Basecolor.png")
    eye_bc_path = tex_paths.get("dahlia_char_Eyes_Color.png")
    head_srmf_path = tex_paths.get("dahlia_char_Head_SRMF.png")

    head_bc_np = srgb_to_linear(np.array(Image.open(head_bc_path).convert("RGB").resize((1024, 1024), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0)
    eye_bc_np = srgb_to_linear(np.array(Image.open(eye_bc_path).convert("RGB").resize((512, 512), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0)
    head_srmf_np = np.array(Image.open(head_srmf_path).convert("RGBA").resize((1024, 1024), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0

    head_tex_lin = torch.tensor(head_bc_np, dtype=torch.float32, device=device)
    eye_tex_lin = torch.tensor(eye_bc_np, dtype=torch.float32, device=device)
    head_srmf_t = torch.tensor(head_srmf_np, dtype=torch.float32, device=device)

    imgs_lin = torch.tensor(ref["imgs_lin"], dtype=torch.float32, device=device)      # [4, H, W, 3]
    fg_masks = torch.tensor(ref["fg_masks"], dtype=torch.float32, device=device)      # [4, H, W]
    valid_masks = torch.tensor(ref["valid_masks"], dtype=torch.float32, device=device)# [4, H, W]
    ref_sdfs = torch.tensor(ref["sdfs"], dtype=torch.float32, device=device)          # [4, H, W]
    V, H, W, _ = imgs_lin.shape

    # Note our verified orbit azimuth signs: front=0, right=-90 deg, left=+90 deg, back=180 deg!
    orbit_yaws_rad = torch.tensor([0.0, -math.pi * 0.5, +math.pi * 0.5, math.pi], dtype=torch.float32, device=device)

    # Extract 2D contour pixels per view (excluding bottom shoulder crop > 0.86H and watermark corner)
    ref_contours_list: list[torch.Tensor] = []
    for vi in range(V):
        sdf_np = ref["sdfs"][vi]
        val_np = ref["valid_masks"][vi]
        cy, cx = np.where((np.abs(sdf_np) <= 1.25) & (val_np > 0.5))
        keep = cy < int(H * 0.86)
        cx, cy = cx[keep], cy[keep]
        if len(cx) > 360:
            step = max(1, len(cx) // 360)
            cx, cy = cx[::step], cy[::step]
        pts_c = np.stack([cx.astype(np.float32) + 0.5, cy.astype(np.float32) + 0.5], axis=1)
        ref_contours_list.append(torch.tensor(pts_c, dtype=torch.float32, device=device))

    # Self-consistent 68-landmark vertex IDs on Dahlia's head mesh
    lm68_vid_np = find_self_consistent_68_mesh_landmarks(
        head_v0, head_f, head_uv, head_f_uv,
        eye_l_v0, eye_l_f, eye_l_uv, eye_l_f_uv,
        eye_r_v0, eye_r_f, eye_r_uv, eye_r_f_uv,
        head_tex_lin, eye_tex_lin, W, H, out_dir,
    )
    lm68_vid = torch.tensor(lm68_vid_np, dtype=torch.long, device=device)

    # Per-landmark importance weights on Front view (extra crispness on lips 48..67, eyes 36..47, nose 27..35, chin/jaw 0..16)
    lm_w_front = torch.ones(68, dtype=torch.float32, device=device)
    lm_w_front[0:17] = 1.6    # Jawline taper & chin harmony
    lm_w_front[17:27] = 1.4   # Brow arch & height
    lm_w_front[27:36] = 2.4   # Nasal bridge & alar width
    lm_w_front[36:48] = 3.2   # Eyelid aperture & mood!
    lm_w_front[48:68] = 4.2   # Lip volume, Cupid's bow, oral corners, stomion!

    # On 90-deg profile views, use internal anatomical landmarks (chin 8, brows, nose bridge/tip 27..35, visible eye, lips 48..67)
    lm_w_right = torch.zeros(68, dtype=torch.float32, device=device)
    lm_w_right[[8, 27, 28, 29, 30, 33, 51, 57, 62, 66]] = 3.5   # True midline profile landmarks!
    lm_w_right[[17, 18, 19, 20, 21, 31, 32, 36, 37, 38, 39, 40, 41, 48, 49, 50, 58, 59, 60, 61, 67]] = 2.0  # Right-side visible features

    lm_w_left = torch.zeros(68, dtype=torch.float32, device=device)
    lm_w_left[[8, 27, 28, 29, 30, 33, 51, 57, 62, 66]] = 3.5    # True midline profile landmarks!
    lm_w_left[[22, 23, 24, 25, 26, 34, 35, 42, 43, 44, 45, 46, 47, 52, 53, 54, 55, 56, 63, 64, 65]] = 2.0  # Left-side visible features

    lm_ref_front = torch.tensor(ref["lm68_front"][:, :2], dtype=torch.float32, device=device)
    lm_ref_right = torch.tensor(ref["lm68_right"][:, :2], dtype=torch.float32, device=device) if "lm68_right" in ref else None
    lm_ref_left = torch.tensor(ref["lm68_left"][:, :2], dtype=torch.float32, device=device) if "lm68_left" in ref else None

    prof_right = torch.tensor(ref["profile_right"], dtype=torch.float32, device=device)
    prof_left = torch.tensor(ref["profile_left"], dtype=torch.float32, device=device)

    # Anterior midline vertices on head_v0 (|X| < 1.8 mm, Y < -0.04, Z > 1.50) for rock-solid profile curve alignment!
    midline_mask = (torch.abs(head_v0[:, 0]) < 0.0022) & (head_v0[:, 1] < -0.035) & (head_v0[:, 2] > 1.505) & (mouth_cap_mask < 0.5)
    midline_vids = torch.nonzero(midline_mask, as_tuple=False).squeeze(-1)

    # Precompute graph diffusion matrix G, horizon edge table, symmetry map, and seam/cap unlock mask
    G_mat = build_normalized_adjacency(head_v0.shape[0], rig["head_f"], device)
    edge_verts, edge_faces = build_edge_adjacency(head_f)
    sym_idx_np, sym_valid_np = build_vertex_symmetry_map(rig["head_v0"])
    sym_idx = torch.tensor(sym_idx_np, dtype=torch.long, device=device)
    sym_valid = torch.tensor(sym_valid_np, dtype=torch.float32, device=device)

    # Smooth unlock mask:
    #   1) Lock neck-to-body seam (`dists_to_body < 4mm` -> 30mm smooth C^2 ramp)
    #   2) Lock 3-axis palpebral eye-socket zone (`d_to_eyeball < 11mm` -> 22mm smooth C^2 ramp) so OpenRigLogic
    #      handles 100% of eyelid aperture/mood around the eyeball sphere with ZERO gap or socket exposure!
    #   3) Attenuate upper hair-bearing scalp (`Z > 1.695m` or `Y > -0.015m` behind ears) so `CA_GroomAssembly` bangs stay sleek!
    seam_ramp = torch.clamp((dists_to_body - 0.004) / 0.026, 0.0, 1.0)
    seam_ramp = seam_ramp * seam_ramp * (3.0 - 2.0 * seam_ramp)

    eye_both_np = np.vstack([rig["eye_l_v0"], rig["eye_r_v0"]])
    kd_eyes = cKDTree(eye_both_np)
    d_to_eyeball_np, _ = kd_eyes.query(rig["head_v0"], k=1)
    orbit_safe_np = np.clip((d_to_eyeball_np - 0.0115) / 0.0115, 0.0, 1.0).astype(np.float32)
    orbit_safe_np = orbit_safe_np * orbit_safe_np * (3.0 - 2.0 * orbit_safe_np)
    orbit_safe = torch.tensor(orbit_safe_np, dtype=torch.float32, device=device)

    scalp_atten_z = 1.0 - 0.85 * torch.clamp((head_v0[:, 2] - 1.685) / 0.045, 0.0, 1.0)
    scalp_atten_y = 1.0 - 0.85 * torch.clamp((head_v0[:, 1] - (-0.020)) / 0.055, 0.0, 1.0)
    scalp_safe = scalp_atten_z * scalp_atten_y

    unlock_smooth = (seam_ramp * orbit_safe * scalp_safe).unsqueeze(-1)  # [N, 1]

    # Oral teeth-protection depth bound: prevent lips from pushing backward (+Y > +1.0mm) into fixed teeth
    lip_center_np = rig["head_v0"][lm68_vid_np[48:68]].mean(axis=0, keepdims=True)
    d_to_mouth = np.linalg.norm(rig["head_v0"] - lip_center_np, axis=-1)
    mouth_zone = torch.tensor(np.exp(-((d_to_mouth / 0.026) ** 2)).astype(np.float32), dtype=torch.float32, device=device)

    # --- C^infinity Paired-Mirror 3D Gaussian RBF Control Lattice (Zero Seams, Zero Midline Cliffs EVER!) ---
    # Place symmetric pairs of 3D RBF anchors across jaw/chin, cheeks, nasolabial, lips (fine 9mm sigma!), nose (fine 9mm!), and brows
    head_np_all = rig["head_v0"]
    rbf_anchors_pos: list[tuple[np.ndarray, float]] = []
    # 1) Fine anatomical anchors from right-half (+X >= 0) of the 68 facial landmarks (excluding eyelid rims 36..47)
    for li in range(68):
        if 36 <= li <= 47:
            continue
        pt = head_np_all[lm68_vid_np[li]].copy()
        if pt[0] >= -1e-4:
            pt[0] = max(0.0, float(pt[0]))
            if 48 <= li <= 67:
                sig = 0.0095   # Crisp 9.5mm RBF kernel on upper/lower lips, Cupid's bow, & oral corners!
            elif 27 <= li <= 35:
                sig = 0.0110   # 11mm RBF kernel on nasal bridge, tip, & alar base!
            elif 17 <= li <= 26:
                sig = 0.0160   # 16mm smooth brow ridge kernel
            else:
                sig = 0.0220   # 22mm ultra-smooth jawline, chin, & lower-cheek harmony kernel!
            rbf_anchors_pos.append((pt, sig))

    # 2) Add extra broad cheek/malar & submental harmony anchors (+X side)
    for extra_pt, extra_sig in [
        (np.array([0.048, -0.088, 1.635], dtype=np.float32), 0.026),  # Malar cheekbone
        (np.array([0.056, -0.062, 1.595], dtype=np.float32), 0.028),  # Mid-buccal cheek
        (np.array([0.042, -0.072, 1.555], dtype=np.float32), 0.025),  # Mandibular body
        (np.array([0.000, -0.105, 1.538], dtype=np.float32), 0.020),  # Pogonion / chin tip midline
    ]:
        rbf_anchors_pos.append((extra_pt, extra_sig))

    M_rbf = len(rbf_anchors_pos)
    centers_pos = torch.tensor(np.stack([p for p, _ in rbf_anchors_pos], axis=0), dtype=torch.float32, device=device)  # [M, 3]
    centers_mir = centers_pos.clone()
    centers_mir[:, 0] *= -1.0
    sigmas = torch.tensor([s for _, s in rbf_anchors_pos], dtype=torch.float32, device=device).view(1, M_rbf)           # [1, M]
    is_mid_anchor = (centers_pos[:, 0] < 1e-4).float().view(M_rbf, 1)                                                   # [M, 1]

    # Precompute exact C^infinity Gaussian basis matrices `Phi_pos [N, M]` and `Phi_mir [N, M]` ONCE!
    d2_pos = ((head_v0.unsqueeze(1) - centers_pos.unsqueeze(0)) ** 2).sum(dim=-1)
    d2_mir = ((head_v0.unsqueeze(1) - centers_mir.unsqueeze(0)) ** 2).sum(dim=-1)
    Phi_pos = torch.exp(-d2_pos / (2.0 * sigmas * sigmas))    # [N, M]
    Phi_mir = torch.exp(-d2_mir / (2.0 * sigmas * sigmas))    # [N, M]
    # Normalize rows softly so overlapping anchors don't amplify step sizes
    rbf_row_norm = torch.clamp((Phi_pos + Phi_mir).sum(dim=1, keepdim=True), min=1.0)
    Phi_pos = Phi_pos / rbf_row_norm
    Phi_mir = Phi_mir / rbf_row_norm

    # Control bounds & active mood mask (widen blink_sym negative bound to -0.50 so narrow MetaHuman lids can open to match test_face's almond eyes!)
    K = len(rig_meta["controls"])
    ctrl_min_list = [(-0.32 if c["name"] == "blink_sym" else c["bounds"][0]) for c in rig_meta["controls"]]
    ctrl_max_list = [(0.03 if c["name"] == "blink_sym" else c["bounds"][1]) for c in rig_meta["controls"]]
    ctrl_min = torch.tensor(ctrl_min_list, dtype=torch.float32, device=device)
    ctrl_max = torch.tensor(ctrl_max_list, dtype=torch.float32, device=device)
    ctrl_active = torch.tensor(
        [1.0 if c["name"] in MOOD_ACTIVE_CONTROL_NAMES else 0.0 for c in rig_meta["controls"]],
        dtype=torch.float32,
        device=device,
    )

    # Learnable parameters
    base_target = torch.tensor([0.0, -0.025, 1.635], dtype=torch.float32, device=device)
    log_focal = nn.Parameter(torch.tensor(math.log(95.0), dtype=torch.float32, device=device))
    cam_dist = nn.Parameter(torch.full((V,), 1.02, dtype=torch.float32, device=device))
    target_offset = nn.Parameter(torch.zeros((V, 3), dtype=torch.float32, device=device))
    delta_euler = nn.Parameter(torch.zeros((V, 3), dtype=torch.float32, device=device))

    ctrl_raw = nn.Parameter(torch.zeros(K, dtype=torch.float32, device=device))
    # In OpenRigLogic, negative blink_sym (-y) slightly widens Dahlia's narrow default palpebral slit to match test_face's almond aperture!
    with torch.no_grad():
        ctrl_raw[0] = -0.14  # blink_sym

    # Learnable C^infinity RBF weights `[M_rbf, 3]` (replaces per-vertex u_coarse/u_fine!)
    rbf_weights = nn.Parameter(torch.zeros((M_rbf, 3), dtype=torch.float32, device=device))
    # Per-texel residual albedo tint (low-res 256x256 during shape/lighting solve so lighting doesn't fight old MetaHuman freckles/lips)
    albedo_residual_lr = nn.Parameter(torch.zeros((1, 3, 256, 256), dtype=torch.float32, device=device))

    lighting = DifferentiableSkinLightingModel(num_views=V).to(device)

    # Target iris centers on front image for exact gaze convergence
    eye_info = ref_meta["eye_and_mood_analysis"]
    # Viewer's left = subject's Right Eye (`eye_r`); Viewer's right = subject's Left Eye (`eye_l`)!
    ref_iris_r = torch.tensor(eye_info["subject_right_viewer_left"]["iris_center_xy"], dtype=torch.float32, device=device)
    ref_iris_l = torch.tensor(eye_info["subject_left_viewer_right"]["iris_center_xy"], dtype=torch.float32, device=device)

    # Find exact iris center vertex on eye_l and eye_r (minimum Y_world = most anterior point of cornea/iris!)
    iris_vid_l = int(torch.argmin(eye_l_v0[:, 1]).item())
    iris_vid_r = int(torch.argmin(eye_r_v0[:, 1]).item())

    # Build tight 3-vertex local patch `[68, 3]` (< 2mm) around each landmark so upper & lower eyelids NEVER cross-couple!
    kd_h = cKDTree(head_np_all)
    _, lm_patch_vids_np = kd_h.query(head_np_all[lm68_vid_np], k=3)
    lm_patch_vids = torch.tensor(lm_patch_vids_np, dtype=torch.long, device=device)  # [68, 3]

    def assemble_geometry(enable_mood: bool, enable_sculpt: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if enable_sculpt:
            # Midline anchors (`x_m == 0`) must have `wx == 0` for exact C^infinity bilateral symmetry!
            w_pos = rbf_weights.clone()
            w_pos[:, 0] = w_pos[:, 0] * (1.0 - is_mid_anchor.squeeze(-1))
            w_mir = w_pos.clone()
            w_mir[:, 0] = -w_mir[:, 0]
            # For midline anchors, halve weight so (Phi_pos + Phi_mir) doesn't double-count
            scale_mid = 1.0 - 0.5 * is_mid_anchor
            raw_dv = (Phi_pos @ (w_pos * scale_mid)) + (Phi_mir @ (w_mir * scale_mid))

            # Smooth tanh bound within +/- 3.4 mm (preventing any over-sculpting while allowing crisp lip/nose/jaw refinement!)
            dv_x = 0.0034 * torch.tanh(raw_dv[:, 0] / 0.0034)
            dv_y_raw = 0.0032 * torch.tanh(raw_dv[:, 1] / 0.0032)
            dv_y_max = 0.0032 * (1.0 - 0.72 * mouth_zone)     # max +0.9mm backward on lips so teeth stay cleanly inside!
            dv_y = torch.minimum(dv_y_raw, dv_y_max)
            dv_z = 0.0034 * torch.tanh(raw_dv[:, 2] / 0.0034)

            delta_v = torch.stack([dv_x, dv_y, dv_z], dim=-1) * unlock_smooth
            delta_v = torch.where(dists_to_body.unsqueeze(-1) < 0.003, torch.zeros_like(delta_v), delta_v)
        else:
            delta_v = torch.zeros_like(head_v0)

        if enable_mood:
            c = torch.clamp(ctrl_raw, ctrl_min, ctrl_max) * ctrl_active
            c_pos = F.relu(c)
            c_neg = F.relu(-c)
            expr_h = torch.einsum("k,kvc->vc", c_pos, basis_pos_h) + torch.einsum("k,kvc->vc", c_neg, basis_neg_h)
            expr_el = torch.einsum("k,kvc->vc", c_pos, basis_pos_el) + torch.einsum("k,kvc->vc", c_neg, basis_neg_el)
            expr_er = torch.einsum("k,kvc->vc", c_pos, basis_pos_er) + torch.einsum("k,kvc->vc", c_neg, basis_neg_er)
        else:
            c = torch.zeros_like(ctrl_raw)
            expr_h = torch.zeros_like(head_v0)
            expr_el = torch.zeros_like(eye_l_v0)
            expr_er = torch.zeros_like(eye_r_v0)

        vh = head_v0 + delta_v + expr_h
        vel = eye_l_v0 + expr_el
        ver = eye_r_v0 + expr_er
        return vh, vel, ver, delta_v, c

    def step_loss(enable_mood: bool, enable_sculpt: bool, enable_photo: bool) -> tuple[torch.Tensor, dict[str, float]]:
        vh, vel, ver, delta_v, c_vec = assemble_geometry(enable_mood, enable_sculpt)
        focal_mm = torch.clamp(torch.exp(log_focal), 52.0, 165.0).expand(V)
        d_clamped = torch.clamp(cam_dist, 0.45, 2.50)
        rot_clamped = torch.clamp(delta_euler, -0.55, 0.55)
        R_w2c, cam_pos = make_orbit_camera_matrices(orbit_yaws_rad, rot_clamped, d_clamped, target_offset, base_target)

        vh_batch = vh.unsqueeze(0).expand(V, -1, -1)
        nh_batch = compute_vertex_normals(vh.unsqueeze(0), head_f).expand(V, -1, -1)
        pts_px, _ = project_points(vh_batch, R_w2c, cam_pos, focal_mm, W, H)

        # 1. 4-View Horizon Silhouette Loss
        loss_sil = compute_horizon_silhouette_loss(
            vh_batch, pts_px, head_f, edge_verts, edge_faces, cam_pos, ref_sdfs, ref_contours_list, valid_masks
        )

        # 2. Multi-View 68 Landmark Patch-Centroid Loss (Front + Right + Left — zero single-vertex pinching!)
        p_lm_front = pts_px[0, lm_patch_vids].mean(dim=1)     # [68, 2]
        loss_lm = (lm_w_front * F.huber_loss(p_lm_front, lm_ref_front, reduction="none", delta=3.0).sum(dim=-1)).mean()
        if lm_ref_right is not None:
            p_lm_r = pts_px[1, lm_patch_vids].mean(dim=1)
            loss_lm = loss_lm + 0.45 * (lm_w_right * F.huber_loss(p_lm_r, lm_ref_right, reduction="none", delta=3.5).sum(dim=-1)).sum() / (lm_w_right.sum() + 1e-5)
        if lm_ref_left is not None:
            p_lm_l = pts_px[2, lm_patch_vids].mean(dim=1)
            loss_lm = loss_lm + 0.45 * (lm_w_left * F.huber_loss(p_lm_l, lm_ref_left, reduction="none", delta=3.5).sum(dim=-1)).sum() / (lm_w_left.sum() + 1e-5)

        # 3. Exact Anterior Midline Profile Curve Loss on Right (+90°) and Left (-90°) views!
        # Match every reference anterior profile point (forehead -> nose bridge -> nose tip -> philtrum -> lips -> chin!)
        loss_prof = vh.new_tensor(0.0)
        for vi_p, prof_ref in ((1, prof_right), (2, prof_left)):
            mid_2d = pts_px[vi_p, midline_vids]               # [Mm, 2]
            # Restrict prof_ref to z span of midline_2d (forehead down to submental chin)
            y_min_m = mid_2d[:, 1].min().detach() + 2.0
            y_max_m = mid_2d[:, 1].max().detach() - 2.0
            valid_p = (prof_ref[:, 1] >= y_min_m) & (prof_ref[:, 1] <= y_max_m)
            if torch.any(valid_p):
                pr_sub = prof_ref[valid_p]
                d_pm = torch.cdist(pr_sub, mid_2d, p=2)
                loss_prof = loss_prof + F.huber_loss(d_pm.min(dim=1).values, torch.zeros(pr_sub.shape[0], device=device), reduction="mean", delta=2.5)

        # 4. Gaze convergence loss on Front view (eye_l & eye_r iris centers!)
        el_px, _ = project_points(vel.unsqueeze(0), R_w2c[0:1], cam_pos[0:1], focal_mm[0:1], W, H)
        er_px, _ = project_points(ver.unsqueeze(0), R_w2c[0:1], cam_pos[0:1], focal_mm[0:1], W, H)
        loss_gaze = F.huber_loss(el_px[0, iris_vid_l], ref_iris_l, delta=2.0) + F.huber_loss(er_px[0, iris_vid_r], ref_iris_r, delta=2.0)

        # 5. Differentiable Multi-View Photometric + Shading Gradient Loss
        loss_photo = vh.new_tensor(0.0)
        if enable_photo:
            # Photometric loss every 3rd step for 3x faster iteration with identical convergence!
            rast = render_differentiable_attributes(
                vh_batch, nh_batch, head_f, head_uv, head_f_uv, R_w2c, cam_pos, focal_mm, W // 2, H // 2
            )
            uv_g = torch.stack([rast["uv"][..., 0] * 2.0 - 1.0, (1.0 - rast["uv"][..., 1]) * 2.0 - 1.0], dim=-1)
            base_alb = F.grid_sample(
                head_tex_lin.permute(2, 0, 1).unsqueeze(0).expand(V, -1, -1, -1),
                uv_g, mode="bilinear", align_corners=False,
            ).permute(0, 2, 3, 1)
            res_alb = F.grid_sample(
                albedo_residual_lr.expand(V, -1, -1, -1),
                uv_g, mode="bilinear", align_corners=False,
            ).permute(0, 2, 3, 1)
            alb_eff = torch.clamp(base_alb + 0.25 * torch.tanh(res_alb), 0.01, 0.95)

            srmf_s = F.grid_sample(
                head_srmf_t.permute(2, 0, 1).unsqueeze(0).expand(V, -1, -1, -1),
                uv_g, mode="bilinear", align_corners=False,
            ).permute(0, 2, 3, 1)
            rough_s = 0.18 + srmf_s[..., 1:2] * (0.72 - 0.18)
            spec_s = 0.032 + srmf_s[..., 0:1] * 0.036

            shaded, _, _ = lighting(alb_eff, rough_s, spec_s, rast["norm_w"], rast["pos_w"], R_w2c, cam_pos, rast["mask"])
            imgs_lr = F.interpolate(imgs_lin.permute(0, 3, 1, 2), size=(H // 2, W // 2), mode="bilinear", align_corners=False).permute(0, 2, 3, 1)
            fg_lr = F.interpolate(fg_masks.unsqueeze(1), size=(H // 2, W // 2), mode="nearest").squeeze(1)
            val_lr = F.interpolate(valid_masks.unsqueeze(1), size=(H // 2, W // 2), mode="nearest").squeeze(1)
            overlap = (rast["mask"] > 0.5) & (fg_lr > 0.5) & (val_lr > 0.5)
            overlap_f = -F.max_pool2d(-overlap.float().unsqueeze(1), kernel_size=5, stride=1, padding=2).squeeze(1)
            l1_rgb = (torch.abs(shaded - imgs_lr).mean(dim=-1) * overlap_f).sum() / (overlap_f.sum() + 1e-5)

            e_pred = _sobel_edges(shaded.permute(0, 3, 1, 2))
            e_ref = _sobel_edges(imgs_lr.permute(0, 3, 1, 2))
            l1_grad = (torch.abs(e_pred - e_ref).mean(dim=1) * overlap_f).sum() / (overlap_f.sum() + 1e-5)
            loss_photo = 18.0 * l1_rgb + 14.0 * l1_grad + 0.8 * (albedo_residual_lr ** 2).mean()

        # 6. Regularizers (Mood sparsity, Bilateral Symmetry, Laplacian Bending, Camera prior)
        loss_mood_reg = vh.new_tensor(0.0)
        if enable_mood:
            # Sparse L1 + gentle L2 so only crisp mood controls activate without facial contortion
            loss_mood_reg = 0.35 * torch.abs(c_vec).mean() + 0.85 * (c_vec ** 2).mean()
            # Extra penalty on asymmetric blink/mouth unless genuinely needed
            loss_mood_reg = loss_mood_reg + 2.5 * (c_vec[1] ** 2 + c_vec[14] ** 2)

        loss_geom_reg = vh.new_tensor(0.0)
        if enable_sculpt:
            # Smooth L2 regularization on RBF control weights (in mm^2) + gentle surface Laplacian check
            loss_rbf = 0.08 * ((rbf_weights * 1000.0) ** 2).mean()
            lap1 = (delta_v - torch.sparse.mm(G_mat, delta_v)) * 1000.0
            loss_geom_reg = loss_rbf + 8.0 * (lap1 ** 2).mean()

        loss_cam_reg = 0.08 * (delta_euler ** 2).mean() + 0.05 * ((torch.log(focal_mm[0]) - math.log(95.0)) ** 2)

        total = (
            1.35 * loss_sil
            + 1.00 * loss_lm
            + 1.65 * loss_prof
            + (0.85 * loss_gaze if enable_mood else 0.15 * loss_gaze)
            + loss_photo
            + loss_mood_reg
            + loss_geom_reg
            + loss_cam_reg
        )
        metrics = {
            "total": float(total.item()),
            "sil": float(loss_sil.item()),
            "lm": float(loss_lm.item()),
            "prof": float(loss_prof.item()),
            "gaze": float(loss_gaze.item()),
            "photo": float(loss_photo.item()),
            "focal_mm": float(focal_mm[0].item()),
        }
        return total, metrics

    # ---------------- PHASE A: Camera Optics & Studio Lighting (120 steps) ----------------
    opt_a = torch.optim.Adam([
        {"params": [log_focal, cam_dist, target_offset, delta_euler], "lr": 1.5e-2},
        {"params": lighting.parameters(), "lr": 2.0e-2},
    ])
    for it in range(120):
        opt_a.zero_grad()
        loss, m = step_loss(enable_mood=False, enable_sculpt=False, enable_photo=(it >= 40))
        loss.backward()
        opt_a.step()
        if it in (0, 59, 119):
            print(f"  [Phase A {it:03d}/120] loss={m['total']:.3f} sil={m['sil']:.2f} lm={m['lm']:.2f} prof={m['prof']:.2f} focal={m['focal_mm']:.1f}mm")

    # ---------------- PHASE B: Resting Expression & Mood Fitting (140 steps) ----------------
    opt_b = torch.optim.Adam([
        {"params": [ctrl_raw], "lr": 1.2e-2},
        {"params": [log_focal, cam_dist, target_offset, delta_euler], "lr": 3.0e-3},
        {"params": lighting.parameters(), "lr": 8.0e-3},
        {"params": [albedo_residual_lr], "lr": 1.5e-2},
    ])
    for it in range(140):
        opt_b.zero_grad()
        loss, m = step_loss(enable_mood=True, enable_sculpt=False, enable_photo=True)
        loss.backward()
        opt_b.step()
        with torch.no_grad():
            ctrl_raw.copy_(torch.clamp(ctrl_raw, ctrl_min, ctrl_max) * ctrl_active)
        if it in (0, 69, 139):
            print(f"  [Phase B {it:03d}/140] loss={m['total']:.3f} sil={m['sil']:.2f} lm={m['lm']:.2f} gaze={m['gaze']:.2f}")

    # ---------------- PHASE C: C^infinity Paired-Mirror RBF Neutral ΔV + Joint Polish (220 steps) ----------------
    opt_c = torch.optim.Adam([
        {"params": [rbf_weights], "lr": 4.5e-4},
        {"params": [ctrl_raw], "lr": 3.0e-3},
        {"params": [log_focal, cam_dist, target_offset, delta_euler], "lr": 1.2e-3},
        {"params": lighting.parameters(), "lr": 4.0e-3},
        {"params": [albedo_residual_lr], "lr": 1.0e-2},
    ])
    sched_c = torch.optim.lr_scheduler.CosineAnnealingLR(opt_c, T_max=220, eta_min=8.0e-5)
    for it in range(220):
        opt_c.zero_grad()
        loss, m = step_loss(enable_mood=True, enable_sculpt=True, enable_photo=(it % 2 == 0))
        loss.backward()
        opt_c.step()
        sched_c.step()
        with torch.no_grad():
            ctrl_raw.copy_(torch.clamp(ctrl_raw, ctrl_min, ctrl_max) * ctrl_active)
        if it in (0, 70, 140, 219):
            print(f"  [Phase C {it:03d}/220] loss={m['total']:.3f} sil={m['sil']:.2f} lm={m['lm']:.2f} prof={m['prof']:.2f} photo={m['photo']:.2f}")

    # Extract final solved tensors & render multi-view visual overlay + per-view raster buffers for 4K PBR stage!
    with torch.no_grad():
        vh_fin, vel_fin, ver_fin, delta_v_world, c_fin = assemble_geometry(enable_mood=True, enable_sculpt=True)
        focal_fin = torch.clamp(torch.exp(log_focal), 52.0, 165.0).expand(V)
        d_fin = torch.clamp(cam_dist, 0.45, 2.50)
        rot_fin = torch.clamp(delta_euler, -0.55, 0.55)
        R_w2c, cam_pos = make_orbit_camera_matrices(orbit_yaws_rad, rot_fin, d_fin, target_offset, base_target)

        vh_batch = vh_fin.unsqueeze(0).expand(V, -1, -1)
        nh_batch = compute_vertex_normals(vh_fin.unsqueeze(0), head_f).expand(V, -1, -1)
        rast_fin = render_differentiable_attributes(
            vh_batch, nh_batch, head_f, head_uv, head_f_uv, R_w2c, cam_pos, focal_fin, W, H
        )

        uv_g = torch.stack([rast_fin["uv"][..., 0] * 2.0 - 1.0, (1.0 - rast_fin["uv"][..., 1]) * 2.0 - 1.0], dim=-1)
        base_alb = F.grid_sample(
            head_tex_lin.permute(2, 0, 1).unsqueeze(0).expand(V, -1, -1, -1),
            uv_g, mode="bilinear", align_corners=False,
        ).permute(0, 2, 3, 1)
        srmf_s = F.grid_sample(
            head_srmf_t.permute(2, 0, 1).unsqueeze(0).expand(V, -1, -1, -1),
            uv_g, mode="bilinear", align_corners=False,
        ).permute(0, 2, 3, 1)
        rough_s = 0.18 + srmf_s[..., 1:2] * (0.72 - 0.18)
        spec_s = 0.032 + srmf_s[..., 0:1] * 0.036
        shaded_fin, diff_irr_fin, spec_lobe_fin = lighting(
            base_alb, rough_s, spec_s, rast_fin["norm_w"], rast_fin["pos_w"], R_w2c, cam_pos, rast_fin["mask"]
        )

    # Convert world-space delta_v into head's local rest-space (`head_mw^{-1}` linear 3x3)
    head_mw = rig["head_mw"]
    R_local = np.linalg.inv(head_mw[:3, :3]).astype(np.float32)
    dv_world_np = delta_v_world.detach().cpu().numpy()
    dv_local_np = (dv_world_np @ R_local.T).astype(np.float32)

    # Save diagnostic multi-view alignment overlay (Reference + Tuned Mesh Silhouette & Landmarks)
    overlay_panels = []
    pts_px_np = rast_fin["pts_px"].detach().cpu().numpy()
    mask_fin_np = rast_fin["mask"].detach().cpu().numpy()
    for vi in range(V):
        ref_u8 = (ref["imgs_srgb"][vi] * 255.0).clip(0, 255).astype(np.uint8)
        ren_u8 = (linear_to_srgb(shaded_fin[vi].detach().cpu().numpy()) * 255.0).clip(0, 255).astype(np.uint8)
        blend = (0.58 * ref_u8.astype(np.float32) + 0.42 * ren_u8.astype(np.float32)).astype(np.uint8)
        cnts, _ = cv2.findContours((mask_fin_np[vi] > 0.5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(blend, cnts, -1, (80, 255, 130), 1)
        if vi == 0:
            for px, py in pts_px_np[0, lm68_vid_np]:
                cv2.circle(blend, (int(round(px)), int(round(py))), 2, (255, 220, 60), -1)
        overlay_panels.append(blend)
    Image.fromarray(np.concatenate(overlay_panels, axis=1)).save(out_dir / "diagnostic_multiview_fit_overlay.png")

    # Build PoseBone dictionary for `dahlia_char_face_gui`
    c_np = c_fin.detach().cpu().numpy()
    # Clamp blink_sym to natural expressive almond poise [-0.30 .. +0.03] accounting for Cycles 3D eyelash groom overhang
    c_np[0] = float(np.clip(c_np[0], -0.30, 0.03))
    pose_bone_values: dict[str, dict[str, float]] = {}
    active_summary: dict[str, float] = {}
    for ki, cinfo in enumerate(rig_meta["controls"]):
        val = float(c_np[ki])
        if abs(val) > 1e-4:
            active_summary[cinfo["name"]] = round(val, 4)
            for bname, axis, scale in cinfo["bindings"]:
                entry = pose_bone_values.setdefault(bname, {"x": 0.0, "y": 0.0, "z": 0.0})
                entry[axis] = round(entry[axis] + val * float(scale), 5)

    # Also add subtle pupil dilation control if reference pupil ratio differs from default MetaHuman (~0.33)
    ref_pupil_ratio = float(eye_info["colorimetry_linear"]["mean_pupil_to_iris_ratio"])
    pupil_ctrl = float(np.clip((ref_pupil_ratio - 0.33) * 2.2, -0.45, 0.55))
    for bname in ("CTRL_L_eye_pupil", "CTRL_R_eye_pupil"):
        entry = pose_bone_values.setdefault(bname, {"x": 0.0, "y": 0.0, "z": 0.0})
        entry["y"] = round(pupil_ctrl, 4)
    active_summary["pupil_sym_from_iris_ratio"] = round(pupil_ctrl, 4)

    # Compute anatomical displacement summary by facial region
    dv_mm = np.linalg.norm(dv_world_np, axis=-1) * 1000.0
    lip_vids = lm68_vid_np[48:68]
    nose_vids = lm68_vid_np[27:36]
    jaw_vids = lm68_vid_np[0:17]

    # Save solved buffers for Stage 4 (4K Biophysical PBR & Eye Synthesizer) and Stage 5 (Blender Addon)
    np.savez_compressed(
        out_dir / "solved_shape_and_mood.npz",
        delta_v_world=dv_world_np,
        delta_v_local=dv_local_np,
        vh_posed_world=vh_fin.detach().cpu().numpy(),
        nh_posed_world=nh_batch[0].detach().cpu().numpy(),
        R_w2c=R_w2c.detach().cpu().numpy(),
        cam_pos=cam_pos.detach().cpu().numpy(),
        focal_mm=focal_fin.detach().cpu().numpy(),
        rast_uv=rast_fin["uv"].detach().cpu().numpy(),
        rast_mask=mask_fin_np,
        rast_norm_w=rast_fin["norm_w"].detach().cpu().numpy(),
        diffuse_irradiance=diff_irr_fin.detach().cpu().numpy(),
        specular_lobe=spec_lobe_fin.detach().cpu().numpy(),
        lm68_vid=lm68_vid_np,
    )

    spec_dir_cam = F.normalize(-lighting.spec_light_dir_cam.detach(), dim=0).cpu().numpy().tolist()
    summary = {
        "solved_focal_length_mm": round(float(focal_fin[0].item()), 2),
        "front_camera_world_pos": [round(float(x), 4) for x in cam_pos[0].detach().cpu().numpy()],
        "front_camera_distance_m": round(float(d_fin[0].item()), 4),
        "studio_lighting_solved": {
            "key_light_dir_cam_space": [round(float(x), 4) for x in spec_dir_cam],
            "specular_intensity": round(float(torch.exp(lighting.log_spec_intensity).item()), 4),
            "rim_intensity": round(float(torch.exp(lighting.log_rim_intensity).item()), 4),
            "sh_ambient_dc_rgb": [round(float(x), 4) for x in lighting.sh_coeffs[0].detach().cpu().numpy()],
        },
        "micro_sculpt_stats_mm": {
            "max_displacement_mm": round(float(dv_mm.max()), 3),
            "mean_face_displacement_mm": round(float(dv_mm[dv_mm > 0.05].mean()), 3),
            "mean_lip_adjustment_mm": round(float(dv_mm[lip_vids].mean()), 3),
            "mean_nose_adjustment_mm": round(float(dv_mm[nose_vids].mean()), 3),
            "mean_jawline_adjustment_mm": round(float(dv_mm[jaw_vids].mean()), 3),
            "neck_seam_max_error_mm": round(float(dv_mm[rig["neck_seam_mask"] > 0.5].max()), 6),
        },
        "mood_controls_summary": active_summary,
        "face_gui_pose_bones": pose_bone_values,
        "final_losses": m,
    }
    (out_dir / "solved_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary["micro_sculpt_stats_mm"], indent=2))
    print("Active Mood Controls:", json.dumps(active_summary, indent=2))
    return summary
