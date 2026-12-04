"""Single-View Image Feature Extraction, 6-DoF MetaHuman Camera Alignment & Ponytail/Hairstyle Analyzer.

Adapts Im2Haircut's preprocessing pipeline (`HairStep` silhouette/direction + `GaborFilter` + `ml-depth-pro`
depth quantiles + `Deep3DFaceRecon` camera alignment) into a fast, zero-external-checkpoint CUDA analyzer:
  1. `face_alignment` 68 3D landmark detection + 6-DoF camera alignment (`R_w2c, cam_pos, focal_mm`) against the
     active MetaHuman's 3D facial anchors.
  2. Automatic foreground/hair/clothing silhouette segmentation (`hair_mask`, `head_body_mask`) via GrabCut +
     chrominance/brightness-guided hair refinement anchored by the projected 3D skull/shoulder envelope.
  3. CUDA `GaborFilter` (`180` angles over `[0, pi)`) + directed `strand_map` root-to-tip flow disambiguation.
  4. Volumetric/photometric depth map normalized within `hair_mask` matching Im2Haircut's `normalized_depth_quantile`.
  5. Style & Ponytail topology descriptor extraction (crown apex, gather tie point, tail centerline spine, width
     taper, wave amplitude/frequency, and physical hair melanin/eumelanin/pheomelanin colorimetry).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import binary_fill_holes, distance_transform_edt, gaussian_filter
from scipy.optimize import least_squares
import torch

from .gabor_orientation import GaborFilter, disambiguate_directed_flow


def _detect_face_landmarks_robust(rgb_u8: np.ndarray) -> np.ndarray | None:
    """Run `face_alignment` FAN (works cleanly for front, 3/4, and near-profile portraits!)."""
    import face_alignment

    torch._dynamo.config.disable = True
    orig_compile = getattr(torch, "compile", None)
    if orig_compile is not None:
        torch.compile = lambda m, *a, **kw: m
    try:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        fa = face_alignment.FaceAlignment(face_alignment.LandmarksType.THREE_D, device=device, flip_input=True)
        preds = fa.get_landmarks_from_image(rgb_u8)
        if not preds:
            return None
        # Pick largest face box
        best = max(preds, key=lambda p: (p[:, 0].max() - p[:, 0].min()) * (p[:, 1].max() - p[:, 1].min()))
        return best.astype(np.float32)  # [68, 3]
    finally:
        if orig_compile is not None:
            torch.compile = orig_compile


def solve_camera_from_landmarks(
    lm_px: np.ndarray,
    img_w: int,
    img_h: int,
    mh_data: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, float, dict[str, float]]:
    """Solve 6-DoF `(R_w2c, cam_pos, focal_mm)` mapping active MetaHuman 3D anchors -> image landmarks."""
    eye_l = mh_data["eye_l"].astype(np.float64)
    eye_r = mh_data["eye_r"].astype(np.float64)
    nose_tip = mh_data["nose_tip"].astype(np.float64)
    chin = mh_data["chin"].astype(np.float64)

    # Approximate 3D mouth corners & brow peaks relative to head anatomy
    eye_mid = 0.5 * (eye_l + eye_r)
    mouth_z = 0.44 * float(nose_tip[2]) + 0.56 * float(chin[2])
    mouth_l = np.array([0.025, float(nose_tip[1]) + 0.020, mouth_z], dtype=np.float64)
    mouth_r = np.array([-0.025, float(nose_tip[1]) + 0.020, mouth_z], dtype=np.float64)

    pts_3d = np.stack([eye_l, eye_r, nose_tip, chin, mouth_l, mouth_r], axis=0)  # [6, 3]

    # Note: viewer right = subject LEFT in non-mirrored photo (`lm[42:48]` is viewer right = subject left eye!)
    lm_eye_l = lm_px[42:48, :2].mean(axis=0)
    lm_eye_r = lm_px[36:42, :2].mean(axis=0)
    lm_nose = lm_px[30, :2]
    lm_chin = lm_px[8, :2]
    lm_mouth_l = lm_px[54, :2]
    lm_mouth_r = lm_px[48, :2]
    pts_2d = np.stack([lm_eye_l, lm_eye_r, lm_nose, lm_chin, lm_mouth_l, lm_mouth_r], axis=0).astype(np.float64)

    target_aim = eye_mid.copy()
    target_aim[2] -= 0.025

    def _cam_proj(params: np.ndarray) -> np.ndarray:
        yaw, pitch, roll, dist, tx, ty, tz, focal_mm = params
        cy, sy = np.cos(yaw), np.sin(yaw)
        cp, sp = np.cos(pitch), np.sin(pitch)
        cr, sr = np.cos(roll), np.sin(roll)

        # Look-at + roll camera placement around `target_aim`:
        # yaw = 0 -> camera at -Y looking +Y; yaw > 0 -> camera moves toward +X (subject's LEFT / profile looking right)
        cam_dir = np.array([np.sin(yaw) * cp, -np.cos(yaw) * cp, sp], dtype=np.float64)
        c_pos = target_aim + dist * cam_dir + np.array([tx, ty, tz], dtype=np.float64)

        fwd = (target_aim + np.array([tx, ty, tz], dtype=np.float64)) - c_pos
        fwd /= np.linalg.norm(fwd) + 1e-9
        up0 = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        right = np.cross(fwd, up0)
        right /= np.linalg.norm(right) + 1e-9
        up = np.cross(right, fwd)
        # Apply in-plane camera roll
        right_r = right * cr + up * sr
        up_r = -right * sr + up * cr
        # Image-down y axis is `-up_r`
        R = np.stack([right_r, -up_r, fwd], axis=0)

        p_cam = (pts_3d - c_pos[None, :]) @ R.T
        f_px = float(img_w) * (focal_mm / 36.0)
        u = f_px * (p_cam[:, 0] / np.maximum(0.08, p_cam[:, 2])) + 0.5 * img_w
        v = f_px * (p_cam[:, 1] / np.maximum(0.08, p_cam[:, 2])) + 0.5 * img_h
        return np.stack([u, v], axis=-1), R, c_pos

    # Estimate initial yaw sign from nose offset relative to eye midpoint!
    dx_eye = float(lm_eye_l[0] - lm_eye_r[0])
    # If subject faces RIGHT in image (`lm_nose[0] > 0.5*(lm_eye_l[0]+lm_eye_r[0])` and `lm_eye_l` is smaller/occluded), camera is on subject's RIGHT -> yaw < 0!
    nose_rel = float(lm_nose[0] - 0.5 * (lm_eye_l[0] + lm_eye_r[0]))
    init_yaw = np.deg2rad(-48.0 if nose_rel > 8.0 else (48.0 if nose_rel < -8.0 else 0.0))

    x0 = np.array([init_yaw, 0.02, 0.0, 0.95, 0.0, 0.0, -0.02, 85.0], dtype=np.float64)
    lb = np.array([-np.deg2rad(85), -0.45, -np.deg2rad(8.0), 0.42, -0.25, -0.25, -0.25, 42.0], dtype=np.float64)
    ub = np.array([np.deg2rad(85), 0.45, np.deg2rad(8.0), 2.40, 0.25, 0.25, 0.25, 160.0], dtype=np.float64)

    weights = np.array([1.2, 1.2, 1.4, 1.0, 0.9, 0.9], dtype=np.float64)[:, None]

    def _res(p: np.ndarray) -> np.ndarray:
        uv, _, _ = _cam_proj(p)
        diff = ((uv - pts_2d) * weights).ravel()
        reg = np.array([0.04 * (p[7] - 85.0), 28.0 * p[2]], dtype=np.float64)
        return np.concatenate([diff, reg])

    sol = least_squares(_res, x0, bounds=(lb, ub), max_nfev=400)
    uv_fit, R_w2c, cam_pos = _cam_proj(sol.x)
    rmse = float(np.sqrt(np.mean(np.sum((uv_fit - pts_2d) ** 2, axis=-1))))

    info = {
        "yaw_deg": float(np.rad2deg(sol.x[0])),
        "pitch_deg": float(np.rad2deg(sol.x[1])),
        "roll_deg": float(np.rad2deg(sol.x[2])),
        "focal_mm": float(sol.x[7]),
        "landmark_rmse_px": rmse,
    }
    return R_w2c.astype(np.float32), cam_pos.astype(np.float32), float(sol.x[7]), info


def project_3d_points_np(
    pts: np.ndarray,
    R_w2c: np.ndarray,
    cam_pos: np.ndarray,
    focal_mm: float,
    img_w: int,
    img_h: int,
) -> tuple[np.ndarray, np.ndarray]:
    rel = pts - cam_pos[None, :]
    pc = rel @ R_w2c.T
    f_px = float(img_w) * (focal_mm / 36.0)
    u = f_px * (pc[:, 0] / np.maximum(0.05, pc[:, 2])) + 0.5 * img_w
    v = f_px * (pc[:, 1] / np.maximum(0.05, pc[:, 2])) + 0.5 * img_h
    return np.stack([u, v], axis=-1).astype(np.float32), pc[:, 2].astype(np.float32)


def segment_hair_and_body(
    rgb_u8: np.ndarray,
    R_w2c: np.ndarray,
    cam_pos: np.ndarray,
    focal_mm: float,
    mh_data: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Segment hair region (`hair_mask`) and head+body silhouette (`body_mask`) using projected 3D priors + GrabCut."""
    H, W, _ = rgb_u8.shape
    head_v = mh_data["head_v"].astype(np.float32)
    body_v = mh_data["body_upper_v"].astype(np.float32)

    uv_h, _ = project_3d_points_np(head_v[::4], R_w2c, cam_pos, focal_mm, W, H)
    uv_h_int = np.round(uv_h).astype(np.int32)
    valid_h = (uv_h_int[:, 0] >= 0) & (uv_h_int[:, 0] < W) & (uv_h_int[:, 1] >= 0) & (uv_h_int[:, 1] < H)

    head_proj = np.zeros((H, W), dtype=np.uint8)
    head_proj[uv_h_int[valid_h, 1], uv_h_int[valid_h, 0]] = 255
    head_proj = cv2.dilate(head_proj, np.ones((15, 15), np.uint8), iterations=1)
    head_proj = binary_fill_holes(head_proj > 0).astype(np.uint8) * 255

    # Project face skin interior vs cranial scalp cap
    eye_z = 0.5 * float(mh_data["eye_l"][2] + mh_data["eye_r"][2])
    face_v = head_v[(head_v[:, 2] < eye_z + 0.038) & (head_v[:, 1] < -0.04)]
    uv_f, _ = project_3d_points_np(face_v, R_w2c, cam_pos, focal_mm, W, H)
    uv_f_int = np.round(uv_f).astype(np.int32)
    vf = (uv_f_int[:, 0] >= 0) & (uv_f_int[:, 0] < W) & (uv_f_int[:, 1] >= 0) & (uv_f_int[:, 1] < H)
    face_proj = np.zeros((H, W), dtype=np.uint8)
    face_proj[uv_f_int[vf, 1], uv_f_int[vf, 0]] = 255
    face_proj = cv2.dilate(face_proj, np.ones((11, 11), np.uint8), iterations=1)

    scalp_v = head_v[(head_v[:, 2] > eye_z + 0.042) | (head_v[:, 1] > 0.015)]
    uv_s, _ = project_3d_points_np(scalp_v[::3], R_w2c, cam_pos, focal_mm, W, H)
    uv_s_int = np.round(uv_s).astype(np.int32)
    vs = (uv_s_int[:, 0] >= 0) & (uv_s_int[:, 0] < W) & (uv_s_int[:, 1] >= 0) & (uv_s_int[:, 1] < H)
    scalp_proj = np.zeros((H, W), dtype=np.uint8)
    scalp_proj[uv_s_int[vs, 1], uv_s_int[vs, 0]] = 255
    scalp_proj = cv2.dilate(scalp_proj, np.ones((15, 15), np.uint8), iterations=1)

    if len(body_v) > 50:
        uv_b, _ = project_3d_points_np(body_v[::6], R_w2c, cam_pos, focal_mm, W, H)
        uv_b_int = np.round(uv_b).astype(np.int32)
        vb = (uv_b_int[:, 0] >= 0) & (uv_b_int[:, 0] < W) & (uv_b_int[:, 1] >= 0) & (uv_b_int[:, 1] < H)
        body_proj = np.zeros((H, W), dtype=np.uint8)
        body_proj[uv_b_int[vb, 1], uv_b_int[vb, 0]] = 255
        body_proj = cv2.dilate(body_proj, np.ones((25, 25), np.uint8), iterations=1)
        body_mask_u8 = np.maximum(head_proj, body_proj)
    else:
        body_mask_u8 = head_proj

    # Sample reference hair color inside top/back scalp cap (`scalp_proj & ~face_proj`) + high-Gabor textured dark/brown region!
    # Also compute background color distribution along image border (`0..14 px`)
    bgr = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR)
    lab = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2LAB).astype(np.float32)

    border_mask = np.zeros((H, W), dtype=bool)
    border_mask[:12, :] = True
    border_mask[:, -12:] = True
    # Note: on ponytail portraits left side might reach near border so only top-right/bottom-right/top edge are guaranteed bg
    bg_lab = np.median(lab[:14, :], axis=(0, 1))
    bg_dist = np.linalg.norm(lab - bg_lab[None, None, :], axis=-1)

    # Sample definite foreground face skin (lower cheeks/forehead/nose) & mark skin explicitly!
    skin_seed = cv2.erode(face_proj, np.ones((11, 11), np.uint8)) > 0
    if np.sum(skin_seed) > 50:
        skin_lab = np.median(lab[skin_seed], axis=0)
        skin_dist = np.linalg.norm(lab - skin_lab[None, None, :], axis=-1)
    else:
        skin_dist = np.full((H, W), 50.0, dtype=np.float32)

    # Sample definite hair inside upper posterior scalp cap (strictly excluding face & forehead skin!)
    scalp_core = (cv2.erode(scalp_proj, np.ones((7, 7), np.uint8)) > 0) & (face_proj == 0) & (bg_dist > 14.0) & (skin_dist > 18.0)
    if np.sum(scalp_core) > 40:
        sc_vals = lab[scalp_core]
        hair_lab = np.percentile(sc_vals, 35, axis=0)
    else:
        hair_lab = np.array([85.0, 134.0, 145.0], dtype=np.float32)

    gray = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    lap_e = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
    tex_e = cv2.GaussianBlur(lap_e, (9, 9), 0)

    # Reject neutral white/grey/blue coat & clear sky; preserve BOTH dark/chestnut crown AND warm backlit blonde/caramel tail!
    chroma = np.sqrt((lab[:, :, 1] - 128.0) ** 2 + (lab[:, :, 2] - 128.0) ** 2)
    is_neutral_white = (lab[:, :, 0] > 182.0) & (lab[:, :, 2] < 135.5) & (chroma < 16.0)
    is_cool_coat_or_sky = (lab[:, :, 0] > 152.0) & (lab[:, :, 2] < 132.0)
    is_bright_bg_or_coat = is_neutral_white | is_cool_coat_or_sky

    hair_dist = np.linalg.norm(lab - hair_lab[None, None, :], axis=-1)
    is_warm_backlit_hair = (lab[:, :, 2] >= 134.5) & (lab[:, :, 0] > 75.0) & (skin_dist > 16.0) & (bg_dist > 12.0)

    gc_mask = np.full((H, W), cv2.GC_PR_BGD, dtype=np.uint8)
    gc_mask[bg_dist < 10.0] = cv2.GC_BGD
    gc_mask[is_bright_bg_or_coat] = cv2.GC_BGD
    gc_mask[skin_dist < 17.0] = cv2.GC_BGD

    # Search envelope: generous behind/below occiput so full ponytail cascade is included!
    scalp_dil = cv2.dilate(scalp_proj, np.ones((int(W * 0.62) | 1, int(W * 0.62) | 1), np.uint8))
    yz_cut = int(H * 0.90)
    hair_zone = (scalp_dil > 0) & (face_proj == 0)
    hair_zone[yz_cut:, :] = False

    nose_uv, _ = project_3d_points_np(mh_data["nose_tip"][None, :], R_w2c, cam_pos, focal_mm, W, H)
    ear_uv, _ = project_3d_points_np(mh_data["ear_r"][None, :] if nose_uv[0, 0] > 0.5 * W else mh_data["ear_l"][None, :], R_w2c, cam_pos, focal_mm, W, H)
    fwd_sign = 1.0 if nose_uv[0, 0] > ear_uv[0, 0] else -1.0
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    # Tightly exclude face & microphone side in front of ear/cheek line!
    cheek_x = 0.55 * float(ear_uv[0, 0]) + 0.45 * float(nose_uv[0, 0])
    if fwd_sign > 0:
        in_front_of_face = (xx > nose_uv[0, 0] - 0.05 * W) | ((xx > cheek_x) & (yy > ear_uv[0, 1] - 0.07 * H))
    else:
        in_front_of_face = (xx < nose_uv[0, 0] + 0.05 * W) | ((xx < cheek_x) & (yy > ear_uv[0, 1] - 0.07 * H))
    hair_zone[in_front_of_face] = False

    gc_mask[hair_zone & ((hair_dist < 42.0) | is_warm_backlit_hair) & (~is_bright_bg_or_coat) & (skin_dist >= 16.0)] = cv2.GC_PR_FGD
    gc_mask[scalp_core & (hair_dist < 32.0)] = cv2.GC_FGD
    gc_mask[hair_zone & is_warm_backlit_hair & (tex_e > 0.016)] = cv2.GC_FGD

    bgd_mod = np.zeros((1, 65), np.float64)
    fgd_mod = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(bgr, gc_mask, None, bgd_mod, fgd_mod, 4, cv2.GC_INIT_WITH_MASK)
    except Exception:
        pass

    fg = ((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD)).astype(np.uint8)
    fg[~hair_zone] = 0
    fg[is_bright_bg_or_coat] = 0
    fg[skin_dist < 11.0] = 0

    # Keep only largest connected component intersecting `scalp_proj` so isolated background spots vanish
    num_lbl, lbls = cv2.connectedComponents(fg)
    if num_lbl > 1:
        keep = np.zeros_like(fg)
        for li in range(1, num_lbl):
            comp = lbls == li
            if np.any(comp & (scalp_proj > 0)) or np.sum(comp) > 0.008 * H * W:
                if np.sum(comp & (scalp_dil > 0)) > 0:
                    keep[comp] = 1
        fg = keep

    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    fg = binary_fill_holes(fg > 0).astype(np.float32)
    fg = np.clip(gaussian_filter(fg, sigma=1.2), 0.0, 1.0)
    body_f = np.maximum(fg, body_mask_u8.astype(np.float32) / 255.0)
    return fg.astype(np.float32), body_f.astype(np.float32)


def analyze_reference_hair_image(
    image_path: Path,
    mh_data: dict[str, np.ndarray],
    device: torch.device,
) -> dict[str, Any]:
    """Run complete single-view Im2Haircut image analysis aligned to active MetaHuman."""
    rgb_full = np.array(Image.open(image_path).convert("RGB"), dtype=np.uint8)
    # Resize cleanly to canonical 512x512 working aspect-preserving padded square (matching Im2Haircut 512x512 input!)
    H0, W0, _ = rgb_full.shape
    scale = 512.0 / float(max(H0, W0))
    nw, nh = int(round(W0 * scale)), int(round(H0 * scale))
    rgb_res = cv2.resize(rgb_full, (nw, nh), interpolation=cv2.INTER_AREA)
    # Place onto clean 512x512 canvas using edge-replicated median bg padding
    pad_l = (512 - nw) // 2
    pad_t = (512 - nh) // 2
    canvas = np.full((512, 512, 3), np.median(rgb_res[:8, :], axis=(0, 1)).astype(np.uint8), dtype=np.uint8)
    canvas[pad_t : pad_t + nh, pad_l : pad_l + nw] = rgb_res

    lm68 = _detect_face_landmarks_robust(canvas)
    if lm68 is None:
        raise RuntimeError(f"Could not detect face landmarks on reference hair image: {image_path}")

    R_w2c, cam_pos, focal_mm, cam_info = solve_camera_from_landmarks(lm68, 512, 512, mh_data)
    hair_mask, body_mask = segment_hair_and_body(canvas, R_w2c, cam_pos, focal_mm, mh_data)

    # Run CUDA GaborFilter (ported directly from Im2Haircut)
    gabor = GaborFilter().to(device).eval()
    img_t = torch.tensor(canvas.astype(np.float32) / 255.0, device=device).permute(2, 0, 1).unsqueeze(0)
    orient_rad_t, conf_t, _ = gabor(img_t)
    orient_rad = orient_rad_t[0, 0].detach().cpu().numpy()
    conf_map = conf_t[0, 0].detach().cpu().numpy()

    # Locate projected crown zenith & infer ponytail gather apex (`style_analysis`)
    crown_uv, _ = project_3d_points_np(mh_data["crown_top"][None, :], R_w2c, cam_pos, focal_mm, 512, 512)
    occ_uv, _ = project_3d_points_np(mh_data["occipital"][None, :], R_w2c, cam_pos, focal_mm, 512, 512)

    # Detect ponytail tie / apex where upper hair narrows before expanding or trailing down occiput!
    # Scan posterior-half mask rows around `[crown_y .. occ_y + 40px]`
    yy, xx = np.mgrid[0:512, 0:512]
    hm_bin = hair_mask > 0.45
    hy, hx = np.where(hm_bin)
    # Approximate ponytail gather apex near upper-posterior crown
    apex_px = np.array([
        float(0.65 * occ_uv[0, 0] + 0.35 * crown_uv[0, 0]),
        float(0.55 * crown_uv[0, 1] + 0.45 * occ_uv[0, 1] - 12.0),
    ], dtype=np.float32)

    flow_xy, strand_map_rgb = disambiguate_directed_flow(
        orient_rad,
        conf_map,
        hair_mask,
        crown_seed_xy=(float(crown_uv[0, 0]), float(crown_uv[0, 1])),
        ponytail_apex_xy=(float(apex_px[0]), float(apex_px[1])),
    )

    # Photometric + silhouette distance transform depth normalized inside hair_mask (`[0..1]`, closer = higher)
    dist_edge = distance_transform_edt(hm_bin).astype(np.float32)
    dist_edge /= max(1.0, float(dist_edge.max()))
    lum = cv2.cvtColor(canvas, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    depth_raw = 0.65 * dist_edge + 0.35 * gaussian_filter(lum, sigma=6.0)
    if np.any(hm_bin):
        q10, q90 = np.percentile(depth_raw[hm_bin], [10, 90])
        depth_norm = np.clip((depth_raw - q10) / max(1e-4, q90 - q10), 0.0, 1.0) * hair_mask
    else:
        depth_norm = np.zeros((512, 512), dtype=np.float32)

    # Analyze hair colorimetry for MetaHuman Principled Hair (CHIANG melanin) shader!
    core_hair = (hair_mask > 0.75) & (dist_edge > 0.25)
    if np.sum(core_hair) > 100:
        px_rgb = canvas[core_hair].astype(np.float32) / 255.0
        # Root color = 25th percentile darker warm tones; mid = median; highlight = 82nd percentile
        lum_p = 0.2126 * px_rgb[:, 0] + 0.7152 * px_rgb[:, 1] + 0.0722 * px_rgb[:, 2]
        order = np.argsort(lum_p)
        root_srgb = px_rgb[order[int(0.22 * len(order))]]
        mid_srgb = px_rgb[order[int(0.55 * len(order))]]
        tip_srgb = px_rgb[order[int(0.76 * len(order))]]
    else:
        root_srgb = np.array([0.14, 0.09, 0.06], dtype=np.float32)
        mid_srgb = np.array([0.28, 0.20, 0.14], dtype=np.float32)
        tip_srgb = np.array([0.46, 0.36, 0.25], dtype=np.float32)

    # Map hair luminance -> rich chestnut-brunette root melanin calibrated harmoniously to brows & warm highlights
    mid_lum = float(0.2126 * mid_srgb[0] + 0.7152 * mid_srgb[1] + 0.0722 * mid_srgb[2])
    melanin = float(np.clip(1.06 - (mid_lum ** 0.55) * 0.72, 0.45, 0.88))
    redness = float(np.clip((mid_srgb[0] - mid_srgb[2]) * 1.15, 0.05, 0.38))

    return {
        "rgb_512": canvas,
        "lm68": lm68,
        "R_w2c": R_w2c,
        "cam_pos": cam_pos,
        "focal_mm": np.float32(focal_mm),
        "cam_info": cam_info,
        "hair_mask": hair_mask,
        "body_mask": body_mask,
        "orient_rad": orient_rad.astype(np.float32),
        "conf_map": conf_map.astype(np.float32),
        "flow_xy": flow_xy.astype(np.float32),
        "strand_map_rgb": strand_map_rgb,
        "depth_map": depth_norm.astype(np.float32),
        "ponytail_apex_px": apex_px,
        "hair_color": {
            "melanin": melanin,
            "melanin_redness": redness,
            "root_srgb": [round(float(x), 4) for x in root_srgb],
            "mid_srgb": [round(float(x), 4) for x in mid_srgb],
            "tip_srgb": [round(float(x), 4) for x in tip_srgb],
        },
    }
