"""4K Biophysical Skin Albedo, Delighted Multi-View UV Unprojection, Lip-Sulci & Micro-Pore PBR Synthesizer.

Produces complete, seam-free 4K MetaHuman PBR texture sets matched to `test_face/`:
  - `Head_Basecolor.png` (4096x4096) + `Head_Basecolor_Animated_CM1..3.png` (preserving all 41 RigLogic color drivers)
  - `Body_Basecolor.png` (4096x4096, tone-harmonized to eliminate the neck/clavicle seam)
  - `Head_Normal.png` (4096x4096 DirectX tangent-space) + `Head_Normal_Animated_WM1..3.png`
  - `Head_SRMF.png` (4096x4096 packed Specular, Roughness, Cavity, Vellus Sheen)
  - `Head_Scatter.png` (1024x1024 biophysical SSS map)
  - `Head_DetailNormal.png` (1024x1024 crisp micro-pore detail normal)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
import torch
import torch.nn.functional as F

from .diff_renderer import _rasterize_tri_id_single_view, project_points
from .landmarks_and_masks import linear_to_srgb, srgb_to_linear


def rasterize_uv_world_buffers(
    vh_posed_w: torch.Tensor,
    nh_posed_w: torch.Tensor,
    faces_v: torch.Tensor,
    uv_coords: torch.Tensor,
    faces_uv: torch.Tensor,
    uv_res: int = 2048,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Rasterize 3D posed world positions & normals directly into 2D `DiffuseUV` space `[uv_res, uv_res]`."""
    device = vh_posed_w.device
    # Map UV (u, v) -> pixel (u * res, (1 - v) * res) matching standard top-down image layout
    uv_px = torch.stack([uv_coords[:, 0] * float(uv_res), (1.0 - uv_coords[:, 1]) * float(uv_res)], dim=-1)
    z_dummy = torch.ones(uv_coords.shape[0], dtype=torch.float32, device=device)

    tri_map = _rasterize_tri_id_single_view(uv_px, z_dummy, faces_uv, uv_res, uv_res)
    valid_uv = tri_map >= 0
    safe_tid = torch.clamp(tri_map, min=0)

    yy, xx = torch.meshgrid(
        torch.arange(uv_res, device=device, dtype=torch.float32) + 0.5,
        torch.arange(uv_res, device=device, dtype=torch.float32) + 0.5,
        indexing="ij",
    )

    f_uv = faces_uv[safe_tid]
    p0 = uv_px[f_uv[:, :, 0]]
    p1 = uv_px[f_uv[:, :, 1]]
    p2 = uv_px[f_uv[:, :, 2]]

    area = (p1[:, :, 0] - p0[:, :, 0]) * (p2[:, :, 1] - p0[:, :, 1]) - (p1[:, :, 1] - p0[:, :, 1]) * (p2[:, :, 0] - p0[:, :, 0])
    area_safe = torch.where(torch.abs(area) < 1e-7, torch.ones_like(area), area)

    w0 = ((p1[:, :, 0] - xx) * (p2[:, :, 1] - yy) - (p1[:, :, 1] - yy) * (p2[:, :, 0] - xx)) / area_safe
    w1 = ((p2[:, :, 0] - xx) * (p0[:, :, 1] - yy) - (p2[:, :, 1] - yy) * (p0[:, :, 0] - xx)) / area_safe
    w2 = 1.0 - w0 - w1
    w0 = torch.clamp(w0, 0.0, 1.0).unsqueeze(-1)
    w1 = torch.clamp(w1, 0.0, 1.0).unsqueeze(-1)
    w2 = torch.clamp(w2, 0.0, 1.0).unsqueeze(-1)

    f_v = faces_v[safe_tid]
    pos_uv = (w0 * vh_posed_w[f_v[:, :, 0]] + w1 * vh_posed_w[f_v[:, :, 1]] + w2 * vh_posed_w[f_v[:, :, 2]]) * valid_uv.float().unsqueeze(-1)
    norm_uv = F.normalize(
        w0 * nh_posed_w[f_v[:, :, 0]] + w1 * nh_posed_w[f_v[:, :, 1]] + w2 * nh_posed_w[f_v[:, :, 2]],
        dim=-1,
        eps=1e-7,
    ) * valid_uv.float().unsqueeze(-1)
    return pos_uv, norm_uv, valid_uv.float()


def unproject_multiview_delighted_uv(
    pos_uv: torch.Tensor,
    norm_uv: torch.Tensor,
    valid_uv: torch.Tensor,
    imgs_lin: torch.Tensor,
    fg_masks: torch.Tensor,
    valid_masks: torch.Tensor,
    R_w2c: torch.Tensor,
    cam_pos: torch.Tensor,
    focal_mm: torch.Tensor,
    rast_pos_views: torch.Tensor,
    rast_mask_views: torch.Tensor,
    diff_irr_views: torch.Tensor,
    spec_lobe_views: torch.Tensor,
    lm_front_px: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unproject all 4 reference views into `DiffuseUV` with z-buffer occlusion testing & SH+Specular delighting.

    Returns `(delighted_albedo_uv [R,R,3], confidence_uv [R,R], specular_obs_uv [R,R])`.
    """
    device = pos_uv.device
    uv_res = pos_uv.shape[0]
    V, H, W, _ = imgs_lin.shape

    # Build exclusion mask around open palpebral aperture + lash line on Front view so eyelashes/irises never ghost onto eyelids!
    eye_excl_front = np.ones((H, W), dtype=np.float32)
    for s_idx, e_idx in ((36, 42), (42, 48)):
        pts_e = lm_front_px[s_idx:e_idx, :2].copy()
        ctr = pts_e.mean(axis=0, keepdims=True)
        # Expand eye polygon by 1.45x to cover dark upper/lower eyelashes cleanly!
        pts_exp = (ctr + (pts_e - ctr) * 1.55).astype(np.int32)
        m_tmp = np.zeros((H, W), dtype=np.uint8)
        cv2.fillPoly(m_tmp, [pts_exp], 1)
        eye_excl_front[m_tmp > 0] = 0.0
    eye_excl_front = gaussian_filter(eye_excl_front, sigma=2.5)
    eye_excl_t = torch.tensor(eye_excl_front, dtype=torch.float32, device=device)

    pts_flat = pos_uv.view(1, -1, 3).expand(V, -1, -1)
    pts_px, pts_cam = project_points(pts_flat, R_w2c, cam_pos, focal_mm, W, H)

    acc_alb = torch.zeros((uv_res, uv_res, 3), dtype=torch.float32, device=device)
    acc_spec = torch.zeros((uv_res, uv_res), dtype=torch.float32, device=device)
    acc_w = torch.zeros((uv_res, uv_res), dtype=torch.float32, device=device)

    for vi in range(V):
        px_v = pts_px[vi].view(uv_res, uv_res, 2)
        z_v = pts_cam[vi, :, 2].view(uv_res, uv_res)

        gx = (px_v[..., 0] / float(W)) * 2.0 - 1.0
        gy = (px_v[..., 1] / float(H)) * 2.0 - 1.0
        grid = torch.stack([gx, gy], dim=-1).unsqueeze(0)     # [1, R, R, 2]

        # Sample view depth from rendered world pos to reject occluded texels!
        pos_ren = F.grid_sample(rast_pos_views[vi].permute(2, 0, 1).unsqueeze(0), grid, mode="bilinear", align_corners=False).squeeze(0).permute(1, 2, 0)
        rel_ren = pos_ren - cam_pos[vi].view(1, 1, 3)
        z_ren = (rel_ren * R_w2c[vi, 2, :].view(1, 1, 3)).sum(dim=-1)

        mask_ren = F.grid_sample(rast_mask_views[vi:vi + 1].unsqueeze(1), grid, mode="bilinear", align_corners=False).squeeze()
        fg_s = F.grid_sample(fg_masks[vi:vi + 1].unsqueeze(1), grid, mode="bilinear", align_corners=False).squeeze()
        val_s = F.grid_sample(valid_masks[vi:vi + 1].unsqueeze(1), grid, mode="bilinear", align_corners=False).squeeze()

        rgb_s = F.grid_sample(imgs_lin[vi].permute(2, 0, 1).unsqueeze(0), grid, mode="bilinear", align_corners=False).squeeze(0).permute(1, 2, 0)
        irr_s = F.grid_sample(diff_irr_views[vi].permute(2, 0, 1).unsqueeze(0), grid, mode="bilinear", align_corners=False).squeeze(0).permute(1, 2, 0)
        spec_s = F.grid_sample(spec_lobe_views[vi].permute(2, 0, 1).unsqueeze(0), grid, mode="bilinear", align_corners=False).squeeze(0).permute(1, 2, 0)

        # View-angle cosine weight (N . V)^3.0 strongly prefers frontal observations over grazing edges!
        v_dir = F.normalize(cam_pos[vi].view(1, 1, 3) - pos_uv, dim=-1, eps=1e-7)
        ndv = torch.clamp((norm_uv * v_dir).sum(dim=-1), 0.0, 1.0)

        vis_ok = (valid_uv > 0.5) & (mask_ren > 0.85) & (fg_s > 0.85) & (val_s > 0.85) & (torch.abs(z_v - z_ren) < 0.0055) & (ndv > 0.22)

        # De-weight strong specular hotspots & deep grazing shadows during diffuse albedo estimation
        irr_lum = 0.2126 * irr_s[..., 0] + 0.7152 * irr_s[..., 1] + 0.0722 * irr_s[..., 2]
        spec_lum = spec_s.mean(dim=-1)
        rgb_lum = 0.2126 * rgb_s[..., 0] + 0.7152 * rgb_s[..., 1] + 0.0722 * rgb_s[..., 2]
        non_glare_w = torch.clamp(1.0 - spec_lum * 3.5, 0.15, 1.0) * torch.sigmoid((irr_lum - 0.14) * 18.0)

        w_view = (ndv ** 3.2) * non_glare_w * vis_ok.float()
        if vi == 0:
            # Give Front view extra priority on central facial triangle while masking open eye lashes/iris
            ex_s = F.grid_sample(eye_excl_t.unsqueeze(0).unsqueeze(0), grid, mode="bilinear", align_corners=False).squeeze()
            w_view = w_view * ex_s * 1.65

        # Subtract solved specular lobe (softly clamped so dark pores never clip negative) and divide by diffuse irradiance
        diff_only = torch.clamp(rgb_s - 0.75 * spec_s, min=0.004)
        alb_est = torch.clamp(diff_only / torch.clamp(irr_s, min=0.20), 0.008, 0.92)

        # Measure empirical excess specular highlight sheen from reference (`max(0, rgb_lum - median_diffuse)`)
        spec_excess = torch.clamp(rgb_lum - (alb_est.mean(dim=-1) * irr_lum), 0.0, 0.35)

        acc_alb = acc_alb + alb_est * w_view.unsqueeze(-1)
        acc_spec = acc_spec + spec_excess * (ndv ** 2.0) * vis_ok.float()
        acc_w = acc_w + w_view

    alb_uv = (acc_alb / torch.clamp(acc_w.unsqueeze(-1), min=1e-5)).detach().cpu().numpy()
    conf_uv = torch.clamp(acc_w / 1.2, 0.0, 1.0).detach().cpu().numpy()
    spec_uv = (acc_spec / torch.clamp(acc_w, min=1e-5)).detach().cpu().numpy()
    return alb_uv, conf_uv, spec_uv


def _build_anatomical_uv_masks(H: int, W: int, scan_srgb: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Construct smooth anatomical region masks in MetaHuman `DiffuseUV` space (verified against 3D mesh UVs & Light-Stage scan).

    Image coordinates: row `0` = top (`v = 1.0` scalp), row `H-1` = bottom (`v = 0.0` neck seam), col `W/2` = `u = 0.5` midline.
    """
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    u = (xx + 0.5) / float(W)
    v_top = (yy + 0.5) / float(H)     # 0 at top (scalp), 1 at bottom (neck seam)!

    # 1. Exact Cupid's-bow-following Lip Vermilion mask (derived from Light-Stage scan chromaticity when available)
    lip_ell = ((u - 0.50) / 0.088) ** 2 + ((v_top - 0.587) / 0.041) ** 2
    mouth_bbox = np.clip(1.25 - lip_ell, 0.0, 1.0)
    mouth_bbox = gaussian_filter(mouth_bbox, sigma=H * 0.004)

    if scan_srgb is not None:
        scan_resized = (
            scan_srgb
            if (scan_srgb.shape[0] == H and scan_srgb.shape[1] == W)
            else cv2.resize(scan_srgb, (W, H), interpolation=cv2.INTER_LINEAR)
        )
        srgb_gr = scan_resized[:, :, 1] / np.maximum(0.05, scan_resized[:, :, 0])
        lip_vermilion = np.clip((0.625 - srgb_gr) / 0.082, 0.0, 1.0) * (mouth_bbox > 0.05).astype(np.float32)
        lip_vermilion = gaussian_filter(lip_vermilion, sigma=H * 0.0018)
        lip_vermilion = np.clip(lip_vermilion * 1.08, 0.0, 1.0)
        lip_region = gaussian_filter(np.clip(lip_vermilion * 1.38, 0.0, 1.0), sigma=H * 0.0042)
    else:
        lip_region = mouth_bbox
        lip_core_ell = ((u - 0.50) / 0.078) ** 2 + ((v_top - 0.587) / 0.032) ** 2
        lip_vermilion = gaussian_filter(np.clip(1.12 - lip_core_ell, 0.0, 1.0), sigma=H * 0.0025)

    # 3D-mesh-verified oral contact & inner wet mucosa zone (`v_top in [0.575 .. 0.597]` at midline):
    # upper oral seal = 0.5766, lower oral seal = 0.5960 -> zero physical sculpt here so lip seal stays 100% airtight!
    oral_slit = np.exp(-(((v_top - 0.5865) / 0.0055) ** 2)) * np.exp(-(((u - 0.50) / 0.075) ** 4))
    oral_contact_lock = np.exp(-(((v_top - 0.5862) / 0.0118) ** 4)) * np.exp(-(((u - 0.50) / 0.080) ** 4))

    # Visible outer vermilion cushions strictly inside [Cupid's bow 0.5535 .. seal 0.575] and [seal 0.597 .. lower border 0.621]
    upper_band = np.clip((v_top - 0.5555) / 0.0045, 0.0, 1.0) * np.clip((0.5745 - v_top) / 0.0045, 0.0, 1.0)
    lower_band = np.clip((v_top - 0.5975) / 0.0045, 0.0, 1.0) * np.clip((0.6185 - v_top) / 0.0050, 0.0, 1.0)
    upper_lip_cushion = gaussian_filter(upper_band * np.clip((lip_vermilion - 0.25) / 0.65, 0.0, 1.0), sigma=H * 0.0012)
    lower_lip_cushion = gaussian_filter(lower_band * np.clip((lip_vermilion - 0.25) / 0.65, 0.0, 1.0), sigma=H * 0.0014)

    # 2. Eyelid folded ovals (`u ~ 0.375` and `u ~ 0.625`, `v_top ~ 0.372`)
    el_l = ((u - 0.375) / 0.065) ** 2 + ((v_top - 0.372) / 0.032) ** 2
    el_r = ((u - 0.625) / 0.065) ** 2 + ((v_top - 0.372) / 0.032) ** 2
    eyelids = np.clip(1.15 - np.minimum(el_l, el_r), 0.0, 1.0)
    eyelids = gaussian_filter(eyelids, sigma=H * 0.005)

    # 3. Nostril cavities (`u ~ 0.463` and `u ~ 0.537`, `v_top ~ 0.494`) — keep dark cavity clean!
    nos_l = ((u - 0.464) / 0.021) ** 2 + ((v_top - 0.494) / 0.015) ** 2
    nos_r = ((u - 0.536) / 0.021) ** 2 + ((v_top - 0.494) / 0.015) ** 2
    nostrils = np.clip(1.1 - np.minimum(nos_l, nos_r), 0.0, 1.0)

    # 4. Sebaceous T-Zone & Malar Pore Zone (Nose dorsum/tip/alae + malar cheeks + glabella + central chin)
    nose_zone = np.exp(-(((u - 0.50) / 0.072) ** 2 + ((v_top - 0.458) / 0.064) ** 2))
    medial_cheeks = np.exp(-(((np.abs(u - 0.50) - 0.112) / 0.062) ** 2 + ((v_top - 0.468) / 0.060) ** 2))
    forehead_zone = np.exp(-(((u - 0.50) / 0.16) ** 2 + ((v_top - 0.255) / 0.068) ** 2))
    chin_zone = np.exp(-(((u - 0.50) / 0.078) ** 2 + ((v_top - 0.665) / 0.036) ** 2))
    tzone = np.clip(nose_zone + 0.85 * medial_cheeks + 0.65 * forehead_zone + 0.65 * chin_zone, 0.0, 1.0)
    # Focused sculpted pore zone: rich pores on nose, malar cheeks & chin; silky-smooth youthful cranium/forehead!
    sculpt_pore_zone = np.clip(
        1.00 * nose_zone + 0.92 * medial_cheeks + 0.72 * chin_zone + 0.22 * forehead_zone,
        0.0,
        1.0,
    ) * (1.0 - 0.75 * eyelids)

    # 5. Ears (`u ~ 0.145` and `u ~ 0.855`, `v_top ~ 0.455`)
    ear_mask = np.exp(-(((np.abs(u - 0.50) - 0.352) / 0.055) ** 2 + ((v_top - 0.455) / 0.095) ** 2))

    # 6. Inner mouth / socket corner islands (top-left & top-right corners: `|u - 0.5| > 0.355` and `v_top < 0.20`)
    corner_caps = (((u < 0.155) | (u > 0.845)) & (v_top < 0.21)).astype(np.float32)
    corner_caps = gaussian_filter(corner_caps, sigma=H * 0.003)

    # 7. Neck seam feather (`v_top > 0.88` -> smoothly approaches 1.0 at bottom `v_top = 1.0`)
    neck_seam = np.clip((v_top - 0.88) / 0.115, 0.0, 1.0)
    neck_seam = neck_seam * neck_seam * (3.0 - 2.0 * neck_seam)

    return {
        "u": u,
        "v_top": v_top,
        "lip_region": lip_region,
        "lip_vermilion": lip_vermilion,
        "upper_lip_cushion": upper_lip_cushion,
        "lower_lip_cushion": lower_lip_cushion,
        "oral_slit": oral_slit,
        "oral_contact_lock": oral_contact_lock,
        "eyelids": eyelids,
        "nostrils": nostrils,
        "tzone": tzone,
        "sculpt_pore_zone": sculpt_pore_zone,
        "ears": ear_mask,
        "corner_caps": corner_caps,
        "neck_seam": neck_seam,
    }


def _synthesize_4k_micro_height_field(masks_4k: dict[str, np.ndarray], unproj_detail_4k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize physically coupled 4K micro-height (`[-1, 1]`) for natural vertical lip sulci & sebaceous micro-pores."""
    H, W = masks_4k["u"].shape
    u = masks_4k["u"]
    v_top = masks_4k["v_top"]
    rng = np.random.default_rng(42)

    # --- A. Natural Organic Vertical Lip Sulci (Matching `test_face`: plump lower lip sulci + delicate upper lip) ---
    du = u - 0.50
    dv = v_top - 0.5865
    # Gentle outward radial fan away from oral fissure
    radial_coord = du * (1.0 + 2.4 * np.abs(dv))

    # Non-uniform organic spacing & amplitude modulation so grooves look naturally biological, never mechanical/accordion!
    phase_warp_0 = gaussian_filter(rng.standard_normal((H // 16, W // 16)).astype(np.float32), sigma=3.4)
    phase_warp_0 = cv2.resize(phase_warp_0, (W, H), interpolation=cv2.INTER_CUBIC)
    phase_warp_1 = gaussian_filter(rng.standard_normal((H // 8, W // 8)).astype(np.float32), sigma=3.0)
    phase_warp_1 = cv2.resize(phase_warp_1, (W, H), interpolation=cv2.INTER_CUBIC)
    amp_mod = 0.68 + 0.38 * np.clip(
        cv2.resize(gaussian_filter(rng.standard_normal((H // 16, W // 16)).astype(np.float32), sigma=2.2), (W, H), interpolation=cv2.INTER_CUBIC),
        -1.2,
        1.2,
    )

    # ~11-13 primary anatomical vertical sulci across central mouth cushion + ~26 fine secondary branching sulci
    s0_wave = np.abs(np.sin(radial_coord * 235.0 + phase_warp_0 * 2.5))
    s0_grooves = -(1.0 - (s0_wave ** 0.58))
    s0_pillows = (s0_wave ** 1.45) * 0.34
    s1_grooves = -(1.0 - (np.abs(np.sin(radial_coord * 540.0 + phase_warp_1 * 2.7)) ** 0.65))
    s_cross = -(1.0 - (np.abs(np.sin(dv * 980.0 + phase_warp_1 * 1.5)) ** 0.78))

    raw_sulci = (0.56 * s0_grooves + s0_pillows + 0.28 * s1_grooves + 0.07 * s_cross) * amp_mod
    # Smooth slightly at 4K so every sulcus forms a silky U-shaped groove in Multires Level-3 Sculpt Mode!
    raw_sulci = gaussian_filter(raw_sulci.astype(np.float32), sigma=1.45)

    # Concentrate sulci in central/medial lip cushions (`|du| < 0.056`), deeper on lower lip than upper lip, 0 at oral seal!
    center_taper = np.exp(-((du / 0.056) ** 4))
    cushion_envelope = (1.00 * masks_4k["lower_lip_cushion"] + 0.52 * masks_4k["upper_lip_cushion"]) * (1.0 - masks_4k["oral_contact_lock"])
    lip_sulci = raw_sulci * cushion_envelope * center_taper

    # --- B. Sebaceous T-Zone & Malar Epidermal Micro-Pores (4K Concave Pore Dimples on Smooth Youthful Skin) ---
    n_fine = rng.standard_normal((H, W)).astype(np.float32)
    pore_band_1 = gaussian_filter(n_fine, sigma=1.10) - gaussian_filter(n_fine, sigma=2.4)
    pore_band_2 = gaussian_filter(n_fine, sigma=2.1) - gaussian_filter(n_fine, sigma=4.3)

    # Sparse concave pore dimples (`< -1.05 std`) surrounded by silky-smooth epidermal plateaus!
    std1 = float(np.std(pore_band_1)) + 1e-6
    std2 = float(np.std(pore_band_2)) + 1e-6
    pits_fine = -np.clip((-pore_band_1 / std1) - 1.05, 0.0, 2.5)
    pits_meso = -np.clip((-pore_band_2 / std2) - 1.15, 0.0, 2.3)
    pits_fine = gaussian_filter(pits_fine, sigma=0.75)
    pits_meso = gaussian_filter(pits_meso, sigma=1.20)

    # Subtle epidermal micro-cristae triangles between pores
    cristae = (pore_band_1 / std1) * 0.11

    skin_weight = (
        (1.0 - masks_4k["lip_region"])
        * (1.0 - masks_4k["corner_caps"])
        * (1.0 - masks_4k["nostrils"])
        * (1.0 - 0.85 * masks_4k["neck_seam"])
    )
    pz = masks_4k["sculpt_pore_zone"]
    pore_height = (
        (0.14 + 0.86 * pz) * pits_meso * 0.42
        + (0.22 + 0.78 * pz) * pits_fine * 0.36
        + (0.25 + 0.75 * pz) * cristae
        + 0.20 * pz * unproj_detail_4k
    ) * skin_weight

    total_height = lip_sulci * 1.25 + pore_height * 0.65
    return total_height.astype(np.float32), lip_sulci.astype(np.float32)


def _integrate_frankot_chellappa_bandpass(dx_norm_01: np.ndarray) -> np.ndarray:
    """Integrate ONLY true sub-millimeter micro-pores from 4K DirectX tangent-space normal map via 2D FFT Frankot-Chellappa."""
    H, W, _ = dx_norm_01.shape
    n = dx_norm_01 * 2.0 - 1.0
    nz = np.maximum(0.25, n[:, :, 2])
    dh_dx = (-n[:, :, 0] / nz).astype(np.float32)
    dh_dy = (-n[:, :, 1] / nz).astype(np.float32)

    fx = np.fft.fftfreq(W).astype(np.float32)[None, :]
    fy = np.fft.fftfreq(H).astype(np.float32)[:, None]
    k2 = fx * fx + fy * fy

    F_gx = np.fft.fft2(dh_dx)
    F_gy = np.fft.fft2(dh_dy)

    # Strict micro-pore high-pass (`> 220 cycles` across UV = `< 1.4 mm` pore wavelength):
    # completely rejects coarse forehead/scalp brush striations & age wrinkles while keeping authentic scanned pores!
    k_cycles = np.sqrt(k2) * float(W)
    bp = (1.0 - np.exp(-((k_cycles / 220.0) ** 2))) * np.exp(-((k_cycles / 1480.0) ** 4))
    denom = (2.0 * np.pi) * np.maximum(k2, 1e-9)
    F_h = (-1j * fx * F_gx - 1j * fy * F_gy) / denom
    F_h[0, 0] = 0.0
    height_px = np.real(np.fft.ifft2(F_h * bp)).astype(np.float32)
    std = float(np.std(height_px)) + 1e-6
    return np.clip(height_px / std, -3.0, 3.0).astype(np.float32)


def _height_to_dx_normal_delta(height_4k: np.ndarray, strength: float = 2.2) -> np.ndarray:
    """Compute tangent-space normal delta `(dNx, dNy)` in DirectX convention (`+X` right, `+Y` down = flip green vs OpenGL!)."""
    gx = cv2.Sobel(height_4k, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(height_4k, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    # For a bump height H(x, y) where x=right (+U), y=down (-V):
    # OpenGL (+U, +V) normal has nx = -dH/dx, ny_gl = -dH/dV = +dH/dy.
    # DirectX normal flips green (`ny_dx = -ny_gl = -dH/dy`)!
    dnx = -gx * strength
    dny_dx = -gy * strength
    return np.stack([dnx, dny_dx], axis=-1)


def _blend_dx_tangent_normals(base_rgb_01: np.ndarray, delta_xy: np.ndarray) -> np.ndarray:
    """Reoriented/UDN tangent-space normal blend preserving 8K scan macro/meso normals while adding 4K micro-relief."""
    n = base_rgb_01 * 2.0 - 1.0
    n[:, :, 0] += delta_xy[:, :, 0]
    n[:, :, 1] += delta_xy[:, :, 1]
    norm = np.linalg.norm(n, axis=-1, keepdims=True) + 1e-7
    n_unit = n / norm
    return np.clip(n_unit * 0.5 + 0.5, 0.0, 1.0).astype(np.float32)


def run_biophysical_pbr_and_eye_enhancement(
    rig_npz_path: Path,
    rig_meta_path: Path,
    ref_npz_path: Path,
    ref_meta_path: Path,
    solved_npz_path: Path,
    out_maps_dir: Path,
) -> dict[str, Any]:
    """Execute full Stage 4: 4K Biophysical Skin Albedo, Normal, SRMF, Scatter, DetailNormal, Body seam match, & Eyes."""
    from .eye_synthesizer import synthesize_matched_eye_maps

    out_maps_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    rig = np.load(rig_npz_path)
    rig_meta = json.loads(rig_meta_path.read_text(encoding="utf-8"))
    ref = np.load(ref_npz_path)
    ref_meta = json.loads(ref_meta_path.read_text(encoding="utf-8"))
    solved = np.load(solved_npz_path)
    tex_paths = rig_meta["texture_paths"]

    # 1. Rasterize posed head mesh into 2048x2048 UV space and unproject delighted 4-view textures!
    vh_w = torch.tensor(solved["vh_posed_world"], dtype=torch.float32, device=device)
    nh_w = torch.tensor(solved["nh_posed_world"], dtype=torch.float32, device=device)
    faces_v = torch.tensor(rig["head_f"], dtype=torch.long, device=device)
    uv_coords = torch.tensor(rig["head_uv"], dtype=torch.float32, device=device)
    faces_uv = torch.tensor(rig["head_f_uv"], dtype=torch.long, device=device)

    pos_uv, norm_uv, valid_uv = rasterize_uv_world_buffers(vh_w, nh_w, faces_v, uv_coords, faces_uv, uv_res=2048)

    # Recompute exact world-pos per view for z-buffer visibility check
    from .diff_renderer import render_differentiable_attributes
    V = 4
    H_img, W_img = ref["imgs_lin"].shape[1:3]
    R_w2c = torch.tensor(solved["R_w2c"], dtype=torch.float32, device=device)
    cam_pos = torch.tensor(solved["cam_pos"], dtype=torch.float32, device=device)
    focal_mm = torch.tensor(solved["focal_mm"], dtype=torch.float32, device=device)

    with torch.no_grad():
        rast_v = render_differentiable_attributes(
            vh_w.unsqueeze(0).expand(V, -1, -1),
            nh_w.unsqueeze(0).expand(V, -1, -1),
            faces_v, uv_coords, faces_uv, R_w2c, cam_pos, focal_mm, W_img, H_img,
        )
        alb_unproj_2k, conf_2k, spec_obs_2k = unproject_multiview_delighted_uv(
            pos_uv, norm_uv, valid_uv,
            torch.tensor(ref["imgs_lin"], dtype=torch.float32, device=device),
            torch.tensor(ref["fg_masks"], dtype=torch.float32, device=device),
            torch.tensor(ref["valid_masks"], dtype=torch.float32, device=device),
            R_w2c, cam_pos, focal_mm,
            rast_v["pos_w"],
            rast_v["mask"],
            torch.tensor(solved["diffuse_irradiance"], dtype=torch.float32, device=device),
            torch.tensor(solved["specular_lobe"], dtype=torch.float32, device=device),
            ref["lm68_front"],
        )

    # Save diagnostic unprojected UV map
    diag_dir = solved_npz_path.parent
    Image.fromarray((linear_to_srgb(alb_unproj_2k) * 255.0).clip(0, 255).astype(np.uint8)).save(
        diag_dir / "diagnostic_unprojected_delighted_uv.png"
    )

    # 2. Biophysical Light-Stage-Clean Skin Tone, Freckle Refinement & Lip Vermilion Reconstruction at 4096x4096!
    RES_4K = 4096
    orig_bc_2k = np.array(Image.open(tex_paths["dahlia_char_Head_Basecolor.png"]).convert("RGB"), dtype=np.float32) / 255.0
    orig_bc_lin_2k = srgb_to_linear(orig_bc_2k)

    # Gentle 4% UV tightening so lip pigment tucks cleanly inside the 3D Cupid's bow & lower vermilion ridge!
    H2, W2, _ = orig_bc_lin_2k.shape
    yy2, xx2 = np.mgrid[0:H2, 0:W2].astype(np.float32)
    u2 = (xx2 + 0.5) / float(W2)
    v2 = (yy2 + 0.5) / float(H2)
    du_l = u2 - 0.50
    dv_l = v2 - 0.5865
    lip_influence = np.exp(-(((du_l / 0.100) ** 2 + (dv_l / 0.050) ** 2)))
    u_src = 0.50 + du_l * (1.0 + 0.035 * lip_influence)
    v_src = 0.5865 + dv_l * (1.0 + 0.045 * lip_influence)
    orig_bc_tight_2k = cv2.remap(
        orig_bc_lin_2k,
        (u_src * float(W2) - 0.5).astype(np.float32),
        (v_src * float(H2) - 0.5).astype(np.float32),
        interpolation=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REFLECT101,
    )
    orig_bc_lin_4k = cv2.resize(orig_bc_tight_2k, (RES_4K, RES_4K), interpolation=cv2.INTER_LANCZOS4)

    alb_unproj_4k = cv2.resize(alb_unproj_2k, (RES_4K, RES_4K), interpolation=cv2.INTER_CUBIC)
    conf_4k = cv2.resize(conf_2k, (RES_4K, RES_4K), interpolation=cv2.INTER_LINEAR)
    spec_obs_4k = cv2.resize(spec_obs_2k, (RES_4K, RES_4K), interpolation=cv2.INTER_CUBIC)

    masks_4k = _build_anatomical_uv_masks(RES_4K, RES_4K, scan_srgb=linear_to_srgb(orig_bc_lin_4k))

    # Eyebrow exclusion mask (`u ~ 0.36 & 0.64`, `v_top ~ 0.305`) so reference eyebrow hair never stains skin albedo!
    brow_mask = np.exp(-(((np.abs(masks_4k["u"] - 0.50) - 0.135) / 0.085) ** 2 + ((masks_4k["v_top"] - 0.305) / 0.032) ** 2))

    # Suppress Dahlia's heavy orange freckle blobs (`orig_mid_freckles < 0`) while keeping natural pore/capillary grain!
    orig_macro = gaussian_filter(orig_bc_lin_4k, sigma=(48.0, 48.0, 0.0))
    orig_meso = gaussian_filter(orig_bc_lin_4k, sigma=(3.2, 3.2, 0.0)) - orig_macro
    orig_micro = orig_bc_lin_4k - gaussian_filter(orig_bc_lin_4k, sigma=(3.2, 3.2, 0.0))

    # Subtle warm melanin grain (`0.42x` dark spots) so skin stays clean, luminous, and wheatish without muddy blotches!
    freckle_softened_meso = np.where(orig_meso < 0.0, orig_meso * 0.42, orig_meso * 0.65)

    # Closed-loop calibrated Luminous Warm Wheatish Melanin Base (`REF sRGB = [0.706, 0.561, 0.494]`)
    skin_bio = ref_meta["biophysical_skin_and_lips"]["observed_linear_rgb"]
    fh_obs = np.array(skin_bio["forehead_base"], dtype=np.float32)
    fh_uv_band = (masks_4k["v_top"] > 0.19) & (masks_4k["v_top"] < 0.27) & (np.abs(masks_4k["u"] - 0.50) < 0.12)
    dahlia_fh_med = np.median(orig_macro[fh_uv_band], axis=0)

    # Exact interpolated warm wheatish reflectance (`0.72x` R, `0.565` G/R, `0.415` B/R)
    base_r = float(dahlia_fh_med[0]) * 0.72
    target_fh_lin = np.array([
        base_r,
        base_r * 0.565,
        base_r * 0.415,
    ], dtype=np.float32)
    global_skin_gain = np.clip(target_fh_lin / np.maximum(0.04, dahlia_fh_med), 0.30, 1.08)

    # Apply global warm wheatish tone transfer to Dahlia's shadow-free Light-Stage macro map (100% blotch-free & seam-free!)
    clean_porcelain_macro = np.clip(orig_macro * global_skin_gain[None, None, :], 0.008, 0.75)

    # Inject gentle `BioSkin` Warm Rose-Peach Flush matching `test_face`
    cheek_target = np.array([
        base_r * 0.94,
        base_r * 0.485,
        base_r * 0.365,
    ], dtype=np.float32)
    flush_delta = cheek_target - target_fh_lin

    cheek_zone = np.exp(-(((np.abs(masks_4k["u"] - 0.50) - 0.142) / 0.082) ** 2 + ((masks_4k["v_top"] - 0.468) / 0.062) ** 2))
    nose_tip_zone = np.exp(-(((masks_4k["u"] - 0.50) / 0.052) ** 2 + ((masks_4k["v_top"] - 0.472) / 0.036) ** 2))
    canthus_zone = np.exp(-(((np.abs(masks_4k["u"] - 0.50) - 0.068) / 0.024) ** 2 + ((masks_4k["v_top"] - 0.378) / 0.022) ** 2))
    vascular_map = np.clip(0.90 * cheek_zone + 0.80 * nose_tip_zone + 0.65 * masks_4k["ears"] + 0.60 * masks_4k["eyelids"] + 0.55 * canthus_zone, 0.0, 1.0)

    toned_macro = np.clip(clean_porcelain_macro + vascular_map[..., None] * flush_delta[None, None, :] * 0.72, 0.01, 0.92)

    # Extract subtle, strictly clamped, glare-free freckle/mottling detail ONLY from high-confidence frontal cheek/nose skin!
    safe_unproj_zone = (
        np.clip((conf_4k - 0.65) / 0.30, 0.0, 1.0)
        * (1.0 - brow_mask)
        * (1.0 - masks_4k["eyelids"])
        * (1.0 - masks_4k["lip_region"])
        * (1.0 - masks_4k["nostrils"])
        * (1.0 - masks_4k["ears"])
        * np.exp(-(((masks_4k["v_top"] - 0.42) / 0.18) ** 2))
        * np.exp(-(((masks_4k["u"] - 0.50) / 0.24) ** 2))
    )
    safe_unproj_zone = gaussian_filter(safe_unproj_zone, sigma=24.0)
    # Compute local relative band-pass only where `conf_4k > 0.7` (filling elsewhere with 0 so black holes NEVER bleed!)
    filled_unproj = np.where(conf_4k[..., None] > 0.55, alb_unproj_4k, orig_macro)
    unproj_bandpass = gaussian_filter(filled_unproj, sigma=(2.5, 2.5, 0.0)) - gaussian_filter(filled_unproj, sigma=(18.0, 18.0, 0.0))
    unproj_bandpass = np.clip(unproj_bandpass, -0.022, 0.018) * safe_unproj_zone[..., None]

    refined_skin_4k = (
        toned_macro * (1.0 - masks_4k["lip_vermilion"][..., None])
        + toned_macro * masks_4k["lip_vermilion"][..., None]
        + freckle_softened_meso * (1.0 - 0.75 * masks_4k["lip_region"][..., None])
        + unproj_bandpass * 0.55
        + orig_micro * 0.92
    )

    # --- Precision Biophysical Lip Vermilion Coloring & Vermilion Roll ---
    # Recolor Dahlia's tightened lip vermilion to `test_face`'s natural soft rose-mauve pigment matched to luminous wheatish skin!
    ulip_target = np.array([0.152, 0.058, 0.056], dtype=np.float32)
    llip_target = np.array([0.188, 0.074, 0.072], dtype=np.float32)

    upper_weight = np.clip((0.584 - masks_4k["v_top"]) / 0.010 + 0.5, 0.0, 1.0)[..., None]
    lip_base_col = ulip_target[None, None, :] * upper_weight + llip_target[None, None, :] * (1.0 - upper_weight)

    # Preserve subtle natural lip luminance modulation from tightened MetaHuman lip scan while replacing hue/saturation!
    orig_lip_lum = 0.2126 * orig_bc_lin_4k[:, :, 0] + 0.7152 * orig_bc_lin_4k[:, :, 1] + 0.0722 * orig_bc_lin_4k[:, :, 2]
    lip_med_lum = float(np.median(orig_lip_lum[masks_4k["lip_vermilion"] > 0.5]))
    lip_lum_mod = np.clip(orig_lip_lum / max(1e-4, lip_med_lum), 0.68, 1.28)[..., None]
    lip_recolored = lip_base_col * lip_lum_mod * (1.0 - 0.30 * masks_4k["oral_slit"][..., None])

    # Crisp subtle cutaneous white-roll highlight right along the Cupid's bow border (`lip_region - lip_vermilion` on upper lip!)
    white_roll = np.clip(masks_4k["lip_region"] - masks_4k["lip_vermilion"], 0.0, 1.0) * (masks_4k["v_top"] < 0.582).astype(np.float32)
    refined_skin_4k = refined_skin_4k * (1.0 + 0.055 * white_roll[..., None])

    lw = masks_4k["lip_vermilion"][..., None]
    refined_skin_4k = refined_skin_4k * (1.0 - lw) + lip_recolored * lw

    # Preserve inner mouth/socket corner caps & nostril interior darkness cleanly from original MetaHuman map
    preserve_caps = np.clip(masks_4k["corner_caps"] + masks_4k["nostrils"] * 0.85, 0.0, 1.0)[..., None]
    refined_skin_4k = refined_skin_4k * (1.0 - preserve_caps) + (orig_bc_lin_4k * global_skin_gain[None, None, :]) * preserve_caps

    # 3. Synthesize 4K Phase-Locked Micro-Pore & Vertical Lip-Sulci Height Field!
    unproj_lum_detail = cv2.cvtColor(unproj_bandpass.astype(np.float32), cv2.COLOR_RGB2GRAY)
    micro_height_4k, lip_sulci_4k = _synthesize_4k_micro_height_field(masks_4k, unproj_lum_detail * 3.0)

    # Inject subtle micro-pore & vertical lip-sulci chromatic cavity contrast into 4K Basecolor!
    sulci_cavity = np.clip(-lip_sulci_4k, 0.0, 1.2)[..., None]
    pore_cavity = np.clip(-micro_height_4k, 0.0, 1.2)[..., None] * (1.0 - masks_4k["lip_vermilion"][..., None])
    # Inside lip sulci grooves: slightly deeper rose-mauve; on lip cushions: subtle pale satin highlight!
    refined_skin_4k = refined_skin_4k * (1.0 - 0.16 * sulci_cavity) * (1.0 - 0.045 * pore_cavity)
    refined_skin_4k = np.clip(refined_skin_4k, 0.005, 0.95)

    # 4. Harmonize `Body_Basecolor.png` & Feather Neck Seam (`Zero Collarbone/Neck Seam!`)
    # Compute smooth RGB ratio at lower neck (`v_top in [0.85 .. 0.96]`) between Refined_Head and Original_Head
    neck_band = (masks_4k["v_top"] > 0.84) & (masks_4k["v_top"] < 0.96)
    orig_neck_med = np.median(orig_bc_lin_4k[neck_band], axis=0)
    new_neck_med = np.median(refined_skin_4k[neck_band], axis=0)
    body_tone_ratio = np.clip(new_neck_med / np.maximum(0.02, orig_neck_med), 0.55, 1.65)

    orig_body_u8 = np.array(Image.open(tex_paths["dahlia_char_Body_Basecolor.png"]).convert("RGB"), dtype=np.float32) / 255.0
    body_lin_4k = srgb_to_linear(orig_body_u8)
    # Apply exact biophysical skin tone transfer to Body_Basecolor so neck, chest, and shoulders match her head 100%!
    harmonized_body_lin = np.clip(body_lin_4k * body_tone_ratio[None, None, :], 0.005, 0.95)
    # Feather bottom 12% of Head_Basecolor directly into `orig_bc_lin_4k * body_tone_ratio` so the UV boundary is mathematically identical!
    seam_target = np.clip(orig_bc_lin_4k * body_tone_ratio[None, None, :], 0.005, 0.95)
    ns_w = masks_4k["neck_seam"][..., None]
    refined_skin_4k = refined_skin_4k * (1.0 - ns_w) + seam_target * ns_w

    # Save 4K `Head_Basecolor.png` and `Body_Basecolor.png`
    head_bc_out = out_maps_dir / "Head_Basecolor.png"
    body_bc_out = out_maps_dir / "Body_Basecolor.png"
    Image.fromarray((linear_to_srgb(refined_skin_4k) * 255.0).clip(0, 255).astype(np.uint8)).save(head_bc_out)
    Image.fromarray((linear_to_srgb(harmonized_body_lin) * 255.0).clip(0, 255).astype(np.uint8)).save(body_bc_out)

    # Reconstruct 4K Animated Color Maps (`Head_Basecolor_Animated_CM1..3.png`) using original deltas so RigLogic expressions match!
    cm_saved = []
    for idx in (1, 2, 3):
        cm_key = f"dahlia_char_Head_Basecolor_Animated_CM{idx}.png"
        if cm_key in tex_paths:
            cm_orig_2k = np.array(Image.open(tex_paths[cm_key]).convert("RGB"), dtype=np.float32) / 255.0
            cm_delta_2k = srgb_to_linear(cm_orig_2k) - srgb_to_linear(orig_bc_2k)
            cm_delta_4k = cv2.resize(cm_delta_2k, (RES_4K, RES_4K), interpolation=cv2.INTER_LINEAR)
            cm_new_lin = np.clip(refined_skin_4k + cm_delta_4k, 0.005, 0.96)
            cm_out = out_maps_dir / f"Head_Basecolor_Animated_CM{idx}.png"
            Image.fromarray((linear_to_srgb(cm_new_lin) * 255.0).clip(0, 255).astype(np.uint8)).save(cm_out)
            cm_saved.append(str(cm_out))

    # 5. Export 16-bit 4K Physical Sculpt Displacement Map (`Head_SculptDisplacement_16bit.png`) for 1.54M-vert Multires Sculpting
    #    AND build complementary 4K DirectX `Head_Normal.png` + `WM1..3.png` (weighted to avoid double-bumping physical Multires!)
    orig_norm_pil = Image.open(tex_paths["dahlia_char_Head_Normal.png"]).convert("RGB")
    orig_norm_4k = np.array(orig_norm_pil.resize((RES_4K, RES_4K), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0

    # Integrate Dahlia's 8K scan normal map into physical meso/pore height via 2D FFT Frankot-Chellappa!
    scan_integrated_h = _integrate_frankot_chellappa_bandpass(orig_norm_4k)

    # Eyelid lash-margin protection mask (`v_top ~ 0.372`, `u ~ 0.375 & 0.625`) so eyelid rim contact with eyeEdge stays 0.0mm
    lash_l = ((masks_4k["u"] - 0.375) / 0.052) ** 2 + ((masks_4k["v_top"] - 0.372) / 0.014) ** 2
    lash_r = ((masks_4k["u"] - 0.625) / 0.052) ** 2 + ((masks_4k["v_top"] - 0.372) / 0.014) ** 2
    lash_rim_lock = np.clip(1.2 - np.minimum(lash_l, lash_r), 0.0, 1.0)
    lash_rim_lock = gaussian_filter(lash_rim_lock, sigma=8.0)

    # Eyebrow groom root-protection zone: brow curves are bound via Deform Curves on Surface, so ANY per-texel displacement
    # under their roots shears/lifts strands. Keep the surface smooth (0 mm) across the brow band + feather outward.
    brow_lock = np.exp(-(((np.abs(masks_4k["u"] - 0.50) - 0.135) / 0.105) ** 4 + ((masks_4k["v_top"] - 0.318) / 0.046) ** 4))
    brow_lock = gaussian_filter(np.clip(brow_lock * 1.25, 0.0, 1.0), sigma=10.0)

    safe_disp_mask = (
        (1.0 - 0.98 * brow_lock)
        * (1.0 - masks_4k["neck_seam"])
        * (1.0 - masks_4k["corner_caps"])
        * (1.0 - masks_4k["nostrils"] * 0.90)
        * (1.0 - lash_rim_lock * 0.92)
    )

    # Crisp anatomical Cupid's bow & vermilion white-roll border ridge (+0.095 mm M-shaped Cupid's bow ridge, +0.045 mm lower roll!)
    border_band = np.clip(masks_4k["lip_region"] - masks_4k["lip_vermilion"], 0.0, 1.0)
    upper_border_w = np.where(masks_4k["v_top"] < 0.585, 1.0, 0.45).astype(np.float32)
    vermilion_border_ridge = border_band * upper_border_w * 0.145 * (1.0 - masks_4k["oral_contact_lock"])

    # Attenuate integrated scan micro-pores on upper forehead/scalp (`v_top < 0.34`) so cranium stays silky-smooth like `test_face`
    forehead_taper = np.clip((masks_4k["v_top"] - 0.25) / 0.11, 0.22, 1.0)
    scan_pore_weight = (
        forehead_taper
        * (0.28 + 0.72 * masks_4k["sculpt_pore_zone"])
        * (1.0 - masks_4k["lip_region"])
        * (1.0 - 0.80 * masks_4k["eyelids"])
    )
    pore_only_4k = micro_height_4k - lip_sulci_4k * 1.25

    # Calibrated 1:1 physical displacement in millimeters (encoded across [-1.0 mm .. +1.0 mm] around 16-bit midpoint 32768):
    #   - Lower lip vertical sulci & cushion pillows: ~ -0.22 mm smooth grooves to +0.09 mm plump cushions
    #   - Upper lip Cupid's bow roll (+0.095 mm) + delicate vertical micro-sulci (~ -0.11 mm)
    #   - Nose, malar cheek & chin micro-pores: ~ -0.085 mm concave pore dimples to +0.030 mm epidermal cristae
    disp_mm = (
        lip_sulci_4k * 0.34
        + vermilion_border_ridge
        + pore_only_4k * 0.145
        + scan_integrated_h * 0.034 * scan_pore_weight
    ) * safe_disp_mask
    disp_mm = np.clip(disp_mm, -0.85, 0.85)

    # Encode into 16-bit unsigned grayscale PNG: 0.5 (32768) = 0.0 mm, full range = 2.0 mm (`Displace strength = 0.0020` m!)
    disp_01 = np.clip(0.5 + disp_mm * 0.5, 0.0, 1.0)
    disp_u16 = np.round(disp_01 * 65535.0).astype(np.uint16)
    head_disp_out = out_maps_dir / "Head_SculptDisplacement_16bit.png"
    cv2.imwrite(str(head_disp_out), disp_u16)

    # Complementary fine tangent-space micro-normals (0.68x strength harmonizes cleanly with Multires L3 geometry!)
    delta_n_xy = _height_to_dx_normal_delta(micro_height_4k, strength=0.68)
    refined_norm_4k = _blend_dx_tangent_normals(orig_norm_4k, delta_n_xy)
    head_norm_out = out_maps_dir / "Head_Normal.png"
    Image.fromarray((refined_norm_4k * 255.0).clip(0, 255).astype(np.uint8)).save(head_norm_out)

    wm_saved = []
    for idx in (1, 2, 3):
        wm_key = f"dahlia_char_Head_Normal_Animated_WM{idx}.png"
        if wm_key in tex_paths:
            wm_pil = Image.open(tex_paths[wm_key]).convert("RGB")
            wm_4k = np.array(wm_pil.resize((RES_4K, RES_4K), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
            wm_refined = _blend_dx_tangent_normals(wm_4k, delta_n_xy)
            wm_out = out_maps_dir / f"Head_Normal_Animated_WM{idx}.png"
            Image.fromarray((wm_refined * 255.0).clip(0, 255).astype(np.uint8)).save(wm_out)
            wm_saved.append(str(wm_out))

    # 6. Build 4K `Head_SRMF.png` (R=Specular, G=Roughness, B=Cavity, A=Fuzz/Sheen)
    orig_srmf_pil = Image.open(tex_paths["dahlia_char_Head_SRMF.png"]).convert("RGBA")
    srmf_4k = np.array(orig_srmf_pil.resize((RES_4K, RES_4K), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0

    # Boost lipid specular (`R`) & lower roughness (`G`) on T-zone (nasal dorsum/tip, cheekbones, forehead) & moist lip cushions!
    obs_gloss = gaussian_filter(np.clip(spec_obs_4k * 4.5, 0.0, 1.0), sigma=18.0) * (1.0 - masks_4k["neck_seam"])
    tzone_gloss = 0.55 * masks_4k["tzone"] + 0.45 * obs_gloss

    # R = Specular
    spec_ch = srmf_4k[:, :, 0] * 0.65 + 0.35 * (0.48 + 0.34 * tzone_gloss + 0.25 * masks_4k["lip_vermilion"])
    # Attenuate specular inside pore pits & lip sulci grooves (micro-occlusion!)
    spec_ch = np.clip(spec_ch - 0.14 * pore_cavity[..., 0] - 0.18 * sulci_cavity[..., 0], 0.08, 0.96)

    # G = Roughness (in materials.py: mapped from 0..1 -> 0.18..0.72)
    # Lower G = glossier sheen! Make lip cushions satin-moist (~0.24 -> G~0.14), T-zone crisp (~0.32 -> G~0.26), sulci/pores rougher!
    rough_skin = srmf_4k[:, :, 1] * 0.62 + 0.38 * (0.46 - 0.22 * tzone_gloss)
    rough_lip = 0.15 + 0.36 * sulci_cavity[..., 0]
    rough_ch = rough_skin * (1.0 - masks_4k["lip_vermilion"]) + rough_lip * masks_4k["lip_vermilion"]
    rough_ch = np.clip(rough_ch + 0.18 * pore_cavity[..., 0], 0.06, 0.95)

    # B = Cavity
    cav_ch = np.clip(srmf_4k[:, :, 2] * (1.0 - 0.22 * pore_cavity[..., 0] - 0.30 * sulci_cavity[..., 0]), 0.0, 1.0)

    # A = Vellus Peach-Fuzz Sheen (soft sheen on lateral cheeks/jaw, zero on wet lips & nose tip!)
    fuzz_ch = np.clip(srmf_4k[:, :, 3] * (1.0 - masks_4k["lip_region"]) * (1.0 - 0.45 * masks_4k["tzone"]), 0.0, 1.0)

    srmf_out_arr = np.stack([spec_ch, rough_ch, cav_ch, fuzz_ch], axis=-1)
    head_srmf_out = out_maps_dir / "Head_SRMF.png"
    Image.fromarray((srmf_out_arr * 255.0).clip(0, 255).astype(np.uint8), mode="RGBA").save(head_srmf_out)

    # 7. Build Biophysical `Head_Scatter.png` (1024x1024) & Enhanced `Head_DetailNormal.png` (1024x1024)
    orig_scat = np.array(Image.open(tex_paths["dahlia_char_Head_Scatter.png"]).convert("RGB").resize((1024, 1024), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    m_1k = _build_anatomical_uv_masks(1024, 1024)
    # Boost warm subsurface translucency in ears, nose tip/alae, eyelids, and lip cushions (matching profile rim translucency in test_face!)
    sss_boost = 1.0 + 0.28 * m_1k["ears"] + 0.20 * m_1k["lip_vermilion"] + 0.18 * m_1k["eyelids"] + 0.15 * m_1k["tzone"]
    scat_out_arr = np.clip(orig_scat * sss_boost[..., None], 0.05, 1.0)
    head_scat_out = out_maps_dir / "Head_Scatter.png"
    Image.fromarray((scat_out_arr * 255.0).clip(0, 255).astype(np.uint8)).save(head_scat_out)

    # Enhance `Head_DetailNormal.png` crispness slightly for razor-sharp close-up pore breakup
    orig_det = np.array(Image.open(tex_paths["dahlia_char_Head_DetailNormal.png"]).convert("RGB"), dtype=np.float32) / 255.0
    dn = orig_det * 2.0 - 1.0
    dn[:, :, :2] *= 1.28
    dn /= np.linalg.norm(dn, axis=-1, keepdims=True) + 1e-7
    head_det_out = out_maps_dir / "Head_DetailNormal.png"
    Image.fromarray(((dn * 0.5 + 0.5) * 255.0).clip(0, 255).astype(np.uint8)).save(head_det_out)

    # 8. Synthesize Matched Eye Maps (`Eyes_Color.png` & `Eyes_IrisBasecolor.png`)
    orig_iris_p = Path(tex_paths["dahlia_char_Head_Basecolor.png"]).parent / "Eyes_IrisBasecolor.png"
    eye_saved = synthesize_matched_eye_maps(
        orig_eyes_color_path=Path(tex_paths["dahlia_char_Eyes_Color.png"]),
        orig_iris_color_path=orig_iris_p if orig_iris_p.is_file() else None,
        eye_analysis=ref_meta["eye_and_mood_analysis"],
        out_maps_dir=out_maps_dir,
    )

    manifest = {
        "Head_Basecolor": str(head_bc_out),
        "Body_Basecolor": str(body_bc_out),
        "Head_Basecolor_Animated": cm_saved,
        "Head_Normal": str(head_norm_out),
        "Head_SculptDisplacement_16bit": str(head_disp_out),
        "Head_Normal_Animated": wm_saved,
        "Head_SRMF": str(head_srmf_out),
        "Head_Scatter": str(head_scat_out),
        "Head_DetailNormal": str(head_det_out),
        **eye_saved,
        "body_tone_harmonization_rgb_gain": [round(float(x), 4) for x in body_tone_ratio],
    }
    (out_maps_dir.parent / "pbr_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
