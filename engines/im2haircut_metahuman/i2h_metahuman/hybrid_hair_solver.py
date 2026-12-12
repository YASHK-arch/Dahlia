"""Baseline-Inheriting Multi-View Hybrid Im2Haircut CUDA Solver + Reference-Inherited Hair Frizz Engine.

Upgrades Stage 4B from single-view to true 4-view (`front`, `back`, `left`, `right`) differentiable
reconstruction with automatic reference + MetaHuman baseline hair frizz inheritance:
  1. Preserves all unselected MetaHuman curves verbatim (exact lengths, UVs, attributes).
  2. Extracts the exact scalp root patch & gather collar of the removed component(s).
  3. Analyzes 1 to 4 calibrated views (`front`, `back`, `left`, `right`) — isolating each view's
     delta hair silhouette, CUDA Gabor orientation flow, and reference frizz metrics.
  4. Triangulates 3D ponytail placement across front/back (X, Z) and left/right profiles (Y, Z),
     then jointly optimizes the differentiable multi-layer neural/spectral strand field across
     ALL views simultaneously on CUDA with posed 3D Head/Ear/Neck/Shoulder SDF collision avoidance.
  5. Synthesizes multi-scale 3D hair frizz, organic micro-kinks, sub-clump fiber breakup, rim-lit
     flyaways, and crown-tie transition wisps calibrated directly to the reference images & original
     MetaHuman groom's frizz level.
  6. Maps all strands back into undeformed MetaHuman REST space with scalp-snapped roots so
     Blender's `Deform Curves on Surface`, XPBD `Hair Dynamics`, original MetaHuman materials,
     and Character DNA rigs are 100% inherited without breakage.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import binary_fill_holes, distance_transform_edt, gaussian_filter
from scipy.spatial import cKDTree
import torch
import torch.nn as nn
import torch.nn.functional as F

from .gabor_orientation import GaborFilter, disambiguate_directed_flow
from .hair_solver import _resample_curves_np, decode_fourier_spectral_strands
from .hairstyle_researcher import (
    measure_true_metahuman_groom_stats,
    research_hairstyle_profile,
)
from .image_analyzer import _detect_face_landmarks_robust, solve_camera_from_landmarks
from .multiview_reference import (
    CANONICAL_VIEWS,
    estimate_image_hair_frizz,
    load_multiview_spec,
    save_multiview_reference_sheet,
)


def parse_hair_edit_prompt(prompt: str, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Parse a natural-language hair modification prompt into structured solver & frizz parameters."""
    text = (prompt or "").strip().lower()
    cfg: dict[str, Any] = {
        "raw_prompt": prompt,
        "style_type": "ponytail",
        "height_bias": 0.25,
        "side_sweep_x": 0.0,
        "auto_detect_side": True,
        "length_scale": 1.0,
        "fullness_scale": 1.0,
        "volume_scale": 1.0,
        "wave_amp": 0.0185,
        "wave_freq": 1.95,
        "wispiness": 0.34,
        "arch_lift": 0.018,
        "droop_z": 0.0,
        "shift_xyz": [0.0, 0.0, 0.0],
        "wrap_tie_collar": True,
        # Hairstyle Research, Calibrated Frizz & MetaHuman Render-Budget settings
        "auto_research_hairstyle": True,
        "optimize_for_render_budget": True,
        "inherit_reference_frizz": True,
        "frizz_level": 0.30,         # Calibrated nominal 1.0x MetaHuman + researched hairstyle frizz [0.0 .. 1.0]
        "flyaway_ratio": 0.045,      # Crisp individual rim-lit flyaways (4.5% halo around arch & outer tail!)
        "frizz_frequency": 3.6,      # Smooth organic low-mid frequency waves (no zig-zag cotton-candy!)
        "strand_count": 12800,       # Matches original MetaHuman top_bun density for fast Cycles rendering!
        "pts_per_strand": 18,        # Smooth 18 control points/curve for clean S-waves & round arch (~1.08M total pts!)
        "opt_iters": 200,
    }

    if any(w in text for w in ("ponytail", "pony tail", "pony", "tail")):
        cfg["style_type"] = "ponytail"
    elif any(w in text for w in ("bun", "updo", "chignon", "knot")):
        cfg["style_type"] = "bun"
    elif any(w in text for w in ("bang", "fringe", "wisps", "tendril")):
        cfg["style_type"] = "fringe"
    elif any(w in text for w in ("bob", "long", "loose", "down", "wave", "curl")):
        cfg["style_type"] = "cascade"

    if any(w in text for w in ("high ", "top ", "elevated", "crown")):
        cfg["height_bias"] = 0.55
    elif any(w in text for w in ("low ", "nape", "bottom")):
        cfg["height_bias"] = -0.55

    if any(w in text for w in ("viewer left", "viewer-left", "character right", "right shoulder")):
        cfg["side_sweep_x"] = -0.075
        cfg["auto_detect_side"] = False
    elif any(w in text for w in ("viewer right", "viewer-right", "character left", "left shoulder")):
        cfg["side_sweep_x"] = 0.075
        cfg["auto_detect_side"] = False
    elif "center" in text or "centered" in text or "middle" in text:
        cfg["side_sweep_x"] = 0.0
        cfg["auto_detect_side"] = False

    if any(w in text for w in ("long", "longer", "flowing")):
        cfg["length_scale"] = 1.14
    elif any(w in text for w in ("short", "shorter", "compact")):
        cfg["length_scale"] = 0.80

    if any(w in text for w in ("full", "voluminous", "thick", "fluffy", "dense")):
        cfg["fullness_scale"] = 1.16
        cfg["volume_scale"] = 1.14
    elif any(w in text for w in ("sleek", "thin", "slim", "tight")):
        cfg["fullness_scale"] = 0.84
        cfg["volume_scale"] = 0.86

    if any(w in text for w in ("messy", "tousled", "wild", "boho")):
        cfg["frizz_level"] = 0.45
        cfg["flyaway_ratio"] = 0.06
        cfg["wispiness"] = 0.34
    elif any(w in text for w in ("ultra smooth", "slick", "sleek", "wet")):
        cfg["frizz_level"] = 0.18
        cfg["flyaway_ratio"] = 0.02

    if "no tie" in text or "without tie" in text:
        cfg["wrap_tie_collar"] = False

    m_len = re.search(r"length\s*[=:]?\s*([0-9]+(?:\.[0-9]+)?)", text)
    if m_len:
        cfg["length_scale"] = float(np.clip(float(m_len.group(1)), 0.4, 2.0))
    m_vol = re.search(r"(?:volume|scale)\s*[=:]?\s*([0-9]+(?:\.[0-9]+)?)", text)
    if m_vol:
        cfg["volume_scale"] = float(np.clip(float(m_vol.group(1)), 0.4, 2.0))
    m_frz = re.search(r"frizz\s*[=:]?\s*([0-9]+(?:\.[0-9]+)?)", text)
    if m_frz:
        cfg["frizz_level"] = float(np.clip(float(m_frz.group(1)), 0.0, 1.5))

    if overrides:
        for k, v in overrides.items():
            if v is not None:
                cfg[k] = v

    return cfg


def _compute_blender_f_px(
    focal_mm: float,
    sensor_w_mm: float,
    sensor_h_mm: float,
    sensor_fit: str,
    img_w: int,
    img_h: int,
) -> float:
    """Exact Blender perspective camera focal length in pixels matching HORIZONTAL/VERTICAL/AUTO sensor_fit."""
    fit = str(sensor_fit).upper()
    if fit == "HORIZONTAL":
        return float(img_w) * (focal_mm / sensor_w_mm)
    if fit == "VERTICAL":
        return float(img_h) * (focal_mm / sensor_h_mm)
    return float(max(img_w, img_h)) * (focal_mm / sensor_w_mm)


def _project_points_aspect(
    pts: np.ndarray,
    R_w2c: np.ndarray,
    cam_pos: np.ndarray,
    focal_mm: float,
    sensor_w_mm: float,
    img_w: int,
    img_h: int,
    sensor_h_mm: float = 24.0,
    sensor_fit: str = "HORIZONTAL",
    shift_x: float = 0.0,
    shift_y: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Project 3D world points onto an arbitrary-aspect image matching Blender's exact perspective camera."""
    rel = pts - cam_pos[None, :]
    pc = rel @ R_w2c.T
    f_px = _compute_blender_f_px(focal_mm, sensor_w_mm, sensor_h_mm, sensor_fit, img_w, img_h)
    max_dim = float(max(img_w, img_h))
    z = np.maximum(0.05, pc[:, 2])
    u = f_px * (pc[:, 0] / z) + 0.5 * img_w - shift_x * max_dim
    v = f_px * (pc[:, 1] / z) + 0.5 * img_h + shift_y * max_dim
    return np.stack([u, v], axis=-1).astype(np.float32), pc[:, 2].astype(np.float32)


def _render_soft_strands_rect(
    strands_w: torch.Tensor,
    R_w2c: torch.Tensor,
    cam_pos: torch.Tensor,
    f_px_w: float,
    res_w: int,
    res_h: int,
    sigma_px: float = 1.25,
    shift_x: float = 0.0,
    shift_y: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiable CUDA soft ribbon splatting on rectangular `(res_h, res_w)` camera grid."""
    N_s, P, _ = strands_w.shape
    rel = strands_w.reshape(-1, 3) - cam_pos[None, :]
    pc = (rel @ R_w2c.T).reshape(N_s, P, 3)

    max_dim = float(max(res_w, res_h))
    z = pc[:, :, 2].clamp(min=0.08)
    ux = f_px_w * (pc[:, :, 0] / z) + 0.5 * res_w - shift_x * max_dim
    vy = f_px_w * (pc[:, :, 1] / z) + 0.5 * res_h + shift_y * max_dim

    mx = 0.5 * (ux[:, 1:] + ux[:, :-1]).reshape(-1)
    my = 0.5 * (vy[:, 1:] + vy[:, :-1]).reshape(-1)
    mz = 0.5 * (z[:, 1:] + z[:, :-1]).reshape(-1)
    dx = (ux[:, 1:] - ux[:, :-1]).reshape(-1)
    dy = (vy[:, 1:] - vy[:, :-1]).reshape(-1)
    seg_len = torch.sqrt(dx * dx + dy * dy + 1e-6)
    tx = dx / seg_len
    ty = dy / seg_len

    gx0 = torch.floor(mx).long()
    gy0 = torch.floor(my).long()
    fx = mx - gx0.float()
    fy = my - gy0.float()

    n_pix = res_h * res_w
    acc_w = torch.zeros(n_pix, device=strands_w.device, dtype=torch.float32)
    acc_tx = torch.zeros(n_pix, device=strands_w.device, dtype=torch.float32)
    acc_ty = torch.zeros(n_pix, device=strands_w.device, dtype=torch.float32)
    acc_d = torch.zeros(n_pix, device=strands_w.device, dtype=torch.float32)

    inv_2s2 = 1.0 / (2.0 * sigma_px * sigma_px)
    z_min, z_max = mz.min().detach(), mz.max().detach()
    d_norm = 1.0 - torch.clamp((mz - z_min) / (z_max - z_min + 1e-4), 0.0, 1.0)
    seg_vis = torch.clamp(seg_len * 0.45, 0.15, 1.8) * (0.35 + 0.65 * d_norm)

    for ox in (-1, 0, 1):
        for oy in (-1, 0, 1):
            px_i = gx0 + ox
            py_i = gy0 + oy
            in_b = (px_i >= 0) & (px_i < res_w) & (py_i >= 0) & (py_i < res_h)
            idx = torch.clamp(py_i, 0, res_h - 1) * res_w + torch.clamp(px_i, 0, res_w - 1)
            dist2 = (float(ox) - fx) ** 2 + (float(oy) - fy) ** 2
            kw = torch.exp(-dist2 * inv_2s2) * seg_vis * in_b.float()
            acc_w.index_add_(0, idx, kw)
            acc_tx.index_add_(0, idx, kw * tx)
            acc_ty.index_add_(0, idx, kw * ty)
            acc_d.index_add_(0, idx, kw * d_norm)

    acc_w = acc_w.view(res_h, res_w)
    mask = 1.0 - torch.exp(-0.55 * acc_w)
    denom = torch.clamp(acc_w, min=1e-5)
    t_map = torch.stack([acc_tx.view(res_h, res_w) / denom, acc_ty.view(res_h, res_w) / denom], dim=0)
    t_norm = torch.sqrt((t_map * t_map).sum(dim=0, keepdim=True) + 1e-6)
    t_unit = t_map / t_norm
    d_map = acc_d.view(res_h, res_w) / denom
    return mask, t_unit, d_map


class PosedMetaHumanCollisionSDF:
    """Fast GPU 3D Head + Ear + Neck + Shoulder collision SDF in POSED world space."""

    def __init__(self, mh_data: dict[str, np.ndarray], device: torch.device) -> None:
        self.device = device
        head_v = mh_data.get("head_posed_v", mh_data["head_v"]).astype(np.float32)
        body_v = mh_data.get("body_posed_v", mh_data.get("body_upper_v", np.zeros((0, 3), np.float32))).astype(np.float32)

        h_step = max(1, len(head_v) // 3200)
        h_sub = head_v[::h_step]
        if len(body_v) > 50:
            z_lo = float(head_v[:, 2].min()) - 0.30
            b_keep = body_v[body_v[:, 2] >= z_lo]
            b_sub = b_keep[:: max(1, len(b_keep) // 1800)] if len(b_keep) > 0 else np.zeros((0, 3), dtype=np.float32)
        else:
            b_sub = np.zeros((0, 3), dtype=np.float32)

        all_v = np.concatenate([h_sub, b_sub], axis=0) if len(b_sub) > 0 else h_sub
        self.surf_pts = torch.tensor(all_v, dtype=torch.float32, device=device)

        head_ctr = np.array(
            [
                float(np.median(head_v[:, 0])),
                float(np.median(head_v[:, 1])) + 0.015,
                float(head_v[:, 2].max()) - 0.095,
            ],
            dtype=np.float32,
        )
        self.head_ctr = torch.tensor(head_ctr, dtype=torch.float32, device=device)

        ear_l = mh_data.get("ear_l_posed", mh_data["ear_l"]).astype(np.float32)
        ear_r = mh_data.get("ear_r_posed", mh_data["ear_r"]).astype(np.float32)
        crown = mh_data.get("crown_top_posed", mh_data["crown_top"]).astype(np.float32)
        occ = mh_data.get("occipital_posed", mh_data["occipital"]).astype(np.float32)
        rx = max(0.072, 0.5 * float(np.linalg.norm(ear_l[:2] - ear_r[:2])) * 0.98)
        rz = max(0.092, float(crown[2] - head_ctr[2]) * 0.98)
        ry = max(0.092, float(np.linalg.norm(occ - head_ctr)) * 0.96)
        self.ellip_radii = torch.tensor([rx, ry, rz], dtype=torch.float32, device=device)

        neck_c = np.array([head_ctr[0], head_ctr[1] + 0.012, float(head_v[:, 2].min()) + 0.05], dtype=np.float32)
        self.neck_ctr = torch.tensor(neck_c, dtype=torch.float32, device=device)

    def penetration_loss(self, pts: torch.Tensor, min_clearance_m: float = 0.006) -> torch.Tensor:
        rel_e = (pts - self.head_ctr[None, :]) / (self.ellip_radii[None, :] + min_clearance_m)
        e_norm = torch.sqrt((rel_e * rel_e).sum(dim=-1) + 1e-8)
        l_ellip = (F.relu(1.0 - e_norm) ** 2).mean()

        in_neck_z = (pts[:, 2] < self.head_ctr[2] - 0.06) & (pts[:, 2] > self.neck_ctr[2] - 0.08)
        r_neck = torch.sqrt(
            (pts[:, 0] - self.neck_ctr[0]) ** 2 + (pts[:, 1] - self.neck_ctr[1]) ** 2 + 1e-8
        )
        l_neck = ((F.relu(0.058 + min_clearance_m - r_neck) ** 2) * in_neck_z.float()).mean()

        n_q = pts.shape[0]
        q_pts = pts[torch.linspace(0, n_q - 1, 4096, device=pts.device).long()] if n_q > 4096 else pts
        d_min, _ = torch.cdist(q_pts, self.surf_pts).min(dim=-1)
        l_surf = (F.relu(min_clearance_m - d_min) ** 2).mean()
        return l_ellip + 0.8 * l_neck + 2.5 * l_surf

    def project_out_np(self, pts_np: np.ndarray, min_clearance_m: float = 0.006) -> np.ndarray:
        surf_np = self.surf_pts.detach().cpu().numpy()
        hc = self.head_ctr.detach().cpu().numpy()
        kd = cKDTree(surf_np)
        out = pts_np.copy()
        flat = out.reshape(-1, 3)
        dists, nn = kd.query(flat, k=1)
        hit = dists < min_clearance_m
        if np.any(hit):
            surf_hit = surf_np[nn[hit]]
            axis_ref = np.stack(
                [
                    np.full(hit.sum(), hc[0], dtype=np.float32),
                    np.full(hit.sum(), hc[1] + 0.01, dtype=np.float32),
                    np.minimum(surf_hit[:, 2], hc[2]),
                ],
                axis=-1,
            )
            push_dir = surf_hit - axis_ref
            push_dir /= np.linalg.norm(push_dir, axis=-1, keepdims=True) + 1e-6
            flat[hit] = surf_hit + push_dir * min_clearance_m
        return flat.reshape(pts_np.shape)


def _synthesize_default_view_camera(
    view_name: str,
    mh_data: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Build a canonical posed camera (`back`, `left`, `right`, `front`) around the posed head if no JSON camera is supplied."""
    head_p = mh_data.get("head_posed_v", mh_data["head_v"]).astype(np.float32)
    crown_p = mh_data.get("crown_top_posed", mh_data["crown_top"]).astype(np.float32)
    eye_mid_p = 0.5 * (
        mh_data.get("eye_l_posed", mh_data["eye_l"]).astype(np.float32)
        + mh_data.get("eye_r_posed", mh_data["eye_r"]).astype(np.float32)
    )
    target = np.array(
        [float(eye_mid_p[0]), float(np.median(head_p[:, 1])) + 0.015, float(crown_p[2]) - 0.105],
        dtype=np.float32,
    )
    dirs = {
        "front": np.array([0.0, -1.0, 0.05], dtype=np.float32),
        "back": np.array([0.0, 1.0, 0.05], dtype=np.float32),
        "left": np.array([1.0, 0.0, 0.05], dtype=np.float32),
        "right": np.array([-1.0, 0.0, 0.05], dtype=np.float32),
    }
    d = dirs.get(view_name, dirs["front"])
    d /= np.linalg.norm(d) + 1e-8
    cpos = target + d * 0.85
    fwd = target - cpos
    fwd /= np.linalg.norm(fwd) + 1e-8
    up0 = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    right = np.cross(fwd, up0)
    right /= np.linalg.norm(right) + 1e-8
    up = np.cross(right, fwd)
    up /= np.linalg.norm(up) + 1e-8
    R_w2c = np.stack([right, -up, fwd], axis=0).astype(np.float32)
    return {
        "R_w2c": R_w2c,
        "cam_pos": cpos,
        "focal_mm": 56.0,
        "sensor_w_mm": 36.0,
        "sensor_h_mm": 24.0,
        "sensor_fit": "HORIZONTAL",
        "shift_x": 0.0,
        "shift_y": 0.0,
        "weight": 1.0 if view_name == "front" else 0.85,
    }


def analyze_delta_reference_image(
    image_path: Path,
    mh_data: dict[str, np.ndarray],
    kept_posed_pts: np.ndarray,
    device: torch.device,
    use_scene_camera: bool = True,
    view_name: str = "front",
    cam_override: dict[str, Any] | None = None,
    gabor_model: GaborFilter | None = None,
) -> dict[str, Any]:
    """Analyze a single reference view (`front` | `back` | `left` | `right`) relative to kept MetaHuman strands."""
    rgb_full = np.array(Image.open(image_path).convert("RGB"), dtype=np.uint8)
    H0, W0, _ = rgb_full.shape
    scale = 512.0 / float(max(H0, W0))
    W = max(128, int(round(W0 * scale)))
    H = max(128, int(round(H0 * scale)))
    rgb = cv2.resize(rgb_full, (W, H), interpolation=cv2.INTER_AREA)

    if cam_override is not None and "R_w2c" in cam_override and "cam_pos" in cam_override:
        R_w2c = np.asarray(cam_override["R_w2c"], dtype=np.float32)
        cam_pos = np.asarray(cam_override["cam_pos"], dtype=np.float32)
        focal_mm = float(cam_override.get("focal_mm", 56.0))
        sensor_w_mm = float(cam_override.get("sensor_w_mm", 36.0))
        sensor_h_mm = float(cam_override.get("sensor_h_mm", 24.0))
        sensor_fit = str(cam_override.get("sensor_fit", "HORIZONTAL"))
        shift_x = float(cam_override.get("shift_x", 0.0))
        shift_y = float(cam_override.get("shift_y", 0.0))
        view_weight = float(cam_override.get("weight", 1.0 if view_name == "front" else 0.85))
        cam_info = {"source": f"multiview_camera_{view_name}", "focal_mm": focal_mm, "sensor_fit": sensor_fit, "img_w": W, "img_h": H}
    elif (
        view_name == "front"
        and use_scene_camera
        and "scene_cam_R_w2c" in mh_data
        and "scene_cam_pos" in mh_data
    ):
        R_w2c = mh_data["scene_cam_R_w2c"].astype(np.float32)
        cam_pos = mh_data["scene_cam_pos"].astype(np.float32)
        focal_mm = float(mh_data["scene_cam_focal_mm"])
        sensor_w_mm = float(mh_data.get("scene_cam_sensor_w_mm", 36.0))
        sensor_h_mm = float(mh_data.get("scene_cam_sensor_h_mm", 24.0))
        sensor_fit = str(mh_data.get("scene_cam_sensor_fit", "HORIZONTAL"))
        shift_x = float(mh_data.get("scene_cam_shift_x", 0.0))
        shift_y = float(mh_data.get("scene_cam_shift_y", 0.0))
        view_weight = 1.0
        cam_info = {"source": "blender_scene_camera", "focal_mm": focal_mm, "sensor_fit": sensor_fit, "img_w": W, "img_h": H}
    elif view_name != "front":
        syn = _synthesize_default_view_camera(view_name, mh_data)
        R_w2c, cam_pos = syn["R_w2c"], syn["cam_pos"]
        focal_mm, sensor_w_mm, sensor_h_mm = syn["focal_mm"], syn["sensor_w_mm"], syn["sensor_h_mm"]
        sensor_fit, shift_x, shift_y, view_weight = syn["sensor_fit"], syn["shift_x"], syn["shift_y"], syn["weight"]
        cam_info = {"source": f"canonical_{view_name}", "focal_mm": focal_mm, "sensor_fit": sensor_fit, "img_w": W, "img_h": H}
    else:
        lm68 = _detect_face_landmarks_robust(rgb)
        if lm68 is None:
            raise RuntimeError(f"Could not detect face landmarks on reference image: {image_path}")
        R_w2c, cam_pos, focal_mm, cam_info = solve_camera_from_landmarks(lm68, W, H, mh_data)
        sensor_w_mm, sensor_h_mm, sensor_fit, shift_x, shift_y, view_weight = 36.0, 24.0, "HORIZONTAL", 0.0, 0.0, 1.0
        cam_info["source"] = "landmark_pnp"
        cam_info["img_w"] = W
        cam_info["img_h"] = H

    head_v = mh_data.get("head_posed_v", mh_data["head_v"]).astype(np.float32)
    body_v = mh_data.get("body_posed_v", mh_data.get("body_upper_v", np.zeros((0, 3), np.float32))).astype(np.float32)
    eye_l = mh_data.get("eye_l_posed", mh_data["eye_l"]).astype(np.float32)
    eye_r = mh_data.get("eye_r_posed", mh_data["eye_r"]).astype(np.float32)
    crown_p = mh_data.get("crown_top_posed", mh_data["crown_top"]).astype(np.float32)

    def _proj(pts_3d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return _project_points_aspect(
            pts_3d, R_w2c, cam_pos, focal_mm, sensor_w_mm, W, H,
            sensor_h_mm=sensor_h_mm, sensor_fit=sensor_fit, shift_x=shift_x, shift_y=shift_y,
        )

    def _raster_pts(pts_3d: np.ndarray, dilate_px: int = 7) -> np.ndarray:
        m = np.zeros((H, W), dtype=np.uint8)
        if len(pts_3d) == 0:
            return m
        uv, zc = _proj(pts_3d)
        ui = np.round(uv[:, 0]).astype(np.int32)
        vi = np.round(uv[:, 1]).astype(np.int32)
        ok = (zc > 0.05) & (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
        m[vi[ok], ui[ok]] = 255
        if dilate_px > 1:
            k = dilate_px | 1
            m = cv2.dilate(m, np.ones((k, k), np.uint8), iterations=1)
        return m

    head_mask_u8 = binary_fill_holes(_raster_pts(head_v[::3], dilate_px=7) > 0).astype(np.uint8) * 255
    body_mask_u8 = binary_fill_holes(_raster_pts(body_v[::5], dilate_px=9) > 0).astype(np.uint8) * 255 if len(body_v) > 50 else np.zeros((H, W), dtype=np.uint8)
    kept_sub = kept_posed_pts[:: max(1, len(kept_posed_pts) // 90000)] if len(kept_posed_pts) > 0 else np.zeros((0, 3), np.float32)
    kept_mask_u8 = _raster_pts(kept_sub, dilate_px=3)
    kept_mask_f = np.clip(gaussian_filter(kept_mask_u8.astype(np.float32) / 255.0, sigma=1.0), 0.0, 1.0)

    corners = np.concatenate(
        [
            rgb[:16, :16].reshape(-1, 3),
            rgb[:16, -16:].reshape(-1, 3),
            rgb[H // 3 : H // 3 + 16, :16].reshape(-1, 3),
            rgb[H // 3 : H // 3 + 16, -16:].reshape(-1, 3),
        ],
        axis=0,
    ).astype(np.float32)
    bg_rgb = np.median(corners, axis=0)
    bg_is_dark = float(bg_rgb.mean()) < 30.0

    rgb_f = rgb.astype(np.float32)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    bg_dist = np.linalg.norm(rgb_f - bg_rgb[None, None, :], axis=-1)

    kept_core = (kept_mask_u8 > 128) & (bg_dist > 14.0)
    if int(kept_core.sum()) > 100:
        hair_lab_samples = lab[kept_core]
        hair_lab_med = np.median(hair_lab_samples, axis=0)
        hair_rgb_med = np.median(rgb_f[kept_core], axis=0)
        hair_l_p90 = float(np.percentile(hair_lab_samples[:, 0], 92))
    else:
        hair_lab_med = np.array([45.0, 138.0, 144.0], dtype=np.float32)
        hair_rgb_med = np.array([58.0, 34.0, 22.0], dtype=np.float32)
        hair_l_p90 = 95.0

    eye_uv, _ = _proj(0.5 * (eye_l + eye_r)[None, :])
    crown_uv, _ = _proj(crown_p[None, :])
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

    # Sample skin strictly outside hair (on back view, neck skin below nape works too!)
    skin_region = (head_mask_u8 > 0) & (kept_mask_u8 == 0) & (yy > float(eye_uv[0, 1]) - 6.0) & (bg_dist > 18.0)
    if int(skin_region.sum()) > 60:
        skin_lab_med = np.median(lab[skin_region], axis=0)
        skin_dist = np.linalg.norm(lab - skin_lab_med[None, None, :], axis=-1)
    else:
        skin_lab_med = np.array([155.0, 142.0, 142.0], dtype=np.float32)
        skin_dist = np.full((H, W), 80.0, dtype=np.float32)

    head_r_px = max(32.0, float(eye_uv[0, 1] - crown_uv[0, 1]) * 1.45)
    roi_hair = (
        (yy >= max(0.0, float(crown_uv[0, 1]) - head_r_px * 1.25))
        & (yy <= min(float(H), float(eye_uv[0, 1]) + head_r_px * 2.15))
        & (np.abs(xx - float(eye_uv[0, 0])) <= head_r_px * 2.45)
    )

    hair_lab_dist = np.linalg.norm(lab - hair_lab_med[None, None, :], axis=-1)
    r_ch, g_ch, b_ch = rgb_f[:, :, 0], rgb_f[:, :, 1], rgb_f[:, :, 2]
    is_bright_neutral = (lab[:, :, 0] > 125.0) & (np.abs(r_ch - b_ch) < 26.0)
    is_skin_like = (skin_dist < 34.0) | ((lab[:, :, 0] > max(108.0, hair_l_p90 + 22.0)) & (lab[:, :, 1] > 134.0))
    is_hair_tone = (hair_lab_dist < 56.0) & (lab[:, :, 0] <= max(122.0, hair_l_p90 + 30.0)) & (r_ch >= b_ch + 1.0)

    if bg_is_dark:
        fg_non_bg = bg_dist > 12.0
        not_shirt_or_arm = ~((body_mask_u8 > 0) & ((lab[:, :, 0] > 95.0) | is_skin_like))
        cand_hair = roi_hair & fg_non_bg & not_shirt_or_arm & (~is_bright_neutral) & (~is_skin_like) & is_hair_tone
    else:
        cand_hair = roi_hair & (bg_dist > 16.0) & (~is_skin_like) & (~is_bright_neutral) & is_hair_tone

    hair_u8 = (cand_hair.astype(np.uint8) * 255)
    cranial_seed = (kept_mask_u8 > 0) & (yy < float(eye_uv[0, 1]) + head_r_px * 0.55)
    touch_zone = cv2.dilate(cranial_seed.astype(np.uint8) * 255, np.ones((31, 31), np.uint8))
    n_lbl, lbls = cv2.connectedComponents(hair_u8)
    cleaned = np.zeros_like(hair_u8)
    for li in range(1, n_lbl):
        comp = lbls == li
        if int(comp.sum()) >= 40 and np.any(comp & (touch_zone > 0)):
            cleaned[comp] = 255

    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    cleaned = binary_fill_holes(cleaned > 0).astype(np.uint8) * 255
    hair_mask = np.clip(gaussian_filter(cleaned.astype(np.float32) / 255.0, sigma=1.0), 0.0, 1.0)

    # On back view, the ponytail drapes OVER the back of the scalp! So do NOT erase overlapping ponytail pixels on back view —
    # instead keep BOTH full `hair_mask` AND `delta_mask` (with gentler kept-mask subtraction on back view)!
    kept_eroded = cv2.erode(kept_mask_u8, np.ones((3, 3), np.uint8)).astype(np.float32) / 255.0
    sub_w = 0.55 if view_name == "back" else 0.90
    delta_mask = np.clip(hair_mask - sub_w * kept_eroded, 0.0, 1.0)
    delta_mask[is_skin_like] = 0.0
    if view_name == "front":
        delta_mask[body_mask_u8 > 0] *= 0.25
    elif view_name == "left":
        # Keep strictly posterior-to-crown ponytail region on left profile (excludes anterior neck tendril noise)
        delta_mask[xx < float(crown_uv[0, 0]) - head_r_px * 0.20] = 0.0
    elif view_name == "right":
        # Keep strictly posterior-to-crown ponytail region on right profile
        delta_mask[xx > float(crown_uv[0, 0]) + head_r_px * 0.20] = 0.0

    dm_u8 = (delta_mask > 0.35).astype(np.uint8) * 255
    n_dl, dl_lbls = cv2.connectedComponents(dm_u8)
    dm_clean = np.zeros_like(dm_u8)
    if n_dl > 1:
        areas = []
        for i in range(1, n_dl):
            cm = dl_lbls == i
            a = int(cm.sum())
            cy_i = float(np.where(cm)[0].mean()) if a > 0 else float(H)
            if a >= 40 and cy_i < float(eye_uv[0, 1]) + head_r_px * 1.45:
                areas.append((a, i))
        if areas:
            max_area = max(a for a, _ in areas)
            for a, i in areas:
                if a >= max(45, int(max_area * 0.14)):
                    dm_clean[dl_lbls == i] = 255
    delta_mask = np.clip(gaussian_filter(dm_clean.astype(np.float32) / 255.0, sigma=1.1), 0.0, 1.0)

    delta_bin = delta_mask > 0.40
    if int(delta_bin.sum()) > 50:
        dy_px, dx_px = np.where(delta_bin)
        delta_cx, delta_cy = float(dx_px.mean()), float(dy_px.mean())
        rel_u = (delta_cx - float(crown_uv[0, 0])) / max(head_r_px, 1.0)
        delta_bbox_px = [int(dx_px.min()), int(dy_px.min()), int(dx_px.max()), int(dy_px.max())]
    else:
        delta_cx, delta_cy = float(crown_uv[0, 0]), float(crown_uv[0, 1])
        rel_u = 0.0
        delta_bbox_px = [0, 0, W, H]

    gabor = gabor_model or GaborFilter().to(device).eval()
    img_t = torch.tensor(rgb.astype(np.float32) / 255.0, device=device).permute(2, 0, 1).unsqueeze(0)
    orient_rad_t, conf_t, _ = gabor(img_t)
    orient_rad = orient_rad_t[0, 0].detach().cpu().numpy()
    conf_map = conf_t[0, 0].detach().cpu().numpy()

    flow_xy, strand_map_rgb = disambiguate_directed_flow(
        orient_rad,
        conf_map,
        hair_mask,
        crown_seed_xy=(float(crown_uv[0, 0]), float(crown_uv[0, 1])),
        ponytail_apex_xy=(float(crown_uv[0, 0]), float(crown_uv[0, 1]) - 8.0),
    )

    # Measure reference-image hair frizz directly on this view!
    frizz_metrics = estimate_image_hair_frizz(rgb, hair_mask, orient_rad, conf_map)

    dist_edge = distance_transform_edt(hair_mask > 0.45).astype(np.float32)
    dist_edge /= max(1.0, float(dist_edge.max()))
    lum = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    depth_norm = np.clip(0.65 * dist_edge + 0.35 * gaussian_filter(lum, sigma=5.0), 0.0, 1.0) * hair_mask

    return {
        "view_name": view_name,
        "view_weight": float(view_weight),
        "rgb": rgb,
        "img_w": W,
        "img_h": H,
        "R_w2c": R_w2c,
        "cam_pos": cam_pos,
        "focal_mm": np.float32(focal_mm),
        "sensor_w_mm": np.float32(sensor_w_mm),
        "sensor_h_mm": np.float32(sensor_h_mm),
        "sensor_fit": sensor_fit,
        "shift_x": np.float32(shift_x),
        "shift_y": np.float32(shift_y),
        "cam_info": cam_info,
        "hair_mask": hair_mask.astype(np.float32),
        "kept_mask": kept_mask_f.astype(np.float32),
        "delta_mask": delta_mask.astype(np.float32),
        "head_mask": (head_mask_u8.astype(np.float32) / 255.0),
        "flow_xy": flow_xy.astype(np.float32),
        "conf_map": conf_map.astype(np.float32),
        "strand_map_rgb": strand_map_rgb,
        "depth_map": depth_norm.astype(np.float32),
        "delta_rel_u": float(rel_u),
        "delta_center_px": [delta_cx, delta_cy],
        "delta_bbox_px": delta_bbox_px,
        "crown_uv": crown_uv[0].tolist(),
        "eye_uv": eye_uv[0].tolist(),
        "hair_rgb_med": (hair_rgb_med / 255.0).tolist(),
        "frizz_metrics": frizz_metrics,
    }


def _triangulate_3d_init_from_multiview(
    view_analyses: dict[str, dict[str, Any]],
    root_ctr_posed: np.ndarray,
    cfg: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, float]:
    """Triangulate initial 3D ponytail apex & Bezier cascade from Front + Back (X, Z) and Left + Right profiles (Y, Z)!"""
    len_s = float(cfg.get("length_scale", 1.0))
    height_b = float(cfg.get("height_bias", 0.25))

    # 1. Estimate lateral sweep `side_x` combining FRONT (`-X` = viewer-left) and BACK (`-X` = viewer-right!)
    x_votes: list[float] = []
    if "front" in view_analyses:
        rel_f = float(view_analyses["front"]["delta_rel_u"])
        if abs(rel_f) > 0.06:
            x_votes.append(float(np.clip(rel_f * 0.14, -0.14, 0.14)))
    if "back" in view_analyses:
        # In BACK view (looking -Y), viewer-right (+u) is character-RIGHT (-X)!
        rel_b = float(view_analyses["back"]["delta_rel_u"])
        if abs(rel_b) > 0.05:
            x_votes.append(float(np.clip(-rel_b * 0.14, -0.14, 0.14)))
        else:
            x_votes.append(0.0)

    if cfg.get("auto_detect_side", True) and x_votes:
        side_x = float(np.mean(x_votes))
    else:
        side_x = float(cfg.get("side_sweep_x", -0.05))

    # 2. Estimate posterior depth (`+Y`) and drop (`-Z`) from LEFT / RIGHT profile silhouettes!
    post_y_votes: list[float] = []
    drop_z_votes: list[float] = []
    for pname in ("left", "right"):
        if pname not in view_analyses:
            continue
        va = view_analyses[pname]
        dm = va["delta_mask"] > 0.40
        if int(dm.sum()) < 40:
            continue
        ys, xs = np.where(dm)
        # Convert pixel delta extent relative to crown_uv into meters using camera focal length & depth to root_ctr_posed!
        f_px = _compute_blender_f_px(
            float(va["focal_mm"]),
            float(va["sensor_w_mm"]),
            float(va.get("sensor_h_mm", 24.0)),
            str(va.get("sensor_fit", "HORIZONTAL")),
            int(va["img_w"]),
            int(va["img_h"]),
        )
        z_cam = float(np.linalg.norm(root_ctr_posed - va["cam_pos"]))
        m_per_px = z_cam / max(f_px, 1.0)
        crown_u, crown_v = float(va["crown_uv"][0]), float(va["crown_uv"][1])
        # On LEFT profile (cam at +X looking -X), posterior (+Y) is viewer-RIGHT (+u).
        # On RIGHT profile (cam at -X looking +X), posterior (+Y) is viewer-LEFT (-u)!
        if pname == "left":
            post_px = float(np.percentile(xs, 82) - crown_u)
        else:
            post_px = float(crown_u - np.percentile(xs, 18))
        drop_px = float(np.percentile(ys, 94) - crown_v)
        post_y_votes.append(float(np.clip(post_px * m_per_px, 0.080, 0.175)))
        drop_z_votes.append(float(np.clip(drop_px * m_per_px, 0.20, 0.36)))

    post_y = float(np.mean(post_y_votes)) if post_y_votes else 0.118
    drop_z = (float(np.mean(drop_z_votes)) if drop_z_votes else 0.270) * len_s

    # Ponytail gather apex centered cleanly on upper-posterior crown (tight pinched tie base!)
    init_apex_posed = root_ctr_posed.copy()
    init_apex_posed[0] += side_x * 0.10
    init_apex_posed[1] += 0.030
    init_apex_posed[2] += 0.007 + 0.004 * height_b

    # Smooth plump semicircular fountain arch shooting gently UP & cleanly BACK (+Y) over the tie,
    # rounding smoothly behind the occiput so BOTH left & right profiles show the full arch & hanging waves,
    # then dropping cleanly with gravity into staggered shoulder-kissing V-tips!
    init_ctrl = np.array(
        [
            [side_x * 0.24, max(0.072, post_y * 0.68), 0.028],
            [side_x * 0.66, max(0.125, post_y * 1.18), 0.002],
            [side_x * 0.94, max(0.120, post_y * 1.12), -min(drop_z * 0.52, 0.125)],
            [side_x * 1.00, max(0.095, post_y * 0.96), -min(drop_z, 0.232)],
        ],
        dtype=np.float32,
    )
    return init_apex_posed, init_ctrl, side_x


class HybridPonytailFieldModel(nn.Module):
    """Differentiable Multi-Layer Neural & Spectral Ponytail Field anchored to MetaHuman crown roots."""

    def __init__(
        self,
        roots_guide: torch.Tensor,
        uv_local: torch.Tensor,
        init_apex_w: np.ndarray,
        init_ctrl_offsets: np.ndarray,
        cfg: dict[str, Any],
    ) -> None:
        super().__init__()
        self.register_buffer("roots_guide", roots_guide)
        self.register_buffer("uv_local", uv_local)

        self.apex_w = nn.Parameter(torch.tensor(init_apex_w, dtype=torch.float32))
        self.ctrl_offsets = nn.Parameter(torch.tensor(init_ctrl_offsets, dtype=torch.float32))
        self.collar_radius = nn.Parameter(torch.tensor(0.0112, dtype=torch.float32))
        self.spread_x = nn.Parameter(torch.tensor(0.046 * float(cfg.get("fullness_scale", 1.0)), dtype=torch.float32))
        self.spread_y = nn.Parameter(torch.tensor(0.042 * float(cfg.get("fullness_scale", 1.0)), dtype=torch.float32))
        self.wave_amp = nn.Parameter(torch.tensor(float(cfg.get("wave_amp", 0.017)), dtype=torch.float32))
        self.wave_freq = nn.Parameter(torch.tensor(float(cfg.get("wave_freq", 1.80)), dtype=torch.float32))
        self.arch_lift = nn.Parameter(torch.tensor(float(cfg.get("arch_lift", 0.026)), dtype=torch.float32))

        n_g = roots_guide.shape[0]
        self.spectral_coeff = nn.Parameter(torch.zeros((n_g, 6, 3), dtype=torch.float32))
        self.len_logit = nn.Parameter(torch.zeros((n_g,), dtype=torch.float32))

        rng = np.random.default_rng(2026)
        n_clumps = 42
        c_uv = rng.uniform([-0.92, -0.92], [0.92, 0.92], size=(n_clumps, 2)).astype(np.float32)
        uv_np = uv_local.detach().cpu().numpy()
        cid = np.argmin(np.linalg.norm(uv_np[:, None, :] - c_uv[None, :, :], axis=-1), axis=-1)

        r_rad = np.linalg.norm(uv_np, axis=-1)
        clump_len = (
            rng.uniform(-0.24, 0.12, size=(n_clumps,))[cid]
            - 0.14 * np.clip(r_rad - 0.50, 0.0, 0.6)
            + rng.normal(0.0, 0.04, size=(n_g,))
        ).astype(np.float32)
        clump_phase = rng.uniform(0.0, 2.0 * math.pi, size=(n_clumps,))[cid].astype(np.float32)
        clump_ctr_off = rng.normal(0.0, 1.0, size=(n_clumps, 2))[cid].astype(np.float32)
        strand_jit_off = rng.normal(0.0, 0.35, size=(n_g, 2)).astype(np.float32)
        clump_off = (clump_ctr_off * 0.72 + strand_jit_off * 0.32).astype(np.float32)
        clump_tip_flare = rng.normal(0.0, 1.0, size=(n_clumps, 3))[cid].astype(np.float32)
        clump_tip_flare[:, 2] = -np.abs(clump_tip_flare[:, 2]) * 0.45

        self.register_buffer("clump_len", torch.tensor(clump_len, dtype=torch.float32))
        self.register_buffer("clump_phase", torch.tensor(clump_phase, dtype=torch.float32))
        self.register_buffer("clump_off", torch.tensor(clump_off, dtype=torch.float32))
        self.register_buffer("clump_ctr_off", torch.tensor(clump_ctr_off, dtype=torch.float32))
        self.register_buffer("strand_jit_off", torch.tensor(strand_jit_off, dtype=torch.float32))
        self.register_buffer("clump_tip_flare", torch.tensor(clump_tip_flare, dtype=torch.float32))
        self.wispiness = float(cfg.get("wispiness", 0.30))

    def evaluate_strands(
        self,
        roots: torch.Tensor,
        uv: torch.Tensor,
        clump_len: torch.Tensor,
        clump_phase: torch.Tensor,
        clump_off: torch.Tensor,
        clump_tip_flare: torch.Tensor,
        spectral_c: torch.Tensor,
        len_logit: torch.Tensor,
        n_gather_pts: int = 8,
        n_tail_pts: int = 35,
        clump_ctr_off: torch.Tensor | None = None,
        strand_jit_off: torch.Tensor | None = None,
    ) -> torch.Tensor:
        device = roots.device
        N = roots.shape[0]

        t_exit = F.normalize(self.ctrl_offsets[0], dim=0, eps=1e-6)
        ref_up = torch.tensor([0.0, 0.0, 1.0], device=device, dtype=torch.float32)
        if abs(float(torch.dot(t_exit, ref_up).item())) > 0.92:
            ref_up = torch.tensor([0.0, 1.0, 0.0], device=device, dtype=torch.float32)
        side_x = F.normalize(torch.cross(ref_up, t_exit, dim=0), dim=0, eps=1e-6)
        side_y = F.normalize(torch.cross(t_exit, side_x, dim=0), dim=0, eps=1e-6)

        s_g = torch.linspace(0.0, 1.0, n_gather_pts, device=device, dtype=torch.float32).view(1, -1, 1)
        # Tightly pinched hair-tie waist (1.8-2.4 cm diameter) so the wrapped band is clearly defined!
        r_col = self.collar_radius.clamp(0.0082, 0.0124)
        throat_pt = (
            self.apex_w.view(1, 3)
            + side_x.view(1, 3) * (uv[:, 0:1] * r_col)
            + side_y.view(1, 3) * (uv[:, 1:2] * r_col * 0.90)
        )
        up_vec = torch.tensor([0.0, 0.0, 1.0], device=device, dtype=torch.float32).view(1, 1, 3)
        gather_pts = (
            (1.0 - s_g) * roots.unsqueeze(1)
            + s_g * throat_pt.unsqueeze(1)
            + up_vec * (torch.sin(math.pi * s_g) * 0.0034)
        )
        tie_start = gather_pts[:, -1:, :]

        s_t = torch.linspace(0.0, 1.0, n_tail_pts, device=device, dtype=torch.float32)
        len_scale = (0.98 + clump_len + 0.09 * torch.tanh(len_logit)).clamp(0.50, 1.16)
        u = (s_t.view(1, -1, 1) * len_scale.view(N, 1, 1)).clamp(0.0, 1.16)
        om = 1.0 - u

        p0 = torch.zeros(3, device=device)
        # Smooth, round semicircular arch lift (equal boost to p1 & p2 so top NEVER forms a sharp triangle peak!)
        lift = self.arch_lift.clamp(0.008, 0.024)
        p1 = self.ctrl_offsets[0] + torch.stack([torch.zeros_like(lift), torch.zeros_like(lift), lift * 0.72])
        p2 = self.ctrl_offsets[1] + torch.stack([torch.zeros_like(lift), torch.zeros_like(lift), lift * 0.92])
        p3 = self.ctrl_offsets[2]
        p4 = self.ctrl_offsets[3]

        spine = (
            (om ** 4) * p0.view(1, 1, 3)
            + 4.0 * (om ** 3) * u * p1.view(1, 1, 3)
            + 6.0 * (om ** 2) * (u ** 2) * p2.view(1, 1, 3)
            + 4.0 * om * (u ** 3) * p3.view(1, 1, 3)
            + (u ** 4) * p4.view(1, 1, 3)
        )

        ds = torch.cat([spine[:, 1:2, :] - spine[:, 0:1, :], spine[:, 1:, :] - spine[:, :-1, :]], dim=1)
        t_loc = F.normalize(ds, dim=-1, eps=1e-6)
        world_fwd = torch.tensor([0.0, 1.0, 0.0], device=device, dtype=torch.float32).view(1, 1, 3)
        loc_x = F.normalize(torch.cross(t_loc, world_fwd.expand_as(t_loc), dim=-1), dim=-1, eps=1e-6)
        loc_y = F.normalize(torch.cross(loc_x, t_loc, dim=-1), dim=-1, eps=1e-6)

        # Stay snugly cinched right inside the hair-tie band (s_v < 0.032), then bloom immediately into a plump
        # round semicircular fountain arch (zero thin stem!) and taper into crisp feathered pointed V-tips!
        s_v = s_t.view(1, -1, 1)
        s_post = torch.clamp((s_v - 0.032) / 0.968, 0.0, 1.0)
        flare_env = torch.pow(s_post.clamp(min=1e-4), 0.56) * (1.0 - 0.72 * torch.pow(s_post, 1.68))
        arch_fan = torch.sin(math.pi * torch.clamp((s_v - 0.032) / 0.42, 0.0, 1.0)) * 0.0132

        sx = self.spread_x.clamp(0.024, 0.068)
        sy = self.spread_y.clamp(0.024, 0.064)

        if clump_ctr_off is not None and strand_jit_off is not None:
            # Unified plump silky arch -> sharply sculpted tapered pointed V-tips at the lower ends!
            clump_pull = 0.18 + 0.82 * torch.pow(s_post.clamp(min=1e-4), 0.70)
            tip_pinch = 1.0 - 0.88 * torch.pow(s_post, 1.25)
            u_mix = (
                (0.44 * (1.0 - 0.45 * clump_pull)) * uv[:, 0:1].unsqueeze(1) * tip_pinch
                + (0.60 * clump_pull) * clump_ctr_off[:, 0:1].unsqueeze(1)
                + 0.26 * strand_jit_off[:, 0:1].unsqueeze(1) * tip_pinch
            )
            v_mix = (
                (0.44 * (1.0 - 0.45 * clump_pull)) * uv[:, 1:2].unsqueeze(1) * tip_pinch
                + (0.60 * clump_pull) * clump_ctr_off[:, 1:2].unsqueeze(1)
                + 0.26 * strand_jit_off[:, 1:2].unsqueeze(1) * tip_pinch
            )
        else:
            u_mix = (0.48 * uv[:, 0:1] + 0.52 * clump_off[:, 0:1]).unsqueeze(1)
            v_mix = (0.48 * uv[:, 1:2] + 0.52 * clump_off[:, 1:2]).unsqueeze(1)

        spread_vec = (loc_x * (u_mix * sx) + loc_y * (v_mix * sy)) * flare_env + (
            loc_x * uv[:, 0:1].unsqueeze(1) + loc_y * uv[:, 1:2].unsqueeze(1)
        ) * arch_fan

        # Preserve lush, unmistakable flowing S-waves across BOTH front/back (loc_x) and left/right profiles (loc_y)!
        theta = s_post.squeeze(-1) * (2.0 * math.pi * self.wave_freq.clamp(1.70, 2.35)) + clump_phase.view(-1, 1) * 0.78
        wave_env = torch.pow(s_post.clamp(min=1e-4), 0.95)
        w_amp = self.wave_amp.clamp(0.0155, 0.0240)
        wave_vec = (
            loc_x * torch.sin(theta).unsqueeze(-1)
            + loc_y * (0.76 * torch.cos(theta)).unsqueeze(-1)
        ) * w_amp * wave_env

        tip_env = torch.pow(torch.clamp((s_post - 0.44) / 0.56, 0.0, 1.0), 1.45) * (0.018 * self.wispiness / 0.32)
        tip_flare = clump_tip_flare.unsqueeze(1) * tip_env

        tail_pts = tie_start + spine + spread_vec + wave_vec + tip_flare
        full = torch.cat([gather_pts[:, :-1, :], tail_pts], dim=1)

        P_tot = full.shape[1]
        spec_off = decode_fourier_spectral_strands(torch.tanh(spectral_c) * 0.010, P_tot)
        s_all = torch.linspace(0.0, 1.0, P_tot, device=device, dtype=torch.float32)
        tie_f = float(n_gather_pts - 1) / float(P_tot - 1)
        tail_mask = torch.clamp((s_all - (tie_f + 0.05)) / 0.15, 0.0, 1.0)
        return full + spec_off * tail_mask.view(1, P_tot, 1)

    def forward(self, n_gather_pts: int = 8, n_tail_pts: int = 35) -> torch.Tensor:
        return self.evaluate_strands(
            self.roots_guide,
            self.uv_local,
            self.clump_len,
            self.clump_phase,
            self.clump_off,
            self.clump_tip_flare,
            self.spectral_coeff,
            self.len_logit,
            n_gather_pts=n_gather_pts,
            n_tail_pts=n_tail_pts,
            clump_ctr_off=self.clump_ctr_off,
            strand_jit_off=self.strand_jit_off,
        )


def apply_multiscale_hair_frizz(
    strands_posed: np.ndarray,
    uv_local: np.ndarray,
    micro_frizz_mm: float,
    sub_clump_spread_mm: float,
    flyaway_ratio: float,
    flyaway_amp_mm: float,
    frizz_frequency: float,
    tie_point_idx: int = 7,
    seed: int = 2028,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply MetaHuman-calibrated sub-millimeter micro-frizz and crisp individual sweeping flyaways.

    Designed specifically to preserve glossy readable hierarchical locks (zero cotton-candy blur!)
    and keep Cycles ray-curve rendering crisp and fast.
    """
    out = strands_posed.copy().astype(np.float32)
    N, P, _ = out.shape
    if (micro_frizz_mm <= 1e-4 and flyaway_ratio <= 1e-4) or N == 0:
        return out, {"applied": False, "micro_frizz_mm": 0.0, "flyaway_count": 0}

    rng = np.random.default_rng(seed)
    s = np.linspace(0.0, 1.0, P, dtype=np.float32)
    tie_u = float(tie_point_idx) / float(max(P - 1, 1))

    # Roots & tie collar remain 100% sleek/clean for tight shading & nesting; frizz ramps gently mid->tip!
    env_mid = np.clip((s - tie_u * 0.95) / max(1.0 - tie_u * 0.95, 1e-3), 0.0, 1.0)
    env_tip = env_mid ** 1.35
    root_pin = np.clip(s / max(tie_u * 0.65, 0.08), 0.0, 1.0) ** 1.8

    # Local orthonormal tangent frames per strand
    tang = np.empty_like(out)
    tang[:, 1:-1, :] = out[:, 2:, :] - out[:, :-2, :]
    tang[:, 0, :] = out[:, 1, :] - out[:, 0, :]
    tang[:, -1, :] = out[:, -1, :] - out[:, -2, :]
    tang /= np.linalg.norm(tang, axis=-1, keepdims=True) + 1e-6

    ref_v = np.array([0.0, 1.0, 0.0], dtype=np.float32)[None, None, :]
    b1 = np.cross(tang, ref_v)
    b1_n = np.linalg.norm(b1, axis=-1, keepdims=True)
    alt = np.cross(tang, np.array([1.0, 0.0, 0.0], dtype=np.float32)[None, None, :])
    b1 = np.where(b1_n < 1e-3, alt, b1)
    b1 /= np.linalg.norm(b1, axis=-1, keepdims=True) + 1e-6
    b2 = np.cross(tang, b1)
    b2 /= np.linalg.norm(b2, axis=-1, keepdims=True) + 1e-6

    # --- TIER 1: Subtle MetaHuman Sub-Millimeter Micro-Frizz (`~0.55 mm`, smooth 2-octave organic flow!) ---
    f0 = float(np.clip(frizz_frequency, 2.0, 8.0))
    ph1 = rng.uniform(0.0, 2.0 * math.pi, size=(N, 1)).astype(np.float32)
    ph2 = rng.uniform(0.0, 2.0 * math.pi, size=(N, 1)).astype(np.float32)
    f1 = f0 * rng.uniform(0.82, 1.18, size=(N, 1)).astype(np.float32)
    f2 = (f0 * 1.65) * rng.uniform(0.85, 1.15, size=(N, 1)).astype(np.float32)

    d1 = 0.72 * np.sin(s[None, :] * (2.0 * math.pi) * f1 + ph1) + 0.28 * np.sin(s[None, :] * (2.0 * math.pi) * f2 + ph2)
    d2 = 0.72 * np.cos(s[None, :] * (2.0 * math.pi) * f1 + ph1) + 0.28 * np.cos(s[None, :] * (2.0 * math.pi) * f2 + ph2)

    kink_m = (float(micro_frizz_mm) * 0.001) * rng.uniform(0.65, 1.35, size=(N, 1)).astype(np.float32)
    out += (b1 * (d1 * kink_m * env_tip[None, :] * root_pin[None, :])[:, :, None])
    out += (b2 * (d2 * kink_m * env_tip[None, :] * root_pin[None, :])[:, :, None])

    # --- TIER 2: Gentle Sub-Clump Fiber Separation (`~1.2 mm`, tapers cleanly toward pointed V-tips!) ---
    if sub_clump_spread_mm > 1e-4:
        tip_taper = 1.0 - 0.50 * (np.clip((s - 0.62) / 0.38, 0.0, 1.0) ** 1.4)
        sub_m = (float(sub_clump_spread_mm) * 0.001) * ((env_mid ** 1.15) * tip_taper)[None, :, None] * root_pin[None, :, None]
        sub_dir = rng.normal(0.0, 0.72, size=(N, 1, 2)).astype(np.float32)
        weave = np.sin(s[None, :] * math.pi * rng.uniform(0.9, 1.7, size=(N, 1)).astype(np.float32) + ph1)
        out += (b1 * sub_dir[:, :, 0:1] + b2 * sub_dir[:, :, 1:2]) * sub_m * (0.50 + 0.50 * weave[:, :, None])

    # --- TIER 3: Crisp, Graceful Individual Outer Halo Flyaways (`~4.5%`, smooth sweeping arcs over arch & outer tail!) ---
    r_uv = np.linalg.norm(uv_local, axis=-1)
    # Normalize shell_bias so mean(shell_bias) ~= 1.0 (outer shell strands carry ~3x more backlit halo wisps than core!)
    shell_bias = np.clip((r_uv - 0.35) / 0.65, 0.15, 2.20)
    shell_bias = shell_bias / max(float(shell_bias.mean()), 1e-4)
    is_fly = rng.random(N) < np.clip(float(flyaway_ratio) * shell_bias, 0.0, 0.22)
    n_fly = int(is_fly.sum())

    if n_fly > 0:
        fly_idx = np.where(is_fly)[0]
        # Graceful sweeping single-arc flyaways (0.95-1.95 cycles) catching warm rim lights along the top arch & outer lower tips!
        arch_halo = np.sin(math.pi * np.clip((s - tie_u * 0.75) / max(1.0 - tie_u * 0.75, 0.15), 0.0, 1.0))
        fly_env = (arch_halo * 0.52 + (env_mid ** 1.10) * 0.82) * root_pin
        fly_amp = rng.uniform(0.55, 1.30, size=(n_fly, 1)).astype(np.float32) * (float(flyaway_amp_mm) * 0.001)
        fly_f = rng.uniform(0.95, 1.95, size=(n_fly, 1)).astype(np.float32)
        fp1 = rng.uniform(0.0, 2.0 * math.pi, size=(n_fly, 1)).astype(np.float32)

        fw1 = np.sin(s[None, :] * 2.0 * math.pi * fly_f + fp1)
        fw2 = np.cos(s[None, :] * 2.0 * math.pi * fly_f + fp1)
        out_bias = rng.uniform(0.35, 0.85, size=(n_fly, 1)).astype(np.float32)
        out[fly_idx] += (
            b1[fly_idx] * ((fw1 * 0.62 + out_bias * np.sign(uv_local[fly_idx, 0:1] + 1e-4)) * fly_amp * fly_env[None, :])[:, :, None]
            + b2[fly_idx] * ((fw2 * 0.62 + out_bias * np.sign(uv_local[fly_idx, 1:2] + 1e-4)) * fly_amp * fly_env[None, :])[:, :, None]
        )

    return out, {
        "applied": True,
        "micro_frizz_mm": round(float(micro_frizz_mm), 4),
        "sub_clump_spread_mm": round(float(sub_clump_spread_mm), 4),
        "flyaway_count": n_fly,
        "flyaway_fraction": round(float(n_fly) / float(max(N, 1)), 4),
        "flyaway_amp_mm": round(float(flyaway_amp_mm), 3),
        "frizz_frequency": round(f0, 2),
    }


def _build_crown_tie_wisps(
    roots_posed: np.ndarray,
    apex_posed: np.ndarray,
    pts_per_strand: int,
    frizz_level: float,
    n_wisps: int = 240,
) -> np.ndarray:
    """Create delicate short wispy halo strands around the ponytail tie base so scalp-to-tie looks organic."""
    if frizz_level <= 0.05 or len(roots_posed) < 20:
        return np.zeros((0, pts_per_strand, 3), dtype=np.float32)
    rng = np.random.default_rng(3031)
    pick = rng.choice(len(roots_posed), size=n_wisps, replace=True)
    r0 = roots_posed[pick]
    u = np.linspace(0.0, 1.0, pts_per_strand, dtype=np.float32)
    curves = np.empty((n_wisps, pts_per_strand, 3), dtype=np.float32)
    for i in range(n_wisps):
        # Arc loosely toward apex, peeling slightly outward into delicate backlit baby wisps!
        to_a = apex_posed - r0[i]
        d = np.linalg.norm(to_a) + 1e-6
        t_dir = to_a / d
        w_len = min(d * rng.uniform(0.75, 1.45), 0.065)
        peel = rng.normal(0.0, 0.007 * (0.4 + 0.7 * frizz_level), size=3).astype(np.float32)
        peel[2] = abs(peel[2]) * 0.75 + 0.004
        ph = rng.uniform(0.0, 2.0 * math.pi)
        curl = rng.uniform(0.0015, 0.0040) * (0.4 + 0.7 * frizz_level)
        pts = r0[i][None, :] + t_dir[None, :] * (u[:, None] * w_len) + peel[None, :] * (u[:, None] ** 1.4)
        pts[:, 0] += np.sin(u * 3.0 * math.pi + ph) * curl * (u ** 1.2)
        pts[:, 2] += np.cos(u * 2.5 * math.pi + ph) * curl * 0.6 * (u ** 1.2)
        curves[i] = pts
    return curves


def _build_hybrid_wrap_collar(
    apex_w: np.ndarray,
    exit_dir: np.ndarray,
    collar_radius: float,
    pts_per_strand: int,
    frizz_level: float = 0.6,
    n_wrap: int = 280,
) -> np.ndarray:
    """Create a realistic hair-wrapped tie band with subtle natural fiber texture concealing the gather collar."""
    rng = np.random.default_rng(2027)
    t_ax = exit_dir / (np.linalg.norm(exit_dir) + 1e-8)
    up0 = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    if abs(float(np.dot(t_ax, up0))) > 0.92:
        up0 = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    bx = np.cross(up0, t_ax)
    bx /= np.linalg.norm(bx) + 1e-8
    by = np.cross(t_ax, bx)
    by /= np.linalg.norm(by) + 1e-8

    r_wrap = max(0.010, min(0.017, collar_radius + 0.0024))
    center = apex_w + t_ax * 0.0065
    curves = np.empty((n_wrap, pts_per_strand, 3), dtype=np.float32)
    u = np.linspace(0.0, 1.0, pts_per_strand, dtype=np.float32)
    for i in range(n_wrap):
        phi0 = rng.uniform(0.0, 2.0 * math.pi)
        turns = rng.uniform(1.15, 1.48)
        ax_span = rng.uniform(-0.0078, 0.0078)
        ax_tilt = rng.uniform(-0.0022, 0.0022)
        rad_i = r_wrap + rng.uniform(-0.0006, 0.0014)
        ang = phi0 + u * (2.0 * math.pi * turns)
        ax_p = ax_span + u * ax_tilt
        # Subtle micro-ripple so the wrap collar reads as authentic wrapped hair strands!
        rip = np.sin(u * 6.0 * math.pi + phi0) * 0.00045 * max(0.2, frizz_level)
        curves[i] = (
            center[None, :]
            + t_ax[None, :] * ax_p[:, None]
            + (bx[None, :] * np.cos(ang)[:, None] + by[None, :] * np.sin(ang)[:, None]) * (rad_i + rip[:, None])
        )
    return curves


def _extract_variable_curves(
    pts_xyz: np.ndarray,
    starts: np.ndarray,
    lens: np.ndarray,
    keep_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    keep_idx = np.where(keep_mask)[0]
    if len(keep_idx) == 0:
        return (
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0,), dtype=np.int32),
            np.zeros((0,), dtype=np.int32),
        )
    k_lens = lens[keep_idx].astype(np.int32)
    k_starts = np.zeros_like(k_lens)
    if len(k_lens) > 1:
        k_starts[1:] = np.cumsum(k_lens[:-1], dtype=np.int32)
    out_pts = np.empty((int(k_lens.sum()), 3), dtype=np.float32)
    for out_i, src_i in enumerate(keep_idx):
        s_src, l_src, s_dst = int(starts[src_i]), int(lens[src_i]), int(k_starts[out_i])
        out_pts[s_dst : s_dst + l_src] = pts_xyz[s_src : s_src + l_src]
    return out_pts, k_starts, k_lens


def _apply_parametric_modify_to_selected(
    pts_xyz: np.ndarray,
    starts: np.ndarray,
    lens: np.ndarray,
    sel_mask: np.ndarray,
    cfg: dict[str, Any],
) -> np.ndarray:
    out = pts_xyz.copy()
    sel_idx = np.where(sel_mask)[0]
    if len(sel_idx) == 0:
        return out

    vol_s = float(cfg.get("volume_scale", 1.0))
    len_s = float(cfg.get("length_scale", 1.0))
    droop_z = float(cfg.get("droop_z", 0.0))
    shift = np.asarray(cfg.get("shift_xyz", [0.0, 0.0, 0.0]), dtype=np.float32)
    wave_a = float(cfg.get("wave_amp", 0.0))
    wave_f = float(cfg.get("wave_freq", 2.0))
    frizz_l = float(cfg.get("frizz_level", 0.0))
    frizz_f = float(cfg.get("frizz_frequency", 7.5))

    root_ctr = pts_xyz[starts[sel_idx]].mean(axis=0)
    rng = np.random.default_rng(101)
    phases = rng.uniform(0.0, 2.0 * math.pi, size=len(sel_idx)).astype(np.float32)

    for k, ci in enumerate(sel_idx):
        s, l = int(starts[ci]), int(lens[ci])
        if l <= 1:
            continue
        seg = out[s : s + l].copy()
        root = seg[0].copy()
        u = np.linspace(0.0, 1.0, l, dtype=np.float32)[:, None]
        env = np.power(u, 1.45)

        if abs(len_s - 1.0) > 1e-4:
            seg = root[None, :] + (seg - root[None, :]) * (1.0 + (len_s - 1.0) * env)
        if abs(vol_s - 1.0) > 1e-4:
            seg = seg + (seg - root_ctr[None, :]) * ((vol_s - 1.0) * env)
        if abs(droop_z) > 1e-5:
            seg[:, 2] -= droop_z * env[:, 0]
        if np.linalg.norm(shift) > 1e-5:
            seg = seg + shift[None, :] * env
        if wave_a > 1e-4:
            w = np.sin(u[:, 0] * 2.0 * math.pi * wave_f + phases[k]) * wave_a * env[:, 0]
            seg[:, 0] += w
            seg[:, 1] += 0.45 * w
        if frizz_l > 1e-4:
            fk = np.sin(u[:, 0] * 2.0 * math.pi * frizz_f + phases[k] * 1.7) * (0.0032 * frizz_l) * env[:, 0]
            seg[:, 0] += fk
            seg[:, 1] += np.cos(u[:, 0] * 2.0 * math.pi * frizz_f + phases[k]) * (0.0032 * frizz_l) * env[:, 0]

        out[s : s + l] = seg
    return out


def run_hybrid_groom_modification(
    base_groom_npz: Path,
    component_labels_npz: Path,
    component_manifest_json: Path,
    metahuman_npz: Path,
    selected_components: list[str],
    operation: str,
    prompt: str,
    out_dir: Path,
    reference_image: Path | None = None,
    multiview_dir: Path | None = None,
    overrides: dict[str, Any] | None = None,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Execute selective MetaHuman hair modification (`remove` | `modify` | `regenerate`) with 4-view + frizz."""
    out_dir.mkdir(parents=True, exist_ok=True)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    g_data = dict(np.load(base_groom_npz))
    c_data = np.load(component_labels_npz)
    c_manifest = json.loads(component_manifest_json.read_text(encoding="utf-8"))
    mh_data = dict(np.load(metahuman_npz))

    pts_xyz = g_data["pts_xyz"].astype(np.float32)
    starts = g_data["starts"].astype(np.int32)
    lens = g_data["lens"].astype(np.int32)
    gids = g_data["groom_group_id"].astype(np.int32)
    guides = g_data["groom_guide"].astype(np.int32)
    groom_ids = g_data["groom_id"].astype(np.int32)
    comp_ids = c_data["component_ids"].astype(np.int32)
    surf_uv = g_data["surface_uv_coordinate"].astype(np.float32) if "surface_uv_coordinate" in g_data else None

    name_to_id = {c["name"]: int(c["component_id"]) for c in c_manifest["components"]}
    selected_ids = [name_to_id[n] for n in selected_components if n in name_to_id]
    if not selected_ids:
        raise ValueError(f"Requested components {selected_components} not found (available: {list(name_to_id.keys())}).")

    sel_mask = np.isin(comp_ids, selected_ids)
    keep_mask = ~sel_mask
    op = operation.strip().lower()
    cfg = parse_hair_edit_prompt(prompt, overrides=overrides)

    R_rp = mh_data.get("R_rest_to_posed", np.eye(3, dtype=np.float32)).astype(np.float32)
    t_rp = mh_data.get("t_rest_to_posed", np.zeros(3, dtype=np.float32)).astype(np.float32)
    R_pr = R_rp.T

    def _rest_to_posed(p: np.ndarray) -> np.ndarray:
        return (p @ R_rp.T) + t_rp[None, :]

    def _posed_to_rest(p: np.ndarray) -> np.ndarray:
        return (p - t_rp[None, :]) @ R_pr.T

    # Measure TRUE MetaHuman baseline groom micro-frizz (3rd-diff cancels macro curvature) & point budget!
    groom_stats = measure_true_metahuman_groom_stats(pts_xyz, starts, lens, keep_mask, sel_mask)

    if op == "remove":
        kept_pts, kept_starts, kept_lens = _extract_variable_curves(pts_xyz, starts, lens, keep_mask)
        out_gids = gids[keep_mask]
        out_guides = guides[keep_mask]
        out_groom_ids = groom_ids[keep_mask]
        out_comp_ids = comp_ids[keep_mask]
        out_is_gen = np.zeros(len(kept_starts), dtype=np.int32)
        out_uv = surf_uv[keep_mask] if surf_uv is not None else np.zeros((len(kept_starts), 2), dtype=np.float32)
        loss_history: list[dict[str, float]] = []
        extra_meta: dict[str, Any] = {"operation": "remove", "removed_curves": int(sel_mask.sum())}

    elif op == "modify":
        mod_pts = _apply_parametric_modify_to_selected(pts_xyz, starts, lens, sel_mask, cfg)
        kept_pts, kept_starts, kept_lens = mod_pts, starts, lens
        out_gids, out_guides, out_groom_ids, out_comp_ids = gids, guides, groom_ids, comp_ids
        out_is_gen = sel_mask.astype(np.int32)
        out_uv = surf_uv if surf_uv is not None else np.zeros((len(starts), 2), dtype=np.float32)
        loss_history = []
        extra_meta = {"operation": "modify", "modified_curves": int(sel_mask.sum()), "params": cfg}

    elif op == "regenerate":
        kept_pts, kept_starts, kept_lens = _extract_variable_curves(pts_xyz, starts, lens, keep_mask)
        kept_gids = gids[keep_mask]
        kept_guides = guides[keep_mask]
        kept_groom_ids = groom_ids[keep_mask]
        kept_comp_ids = comp_ids[keep_mask]
        kept_uv = surf_uv[keep_mask] if surf_uv is not None else np.zeros((len(kept_starts), 2), dtype=np.float32)

        rem_ren_idx = np.where(sel_mask & (guides == 0))[0]
        if len(rem_ren_idx) < 50:
            rem_ren_idx = np.where(sel_mask)[0]
        rem_roots_rest = pts_xyz[starts[rem_ren_idx]]
        rem_roots_posed = _rest_to_posed(rem_roots_rest)
        root_ctr_posed = rem_roots_posed.mean(axis=0)
        root_std = np.maximum(rem_roots_posed.std(axis=0), 0.012)

        uv_all_rem = np.stack(
            [
                np.clip((rem_roots_posed[:, 0] - root_ctr_posed[0]) / (1.8 * root_std[0]), -1.0, 1.0),
                np.clip((rem_roots_posed[:, 1] - root_ctr_posed[1]) / (1.8 * root_std[1]), -1.0, 1.0),
            ],
            axis=-1,
        ).astype(np.float32)

        kept_posed_pts = _rest_to_posed(kept_pts) if len(kept_pts) > 0 else np.zeros((0, 3), dtype=np.float32)

        # Load Multi-View Reference Bundle (front + back + left + right) or single front fallback!
        mv_specs = load_multiview_spec(
            multiview_dir=multiview_dir,
            front_image=reference_image,
        )
        gabor_shared = GaborFilter().to(device).eval()
        view_analyses: dict[str, dict[str, Any]] = {}
        for vname in CANONICAL_VIEWS:
            if vname not in mv_specs:
                continue
            vspec = mv_specs[vname]
            va = analyze_delta_reference_image(
                image_path=Path(vspec["image"]),
                mh_data=mh_data,
                kept_posed_pts=kept_posed_pts,
                device=device,
                use_scene_camera=True,
                view_name=vname,
                cam_override=vspec if "R_w2c" in vspec else None,
                gabor_model=gabor_shared,
            )
            view_analyses[vname] = va
            print(
                f"  [MultiView] Loaded '{vname}' ({va['img_w']}x{va['img_h']}) | "
                f"delta_px={int((va['delta_mask']>0.4).sum())} | frizz={va['frizz_metrics']['frizz_score']:.3f}"
            )

        # Research demanded hairstyle -> calibrate MetaHuman-matched frizz, hierarchical clumping & fast render budget!
        research_profile = research_hairstyle_profile(
            prompt=prompt,
            view_analyses=view_analyses,
            groom_stats=groom_stats,
            cfg=cfg,
            out_dir=out_dir,
        )
        cal_f = research_profile["calibrated_frizz"]
        clump_cfg = research_profile["hierarchical_clumping"]
        budget = research_profile["render_budget"]

        frizz_report = {
            "archetype": research_profile["archetype"],
            "auto_researched": research_profile["auto_researched"],
            "reference_frizz_by_view": {k: v["frizz_metrics"] for k, v in view_analyses.items()},
            "reference_frizz_avg": research_profile["reference_frizz_avg"],
            "baseline_frizz_score": round(groom_stats["true_micro_frizz_med_mm"] / 0.55, 4),
            "baseline_true_micro_frizz_mm": groom_stats["true_micro_frizz_med_mm"],
            "effective_frizz_level": round(cal_f["micro_frizz_mm"] / 0.55 * 0.30, 4),
            "effective_flyaway_ratio": cal_f["flyaway_ratio"],
            **cal_f,
        }
        if view_analyses:
            save_multiview_reference_sheet(view_analyses, frizz_report, out_dir / "multiview_reference_sheet.png")

        # 3D Triangulated Initialization across ALL available views (front + back + left + right)!
        init_apex_posed, init_ctrl, side_x = _triangulate_3d_init_from_multiview(view_analyses, root_ctr_posed, cfg)
        print(
            f"  [Hairstyle Research] archetype='{research_profile['archetype']}' | "
            f"micro_frizz={cal_f['micro_frizz_mm']:.2f}mm flyaways={cal_f['flyaway_ratio']*100:.1f}% | "
            f"budget={budget['dense_strands']:,}x{budget['pts_per_strand']}pts "
            f"(total vs orig={budget['vs_original_point_ratio']:.2f}x)"
        )

        rng = np.random.default_rng(2026)
        n_guides_opt = min(1024, len(rem_roots_posed))
        g_pick = rng.choice(len(rem_roots_posed), size=n_guides_opt, replace=False)
        roots_g_t = torch.tensor(rem_roots_posed[g_pick], dtype=torch.float32, device=device)
        uv_g_t = torch.tensor(uv_all_rem[g_pick], dtype=torch.float32, device=device)

        model = HybridPonytailFieldModel(
            roots_guide=roots_g_t,
            uv_local=uv_g_t,
            init_apex_w=init_apex_posed,
            init_ctrl_offsets=init_ctrl,
            cfg=cfg,
        ).to(device)

        sdf_coll = PosedMetaHumanCollisionSDF(mh_data, device=device)
        loss_history = []
        n_opt_iters = int(cfg.get("opt_iters", 200))

        # Precompute GPU optimization targets for EVERY available view (`front`, `back`, `left`, `right`)!
        view_gpu_targets: list[dict[str, Any]] = []
        for vname, va in view_analyses.items():
            W_ref, H_ref = int(va["img_w"]), int(va["img_h"])
            s_opt = 144.0 / float(max(W_ref, H_ref))
            rw = max(64, int(round(W_ref * s_opt)))
            rh = max(64, int(round(H_ref * s_opt)))
            f_px_opt = _compute_blender_f_px(
                float(va["focal_mm"]),
                float(va["sensor_w_mm"]),
                float(va.get("sensor_h_mm", 24.0)),
                str(va.get("sensor_fit", "HORIZONTAL")),
                rw,
                rh,
            )
            dist_out_hair = cv2.distanceTransform((va["hair_mask"] < 0.30).astype(np.uint8), cv2.DIST_L2, 5) / float(max(W_ref, H_ref))
            gt_flow = torch.tensor(
                cv2.resize(va["flow_xy"], (rw, rh), interpolation=cv2.INTER_LINEAR).transpose(2, 0, 1),
                device=device,
            )
            view_gpu_targets.append(
                {
                    "name": vname,
                    "weight": float(va["view_weight"]),
                    "rw": rw,
                    "rh": rh,
                    "f_px": f_px_opt,
                    "shift_x": float(va.get("shift_x", 0.0)),
                    "shift_y": float(va.get("shift_y", 0.0)),
                    "R_t": torch.tensor(va["R_w2c"], dtype=torch.float32, device=device),
                    "cp_t": torch.tensor(va["cam_pos"], dtype=torch.float32, device=device),
                    "gt_hair": torch.tensor(cv2.resize(va["hair_mask"], (rw, rh), interpolation=cv2.INTER_AREA), device=device),
                    "gt_kept": torch.tensor(cv2.resize(va["kept_mask"], (rw, rh), interpolation=cv2.INTER_AREA), device=device),
                    "gt_delta": torch.tensor(cv2.resize(va["delta_mask"], (rw, rh), interpolation=cv2.INTER_AREA), device=device),
                    "dist_out": torch.tensor(cv2.resize(dist_out_hair, (rw, rh), interpolation=cv2.INTER_LINEAR), device=device),
                    "gt_flow": F.normalize(gt_flow, dim=0, eps=1e-6),
                    "gt_conf": torch.tensor(cv2.resize(va["conf_map"], (rw, rh), interpolation=cv2.INTER_LINEAR), device=device),
                }
            )

        if view_gpu_targets and n_opt_iters > 0:
            struct_params = [
                model.apex_w,
                model.ctrl_offsets,
                model.collar_radius,
                model.spread_x,
                model.spread_y,
                model.wave_amp,
                model.wave_freq,
                model.arch_lift,
            ]
            opt_p1 = torch.optim.AdamW(struct_params, lr=0.0024, weight_decay=1e-4)
            opt_p2 = torch.optim.AdamW(
                [
                    {"params": struct_params, "lr": 0.0009},
                    {"params": [model.spectral_coeff, model.len_logit], "lr": 0.0016},
                ],
                weight_decay=1e-4,
            )
            p1_cut = n_opt_iters // 2
            apex_anchor = torch.tensor(init_apex_posed, dtype=torch.float32, device=device)
            side_sign = -1.0 if side_x < -0.012 else (1.0 if side_x > 0.012 else 0.0)
            w_tot = sum(vt["weight"] for vt in view_gpu_targets)
            best_loss = float("inf")
            best_state: dict[str, torch.Tensor] | None = None

            for it in range(n_opt_iters):
                opt = opt_p1 if it < p1_cut else opt_p2
                opt.zero_grad()

                strands_p = model(n_gather_pts=8, n_tail_pts=35)

                l_mv_comp = torch.tensor(0.0, device=device)
                l_mv_delta = torch.tensor(0.0, device=device)
                l_mv_sdf2d = torch.tensor(0.0, device=device)
                l_mv_orient = torch.tensor(0.0, device=device)
                per_view_iou: dict[str, float] = {}

                for vt in view_gpu_targets:
                    ren_new, ren_tan, _ = _render_soft_strands_rect(
                        strands_p, vt["R_t"], vt["cp_t"], vt["f_px"], vt["rw"], vt["rh"],
                        sigma_px=1.30, shift_x=vt["shift_x"], shift_y=vt["shift_y"],
                    )
                    comp_mask = 1.0 - (1.0 - vt["gt_kept"]) * (1.0 - ren_new)
                    inter_c = (comp_mask * vt["gt_hair"]).sum()
                    union_c = (comp_mask + vt["gt_hair"] - comp_mask * vt["gt_hair"]).sum().clamp(min=1e-4)
                    iou_c = inter_c / union_c

                    inter_d = (ren_new * vt["gt_delta"]).sum()
                    union_d = (ren_new + vt["gt_delta"] - ren_new * vt["gt_delta"]).sum().clamp(min=1e-4)
                    iou_d = inter_d / union_d

                    l_sdf = (ren_new * vt["dist_out"]).mean() * 6.0
                    ov_w = torch.clamp(ren_new.detach() * vt["gt_delta"], 0.0, 1.0) * (0.25 + 0.75 * vt["gt_conf"])
                    dot_t = (ren_tan * vt["gt_flow"]).sum(dim=0)
                    l_ori = ((1.0 - dot_t * dot_t) * ov_w).sum() / ov_w.sum().clamp(min=1.0)

                    vn = vt["weight"] / w_tot
                    l_mv_comp = l_mv_comp + vn * (1.0 - iou_c)
                    l_mv_delta = l_mv_delta + vn * (1.0 - iou_d)
                    l_mv_sdf2d = l_mv_sdf2d + vn * l_sdf
                    l_mv_orient = l_mv_orient + vn * l_ori
                    per_view_iou[vt["name"]] = float(iou_d.item())

                l_coll = 220.0 * sdf_coll.penetration_loss(strands_p[:, 8:, :].reshape(-1, 3), min_clearance_m=0.0080)
                l_apex = 110.0 * ((model.apex_w - apex_anchor) ** 2).sum()
                l_post = 90.0 * F.relu((root_ctr_posed[1] - 0.002) - strands_p[:, 10:, 1]).pow(2).mean()

                dx_34 = model.ctrl_offsets[3, 0] - model.ctrl_offsets[2, 0]
                dx_23 = model.ctrl_offsets[2, 0] - model.ctrl_offsets[1, 0]
                # Enforce true gravity-arch physics:
                # 1) Smooth monotonic lateral sweep (no X zigzag)
                # 2) Round arch crest at p2 (p2_y >= p1_y + 0.035), then VERTICAL gravity drape (p3_y <= p2_y + 0.008, p4_y <= p3_y + 0.005)!
                l_mono = torch.tensor(0.0, device=device)
                if side_sign != 0.0:
                    prog_x = side_sign * model.ctrl_offsets[:, 0]
                    l_mono = (
                        240.0 * F.relu(prog_x[0] - prog_x[1]).pow(2)
                        + 240.0 * F.relu(prog_x[1] - prog_x[2]).pow(2)
                        + 180.0 * F.relu(prog_x[2] - prog_x[3] - 0.015).pow(2)
                    )
                l_arch_y = (
                    260.0 * F.relu((model.ctrl_offsets[0, 1] + 0.035) - model.ctrl_offsets[1, 1]).pow(2)
                    + 260.0 * F.relu(model.ctrl_offsets[2, 1] - (model.ctrl_offsets[1, 1] + 0.008)).pow(2)
                    + 280.0 * F.relu(model.ctrl_offsets[3, 1] - (model.ctrl_offsets[2, 1] + 0.005)).pow(2)
                )
                # Keep Bezier spine smooth & rounded (no sharp top kink!)
                p_all = torch.cat([torch.zeros((1, 3), device=device), model.ctrl_offsets], dim=0)
                c_d2 = p_all[2:] - 2.0 * p_all[1:-1] + p_all[:-2]
                l_ctrl_smooth = 18.0 * (c_d2 * c_d2).mean()
                l_grav = (
                    160.0 * F.relu(torch.abs(dx_34) - 0.035).pow(2)
                    + 120.0 * F.relu(torch.abs(dx_23) - 0.050).pow(2)
                    + 140.0 * F.relu(model.ctrl_offsets[3, 2] - (model.ctrl_offsets[2, 2] - 0.055)).pow(2)
                    + 140.0 * F.relu(model.ctrl_offsets[2, 2] - (model.ctrl_offsets[1, 2] - 0.055)).pow(2)
                    + l_mono
                    + l_arch_y
                    + l_ctrl_smooth
                )
                d1 = strands_p[:, 1:, :] - strands_p[:, :-1, :]
                d2 = d1[:, 1:, :] - d1[:, :-1, :]
                l_smooth = 22.0 * (d2 * d2).mean() + 1.8 * (model.spectral_coeff ** 2).mean()

                loss = (
                    1.3 * l_mv_comp
                    + 2.2 * l_mv_delta
                    + l_mv_sdf2d
                    + 0.65 * l_mv_orient
                    + l_coll
                    + l_apex
                    + l_post
                    + l_grav
                    + l_smooth
                )
                loss.backward()
                opt.step()

                with torch.no_grad():
                    model.apex_w.data[0].clamp_(float(root_ctr_posed[0]) - 0.022, float(root_ctr_posed[0]) + 0.022)
                    model.apex_w.data[2].clamp_(float(root_ctr_posed[2]) + 0.000, float(root_ctr_posed[2]) + 0.018)
                    model.apex_w.data[1].clamp_(float(root_ctr_posed[1]) + 0.014, float(root_ctr_posed[1]) + 0.050)
                    model.collar_radius.data.clamp_(0.0082, 0.0124)
                    model.arch_lift.data.clamp_(0.008, 0.022)
                    model.wave_amp.data.clamp_(0.0155, 0.0240)
                    model.wave_freq.data.clamp_(1.70, 2.35)
                    model.ctrl_offsets.data[0, 1].clamp_(0.050, 0.074)
                    model.ctrl_offsets.data[1, 1].clamp_(0.104, 0.128)
                    model.ctrl_offsets.data[2, 1].clamp_(0.102, 0.122)
                    model.ctrl_offsets.data[3, 1].clamp_(0.088, 0.110)
                    model.ctrl_offsets.data[0, 2].clamp_(0.018, 0.042)
                    model.ctrl_offsets.data[1, 2].clamp_(-0.025, 0.022)
                    model.ctrl_offsets.data[2, 2].clamp_(-0.165, -0.085)
                    model.ctrl_offsets.data[3, 2].clamp_(-0.242, -0.198)
                    if side_sign < 0:
                        model.ctrl_offsets.data[0, 0].clamp_(-0.042, 0.000)
                        model.ctrl_offsets.data[1, 0].clamp_(-0.105, -0.015)
                        model.ctrl_offsets.data[2, 0].clamp_(-0.130, -0.035)
                        model.ctrl_offsets.data[3, 0].clamp_(-0.135, -0.040)
                    elif side_sign > 0:
                        model.ctrl_offsets.data[0, 0].clamp_(0.000, 0.042)
                        model.ctrl_offsets.data[1, 0].clamp_(0.015, 0.105)
                        model.ctrl_offsets.data[2, 0].clamp_(0.035, 0.130)
                        model.ctrl_offsets.data[3, 0].clamp_(0.040, 0.135)
                    else:
                        model.ctrl_offsets.data[:, 0].clamp_(-0.06, 0.06)

                cur_loss = float(loss.item())
                if cur_loss < best_loss:
                    best_loss = cur_loss
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

                if it % 40 == 0 or it == n_opt_iters - 1:
                    row_hist = {
                        "iter": int(it),
                        "loss": round(cur_loss, 4),
                        "mv_comp_iou": round(float(1.0 - l_mv_comp.item()), 4),
                        "mv_delta_iou": round(float(1.0 - l_mv_delta.item()), 4),
                        "orient": round(float(l_mv_orient.item()), 4),
                        "coll": round(float(l_coll.item()), 5),
                        **{f"iou_{k}": round(v, 3) for k, v in per_view_iou.items()},
                    }
                    loss_history.append(row_hist)
                    iou_str = " ".join(f"{k}={v:.2f}" for k, v in per_view_iou.items())
                    print(
                        f"  [MV-HybridI2H {it:03d}/{n_opt_iters}] loss={cur_loss:.4f} "
                        f"comp={1.0-l_mv_comp.item():.3f} delta={1.0-l_mv_delta.item():.3f} ({iou_str}) coll={l_coll.item():.5f}"
                    )

            if best_state is not None:
                model.load_state_dict(best_state)

        # Upsample MetaHuman-optimized ponytail strands using 3-tier Primary -> Secondary -> Tertiary hierarchical clumping!
        target_strands = int(budget["dense_strands"])
        pts_per_strand = int(budget["pts_per_strand"])
        with torch.no_grad():
            d_idx = rng.choice(len(rem_roots_posed), size=target_strands, replace=(target_strands > len(rem_roots_posed)))
            d_roots = rem_roots_posed[d_idx].copy()
            d_uv = uv_all_rem[d_idx].copy()
            if target_strands > len(rem_roots_posed):
                d_roots[:, 0] += rng.normal(0.0, 0.0012, size=target_strands).astype(np.float32)
                d_roots[:, 1] += rng.normal(0.0, 0.0012, size=target_strands).astype(np.float32)

            # MetaHuman 2-level hierarchical clumping: Primary Locks -> Nested Secondary Sub-Clumps!
            n_prim = int(clump_cfg["primary_clumps"])
            n_sec = int(clump_cfg["secondary_clumps"])
            coh = float(clump_cfg["clump_coherence"])

            p_uv = rng.uniform([-0.90, -0.90], [0.90, 0.90], size=(n_prim, 2)).astype(np.float32)
            p_cid = np.argmin(np.linalg.norm(d_uv[:, None, :] - p_uv[None, :, :], axis=-1), axis=-1)

            # Spawn secondary sub-clump centers around their parent primary locks
            s_parent = np.arange(n_sec) % n_prim
            s_uv = np.clip(p_uv[s_parent] + rng.normal(0.0, 0.22, size=(n_sec, 2)).astype(np.float32), -0.95, 0.95)
            s_cid = np.argmin(np.linalg.norm(d_uv[:, None, :] - s_uv[None, :, :], axis=-1), axis=-1)
            r_rad = np.linalg.norm(d_uv, axis=-1)

            # Sculpted layered V-tip lengths: 4-5 distinct tiered primary locks + feathered outer layers!
            p_len = np.linspace(-0.30, 0.09, n_prim, dtype=np.float32)
            rng.shuffle(p_len)
            s_len = rng.uniform(-0.09, 0.07, size=(n_sec,)).astype(np.float32)
            d_clen = (
                p_len[p_cid] * 0.72
                + s_len[s_cid] * 0.28
                - 0.19 * np.clip(r_rad - 0.36, 0.0, 0.68)
                + rng.normal(0.0, 0.015, size=(target_strands,))
            ).astype(np.float32)

            # Coherent master S-wave phase across primary locks -> unmistakable glossy flowing S-wave ribbons!
            p_phase = (0.85 + 0.42 * p_uv[:, 0] + rng.normal(0.0, 0.36, size=(n_prim,))).astype(np.float32)
            s_phase = rng.normal(0.0, 0.22, size=(n_sec,)).astype(np.float32)
            d_cphase = (p_phase[p_cid] + s_phase[s_cid]).astype(np.float32)

            # Finer sleek hierarchical lock definition -> silky separated wavy ribbons tapering to pointed V-tips!
            p_off = rng.normal(0.0, 0.66, size=(n_prim, 2)).astype(np.float32)
            s_off = rng.normal(0.0, 0.44, size=(n_sec, 2)).astype(np.float32)
            d_cctr = (p_off[p_cid] * coh + s_off[s_cid] * (1.0 - coh * 0.40)).astype(np.float32)
            d_sj = rng.normal(0.0, 0.20 * (1.10 - coh * 0.45), size=(target_strands, 2)).astype(np.float32)
            d_coff = (d_cctr * 0.84 + d_sj * 0.16).astype(np.float32)

            p_flare = rng.normal(0.0, 0.80, size=(n_prim, 3)).astype(np.float32)
            s_flare = rng.normal(0.0, 0.38, size=(n_sec, 3)).astype(np.float32)
            d_tflare = (p_flare[p_cid] * 0.68 + s_flare[s_cid] * 0.32 + rng.normal(0.0, 0.06, size=(target_strands, 3))).astype(np.float32)
            d_tflare[:, 2] = -np.abs(d_tflare[:, 2]) * 0.55

            kd_uv = cKDTree(uv_all_rem[g_pick])
            _, nn_g = kd_uv.query(d_uv, k=1)
            d_spec = model.spectral_coeff[torch.tensor(nn_g, device=device)]
            d_len_l = model.len_logit[torch.tensor(nn_g, device=device)]

            # Evaluate at smooth 24-pt working resolution, apply calibrated MetaHuman frizz, then resample cleanly to optimal `pts_per_strand` (`16`)!
            chunks_out = []
            chunk_sz = 4096
            for s0 in range(0, target_strands, chunk_sz):
                s1 = min(target_strands, s0 + chunk_sz)
                c_out = model.evaluate_strands(
                    torch.tensor(d_roots[s0:s1], dtype=torch.float32, device=device),
                    torch.tensor(d_uv[s0:s1], dtype=torch.float32, device=device),
                    torch.tensor(d_clen[s0:s1], dtype=torch.float32, device=device),
                    torch.tensor(d_cphase[s0:s1], dtype=torch.float32, device=device),
                    torch.tensor(d_coff[s0:s1], dtype=torch.float32, device=device),
                    torch.tensor(d_tflare[s0:s1], dtype=torch.float32, device=device),
                    d_spec[s0:s1],
                    d_len_l[s0:s1],
                    n_gather_pts=6,
                    n_tail_pts=20,
                    clump_ctr_off=torch.tensor(d_cctr[s0:s1], dtype=torch.float32, device=device),
                    strand_jit_off=torch.tensor(d_sj[s0:s1], dtype=torch.float32, device=device),
                )
                chunks_out.append(c_out.detach().cpu().numpy())
            dense_posed = np.concatenate(chunks_out, axis=0).astype(np.float32)

            # APPLY RESEARCHED METAHUMAN-CALIBRATED SUB-MILLIMETER FRIZZ & CRISP INDIVIDUAL FLYAWAYS!
            dense_posed, frizz_applied = apply_multiscale_hair_frizz(
                strands_posed=dense_posed,
                uv_local=d_uv,
                micro_frizz_mm=float(cal_f["micro_frizz_mm"]),
                sub_clump_spread_mm=float(cal_f["sub_clump_spread_mm"]),
                flyaway_ratio=float(cal_f["flyaway_ratio"]),
                flyaway_amp_mm=float(cal_f["flyaway_amp_mm"]),
                frizz_frequency=float(cal_f["frizz_freq"]),
                tie_point_idx=5,
            )
            frizz_report["applied_stats"] = frizz_applied

            # Hard 3D collision projection on tail points after frizz so ZERO strands clip head/ear/shoulder!
            dense_posed[:, 6:, :] = sdf_coll.project_out_np(dense_posed[:, 6:, :], min_clearance_m=0.0075)
            dense_posed = _resample_curves_np(dense_posed, pts_per_strand)

            apex_np = model.apex_w.detach().cpu().numpy()
            exit_np = F.normalize(model.ctrl_offsets[0], dim=0).detach().cpu().numpy()
            col_r = float(model.collar_radius.clamp(0.0082, 0.0124).item())

        # Adaptive point-count components (lightweight collar & crown wisps = 10 pts/curve instead of 42!)
        collar_pts = int(budget["collar_pts"])
        wisp_pts = int(budget["wisp_pts"])
        wrap_posed = (
            _build_hybrid_wrap_collar(
                apex_np, exit_np, col_r, collar_pts,
                frizz_level=float(cal_f["micro_frizz_mm"]) / 0.55 * 0.4,
                n_wrap=int(budget["collar_strands"]),
            )
            if cfg.get("wrap_tie_collar", True)
            else np.zeros((0, collar_pts, 3), dtype=np.float32)
        )
        crown_wisps_posed = _build_crown_tie_wisps(
            roots_posed=rem_roots_posed,
            apex_posed=apex_np,
            pts_per_strand=wisp_pts,
            frizz_level=float(cal_f["micro_frizz_mm"]) / 0.55 * 0.35,
            n_wisps=int(budget["wisp_strands"]),
        )

        g_step = max(1, len(dense_posed) // max(1, int(budget["guide_strands"])))
        guides_posed = dense_posed[::g_step].copy()

        # Transform each variable-length generated group cleanly from POSED -> REST space & snap roots!
        head_rest_v = mh_data["head_v"].astype(np.float32)
        head_rest_n = mh_data.get("head_n")
        kd_rest = cKDTree(head_rest_v)

        def _to_rest_and_snap(arr_posed: np.ndarray, snap_roots: bool) -> np.ndarray:
            if len(arr_posed) == 0:
                return arr_posed
            rest_arr = _posed_to_rest(arr_posed.reshape(-1, 3)).reshape(arr_posed.shape)
            if snap_roots:
                _, nn_r = kd_rest.query(rest_arr[:, 0, :], k=1)
                snap_p = head_rest_v[nn_r]
                if head_rest_n is not None and len(head_rest_n) == len(head_rest_v):
                    snap_p = snap_p + head_rest_n[nn_r].astype(np.float32) * 0.0003
                delta_root = snap_p - rest_arr[:, 0, :]
                for kp, w_snap in ((0, 1.0), (1, 0.60), (2, 0.25)):
                    if kp < rest_arr.shape[1]:
                        rest_arr[:, kp, :] += delta_root * w_snap
            return rest_arr

        wrap_rest = _to_rest_and_snap(wrap_posed, snap_roots=False)
        dense_rest = _to_rest_and_snap(dense_posed, snap_roots=True)
        cwisp_rest = _to_rest_and_snap(crown_wisps_posed, snap_roots=True)
        guides_rest = _to_rest_and_snap(guides_posed, snap_roots=True)

        n_wrap, n_dense, n_cwisp, n_guide = len(wrap_rest), len(dense_rest), len(cwisp_rest), len(guides_rest)
        n_kept = len(kept_starts)
        n_gen = n_wrap + n_dense + n_cwisp + n_guide

        gen_blocks = [b for b in (wrap_rest, dense_rest, cwisp_rest, guides_rest) if len(b) > 0]
        gen_pts_flat = np.concatenate([b.reshape(-1, 3) for b in gen_blocks], axis=0).astype(np.float32)
        gen_lens = np.concatenate([np.full((len(b),), b.shape[1], dtype=np.int32) for b in gen_blocks], axis=0)
        kept_total_pts = len(kept_pts)
        gen_starts = np.empty(n_gen, dtype=np.int32)
        if n_gen > 0:
            gen_starts[0] = kept_total_pts
            if n_gen > 1:
                gen_starts[1:] = kept_total_pts + np.cumsum(gen_lens[:-1], dtype=np.int32)

        merged_pts = np.concatenate([kept_pts, gen_pts_flat], axis=0) if kept_total_pts > 0 else gen_pts_flat
        merged_starts = np.concatenate([kept_starts, gen_starts], axis=0)
        merged_lens = np.concatenate([kept_lens, gen_lens], axis=0)

        gen_gids = np.concatenate(
            [
                np.zeros(n_wrap, dtype=np.int32),
                np.ones(n_dense + n_cwisp + n_guide, dtype=np.int32),
            ]
        )
        gen_guides = np.concatenate(
            [
                np.zeros(n_wrap + n_dense + n_cwisp, dtype=np.int32),
                np.ones(n_guide, dtype=np.int32),
            ]
        )
        max_old_id = int(kept_groom_ids.max()) + 1 if len(kept_groom_ids) > 0 else 0
        gen_groom_ids = np.arange(max_old_id, max_old_id + n_gen, dtype=np.int32)
        new_comp_id = int(max(c["component_id"] for c in c_manifest["components"]) + 1)
        gen_comp_ids = np.full((n_gen,), new_comp_id, dtype=np.int32)

        kept_pts, kept_starts, kept_lens = merged_pts, merged_starts, merged_lens
        out_gids = np.concatenate([kept_gids, gen_gids], axis=0)
        out_guides = np.concatenate([kept_guides, gen_guides], axis=0)
        out_groom_ids = np.concatenate([kept_groom_ids, gen_groom_ids], axis=0)
        out_comp_ids = np.concatenate([kept_comp_ids, gen_comp_ids], axis=0)
        out_is_gen = np.concatenate([np.zeros(n_kept, dtype=np.int32), np.ones(n_gen, dtype=np.int32)], axis=0)
        out_uv = np.concatenate([kept_uv, np.zeros((n_gen, 2), dtype=np.float32)], axis=0)

        # Save multi-row 4-view visual diagnostic strip (`diag_hybrid_groom.png` + `diag_multiview_hybrid_groom.png`)
        if view_analyses:
            rows_imgs: list[np.ndarray] = []
            target_h = 384
            for vname in CANONICAL_VIEWS:
                if vname not in view_analyses:
                    continue
                va = view_analyses[vname]
                rgb_d = va["rgb"].copy()
                W_d, H_d = int(va["img_w"]), int(va["img_h"])
                proj_vis = rgb_d.copy()
                for g in guides_posed[::2]:
                    uv_g, _ = _project_points_aspect(
                        g, va["R_w2c"], va["cam_pos"], float(va["focal_mm"]), float(va["sensor_w_mm"]), W_d, H_d,
                        sensor_h_mm=float(va.get("sensor_h_mm", 24.0)),
                        sensor_fit=str(va.get("sensor_fit", "HORIZONTAL")),
                        shift_x=float(va.get("shift_x", 0.0)),
                        shift_y=float(va.get("shift_y", 0.0)),
                    )
                    pi = np.round(uv_g).astype(np.int32)
                    for k in range(len(pi) - 1):
                        p0, p1 = tuple(pi[k]), tuple(pi[k + 1])
                        if 0 <= p0[0] < W_d and 0 <= p0[1] < H_d and 0 <= p1[0] < W_d and 0 <= p1[1] < H_d:
                            cv2.line(proj_vis, p0, p1, (255, 200, 60), 1, cv2.LINE_AA)
                delta_rgb = np.stack(
                    [
                        (va["delta_mask"] * 255).clip(0, 255),
                        (va["kept_mask"] * 210).clip(0, 255),
                        (va["head_mask"] * 110).clip(0, 255),
                    ],
                    axis=-1,
                ).astype(np.uint8)
                row = np.concatenate([rgb_d, delta_rgb, va["strand_map_rgb"], proj_vis], axis=1)
                # Resize each row to uniform width (1536 x 384) for clean multi-view stacking
                row_res = cv2.resize(row, (1536, target_h), interpolation=cv2.INTER_AREA)
                cv2.putText(row_res, f"{vname.upper()} (frizz={va['frizz_metrics']['frizz_score']:.2f})", (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 225, 110), 2, cv2.LINE_AA)
                rows_imgs.append(row_res)

            if rows_imgs:
                stacked = np.concatenate(rows_imgs, axis=0)
                Image.fromarray(stacked).save(out_dir / "diag_multiview_hybrid_groom.png")
                Image.fromarray(stacked).save(out_dir / "diag_hybrid_groom.png")

        extra_meta = {
            "operation": "regenerate",
            "views_used": list(view_analyses.keys()),
            "removed_curves": int(sel_mask.sum()),
            "kept_baseline_curves": int(n_kept),
            "generated_curves": int(n_gen),
            "generated_wrap_collar": int(n_wrap),
            "generated_render_tail": int(n_dense),
            "generated_crown_wisps": int(n_cwisp),
            "generated_guides": int(n_guide),
            "new_component_id": int(new_comp_id),
            "new_component_name": f"generated_{cfg['style_type']}",
            "solved_apex_posed": [round(float(x), 5) for x in apex_np],
            "solved_ctrl_offsets": [[round(float(v), 5) for v in row] for row in model.ctrl_offsets.detach().cpu().numpy()],
            "solved_side_sweep_x": round(float(side_x), 5),
            "hairstyle_research": research_profile,
            "frizz_report": frizz_report,
            "params": cfg,
        }
    else:
        raise ValueError(f"Unsupported hair edit operation '{operation}'. Expected 'remove', 'modify', or 'regenerate'.")

    np.savez_compressed(
        out_dir / "hybrid_strands.npz",
        pts_xyz=kept_pts.astype(np.float32),
        starts=kept_starts.astype(np.int32),
        lens=kept_lens.astype(np.int32),
        groom_group_id=out_gids.astype(np.int32),
        groom_guide=out_guides.astype(np.int32),
        groom_id=out_groom_ids.astype(np.int32),
        groom_component_id=out_comp_ids.astype(np.int32),
        is_generated=out_is_gen.astype(np.int32),
        surface_uv_coordinate=out_uv.astype(np.float32),
    )

    manifest = {
        "bundle_type": "hybrid_metahuman_groom_multiview",
        "selected_components": selected_components,
        "prompt": prompt,
        "reference_image": str(Path(reference_image).resolve()) if reference_image else "",
        "multiview_dir": str(Path(multiview_dir).resolve()) if multiview_dir else "",
        "total_curves": int(len(kept_starts)),
        "total_points": int(len(kept_pts)),
        "loss_history": loss_history,
        **extra_meta,
    }
    (out_dir / "HybridGroomManifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
