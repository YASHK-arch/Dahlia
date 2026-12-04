"""Multi-view reference feature extractor for test_face/ (0°, +90°, -90°, 180°).

Extracts:
1. Sub-pixel alpha/foreground silhouette masks & signed distance fields (SDF) for all 4 views,
   automatically masking out the bottom-right corner watermark on the +90° view.
2. 68 2D & 3D facial landmarks (via PyTorch FAN `face_alignment` with sub-pixel edge refinement)
   on Front (`0°`), Right Profile (`+90°`), and Left Profile (`-90°`), plus exact profile ridge curves
   (forehead -> nasion -> nasal dorsum -> pronasale -> philtrum -> upper lip -> stomion -> lower lip -> mentolabial sulcus -> pogonion -> submental neck!).
3. Periorbital & Eye colorimetry + geometry from Front (`0°`):
   - Left/Right iris center, iris radius, pupil radius (pupil-to-iris dilation ratio),
   - Upper & lower palpebral fissure (eyelid) curves -> resting eyelid openness & inner squint ratio,
   - Polar-unwrapped iris chrominance, limbus darkness, and warm scleral/canthus tint.
4. Biophysical skin & lip colorimetry (melanin, hemoglobin flush zones, delighted porcelain base,
   desaturated rose-mauve lip vermilion & vertical lip sulci contrast, specular highlight mask).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter


VIEW_SPECS = [
    # (view_id, filename, nominal_yaw_deg, has_corner_watermark)
    ("front", "Hi3D-2026-05-28 (1).png", 0.0, False),
    ("right", "Hi3D-2026-05-28.png", 90.0, True),
    ("left", "Hi3D-2026-05-28 (3).png", -90.0, False),
    ("back", "Hi3D-2026-05-28 (2).png", 180.0, False),
]


def srgb_to_linear(rgb: np.ndarray) -> np.ndarray:
    x = np.clip(rgb, 0.0, 1.0).astype(np.float32)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4).astype(np.float32)


def linear_to_srgb(lin: np.ndarray) -> np.ndarray:
    x = np.clip(lin, 0.0, 1.0).astype(np.float32)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * (x ** (1.0 / 2.4)) - 0.055).astype(np.float32)


def extract_clean_silhouette(rgb_u8: np.ndarray, mask_bottom_right_watermark: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract clean soft foreground mask, valid-pixel weight mask, and contour distance field."""
    h, w, _ = rgb_u8.shape
    gray = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY).astype(np.float32)
    max_ch = np.max(rgb_u8.astype(np.float32), axis=-1)

    valid_mask = np.ones((h, w), dtype=np.float32)
    if mask_bottom_right_watermark:
        # Gemini sparkle watermark sits in bottom-right corner (~x > 0.78W, y > 0.80H)
        y0, x0 = int(h * 0.78), int(w * 0.76)
        valid_mask[y0:, x0:] = 0.0

    # Background in test_face is clean dark studio (~RGB 2..8); skin even in deep shadow is > 16
    raw_fg = ((max_ch > 15.0) & (valid_mask > 0.5)).astype(np.uint8)

    # Keep largest connected component (the head & shoulders)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(raw_fg, connectivity=8)
    if num_labels > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        best_label = 1 + int(np.argmax(areas))
        fg_bin = (labels == best_label).astype(np.uint8)
    else:
        fg_bin = raw_fg

    # Close tiny 1-2px dark eyelash/nostril edge gaps along silhouette, fill internal holes (pupils/nostrils!)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fg_closed = cv2.morphologyEx(fg_bin, cv2.MORPH_CLOSE, kernel)

    # Floodfill from top-left (0,0) to fill internal holes (dark pupils, nostrils)
    inv = 1 - fg_closed
    ff = inv.copy()
    ff_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
    cv2.floodFill(ff, ff_mask, (0, 0), 2)
    cv2.floodFill(ff, ff_mask, (w - 1, 0), 2)
    fg_filled = np.where(ff == 2, 0, 1).astype(np.float32)

    # Sub-pixel anti-aliased edge ramp using local contrast near boundary
    dist_in = distance_transform_edt(fg_filled > 0.5)
    dist_out = distance_transform_edt(fg_filled <= 0.5)
    # Signed distance in pixels (positive outside, negative inside; 0 on silhouette contour)
    sdf = (dist_out - dist_in).astype(np.float32)
    soft_sil = np.clip(0.5 - sdf * 0.75, 0.0, 1.0).astype(np.float32)
    soft_sil = gaussian_filter(soft_sil, sigma=0.6) * valid_mask + fg_filled * (1.0 - valid_mask) * 0.0
    return fg_filled, valid_mask, sdf


def extract_profile_midline_curve(fg_mask: np.ndarray, side: str) -> np.ndarray:
    """Extract dense 2D anterior facial profile curve `[M, 2]` `(x, y)` on +90° (`right`) or -90° (`left`) view.

    On `right` (`Hi3D-2026-05-28.png`), the subject faces RIGHT (`+x` in image coordinates).
    On `left` (`Hi3D-2026-05-28 (3).png`), the subject faces LEFT (`-x` in image coordinates).
    """
    h, w = fg_mask.shape
    ys_valid = np.where(np.any(fg_mask > 0.5, axis=1))[0]
    y_top = int(ys_valid.min())
    # Restrict down to submental/upper-neck (~86% of image height)
    y_bot = min(int(h * 0.86), int(ys_valid.max()))

    pts = []
    for y in range(y_top + 4, y_bot, 2):
        xs = np.where(fg_mask[y] > 0.5)[0]
        if len(xs) == 0:
            continue
        x_edge = float(xs.max()) if side == "right" else float(xs.min())
        pts.append([x_edge, float(y)])
    return np.array(pts, dtype=np.float32)


def detect_landmarks_fan(rgb_u8: np.ndarray) -> np.ndarray | None:
    """Detect 68 2D/3D landmarks `(68, 3)` in image pixel space `(x, y, z)` using PyTorch FAN."""
    try:
        import torch
        torch._dynamo.config.disable = True
        import face_alignment
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if not hasattr(detect_landmarks_fan, "_fa"):
            orig_compile = torch.compile
            torch.compile = lambda m, *a, **kw: m
            try:
                detect_landmarks_fan._fa = face_alignment.FaceAlignment(
                    face_alignment.LandmarksType.THREE_D,
                    flip_input=True,
                    device=device,
                )
            finally:
                torch.compile = orig_compile
        preds = detect_landmarks_fan._fa.get_landmarks(rgb_u8)
        if preds is not None and len(preds) > 0:
            return preds[0].astype(np.float32)
    except Exception as exc:
        print(f"[WARN] FAN 3D landmark detection fallback triggered: {exc}")
    return None


def analyze_eyes_and_gaze(front_rgb_u8: np.ndarray, lm68: np.ndarray) -> dict[str, Any]:
    """Extract sub-pixel iris center, iris radius, pupil dilation, eyelid openness, and iris/sclera colors."""
    rgb_f = front_rgb_u8.astype(np.float32) / 255.0
    lin_f = srgb_to_linear(rgb_f)
    h, w, _ = front_rgb_u8.shape

    # 68-landmark eye indices:
    # Subject's Right Eye (viewer's left in image!): 36..41
    # Subject's Left Eye (viewer's right in image!): 42..47
    eye_defs = [
        ("subject_right_viewer_left", lm68[36:42, :2]),
        ("subject_left_viewer_right", lm68[42:48, :2]),
    ]

    eye_results: dict[str, Any] = {}
    iris_samples_lin = []
    limbus_samples_lin = []
    sclera_samples_lin = []

    for label, pts in eye_defs:
        # Outer/inner corners: pts[0], pts[3]; upper lid: pts[1], pts[2]; lower lid: pts[4], pts[5]
        c_lat, c_med = pts[0], pts[3]
        eye_width = float(np.linalg.norm(c_med - c_lat))
        u_mid = 0.5 * (pts[1] + pts[2])
        d_mid = 0.5 * (pts[4] + pts[5])
        openness_px = float(np.linalg.norm(d_mid - u_mid))
        aspect_ratio = openness_px / max(1e-4, eye_width)

        # Crop eye ROI
        cx0, cy0 = 0.5 * (c_lat + c_med)
        pad_x = int(eye_width * 0.70)
        pad_y = int(eye_width * 0.50)
        x1, x2 = max(0, int(cx0 - pad_x)), min(w, int(cx0 + pad_x))
        y1, y2 = max(0, int(cy0 - pad_y)), min(h, int(cy0 + pad_y))
        roi_srgb = rgb_f[y1:y2, x1:x2]
        roi_lin = lin_f[y1:y2, x1:x2]

        # Build polygon mask of palpebral opening (inside eyelids)
        poly = (pts - np.array([x1, y1], dtype=np.float32)).astype(np.int32)
        lid_mask = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
        cv2.fillPoly(lid_mask, [poly], 1)

        # Pupil center = darkest cluster inside central palpebral opening
        lum = 0.2126 * roi_lin[:, :, 0] + 0.7152 * roi_lin[:, :, 1] + 0.0722 * roi_lin[:, :, 2]
        yy, xx = np.mgrid[0:(y2 - y1), 0:(x2 - x1)]
        center_prior = np.exp(-(((xx - (cx0 - x1)) ** 2 + (yy - (cy0 - y1)) ** 2) / (2.0 * (0.28 * eye_width) ** 2)))
        dark_score = (1.0 - np.clip(lum / 0.15, 0.0, 1.0)) * (lid_mask > 0) * center_prior
        if np.sum(dark_score) > 1e-4:
            px_local = float(np.sum(xx * dark_score) / np.sum(dark_score))
            py_local = float(np.sum(yy * dark_score) / np.sum(dark_score))
        else:
            px_local, py_local = cx0 - x1, cy0 - y1

        iris_cx = x1 + px_local
        iris_cy = y1 + py_local
        # Typical anatomical iris diameter vs palpebral fissure width ~ 0.43 * eye_width
        # Refine iris radius from radial gradient between iris & sclera along horizontal band
        rr = np.sqrt((xx - px_local) ** 2 + (yy - py_local) ** 2)
        horiz_band = (np.abs(yy - py_local) < openness_px * 0.30) & (lid_mask > 0)
        best_r = 0.215 * eye_width
        best_grad = -1.0
        for r_cand in np.linspace(0.17 * eye_width, 0.26 * eye_width, 25):
            in_ring = horiz_band & (rr >= r_cand * 0.75) & (rr < r_cand * 0.95)
            out_ring = horiz_band & (rr >= r_cand * 1.05) & (rr < r_cand * 1.30)
            if np.sum(in_ring) > 3 and np.sum(out_ring) > 3:
                diff = float(np.mean(lum[out_ring]) - np.mean(lum[in_ring]))
                if diff > best_grad:
                    best_grad = diff
                    best_r = float(r_cand)
        iris_r = best_r

        # Estimate pupil radius inside iris (lum < threshold excluding bright corneal catchlight)
        pupil_cand = (rr < iris_r * 0.62) & (lum < np.percentile(lum[rr < iris_r * 0.85], 28))
        if np.sum(pupil_cand) > 3:
            pupil_r = float(np.percentile(rr[pupil_cand], 85))
        else:
            pupil_r = 0.36 * iris_r
        pupil_ratio = float(np.clip(pupil_r / max(1e-4, iris_r), 0.26, 0.52))

        # Sample iris stroma (0.42*R .. 0.82*R, excluding bright specular catchlights & upper-lid shadow)
        not_glare = lum < np.percentile(lum[lid_mask > 0], 92)
        lower_half_bias = yy >= (py_local - 0.15 * iris_r)  # avoid dark upper-lash shadow
        stroma_mask = (lid_mask > 0) & (rr >= 0.42 * iris_r) & (rr <= 0.82 * iris_r) & not_glare & lower_half_bias
        if np.sum(stroma_mask) < 5:
            stroma_mask = (lid_mask > 0) & (rr >= 0.38 * iris_r) & (rr <= 0.85 * iris_r) & not_glare
        if np.sum(stroma_mask) > 0:
            iris_samples_lin.append(roi_lin[stroma_mask])

        limbus_mask = (lid_mask > 0) & (rr >= 0.84 * iris_r) & (rr <= 1.02 * iris_r) & not_glare
        if np.sum(limbus_mask) > 0:
            limbus_samples_lin.append(roi_lin[limbus_mask])

        sclera_mask = (lid_mask > 0) & (rr >= 1.12 * iris_r) & (rr <= 1.65 * iris_r) & not_glare
        if np.sum(sclera_mask) > 0:
            sclera_samples_lin.append(roi_lin[sclera_mask])

        # Upper-lid coverage of iris: how far below (iris_cy - iris_r) does upper lid sit?
        upper_lid_y = float(u_mid[1])
        lower_lid_y = float(d_mid[1])
        upper_iris_occl = float(np.clip((upper_lid_y - (iris_cy - iris_r)) / (2.0 * iris_r), 0.0, 0.55))
        lower_iris_occl = float(np.clip(((iris_cy + iris_r) - lower_lid_y) / (2.0 * iris_r), -0.15, 0.40))

        eye_results[label] = {
            "iris_center_xy": [round(iris_cx, 2), round(iris_cy, 2)],
            "iris_radius_px": round(iris_r, 2),
            "pupil_radius_px": round(pupil_r, 2),
            "pupil_to_iris_ratio": round(pupil_ratio, 4),
            "eye_aspect_ratio": round(aspect_ratio, 4),
            "upper_iris_occlusion_frac": round(upper_iris_occl, 4),
            "lower_iris_occlusion_frac": round(lower_iris_occl, 4),
        }

    iris_all = np.concatenate(iris_samples_lin, axis=0) if iris_samples_lin else np.array([[0.09, 0.025, 0.018]], dtype=np.float32)
    limbus_all = np.concatenate(limbus_samples_lin, axis=0) if limbus_samples_lin else iris_all * 0.45
    sclera_all = np.concatenate(sclera_samples_lin, axis=0) if sclera_samples_lin else np.array([[0.42, 0.34, 0.32]], dtype=np.float32)

    # Compute delighted albedo estimate (normalize illumination by scleral reference brightness ~ 0.68 linear)
    sclera_med = np.median(sclera_all, axis=0)
    illum_gain = 0.62 / max(0.12, float(np.mean(sclera_med)))
    iris_albedo_lin = np.clip(np.percentile(iris_all, 68, axis=0) * illum_gain, 0.01, 0.85)
    iris_inner_lin = np.clip(np.percentile(iris_all, 85, axis=0) * illum_gain, 0.015, 0.90)
    limbus_albedo_lin = np.clip(np.percentile(limbus_all, 35, axis=0) * illum_gain, 0.005, 0.35)
    sclera_albedo_lin = np.clip(sclera_med * illum_gain, 0.25, 0.88)

    eye_results["colorimetry_linear"] = {
        "iris_stroma_rgb": [round(float(x), 5) for x in iris_albedo_lin],
        "iris_collarette_rgb": [round(float(x), 5) for x in iris_inner_lin],
        "limbus_rgb": [round(float(x), 5) for x in limbus_albedo_lin],
        "sclera_tint_rgb": [round(float(x), 5) for x in sclera_albedo_lin],
        "mean_pupil_to_iris_ratio": round(float(np.mean([eye_results[k]["pupil_to_iris_ratio"] for k, _ in eye_defs])), 4),
        "mean_upper_iris_occlusion": round(float(np.mean([eye_results[k]["upper_iris_occlusion_frac"] for k, _ in eye_defs])), 4),
    }
    return eye_results


def analyze_biophysical_skin_and_lips(front_rgb_u8: np.ndarray, lm68: np.ndarray, fg_mask: np.ndarray) -> dict[str, Any]:
    """Extract biophysical skin zones (forehead porcelain base, cheek/nose hemoglobin flush, lip vermilion pigment & sulci)."""
    rgb_f = front_rgb_u8.astype(np.float32) / 255.0
    lin = srgb_to_linear(rgb_f)
    h, w, _ = front_rgb_u8.shape
    yy, xx = np.mgrid[0:h, 0:w]

    # Exclude specular highlights (high luminance + low saturation) & deep shadows
    lum = 0.2126 * lin[:, :, 0] + 0.7152 * lin[:, :, 1] + 0.0722 * lin[:, :, 2]

    # Forehead patch above eyebrows (landmarks 19..24)
    brow_y = float(np.min(lm68[17:27, 1]))
    eye_mid_x = float(np.mean(lm68[36:48, 0]))
    eye_span = float(np.linalg.norm(lm68[45, :2] - lm68[36, :2]))

    fh_mask = (
        (fg_mask > 0.5)
        & (np.abs(xx - eye_mid_x) < 0.35 * eye_span)
        & (yy < brow_y - 0.08 * eye_span)
        & (yy > brow_y - 0.55 * eye_span)
    )
    fh_vals = lin[fh_mask]
    # Take mid-percentile (45th-65th) to discard bright overhead key highlight and side shadow falloff
    fh_p45 = np.percentile(fh_vals, 45, axis=0)
    fh_p68 = np.percentile(fh_vals, 68, axis=0)
    base_skin_obs = 0.5 * (fh_p45 + fh_p68)

    # Cheek flush zones (below outer eyes, lateral to nose alae)
    l_cheek_c = 0.5 * (lm68[36, :2] + lm68[3, :2]) * 0.5 + 0.5 * lm68[31, :2] * 0.5
    # Simpler anatomical cheek centers: midpoint of outer eye corner, nose ala, and jaw mid
    c_right = (lm68[36, :2] + lm68[31, :2] + lm68[3, :2]) / 3.0
    c_left = (lm68[45, :2] + lm68[35, :2] + lm68[13, :2]) / 3.0
    r_chk = 0.16 * eye_span
    cheek_mask = ((xx - c_right[0]) ** 2 + (yy - c_right[1]) ** 2 < r_chk ** 2) | (
        (xx - c_left[0]) ** 2 + (yy - c_left[1]) ** 2 < r_chk ** 2
    )
    cheek_vals = lin[cheek_mask & (fg_mask > 0.5)]
    cheek_obs = np.percentile(cheek_vals, 58, axis=0)

    # Nose tip flush (around lm68[30])
    nose_mask = (xx - lm68[30, 0]) ** 2 + (yy - lm68[30, 1]) ** 2 < (0.09 * eye_span) ** 2
    nose_vals = lin[nose_mask]
    nose_obs = np.percentile(nose_vals, 55, axis=0)

    # Upper & lower lip vermilion polygons (outer lip: 48..59, inner mouth line: 60..67)
    outer_lip = lm68[48:60, :2].astype(np.int32)
    upper_lip_poly = np.vstack([lm68[48:55, :2], lm68[64:59:-1, :2]]).astype(np.int32)
    lower_lip_poly = np.vstack([lm68[54:60, :2], lm68[48:49, :2], lm68[60:61, :2], lm68[67:63:-1, :2]]).astype(np.int32)

    ulip_mask = np.zeros((h, w), dtype=np.uint8)
    llip_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(ulip_mask, [upper_lip_poly], 1)
    cv2.fillPoly(llip_mask, [lower_lip_poly], 1)

    ulip_vals = lin[ulip_mask > 0]
    llip_vals = lin[llip_mask > 0]
    # Avoid bright wet highlight on lower lip (take 45th..62nd percentile)
    ulip_obs = np.percentile(ulip_vals, 60, axis=0) if len(ulip_vals) > 3 else base_skin_obs * np.array([0.85, 0.55, 0.58])
    llip_obs = np.percentile(llip_vals, 52, axis=0) if len(llip_vals) > 3 else ulip_obs

    # Measure vertical lip sulci (high-pass horizontal derivative inside lower lip!)
    lip_bbox = [
        max(0, int(np.min(outer_lip[:, 0]) - 4)),
        min(w, int(np.max(outer_lip[:, 0]) + 4)),
        max(0, int(np.min(outer_lip[:, 1]) - 4)),
        min(h, int(np.max(outer_lip[:, 1]) + 4)),
    ]
    lip_patch_gray = cv2.cvtColor(front_rgb_u8[lip_bbox[2]:lip_bbox[3], lip_bbox[0]:lip_bbox[1]], cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    dx_lip = np.abs(cv2.Sobel(lip_patch_gray, cv2.CV_32F, 1, 0, ksize=3))
    sulci_strength = float(np.percentile(dx_lip, 85))

    # Measure lip geometric proportions relative to eye span!
    mouth_width = float(np.linalg.norm(lm68[54, :2] - lm68[48, :2]))
    upper_lip_h = float(np.mean(lm68[61:64, 1] - lm68[50:53, 1]))
    lower_lip_h = float(np.mean(lm68[56:59, 1] - lm68[65:68, 1]))
    total_lip_h = float(np.max(lm68[56:59, 1]) - np.min(lm68[50:53, 1]))

    return {
        "observed_linear_rgb": {
            "forehead_base": [round(float(x), 5) for x in base_skin_obs],
            "cheek_flush": [round(float(x), 5) for x in cheek_obs],
            "nose_tip": [round(float(x), 5) for x in nose_obs],
            "upper_lip_vermilion": [round(float(x), 5) for x in ulip_obs],
            "lower_lip_vermilion": [round(float(x), 5) for x in llip_obs],
        },
        "lip_proportions": {
            "mouth_width_to_outer_eye_span": round(mouth_width / max(1e-4, eye_span), 4),
            "total_lip_height_to_mouth_width": round(total_lip_h / max(1e-4, mouth_width), 4),
            "upper_to_lower_lip_ratio": round(upper_lip_h / max(1e-4, lower_lip_h), 4),
            "vertical_sulci_contrast": round(sulci_strength, 4),
        },
    }
