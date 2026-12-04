"""Anatomical Eye & Periorbital Texture Synthesizer for MetaHuman (`Eyes_Color.png` & `Eyes_IrisBasecolor.png`).

Transforms Dahlia's default bright yellow-amber MetaHuman iris and stark sclera into the exact
deep mahogany-chestnut / reddish-hazel iris, dilated pupil ratio, crisp dark limbus ring,
warm rosy scleral/canthus periphery, and subtle superior-eyelid ambient occlusion of `test_face/`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
import cv2
import numpy as np
from PIL import Image

from .landmarks_and_masks import linear_to_srgb, srgb_to_linear


def synthesize_matched_eye_maps(
    orig_eyes_color_path: Path,
    orig_iris_color_path: Path | None,
    eye_analysis: dict[str, Any],
    out_maps_dir: Path,
) -> dict[str, str]:
    """Generate 2K `Eyes_Color.png` and `Eyes_IrisBasecolor.png` matched to `test_face/`."""
    out_maps_dir.mkdir(parents=True, exist_ok=True)
    orig_u8 = np.array(Image.open(orig_eyes_color_path).convert("RGB"), dtype=np.uint8)
    H, W, _ = orig_u8.shape
    orig_lin = srgb_to_linear(orig_u8.astype(np.float32) / 255.0)

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    uv_u = (xx + 0.5) / float(W)
    uv_v = (yy + 0.5) / float(H)
    du = uv_u - 0.5
    dv = uv_v - 0.5
    r_uv = np.sqrt(du * du + dv * dv)
    theta = np.arctan2(dv, du)

    # In MetaHuman Eyes_Color.png (verified visually & in materials.py lines 398-404):
    # Outer iris limbus radius in UV space is ~0.148 (center at 0.5, 0.5), default pupil radius is ~0.047 (ratio ~0.318)
    iris_outer_r = 0.148
    orig_pupil_r = 0.0475

    col_meta = eye_analysis["colorimetry_linear"]
    target_pupil_ratio = float(np.clip(col_meta["mean_pupil_to_iris_ratio"], 0.34, 0.47))
    # Account for ~11% corneal refraction magnification in real photos so physical pupil radius isn't over-dilated
    phys_pupil_ratio = target_pupil_ratio * 0.89
    new_pupil_r = iris_outer_r * phys_pupil_ratio

    # Radial warp inside iris (`r_uv < iris_outer_r`) so high-res radial iris fibers compress/expand smoothly around new pupil!
    r_warped = r_uv.copy()
    in_iris = r_uv < iris_outer_r
    r_sub = r_uv[in_iris]
    r_mapped = np.where(
        r_sub <= new_pupil_r,
        r_sub * (orig_pupil_r / max(1e-5, new_pupil_r)),
        orig_pupil_r + (r_sub - new_pupil_r) * ((iris_outer_r - orig_pupil_r) / max(1e-5, iris_outer_r - new_pupil_r)),
    )
    r_warped[in_iris] = r_mapped

    map_x = (0.5 + r_warped * np.cos(theta)) * float(W) - 0.5
    map_y = (0.5 + r_warped * np.sin(theta)) * float(H) - 0.5
    warped_lin = cv2.remap(orig_lin, map_x.astype(np.float32), map_y.astype(np.float32), interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT101)

    # Extract detailed fiber luminance modulation from warped iris stroma
    lum = 0.2126 * warped_lin[:, :, 0] + 0.7152 * warped_lin[:, :, 1] + 0.0722 * warped_lin[:, :, 2]
    stroma_band = (r_uv >= new_pupil_r * 1.08) & (r_uv <= iris_outer_r * 0.88)
    mean_lum = float(np.median(lum[stroma_band])) if np.any(stroma_band) else 0.12
    fiber_mod = np.clip(lum / max(1e-4, mean_lum), 0.25, 2.35)
    # Enhance radial crypt & collarette micro-contrast
    fiber_detail = fiber_mod ** 1.18

    # Target iris colors calibrated for Cycles Random Walk SSS + corneal refraction (deep rich mahogany-chestnut matching test_face!)
    raw_stroma = np.array(col_meta["iris_stroma_rgb"], dtype=np.float32)
    # Normalize chromaticity to deep physically plausible iris reflectance (~0.088 linear red, ~0.021 green, ~0.016 blue)
    r_ref = max(1e-4, float(raw_stroma[0]))
    stroma_rgb = np.array([
        0.092,
        0.092 * float(np.clip(raw_stroma[1] / r_ref, 0.16, 0.34)),
        0.092 * float(np.clip(raw_stroma[2] / r_ref, 0.12, 0.28)),
    ], dtype=np.float32)
    collarette_rgb = stroma_rgb * np.array([1.48, 1.35, 1.25], dtype=np.float32)
    limbus_rgb = np.array([0.015, 0.005, 0.004], dtype=np.float32)

    # Normalized iris radial coordinate t in [0, 1] from pupil border to outer limbus
    t_iris = np.clip((r_uv - new_pupil_r) / max(1e-5, iris_outer_r - new_pupil_r), 0.0, 1.0)
    # Collarette warm ring peaks around t ~ 0.28
    collarette_w = np.exp(-((t_iris - 0.28) ** 2) / (2.0 * 0.14 ** 2))[..., None]
    limbus_w = np.clip((t_iris - 0.72) / 0.28, 0.0, 1.0)[..., None] ** 1.6

    base_iris_rgb = stroma_rgb[None, None, :] * (1.0 - 0.45 * collarette_w) + collarette_rgb[None, None, :] * (0.65 * collarette_w)
    recolored_iris = base_iris_rgb * fiber_detail[..., None]
    recolored_iris = recolored_iris * (1.0 - limbus_w) + (limbus_rgb[None, None, :] * np.clip(fiber_mod[..., None], 0.3, 1.2)) * limbus_w

    # Crisp dark pupil core with ultra-soft 2px sphincter transition
    pupil_alpha = np.clip((r_uv - new_pupil_r * 0.96) / (new_pupil_r * 0.09), 0.0, 1.0)[..., None]
    pupil_core_rgb = np.array([0.0025, 0.0020, 0.0022], dtype=np.float32)[None, None, :]
    recolored_iris = pupil_core_rgb * (1.0 - pupil_alpha) + recolored_iris * pupil_alpha

    # Sclera & vascular warm rose tinting (avoiding stark blue-white CG eyeballs)
    # Blend iris smoothly into sclera across limbus transition [0.134 .. 0.154]
    iris_blend = (1.0 - np.clip((r_uv - 0.135) / 0.019, 0.0, 1.0))[..., None]
    iris_blend = iris_blend * iris_blend * (3.0 - 2.0 * iris_blend)

    # Warm rosy-ivory sclera modulation matching test_face's warm vascular eye corners
    sclera_lin = warped_lin.copy()
    sclera_tint = np.array([0.96, 0.86, 0.84], dtype=np.float32)[None, None, :]
    # Increase warm rose vascularity slightly toward medial/lateral periphery (`r_uv > 0.20`)
    periph_w = np.clip((r_uv - 0.17) / 0.22, 0.0, 1.0)[..., None]
    vascular_tint = np.array([0.94, 0.74, 0.72], dtype=np.float32)[None, None, :]
    sclera_toned = sclera_lin * (sclera_tint * (1.0 - 0.42 * periph_w) + vascular_tint * (0.42 * periph_w))

    # Subtle upper-eyelid ambient occlusion across upper portion of front eye UV (`dv < -0.02`, since row 0 is top of UV!)
    # Gives the calm, grounded, slightly heavy-lidded gaze depth of test_face/!
    upper_ao = 1.0 - 0.26 * np.clip((-dv - 0.015) / 0.14, 0.0, 1.0) * np.exp(-((r_uv / 0.24) ** 2))
    combined_lin = (recolored_iris * iris_blend + sclera_toned * (1.0 - iris_blend)) * upper_ao[..., None]

    out_eyes_color = out_maps_dir / "Eyes_Color.png"
    out_u8 = (linear_to_srgb(combined_lin) * 255.0).clip(0, 255).astype(np.uint8)
    Image.fromarray(out_u8).save(out_eyes_color)

    saved = {"Eyes_Color": str(out_eyes_color)}

    if orig_iris_color_path is not None and orig_iris_color_path.is_file():
        # Also update standalone Eyes_IrisBasecolor.png if present
        iu8 = np.array(Image.open(orig_iris_color_path).convert("RGB"), dtype=np.uint8)
        ilin = srgb_to_linear(iu8.astype(np.float32) / 255.0)
        ilum = 0.2126 * ilin[:, :, 0] + 0.7152 * ilin[:, :, 1] + 0.0722 * ilin[:, :, 2]
        imed = float(np.median(ilum[ilum > 0.02])) if np.any(ilum > 0.02) else 0.12
        imod = np.clip(ilum / max(1e-4, imed), 0.2, 2.4) ** 1.15
        ih, iw, _ = iu8.shape
        iyy, ixx = np.mgrid[0:ih, 0:iw].astype(np.float32)
        ir = np.sqrt(((ixx + 0.5) / iw - 0.5) ** 2 + ((iyy + 0.5) / ih - 0.5) ** 2) * 2.0
        icoll = np.exp(-((ir - 0.36) ** 2) / (2.0 * 0.16 ** 2))[..., None]
        ilim = np.clip((ir - 0.75) / 0.25, 0.0, 1.0)[..., None] ** 1.5
        inew = (stroma_rgb * (1.0 - 0.4 * icoll) + collarette_rgb * (0.6 * icoll)) * imod[..., None]
        inew = inew * (1.0 - ilim) + limbus_rgb * ilim
        ipup = np.clip((ir - phys_pupil_ratio * 0.95) / 0.04, 0.0, 1.0)[..., None]
        inew = pupil_core_rgb * (1.0 - ipup) + inew * ipup
        out_iris = out_maps_dir / "Eyes_IrisBasecolor.png"
        Image.fromarray((linear_to_srgb(inew) * 255.0).clip(0, 255).astype(np.uint8)).save(out_iris)
        saved["Eyes_IrisBasecolor"] = str(out_iris)

    return saved
