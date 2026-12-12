"""Multi-View Reference Image Manager & Reference Frizz Estimator for Stage 4B Hybrid Hair Pipeline.

Manages 4-view (`front`, `back`, `left`, `right`) reference image bundles aligned to calibrated
Blender cameras, computes reference-image hair frizz metrics (boundary wispiness + Gabor
orientation dispersion), and builds a clean 2x2 visual reference summary sheet.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


CANONICAL_VIEWS: tuple[str, ...] = ("front", "back", "left", "right")


def load_multiview_spec(
    multiview_dir: Path | None = None,
    front_image: Path | None = None,
    back_image: Path | None = None,
    left_image: Path | None = None,
    right_image: Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Resolve available multi-view reference images and calibrated camera metadata."""
    specs: dict[str, dict[str, Any]] = {}

    if multiview_dir is not None and multiview_dir.is_dir():
        cam_json = multiview_dir / "multiview_cameras.json"
        if cam_json.is_file():
            raw = json.loads(cam_json.read_text(encoding="utf-8"))
            for vname, vdata in raw.items():
                if vname not in CANONICAL_VIEWS:
                    continue
                img_p = Path(vdata.get("image", multiview_dir / f"{vname}.png"))
                if not img_p.is_file():
                    # Try sibling png/jpg in multiview_dir
                    for ext in (".png", ".jpg", ".jpeg", ".webp"):
                        cand = multiview_dir / f"{vname}{ext}"
                        if cand.is_file():
                            img_p = cand
                            break
                if img_p.is_file():
                    entry = dict(vdata)
                    entry["image"] = str(img_p.resolve())
                    specs[vname] = entry
        else:
            for vname in CANONICAL_VIEWS:
                for ext in (".png", ".jpg", ".jpeg", ".webp"):
                    cand = multiview_dir / f"{vname}{ext}"
                    if cand.is_file():
                        specs[vname] = {"image": str(cand.resolve()), "weight": 1.0 if vname == "front" else 0.85}
                        break

    explicit = {
        "front": front_image,
        "back": back_image,
        "left": left_image,
        "right": right_image,
    }
    for vname, p in explicit.items():
        if p is not None and Path(p).is_file():
            entry = specs.get(vname, {"weight": 1.0 if vname == "front" else 0.85})
            entry["image"] = str(Path(p).resolve())
            specs[vname] = entry

    return specs


def estimate_image_hair_frizz(
    rgb_u8: np.ndarray,
    hair_mask: np.ndarray,
    orient_rad: np.ndarray,
    conf_map: np.ndarray,
) -> dict[str, float]:
    """Measure hair frizz & micro-texture directly from a reference image's silhouette halo & Gabor dispersion.

    Returns normalized scores in `[0.0, 1.0]`:
      - `boundary_wisp_score`: high-frequency stray/flyaway hair energy around the hair silhouette edge
      - `orientation_dispersion`: local circular variance of Gabor strand tangents inside the hair mass
      - `texture_contrast`: micro-strand high-pass luminance detail breaking up smooth specular ribbons
      - `frizz_score`: calibrated combined frizz index `[0.0 .. 1.0]`
    """
    hm = (hair_mask > 0.45).astype(np.uint8)
    area = float(hm.sum())
    if area < 80.0:
        return {
            "boundary_wisp_score": 0.45,
            "orientation_dispersion": 0.45,
            "texture_contrast": 0.45,
            "frizz_score": 0.50,
        }

    gray = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0

    # 1. Boundary wisp / flyaway halo energy: inspect 11px band around hair contour for fine wispy gradients
    dil = cv2.dilate(hm, np.ones((11, 11), np.uint8))
    ero = cv2.erode(hm, np.ones((5, 5), np.uint8))
    halo = (dil > 0) & (ero == 0)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(gx * gx + gy * gy + 1e-8)

    # Also measure contour jaggedness (perimeter^2 / (4*pi*area))
    contours, _ = cv2.findContours(hm * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    perim = sum(cv2.arcLength(c, True) for c in contours)
    iso_ratio = (perim * perim) / max(4.0 * math.pi * area, 1.0)
    halo_energy = float(np.percentile(grad_mag[halo], 75)) if np.any(halo) else 0.12
    boundary_wisp = float(np.clip((halo_energy / 0.32) * 0.60 + np.clip((iso_ratio - 1.6) / 6.0, 0.0, 1.0) * 0.40, 0.10, 1.0))

    # 2. Local Gabor orientation dispersion (circular variance of doubled angle 2*theta in 9x9 window)
    c2 = np.cos(2.0 * orient_rad).astype(np.float32) * conf_map
    s2 = np.sin(2.0 * orient_rad).astype(np.float32) * conf_map
    w_sum = cv2.blur(conf_map.astype(np.float32), (9, 9)) + 1e-5
    r_bar = np.sqrt((cv2.blur(c2, (9, 9)) / w_sum) ** 2 + (cv2.blur(s2, (9, 9)) / w_sum) ** 2)
    circ_var = np.clip(1.0 - r_bar, 0.0, 1.0)
    interior = (ero > 0) & (conf_map > 0.15)
    orient_disp = float(np.median(circ_var[interior])) if int(interior.sum()) > 50 else 0.42
    orient_disp = float(np.clip(orient_disp * 1.45, 0.12, 1.0))

    # 3. High-pass micro-strand texture detail inside hair interior (distinguishes fine frizzy fibers from smooth CG!)
    blur_g = cv2.GaussianBlur(gray, (7, 7), 0)
    hp = np.abs(gray - blur_g)
    tex_c = float(np.percentile(hp[interior], 80) / 0.095) if int(interior.sum()) > 50 else 0.45
    tex_c = float(np.clip(tex_c, 0.12, 1.0))

    frizz_score = float(np.clip(0.38 * boundary_wisp + 0.34 * orient_disp + 0.28 * tex_c, 0.15, 1.0))
    return {
        "boundary_wisp_score": round(boundary_wisp, 4),
        "orientation_dispersion": round(orient_disp, 4),
        "texture_contrast": round(tex_c, 4),
        "frizz_score": round(frizz_score, 4),
    }


def estimate_baseline_groom_frizz(
    pts_xyz: np.ndarray,
    starts: np.ndarray,
    lens: np.ndarray,
    keep_mask: np.ndarray,
) -> dict[str, float]:
    """Measure the actual 3D micro-kink / frizz energy of the imported MetaHuman baseline groom."""
    idx = np.where(keep_mask & (lens >= 5))[0]
    if len(idx) == 0:
        return {"baseline_kink_mm": 0.65, "baseline_frizz_score": 0.55}

    step = max(1, len(idx) // 3000)
    kink_vals: list[float] = []
    for ci in idx[::step]:
        s = int(starts[ci])
        l = int(lens[ci])
        p = pts_xyz[s : s + l]
        # 2nd discrete difference magnitude measures organic micro-kink / frizz along strand
        d2 = p[2:] - 2.0 * p[1:-1] + p[:-2]
        rms_mm = float(np.sqrt(np.mean(np.sum(d2 * d2, axis=-1)))) * 1000.0
        kink_vals.append(rms_mm)

    med_kink = float(np.median(kink_vals)) if kink_vals else 0.65
    p85_kink = float(np.percentile(kink_vals, 85)) if kink_vals else 1.25
    # Map realistic MetaHuman groom kink (~0.3mm sleek -> ~1.6mm textured/frizzy) into [0.25 .. 1.0]
    score = float(np.clip((med_kink / 1.45) * 0.55 + (p85_kink / 2.60) * 0.45, 0.25, 1.0))
    return {
        "baseline_kink_med_mm": round(med_kink, 4),
        "baseline_kink_p85_mm": round(p85_kink, 4),
        "baseline_frizz_score": round(score, 4),
    }


def save_multiview_reference_sheet(
    view_analyses: dict[str, dict[str, Any]],
    frizz_report: dict[str, Any],
    out_path: Path,
    tile_size: int = 448,
) -> Path:
    """Create a 2x2 labeled summary sheet of the 4 reference views (Front, Back, Left, Right) + measured frizz."""
    order = [v for v in CANONICAL_VIEWS if v in view_analyses]
    header_h = 44
    footer_h = 42
    cols = 2
    rows = max(1, math.ceil(len(order) / cols))
    canvas = Image.new("RGB", (cols * tile_size, header_h + rows * tile_size + footer_h), (18, 20, 26))
    draw = ImageDraw.Draw(canvas)

    try:
        font_h = ImageFont.truetype("arialbd.ttf", 18)
        font_b = ImageFont.truetype("arialbd.ttf", 13)
        font_s = ImageFont.truetype("arial.ttf", 12)
    except Exception:
        font_h = font_b = font_s = ImageFont.load_default()

    draw.rectangle([(0, 0), (canvas.width, header_h)], fill=(26, 30, 40))
    draw.text(
        (14, 11),
        f"Stage 4B Multi-View Reference Sheet ({len(order)} Views: {', '.join(v.upper() for v in order)})",
        fill=(242, 246, 255),
        font=font_h,
    )

    for i, vname in enumerate(order):
        r, c = i // cols, i % cols
        ox, oy = c * tile_size, header_h + r * tile_size
        rgb = view_analyses[vname]["rgb"]
        im = Image.fromarray(rgb)
        im.thumbnail((tile_size, tile_size), Image.Resampling.LANCZOS)
        px = ox + (tile_size - im.width) // 2
        py = oy + (tile_size - im.height) // 2
        canvas.paste(im, (px, py))
        fm = view_analyses[vname].get("frizz_metrics", {})
        badge = f"{vname.upper()} | frizz={fm.get('frizz_score', 0.0):.2f} wisp={fm.get('boundary_wisp_score', 0.0):.2f}"
        draw.rectangle([(ox + 8, oy + 8), (ox + 260, oy + 30)], fill=(15, 18, 24))
        draw.text((ox + 14, oy + 12), badge, fill=(255, 220, 120), font=font_b)
        draw.rectangle([(ox, oy), (ox + tile_size - 1, oy + tile_size - 1)], outline=(60, 66, 80), width=1)

    fy = header_h + rows * tile_size
    draw.rectangle([(0, fy), (canvas.width, canvas.height)], fill=(22, 25, 33))
    draw.text(
        (14, fy + 13),
        f"Inherited Hair Frizz Level: {frizz_report.get('effective_frizz_level', 0.0):.3f} "
        f"(Ref Avg={frizz_report.get('reference_frizz_avg', 0.0):.3f}, "
        f"MetaHuman Baseline={frizz_report.get('baseline_frizz_score', 0.0):.3f}, "
        f"Flyaway Ratio={frizz_report.get('effective_flyaway_ratio', 0.0)*100:.1f}%)",
        fill=(180, 210, 250),
        font=font_s,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return out_path
