"""Run multi-view silhouette, FAN 3D landmark, profile curve, eye/gaze, and biophysical skin extraction on test_face/."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import cv2
import numpy as np
from PIL import Image

ENGINE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[3]
if str(ENGINE_ROOT) not in sys.path:
    sys.path.insert(0, str(ENGINE_ROOT))

from fmt_core.landmarks_and_masks import (
    VIEW_SPECS,
    analyze_biophysical_skin_and_lips,
    analyze_eyes_and_gaze,
    detect_landmarks_fan,
    extract_clean_silhouette,
    extract_profile_midline_curve,
    srgb_to_linear,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ref_dir", default=str(REPO_ROOT / "test_face"))
    args, _ = parser.parse_known_args()
    test_face_dir = Path(args.ref_dir)
    out_dir = REPO_ROOT / "outputs" / "workspace_data" / "ref_cache"
    out_dir.mkdir(parents=True, exist_ok=True)

    imgs_srgb = []
    imgs_lin = []
    fg_masks = []
    valid_masks = []
    sdfs = []
    landmarks_dict: dict[str, np.ndarray] = {}
    profiles_dict: dict[str, np.ndarray] = {}
    vis_panels = []

    for view_id, fname, yaw_deg, has_wm in VIEW_SPECS:
        img_path = test_face_dir / fname
        rgb_u8 = np.array(Image.open(img_path).convert("RGB"), dtype=np.uint8)
        rgb_srgb = rgb_u8.astype(np.float32) / 255.0
        rgb_lin = srgb_to_linear(rgb_srgb)

        fg, valid, sdf = extract_clean_silhouette(rgb_u8, mask_bottom_right_watermark=has_wm)

        imgs_srgb.append(rgb_srgb)
        imgs_lin.append(rgb_lin)
        fg_masks.append(fg)
        valid_masks.append(valid)
        sdfs.append(sdf)

        vis = rgb_u8.copy()
        # Draw green silhouette contour
        contours, _ = cv2.findContours((fg > 0.5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, contours, -1, (60, 220, 100), 1)

        if view_id in {"front", "right", "left"}:
            lm = detect_landmarks_fan(rgb_u8)
            if lm is not None:
                landmarks_dict[view_id] = lm
                for li, (lx, ly, _) in enumerate(lm):
                    col = (255, 190, 40) if li < 48 else (255, 80, 150)
                    cv2.circle(vis, (int(round(lx)), int(round(ly))), 2, col, -1)
                print(f"[{view_id}] Detected 68 3D FAN landmarks cleanly.")
            else:
                print(f"[{view_id}] No FAN landmarks returned.")

        if view_id in {"right", "left"}:
            prof = extract_profile_midline_curve(fg, side=view_id)
            profiles_dict[view_id] = prof
            for px, py in prof[::3]:
                cv2.circle(vis, (int(round(px)), int(round(py))), 1, (50, 220, 255), -1)

        cv2.putText(vis, f"{view_id} ({yaw_deg:+.0f} deg)", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (240, 240, 240), 1, cv2.LINE_AA)
        vis_panels.append(vis)

    front_u8 = (imgs_srgb[0] * 255.0).astype(np.uint8)
    front_fg = fg_masks[0]
    lm_front = landmarks_dict["front"]

    eye_info = analyze_eyes_and_gaze(front_u8, lm_front)
    skin_info = analyze_biophysical_skin_and_lips(front_u8, lm_front, front_fg)

    # Overlay detected iris & pupil circles on front panel
    for k in ("subject_right_viewer_left", "subject_left_viewer_right"):
        cx, cy = eye_info[k]["iris_center_xy"]
        ir = int(round(eye_info[k]["iris_radius_px"]))
        pr = int(round(eye_info[k]["pupil_radius_px"]))
        cv2.circle(vis_panels[0], (int(round(cx)), int(round(cy))), ir, (80, 255, 255), 1)
        cv2.circle(vis_panels[0], (int(round(cx)), int(round(cy))), pr, (255, 60, 60), 1)

    diag_grid = np.concatenate(vis_panels, axis=1)
    Image.fromarray(diag_grid).save(out_dir / "diagnostic_landmarks_and_masks.png")

    save_kwargs: dict[str, Any] = {
        "view_ids": np.array([v[0] for v in VIEW_SPECS]),
        "nominal_yaws_deg": np.array([v[2] for v in VIEW_SPECS], dtype=np.float32),
        "imgs_srgb": np.stack(imgs_srgb, axis=0),
        "imgs_lin": np.stack(imgs_lin, axis=0),
        "fg_masks": np.stack(fg_masks, axis=0),
        "valid_masks": np.stack(valid_masks, axis=0),
        "sdfs": np.stack(sdfs, axis=0),
    }
    for k, v in landmarks_dict.items():
        save_kwargs[f"lm68_{k}"] = v
    for k, v in profiles_dict.items():
        save_kwargs[f"profile_{k}"] = v

    np.savez_compressed(out_dir / "ref_views.npz", **save_kwargs)

    analysis = {
        "image_resolution_wh": [int(imgs_srgb[0].shape[1]), int(imgs_srgb[0].shape[0])],
        "views": [v[0] for v in VIEW_SPECS],
        "landmarks_detected": list(landmarks_dict.keys()),
        "eye_and_mood_analysis": eye_info,
        "biophysical_skin_and_lips": skin_info,
    }
    (out_dir / "ref_analysis.json").write_text(json.dumps(analysis, indent=2), encoding="utf-8")
    print(json.dumps(analysis, indent=2))
    print(f"Saved reference features -> {out_dir / 'ref_views.npz'}")


if __name__ == "__main__":
    main()
