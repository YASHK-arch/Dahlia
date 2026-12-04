"""Run Im2Haircut CUDA Single-View Hair Reconstruction & Export MetaHuman Groom Bundle.

Usage:
  python scripts/02_reconstruct_ponytail_groom.py \
    --image references/elegant_ponytail_ref.jpg \
    --metahuman_npz workspace_data/active_metahuman/active_metahuman.npz \
    --out_dir output/dahlia_ponytail
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image
import torch

ENGINE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[3]
if str(ENGINE_ROOT) not in sys.path:
    sys.path.insert(0, str(ENGINE_ROOT))

from i2h_metahuman.hair_solver import solve_and_upsample_ponytail_groom
from i2h_metahuman.image_analyzer import analyze_reference_hair_image, project_3d_points_np
from i2h_metahuman.scalp_parameterizer import parameterize_metahuman_scalp


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", default=str(ENGINE_ROOT / "references" / "ponytail_raw.jpg"))
    parser.add_argument("--metahuman_npz", default=str(REPO_ROOT / "outputs" / "workspace_data" / "active_metahuman" / "active_metahuman.npz"))
    parser.add_argument("--out_dir", default=str(REPO_ROOT / "outputs" / "dahlia_ponytail"))
    parser.add_argument("--strands", type=int, default=24000)
    parser.add_argument("--iters", type=int, default=220)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Im2Haircut -> MetaHuman] Running CUDA reconstruction on {device} ...")

    mh_data = dict(np.load(args.metahuman_npz))
    analysis = analyze_reference_hair_image(Path(args.image), mh_data, device)
    scalp_data = parameterize_metahuman_scalp(mh_data)

    groom = solve_and_upsample_ponytail_groom(
        mh_data=mh_data,
        scalp_data=scalp_data,
        analysis=analysis,
        device=device,
        dense_strand_count_target=args.strands,
        pts_per_strand=48,
        n_opt_iters=args.iters,
    )

    np.savez_compressed(
        out_dir / "strands.npz",
        curves_xyz=groom["curves_xyz"],
        groom_group_id=groom["groom_group_id"],
        groom_guide=groom["groom_guide"],
        groom_id=groom["groom_id"],
        groom_color=groom["groom_color"],
    )

    manifest = {
        "source_image": str(Path(args.image).resolve()),
        "camera_alignment": {
            **analysis["cam_info"],
            "R_w2c": analysis["R_w2c"].tolist(),
            "cam_pos": analysis["cam_pos"].tolist(),
        },
        "hair_color": analysis["hair_color"],
        "ponytail_apex_world": [round(float(x), 5) for x in groom["apex_w"]],
        "counts": groom["counts"],
        "loss_history": groom["loss_history"],
    }
    (out_dir / "GroomBundleManifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Save visual verification diagnostic: [Reference | Gabor Flow | Projected 3D Guides | Side Profile Strands]
    rgb = analysis["rgb_512"].copy()
    proj_img = rgb.copy()
    guides = groom["curves_xyz"][groom["groom_guide"] == 1]
    R = analysis["R_w2c"]
    cp = analysis["cam_pos"]
    f_mm = float(analysis["focal_mm"])
    for g in guides[::2]:
        uv, _ = project_3d_points_np(g, R, cp, f_mm, 512, 512)
        pts_i = np.round(uv).astype(np.int32)
        for k in range(len(pts_i) - 1):
            p0, p1 = tuple(pts_i[k]), tuple(pts_i[k + 1])
            if 0 <= p0[0] < 512 and 0 <= p0[1] < 512 and 0 <= p1[0] < 512 and 0 <= p1[1] < 512:
                cv2.line(proj_img, p0, p1, (255, 195, 75), 1, cv2.LINE_AA)

    hm = np.stack([analysis["hair_mask"] * 255, analysis["hair_mask"] * 120, analysis["body_mask"] * 90], axis=-1).clip(0, 255).astype(np.uint8)
    mask_vis = cv2.addWeighted(rgb, 0.5, hm, 0.5, 0)
    ren128 = (cv2.resize(groom["rendered_mask_128"], (512, 512), interpolation=cv2.INTER_LINEAR)[..., None] * np.array([255, 190, 80])).clip(0, 255).astype(np.uint8)
    strip = np.concatenate([mask_vis, analysis["strand_map_rgb"], proj_img, ren128], axis=1)
    Image.fromarray(strip).save(out_dir / "diag_im2haircut_reconstruction.png")

    print(f"[Im2Haircut -> MetaHuman] Bundle saved -> {out_dir / 'GroomBundleManifest.json'}")
    print(f"  Strands: {groom['counts']}")


if __name__ == "__main__":
    main()
