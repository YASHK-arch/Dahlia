"""Standalone CUDA/NumPy ML Hair Component Analyzer & Annotated Multi-Axis Atlas Builder.

Usage:
  python scripts/04_analyze_hair_components.py \
    --groom_npz outputs/hair_editor/base_groom_export.npz \
    --metahuman_npz outputs/hair_editor/active_metahuman.npz \
    --out_dir outputs/hair_editor
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ENGINE_ROOT = Path(__file__).resolve().parents[1]
if str(ENGINE_ROOT) not in sys.path:
    sys.path.insert(0, str(ENGINE_ROOT))

from i2h_metahuman.groom_component_analyzer import (
    build_annotated_component_atlas,
    segment_groom_components_ml,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="ML segmentation and labeling of imported MetaHuman hair components.")
    parser.add_argument("--groom_npz", required=True, help="Exported base groom curves (.npz)")
    parser.add_argument("--metahuman_npz", required=True, help="Active MetaHuman head/anchors (.npz)")
    parser.add_argument("--out_dir", required=True, help="Output directory for component manifest & ids")
    parser.add_argument("--views_json", default="", help="Optional multi-axis screenshot metadata JSON for atlas annotation")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    g_data = np.load(args.groom_npz)
    mh_data = np.load(args.metahuman_npz)

    eye_mid = 0.5 * (mh_data["eye_l"].astype(np.float32) + mh_data["eye_r"].astype(np.float32))
    crown_top = mh_data["crown_top"].astype(np.float32)
    head_v = mh_data["head_v"].astype(np.float32)

    res = segment_groom_components_ml(
        pts_xyz=g_data["pts_xyz"],
        starts=g_data["starts"],
        lens=g_data["lens"],
        head_v=head_v,
        eye_mid=eye_mid,
        crown_top=crown_top,
        groom_group_id=g_data["groom_group_id"] if "groom_group_id" in g_data else None,
        groom_guide=g_data["groom_guide"] if "groom_guide" in g_data else None,
    )

    # Apply rest-to-posed rigid transform onto component centroids if provided so 2D view annotations match posed views
    if "R_rest_to_posed" in mh_data and "t_rest_to_posed" in mh_data:
        R_rp = mh_data["R_rest_to_posed"].astype(np.float32)
        t_rp = mh_data["t_rest_to_posed"].astype(np.float32)
        for comp in res["components"]:
            c_rest = np.asarray(comp["centroid"], dtype=np.float32)
            c_posed = (c_rest @ R_rp.T) + t_rp
            comp["posed_centroid"] = [round(float(v), 5) for v in c_posed]

    np.savez_compressed(
        out_dir / "component_labels.npz",
        component_ids=res["component_ids"],
    )

    manifest = {
        "total_curves": res["total_curves"],
        "head_center": res["head_center"],
        "crown_z": res["crown_z"],
        "components": res["components"],
    }
    manifest_path = out_dir / "HairComponentManifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    if args.views_json and Path(args.views_json).is_file():
        vdata = json.loads(Path(args.views_json).read_text(encoding="utf-8"))
        atlas_path = build_annotated_component_atlas(
            views_info=vdata.get("views", []),
            components=res["components"],
            material_info=vdata.get("material_info", {}),
            out_path=out_dir / "component_atlas_annotated.png",
        )
        print(f"[HairAnalyzer] Annotated multi-axis atlas -> {atlas_path}")

    print(f"[HairAnalyzer] Segmented {res['total_curves']:,} curves into {len(res['components'])} unique components:")
    for comp in res["components"]:
        print(
            f"  [{comp['component_id']}] {comp['name']:22s} | "
            f"render={comp['render_strand_count']:6d} guides={comp['guide_count']:3d} | "
            f"len={comp['mean_arc_length_m']*100:5.1f}cm tort={comp['median_tortuosity']:.2f} "
            f"clear={comp['max_skull_clearance_m']*100:4.1f}cm"
        )


if __name__ == "__main__":
    main()
