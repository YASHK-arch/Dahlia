"""Standalone CUDA Multi-View Hybrid MetaHuman Hair Modification Runner (Stage 4B).

Usage:
  python scripts/05_hybrid_modify_groom.py \
    --base_groom_npz outputs/hair_editor/base_groom_export.npz \
    --component_labels_npz outputs/hair_editor/component_labels.npz \
    --component_manifest outputs/hair_editor/HairComponentManifest.json \
    --metahuman_npz outputs/hair_editor/active_metahuman.npz \
    --components top_bun \
    --operation regenerate \
    --prompt "Replace top_bun with high natural ponytail matching 4-view references with inherited hair frizz" \
    --reference_image docs/images/dahlia_ponytail.png \
    --multiview_dir outputs/hair_editor/multiview_refs \
    --out_dir outputs/hair_editor/hybrid_bundle
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

ENGINE_ROOT = Path(__file__).resolve().parents[1]
if str(ENGINE_ROOT) not in sys.path:
    sys.path.insert(0, str(ENGINE_ROOT))

from i2h_metahuman.hybrid_hair_solver import run_hybrid_groom_modification


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-View Hybrid MetaHuman Baseline + Selective Im2Haircut CUDA Solver")
    parser.add_argument("--base_groom_npz", required=True)
    parser.add_argument("--component_labels_npz", required=True)
    parser.add_argument("--component_manifest", required=True)
    parser.add_argument("--metahuman_npz", required=True)
    parser.add_argument("--components", required=True, help="Comma-separated unique component names (e.g. top_bun)")
    parser.add_argument("--operation", default="regenerate", choices=("remove", "modify", "regenerate"))
    parser.add_argument("--prompt", default="")
    parser.add_argument("--reference_image", default="")
    parser.add_argument("--multiview_dir", default="", help="Optional folder containing front/back/left/right references & multiview_cameras.json")
    parser.add_argument("--frizz_level", type=float, default=-1.0, help="Optional frizz level override (0.0..1.5; negative = use config/auto)")
    parser.add_argument("--overrides_json", default="", help="Optional JSON string or file path of solver overrides")
    parser.add_argument("--out_dir", required=True)
    args = parser.parse_args()

    components = [c.strip() for c in args.components.split(",") if c.strip()]
    overrides: dict[str, object] = {}
    if args.overrides_json:
        p_ov = Path(args.overrides_json)
        overrides = json.loads(p_ov.read_text(encoding="utf-8")) if p_ov.is_file() else json.loads(args.overrides_json)
    if args.frizz_level >= 0.0:
        overrides["frizz_level"] = float(args.frizz_level)

    ref_img = Path(args.reference_image) if args.reference_image else None
    mv_dir = Path(args.multiview_dir) if args.multiview_dir else None
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[MV-HybridGroom CUDA] Running op='{args.operation}' on components={components} mv_dir={mv_dir} using {device} ...")

    manifest = run_hybrid_groom_modification(
        base_groom_npz=Path(args.base_groom_npz),
        component_labels_npz=Path(args.component_labels_npz),
        component_manifest_json=Path(args.component_manifest),
        metahuman_npz=Path(args.metahuman_npz),
        selected_components=components,
        operation=args.operation,
        prompt=args.prompt,
        out_dir=Path(args.out_dir),
        reference_image=ref_img,
        multiview_dir=mv_dir,
        overrides=overrides or None,
        device=device,
    )
    print(
        f"[MV-HybridGroom CUDA] Done! views={manifest.get('views_used')} total_curves={manifest['total_curves']:,} "
        f"frizz={manifest.get('frizz_report', {}).get('effective_frizz_level')} -> {Path(args.out_dir) / 'HybridGroomManifest.json'}"
    )


if __name__ == "__main__":
    main()
