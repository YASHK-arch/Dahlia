"""Execute Stage 4: 4K Biophysical Skin Albedo, Lip-Sulci & Micro-Pore PBR Maps, Body Seam Match, and Eye Maps."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys

ENGINE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[3]
if str(ENGINE_ROOT) not in sys.path:
    sys.path.insert(0, str(ENGINE_ROOT))

from fmt_core.biophysical_pbr import run_biophysical_pbr_and_eye_enhancement


def main() -> None:
    wdir = REPO_ROOT / "outputs" / "workspace_data"
    bundle_dir = REPO_ROOT / "outputs" / "dahlia_micro_tuned"
    maps_dir = bundle_dir / "Maps"
    maps_dir.mkdir(parents=True, exist_ok=True)

    pbr_manifest = run_biophysical_pbr_and_eye_enhancement(
        rig_npz_path=wdir / "rig_cache" / "dahlia_rig_data.npz",
        rig_meta_path=wdir / "rig_cache" / "dahlia_rig_meta.json",
        ref_npz_path=wdir / "ref_cache" / "ref_views.npz",
        ref_meta_path=wdir / "ref_cache" / "ref_analysis.json",
        solved_npz_path=wdir / "solved_stage3" / "solved_shape_and_mood.npz",
        out_maps_dir=maps_dir,
    )

    # Copy solved ΔV & mood JSON into the self-contained tuning bundle for the Blender addon!
    solved_npz = wdir / "solved_stage3" / "solved_shape_and_mood.npz"
    solved_json = wdir / "solved_stage3" / "solved_summary.json"
    shutil.copy2(solved_npz, bundle_dir / "solved_shape_and_mood.npz")
    shutil.copy2(solved_json, bundle_dir / "solved_summary.json")

    solved_meta = json.loads(solved_json.read_text(encoding="utf-8"))
    bundle_manifest = {
        "character_name": "dahlia_char",
        "version": "0.1.0",
        "shape_and_mood_npz": "solved_shape_and_mood.npz",
        "solved_summary": solved_meta,
        "textures": pbr_manifest,
    }
    (bundle_dir / "TuningBundleManifest.json").write_text(json.dumps(bundle_manifest, indent=2), encoding="utf-8")
    print(f"[FMT Stage 4] Complete tuning bundle written -> {bundle_dir / 'TuningBundleManifest.json'}")


if __name__ == "__main__":
    main()
