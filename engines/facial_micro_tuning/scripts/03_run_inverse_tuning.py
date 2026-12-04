"""Execute Stage 3: Joint Multi-View Camera, Studio Lighting, OpenRigLogic Mood, and Neutral ΔV Optimization."""

from __future__ import annotations

from pathlib import Path
import sys

ENGINE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[3]
if str(ENGINE_ROOT) not in sys.path:
    sys.path.insert(0, str(ENGINE_ROOT))

from fmt_core.shape_and_mood_solver import run_shape_and_mood_optimization


def main() -> None:
    wdir = REPO_ROOT / "outputs" / "workspace_data"
    run_shape_and_mood_optimization(
        rig_npz_path=wdir / "rig_cache" / "dahlia_rig_data.npz",
        rig_meta_path=wdir / "rig_cache" / "dahlia_rig_meta.json",
        ref_npz_path=wdir / "ref_cache" / "ref_views.npz",
        ref_meta_path=wdir / "ref_cache" / "ref_analysis.json",
        out_dir=wdir / "solved_stage3",
    )


if __name__ == "__main__":
    main()
