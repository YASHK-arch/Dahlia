"""External Python pipeline runner coordinating CUDA engines, future stub nodes, and Blender CLI."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from engines.future_stubs import ALL_FUTURE_NODES

from .config import find_pytorch_python, get_repo_root


class DahliaPipelineOrchestrator:
    """Coordinates off-line CUDA engine scripts and Blender MCP stage execution."""

    def __init__(self, repo_root: Path | None = None, pytorch_python: Path | None = None) -> None:
        self.repo_root = (repo_root or get_repo_root()).resolve()
        self.pytorch_python = pytorch_python or find_pytorch_python()
        self.outputs_dir = self.repo_root / "outputs"
        self.outputs_dir.mkdir(parents=True, exist_ok=True)

    def run_facial_micro_tuning_cuda(self, ref_dir: Path | None = None) -> dict[str, Any]:
        if self.pytorch_python is None:
            return {"ok": False, "error": "CUDA PyTorch python executable not found."}

        scripts_dir = self.repo_root / "engines" / "facial_micro_tuning" / "scripts"
        steps = [
            ("02_extract_reference_features.py", ["--ref_dir", str(ref_dir)] if ref_dir else []),
            ("03_run_inverse_tuning.py", []),
            ("04_enhance_pbr_and_eyes.py", []),
        ]
        for script_name, extra_args in steps:
            cmd = [str(self.pytorch_python), str(scripts_dir / script_name), *extra_args]
            proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
            if proc.returncode != 0:
                return {
                    "ok": False,
                    "failed_script": script_name,
                    "stderr": proc.stderr[-1000:],
                }

        bundle_dir = self.outputs_dir / "dahlia_micro_tuned"
        return {
            "ok": (bundle_dir / "TuningBundleManifest.json").is_file(),
            "bundle_dir": str(bundle_dir),
        }

    def run_im2haircut_cuda(
        self,
        image_path: Path,
        metahuman_npz: Path,
        out_dir: Path | None = None,
        strands: int = 24000,
        iters: int = 220,
    ) -> dict[str, Any]:
        if self.pytorch_python is None:
            return {"ok": False, "error": "CUDA PyTorch python executable not found."}

        script = self.repo_root / "engines" / "im2haircut_metahuman" / "scripts" / "02_reconstruct_ponytail_groom.py"
        target_out = out_dir or (self.outputs_dir / "dahlia_ponytail")
        cmd = [
            str(self.pytorch_python),
            str(script),
            "--image",
            str(image_path),
            "--metahuman_npz",
            str(metahuman_npz),
            "--out_dir",
            str(target_out),
            "--strands",
            str(strands),
            "--iters",
            str(iters),
        ]
        proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
        if proc.returncode != 0:
            return {"ok": False, "failed_script": script.name, "stderr": proc.stderr[-1000:]}
        return {
            "ok": (target_out / "GroomBundleManifest.json").is_file(),
            "bundle_dir": str(target_out),
        }

    def run_hybrid_groom_cuda(
        self,
        base_groom_npz: Path,
        component_labels_npz: Path,
        component_manifest: Path,
        metahuman_npz: Path,
        components: list[str],
        operation: str = "regenerate",
        prompt: str = "",
        reference_image: Path | None = None,
        multiview_dir: Path | None = None,
        overrides: dict[str, Any] | None = None,
        out_dir: Path | None = None,
    ) -> dict[str, Any]:
        """Run Stage 4B Multi-View Hybrid MetaHuman Groom Modification with Reference-Inherited Frizz on CUDA PyTorch."""
        if self.pytorch_python is None:
            return {"ok": False, "error": "CUDA PyTorch python executable not found."}

        script = self.repo_root / "engines" / "im2haircut_metahuman" / "scripts" / "05_hybrid_modify_groom.py"
        target_out = out_dir or (self.outputs_dir / "hybrid_groom_bundle")
        target_out.mkdir(parents=True, exist_ok=True)
        cmd = [
            str(self.pytorch_python),
            str(script),
            "--base_groom_npz", str(base_groom_npz),
            "--component_labels_npz", str(component_labels_npz),
            "--component_manifest", str(component_manifest),
            "--metahuman_npz", str(metahuman_npz),
            "--components", ",".join(components),
            "--operation", operation,
            "--prompt", prompt,
            "--out_dir", str(target_out),
        ]
        if reference_image is not None and reference_image.is_file():
            cmd.extend(["--reference_image", str(reference_image)])
        if multiview_dir is not None and multiview_dir.is_dir():
            cmd.extend(["--multiview_dir", str(multiview_dir)])
        if overrides:
            ov_p = target_out / "overrides.json"
            ov_p.write_text(json.dumps(overrides, indent=2), encoding="utf-8")
            cmd.extend(["--overrides_json", str(ov_p)])

        proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
        if proc.returncode != 0:
            return {"ok": False, "failed_script": script.name, "stderr": proc.stderr[-1000:]}
        return {
            "ok": (target_out / "HybridGroomManifest.json").is_file(),
            "bundle_dir": str(target_out),
        }

    def run_digital_salon_cuda(
        self,
        base_groom_npz: Path,
        component_labels_npz: Path,
        component_manifest: Path,
        metahuman_npz: Path,
        mode: str = "auto_refine",
        components: list[str] | None = None,
        multiview_dir: Path | None = None,
        message: str = "",
        max_turns: int = 7,
        reset_from_bun: bool = True,
        overrides: dict[str, Any] | None = None,
        out_dir: Path | None = None,
    ) -> dict[str, Any]:
        """Run Stage 4C Digital Salon CUDA Hair Physics & Agentic Copilot Refinement."""
        if self.pytorch_python is None:
            return {"ok": False, "error": "CUDA PyTorch python executable not found."}

        script = self.repo_root / "engines" / "digital_salon" / "scripts" / "run_digital_salon.py"
        target_out = out_dir or (self.outputs_dir / "digital_salon_bundle")
        target_out.mkdir(parents=True, exist_ok=True)
        cmd = [
            str(self.pytorch_python),
            str(script),
            "--mode", mode,
            "--base_groom_npz", str(base_groom_npz),
            "--component_labels_npz", str(component_labels_npz),
            "--component_manifest", str(component_manifest),
            "--metahuman_npz", str(metahuman_npz),
            "--components", ",".join(components or ["top_bun"]),
            "--out_dir", str(target_out),
            "--max_turns", str(max_turns),
        ]
        if multiview_dir is not None and multiview_dir.is_dir():
            cmd.extend(["--multiview_dir", str(multiview_dir)])
        if message:
            cmd.extend(["--message", message])
        if reset_from_bun:
            cmd.append("--reset_from_bun")
        if overrides:
            ov_p = target_out / "overrides.json"
            ov_p.write_text(json.dumps(overrides, indent=2), encoding="utf-8")
            cmd.extend(["--overrides_json", str(ov_p)])

        proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
        if proc.returncode != 0:
            return {"ok": False, "failed_script": script.name, "stderr": proc.stderr[-1000:]}
        return {
            "ok": (target_out / "DigitalSalonManifest.json").is_file(),
            "bundle_dir": str(target_out),
        }

    def run_future_stub(self, stage_id: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        node = ALL_FUTURE_NODES.get(stage_id)
        if node is None:
            return {"ok": False, "status": "UNKNOWN_STUB", "stage_id": stage_id}
        return node.run(payload).to_dict()

    def save_state(self, state: dict[str, Any]) -> Path:
        state_file = self.outputs_dir / "pipeline_state.json"
        state_file.write_text(json.dumps(state, indent=2, default=str), encoding="utf-8")
        return state_file
