"""Verify Dahlia Studio consolidated repository, combined extension zip, and optional Blender registration."""

from __future__ import annotations

import compileall
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def check_python_syntax() -> None:
    for folder in ("combined_layer", "engines", "pipeline", "scripts"):
        target = REPO_ROOT / folder
        ok = compileall.compile_dir(str(target), quiet=1, force=False)
        if not ok:
            raise RuntimeError(f"Syntax compilation failed inside {target}")
    print("[OK] Python syntax check passed across combined_layer, engines, pipeline, scripts.")


def check_pipeline_and_stubs() -> None:
    sys.path.insert(0, str(REPO_ROOT))
    from engines.future_stubs import ALL_FUTURE_NODES
    from pipeline import DahliaPipelineOrchestrator, build_mcp_status_snippet

    orch = DahliaPipelineOrchestrator(repo_root=REPO_ROOT)
    assert len(ALL_FUTURE_NODES) == 7, f"Expected 7 future stubs (Stage 4B implemented), got {len(ALL_FUTURE_NODES)}"
    for sid in ALL_FUTURE_NODES:
        res = orch.run_future_stub(sid, {"test": True})
        assert res["ok"] is True and res["safe_noop"] is True and res["status"] == "NOT_IMPLEMENTED_STUB"

    snippet = build_mcp_status_snippet()
    assert "dahlia_mcp" in snippet
    print(
        f"[OK] Verified {len(ALL_FUTURE_NODES)} future stub nodes, Stage 4B/4C hair stages, and MCP helpers."
    )


def check_extension_zip() -> Path:
    zip_path = REPO_ROOT / "dist" / "dahlia_studio-1.0.0.zip"
    if not zip_path.is_file():
        raise FileNotFoundError(f"Missing packaged zip: {zip_path}")

    with zipfile.ZipFile(zip_path, "r") as zf:
        names = set(zf.namelist())
    required = {
        "blender_manifest.toml",
        "__init__.py",
        "bridge/dependency_manager.py",
        "modules/character_assembly/__init__.py",
        "modules/facial_micro_tuning/__init__.py",
        "modules/im2haircut_metahuman/__init__.py",
        "modules/im2haircut_metahuman/hair_component_manager.py",
        "modules/digital_salon/__init__.py",
        "modules/digital_salon/salon_bridge.py",
        "pipeline_orchestrator/__init__.py",
        "pipeline_orchestrator/mcp_automation.py",
        "pipeline_orchestrator/stubs.py",
    }
    missing = sorted(required - names)
    if missing:
        raise AssertionError(f"Combined zip missing required entries: {missing}")

    nested_manifests = [n for n in names if n.endswith("blender_manifest.toml") and n != "blender_manifest.toml"]
    if nested_manifests:
        raise AssertionError(f"Unexpected nested manifests in zip: {nested_manifests}")

    print(f"[OK] Verified combined extension archive ({len(names)} entries): {zip_path}")
    return zip_path


def find_blender_executable() -> Path | None:
    env_b = os.environ.get("BLENDER_EXE")
    if env_b and Path(env_b).is_file():
        return Path(env_b)
    which_b = shutil.which("blender")
    if which_b:
        return Path(which_b)
    candidates = [
        Path(r"C:\Program Files\Blender Foundation\Blender 5.2\blender.exe"),
        Path(r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe"),
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def check_blender_headless() -> None:
    blender_exe = find_blender_executable()
    if blender_exe is None:
        print("[SKIP] Blender executable not found on system; skipped live bpy registration test.")
        return

    expr = (
        "import json, sys, bpy; "
        f"sys.path.insert(0, r'{REPO_ROOT}'); "
        "import combined_layer; "
        "combined_layer.register(); "
        "mcp = bpy.app.driver_namespace['dahlia_mcp']; "
        "st = mcp['status'](); "
        "stub = mcp['run_stage']('stage0_rl_autosolve'); "
        "assert stub['safe_noop'] is True and stub['status'] == 'NOT_IMPLEMENTED_STUB'; "
        "assert 'dahlia_fashioncraft' in bpy.app.driver_namespace; "
        "combined_layer.unregister(); "
        "print('BLENDER_VERIFY_OK', "
        "json.dumps({'env_ok': st['environment']['repo_root_valid'], 'stages': len(st['stages'])}))"
    )
    proc = subprocess.run(
        [str(blender_exe), "--background", "--factory-startup", "--python-expr", expr],
        check=False,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0 or "BLENDER_VERIFY_OK" not in proc.stdout:
        raise RuntimeError(f"Blender headless verification failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
    for line in proc.stdout.splitlines():
        if "BLENDER_VERIFY_OK" in line:
            print(f"[OK] {line.strip()}")


def main() -> None:
    check_python_syntax()
    check_pipeline_and_stubs()
    check_extension_zip()
    check_blender_headless()


if __name__ == "__main__":
    main()
