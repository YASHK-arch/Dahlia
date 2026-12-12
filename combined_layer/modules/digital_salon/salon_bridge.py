"""Blender 5.2+/5.3 Live Bridge for Digital Salon Physics Simulation & Agentic Copilot."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import bpy

from ...bridge.dependency_manager import (
    resolve_output_dir,
    resolve_pytorch_python,
    resolve_repo_root,
)
from ..im2haircut_metahuman.hair_component_manager import (
    analyze_scene_hair_components,
    apply_hybrid_groom_bundle,
    find_scene_metahuman_objects,
    revert_hair_to_baseline,
    verify_hair_integrity,
)


def _resolve_salon_workspace(scene: bpy.types.Scene) -> tuple[Path, Path]:
    safe_sc = scene.name.replace(" ", "_").replace("/", "_")
    hair_work = resolve_output_dir(f"hair_editor_{safe_sc}")
    salon_dir = hair_work / "digital_salon"
    salon_dir.mkdir(parents=True, exist_ok=True)
    return hair_work, salon_dir


def _ensure_baseline_exports(
    scene: bpy.types.Scene,
    hair_name: str | None = None,
    pytorch_python: str | Path | None = None,
) -> tuple[Path, Path, Path, Path]:
    """Ensure base_groom_export.npz, component_labels.npz, HairComponentManifest.json, and active_metahuman.npz exist."""
    hair_work, _ = _resolve_salon_workspace(scene)
    base_npz = hair_work / "base_groom_export.npz"
    labels_npz = hair_work / "component_labels.npz"
    manifest_json = hair_work / "HairComponentManifest.json"
    mh_npz = hair_work / "active_metahuman.npz"

    if not (base_npz.is_file() and labels_npz.is_file() and manifest_json.is_file() and mh_npz.is_file()):
        analyze_scene_hair_components(scene=scene, hair_name=hair_name, pytorch_python=pytorch_python)

    return base_npz, labels_npz, manifest_json, mh_npz


def _resolve_multiview_dir(scene: bpy.types.Scene, multiview_dir: str | Path | None = None) -> Path | None:
    if multiview_dir:
        p = Path(bpy.path.abspath(str(multiview_dir)))
        if p.is_dir():
            return p
    if hasattr(scene, "dahlia_digital_salon") and scene.dahlia_digital_salon.multiview_refs_dir:
        p = Path(bpy.path.abspath(scene.dahlia_digital_salon.multiview_refs_dir))
        if p.is_dir():
            return p
    hair_work, _ = _resolve_salon_workspace(scene)
    cand = hair_work / "multiview_refs"
    if cand.is_dir():
        return cand
    return None


def _sync_props_from_manifest(scene: bpy.types.Scene, manifest: dict[str, Any]) -> None:
    if not hasattr(scene, "dahlia_digital_salon"):
        return
    ds = scene.dahlia_digital_salon
    gp = manifest.get("groom_params", {})
    sp = manifest.get("sim_params", {})
    em = manifest.get("eval_metrics", {})

    if gp:
        ds.tie_radius_mm = float(gp.get("tie_radius_m", 0.0108)) * 1000.0
        ds.exit_pitch_deg = float(gp.get("exit_pitch_deg", 42.0))
        ds.sweep_x_cm = float(gp.get("sweep_x_m", -0.068)) * 100.0
        ds.posterior_depth_cm = float(gp.get("posterior_depth_m", 0.104)) * 100.0
        ds.tail_length_cm = float(gp.get("tail_length_m", 0.255)) * 100.0
        ds.perm_wave_mm = float(gp.get("perm_wave_amp_m", 0.0175)) * 1000.0
        ds.perm_wave_freq = float(gp.get("perm_wave_freq", 2.85))
        ds.spiral_rad_mm = float(gp.get("spiral_rad", 0.0055)) * 1000.0
        ds.spiral_impact = float(gp.get("spiral_impact", 0.42))
        ds.lock_spacing = float(gp.get("lock_spacing", 1.32))
        ds.ribbon_aspect = float(gp.get("ribbon_aspect", 1.95))
        ds.clump_coherence = float(gp.get("clump_coherence", 0.54))
        ds.interpolate_ratio = float(gp.get("interpolate_ratio", 0.24))
        ds.parting_impact = float(gp.get("parting_impact", 0.28))
        ds.dir_noise = float(gp.get("dir_noise", 0.085))
        ds.grav_noise_mm = float(gp.get("grav_noise", 0.0018)) * 1000.0
        ds.hair_thickness_scale = float(gp.get("hair_thickness_scale", 0.92))
        ds.layer_feather = float(gp.get("layer_feather", 0.42))
        ds.micro_frizz_mm = float(gp.get("micro_frizz_mm", 0.68))
        ds.flyaway_ratio = float(gp.get("flyaway_ratio", 0.085))
    if sp:
        ds.gravity = float(sp.get("gravity", 9.81))
        ds.edge_k = float(sp.get("edge_k", 280.0))
        ds.bend_k = float(sp.get("bend_k", 120.0))
        ds.torsion_k = float(sp.get("torsion_k", 75.0))
        ds.gravity_k = float(sp.get("gravity_k", 20.0))
        ds.damping = float(sp.get("damping", 3.2))
        ds.friction = float(sp.get("friction", 3.5))
        ds.flip_weight = float(sp.get("flip_weight", 0.82))
        ds.solid_collision = bool(sp.get("solid_collision", True))
        ds.hair_collision = bool(sp.get("hair_collision", True))
        ds.wind_x = float(sp.get("wind_x", 0.0))
        ds.wind_y = float(sp.get("wind_y", 0.0))
        ds.wind_z = float(sp.get("wind_z", 0.0))
    if em:
        ds.last_metrics_summary = (
            f"score={em.get('combined_score', 0):.3f} | comp={em.get('mv_comp_iou', 0):.3f} | "
            f"delta={em.get('mv_delta_iou', 0):.3f} | pen={em.get('penetration_fraction', 0):.5f}"
        )


def _run_digital_salon_cli(
    mode: str,
    scene: bpy.types.Scene | None = None,
    hair_name: str | None = None,
    components: list[str] | str | None = None,
    multiview_dir: str | Path | None = None,
    message: str = "",
    sim_steps: int = 28,
    max_turns: int = 7,
    reset_from_bun: bool = False,
    overrides: dict[str, Any] | None = None,
    pytorch_python: str | Path | None = None,
    apply_to_scene: bool = True,
) -> dict[str, Any]:
    sc = scene or bpy.context.scene
    py_exe = resolve_pytorch_python(pytorch_python)
    if py_exe is None:
        raise RuntimeError("CUDA PyTorch Python executable not found for Digital Salon.")

    repo = resolve_repo_root()
    script = repo / "engines" / "digital_salon" / "scripts" / "run_digital_salon.py"
    if not script.is_file():
        raise FileNotFoundError(f"Missing Digital Salon runner script: {script}")

    base_npz, labels_npz, manifest_json, mh_npz = _ensure_baseline_exports(sc, hair_name, py_exe)
    _, salon_dir = _resolve_salon_workspace(sc)
    mv_dir = _resolve_multiview_dir(sc, multiview_dir)

    if isinstance(components, str):
        comp_list = [c.strip() for c in components.split(",") if c.strip()]
    elif components:
        comp_list = list(components)
    elif hasattr(sc, "dahlia_digital_salon") and sc.dahlia_digital_salon.target_components:
        comp_list = [c.strip() for c in sc.dahlia_digital_salon.target_components.split(",") if c.strip()]
    else:
        comp_list = ["top_bun"]

    cmd = [
        str(py_exe),
        str(script),
        "--mode", mode,
        "--base_groom_npz", str(base_npz),
        "--component_labels_npz", str(labels_npz),
        "--component_manifest", str(manifest_json),
        "--metahuman_npz", str(mh_npz),
        "--out_dir", str(salon_dir),
        "--components", ",".join(comp_list),
        "--sim_steps", str(int(sim_steps)),
        "--max_turns", str(int(max_turns)),
    ]
    if mv_dir is not None:
        cmd.extend(["--multiview_dir", str(mv_dir)])
    if message:
        cmd.extend(["--message", str(message)])
    if reset_from_bun:
        cmd.append("--reset_from_bun")
    if overrides:
        ov_path = salon_dir / "_ui_overrides.json"
        ov_path.write_text(json.dumps(overrides, indent=2), encoding="utf-8")
        cmd.extend(["--overrides_json", str(ov_path)])

    proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Digital Salon CUDA runner failed (rc={proc.returncode}):\n{proc.stderr[-1500:]}\n{proc.stdout[-800:]}"
        )

    if mode == "reset":
        rev = revert_hair_to_baseline(scene=sc, hair_name=hair_name)
        if hasattr(sc, "dahlia_digital_salon"):
            sc.dahlia_digital_salon.last_copilot_reply = "Tony Sensei: Reset back to original MetaHuman hair bun baseline!"
        return {"ok": True, "mode": "reset", "revert": rev, "stdout": proc.stdout[-1200:]}

    man_path = salon_dir / "DigitalSalonManifest.json"
    manifest = json.loads(man_path.read_text(encoding="utf-8")) if man_path.is_file() else {}
    conv_path = salon_dir / "conversation_log.json"
    conv_log = json.loads(conv_path.read_text(encoding="utf-8")) if conv_path.is_file() else []
    if conv_log and hasattr(sc, "dahlia_digital_salon"):
        sc.dahlia_digital_salon.last_copilot_reply = f"Tony Sensei: {conv_log[-1].get('copilot_reply', '')}"
    _sync_props_from_manifest(sc, manifest)

    apply_res = None
    verify_res = None
    if apply_to_scene and (salon_dir / "hybrid_strands.npz").is_file():
        apply_res = apply_hybrid_groom_bundle(salon_dir, scene=sc, hair_name=hair_name, inherit_original_material=True)
        # Apply Digital Salon `HairThickness` variation strictly to generated curves (untouched MetaHuman hair stays 1.0x!)
        _apply_digital_salon_thickness_attribute(
            scene=sc,
            hair_name=hair_name,
            thickness_scale=float(manifest.get("groom_params", {}).get("hair_thickness_scale", 0.92)),
        )
        verify_res = verify_hair_integrity(scene=sc, hair_name=hair_name)

    return {
        "ok": True,
        "mode": mode,
        "salon_dir": str(salon_dir),
        "manifest": manifest,
        "last_turn": conv_log[-1] if conv_log else None,
        "apply": apply_res,
        "verify": verify_res,
        "stdout": proc.stdout[-1500:],
    }


def _apply_digital_salon_thickness_attribute(
    scene: bpy.types.Scene,
    hair_name: str | None = None,
    thickness_scale: float = 0.92,
) -> None:
    """Author per-strand Digital Salon `HairThickness` (`ds_thickness_scale`) on generated curves only (baseline = 1.0)."""
    import numpy as np

    found = find_scene_metahuman_objects(scene, hair_name)
    hair_obj = found["hair"]
    if hair_obj is None or hair_obj.type != "CURVES":
        return
    cdata = hair_obj.data
    n_c = len(cdata.curves)
    if n_c == 0:
        return

    is_gen_attr = cdata.attributes.get("i2h_is_generated")
    if is_gen_attr is None or len(is_gen_attr.data) != n_c:
        return
    ig = np.empty(n_c, dtype=np.int32)
    is_gen_attr.data.foreach_get("value", ig)

    rng = np.random.default_rng(2031)
    scales = np.ones(n_c, dtype=np.float32)
    gen_mask = ig == 1
    if np.any(gen_mask):
        # Natural biological strand-thickness variation: whisper-fine wispy outer fibers + full core strands!
        var = rng.uniform(0.68, 1.12, size=int(gen_mask.sum())).astype(np.float32)
        scales[gen_mask] = np.clip(float(thickness_scale) * var, 0.45, 1.50)

    t_attr = cdata.attributes.get("ds_thickness_scale")
    if t_attr is not None:
        cdata.attributes.remove(t_attr)
    t_attr = cdata.attributes.new(name="ds_thickness_scale", type="FLOAT", domain="CURVE")
    t_attr.data.foreach_set("value", scales)

    # Wire non-destructively into CA_GroomAssembly `Set Curve Radius` (with Exists-Switch fallback = 1.0!)
    for mod in hair_obj.modifiers:
        if mod.type == "NODES" and mod.node_group:
            ng = mod.node_group
            if ng.nodes.get("DS_ThicknessAttr") is not None:
                break
            set_rad = next((n for n in ng.nodes if n.type == "SET_CURVE_RADIUS"), None)
            if set_rad is None or not set_rad.inputs["Radius"].is_linked:
                break
            orig_from = set_rad.inputs["Radius"].links[0].from_socket
            n_attr = ng.nodes.new("GeometryNodeInputNamedAttribute")
            n_attr.name = "DS_ThicknessAttr"
            n_attr.data_type = "FLOAT"
            n_attr.inputs["Name"].default_value = "ds_thickness_scale"

            n_sw = ng.nodes.new("GeometryNodeSwitch")
            n_sw.name = "DS_ThicknessFallback"
            n_sw.input_type = "FLOAT"
            n_sw.inputs["False"].default_value = 1.0
            ng.links.new(n_attr.outputs["Exists"], n_sw.inputs["Switch"])
            ng.links.new(n_attr.outputs["Attribute"], n_sw.inputs["True"])

            n_mul = ng.nodes.new("ShaderNodeMath")
            n_mul.name = "DS_ThicknessMul"
            n_mul.operation = "MULTIPLY"
            ng.links.new(orig_from, n_mul.inputs[0])
            ng.links.new(n_sw.outputs["Output"], n_mul.inputs[1])
            ng.links.new(n_mul.outputs["Value"], set_rad.inputs["Radius"])
            break


def digital_salon_chat(
    message: str,
    overrides: dict[str, Any] | None = None,
    scene: bpy.types.Scene | None = None,
    hair_name: str | None = None,
    multiview_dir: str | Path | None = None,
    components: list[str] | str | None = None,
    sim_steps: int = 28,
    pytorch_python: str | Path | None = None,
) -> dict[str, Any]:
    """Send a fine-control conversational prompt to Digital Salon Copilot (Tony Sensei) and update Blender hair."""
    return _run_digital_salon_cli(
        mode="chat",
        scene=scene,
        hair_name=hair_name,
        components=components,
        multiview_dir=multiview_dir,
        message=message,
        sim_steps=sim_steps,
        overrides=overrides,
        pytorch_python=pytorch_python,
        apply_to_scene=True,
    )


def digital_salon_simulate(
    sim_steps: int = 28,
    overrides: dict[str, Any] | None = None,
    scene: bpy.types.Scene | None = None,
    hair_name: str | None = None,
    multiview_dir: str | Path | None = None,
    components: list[str] | str | None = None,
    pytorch_python: str | Path | None = None,
) -> dict[str, Any]:
    """Run Digital Salon CUDA physics simulation (`Implicit + SDF + FLIP/PIC`) and apply settled strands to Blender."""
    return _run_digital_salon_cli(
        mode="simulate",
        scene=scene,
        hair_name=hair_name,
        components=components,
        multiview_dir=multiview_dir,
        sim_steps=sim_steps,
        overrides=overrides,
        pytorch_python=pytorch_python,
        apply_to_scene=True,
    )


def digital_salon_auto_refine(
    multiview_dir: str | Path | None = None,
    max_turns: int = 7,
    reset_from_bun: bool = True,
    scene: bpy.types.Scene | None = None,
    hair_name: str | None = None,
    components: list[str] | str | None = None,
    pytorch_python: str | Path | None = None,
) -> dict[str, Any]:
    """Run automated multi-turn Stylist <-> Tony Sensei conversation against 4-view references starting from hair bun."""
    sc = scene or bpy.context.scene
    if reset_from_bun:
        revert_hair_to_baseline(scene=sc, hair_name=hair_name)
    return _run_digital_salon_cli(
        mode="auto_refine",
        scene=sc,
        hair_name=hair_name,
        components=components,
        multiview_dir=multiview_dir,
        max_turns=max_turns,
        reset_from_bun=reset_from_bun,
        pytorch_python=pytorch_python,
        apply_to_scene=True,
    )


def digital_salon_reset_bun(
    scene: bpy.types.Scene | None = None,
    hair_name: str | None = None,
    pytorch_python: str | Path | None = None,
) -> dict[str, Any]:
    """Revert scene hair & Digital Salon session cleanly back to the original MetaHuman hair bun baseline."""
    return _run_digital_salon_cli(
        mode="reset",
        scene=scene,
        hair_name=hair_name,
        pytorch_python=pytorch_python,
        apply_to_scene=False,
    )


def digital_salon_status(scene: bpy.types.Scene | None = None) -> dict[str, Any]:
    """Return current Digital Salon session state, conversation transcript summary, and hair integrity."""
    sc = scene or bpy.context.scene
    _, salon_dir = _resolve_salon_workspace(sc)
    st_p = salon_dir / "session_state.json"
    conv_p = salon_dir / "conversation_log.json"
    found = find_scene_metahuman_objects(sc)
    return {
        "ok": True,
        "salon_dir": str(salon_dir),
        "hair_object": found["hair"].name if found["hair"] else None,
        "session_state": json.loads(st_p.read_text(encoding="utf-8")) if st_p.is_file() else {},
        "conversation_turns": len(json.loads(conv_p.read_text(encoding="utf-8"))) if conv_p.is_file() else 0,
        "integrity": verify_hair_integrity(scene=sc),
    }
