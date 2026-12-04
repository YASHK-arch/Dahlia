"""Apply the Facial Micro-Tuning bundle to `dahlia_assembled.blend`, save `dahlia_micro_tuned.blend`, and render Cycles GPU verification shots."""

from __future__ import annotations

from pathlib import Path
import sys
import bpy
from mathutils import Vector

ENGINE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[3]
WORKSPACE = REPO_ROOT
ADDON_PARENT = REPO_ROOT / "combined_layer" / "modules"
if str(ADDON_PARENT) not in sys.path:
    sys.path.insert(0, str(ADDON_PARENT))


def _configure_cycles_gpu(scene: bpy.types.Scene, samples: int = 96, res_x: int = 924, res_y: int = 1116) -> None:
    scene.render.engine = "CYCLES"
    scene.render.resolution_x = res_x
    scene.render.resolution_y = res_y
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"

    # Enable OPTIX / CUDA on RTX 5080
    prefs = bpy.context.preferences.addons.get("cycles")
    if prefs is not None:
        cprefs = prefs.preferences
        for dev_type in ("OPTIX", "CUDA"):
            try:
                cprefs.compute_device_type = dev_type
                cprefs.get_devices()
                has_gpu = False
                for d in cprefs.devices:
                    if d.type in {"OPTIX", "CUDA"}:
                        d.use = True
                        has_gpu = True
                    else:
                        d.use = False
                if has_gpu:
                    scene.cycles.device = "GPU"
                    print(f"[Cycles] Activated GPU backend: {dev_type}")
                    break
            except Exception:
                continue

    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    try:
        scene.cycles.denoiser = "OPENIMAGEDENOISE"
    except Exception:
        pass


def _frame_portrait_shot(
    scene: bpy.types.Scene,
    character_name: str,
    focal_mm: float,
    yaw_deg: float = 0.0,
    include_hair_bun: bool = False,
) -> None:
    """Position `CA_Portrait_Camera` & `CA_Camera_Aim` cleanly to match `test_face` framing (2x exact 462x558 aspect!)."""
    import math
    cam = bpy.data.objects.get("CA_Portrait_Camera") or scene.camera
    aim = bpy.data.objects.get("CA_Camera_Aim")
    focus = bpy.data.objects.get("CA_Camera_Focus")
    head = bpy.data.objects.get(f"{character_name}_head_lod0_mesh")
    eye_l = bpy.data.objects.get(f"{character_name}_eyeLeft_lod0_mesh")
    eye_r = bpy.data.objects.get(f"{character_name}_eyeRight_lod0_mesh")

    if cam is None or head is None:
        return

    dg = bpy.context.evaluated_depsgraph_get()
    eh = head.evaluated_get(dg)
    everts = eh.data.vertices
    zs = [(eh.matrix_world @ everts[i].co).z for i in range(0, len(everts), 4)]
    z_top = max(zs) + (0.075 if include_hair_bun else 0.024)
    z_bot = z_top - (0.485 if include_hair_bun else 0.395)
    aim_z = 0.5 * (z_top + z_bot)
    span_h = z_top - z_bot

    if eye_l is not None and eye_r is not None:
        el_c = sum((eye_l.matrix_world @ v.co for v in eye_l.data.vertices), Vector()) / len(eye_l.data.vertices)
        er_c = sum((eye_r.matrix_world @ v.co for v in eye_r.data.vertices), Vector()) / len(eye_r.data.vertices)
        eye_mid = 0.5 * (el_c + er_c)
        if focus is not None:
            focus.location = Vector((eye_mid.x, eye_mid.y - 0.010, eye_mid.z))

    target_pt = Vector((0.0, -0.025, aim_z))
    if aim is not None:
        aim.location = target_pt

    sensor_w = 36.0
    cam.data.sensor_fit = "HORIZONTAL"
    cam.data.sensor_width = sensor_w
    cam.data.lens = focal_mm
    eff_sensor_h = sensor_w * (scene.render.resolution_y / scene.render.resolution_x)
    dist = (span_h * 1.03) * (focal_mm / eff_sensor_h)

    phi = math.radians(yaw_deg)
    cam.location = Vector((
        target_pt.x + dist * math.sin(phi),
        target_pt.y - dist * math.cos(phi),
        aim_z + 0.008,
    ))
    bpy.context.view_layer.update()


def main() -> None:
    if not hasattr(bpy.types.Scene, "facial_micro_tuning"):
        import facial_micro_tuning as _fmt
        _fmt.register()
        from facial_micro_tuning.apply_tuning import (
            aim_eyes_directly_at_camera,
            apply_reference_studio_optics_and_lighting,
            set_bald_reference_mode,
            set_camera_from_solved_view,
        )
    else:
        try:
            from bl_ext.user_default.dahlia_studio.modules.facial_micro_tuning.apply_tuning import (
                aim_eyes_directly_at_camera,
                apply_reference_studio_optics_and_lighting,
                set_bald_reference_mode,
                set_camera_from_solved_view,
            )
        except ImportError:
            from facial_micro_tuning.apply_tuning import (
                aim_eyes_directly_at_camera,
                apply_reference_studio_optics_and_lighting,
                set_bald_reference_mode,
                set_camera_from_solved_view,
            )

    import json
    import numpy as np

    scene = bpy.context.scene
    props = scene.facial_micro_tuning
    bundle_dir = REPO_ROOT / "outputs" / "dahlia_micro_tuned"
    renders_dir = REPO_ROOT / "outputs" / "renders"
    renders_dir.mkdir(parents=True, exist_ok=True)

    props.character_name = "dahlia_char"
    props.tuning_bundle_dir = str(bundle_dir)
    props.reference_images_dir = str(WORKSPACE / "test_face")
    props.sculpt_strength = 1.0
    props.mood_strength = 1.0
    props.detail_pore_strength = 0.34
    props.sss_scale = 0.0072
    props.match_studio_mood = True

    summary = json.loads((bundle_dir / "TuningBundleManifest.json").read_text(encoding="utf-8"))["solved_summary"]
    solved = dict(np.load(bundle_dir / "solved_shape_and_mood.npz"))
    focal_mm = float(solved["focal_mm"][0])

    # 0. Render BEFORE baseline under the EXACT solved 6-DoF reference camera (`R_w2c[0]`, `cam_pos[0]`)!
    _configure_cycles_gpu(scene, samples=72, res_x=924, res_y=1116)
    apply_reference_studio_optics_and_lighting(scene, "dahlia_char", summary, solved_npz=solved)
    set_bald_reference_mode("dahlia_char", True)
    set_camera_from_solved_view(scene, solved["R_w2c"][0], solved["cam_pos"][0], focal_mm, "dahlia_char")
    bpy.context.view_layer.update()
    scene.render.filepath = str(renders_dir / "00_before_vanilla_bald_front.png")
    bpy.ops.render.render(write_still=True)

    # Create pure untextured Grey Sculpt-Clay material (ZERO normal maps, ZERO textures — pure 3D geometry check!)
    clay_mat = bpy.data.materials.new(name="TMP_FMT_PureSculptClay")
    bsdf_clay = next((n for n in clay_mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf_clay is not None:
        bsdf_clay.inputs["Base Color"].default_value = (0.42, 0.42, 0.43, 1.0)
        bsdf_clay.inputs["Roughness"].default_value = 0.34

    # Render Close-up BEFORE Clay (24k LOD0 vertices — untextured smooth lips & skin)
    r0 = solved["R_w2c"][0]
    p0 = solved["cam_pos"][0]
    fwd0 = r0[2]
    closeup_pos = p0 + fwd0 * 0.43 - np.array([0.0, 0.0, 0.038], dtype=np.float32)
    set_camera_from_solved_view(scene, r0, closeup_pos, focal_mm, "dahlia_char")
    bpy.context.view_layer.material_override = clay_mat
    bpy.context.view_layer.update()
    scene.render.filepath = str(renders_dir / "05_clay_before_sculpt.png")
    bpy.ops.render.render(write_still=True)
    bpy.context.view_layer.material_override = None

    # 1. Apply Complete Facial Micro-Tuning Bundle (including 1.54M-vertex Multires physical lip & pore sculpt!)
    props.enable_physical_multires = True
    props.physical_relief_scale = 1.0
    bpy.ops.fmt.apply_bundle("EXEC_DEFAULT")

    # Render Close-up AFTER Clay (1.54M Multires Level-3 physical vertices — ZERO normal/albedo maps!)
    set_bald_reference_mode("dahlia_char", True)
    set_camera_from_solved_view(scene, r0, closeup_pos, focal_mm, "dahlia_char")
    aim_eyes_directly_at_camera(scene, "dahlia_char")
    bpy.context.view_layer.material_override = clay_mat
    bpy.context.view_layer.update()
    scene.render.filepath = str(renders_dir / "06_clay_after_sculpt.png")
    bpy.ops.render.render(write_still=True)
    bpy.context.view_layer.material_override = None
    bpy.data.materials.remove(clay_mat)

    # 2. Render Tuned Bald Reference Views using the EXACT solved 6-DoF cameras (`vi=0` Front & `vi=1` Right Profile)!
    _configure_cycles_gpu(scene, samples=128, res_x=924, res_y=1116)
    props.bald_reference_mode = True
    set_bald_reference_mode("dahlia_char", True)

    set_camera_from_solved_view(scene, solved["R_w2c"][0], solved["cam_pos"][0], focal_mm, "dahlia_char")
    aim_eyes_directly_at_camera(scene, "dahlia_char")
    bpy.context.view_layer.update()
    scene.render.filepath = str(renders_dir / "01_after_tuned_bald_front.png")
    bpy.ops.render.render(write_still=True)

    # Reset eye gaze to straight-ahead anatomy on 3/4-profile view (`vi=1`) so profile gaze matches `test_face` profile!
    gui = bpy.data.objects.get("dahlia_char_face_gui")
    if gui and "CTRL_C_eye" in gui.pose.bones:
        gui.pose.bones["CTRL_C_eye"].location = (0.0, 0.0, 0.0)
        if hasattr(bpy.ops, "character_dna") and hasattr(bpy.ops.character_dna, "force_evaluate"):
            bpy.ops.character_dna.force_evaluate("EXEC_DEFAULT")
    set_camera_from_solved_view(scene, solved["R_w2c"][1], solved["cam_pos"][1], focal_mm, "dahlia_char")
    bpy.context.view_layer.update()
    scene.render.filepath = str(renders_dir / "02_after_tuned_bald_right_profile.png")
    bpy.ops.render.render(write_still=True)

    # 3. Restore Full Hair Groom Mode (`bald_reference_mode = False`) keeping the EXACT solved `-12.6 deg` pitch angle
    #    and locking eye gaze directly into the active portrait camera!
    props.bald_reference_mode = False
    set_bald_reference_mode("dahlia_char", False)
    r0 = solved["R_w2c"][0]
    p0 = solved["cam_pos"][0]
    fwd0 = r0[2]
    groom_pos = p0 - fwd0 * 0.22 + np.array([0.0, 0.0, 0.032], dtype=np.float32)
    set_camera_from_solved_view(scene, r0, groom_pos, focal_mm, "dahlia_char")
    aim_eyes_directly_at_camera(scene, "dahlia_char")
    bpy.context.view_layer.update()
    scene.render.filepath = str(renders_dir / "03_after_tuned_with_hair_front.png")
    bpy.ops.render.render(write_still=True)

    # Leave camera & eye contact locked on exact solved Front 6-DoF view when saving `dahlia_micro_tuned.blend`
    set_camera_from_solved_view(scene, r0, p0, focal_mm, "dahlia_char")
    aim_eyes_directly_at_camera(scene, "dahlia_char")
    bpy.context.view_layer.update()

    target_blend = WORKSPACE / "dahlia_micro_tuned.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(target_blend))
    print(f"[FMT Complete] Saved tuned Blender scene -> {target_blend}")


if __name__ == "__main__":
    main()
