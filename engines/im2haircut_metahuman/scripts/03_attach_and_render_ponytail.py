"""Attach the Im2Haircut-generated ponytail groom to active MetaHuman, save `dahlia_ponytail_groom.blend`, and render Cycles shots."""

from __future__ import annotations

import json
import math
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


def _aim_camera(
    scene: bpy.types.Scene,
    target_pt: Vector,
    yaw_deg: float,
    pitch_deg: float,
    dist_m: float,
    focal_mm: float = 95.0,
) -> None:
    cam = bpy.data.objects.get("CA_Portrait_Camera") or scene.camera
    aim = bpy.data.objects.get("CA_Camera_Aim")
    focus = bpy.data.objects.get("CA_Camera_Focus")
    if cam is None:
        return
    if aim is not None:
        aim.location = target_pt
    if focus is not None:
        focus.location = Vector((0.0, -0.095, target_pt.z + 0.03))
    cam.data.sensor_fit = "HORIZONTAL"
    cam.data.sensor_width = 36.0
    cam.data.lens = focal_mm

    cy = math.radians(yaw_deg)
    cp = math.radians(pitch_deg)
    cam_dir = Vector((math.sin(cy) * math.cos(cp), -math.cos(cy) * math.cos(cp), math.sin(cp)))
    cam.location = target_pt + cam_dir * dist_m
    if aim is None:
        direction = (target_pt - cam.location).normalized()
        cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    bpy.context.view_layer.update()


def main() -> None:
    if not hasattr(bpy.types.Scene, "im2haircut_metahuman"):
        try:
            from bl_ext.user_default.dahlia_studio.modules import im2haircut_metahuman as _i2h
            _i2h.register()
        except ImportError:
            import im2haircut_metahuman as _i2h
            _i2h.register()

    scene = bpy.context.scene
    props = scene.im2haircut_metahuman
    bundle_dir = REPO_ROOT / "outputs" / "dahlia_ponytail"
    renders_dir = REPO_ROOT / "outputs" / "renders"
    renders_dir.mkdir(parents=True, exist_ok=True)

    # Keep `dahlia_char` eyebrows/lashes & sculpted head intact, hide old bun updo via Replace toggle!
    props.character_name = "dahlia_char"
    props.reference_image_path = str(ENGINE_ROOT / "references" / "ponytail_raw.jpg")
    props.groom_bundle_dir = str(bundle_dir)
    props.hide_original_hair = True
    props.surface_deform = True
    props.enable_simulation = True
    props.show_guides = False
    props.radius_scale = 1.0
    props.bendiness = 0.14
    props.damping = 2.4

    # If facial_micro_tuning left `bald_reference_mode = True` on scene properties, uncheck it cleanly
    if hasattr(scene, "facial_micro_tuning"):
        scene.facial_micro_tuning.bald_reference_mode = False

    res = bpy.ops.i2h.attach_bundle("EXEC_DEFAULT")
    print(f"[I2H Blend] Attach result: {res}")

    # Subtle studio rim light on ponytail crown/tail silhouette so glossy S-waves read dramatically!
    rim_name = "I2H_Ponytail_BackRim"
    rim = bpy.data.objects.get(rim_name)
    if rim is None:
        ldata = bpy.data.lights.new(name=rim_name, type="AREA")
        ldata.shape = "DISK"
        ldata.size = 0.65
        ldata.energy = 14.0
        ldata.color = (1.0, 0.96, 0.90)
        rim = bpy.data.objects.new(rim_name, ldata)
        scene.collection.objects.link(rim)
    rim.location = Vector((-0.55, 0.72, 1.98))
    rim.rotation_euler = (Vector((0.0, 0.04, 1.66)) - rim.location).to_track_quat("-Z", "Y").to_euler()

    _configure_cycles_gpu(scene, samples=96, res_x=924, res_y=1116)
    head_obj = bpy.data.objects["dahlia_char_head_lod0_mesh"]
    z_top = max(v.co.z for v in head_obj.data.vertices)
    target = Vector((0.0, 0.015, z_top - 0.17))

    # 1. Three-Quarter View Matching `elegant_ponytail_ref.jpg` Angle (`yaw ~ -58°` showing slick crown + wrap tie + cascade!)
    _aim_camera(scene, target, yaw_deg=-58.0, pitch_deg=6.0, dist_m=1.28, focal_mm=92.0)
    scene.render.filepath = str(renders_dir / "01_ponytail_three_quarter_match.png")
    bpy.ops.render.render(write_still=True)

    # 2. Pure Side Profile (`yaw = -88°`) showcasing sleek pullback, wrap collar, and S-wave silhouette behind shoulders
    _aim_camera(scene, target, yaw_deg=-88.0, pitch_deg=4.0, dist_m=1.34, focal_mm=92.0)
    scene.render.filepath = str(renders_dir / "02_ponytail_side_profile.png")
    bpy.ops.render.render(write_still=True)

    # 3. Back-Quarter Editorial View (`yaw = +145°`) showing full wrap elastic & silky cascade
    _aim_camera(scene, target, yaw_deg=145.0, pitch_deg=6.0, dist_m=1.32, focal_mm=92.0)
    scene.render.filepath = str(renders_dir / "03_ponytail_back_three_quarter.png")
    bpy.ops.render.render(write_still=True)

    # 4. Front Portrait Beauty Shot (`yaw = -8°`) showing sleek hairline, wispy tendrils & camera gaze
    _aim_camera(scene, Vector((0.0, -0.02, z_top - 0.15)), yaw_deg=-8.0, pitch_deg=-8.0, dist_m=1.08, focal_mm=105.0)
    scene.render.filepath = str(renders_dir / "04_ponytail_front_portrait.png")
    bpy.ops.render.render(write_still=True)

    # Leave active camera at flattering 3/4 portrait showcase angle before saving `dahlia_ponytail_groom.blend`
    _aim_camera(scene, target, yaw_deg=-52.0, pitch_deg=4.0, dist_m=1.22, focal_mm=92.0)

    target_blend = WORKSPACE / "dahlia_ponytail_groom.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(target_blend))
    print(f"[I2H Complete] Saved MetaHuman ponytail groom blend -> {target_blend}")


if __name__ == "__main__":
    main()
