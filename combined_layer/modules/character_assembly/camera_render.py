"""Cinematic Portrait Camera Rig & Render Speed/Quality Optimization Presets."""

from __future__ import annotations

import logging
from typing import Any

import bpy
from mathutils import Vector

from .constants import (
    CAMERA_ASPECT_RESOLUTIONS,
    CAMERA_FOCUS_NAME,
    CAMERA_NAME,
    CAMERA_PRESETS,
)


logger = logging.getLogger(__name__)
CAMERA_AIM_NAME = "CA_Camera_Aim"


def compute_character_eye_focus_point(character_name: str) -> Vector:
    """Compute world-space midpoint on the front iris plane for tack-sharp eye DOF."""
    eye_l = bpy.data.objects.get(f"{character_name}_eyeLeft_lod0_mesh")
    eye_r = bpy.data.objects.get(f"{character_name}_eyeRight_lod0_mesh")
    if (
        eye_l is not None
        and eye_r is not None
        and isinstance(eye_l.data, bpy.types.Mesh)
        and isinstance(eye_r.data, bpy.types.Mesh)
        and len(eye_l.data.vertices) > 0
        and len(eye_r.data.vertices) > 0
    ):
        cl = sum((eye_l.matrix_world @ v.co for v in eye_l.data.vertices), Vector()) / len(eye_l.data.vertices)
        cr = sum((eye_r.matrix_world @ v.co for v in eye_r.data.vertices), Vector()) / len(eye_r.data.vertices)
        mid = (cl + cr) * 0.5
        return Vector((mid.x, mid.y - 0.010, mid.z))

    head = bpy.data.objects.get(f"{character_name}_head_lod0_mesh")
    if head is not None and isinstance(head.data, bpy.types.Mesh) and len(head.data.vertices) > 0:
        pts = [head.matrix_world @ v.co for v in head.data.vertices]
        min_z = min(p.z for p in pts)
        max_z = max(p.z for p in pts)
        min_y = min(p.y for p in pts)
        return Vector((0.0, min_y + 0.03, min_z + (max_z - min_z) * 0.62))

    return Vector((0.0, -0.10, 1.68))


def _compute_character_vertical_bounds(character_name: str) -> tuple[float, float, float]:
    """Return `(chin_or_neck_min_z, top_with_hair_max_z, body_min_z)` in world meters."""
    head = bpy.data.objects.get(f"{character_name}_head_lod0_mesh")
    body = bpy.data.objects.get(f"{character_name}_body_lod0_mesh")
    groom_col = bpy.data.collections.get(f"{character_name}_grooms")

    head_min_z = 1.50
    top_max_z = 1.80
    body_min_z = 0.0

    if head is not None and isinstance(head.data, bpy.types.Mesh) and len(head.data.vertices) > 0:
        zs = [(head.matrix_world @ v.co).z for v in head.data.vertices]
        # Head mesh terminates right at the collarbone/clavicle line (~1.41m)
        head_min_z = min(zs)
        top_max_z = max(zs)

    if groom_col is not None:
        for g_obj in groom_col.objects:
            if g_obj.type == "CURVES" and isinstance(g_obj.data, bpy.types.Curves) and len(g_obj.data.points) > 0:
                # Sample every 16th point for instant bounds even on 1M-point hair grooms
                pts = g_obj.data.points
                step = max(1, len(pts) // 4000)
                gz_max = max((g_obj.matrix_world @ pts[i].position).z for i in range(0, len(pts), step))
                top_max_z = max(top_max_z, gz_max)

    if body is not None and isinstance(body.data, bpy.types.Mesh) and len(body.data.vertices) > 0:
        bzs = [(body.matrix_world @ v.co).z for v in body.data.vertices]
        body_min_z = min(bzs)

    return head_min_z, top_max_z, body_min_z


def setup_cinematic_camera(
    scene: bpy.types.Scene,
    character_name: str,
    preset_key: str = "PORTRAIT_85",
    aspect_key: str = "PORTRAIT_WALKTHROUGH",
    only_if_missing: bool = False,
) -> tuple[bpy.types.Object | None, bpy.types.Object | None]:
    """Create or update `CA_Portrait_Camera`, DOF focus on eyes, and exact aspect-aware framing.

    Separates:
    - `CA_Camera_Focus` (placed directly on the irises for razor-sharp f/2.2 Depth of Field), and
    - `CA_Camera_Aim` (placed at the vertical midpoint of `[shoulders .. top_of_hair_bun + headroom]`
      so the full hair updo, chin, and shoulders fit inside ANY aspect ratio with Rule-of-Thirds eye placement!).
    """
    if only_if_missing and scene.camera is not None:
        return scene.camera, bpy.data.objects.get(CAMERA_FOCUS_NAME)

    # 1. Apply selected Portrait / Cinema aspect resolution
    if aspect_key in CAMERA_ASPECT_RESOLUTIONS:
        res_x, res_y = CAMERA_ASPECT_RESOLUTIONS[aspect_key]
        scene.render.resolution_x = res_x
        scene.render.resolution_y = res_y
        scene.render.resolution_percentage = 100

    res_x = max(1, scene.render.resolution_x)
    res_y = max(1, scene.render.resolution_y)

    preset = CAMERA_PRESETS.get(preset_key, CAMERA_PRESETS["PORTRAIT_85"])
    eye_focus = compute_character_eye_focus_point(character_name)
    chin_z, hair_top_z, body_min_z = _compute_character_vertical_bounds(character_name)

    z_top = hair_top_z + preset["top_headroom"]
    if preset_key == "FULL_35":
        z_bottom = body_min_z - 0.04
    else:
        z_bottom = chin_z + preset["bottom_from_neck_base"]

    span_height = max(0.20, z_top - z_bottom)
    aim_z = 0.5 * (z_top + z_bottom)

    # 2. Compute exact camera distance from lens focal length & Blender's HORIZONTAL sensor geometry
    sensor_w = preset["sensor_width"]
    lens_mm = preset["lens"]
    effective_sensor_h = sensor_w * (res_y / res_x)
    distance = (span_height * 1.02) * (lens_mm / effective_sensor_h)

    # 3. Eye DOF Focus Empty (`CA_Camera_Focus` — stays locked on irises!)
    focus_obj = bpy.data.objects.get(CAMERA_FOCUS_NAME)
    if focus_obj is None:
        focus_obj = bpy.data.objects.new(CAMERA_FOCUS_NAME, None)
        focus_obj.empty_display_type = "SPHERE"
        focus_obj.empty_display_size = 0.02
    if focus_obj.name not in scene.collection.objects:
        scene.collection.objects.link(focus_obj)
    focus_obj.location = eye_focus

    # 4. Framing Aim Empty (`CA_Camera_Aim` — centers frame from shoulders to top of hair bun!)
    aim_obj = bpy.data.objects.get(CAMERA_AIM_NAME)
    if aim_obj is None:
        aim_obj = bpy.data.objects.new(CAMERA_AIM_NAME, None)
        aim_obj.empty_display_type = "PLAIN_AXES"
        aim_obj.empty_display_size = 0.02
    if aim_obj.name not in scene.collection.objects:
        scene.collection.objects.link(aim_obj)
    aim_obj.location = Vector((eye_focus.x, eye_focus.y + 0.04, aim_z))
    aim_obj.hide_set(True)

    # 5. Camera Object
    cam_obj = bpy.data.objects.get(CAMERA_NAME)
    if cam_obj is None or cam_obj.type != "CAMERA":
        cam_data = bpy.data.cameras.new(CAMERA_NAME)
        cam_obj = bpy.data.objects.new(CAMERA_NAME, cam_data)
    else:
        cam_data = cam_obj.data  # type: ignore[assignment]

    if cam_obj.name not in scene.collection.objects:
        scene.collection.objects.link(cam_obj)

    cam_obj.location = Vector(
        (
            aim_obj.location.x + preset["side_offset"],
            aim_obj.location.y - distance,
            aim_z,
        )
    )

    con_name = "CA_AimAtFocus"
    track = cam_obj.constraints.get(con_name)
    if track is None:
        track = cam_obj.constraints.new(type="TRACK_TO")
        track.name = con_name
    track.target = aim_obj
    track.track_axis = "TRACK_NEGATIVE_Z"
    track.up_axis = "UP_Y"

    cam_data.sensor_fit = "HORIZONTAL"
    cam_data.sensor_width = sensor_w
    cam_data.lens = lens_mm
    cam_data.clip_start = 0.02
    cam_data.clip_end = 100.0
    cam_data.passepartout_alpha = 0.90
    if hasattr(cam_data, "show_composition_thirds"):
        cam_data.show_composition_thirds = True

    cam_data.dof.use_dof = True
    cam_data.dof.focus_object = focus_obj
    cam_data.dof.aperture_fstop = preset["fstop"]
    cam_data.dof.aperture_blades = 9
    cam_data.dof.aperture_ratio = 1.0

    scene.camera = cam_obj
    return cam_obj, focus_obj


def apply_cinematic_render_settings(
    scene: bpy.types.Scene,
    preset: str = "CYCLES_BALANCED",
    configure_gpu: bool = False,
) -> None:
    """Apply cinematic color management, hair curve shape, bounce clamping, and denoising."""
    if hasattr(scene, "view_settings"):
        for vt in ("AgX", "Filmic"):
            try:
                scene.view_settings.view_transform = vt
                break
            except TypeError:
                continue
        for look in ("AgX - Medium High Contrast", "Medium High Contrast", "None"):
            try:
                scene.view_settings.look = look
                break
            except TypeError:
                continue
        scene.view_settings.exposure = 0.0

    scene.render.use_persistent_data = True

    if preset == "EEVEE_CINEMATIC":
        for eng in ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT"):
            try:
                scene.render.engine = eng
                break
            except TypeError:
                continue
        eevee = getattr(scene, "eevee", None)
        if eevee is not None:
            if hasattr(eevee, "taa_render_samples"):
                eevee.taa_render_samples = 64
            if hasattr(eevee, "use_raytracing"):
                eevee.use_raytracing = True
        return

    try:
        scene.render.engine = "CYCLES"
    except TypeError as exc:
        logger.warning(f"Could not switch engine to CYCLES: {exc}")
        return

    cycles: Any = getattr(scene, "cycles", None)
    if cycles is None:
        return

    cycles.use_adaptive_sampling = True
    cycles.use_denoising = True
    cycles.pixel_filter_type = "BLACKMAN_HARRIS"
    cycles.filter_width = 1.05 if preset == "CYCLES_ULTRA" else 1.15
    if hasattr(cycles, "adaptive_min_samples"):
        cycles.adaptive_min_samples = 64 if preset == "CYCLES_ULTRA" else 24
    for denoiser in ("OPENIMAGEDENOISE", "OPTIX"):
        try:
            cycles.denoiser = denoiser
            break
        except TypeError:
            continue
    if hasattr(cycles, "denoising_input_passes"):
        try:
            cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
        except TypeError:
            pass
    if hasattr(cycles, "use_light_tree"):
        cycles.use_light_tree = True

    cycles.sample_clamp_direct = 0.0
    cycles.sample_clamp_indirect = 10.0

    curves_settings: Any = getattr(scene, "cycles_curves", None)

    if preset == "CYCLES_FAST":
        cycles.samples = 48
        cycles.adaptive_threshold = 0.03
        cycles.preview_samples = 24
        cycles.max_bounces = 6
        cycles.diffuse_bounces = 2
        cycles.glossy_bounces = 3
        cycles.transmission_bounces = 4
        cycles.volume_bounces = 0
        cycles.transparent_max_bounces = 8
        if curves_settings is not None:
            curves_settings.shape = "RIBBONS"
            curves_settings.subdivisions = 2
    elif preset == "CYCLES_ULTRA":
        cycles.samples = 384
        cycles.adaptive_threshold = 0.007
        cycles.preview_samples = 64
        cycles.max_bounces = 12
        cycles.diffuse_bounces = 4
        cycles.glossy_bounces = 6
        cycles.transmission_bounces = 8
        cycles.volume_bounces = 0
        cycles.transparent_max_bounces = 24
        if curves_settings is not None:
            curves_settings.shape = "THICK"
            curves_settings.subdivisions = 3
    else:  # CYCLES_BALANCED
        cycles.samples = 128
        cycles.adaptive_threshold = 0.015
        cycles.preview_samples = 32
        cycles.max_bounces = 8
        cycles.diffuse_bounces = 3
        cycles.glossy_bounces = 4
        cycles.transmission_bounces = 6
        cycles.volume_bounces = 0
        cycles.transparent_max_bounces = 12
        if curves_settings is not None:
            curves_settings.shape = "RIBBONS"
            curves_settings.subdivisions = 3

    cycles.caustics_reflective = False
    cycles.caustics_refractive = False
    cycles.blur_glossy = 0.5

    if configure_gpu:
        configure_cycles_gpu_device(scene)


def configure_cycles_gpu_device(scene: bpy.types.Scene) -> str:
    """Auto-detect and enable the fastest Cycles GPU backend (OPTIX > CUDA > HIP > METAL > ONEAPI)."""
    cycles: Any = getattr(scene, "cycles", None)
    prefs = bpy.context.preferences
    cprefs_addon = prefs.addons.get("cycles") if prefs else None
    if cycles is None or cprefs_addon is None:
        return "CPU"

    cprefs: Any = cprefs_addon.preferences
    for backend in ("OPTIX", "CUDA", "HIP", "METAL", "ONEAPI"):
        try:
            cprefs.compute_device_type = backend
            cprefs.get_devices()
            gpu_devices = [d for d in cprefs.devices if d.type != "CPU"]
            if gpu_devices:
                for d in cprefs.devices:
                    d.use = d.type != "CPU"
                cycles.device = "GPU"
                logger.info(f"Configured Cycles GPU backend: {backend} ({[d.name for d in gpu_devices]})")
                return backend
        except Exception:
            continue

    cycles.device = "CPU"
    return "CPU"
