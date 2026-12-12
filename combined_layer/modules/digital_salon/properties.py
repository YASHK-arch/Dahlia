"""Blender Scene PropertyGroup exposing Digital Salon CUDA physics & Tony Sensei Copilot controls."""

from __future__ import annotations

import bpy
from bpy.props import (
    BoolProperty,
    FloatProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)


class DahliaDigitalSalonProps(bpy.types.PropertyGroup):
    # Target Hair & Multi-View Reference Settings
    target_hair_object: StringProperty(
        name="Target Hair",
        description="Active MetaHuman CURVES object (auto-detected if blank)",
        default="",
    )
    target_components: StringProperty(
        name="Components",
        description="Comma-separated MetaHuman hair components to groom (e.g. top_bun)",
        default="top_bun",
    )
    multiview_refs_dir: StringProperty(
        name="Multi-View Refs Dir",
        description="Folder containing calibrated front/back/left/right.png + multiview_cameras.json",
        subtype="DIR_PATH",
        default="",
    )
    pytorch_python_exe: StringProperty(
        name="CUDA PyTorch Python",
        description="Python executable with CUDA PyTorch for Digital Salon GPU physics",
        subtype="FILE_PATH",
        default="",
    )

    # Agentic Conversational Fine Control ("Tony Sensei" Copilot)
    chat_prompt: StringProperty(
        name="Stylist Message",
        description="Conversational styling or physics instruction for Digital Salon Copilot (Tony Sensei)",
        default="Raise arch slightly, deepen natural S-waves, feather V-tips, and settle with gravity",
    )
    auto_refine_turns: IntProperty(
        name="Auto-Refine Turns",
        description="Number of automated Stylist <-> Tony Sensei multi-view refinement turns",
        default=7,
        min=2,
        max=12,
    )
    reset_from_bun_on_auto: BoolProperty(
        name="Restart From Hair Bun",
        description="Always restart automated refinement cleanly from the original MetaHuman hair bun baseline",
        default=True,
    )
    last_copilot_reply: StringProperty(
        name="Last Copilot Reply",
        default="Tony Sensei: Ready! Send a styling instruction or run Auto-Refine against 4-view refs.",
    )
    last_metrics_summary: StringProperty(
        name="Last Physics Metrics",
        default="",
    )

    # Digital Salon Physics Simulation Parameters (`HairSim.cu` / `SimulationParams`)
    sim_steps: IntProperty(name="Sim Steps", default=28, min=4, max=120)
    gravity: FloatProperty(name="Gravity (m/s^2)", default=9.81, min=0.0, max=25.0)
    edge_k: FloatProperty(name="Edge K (Stretch)", default=280.0, min=20.0, max=800.0)
    bend_k: FloatProperty(name="Bend K", default=120.0, min=10.0, max=400.0)
    torsion_k: FloatProperty(name="Torsion K", default=75.0, min=5.0, max=300.0)
    gravity_k: FloatProperty(name="Gravity K (Rest Memory)", default=20.0, min=1.0, max=120.0)
    damping: FloatProperty(name="Damping", default=3.2, min=0.2, max=12.0)
    friction: FloatProperty(name="Head/Shoulder Friction", default=3.5, min=0.0, max=15.0)
    flip_weight: FloatProperty(name="FLIP-PIC Weight", default=0.82, min=0.0, max=1.0)
    solid_collision: BoolProperty(name="Head/Shoulder SDF Collision", default=True)
    hair_collision: BoolProperty(name="Hair-Hair FLIP/PIC Volume", default=True)
    wind_x: FloatProperty(name="Wind X", default=0.0, min=-10.0, max=10.0)
    wind_y: FloatProperty(name="Wind Y", default=0.0, min=-10.0, max=10.0)
    wind_z: FloatProperty(name="Wind Z", default=0.0, min=-10.0, max=10.0)

    # Digital Salon Grooming & Perm Fine Controls
    tie_radius_mm: FloatProperty(name="Tie Radius (mm)", default=10.8, min=7.5, max=18.0)
    exit_pitch_deg: FloatProperty(name="Arch Exit Pitch (deg)", default=42.0, min=10.0, max=72.0)
    sweep_x_cm: FloatProperty(name="Lateral Sweep X (cm)", default=-6.8, min=-14.0, max=14.0)
    posterior_depth_cm: FloatProperty(name="Posterior Depth (cm)", default=10.4, min=5.5, max=16.0)
    tail_length_cm: FloatProperty(name="Tail Length (cm)", default=25.5, min=14.0, max=38.0)
    perm_wave_mm: FloatProperty(name="Perm S-Wave (mm)", default=17.5, min=0.0, max=30.0)
    perm_wave_freq: FloatProperty(name="Perm Wave Freq", default=2.85, min=0.6, max=4.2)
    spiral_rad_mm: FloatProperty(name="SpiralRad (mm)", default=5.5, min=0.0, max=18.0)
    spiral_impact: FloatProperty(name="SpiralImpact", default=0.42, min=0.0, max=1.0)
    lock_spacing: FloatProperty(name="Lock Spacing", default=1.32, min=0.65, max=2.0)
    ribbon_aspect: FloatProperty(name="Ribbon Flatness", default=1.95, min=0.7, max=3.0)
    clump_coherence: FloatProperty(name="Clump Coherence", default=0.54, min=0.25, max=0.92)
    interpolate_ratio: FloatProperty(name="InterpolateHair Ratio", default=0.24, min=0.0, max=0.55)
    parting_impact: FloatProperty(name="PartingImpact", default=0.28, min=0.0, max=1.0)
    dir_noise: FloatProperty(name="DirNoise", default=0.085, min=0.0, max=0.35)
    grav_noise_mm: FloatProperty(name="GravNoise (mm)", default=1.8, min=0.0, max=6.0)
    hair_thickness_scale: FloatProperty(name="HairThickness Scale", default=0.92, min=0.55, max=1.45)
    layer_feather: FloatProperty(name="Cut Feathering", default=0.42, min=0.0, max=0.50)
    micro_frizz_mm: FloatProperty(name="Micro-Frizz (mm)", default=0.68, min=0.0, max=1.5)
    flyaway_ratio: FloatProperty(name="Rim Flyaways", default=0.085, min=0.0, max=0.16)


_CLASSES = (DahliaDigitalSalonProps,)


def register() -> None:
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.dahlia_digital_salon = PointerProperty(type=DahliaDigitalSalonProps)


def unregister() -> None:
    if hasattr(bpy.types.Scene, "dahlia_digital_salon"):
        del bpy.types.Scene.dahlia_digital_salon
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
