"""Facial Micro-Tuning Blender 5.2+ Extension Entrypoint."""

from __future__ import annotations

import bpy
from bpy.props import PointerProperty

from .properties import FMTSceneProperties
from .ui_and_ops import (
    FMT_OT_apply_bundle,
    FMT_OT_reset_to_vanilla,
    FMT_OT_run_pytorch_solver,
    FMT_PT_main_panel,
)

bl_info = {
    "name": "Facial Micro-Tuning (MetaHuman Neural Refiner)",
    "author": "Lifelike Reconstruction Lab",
    "version": (0, 1, 0),
    "blender": (5, 2, 0),
    "location": "View3D > Sidebar (N) > Facial Micro-Tuning",
    "description": "Topology-preserving multi-view micro-sculpting, RigLogic mood transfer, and 4K biophysical PBR skin/eye enhancer",
    "category": "Character",
}

CLASSES = (
    FMTSceneProperties,
    FMT_OT_apply_bundle,
    FMT_OT_reset_to_vanilla,
    FMT_OT_run_pytorch_solver,
    FMT_PT_main_panel,
)


def register() -> None:
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.facial_micro_tuning = PointerProperty(type=FMTSceneProperties)  # type: ignore[attr-defined]


def unregister() -> None:
    if hasattr(bpy.types.Scene, "facial_micro_tuning"):
        del bpy.types.Scene.facial_micro_tuning  # type: ignore[attr-defined]
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
