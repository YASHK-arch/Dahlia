"""Class registration and menu hooks for Character Assembly."""

from __future__ import annotations

import logging

import bpy

from . import operators, properties, ui


logger = logging.getLogger(__name__)


def register() -> None:
    properties.register()
    for cls in operators.CLASSES:
        if not getattr(cls, "is_registered", False):
            bpy.utils.register_class(cls)
    for cls in ui.CLASSES:
        if not getattr(cls, "is_registered", False):
            bpy.utils.register_class(cls)
    bpy.types.TOPBAR_MT_file_import.remove(ui.menu_func_import)
    bpy.types.TOPBAR_MT_file_import.append(ui.menu_func_import)


def unregister() -> None:
    bpy.types.TOPBAR_MT_file_import.remove(ui.menu_func_import)
    for cls in reversed(ui.CLASSES):
        if hasattr(cls, "bl_rna"):
            bpy.utils.unregister_class(cls)
    for cls in reversed(operators.CLASSES):
        if hasattr(cls, "bl_rna"):
            bpy.utils.unregister_class(cls)
    properties.unregister()
