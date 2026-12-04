"""Registration and MCP namespace binding for the Dahlia Pipeline orchestrator."""

from __future__ import annotations

import bpy

from . import mcp_automation, properties, ui_and_ops


def register() -> None:
    properties.register()
    for cls in ui_and_ops.CLASSES:
        if not getattr(cls, "is_registered", False):
            bpy.utils.register_class(cls)
    bpy.app.driver_namespace["dahlia_mcp"] = mcp_automation.get_mcp_namespace()


def unregister() -> None:
    if bpy.app.driver_namespace.get("dahlia_mcp") is not None:
        bpy.app.driver_namespace.pop("dahlia_mcp", None)
    for cls in reversed(ui_and_ops.CLASSES):
        if hasattr(cls, "bl_rna"):
            bpy.utils.unregister_class(cls)
    properties.unregister()
