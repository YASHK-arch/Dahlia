"""Im2Haircut -> MetaHuman & Hybrid Hair Editor Blender 5.2+/5.3 Addon Entry Point."""

from __future__ import annotations

import bpy

from .properties import I2HHairComponentItem, I2HSceneProperties
from .ui_and_ops import CLASSES as UI_CLASSES


def register() -> None:
    bpy.utils.register_class(I2HHairComponentItem)
    bpy.utils.register_class(I2HSceneProperties)
    bpy.types.Scene.im2haircut_metahuman = bpy.props.PointerProperty(type=I2HSceneProperties)
    for cls in UI_CLASSES:
        bpy.utils.register_class(cls)


def unregister() -> None:
    for cls in reversed(UI_CLASSES):
        bpy.utils.unregister_class(cls)
    if hasattr(bpy.types.Scene, "im2haircut_metahuman"):
        del bpy.types.Scene.im2haircut_metahuman
    bpy.utils.unregister_class(I2HSceneProperties)
    bpy.utils.unregister_class(I2HHairComponentItem)


if __name__ == "__main__":
    register()
