"""Character Assembly Addon — builds complete MetaHuman characters over Character DNA."""

from __future__ import annotations

bl_info = {
    "name": "Character Assembly",
    "author": "Lifelike Reconstruction",
    "version": (0, 5, 0),
    "blender": (5, 2, 0),
    "location": "File > Import > MetaHuman Assembly Manifest (.json) | View3D > Sidebar > Character Assembly",
    "description": (
        "Assembles complete MetaHuman characters from CharacterAssemblyManifest.json over Character DNA: "
        "simulation-ready Alembic grooms (XPBD), FBX outfits with skin culling, full PBR & wrinkle shaders, "
        "Poly Haven HDRI look-dev lighting, and cinematic camera/render presets."
    ),
    "category": "Import-Export",
}


def register() -> None:
    from . import registration

    registration.register()


def unregister() -> None:
    from . import registration

    registration.unregister()
