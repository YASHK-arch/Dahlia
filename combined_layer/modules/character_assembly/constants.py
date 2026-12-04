"""Constants, presets, and shared configuration for Character Assembly."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Final

import bpy


ADDON_ID: Final[str] = "character_assembly"
UI_CATEGORY: Final[str] = "Character Assembly"
UV_MAP_NAME: Final[str] = "DiffuseUV"
SKIN_CULL_VGROUP: Final[str] = "CA_SkinCulling"
SKIN_CULL_MODIFIER: Final[str] = "CA_SkinCullingMask"
GROOM_GN_MODIFIER: Final[str] = "CA_GroomAssembly"
COLLIDER_GN_MODIFIER: Final[str] = "CA_ProxyCollider"
WORLD_NAME: Final[str] = "CA_LookDev_World"
CAMERA_NAME: Final[str] = "CA_Portrait_Camera"
CAMERA_FOCUS_NAME: Final[str] = "CA_Camera_Focus"
LIGHT_RIG_COLLECTION: Final[str] = "CA_Studio_Lights"

UNREAL_TO_BLENDER_SCALE: Final[float] = 0.01

# Curated CC0 Poly Haven HDRIs ideal for MetaHuman skin, eye catchlights, and hair look-dev
CURATED_POLYHAVEN_HDRIS: Final[tuple[tuple[str, str, str], ...]] = (
    (
        "studio_small_09",
        "Studio Small 09 (Soft Key + Rim)",
        "Classic portrait look-dev studio with clean softboxes and crisp eye catchlights",
    ),
    (
        "studio_small_08",
        "Studio Small 08 (High-Contrast Studio)",
        "Dramatic dark studio softbox environment ideal for skin pore & specular definition",
    ),
    (
        "photo_studio_loft_hall",
        "Photo Studio Loft Hall (Natural Window)",
        "Warm daylight loft window bounce with natural skin subsurface response",
    ),
    (
        "brown_photostudio_02",
        "Brown Photostudio 02 (Warm Portrait)",
        "Warm tungsten/daylight portrait studio with rich floor bounce",
    ),
    (
        "autoshop_01",
        "Autoshop 01 (Crisp Specular Strips)",
        "Strong overhead strip highlights great for testing hair sheen and cornea reflections",
    ),
    (
        "venice_sunset",
        "Venice Sunset (Golden Hour)",
        "Warm golden-hour rim light with cool sky fill for cinematic outdoor portraits",
    ),
    (
        "kloppenheim_06_puresky",
        "Kloppenheim 06 PureSky (Cinematic Dusk)",
        "Moody twilight sky dome with subtle horizon rim light",
    ),
    (
        "shanghai_bund",
        "Shanghai Bund (Night Neon City)",
        "Cinematic urban night lighting with colorful rim reflections",
    ),
    (
        "royal_esplanade",
        "Royal Esplanade (Overcast Neutral)",
        "Balanced neutral daylight overcast dome for accurate albedo calibration",
    ),
)

CAMERA_ASPECT_ITEMS: Final[tuple[tuple[str, str, str], ...]] = (
    (
        "PORTRAIT_WALKTHROUGH",
        "Portrait 8:9 (1280×1440 — Walkthrough Look)",
        "Editorial studio portrait aspect ratio matching the walkthrough renders",
    ),
    (
        "PORTRAIT_4_5",
        "Portrait 4:5 (1440×1800)",
        "Classic medium-format / social portrait frame",
    ),
    (
        "VERTICAL_9_16",
        "Vertical 9:16 (1080×1920)",
        "Full vertical cinema / reels frame",
    ),
    (
        "CINEMA_16_9",
        "Cinema 16:9 (1920×1080)",
        "Standard HD widescreen frame (auto-adjusts distance so hair & shoulders never clip)",
    ),
    (
        "ANAMORPHIC_239",
        "Cinema Scope 2.39:1 (2048×858)",
        "Widescreen anamorphic cinema frame",
    ),
    (
        "SQUARE_1_1",
        "Square 1:1 (1440×1440)",
        "Square look-dev portrait frame",
    ),
    (
        "KEEP",
        "Keep Current Resolution",
        "Keep the scene's existing X/Y resolution while auto-fitting vertical bounds",
    ),
)

CAMERA_ASPECT_RESOLUTIONS: Final[dict[str, tuple[int, int]]] = {
    "PORTRAIT_WALKTHROUGH": (1280, 1440),
    "PORTRAIT_4_5": (1440, 1800),
    "VERTICAL_9_16": (1080, 1920),
    "CINEMA_16_9": (1920, 1080),
    "ANAMORPHIC_239": (2048, 858),
    "SQUARE_1_1": (1440, 1440),
}

CAMERA_PRESETS: Final[dict[str, dict[str, float]]] = {
    "PORTRAIT_85": {
        "lens": 85.0,
        "fstop": 2.2,
        "bottom_from_neck_base": 0.01,
        "top_headroom": 0.055,
        "side_offset": 0.0,
        "sensor_width": 36.0,
    },
    "MACRO_135": {
        "lens": 135.0,
        "fstop": 2.8,
        "bottom_from_neck_base": 0.11,
        "top_headroom": 0.025,
        "side_offset": 0.0,
        "sensor_width": 36.0,
    },
    "BUST_50": {
        "lens": 50.0,
        "fstop": 2.8,
        "bottom_from_neck_base": -0.14,
        "top_headroom": 0.075,
        "side_offset": 0.0,
        "sensor_width": 36.0,
    },
    "FULL_35": {
        "lens": 35.0,
        "fstop": 4.0,
        "bottom_from_neck_base": -1.42,
        "top_headroom": 0.12,
        "side_offset": 0.0,
        "sensor_width": 36.0,
    },
}


def get_user_cache_dir() -> Path:
    """Return persistent user cache directory for downloaded Poly Haven HDRIs."""
    try:
        base = Path(bpy.utils.extension_path_user(__package__ or ADDON_ID, create=True))
    except Exception:
        base = Path(tempfile.gettempdir()) / f"{ADDON_ID}_cache"
        base.mkdir(parents=True, exist_ok=True)
    hdri_dir = base / "hdris"
    hdri_dir.mkdir(parents=True, exist_ok=True)
    return base


def get_blender_datafiles_nodes_dir() -> Path:
    """Return Blender 5.2's built-in datafiles/assets/nodes directory."""
    # bpy.utils.resource_path('LOCAL') -> .../Blender 5.2/5.2
    local_dir = Path(bpy.utils.resource_path("LOCAL"))
    return local_dir / "datafiles" / "assets" / "nodes"
