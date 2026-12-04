"""Poly Haven HDRI Downloader, Procedural Studio Lighting, and Look-Dev Environment Controls."""

from __future__ import annotations

import json
import logging
import math
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import bpy
from mathutils import Euler, Vector

from .constants import CURATED_POLYHAVEN_HDRIS, LIGHT_RIG_COLLECTION, WORLD_NAME, get_user_cache_dir


logger = logging.getLogger(__name__)

USER_AGENT = "Blender-CharacterAssembly/0.5 (MetaHuman LookDev; +https://polyhaven.com)"
_CATALOG_CACHE: dict[str, dict[str, Any]] | None = None


def fetch_polyhaven_catalog(force_refresh: bool = False) -> dict[str, dict[str, Any]]:
    """Fetch and cache Poly Haven's public CC0 HDRI catalog (`api.polyhaven.com/assets?t=hdris`)."""
    global _CATALOG_CACHE
    if _CATALOG_CACHE is not None and not force_refresh:
        return _CATALOG_CACHE

    cache_file = get_user_cache_dir() / "polyhaven_hdris_catalog.json"
    if cache_file.is_file() and not force_refresh:
        try:
            _CATALOG_CACHE = json.loads(cache_file.read_text(encoding="utf-8"))
            if isinstance(_CATALOG_CACHE, dict) and _CATALOG_CACHE:
                return _CATALOG_CACHE
        except Exception:
            pass

    url = "https://api.polyhaven.com/assets?t=hdris"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        if isinstance(data, dict):
            _CATALOG_CACHE = data
            try:
                cache_file.write_text(json.dumps(data), encoding="utf-8")
            except OSError:
                pass
            return data
    except (urllib.error.URLError, TimeoutError, ValueError, OSError) as exc:
        logger.warning(f"Could not fetch Poly Haven catalog online: {exc}")

    # Fallback to curated dictionary when offline
    fallback: dict[str, dict[str, Any]] = {}
    for slug, title, desc in CURATED_POLYHAVEN_HDRIS:
        fallback[slug] = {"name": title, "categories": ["studio", "curated"], "description": desc}
    _CATALOG_CACHE = fallback
    return fallback


def search_polyhaven_hdris(
    category: str = "ALL",
    query: str = "",
    limit: int = 40,
) -> list[tuple[str, str, str]]:
    """Return `(slug, display_name, description)` tuples matching category and search query."""
    catalog = fetch_polyhaven_catalog(force_refresh=False)
    q = query.strip().lower()
    cat = category.strip().lower()

    results: list[tuple[int, str, str, str]] = []
    curated_ids = {c[0] for c in CURATED_POLYHAVEN_HDRIS}

    for slug, info in catalog.items():
        name = str(info.get("name") or slug.replace("_", " ").title())
        cats = [str(c).lower() for c in (info.get("categories") or [])]
        if cat not in {"", "all"} and cat not in cats:
            continue
        if q and q not in slug.lower() and q not in name.lower() and not any(q in c for c in cats):
            continue
        dl_count = int(info.get("download_count", 0)) + (10_000_000 if slug in curated_ids else 0)
        cat_summary = ", ".join(cats[:4]) if cats else "HDRI"
        results.append((dl_count, slug, name, f"Poly Haven CC0 ({cat_summary})"))

    results.sort(key=lambda item: (-item[0], item[1]))
    return [(slug, name, desc) for _, slug, name, desc in results[:limit]]


def get_cached_hdri_path(asset_id: str, resolution: str = "2k") -> Path | None:
    """Return path to locally cached Poly Haven HDRI if already downloaded."""
    hdri_dir = get_user_cache_dir() / "hdris"
    for ext in ("exr", "hdr"):
        candidate = hdri_dir / f"{asset_id}_{resolution}.{ext}"
        if candidate.is_file() and candidate.stat().st_size > 1024:
            return candidate
    return None


def download_polyhaven_hdri(asset_id: str, resolution: str = "2k") -> Path:
    """Download a CC0 HDRI from Poly Haven (`1k`, `2k`, `4k`, `8k`) with persistent local caching."""
    cached = get_cached_hdri_path(asset_id, resolution)
    if cached is not None:
        return cached

    files_url = f"https://api.polyhaven.com/files/{urllib.parse.quote(asset_id)}"
    req = urllib.request.Request(files_url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=15) as resp:
        files_data = json.loads(resp.read().decode("utf-8"))

    hdri_section = files_data.get("hdri") or {}
    res_data = hdri_section.get(resolution) or hdri_section.get("2k") or hdri_section.get("1k")
    if not res_data:
        raise RuntimeError(f"Poly Haven asset '{asset_id}' has no downloadable HDRI files.")

    fmt = "exr" if "exr" in res_data else next(iter(res_data.keys()))
    dl_url = res_data[fmt]["url"]

    dest = get_user_cache_dir() / "hdris" / f"{asset_id}_{resolution}.{fmt}"
    tmp_dest = dest.with_suffix(f".{fmt}.part")

    logger.info(f"Downloading Poly Haven HDRI '{asset_id}' ({resolution}) -> {dest}")
    dl_req = urllib.request.Request(dl_url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(dl_req, timeout=60) as dl_resp, tmp_dest.open("wb") as out_f:
        while True:
            chunk = dl_resp.read(256 * 1024)
            if not chunk:
                break
            out_f.write(chunk)

    tmp_dest.replace(dest)
    return dest


def setup_world_environment(
    scene: bpy.types.Scene,
    hdri_path: Path | None = None,
    rotation_deg: float = 0.0,
    strength: float = 1.0,
    dark_studio_backdrop: bool = True,
    backdrop_strength: float = 0.03,
) -> bpy.types.World:
    """Build or update the Character Assembly Look-Dev World Shader.

    Supports both equirectangular HDRIs (Poly Haven or custom `.exr`/`.hdr`) AND
    an instant zero-download Procedural 3-Point Portrait Studio dome when `hdri_path` is None!
    """
    world = bpy.data.worlds.get(WORLD_NAME)
    if world is None:
        world = bpy.data.worlds.new(WORLD_NAME)
    if bpy.app.version < (5, 0, 0) and hasattr(world, "use_nodes"):
        world.use_nodes = True

    scene.world = world
    nt = world.node_tree
    if nt is None:
        return world

    nt.nodes.clear()

    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    tex_coord.location = (-1000, 200)

    mapping = nt.nodes.new("ShaderNodeMapping")
    mapping.name = "CA_HDRI_Mapping"
    mapping.label = "HDRI Rotation"
    mapping.location = (-800, 200)
    mapping.inputs["Rotation"].default_value = (0.0, 0.0, math.radians(rotation_deg))
    nt.links.new(tex_coord.outputs["Generated"], mapping.inputs["Vector"])

    if hdri_path is not None and hdri_path.is_file():
        env_tex = nt.nodes.new("ShaderNodeTexEnvironment")
        env_tex.name = "CA_HDRI_Texture"
        env_tex.location = (-540, 240)
        img = bpy.data.images.load(str(hdri_path.resolve()), check_existing=True)
        env_tex.image = img
        nt.links.new(mapping.outputs["Vector"], env_tex.inputs["Vector"])
        env_color_sock = env_tex.outputs["Color"]
        world["ca_hdri_path"] = str(hdri_path.resolve())
    else:
        # Procedural 3-Point Studio Softbox Environment (Key + Cool Fill + Warm Rim + Eye Catchlight!)
        sep_xyz = nt.nodes.new("ShaderNodeSeparateXYZ")
        sep_xyz.location = (-580, 240)
        nt.links.new(mapping.outputs["Vector"], sep_xyz.inputs["Vector"])

        # Key softbox direction (~front-left-up: (-0.45, -0.75, 0.45))
        key_dot = nt.nodes.new("ShaderNodeVectorMath")
        key_dot.operation = "DOT_PRODUCT"
        key_dot.location = (-580, 460)
        key_dot.inputs[1].default_value = (-0.48, -0.76, 0.44)
        nt.links.new(mapping.outputs["Vector"], key_dot.inputs[0])

        key_ramp = nt.nodes.new("ShaderNodeMapRange")
        key_ramp.location = (-380, 460)
        key_ramp.clamp = True
        key_ramp.inputs["From Min"].default_value = 0.62
        key_ramp.inputs["From Max"].default_value = 0.96
        key_ramp.inputs["To Min"].default_value = 0.0
        key_ramp.inputs["To Max"].default_value = 3.6
        nt.links.new(key_dot.outputs["Value"], key_ramp.inputs["Value"])

        # Warm Rim/Hair softbox (~back-right-up: (0.55, 0.72, 0.42))
        rim_dot = nt.nodes.new("ShaderNodeVectorMath")
        rim_dot.operation = "DOT_PRODUCT"
        rim_dot.location = (-580, 40)
        rim_dot.inputs[1].default_value = (0.55, 0.72, 0.42)
        nt.links.new(mapping.outputs["Vector"], rim_dot.inputs[0])

        rim_ramp = nt.nodes.new("ShaderNodeMapRange")
        rim_ramp.location = (-380, 40)
        rim_ramp.clamp = True
        rim_ramp.inputs["From Min"].default_value = 0.68
        rim_ramp.inputs["From Max"].default_value = 0.97
        rim_ramp.inputs["To Min"].default_value = 0.0
        rim_ramp.inputs["To Max"].default_value = 2.8
        nt.links.new(rim_dot.outputs["Value"], rim_ramp.inputs["Value"])

        # Ambient sky-ground gradient
        amb_ramp = nt.nodes.new("ShaderNodeValToRGB")
        amb_ramp.location = (-380, 240)
        amb_ramp.color_ramp.elements[0].position = 0.0
        amb_ramp.color_ramp.elements[0].color = (0.04, 0.045, 0.055, 1.0)
        amb_ramp.color_ramp.elements[1].position = 1.0
        amb_ramp.color_ramp.elements[1].color = (0.22, 0.25, 0.30, 1.0)
        map_z = nt.nodes.new("ShaderNodeMapRange")
        map_z.location = (-480, 240)
        map_z.inputs["From Min"].default_value = -1.0
        map_z.inputs["From Max"].default_value = 1.0
        nt.links.new(sep_xyz.outputs["Z"], map_z.inputs["Value"])
        nt.links.new(map_z.outputs["Result"], amb_ramp.inputs["Fac"])

        # Combine Ambient + Key + Rim
        add_key = nt.nodes.new("ShaderNodeMix")
        add_key.data_type = "RGBA"
        add_key.blend_type = "ADD"
        add_key.inputs["Factor"].default_value = 1.0
        add_key.location = (-140, 340)
        key_col = nt.nodes.new("ShaderNodeVectorMath")
        key_col.operation = "SCALE"
        key_col.location = (-220, 460)
        key_col.inputs[0].default_value = (1.0, 0.96, 0.92)
        nt.links.new(key_ramp.outputs["Result"], key_col.inputs["Scale"])
        nt.links.new(amb_ramp.outputs["Color"], add_key.inputs["A"])
        nt.links.new(key_col.outputs["Vector"], add_key.inputs["B"])

        add_rim = nt.nodes.new("ShaderNodeMix")
        add_rim.data_type = "RGBA"
        add_rim.blend_type = "ADD"
        add_rim.inputs["Factor"].default_value = 1.0
        add_rim.location = (40, 260)
        rim_col = nt.nodes.new("ShaderNodeVectorMath")
        rim_col.operation = "SCALE"
        rim_col.location = (-220, 40)
        rim_col.inputs[0].default_value = (0.85, 0.92, 1.0)
        nt.links.new(rim_ramp.outputs["Result"], rim_col.inputs["Scale"])
        nt.links.new(add_key.outputs["Result"], add_rim.inputs["A"])
        nt.links.new(rim_col.outputs["Vector"], add_rim.inputs["B"])

        env_color_sock = add_rim.outputs["Result"]
        world["ca_hdri_path"] = ""

    bg_light = nt.nodes.new("ShaderNodeBackground")
    bg_light.name = "CA_Env_Lighting"
    bg_light.location = (260, 280)
    bg_light.inputs["Strength"].default_value = strength
    nt.links.new(env_color_sock, bg_light.inputs["Color"])

    bg_cam = nt.nodes.new("ShaderNodeBackground")
    bg_cam.name = "CA_Env_Backdrop"
    bg_cam.location = (260, 60)
    if dark_studio_backdrop:
        bg_cam.inputs["Color"].default_value = (0.014, 0.015, 0.018, 1.0)
        bg_cam.inputs["Strength"].default_value = 1.0
    else:
        nt.links.new(env_color_sock, bg_cam.inputs["Color"])
        bg_cam.inputs["Strength"].default_value = backdrop_strength

    lp = nt.nodes.new("ShaderNodeLightPath")
    lp.location = (260, 480)

    mix_bg = nt.nodes.new("ShaderNodeMixShader")
    mix_bg.name = "CA_Backdrop_Mix"
    mix_bg.location = (500, 220)
    nt.links.new(lp.outputs["Is Camera Ray"], mix_bg.inputs["Fac"])
    nt.links.new(bg_light.outputs["Background"], mix_bg.inputs[1])
    nt.links.new(bg_cam.outputs["Background"], mix_bg.inputs[2])

    out = nt.nodes.new("ShaderNodeOutputWorld")
    out.location = (720, 220)
    nt.links.new(mix_bg.outputs["Shader"], out.inputs["Surface"])

    return world


def update_world_parameters(
    scene: bpy.types.Scene,
    rotation_deg: float,
    strength: float,
    dark_studio_backdrop: bool,
    backdrop_strength: float,
) -> None:
    """Fast live update of HDRI rotation, exposure, and backdrop without rebuilding textures."""
    world = scene.world
    if world is None or world.node_tree is None:
        return
    nt = world.node_tree
    mapping = nt.nodes.get("CA_HDRI_Mapping")
    if mapping is not None and "Rotation" in mapping.inputs:
        mapping.inputs["Rotation"].default_value = (0.0, 0.0, math.radians(rotation_deg))

    bg_light = nt.nodes.get("CA_Env_Lighting")
    if bg_light is not None and "Strength" in bg_light.inputs:
        bg_light.inputs["Strength"].default_value = strength

    bg_cam = nt.nodes.get("CA_Env_Backdrop")
    if bg_cam is not None:
        env_tex = nt.nodes.get("CA_HDRI_Texture")
        if dark_studio_backdrop:
            for link in list(bg_cam.inputs["Color"].links):
                nt.links.remove(link)
            bg_cam.inputs["Color"].default_value = (0.014, 0.015, 0.018, 1.0)
            bg_cam.inputs["Strength"].default_value = 1.0
        else:
            if env_tex is not None and not bg_cam.inputs["Color"].is_linked:
                nt.links.new(env_tex.outputs["Color"], bg_cam.inputs["Color"])
            bg_cam.inputs["Strength"].default_value = backdrop_strength


def build_three_point_studio_lights(
    scene: bpy.types.Scene,
    target_center: Vector,
    enabled: bool = True,
) -> bpy.types.Collection | None:
    """Create or toggle a subtle cinematic 3-point Area Light rig (`Key`, `Fill`, `Hair Rim`)."""
    col = bpy.data.collections.get(LIGHT_RIG_COLLECTION)
    if not enabled:
        if col is not None:
            col.hide_viewport = True
            col.hide_render = True
        return col

    if col is None:
        col = bpy.data.collections.new(LIGHT_RIG_COLLECTION)
    if col.name not in scene.collection.children:
        scene.collection.children.link(col)
    col.hide_viewport = False
    col.hide_render = False

    for obj in list(col.objects):
        ldata = obj.data
        bpy.data.objects.remove(obj, do_unlink=True)
        if isinstance(ldata, bpy.types.Light) and ldata.users == 0:
            bpy.data.lights.remove(ldata)

    specs = (
        ("CA_Key_Light", Vector((-0.85, -1.15, 0.42)), (1.0, 0.95, 0.90), 42.0, 0.85),
        ("CA_Fill_Light", Vector((1.05, -0.95, 0.12)), (0.86, 0.93, 1.0), 14.0, 1.25),
        ("CA_Rim_Light", Vector((0.55, 0.95, 0.52)), (0.95, 0.97, 1.0), 55.0, 0.65),
    )
    for lname, offset, color, energy, size in specs:
        light_data = bpy.data.lights.new(name=lname, type="AREA")
        light_data.color = color
        light_data.energy = energy
        light_data.shape = "DISK"
        light_data.size = size
        if hasattr(light_data, "spread"):
            light_data.spread = math.radians(85.0)

        l_obj = bpy.data.objects.new(name=lname, object_data=light_data)
        pos = target_center + offset
        l_obj.location = pos
        direction = (target_center - pos).normalized()
        l_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler("XYZ")
        col.objects.link(l_obj)

    return col
