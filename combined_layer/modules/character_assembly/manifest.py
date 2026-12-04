"""Parser and typed data model for Poly Hammer Interchange CharacterAssemblyManifest.json."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


logger = logging.getLogger(__name__)


@dataclass
class TextureBinding:
    role: str
    rel_path: str
    abs_path: Path | None
    color_space: str = "sRGB"


@dataclass
class ColorStop:
    position: float
    color: tuple[float, float, float]


@dataclass
class HairColorSpec:
    melanin: float = 0.5
    redness: float = 0.25
    tint: tuple[float, float, float] = (1.0, 1.0, 1.0)
    white_amount: float = 0.0
    roughness: float = 0.37
    color: tuple[float, float, float] = (0.04, 0.02, 0.01)
    ramps: dict[str, list[ColorStop]] = field(default_factory=dict)


@dataclass
class MaterialSpec:
    name: str
    mat_type: str
    slot: str
    display_name: str = ""
    profile: str = "creator"
    source_path: str = ""
    textures: dict[str, TextureBinding] = field(default_factory=dict)
    hair_color: HairColorSpec | None = None
    show_top_underwear: bool = False
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class GroomWidthSpec:
    width: float = 0.009  # in cm from UE
    root_scale: float = 1.0
    tip_scale: float = 0.85
    shadow_density: float = 0.8
    raytracing_radius_scale: float = 1.0


@dataclass
class GroomPhysicsSpec:
    simulate: bool = False
    sub_steps: int = 8
    iteration_count: int = 5
    strands_size: int = 8
    air_drag: float = 0.1
    bend_damping: float = 0.002
    bend_stiffness: float = 0.01
    gravity_preloading: float = 0.0
    collision_radius: float = 1.0
    gravity_cm_s2: tuple[float, float, float] = (0.0, 0.0, -981.0)


@dataclass
class GroomGroupSpec:
    group_id: int
    physics: GroomPhysicsSpec
    groom: GroomWidthSpec


@dataclass
class ComponentMaterialRef:
    slot: str
    mat_name: str
    region: str = ""
    occlusion: str = "auto"
    enabled: bool = True


@dataclass
class AssemblyComponent:
    comp_id: str
    name: str
    comp_type: str  # "alembic" | "fbx" | ...
    rel_path: str
    abs_path: Path | None
    role: str  # "hair" | "clothing" | "outfit" | ...
    skinned: bool = False
    representation: str = "strands"  # "strands" | "cards" | "mesh"
    attach_to: str = "head"  # "head" | "body"
    binding: str = "surface"
    occlusion: str = "auto"
    visible: bool = True
    transform: list[float] = field(default_factory=lambda: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1])
    materials: list[ComponentMaterialRef] = field(default_factory=list)
    groom: GroomWidthSpec | None = None
    groom_groups: list[GroomGroupSpec] = field(default_factory=list)


@dataclass
class DnaMeshSlotSpec:
    mesh_index: int
    lod: int
    slot: str
    mat_name: str
    mat_type: str
    profile: str
    occlusion: str
    skin: bool


@dataclass
class AssemblyManifest:
    manifest_path: Path
    root_dir: Path
    schema_version: int
    name: str
    head_dna_path: Path | None
    body_dna_path: Path | None
    maps_dir: Path | None
    dna_meshes: dict[str, list[DnaMeshSlotSpec]] = field(default_factory=dict)
    components: list[AssemblyComponent] = field(default_factory=list)
    materials: dict[str, MaterialSpec] = field(default_factory=dict)
    diagnostics: list[str] = field(default_factory=list)

    @property
    def groom_components(self) -> list[AssemblyComponent]:
        return [c for c in self.components if c.role == "hair" or c.comp_type == "alembic" and c.groom is not None]

    @property
    def outfit_components(self) -> list[AssemblyComponent]:
        return [c for c in self.components if c.role in {"clothing", "outfit", "garment", "apparel"} or (c.comp_type == "fbx" and c.role != "hair")]


def resolve_case_insensitive_path(root: Path, rel: str) -> Path | None:
    """Resolve a manifest relative path safely across Windows/Linux case variations."""
    if not rel:
        return None
    direct = (root / rel).resolve()
    if direct.exists():
        return direct

    parts = Path(rel).parts
    curr = root
    for part in parts:
        candidate = curr / part
        if candidate.exists():
            curr = candidate
            continue
        if not curr.is_dir():
            return None
        lower = part.lower()
        matched = next((p for p in curr.iterdir() if p.name.lower() == lower), None)
        if matched is None:
            return None
        curr = matched
    return curr.resolve() if curr.exists() else None


def _parse_groom_width(raw: dict[str, Any] | None) -> GroomWidthSpec:
    if not raw:
        return GroomWidthSpec()
    return GroomWidthSpec(
        width=float(raw.get("width", 0.009)),
        root_scale=float(raw.get("root_scale", 1.0)),
        tip_scale=float(raw.get("tip_scale", 0.85)),
        shadow_density=float(raw.get("shadow_density", 0.8)),
        raytracing_radius_scale=float(raw.get("raytracing_radius_scale", 1.0)),
    )


def _parse_groom_physics(raw: dict[str, Any] | None, source_raw: dict[str, Any] | None = None) -> GroomPhysicsSpec:
    if not raw:
        return GroomPhysicsSpec()
    grav = (0.0, 0.0, -981.0)
    if source_raw and isinstance(source_raw.get("gravity_cm_s2"), list) and len(source_raw["gravity_cm_s2"]) == 3:
        g = source_raw["gravity_cm_s2"]
        grav = (float(g[0]), float(g[1]), float(g[2]))
    return GroomPhysicsSpec(
        simulate=bool(raw.get("simulate", False)),
        sub_steps=max(1, int(raw.get("sub_steps", 8))),
        iteration_count=max(1, int(raw.get("iteration_count", 5))),
        strands_size=int(raw.get("strands_size", 8)),
        air_drag=float(raw.get("air_drag", 0.1)),
        bend_damping=float(raw.get("bend_damping", 0.002)),
        bend_stiffness=float(raw.get("bend_stiffness", 0.01)),
        gravity_preloading=float(raw.get("gravity_preloading", 0.0)),
        collision_radius=float(raw.get("collision_radius", 1.0)),
        gravity_cm_s2=grav,
    )


def _parse_hair_color(raw: dict[str, Any] | None) -> HairColorSpec | None:
    if not raw:
        return None
    tint_raw = raw.get("tint", [1.0, 1.0, 1.0])
    col_raw = raw.get("color", [0.03, 0.015, 0.005])
    ramps: dict[str, list[ColorStop]] = {}
    for ramp_name, stops_raw in (raw.get("ramps") or {}).items():
        stops: list[ColorStop] = []
        if isinstance(stops_raw, list):
            for s in stops_raw:
                c = s.get("color", [0.02, 0.01, 0.005])
                stops.append(
                    ColorStop(
                        position=max(0.0, min(1.0, float(s.get("position", 0.0)))),
                        color=(float(c[0]), float(c[1]), float(c[2])),
                    )
                )
        if stops:
            ramps[ramp_name] = stops
    return HairColorSpec(
        melanin=float(raw.get("melanin", 0.5)),
        redness=float(raw.get("redness", 0.25)),
        tint=(float(tint_raw[0]), float(tint_raw[1]), float(tint_raw[2])),
        white_amount=float(raw.get("white_amount", 0.0)),
        roughness=float(raw.get("roughness", 0.37)),
        color=(float(col_raw[0]), float(col_raw[1]), float(col_raw[2])),
        ramps=ramps,
    )


def load_assembly_manifest(manifest_path: str | Path) -> AssemblyManifest:
    """Load and validate CharacterAssemblyManifest.json (or folder containing it)."""
    path = Path(manifest_path).resolve()
    if path.is_dir():
        candidate = path / "CharacterAssemblyManifest.json"
        if not candidate.is_file():
            candidate = path / "ExportManifest.json"
        path = candidate

    if not path.is_file():
        raise FileNotFoundError(f"Manifest file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    root_dir = path.parent

    # Support pointing at ExportManifest.json if CharacterAssemblyManifest.json sits beside it
    if "metaHumanName" in data and "schema_version" not in data:
        sibling = root_dir / "CharacterAssemblyManifest.json"
        if sibling.is_file():
            return load_assembly_manifest(sibling)

    schema_version = int(data.get("schema_version", 2))
    name = str(data.get("name") or data.get("metaHumanName") or root_dir.name)

    dna_block = data.get("dna") or {}
    head_dna_path = resolve_case_insensitive_path(root_dir, dna_block.get("head", "head.dna"))
    body_dna_path = resolve_case_insensitive_path(root_dir, dna_block.get("body", "body.dna"))

    maps_dir = resolve_case_insensitive_path(root_dir, "Maps")

    # Parse DNA geometry slot profiles
    dna_meshes: dict[str, list[DnaMeshSlotSpec]] = {}
    for geo in data.get("dna_geometry") or []:
        role = str(geo.get("role", "head"))
        mesh_specs: list[DnaMeshSlotSpec] = []
        for m in geo.get("meshes") or []:
            mat = m.get("material") or {}
            mesh_specs.append(
                DnaMeshSlotSpec(
                    mesh_index=int(m.get("mesh_index", 0)),
                    lod=int(m.get("lod", 0)),
                    slot=str(mat.get("slot_name_override") or mat.get("slot") or ""),
                    mat_name=str(mat.get("name") or ""),
                    mat_type=str(mat.get("type") or role),
                    profile=str(mat.get("profile") or "creator"),
                    occlusion=str(mat.get("occlusion") or "auto"),
                    skin=bool(m.get("skin", False)),
                )
            )
        dna_meshes[role] = mesh_specs

    # Parse materials
    materials: dict[str, MaterialSpec] = {}
    for mat_raw in data.get("materials") or []:
        mat_name = str(mat_raw.get("name") or "")
        if not mat_name:
            continue
        textures: dict[str, TextureBinding] = {}
        for tex in mat_raw.get("textures") or []:
            role = str(tex.get("role") or "")
            rel = str(tex.get("path") or "")
            if not role or not rel:
                continue
            abs_tex = resolve_case_insensitive_path(root_dir, rel)
            textures[role] = TextureBinding(
                role=role,
                rel_path=rel,
                abs_path=abs_tex,
                color_space=str(tex.get("color_space") or "sRGB"),
            )
            # Also check if non-delta animated maps exist alongside _Delta.png in Maps/
            if rel.endswith("_Delta.png"):
                full_rel = rel.replace("_Delta.png", ".png")
                full_abs = resolve_case_insensitive_path(root_dir, full_rel)
                if full_abs is not None:
                    textures[f"{role}_full"] = TextureBinding(
                        role=f"{role}_full",
                        rel_path=full_rel,
                        abs_path=full_abs,
                        color_space="sRGB" if "base_color" in role else "Non-Color",
                    )

        # Discover supplemental maps in Maps/ (e.g. Eyes_Color.png, Eyes_Normal.png)
        mat_type = str(mat_raw.get("type") or "")
        if maps_dir is not None and mat_type == "eye_ball":
            for extra_role, fname, cs in (
                ("eyes_color_combined", "Eyes_Color.png", "sRGB"),
                ("eyes_normal_combined", "Eyes_Normal.png", "Non-Color"),
            ):
                p = resolve_case_insensitive_path(maps_dir, fname)
                if p is not None and extra_role not in textures:
                    textures[extra_role] = TextureBinding(extra_role, f"Maps/{fname}", p, cs)

        skin_block = mat_raw.get("skin") or {}
        materials[mat_name] = MaterialSpec(
            name=mat_name,
            mat_type=mat_type,
            slot=str(mat_raw.get("slot") or ""),
            display_name=str(mat_raw.get("display_name") or mat_name),
            profile=str(mat_raw.get("profile") or "creator"),
            source_path=str(mat_raw.get("source_path") or ""),
            textures=textures,
            hair_color=_parse_hair_color(mat_raw.get("hair_color")),
            show_top_underwear=bool(skin_block.get("show_top_underwear", False)),
            raw=mat_raw,
        )

    # Parse components (grooms, outfits, accessories)
    components: list[AssemblyComponent] = []
    for comp_raw in data.get("components") or []:
        rel_path = str(comp_raw.get("path") or "")
        abs_path = resolve_case_insensitive_path(root_dir, rel_path)
        source_info = comp_raw.get("source") or {}
        comp_mats: list[ComponentMaterialRef] = []
        for cm in comp_raw.get("materials") or []:
            if not cm.get("enabled", True):
                continue
            comp_mats.append(
                ComponentMaterialRef(
                    slot=str(cm.get("slot_name_override") or cm.get("slot") or ""),
                    mat_name=str(cm.get("name") or ""),
                    region=str(cm.get("region") or ""),
                    occlusion=str(cm.get("occlusion") or "auto"),
                    enabled=bool(cm.get("enabled", True)),
                )
            )

        groom_spec = _parse_groom_width(comp_raw["groom"]) if "groom" in comp_raw else None
        groom_groups: list[GroomGroupSpec] = []
        for gg in comp_raw.get("groom_groups") or []:
            groom_groups.append(
                GroomGroupSpec(
                    group_id=int(gg.get("group_id", 0)),
                    physics=_parse_groom_physics(gg.get("physics"), gg.get("source")),
                    groom=_parse_groom_width(gg.get("groom") or comp_raw.get("groom")),
                )
            )

        transform = comp_raw.get("transform")
        if not isinstance(transform, list) or len(transform) != 16:
            transform = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]

        components.append(
            AssemblyComponent(
                comp_id=str(comp_raw.get("id") or comp_raw.get("name") or ""),
                name=str(comp_raw.get("name") or Path(rel_path).stem),
                comp_type=str(comp_raw.get("type") or Path(rel_path).suffix.lstrip(".").lower()),
                rel_path=rel_path,
                abs_path=abs_path,
                role=str(comp_raw.get("role") or ""),
                skinned=bool(comp_raw.get("skinned", False)),
                representation=str(comp_raw.get("representation") or "strands"),
                attach_to=str(comp_raw.get("attach_to") or "head"),
                binding=str(comp_raw.get("binding") or "surface"),
                occlusion=str(comp_raw.get("occlusion") or "auto"),
                visible=bool(source_info.get("visible", True)),
                transform=[float(x) for x in transform],
                materials=comp_mats,
                groom=groom_spec,
                groom_groups=groom_groups,
            )
        )

    # Fallback auto-discovery if Grooms/ or Clothing/ contain files not listed in an older manifest
    if not components:
        grooms_dir = resolve_case_insensitive_path(root_dir, "Grooms")
        if grooms_dir and grooms_dir.is_dir():
            for abc_file in sorted(grooms_dir.glob("*.abc")):
                components.append(
                    AssemblyComponent(
                        comp_id=abc_file.stem,
                        name=abc_file.stem,
                        comp_type="alembic",
                        rel_path=f"Grooms/{abc_file.name}",
                        abs_path=abc_file,
                        role="hair",
                        attach_to="head",
                        groom=GroomWidthSpec(),
                    )
                )
        clothing_dir = resolve_case_insensitive_path(root_dir, "Clothing")
        if clothing_dir and clothing_dir.is_dir():
            for fbx_file in sorted(clothing_dir.glob("*.fbx")):
                components.append(
                    AssemblyComponent(
                        comp_id=fbx_file.stem,
                        name=fbx_file.stem,
                        comp_type="fbx",
                        rel_path=f"Clothing/{fbx_file.name}",
                        abs_path=fbx_file,
                        role="clothing",
                        skinned=True,
                        attach_to="body",
                        representation="mesh",
                    )
                )

    return AssemblyManifest(
        manifest_path=path,
        root_dir=root_dir,
        schema_version=schema_version,
        name=name,
        head_dna_path=head_dna_path,
        body_dna_path=body_dna_path,
        maps_dir=maps_dir,
        dna_meshes=dna_meshes,
        components=components,
        materials=materials,
        diagnostics=[str(d) for d in (data.get("diagnostics") or [])],
    )
