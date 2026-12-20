"""Dahlia Studio (Combined Layer) — Unified Blender 5.2+ Extension.

Installs and registers all Dahlia character reconstruction modules in one package:
- Stage 1: Character Assembly (`character_assembly`)
- Stage 2: Facial Micro-Tuning (`facial_micro_tuning`)
- Stage 4: Im2Haircut MetaHuman Groomer (`im2haircut_metahuman`)
- Stage 4C: Digital Salon Physics & Agentic Copilot (`digital_salon`)
- Unified Pipeline & MCP Agent Orchestrator (`pipeline_orchestrator`) + Future Bland Nodes
"""

from __future__ import annotations

import logging

import bpy

from . import pipeline_orchestrator
from .bridge.dependency_manager import detect_legacy_module_conflicts
from .modules import (
    character_assembly,
    digital_salon,
    facial_micro_tuning,
    fashioncraft_atelier,
    im2haircut_metahuman,
)
from .pipeline_orchestrator import mcp_automation as mcp


logger = logging.getLogger("dahlia_studio")

bl_info = {
    "name": "Dahlia Studio (Combined Layer)",
    "author": "Yash Kumar (Dahlia Research)",
    "version": (1, 0, 0),
    "blender": (5, 2, 0),
    "location": "File > Import > MetaHuman Assembly Manifest (.json) | View3D > Sidebar > Dahlia Pipeline",
    "description": (
        "Combined Blender 5.2+ extension bundling Character Assembly, Facial Micro-Tuning, "
        "Im2Haircut MetaHuman Grooming, and the Agent-MCP Pipeline Orchestrator."
    ),
    "category": "Character",
}

_REGISTERED_MODULES: list[str] = []


def register() -> None:
    global _REGISTERED_MODULES
    _REGISTERED_MODULES = []

    conflicts = set(detect_legacy_module_conflicts())
    if conflicts:
        logger.warning(
            "Detected legacy standalone addons already registered (%s). "
            "Skipping duplicate registration for those modules; disable old standalone extensions "
            "so Dahlia Studio manages all tabs cleanly.",
            ", ".join(sorted(conflicts)),
        )

    module_map = (
        ("character_assembly", character_assembly),
        ("facial_micro_tuning", facial_micro_tuning),
        ("fashioncraft_atelier", fashioncraft_atelier),
        ("im2haircut_metahuman", im2haircut_metahuman),
        ("digital_salon", digital_salon),
    )
    for mod_key, mod in module_map:
        if mod_key in conflicts:
            continue
        mod.register()
        _REGISTERED_MODULES.append(mod_key)

    pipeline_orchestrator.register()
    _REGISTERED_MODULES.append("pipeline_orchestrator")


def unregister() -> None:
    global _REGISTERED_MODULES
    module_lookup = {
        "character_assembly": character_assembly,
        "facial_micro_tuning": facial_micro_tuning,
        "fashioncraft_atelier": fashioncraft_atelier,
        "im2haircut_metahuman": im2haircut_metahuman,
        "digital_salon": digital_salon,
        "pipeline_orchestrator": pipeline_orchestrator,
    }
    for mod_key in reversed(_REGISTERED_MODULES):
        mod = module_lookup.get(mod_key)
        if mod is not None:
            mod.unregister()
    _REGISTERED_MODULES = []
