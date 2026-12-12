"""Digital Salon Physics-Based Hair Simulation & Agentic Copilot Module for Blender 5.2+/5.3."""

from __future__ import annotations

from . import properties, ui_and_ops


def register() -> None:
    properties.register()
    ui_and_ops.register()


def unregister() -> None:
    ui_and_ops.unregister()
    properties.unregister()
