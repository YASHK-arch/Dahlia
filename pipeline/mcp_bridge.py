"""Helper snippets and contracts for AI agents controlling Blender via MCP (`execute_blender_code`)."""

from __future__ import annotations

import json
from typing import Any


def build_mcp_status_snippet() -> str:
    """Return a compact Python snippet an MCP agent can pass to `execute_blender_code`."""
    return (
        "import json, bpy\n"
        "mcp = bpy.app.driver_namespace.get('dahlia_mcp')\n"
        "if mcp is None:\n"
        "    print(json.dumps({'ok': False, 'error': 'dahlia_studio extension not registered'}))\n"
        "else:\n"
        "    print(json.dumps(mcp['status'](), indent=2, default=str))\n"
    )


def build_mcp_run_pipeline_snippet(
    stages: list[str] | None = None,
    kwargs: dict[str, Any] | None = None,
) -> str:
    """Return a single-call Python snippet for `execute_blender_code` to execute pipeline stages."""
    stages_literal = repr(stages)
    kwargs_literal = repr(kwargs or {})
    return (
        "import json, bpy\n"
        "mcp = bpy.app.driver_namespace['dahlia_mcp']\n"
        f"res = mcp['run_pipeline'](stages={stages_literal}, **{kwargs_literal})\n"
        "print(json.dumps(res, indent=2, default=str))\n"
    )


def build_mcp_heal_snippet(character_name: str | None = None) -> str:
    """Return a single-call Python snippet to verify and auto-heal the active Blender scene."""
    return (
        "import json, bpy\n"
        "mcp = bpy.app.driver_namespace['dahlia_mcp']\n"
        f"print(json.dumps(mcp['heal']({character_name!r}), indent=2, default=str))\n"
    )
