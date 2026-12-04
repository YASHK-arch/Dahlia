# Agent-MCP Automation Protocol for Dahlia Studio

This protocol defines how an AI agent connected to Blender via **Blender MCP** (`execute_blender_code`, `look`, `get_scene_info`) automates the Dahlia MetaHuman pipeline with minimal human prompts.

## Architecture Loop

```text
Repo Plugins (combined_layer / dahlia_studio.zip)
   └──► Exposes operators (`character_assembly.*`, `fmt.*`, `i2h.*`, `dahlia.*`)
   └──► Exposes `bpy.app.driver_namespace["dahlia_mcp"]`
          │
          ▼
MCP Agent (`execute_blender_code` + `look`)
   1. Query `dahlia_mcp["status"]()` to check Character DNA, CUDA Python, and active rig.
   2. Execute implemented stages via `dahlia_mcp["run_pipeline"](...)` or `run_stage(...)`.
   3. Verify geometry/modifiers/camera via `dahlia_mcp["verify"]()` + visual `look(...)`.
   4. Auto-recover common errors via `dahlia_mcp["heal"]()` or custom `bpy` scripts.
   5. Pause at Human Approval Gates (`human_gate=True`) for visual feedback.
   6. Query future bland nodes (`stage0_*`, `stage3*`, `stage4b_*`, `stage5_*`) safely as no-ops
      until implemented, using MCP scripting to fill custom gaps when needed.
```

## Standard MCP Calls

### 1. Health & Readiness Check
```python
import json, bpy
mcp = bpy.app.driver_namespace["dahlia_mcp"]
print(json.dumps(mcp["status"](), indent=2, default=str))
```

### 2. Run Automated Stages (Stage 1 -> Stage 2 -> Stage 4)
```python
import json, bpy
mcp = bpy.app.driver_namespace["dahlia_mcp"]
report = mcp["run_pipeline"](
    stages=["stage1_character_assembly", "stage2_facial_micro_tuning", "stage4_im2haircut_groom"],
    manifest_path=r"path/to/CharacterAssemblyManifest.json",
    tuning_bundle_dir=r"outputs/dahlia_micro_tuned",
    groom_bundle_dir=r"outputs/dahlia_ponytail",
)
print(json.dumps(report, indent=2, default=str))
```

### 3. Verify & Auto-Heal Scene State
```python
import json, bpy
mcp = bpy.app.driver_namespace["dahlia_mcp"]
print(json.dumps(mcp["heal"](), indent=2, default=str))
```
