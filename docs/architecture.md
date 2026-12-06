# Dahlia Architecture & Consolidated Design

## 1. Consolidation Philosophy

Previously, the workspace consisted of separate plugin directories (`character-assembly-addon`, `facial-micro-tuning`, `im2haircut-metahuman`) alongside heavy upstream repositories (`character-dna-addon`, `Hunyuan3D-2`, `Cloth2Tex`). Executing the full Dahlia reconstruction required manual switching between tabs and repetitive ad-hoc MCP commands.

In the consolidated repository:
- **`combined_layer/` (`dahlia_studio`)** packages all working Blender modules into a single installable Blender 5.2+ extension while keeping every original operator (`character_assembly.*`, `fmt.*`, `i2h.*`) and `Scene` property (`character_assembly`, `facial_micro_tuning`, `im2haircut_metahuman`) 100% intact.
- **`combined_layer/bridge/dependency_manager.py`** removes hardcoded machine-specific paths and dynamically resolves the repo root, CUDA Python executable, and installed `Character DNA` extension.
- **`combined_layer/pipeline_orchestrator/`** adds the `Dahlia Pipeline` tab and registers `bpy.app.driver_namespace["dahlia_mcp"]` for automated single-call MCP orchestration, structural verification, and error auto-healing.
- **`engines/future_stubs/` & `pipeline_orchestrator/stubs.py`** expose non-breaking bland nodes for every future pipeline stage outlined in [`docs/dahlia_report.txt`](dahlia_report.txt).

## 2. Visual Verification Gallery

- **Mood & Studio Look-Dev:**
  ![Dahlia Mood](images/mood.png)
- **Facial Micro-Tuning (4K PBR Portrait / Tuned Profile / Hair Variant):**
  ![Facial Micro-Tuning Portrait](images/exp_A_current.png)
  ![After Tuned Front](images/01_after_tuned_bald_front.png)
  ![After Tuned Profile](images/02_after_tuned_bald_right_profile.png)
  ![After Tuned With Hair](images/03_after_tuned_with_hair_front.png)
- **Physical Level-3 Multires Sculpt & Workbench Overlays:**
  ![Clay After Sculpt](images/06_clay_after_sculpt.png)
  ![Workbench Overlays](images/resized/dahlia_workbench_overlays.png)
  ![MatCap Viewport Close-Up](images/ss.png)

## 3. Extending Future Stub Nodes

To implement any planned stage (for example, `stage3b_fashioncraft_garment` or `stage0_rl_autosolve`) without modifying core registration:
1. Implement the Python engine module under `engines/<engine_name>/`.
2. Subclass `FutureStubNode` in `engines/future_stubs/` or register a runtime hook in Blender via:
   ```python
   from combined_layer.pipeline_orchestrator.stubs import register_future_node_hook
   register_future_node_hook("stage3b_fashioncraft_garment", my_fashioncraft_handler)
   ```
3. All existing UI panels, MCP status queries, and stage DAG callers automatically invoke the registered handler.
