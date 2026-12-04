# Dahlia

**An End-to-End Agentic, Differentiable Inverse Rendering, and Multi-Engine Pipeline for Lifelike MetaHuman Reconstruction**

- **ArtStation Showcase:** https://www.artstation.com/artwork/o0988O
- **Research Report:** [Dahlia_Lifelike_Reconstruction_Research_Report.pdf](Dahlia_Lifelike_Reconstruction_Research_Report.pdf)
- **Architecture & MCP Protocol:** [docs/architecture.md](docs/architecture.md) | [pipeline/specs/agent_mcp_protocol.md](pipeline/specs/agent_mcp_protocol.md)

<p align="center">
  <img src="docs/images/dahlia_artstation_cover.png" alt="Dahlia Showcase Cover" width="90%">
</p>

---

## Overview

Dahlia consolidates the full MetaHuman-to-Blender lifelike reconstruction stack into a **single research repository** and a **single unified Blender 5.2+ extension (`dahlia_studio`)** inside [`combined_layer/`](combined_layer/).

Instead of installing separate plugins and issuing dozens of ad-hoc Blender MCP prompts manually, Dahlia couples:
1. **Working Blender Modules (`combined_layer/modules/`)**: Preserves every working plugin untouched inside one installable package — **Character Assembly**, **Facial Micro-Tuning**, and **Im2Haircut to MetaHuman** — bridging cleanly to **Character DNA (`OpenRigLogic`)**.
2. **Agent-MCP Orchestration Layer (`combined_layer/pipeline_orchestrator/` + `pipeline/`)**: Exposes `bpy.app.driver_namespace["dahlia_mcp"]` so an AI agent connected via Blender MCP can inspect environment health, run stages sequentially, verify geometry/modifiers/camera state, auto-heal common scene errors, pause at human visual approval gates, and script custom fixes for edge cases.
3. **CUDA Neural Engines (`engines/`)**: Multi-view differentiable facial inverse rendering + 4K biophysical PBR (`fmt_core`), and single-view Gabor + differentiable hair strand reconstruction (`i2h_metahuman`).
4. **Non-Breaking Future Bland Nodes (`engines/future_stubs/`, `pipeline_orchestrator/stubs.py`)**: Clean placeholder DAG contracts for every upcoming multi-engine feature described in [`docs/dahlia_report.txt`](docs/dahlia_report.txt) so future engines can be dropped in without breaking existing workflows.

---

## Visual Results

| Assembled MetaHuman (Studio Look-Dev) | OpenRigLogic Expression + XPBD Hair | Im2Haircut Ponytail Groom |
| :---: | :---: | :---: |
| ![Dahlia Assembled](docs/images/dahlia_assembled_render.png) | ![Dahlia Expression](docs/images/dahlia_expression_venice_render.png) | ![Dahlia Ponytail](docs/images/dahlia_ponytail.png) |

| 3-Way Likeness Comparison | Side Profile Harmony | 1.54M-Vert Multires Clay Sculpt |
| :---: | :---: | :---: |
| ![3-Way Bald Comparison](docs/images/sbs_bald_three_way_v4.png) | ![Profile Comparison](docs/images/sbs_profile_comparison_v4.png) | ![Clay Sculpt Comparison](docs/images/sbs_sculpt_clay_before_after_v4.png) |

| Groom Before / After | Full-Body Strip |
| :---: | :---: |
| ![Groom Before After](docs/images/sbs_groom_before_after_v4.png) | ![Full Body Strip](docs/images/dahlia_full_body_strip.png) |

---

## System Architecture: Repo Plugins + MCP Agent Automation

```mermaid
flowchart LR
    Repo["Dahlia Consolidated Repo"] --> Ext["combined_layer (dahlia_studio.zip)"]
    Repo --> Engines["engines/ (CUDA PyTorch Solvers)"]
    Ext --> Blender["Blender 5.2+ Workspace & N-Panel Tabs"]
    Ext --> MCPNS["dahlia_mcp Driver Namespace"]
    Agent["AI Agent via Blender MCP (execute_blender_code + look)"] <--> MCPNS
    Agent <--> Engines
    Agent --> Verify["verify() & auto_heal() + Visual QA"]
    Verify --> Gate["Human Feedback / Approval Gate"]
```

1. **Repo Plugins → Workspace Capabilities**: Installing `dist/dahlia_studio-1.0.0.zip` registers all 4 sidebar tabs (`Dahlia Pipeline`, `Character Assembly`, `Facial Micro-Tuning`, `Im2Haircut`) and all operators (`character_assembly.*`, `fmt.*`, `i2h.*`, `dahlia.*`).
2. **Agent via MCP → Automated Execution & Error Recovery**: An MCP agent calls `bpy.app.driver_namespace["dahlia_mcp"]` to run stages, check modifier order (`FMT_MicroSculpt` before `Armature`), validate UV/camera bindings, and capture renders via `look`.
3. **Human Feedback & Custom MCP Fallbacks**: At designated gates (`human_gate=True`), the agent presents renders to the user, applies requested tweaks, or scripts custom geometry/material refinements where automated plugins stop.

---

## Pipeline Stages (Implemented & Future Stub Nodes)

| Stage | Status | Module / Engine | Capabilities |
| :--- | :--- | :--- | :--- |
| `stage0_rl_autosolve` | `FUTURE_STUB` | UE MetaHuman + Deep RL | Auto-solve base head & tune weights via human positive/negative RL feedback |
| `stage1_character_assembly` | **IMPLEMENTED** | `character_assembly` + `character_dna` | `.json` manifest import, OpenRigLogic drivers, `.abc` grooms + XPBD, skin culling, PBR shaders, Poly Haven HDRIs |
| `stage2_facial_micro_tuning` | **IMPLEMENTED** | `facial_micro_tuning` + `fmt_core` | Multi-view differentiable solver, FaceBoard mood transfer, rest-space GeometryNodes $\Delta V$, Level-3 Multires sculpt, 4K biophysical PBR |
| `stage3a_concept_classifier` | `FUTURE_STUB` | VLM Concept Analyzer | Separate reference outfit concepts into deformable garments vs. hard-surface props |
| `stage3b_fashioncraft_garment` | `FUTURE_STUB` | FashionCraft | Multi-part garment assembly and local cloth simulation |
| `stage3c_hunyuan_hardsurface` | `FUTURE_STUB` | Hunyuan3D-2 + Refiner | Local 3D generation of rigid armor/props + micro-sculpt & texture refinement |
| `stage3d_asset_library_search` | `FUTURE_STUB` | Sketchfab + Z-Emotion | Free online asset search & visual candidate picker before regenerating |
| `stage3e_predrape_preview_gate` | `FUTURE_STUB` | Image-Gen + MCP Attach | 2D try-on preview approval gate prior to MCP cloth draping |
| `stage4_im2haircut_groom` | **IMPLEMENTED** | `im2haircut_metahuman` + `i2h_metahuman` | Single-view 180-angle Gabor + differentiable strand solver → native `CURVES` + `DiffuseUV` + XPBD |
| `stage4b_hybrid_groom_modifier` | `FUTURE_STUB` | MetaHuman + Im2Haircut | Pick closest native MetaHuman scalp groom & modify selective regions (e.g., bun → ponytail) |
| `stage5_expression_verifier` | `FUTURE_STUB` | OpenRigLogic + MCP QA | Expression micro-details (wink tension, wrinkle folds) + automated MCP visual verification |

---

## Repository Structure

```text
Dahlia/
├── README.md
├── LICENSE
├── pyproject.toml
├── .gitignore
├── Dahlia_Lifelike_Reconstruction_Research_Report.pdf
├── combined_layer/                  # Unified Blender 5.2+ Extension (`dahlia_studio`)
│   ├── blender_manifest.toml
│   ├── __init__.py
│   ├── bridge/                      # Repo root, CUDA Python & Character DNA detection
│   ├── modules/
│   │   ├── character_assembly/      # Stage 1 Assembly module
│   │   ├── facial_micro_tuning/     # Stage 2 Facial Micro-Tuning module
│   │   └── im2haircut_metahuman/    # Stage 4 Im2Haircut Grooming module
│   └── pipeline_orchestrator/       # Unified Dahlia Pipeline tab, MCP API & future stubs
├── engines/
│   ├── facial_micro_tuning/         # fmt_core + 01..05 CUDA/Blender scripts
│   ├── im2haircut_metahuman/        # i2h_metahuman + 01..03 CUDA/Blender scripts + references
│   └── future_stubs/                # Python-side bland node contracts for Stage 0/3/4B/5
├── pipeline/                        # External orchestrator & Blender MCP protocol helpers
│   ├── config.py
│   ├── orchestrator.py
│   ├── mcp_bridge.py
│   └── specs/agent_mcp_protocol.md
├── scripts/
│   ├── package_combined_plugin.py   # Builds dist/dahlia_studio-1.0.0.zip
│   └── verify_combined_plugin.py    # Syntax, stub, archive & headless Blender checks
├── docs/
│   ├── architecture.md
│   ├── dahlia_report.txt
│   └── images/                      # Curated showcase renders & comparison strips
├── external_engines/                # Local-only (gitignored): Hunyuan3D-2, Cloth2Tex, character-dna-addon, topology guides
└── outputs/                         # Local-only (gitignored): generated tuning/groom bundles & caches
```

---

## Quick Start: Installing the Combined Blender Plugin

1. **Prerequisites**:
   - **Blender 5.2+**
   - **Character DNA** addon enabled in Blender (provides native `OpenRigLogic` C++ bindings)
   - CUDA-enabled Python environment (e.g. conda `doom311` with PyTorch, OpenCV, `face-alignment`) for Stage 2 & Stage 4 neural solvers

2. **Build the Combined Extension Zip**:
   ```powershell
   python scripts/package_combined_plugin.py
   ```
   This builds `dist/dahlia_studio-1.0.0.zip`.

3. **Install in Blender 5.2+**:
   - If you previously installed separate standalone versions of `character_assembly`, `facial_micro_tuning`, or `im2haircut_metahuman`, disable/uninstall them first so there are no duplicate sidebar tabs.
   - Open **Edit > Preferences > Get Extensions**, click `⌄` → **Install from Disk...**, and select `dist/dahlia_studio-1.0.0.zip`.
   - Open the 3D Viewport Sidebar (`N`) → **Dahlia Pipeline** tab and click **Check Environment & MCP**.

4. **Verify Repository & Archive**:
   ```powershell
   python scripts/verify_combined_plugin.py
   ```
