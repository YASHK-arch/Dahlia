# Dahlia

**An End-to-End Agentic, Differentiable Inverse Rendering, and Multi-Engine Pipeline for Lifelike MetaHuman Reconstruction**

[![CI & Extension Build](https://github.com/YASHK-arch/Dahlia/actions/workflows/ci.yml/badge.svg)](https://github.com/YASHK-arch/Dahlia/actions/workflows/ci.yml)
[![Version](https://img.shields.io/badge/version-v1.0.0-blue.svg)](CHANGELOG.md)
[![Blender](https://img.shields.io/badge/Blender-5.2%2B-orange.svg)](https://www.blender.org/)
[![License: MIT](https://img.shields.io/github/license/YASHK-arch/Dahlia)](LICENSE)
[![GitHub Issues](https://img.shields.io/github/issues/YASHK-arch/Dahlia)](https://github.com/YASHK-arch/Dahlia/issues)
[![GitHub Pull Requests](https://img.shields.io/github/issues-pr/YASHK-arch/Dahlia)](https://github.com/YASHK-arch/Dahlia/pulls)
[![Contributors](https://img.shields.io/github/contributors/YASHK-arch/Dahlia)](https://github.com/YASHK-arch/Dahlia/graphs/contributors)

- **ArtStation Showcase:** https://www.artstation.com/artwork/o0988O
- **Research Report:** [Dahlia_Lifelike_Reconstruction_Research_Report.pdf](Dahlia_Lifelike_Reconstruction_Research_Report.pdf)

<p align="center">
  <img src="docs/images/dahlia_artstation_cover.png" alt="Dahlia Showcase Cover" width="90%">
</p>

---

## Table of Contents

- [Overview](#overview)
- [Visual Results](#visual-results)
- [Quick Start (< 5 Minutes)](#quick-start--5-minutes)
- [Detailed Installation & Prerequisites](#detailed-installation--prerequisites)
- [Usage Examples & Agent-MCP Automation](#usage-examples--agent-mcp-automation)
- [System Architecture](#system-architecture)
- [Pipeline Stages & Roadmap](#pipeline-stages--roadmap)
- [Repository Structure](#repository-structure)
- [Contributing](#contributing)
- [Support, Security & Community](#support-security--community)
- [Acknowledgments & Credits](#acknowledgments--credits)
- [License](#license)

---

## Overview

Dahlia consolidates a complete MetaHuman-to-Blender lifelike reconstruction stack into a **single research repository** and a **single unified Blender 5.2+ extension (`dahlia_studio`)** inside [`combined_layer/`](combined_layer/).

Instead of installing separate addons and issuing dozens of manual Blender MCP prompts, Dahlia unifies:

1. **Combined Blender Modules (`combined_layer/modules/`)**: Bundles **Character Assembly**, **Facial Micro-Tuning**, and **Im2Haircut to MetaHuman** into one extension archive while preserving all operators (`character_assembly.*`, `fmt.*`, `i2h.*`) and scene properties, bridging cleanly to **Character DNA (`OpenRigLogic`)**.
2. **Agent-MCP Pipeline Orchestrator (`combined_layer/pipeline_orchestrator/` + `pipeline/`)**: Registers `bpy.app.driver_namespace["dahlia_mcp"]` so an AI agent connected via Blender MCP can inspect readiness, run stages sequentially, verify modifier order and bindings, auto-heal common scene errors, pause at human feedback gates, and script custom fallbacks.
3. **CUDA Neural Engines (`engines/`)**: Multi-view differentiable facial inverse rendering + 4K biophysical PBR synthesis (`fmt_core`) and single-view Gabor + differentiable hair strand reconstruction (`i2h_metahuman`).
4. **Future Bland Stub Nodes (`engines/future_stubs/`, `pipeline_orchestrator/stubs.py`)**: Non-breaking DAG placeholders for planned engines in [`docs/dahlia_report.txt`](docs/dahlia_report.txt) (Deep RL head auto-solve, FashionCraft garment sim, Hunyuan3D-2 hard-surface props, Sketchfab/Z-Emotion search, pre-drape preview gates, hybrid groom editing, and expression QA loops).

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

## Quick Start (< 5 Minutes)

```powershell
# 1. Clone the consolidated repository
git clone https://github.com/YASHK-arch/Dahlia.git
cd Dahlia

# 2. Build the unified Blender 5.2+ extension (`dist/dahlia_studio-1.0.0.zip`)
python scripts/package_combined_plugin.py

# 3. Verify syntax, future stub contracts, archive contents, and Blender registration
python scripts/verify_combined_plugin.py
```

4. In **Blender 5.2+**, open **Edit > Preferences > Get Extensions** → click `⌄` → **Install from Disk...** → select `dist/dahlia_studio-1.0.0.zip`.
5. Open the 3D Viewport Sidebar (`N`) → **Dahlia Pipeline** tab → click **Check Environment & MCP**.

---

## Detailed Installation & Prerequisites

### Prerequisites

| Component | Requirement | Notes |
| :--- | :--- | :--- |
| **Blender** | `5.2.0` or newer | Required for Blender 5.2 XPBD Hair Dynamics and extension manifest schema |
| **Character DNA** | Installed & enabled | Provides native `OpenRigLogic` C++ bindings (free edition from Poly Hammer works) |
| **Python (Tooling)** | `>= 3.11` | Used for packaging (`scripts/package_combined_plugin.py`) and verification |
| **CUDA PyTorch Env** | PyTorch, OpenCV, `face-alignment`, SciPy, Pillow | Optional for Stage 1 UI, **required** for Stage 2 & Stage 4 neural solvers |

### Upgrading from Separate Addons

If you previously installed `character_assembly`, `facial_micro_tuning`, or `im2haircut_metahuman` individually in Blender:
1. Disable or uninstall those three standalone extensions in **Edit > Preferences > Get Extensions** to prevent duplicate sidebar tabs.
2. Install `dist/dahlia_studio-1.0.0.zip` — all tabs (`Dahlia Pipeline`, `Character Assembly`, `Facial Micro-Tuning`, `Im2Haircut`) are managed by one extension.

### Configuring Local Neural Engines (`external_engines/` & `outputs/`)

Heavy upstream clones, `.venv` environments, and model weights are intentionally gitignored inside `external_engines/`, and generated bundles live in `outputs/`. Set optional environment variables if your CUDA environment or repo lives in a custom location:

```powershell
$env:DAHLIA_REPO_ROOT = "C:\path\to\Dahlia"
$env:DAHLIA_PYTORCH_PYTHON = "C:\path\to\conda\envs\doom311\python.exe"
```

---

## Usage Examples & Agent-MCP Automation

### 1. Blender MCP Single-Call Automation (Inside Blender via `execute_blender_code`)

```python
import json
import bpy

mcp = bpy.app.driver_namespace["dahlia_mcp"]

# Inspect Character DNA, CUDA Python, active character, and scene health
print(json.dumps(mcp["status"](), indent=2, default=str))

# Run implemented stages sequentially with automatic post-stage verification
report = mcp["run_pipeline"](
    stages=[
        "stage1_character_assembly",
        "stage2_facial_micro_tuning",
        "stage4_im2haircut_groom",
    ],
    manifest_path=r"path/to/CharacterAssemblyManifest.json",
    tuning_bundle_dir=r"outputs/dahlia_micro_tuned",
    groom_bundle_dir=r"outputs/dahlia_ponytail",
)
print(json.dumps(report, indent=2, default=str))

# Auto-heal common issues (unit scale, FMT_MicroSculpt before Armature, portrait camera)
print(json.dumps(mcp["heal"](), indent=2, default=str))
```

### 2. External Python Pipeline Runner

```python
from pathlib import Path
from pipeline import DahliaPipelineOrchestrator

orch = DahliaPipelineOrchestrator()

# Query a planned future stub node safely without side effects
stub_result = orch.run_future_stub("stage3b_fashioncraft_garment", {"garment_crops": ["robe.png"]})
print(stub_result["status"], stub_result["message"])
```

### Full Documentation & API References

- **Architecture & Extending Stub Nodes:** [docs/architecture.md](docs/architecture.md)
- **Agent-MCP Protocol Specification:** [pipeline/specs/agent_mcp_protocol.md](pipeline/specs/agent_mcp_protocol.md)
- **Raw Research & Stage Notes:** [docs/dahlia_report.txt](docs/dahlia_report.txt)
- **Full Research Paper:** [Dahlia_Lifelike_Reconstruction_Research_Report.pdf](Dahlia_Lifelike_Reconstruction_Research_Report.pdf)

---

## System Architecture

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

---

## Pipeline Stages & Roadmap

Track active milestones and upcoming engine integrations on **[GitHub Projects (Dahlia Roadmap)](https://github.com/YASHK-arch/Dahlia/projects)**.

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
├── .github/                         # Issue/PR/Discussion templates, CI, Dependabot & automation
├── README.md                        # Project overview & quick start
├── CONTRIBUTING.md                  # Contribution workflow, coding standards & verification
├── CODE_OF_CONDUCT.md               # Community standards & enforcement
├── SECURITY.md                      # Security policy & vulnerability disclosure
├── SUPPORT.md                       # Troubleshooting FAQ & support channels
├── CHANGELOG.md                     # Release & change history
├── LICENSE                          # MIT License
├── pyproject.toml                   # Python packaging & Ruff lint config
├── Dahlia_Lifelike_Reconstruction_Research_Report.pdf
├── combined_layer/                  # Unified Blender 5.2+ Extension (`dahlia_studio`)
│   ├── blender_manifest.toml
│   ├── __init__.py
│   ├── bridge/                      # Repo root, CUDA Python & Character DNA detection
│   ├── modules/                     # character_assembly, facial_micro_tuning, im2haircut_metahuman
│   └── pipeline_orchestrator/       # Unified Dahlia Pipeline tab, MCP API & future stubs
├── engines/
│   ├── facial_micro_tuning/         # fmt_core + 01..05 CUDA/Blender scripts
│   ├── im2haircut_metahuman/        # i2h_metahuman + 01..03 CUDA/Blender scripts + references
│   └── future_stubs/                # Python-side bland node contracts for Stage 0/3/4B/5
├── pipeline/                        # External orchestrator & Blender MCP protocol helpers
├── scripts/                         # Extension packager & verification runner
├── docs/                            # Architecture docs, design notes, and showcase renders
├── external_engines/                # Local-only (gitignored): Hunyuan3D-2, Cloth2Tex, character-dna-addon
└── outputs/                         # Local-only (gitignored): generated tuning/groom bundles
```

---

## Contributing

Contributions are welcome! Whether you are improving Blender shader pipelines, implementing a future stub engine (such as FashionCraft or Deep RL likeness refinement), or improving documentation:

1. Read our [Code of Conduct](CODE_OF_CONDUCT.md) and [Contributing Guide](CONTRIBUTING.md).
2. Fork the repository and branch from `main`.
3. Run `python scripts/package_combined_plugin.py` and `python scripts/verify_combined_plugin.py` before opening a Pull Request.

---

## Support, Security & Community

- **Questions & Troubleshooting:** See [SUPPORT.md](SUPPORT.md) or open a [Question issue](https://github.com/YASHK-arch/Dahlia/issues/new?template=question.yml).
- **Bug Reports & Feature Requests:** Use the [GitHub Issue Templates](https://github.com/YASHK-arch/Dahlia/issues/new/choose).
- **Security Vulnerabilities:** Please follow private disclosure instructions in [SECURITY.md](SECURITY.md) (`yashkumar02006@gmail.com`).
- **Maintainer Contact:** Yash Kumar (`yashkumar02006@gmail.com`) | [ArtStation](https://www.artstation.com/artwork/o0988O)

---

## Acknowledgments & Credits

- **Epic Games** — MetaHuman Creator & [OpenRigLogic](https://github.com/EpicGames/OpenRigLogic)
- **Poly Hammer** — [Character DNA Addon](https://github.com/poly-hammer/character-dna-addon) & Interchange pipeline
- **Im2Haircut** — Single-view strand-based hair reconstruction ([arXiv:2509.01469](https://arxiv.org/abs/2509.01469))
- **Tencent Hunyuan3D-2** — 3D shape/texture generation engine
- **Poly Haven** — CC0 HDRI studio lighting catalog
- **Blender Foundation** — Blender 5.2+ & native XPBD Hair Dynamics

---

## License

- Repository orchestration, research code, and documentation are licensed under the [MIT License](LICENSE).
- Blender extension packaging metadata in [`combined_layer/blender_manifest.toml`](combined_layer/blender_manifest.toml) declares `SPDX:GPL-3.0-or-later` for Blender addon compatibility.
