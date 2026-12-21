# Dahlia

**An End-to-End Agentic, Differentiable Inverse Rendering, and Multi-Engine Pipeline for Lifelike MetaHuman Reconstruction**

[![CI & Extension Build](https://github.com/YASHK-arch/Dahlia/actions/workflows/ci.yml/badge.svg)](https://github.com/YASHK-arch/Dahlia/actions/workflows/ci.yml)
[![Version](https://img.shields.io/badge/version-v1.0.0-blue.svg)](CHANGELOG.md)
[![Blender](https://img.shields.io/badge/Blender-5.2%2B-orange.svg)](https://www.blender.org/)
[![License: MIT](https://img.shields.io/github/license/YASHK-arch/Dahlia)](LICENSE)
[![GitHub Issues](https://img.shields.io/github/issues/YASHK-arch/Dahlia)](https://github.com/YASHK-arch/Dahlia/issues)
[![GitHub Pull Requests](https://img.shields.io/github/issues-pr/YASHK-arch/Dahlia)](https://github.com/YASHK-arch/Dahlia/pulls)
[![Contributors](https://img.shields.io/github/contributors/YASHK-arch/Dahlia)](https://github.com/YASHK-arch/Dahlia/graphs/contributors)

- **ArtStation Showcase (Dahlia, Prognostic):** https://www.artstation.com/artwork/o0988O
- **ArtStation Showcase (Marta, Prognostic):** https://www.artstation.com/artwork/DYmLoo
- **Research Report:** [Dahlia_Lifelike_Reconstruction_Research_Report.pdf](Dahlia_Lifelike_Reconstruction_Research_Report.pdf)

<p align="center">
  <img src="renders/dahlia-renders/artstation_github_repo_cover.png" alt="Dahlia Engine Cover — ArtStation Showcase" width="100%">
</p>

---

## Table of Contents

- [Purpose & Overview](#purpose--overview)
- [Visual Results](#visual-results)
  - [Marta, Prognostic — ArtStation Showcase](#marta-prognostic--artstation-showcase)
  - [Dahlia, Prognostic — ArtStation Showcase](#dahlia-prognostic--artstation-showcase)
- [How It Works](#how-it-works)
- [Setup & Installation](#setup--installation)
- [Usage Examples & Agent-MCP Automation](#usage-examples--agent-mcp-automation)
- [Pipeline Stages & Roadmap](#pipeline-stages--roadmap)
- [Repository Structure](#repository-structure)
- [Contributing](#contributing)
- [Support, Security & Community](#support-security--community)
- [Acknowledgments & Credits](#acknowledgments--credits)
- [License](#license)

---

## Purpose & Overview

**Dahlia** is an open research pipeline for reconstructing **lifelike, animation-ready MetaHuman characters** from 2D reference imagery inside **Blender 5.2+**. It brings together Unreal Engine's **OpenRigLogic** DNA rigs, **CUDA differentiable inverse rendering**, **multi-part garment & hard-surface prop generation**, **neural & physics-based hair grooming**, and **Agent-MCP automation** inside one unified extension (`dahlia_studio`).

> **Why programmatic agentic 3D character creation?** Generating 3D character renders programmatically with agents isn't meant to replace artistic direction — it dramatically accelerates the leap from 2D concept art to fully realized 3D figures, letting teams rapidly iterate and evaluate how a character truly holds up in 3D space, lighting, and motion rather than guessing on a flat drawing board.

#### From 2D Concept Art to Lifelike 3D Render (Agentic Pipeline)

The goal of Dahlia is to take annotated 2D concept art and reconstruct a complete, rig-ready, physically simulated 3D character inside Blender 5.2+ using an agentic multi-engine pipeline:

<table>
  <tr>
    <th width="50%">Input — 2D Concept Art (<em>Wood Gatherer</em>)</th>
    <th width="50%">Output — Final 3D Cycles Render (<em>Marta</em>)</th>
  </tr>
  <tr>
    <td align="center" valign="top">
      <img src="renders/pixie-renders/wood_gatherer_concept_art.jpg" alt="Wood Gatherer 2D Concept Art Sheet" width="100%"><br>
      <sub>Annotated character study driving MetaHuman assembly, outfit, props, pose &amp; palette (this is an image I got from Pinterest)</sub>
    </td>
    <td align="center" valign="top">
      <img src="renders/pixie-renders/pixie_full_highres.png" alt="Marta Final High-Resolution 3D Cycles Render" width="100%"><br>
      <sub>End-to-end 3D reconstruction in Blender 5.2+ (2400×3600, Cycles, 4K displaced wood, upgraded eye shaders &amp; golden-hour lighting)</sub>
    </td>
  </tr>
</table>

Traditional character reconstruction fragments across disconnected tools: exporting from Unreal strips micro-sculpt detail and physics, single-shot 3D generators produce unusable clothing topology and muddy textures, and look-dev requires dozens of repetitive manual tweaks. Dahlia solves this by pairing specialized local engines with an agent-controlled Blender workspace:

- **Full-Fidelity MetaHuman Assembly (`Stage 1`)**: Rebuilds complete `.manifest` exports over **Character DNA** with live OpenRigLogic wrinkle maps, Alembic grooms mapped to Blender 5.2 **XPBD Hair Dynamics**, cloth skin-culling masks, multi-layered PBR skin/eye/teeth shaders, and Poly Haven studio lighting.
- **Multi-View Differentiable Facial Micro-Tuning (`Stage 2`)**: Uses a CUDA differentiable renderer and 68-point 3D FAN landmarks to optimize resting FaceBoard mood and rest-space $\Delta V$ (locked at the neck seam), baking vertical lip sulci and micro-pores into a **1.54M-vertex Level-3 Multires** physical sculpt alongside **4K biophysical PBR & eye maps**.
- **Outfit, Garment & Prop Pipeline (`Stages 3A–3C`)**: Splits outfit concepts into deformable garments vs. rigid accessories, unwraps and drapes clothing via **FashionCraft** VBD/OGC cloth physics, and generates/refines hard-surface props locally with **Hunyuan3D-2**.
- **Neural, Hybrid & Physics-Driven Hair (`Stages 4, 4B, 4C`)**: Supports single-view **Im2Haircut** reconstruction onto MetaHuman `DiffuseUV` scalp domes, selective **hybrid base-groom editing** (inheriting materials, rigs, and XPBD dynamics), and **Digital Salon** CUDA elastic/SDF hair simulation.
- **Plugin-Backed Agent-MCP Loop (`combined_layer` + `dahlia_mcp`)**: Packages every working module into one installable Blender extension (`dahlia_studio`) and exposes `dahlia_mcp` so an AI agent via Blender MCP can run stages, verify modifier/rig integrity, auto-heal errors, pause at human visual feedback gates, and script custom refinements (posing, props, eye/wood shaders, cinematic lighting, turntables) where automated solvers stop.

---

## Visual Results

### Marta, Prognostic — ArtStation Showcase

All renders, cloth-drape checks, and turntables below are from the **[ArtStation — Marta, Prognostic](https://www.artstation.com/artwork/DYmLoo)** showcase.

#### High-Resolution Cycles Renders & Assembly Baseline

<table>
  <tr>
    <th width="34%">Final Render (2400×3600, 256 spp)</th>
    <th width="33%">Environment Grass Pass (16-bit, 384 spp)</th>
    <th width="33%">Assembled Baseline (Pre-Pose)</th>
  </tr>
  <tr>
    <td align="center" valign="top">
      <img src="renders/pixie-renders/pixie_full_highres.png" alt="Marta Final High-Resolution Cycles Render" width="100%"><br>
      <sub><a href="renders/pixie-renders/pixie_full_highres.png">Full-Res PNG (9.8 MB)</a></sub>
    </td>
    <td align="center" valign="top">
      <img src="renders/pixie-renders/pixie_full_highres_v2.png" alt="Marta High-Resolution Render with Foreground Grass" width="100%"><br>
      <sub><a href="renders/pixie-renders/pixie_full_highres_v2.png">Full-Res 16-bit PNG (24.6 MB)</a></sub>
    </td>
    <td align="center" valign="top">
      <img src="renders/pixie-renders/pixie_fullbody_eyelevel.png" alt="Marta Eye-Level Assembled Full-Body Baseline" width="100%"><br>
      <sub><a href="renders/pixie-renders/pixie_fullbody_eyelevel.png">Full-Res PNG (4.6 MB)</a></sub>
    </td>
  </tr>
</table>

#### Cloak Cloth-Drape Verification (Front / Three-Quarter / Back)

| Front | Three-Quarter | Back |
| :---: | :---: | :---: |
| <img src="renders/pixie-renders/cloak_drape_front.png" alt="Marta Cloak Drape Front" width="100%"> | <img src="renders/pixie-renders/cloak_drape_3q.png" alt="Marta Cloak Drape Three-Quarter" width="100%"> | <img src="renders/pixie-renders/cloak_drape_back.png" alt="Marta Cloak Drape Back" width="100%"> |

#### Marta 360° Turntables

<table>
  <tr>
    <th width="50%">Cycles 360° Turnaround (Assembled)</th>
    <th width="50%">Workbench Clay 360° Turntable (Posed + Props)</th>
  </tr>
  <tr>
    <td align="center" valign="top">
      <img src="renders/pixie-renders/pixie_turnaround_360.gif" alt="Marta Cycles 360° Turnaround GIF" width="100%">
    </td>
    <td align="center" valign="top">
      <img src="renders/pixie-renders/pixie_turntable_workbench.gif" alt="Marta Workbench Clay 360° Turntable GIF" width="100%">
    </td>
  </tr>
</table>

---

### Dahlia, Prognostic — ArtStation Showcase

All renders, viewport captures, and turntables below are from the **[ArtStation — Dahlia, Prognostic](https://www.artstation.com/artwork/o0988O)** showcase.

#### Im2Haircut Ponytail Groom Variant

<p align="center">
  <img src="renders/resized/dahlia_ponytail.png" alt="Dahlia Im2Haircut Ponytail Variant" width="75%"><br>
  <sub><a href="renders/dahlia-renders/dahlia_ponytail.png">Full-Res PNG</a></sub>
</p>

<table>
  <tr>
    <th width="50%">Final Hero Render (Wink, Camera &amp; Drink Props)</th>
    <th width="50%">Mood &amp; Smile Look-Dev</th>
  </tr>
  <tr>
    <td width="50%" align="center" valign="top">
      <img src="renders/resized/dahlia_best.png" alt="Dahlia Final Hero Render" width="100%"><br>
      <sub><a href="renders/dahlia-renders/dahlia_best.png">Full-Res PNG</a></sub>
    </td>
    <td width="50%" align="center" valign="top">
      <img src="renders/dahlia-renders/mood.png" alt="Dahlia Mood &amp; Smile Render" width="100%">
    </td>
  </tr>
</table>

#### Full-Body Turnaround Strip

<p align="center">
  <img src="renders/dahlia-renders/dahlia_full_body_strip.png" alt="Dahlia Full-Body 4-View Turnaround Strip" width="100%">
</p>

#### Facial Micro-Tuning, Physical Multires Sculpt & Viewport Overlays

| Stage 2 4K Biophysical PBR & Eye Shader | 1.54M-Vert Level-3 Multires Clay Sculpt | Tuned Cranial & Nasolabial Profile |
| :---: | :---: | :---: |
| <img src="renders/dahlia-renders/exp_A_current.png" alt="Facial Micro-Tuning 4K PBR Portrait" width="100%"> | <img src="renders/dahlia-renders/06_clay_after_sculpt.png" alt="Level-3 Multires Physical Clay Sculpt" width="100%"> | <img src="renders/dahlia-renders/02_after_tuned_bald_right_profile.png" alt="Tuned Bald Right Profile" width="100%"> |

#### Blender Workbench Rig & Groom Overlays

<p align="center">
  <img src="renders/resized/dahlia_workbench_overlays.png" alt="Blender Workbench Rig and Groom Overlays" width="85%"><br>
  <sub><a href="renders/dahlia-renders/dahlia_workbench_overlays.png">Full-Res PNG</a></sub>
</p>

#### Sculpt Viewport Close-Up (MatCap + Hair Curves)

<p align="center">
  <img src="renders/dahlia-renders/ss.png" alt="Blender MatCap Micro-Pore and Strand Close-Up" width="85%">
</p>

#### Dahlia 360° Turntables

<table>
  <tr>
    <th width="50%">Cycles Portrait Turntable (Still Camera)</th>
    <th width="50%">MatCap Sculpt &amp; Topology Turntable</th>
  </tr>
  <tr>
    <td align="center" valign="top">
      <img src="renders/dahlia-renders/dahlia_turntable_still_cam.gif" alt="Dahlia Cycles Portrait Turntable GIF" width="100%">
    </td>
    <td align="center" valign="top">
      <img src="renders/dahlia-renders/dahlia_turntable_matcap.gif" alt="Dahlia MatCap Sculpt and Topology Turntable GIF" width="100%">
    </td>
  </tr>
</table>

---

## How It Works

```mermaid
flowchart LR
    Repo["Dahlia Consolidated Repo"] --> Ext["combined_layer (dahlia_studio.zip)"]
    Repo --> Engines["engines/ (CUDA PyTorch & Physics Solvers)"]
    Ext --> Blender["Blender 5.2+ Workspace & N-Panel Tabs"]
    Ext --> MCPNS["dahlia_mcp Driver Namespace"]
    Agent["AI Agent via Blender MCP (execute_blender_code + look)"] <--> MCPNS
    Agent <--> Engines
    Agent --> Verify["verify() & auto_heal() + Visual QA"]
    Verify --> Gate["Human Feedback / Approval Gate"]
```

1. **Assemble Base Character (`Stage 1`)**: Imports a MetaHuman `.json` manifest over **Character DNA** with live OpenRigLogic wrinkle maps, Alembic hair grooms (mapped to Blender 5.2 XPBD Hair Dynamics), skin-culling masks, PBR shaders, and Poly Haven HDRIs.
2. **Optimize Likeness & Surface Detail (`Stage 2`)**: Runs multi-view CUDA differentiable inverse rendering and landmark fitting to solve resting FaceBoard mood and rest-space $\Delta V$, baking micro-pores and lip sulci into Level-3 Multires geometry and 4K biophysical PBR maps.
3. **Build Outfit & Props (`Stages 3A–3C`)**: Classifies reference items into soft garments vs. rigid props, unwraps/sews/drapes garments using FashionCraft cloth physics, and generates hard-surface props locally via Hunyuan3D-2.
4. **Groom & Simulate Hair (`Stages 4, 4B, 4C`)**: Reconstructs single-view strands via Im2Haircut, modifies existing MetaHuman groom components selectively, or simulates elastic/SDF hair dynamics with Digital Salon CUDA physics.
5. **Orchestrate, Verify & Polish (`dahlia_mcp` + Human Gates)**: An AI agent executes stages through `bpy.app.driver_namespace["dahlia_mcp"]`, checks modifier order and rig health via `verify()`/`heal()`, captures multi-angle Cycles/Workbench checks, and pauses at human approval gates (`human_gate=True`).

---

## Setup & Installation

### Quick Start (< 5 Minutes)

```powershell
# 1. Clone the repository
git clone https://github.com/YASHK-arch/Dahlia.git
cd Dahlia

# 2. Package the unified Blender 5.2+ extension (`dist/dahlia_studio-1.0.0.zip`)
python scripts/package_combined_plugin.py

# 3. Verify syntax, stub contracts, archive contents, and Blender registration
python scripts/verify_combined_plugin.py
```

4. In **Blender 5.2+**, go to **Edit > Preferences > Get Extensions** → click `⌄` → **Install from Disk...** → select `dist/dahlia_studio-1.0.0.zip`.
5. Open the 3D Viewport Sidebar (`N`) → **Dahlia Pipeline** tab → click **Check Environment & MCP**.

### Prerequisites

| Component | Requirement | Notes |
| :--- | :--- | :--- |
| **Blender** | `5.2.0` or newer | Required for Blender 5.2 XPBD Hair Dynamics and extension manifest schema |
| **Character DNA** | Installed & enabled | Provides native `OpenRigLogic` C++ bindings (free edition from Poly Hammer works) |
| **Python (Tooling)** | `>= 3.11` | Used for packaging (`scripts/package_combined_plugin.py`) and verification |
| **CUDA PyTorch Env** | PyTorch, OpenCV, `face-alignment`, SciPy, Pillow | Optional for Stage 1 UI; **required** for Stage 2, Stage 3C & Stage 4/4C neural/physics solvers |

### Upgrading from Separate Addons

If you previously installed `character_assembly`, `facial_micro_tuning`, or `im2haircut_metahuman` individually in Blender:
1. Disable or uninstall those three standalone extensions in **Edit > Preferences > Get Extensions** to prevent duplicate sidebar tabs.
2. Install `dist/dahlia_studio-1.0.0.zip` — all pipeline tabs (**Dahlia Pipeline**, **Character Assembly**, **Facial Micro-Tuning**, **Im2Haircut**, **Digital Salon**) are managed by one extension.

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
from pipeline import DahliaPipelineOrchestrator

orch = DahliaPipelineOrchestrator()

# Query a planned future stub node safely without mutating the scene
stub_result = orch.run_future_stub("stage3d_asset_library_search", {"query": "leather belt pouch"})
print(stub_result["status"], stub_result["message"])
```

### Full Documentation & API References

- **Architecture & Extending Stub Nodes:** [docs/architecture.md](docs/architecture.md)
- **Hybrid Hair Grooming Notes:** [docs/hair_plugin_pipeline.md](docs/hair_plugin_pipeline.md)
- **Agent-MCP Protocol Specification:** [pipeline/specs/agent_mcp_protocol.md](pipeline/specs/agent_mcp_protocol.md)
- **Raw Research & Stage Notes:** [docs/dahlia_report.txt](docs/dahlia_report.txt)
- **Full Research Paper:** [Dahlia_Lifelike_Reconstruction_Research_Report.pdf](Dahlia_Lifelike_Reconstruction_Research_Report.pdf)

---

## Pipeline Stages & Roadmap

Track active milestones and upcoming engine integrations on **[GitHub Projects (Dahlia Roadmap)](https://github.com/YASHK-arch/Dahlia/projects)**.

| Stage | Status | Module / Engine | Capabilities |
| :--- | :--- | :--- | :--- |
| `stage0_rl_autosolve` | `FUTURE_STUB` | UE MetaHuman + Deep RL | Auto-solve base head & tune weights via human positive/negative RL feedback |
| `stage1_character_assembly` | **IMPLEMENTED** | `character_assembly` + `character_dna` | `.json` manifest import, OpenRigLogic drivers, `.abc` grooms + XPBD, skin culling, PBR shaders, Poly Haven HDRIs |
| `stage2_facial_micro_tuning` | **IMPLEMENTED** | `facial_micro_tuning` + `fmt_core` | Multi-view differentiable solver, FaceBoard mood transfer, rest-space GeometryNodes $\Delta V$, Level-3 Multires sculpt, 4K biophysical PBR |
| `stage3a_concept_classifier` | **IMPLEMENTED** | `fashioncraft_atelier` + `concept_extractor` | Split outfit references into deformable garments, hard-surface props, cloth strips, and headwear crops |
| `stage3b_fashioncraft_garment` | **IMPLEMENTED** | FashionCraft v0.2.7 + Pattern Unwrapper | Unwrap cloth assets into 2D sewing patterns, sew garments, and drape with VBD/OGC physics on MetaHuman |
| `stage3c_hunyuan_hardsurface` | **IMPLEMENTED** | Hunyuan3D-2 + Cycles PBR Refiner | Local CUDA generation of rigid accessories/props with PBR refinement, scaling, and rig attachment |
| `stage3d_asset_library_search` | `FUTURE_STUB` | Sketchfab + Z-Emotion | Free online asset search & visual candidate picker before regenerating |
| `stage3e_predrape_preview_gate` | `FUTURE_STUB` | Image-Gen + MCP Attach | 2D try-on preview approval gate prior to MCP cloth draping |
| `stage4_im2haircut_groom` | **IMPLEMENTED** | `im2haircut_metahuman` + `i2h_metahuman` | Single-view 180-angle Gabor + differentiable strand solver → native `CURVES` + `DiffuseUV` + XPBD |
| `stage4b_hybrid_groom_modifier` | **IMPLEMENTED** | ML Component Analyzer + Hybrid Im2Haircut | Segment/label imported MetaHuman hair components and selectively remove/modify/regenerate while keeping materials, rigs, and physics |
| `stage4c_digital_salon_physics` | **IMPLEMENTED** | `digital_salon` CUDA | Implicit elastic bend/torsion springs, volumetric head/shoulder SDF friction, FLIP/PIC volume, and copilot grooming |
| `stage5_expression_verifier` | `FUTURE_STUB` | OpenRigLogic + MCP QA | Expression micro-details (wink tension, wrinkle folds) + automated MCP visual verification |

---

## Repository Structure

```text
Dahlia/
├── .github/                         # Issue/PR/Discussion templates, CI, Dependabot & automation
├── README.md                        # Project overview, visual results (Marta & Dahlia) & setup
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
│   ├── modules/                     # character_assembly, facial_micro_tuning, im2haircut_metahuman, digital_salon
│   └── pipeline_orchestrator/       # Unified Dahlia Pipeline tab, MCP API & future stubs
├── engines/
│   ├── facial_micro_tuning/         # fmt_core + 01..05 CUDA/Blender scripts
│   ├── im2haircut_metahuman/        # i2h_metahuman + 01..03 CUDA/Blender scripts + references
│   ├── digital_salon/               # ds_core + CUDA elastic/SDF hair physics scripts
│   └── future_stubs/                # Python-side bland node contracts for Stage 0/3D/3E/5
├── pipeline/                        # External orchestrator & Blender MCP protocol helpers
├── scripts/                         # Extension packager & verification runner
├── renders/                         # Tracked showcase renders, concept art & turntable GIFs
│   ├── pixie-renders/               # Wood Gatherer concept art, Marta stills, cloak drapes & 360° GIFs
│   ├── dahlia-renders/              # Dahlia ArtStation stills, sculpts & turntable GIFs
│   ├── resized/                     # Web-optimized previews for README embedding
│   ├── dress_test/                  # Garment & cloth-drape test renders
│   └── experimentations/            # Micro-tuning & Im2Haircut diagnostic plates
├── docs/                            # Architecture docs, hair pipeline notes & research text
├── external_engines/                # Local-only (gitignored): Hunyuan3D-2, Cloth2Tex, character-dna-addon
└── outputs/                         # Local-only (gitignored): generated tuning/groom/render bundles
```

---

## Contributing

Contributions are welcome! Whether you are improving Blender shader pipelines, implementing a future stub engine (such as Stage 0 Deep RL likeness refinement or Stage 5 expression QA), or improving documentation:

1. Read our [Code of Conduct](CODE_OF_CONDUCT.md) and [Contributing Guide](CONTRIBUTING.md).
2. Fork the repository and branch from `main`.
3. Run `python scripts/package_combined_plugin.py` and `python scripts/verify_combined_plugin.py` before opening a Pull Request.

---

## Support, Security & Community

- **Questions & Troubleshooting:** See [SUPPORT.md](SUPPORT.md) or open a [Question issue](https://github.com/YASHK-arch/Dahlia/issues/new?template=question.yml).
- **Bug Reports & Feature Requests:** Use the [GitHub Issue Templates](https://github.com/YASHK-arch/Dahlia/issues/new/choose).
- **Security Vulnerabilities:** Please follow private disclosure instructions in [SECURITY.md](SECURITY.md) (`yashkumar02006@gmail.com`).
- **Maintainer Contact:** Yash Kumar (`yashkumar02006@gmail.com`) | [ArtStation (Dahlia)](https://www.artstation.com/artwork/o0988O) | [ArtStation (Marta)](https://www.artstation.com/artwork/DYmLoo)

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
