# Support & Troubleshooting

Need help using **Dahlia Studio**, configuring Blender 5.2+, or running the CUDA / MCP automation pipeline? Here is where to find answers.

---

## Where to Get Help

1. **Documentation First**:
   - [README.md](README.md) — Quick start, prerequisites, and pipeline overview
   - [docs/architecture.md](docs/architecture.md) — Combined layer design & future stub extension guide
   - [pipeline/specs/agent_mcp_protocol.md](pipeline/specs/agent_mcp_protocol.md) — Blender MCP commands and verification loop
   - [Dahlia_Lifelike_Reconstruction_Research_Report.pdf](Dahlia_Lifelike_Reconstruction_Research_Report.pdf) — Full technical background
2. **GitHub Issues (Bugs & Features)**:
   - Search [existing issues](https://github.com/YASHK-arch/Dahlia/issues) first.
   - Open a [Question issue](https://github.com/YASHK-arch/Dahlia/issues/new?template=question.yml) for usage help or a [Bug Report](https://github.com/YASHK-arch/Dahlia/issues/new?template=bug_report.yml) for reproducible defects.
3. **Maintainer Contact**:
   - Email: `yashkumar02006@gmail.com`
   - ArtStation Showcase: https://www.artstation.com/artwork/o0988O

---

## Issue vs. Question Guidelines

| Situation | Where to Post |
| :--- | :--- |
| Crash, traceback, broken Blender operator, wrong shader/modifier behavior | [Bug Report](https://github.com/YASHK-arch/Dahlia/issues/new?template=bug_report.yml) |
| Proposal for a new stage, engine integration, or UI improvement | [Feature Request](https://github.com/YASHK-arch/Dahlia/issues/new?template=feature_request.yml) |
| Missing, outdated, or confusing README/docs instructions | [Documentation Issue](https://github.com/YASHK-arch/Dahlia/issues/new?template=documentation.yml) |
| Setup help, environment configuration, or workflow questions | [Question](https://github.com/YASHK-arch/Dahlia/issues/new?template=question.yml) |
| Security vulnerability | Private email per [SECURITY.md](SECURITY.md) |

---

## Frequently Asked Questions (FAQ)

### 1. Blender says `Character DNA addon is not enabled!`
**Character Assembly** and **Dahlia Studio** bridge to Poly Hammer's `Character DNA` addon (`character_dna`), which provides the native `OpenRigLogic` C++ bindings. Ensure `Character DNA` is installed and enabled in **Edit > Preferences > Get Extensions** before running Stage 1.

### 2. Duplicate panel or registration error after installing `dahlia_studio-1.0.0.zip`
If you previously installed the old standalone extensions (`character_assembly`, `facial_micro_tuning`, or `im2haircut_metahuman`), disable or uninstall them in **Edit > Preferences > Get Extensions** and restart Blender so `dahlia_studio` owns all four tabs cleanly.

### 3. `PyTorch Python executable not found` when running Stage 2 or Stage 4
Stage 2 (`fmt_core`) and Stage 4 (`i2h_metahuman`) invoke a local CUDA-enabled Python interpreter outside Blender. Either:
- Set **CUDA PyTorch Python** in the **Dahlia Pipeline** sidebar panel, or
- Set the `DAHLIA_PYTORCH_PYTHON` environment variable before launching Blender.

### 4. Facial expressions deform weirdly after applying Micro-Tuning
`FMT_MicroSculpt` must be evaluated **before** the `Armature` modifier on `<char>_head_lod0_mesh`. Run **Verify & Auto-Heal Scene** in the **Dahlia Pipeline** tab, or call `bpy.app.driver_namespace["dahlia_mcp"]["heal"]()` via Blender MCP.

### 5. Why do Stage 0, Stage 3, Stage 4B, or Stage 5 report `NOT_IMPLEMENTED_STUB`?
Those stages are intentional non-breaking placeholder ("bland") nodes mapped from [`docs/dahlia_report.txt`](docs/dahlia_report.txt). They return structured IO contracts without mutating your Blender scene so automated pipelines do not crash while future engines (such as FashionCraft or Deep RL head auto-solve) are under development.
