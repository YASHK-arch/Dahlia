# Contributing to Dahlia

Thank you for your interest in contributing to **Dahlia**! We welcome bug reports, documentation improvements, Blender MCP workflow enhancements, shader/physics refinements, and implementations of planned future pipeline stages.

By participating in this project, you agree to abide by our [Code of Conduct](CODE_OF_CONDUCT.md).

---

## Table of Contents

- [How to Report Bugs](#how-to-report-bugs)
- [How to Suggest Features](#how-to-suggest-features)
- [Development Setup](#development-setup)
- [Pull Request Process](#pull-request-process)
- [Coding Standards](#coding-standards)
- [Testing & Verification Requirements](#testing--verification-requirements)
- [Documentation Requirements](#documentation-requirements)

---

## How to Report Bugs

Before opening a bug report, please search [existing issues](https://github.com/YASHK-arch/Dahlia/issues) to avoid duplicates.

Use the **[Bug Report template](https://github.com/YASHK-arch/Dahlia/issues/new?template=bug_report.yml)** and include:
- OS, Blender version (e.g., `5.2.0 LTS`), and Character DNA addon version
- CUDA GPU / PyTorch environment details (if reporting Stage 2 or Stage 4 issues)
- Which module is affected (`combined_layer`, `character_assembly`, `facial_micro_tuning`, `im2haircut_metahuman`, `pipeline_orchestrator`, or `engines`)
- Minimal reproduction steps and any Blender console / traceback logs

---

## How to Suggest Features

Use the **[Feature Request template](https://github.com/YASHK-arch/Dahlia/issues/new?template=feature_request.yml)** (or **Ideas** discussion template if Discussions are enabled).

If proposing an implementation for a planned future stage (e.g., `stage3b_fashioncraft_garment`, `stage0_rl_autosolve`, `stage4b_hybrid_groom_modifier`, or `stage5_expression_verifier`), reference its contract in `combined_layer/pipeline_orchestrator/stubs.py` and `engines/future_stubs/nodes.py`.

---

## Development Setup

### 1. Clone and Inspect

```powershell
git clone https://github.com/YASHK-arch/Dahlia.git
cd Dahlia
```

### 2. Python Environment

- **Core packaging & verification** requires Python `>= 3.11` with `numpy`, `pillow`, and `ruff`:
  ```powershell
  python -m pip install -e ".[dev]"
  ```
- **CUDA neural engines (`engines/facial_micro_tuning`, `engines/im2haircut_metahuman`)** additionally require PyTorch with CUDA, OpenCV, SciPy, `face-alignment`, and `trimesh`:
  ```powershell
  python -m pip install -e ".[neural,dev]"
  ```

### 3. Blender 5.2+ Extension Development

- Install **Blender 5.2+** and ensure **Character DNA** is enabled in **Edit > Preferences > Get Extensions**.
- Build the unified extension zip after modifying `combined_layer/`:
  ```powershell
  python scripts/package_combined_plugin.py
  ```
- Point Blender to the local repo if needed via `DAHLIA_REPO_ROOT` and `DAHLIA_PYTORCH_PYTHON`.

---

## Pull Request Process

1. **Branch from `main`** using a descriptive prefix:
   - `feat/<short-name>` for new features or stub implementations
   - `fix/<short-name>` for bug fixes
   - `docs/<short-name>` for documentation updates
   - `chore/<short-name>` for CI, packaging, or maintenance
2. **Keep changes focused**: Do not commit generated artifacts (`outputs/`, `external_engines/`, `.venv/`, `*.blend`, `dist/*.zip`).
3. **Preserve backward compatibility**:
   - Keep existing operator `bl_idname`s (`character_assembly.*`, `fmt.*`, `i2h.*`, `dahlia.*`) and `Scene` property names intact.
   - Keep `bpy.app.driver_namespace["dahlia_mcp"]` keys backwards compatible.
   - Ensure future stub nodes remain safe no-ops unless explicitly hooked.
4. **Complete the PR template checklist** in [`.github/pull_request_template.md`](.github/pull_request_template.md) and ensure GitHub Actions CI checks pass.

---

## Coding Standards

- **Formatting & Linting**: Follow [`pyproject.toml`](pyproject.toml) (`ruff`, `line-length = 120`, Python `>= 3.11` type hints with `from __future__ import annotations`).
  ```powershell
  ruff check combined_layer pipeline scripts engines/future_stubs
  ```
- **Blender Addon Conventions**:
  - Guard `bpy.utils.register_class` / `unregister_class` against duplicate registration.
  - Never hardcode machine-specific user paths (`C:\Users\...`); always resolve through `combined_layer.bridge.dependency_manager` or `pipeline.config`.
  - Use `next(n for n in mat.node_tree.nodes if n.type == ...)` or explicit custom node names (`CA_*`) safely when traversing shader trees.

---

## Testing & Verification Requirements

Before submitting any PR, run:

```powershell
python scripts/package_combined_plugin.py
python scripts/verify_combined_plugin.py
```

This validates:
1. Python bytecode compilation across `combined_layer/`, `engines/`, `pipeline/`, and `scripts/`.
2. All 8 future stub node contracts and `pipeline.mcp_bridge` helpers.
3. The packaged `dist/dahlia_studio-1.0.0.zip` archive layout (single root `blender_manifest.toml`, all bundled submodules present).
4. Headless Blender `register()` / `dahlia_mcp` / `unregister()` verification when Blender 5.2+ is available locally.

---

## Documentation Requirements

- Update [README.md](README.md), [docs/architecture.md](docs/architecture.md), or [pipeline/specs/agent_mcp_protocol.md](pipeline/specs/agent_mcp_protocol.md) whenever adding operators, pipeline stages, or MCP commands.
- Add an entry under `## [Unreleased]` in [CHANGELOG.md](CHANGELOG.md) for user-visible changes.
- Reference only committed assets inside `docs/images/` (never link temporary files in `outputs/`).
