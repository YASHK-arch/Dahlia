# Changelog

All notable changes to the **Dahlia** project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- GitHub repository governance and community documentation (`CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`, `SUPPORT.md`, `CHANGELOG.md`).
- GitHub Issue Templates (`.github/ISSUE_TEMPLATE/`), Discussion Templates (`.github/DISCUSSION_TEMPLATE/`), Pull Request Template (`.github/pull_request_template.md`), Dependabot configuration, and automated CI / labeling / stale / community-health workflows.

## [1.0.0] - 2026-12-04

### Added
- Unified **Dahlia Studio (`combined_layer` / `dahlia_studio-1.0.0.zip`)** Blender 5.2+ extension bundling `character_assembly`, `facial_micro_tuning`, `im2haircut_metahuman`, and `pipeline_orchestrator`.
- **Agent-MCP Automation Bridge (`dahlia_mcp`)** exposed via `bpy.app.driver_namespace["dahlia_mcp"]` with `status()`, `verify()`, `heal()`, `run_stage()`, and `run_pipeline()`.
- **Non-Breaking Future Bland Stub Nodes** (`stage0_rl_autosolve`, `stage3a_concept_classifier`, `stage3b_fashioncraft_garment`, `stage3c_hunyuan_hardsurface`, `stage3d_asset_library_search`, `stage3e_predrape_preview_gate`, `stage4b_hybrid_groom_modifier`, `stage5_expression_verifier`) in `combined_layer/pipeline_orchestrator/stubs.py` and `engines/future_stubs/`.
- Unified CUDA engine layout under `engines/facial_micro_tuning/` and `engines/im2haircut_metahuman/`.
- External orchestration layer (`pipeline/`) and packaging/verification scripts (`scripts/package_combined_plugin.py`, `scripts/verify_combined_plugin.py`).
- Curated visual showcase renders and research report (`Dahlia_Lifelike_Reconstruction_Research_Report.pdf`, `docs/architecture.md`, `docs/images/`).

### Changed
- Replaced hardcoded machine paths across Blender operators and CUDA scripts with dynamic resolution via `combined_layer.bridge.dependency_manager`.
- Consolidated separate plugin repositories into a single clean research monorepo while keeping heavy local clones/weights (`external_engines/`) and generated outputs (`outputs/`) gitignored.

### Removed
- Cleaned temporary debug comparison PNGs (`exp_*.png`, `brow_*.png`), intermediate workspace caches, and redundant legacy repo metadata.

[Unreleased]: https://github.com/YASHK-arch/Dahlia/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/YASHK-arch/Dahlia/compare/6a14820...6b8156a
