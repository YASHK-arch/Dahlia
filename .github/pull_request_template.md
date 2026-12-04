## Summary

Describe the changes made in this pull request and why they are needed.

### Related Issues
- Fixes #
- Related to #

---

## Affected Areas

- [ ] `combined_layer/modules/` (Character Assembly / Facial Micro-Tuning / Im2Haircut)
- [ ] `combined_layer/pipeline_orchestrator/` or `combined_layer/bridge/` (`dahlia_mcp` / stubs)
- [ ] `engines/` (CUDA solvers or `future_stubs/`)
- [ ] `pipeline/` (External orchestrator / MCP bridge)
- [ ] `docs/` or root documentation (`README.md`, `CONTRIBUTING.md`, etc.)
- [ ] `.github/` (Workflows, templates, Dependabot)

---

## Testing & Verification Instructions

1. Build extension archive:
   ```powershell
   python scripts/package_combined_plugin.py
   ```
2. Run verification suite:
   ```powershell
   python scripts/verify_combined_plugin.py
   ```
3. *(Optional)* Run linter:
   ```powershell
   ruff check combined_layer pipeline scripts engines/future_stubs
   ```

---

## Screenshots / Renders (if UI or visual output changed)

*(Attach Blender viewport screenshots or Cycles verification renders here.)*

---

## Breaking Changes

- [ ] This PR introduces a breaking change to `scene.*` properties, `bpy.ops.*` names, or `dahlia_mcp` contracts (describe migration steps below if checked).

---

## Contributor Checklist

- [ ] I read [CONTRIBUTING.md](CONTRIBUTING.md) and [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md)
- [ ] No generated outputs (`outputs/`), local clones (`external_engines/`), `.blend` files, or secrets are included
- [ ] `scripts/package_combined_plugin.py` and `scripts/verify_combined_plugin.py` pass
- [ ] Updated [CHANGELOG.md](CHANGELOG.md) and relevant documentation
