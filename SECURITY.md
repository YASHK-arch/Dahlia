# Security Policy

## Supported Versions

Security updates and bug fixes are actively provided for the latest release branch on `main`:

| Version | Supported |
| :--- | :--- |
| `1.0.x` (`main`) | :white_check_mark: Active support |
| Pre-consolidation standalone addons (`< 1.0.0`) | :x: Deprecated (upgrade to `dahlia_studio`) |

---

## Reporting a Vulnerability

**Please do not report security vulnerabilities through public GitHub issues.**

If you discover a security vulnerability (for example: arbitrary code execution via crafted manifests/bundles, unsafe subprocess command construction, path traversal in bundle extraction, or dependency vulnerabilities), report it privately:

1. **GitHub Private Vulnerability Reporting** (if enabled on the repository): Use the **Security > Advisories > Report a vulnerability** tab on [YASHK-arch/Dahlia](https://github.com/YASHK-arch/Dahlia/security).
2. **Direct Maintainer Email**: Send details to **yashkumar02006@gmail.com** with the subject `[SECURITY] Dahlia: <brief description>`.

Please include:
- A clear description of the vulnerability and affected file(s)
- Steps or a minimal proof-of-concept to reproduce the issue
- Potential impact (e.g., Blender extension runtime, CUDA subprocess execution, MCP bridge)

---

## Response Timeline

- **Acknowledgment**: Within **48 hours** of report receipt.
- **Initial Triage & Assessment**: Within **7 calendar days**.
- **Patch & Coordinated Disclosure**: Target resolution within **30 days** for confirmed vulnerabilities, with credit given to the reporter unless anonymity is requested.

---

## Security Best Practices for Contributors

- **Subprocess Safety**: Always invoke external Python/CUDA executables with list arguments (`subprocess.run([str(py_exe), ...])`), never `shell=True`.
- **Path Validation**: Validate user-supplied `CharacterAssemblyManifest.json`, `TuningBundleManifest.json`, and `GroomBundleManifest.json` asset paths before reading or writing.
- **No Secrets or Local Credentials**: Never commit `.env` files, API tokens (Sketchfab/Poly Haven/GitHub), or absolute local filesystem paths (`C:\Users\...`).
- **MCP Bridge Scope**: Keep `bpy.app.driver_namespace["dahlia_mcp"]` scoped to scene inspection, pipeline stage dispatch, and safe recovery helpers.
