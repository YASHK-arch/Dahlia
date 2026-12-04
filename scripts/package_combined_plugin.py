"""Package `combined_layer/` into a single Blender 5.2+ installable extension (`dist/dahlia_studio-1.0.0.zip`)."""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path


def build_combined_extension(out_name: str = "dahlia_studio-1.0.0.zip") -> Path:
    repo_root = Path(__file__).resolve().parents[1]
    src_dir = repo_root / "combined_layer"
    dist_dir = repo_root / "dist"
    dist_dir.mkdir(parents=True, exist_ok=True)
    out_zip = dist_dir / out_name

    excluded_parts = {"__pycache__", ".git", ".pytest_cache", ".ruff_cache", ".mypy_cache"}
    excluded_suffixes = {".pyc", ".pyo", ".blend1", ".tmp"}

    if not (src_dir / "blender_manifest.toml").is_file():
        raise FileNotFoundError(f"Missing blender_manifest.toml in {src_dir}")

    file_count = 0
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(src_dir.rglob("*")):
            if not file_path.is_file():
                continue
            if any(part in excluded_parts for part in file_path.parts):
                continue
            if file_path.suffix in excluded_suffixes:
                continue
            rel = file_path.relative_to(src_dir)
            zf.write(file_path, arcname=rel.as_posix())
            file_count += 1

    print(f"Built combined Blender 5.2+ extension: {out_zip} ({file_count} files, {out_zip.stat().st_size:,} bytes)")
    return out_zip


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Dahlia Studio combined Blender extension zip.")
    parser.add_argument("--name", default="dahlia_studio-1.0.0.zip")
    args = parser.parse_args()
    build_combined_extension(out_name=args.name)


if __name__ == "__main__":
    main()
