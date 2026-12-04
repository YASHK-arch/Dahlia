"""Pure-Python Ogawa (.abc) parser for Unreal Engine MetaHuman Groom attributes.

Blender's C++ Alembic importer loads curve geometry (`position`, `radius`) accurately,
but skips custom Unreal Engine Groom schema properties (`groom_group_id`, `groom_guide`,
`groom_id`, `groom_color`, `groom_root_uv`). This module extracts them directly from the
Ogawa binary archive in milliseconds using NumPy.
"""

from __future__ import annotations

import logging
import struct
from pathlib import Path

import numpy as np


logger = logging.getLogger(__name__)

KNOWN_UE_GROOM_PROPS: tuple[bytes, ...] = (
    b"groom_color",
    b"groom_group_id",
    b"groom_guide",
    b"groom_id",
    b"groom_basis_type",
    b"groom_curve_type",
    b"groom_group_name",
    b"groom_sim_curve_a",
    b"groom_sim_weight_a",
    b"groom_sim_vertex_a",
    b"groom_sim_lerp_a",
    b"groom_sim_curve_b",
    b"groom_sim_weight_b",
    b"groom_sim_vertex_b",
    b"groom_sim_lerp_b",
    b"groom_root_uv",
    b"groom_width",
)


def read_ue_groom_attributes(
    abc_path: Path,
    num_curves: int,
    num_points: int,
) -> dict[str, np.ndarray]:
    """Extract Unreal Engine Groom curve & point attributes from an Ogawa Alembic file."""
    if num_curves <= 0 or not abc_path.is_file():
        return {}

    try:
        buf = abc_path.read_bytes()
    except OSError as exc:
        logger.warning(f"Failed to read Alembic bytes from {abc_path}: {exc}")
        return {}

    if len(buf) < 16 or buf[:5] != b"Ogawa":
        return {}

    root_off = struct.unpack_from("<Q", buf, 8)[0]
    buf_len = len(buf)

    def read_group(off: int) -> list[tuple[bool, int]]:
        if off == 0 or off + 8 > buf_len:
            return []
        count = struct.unpack_from("<Q", buf, off)[0]
        if count > 200_000 or off + 8 + count * 8 > buf_len:
            return []
        vals = struct.unpack_from(f"<{count}Q", buf, off + 8)
        return [(bool(v & (1 << 63)), v & ((1 << 63) - 1)) for v in vals]

    def read_data(off: int) -> bytes:
        if off == 0 or off + 8 > buf_len:
            return b""
        size = struct.unpack_from("<Q", buf, off)[0]
        if off + 8 + size > buf_len:
            return b""
        return buf[off + 8 : off + 8 + size]

    def parse_prop_names(hdr_bytes: bytes) -> list[str]:
        found: list[tuple[int, str]] = []
        for token in KNOWN_UE_GROOM_PROPS:
            idx = hdr_bytes.find(token)
            if idx != -1:
                found.append((idx, token.decode("ascii")))
        found.sort(key=lambda item: item[0])
        return [name for _, name in found]

    target_lengths = {
        16 + num_curves * 4,
        16 + num_curves * 8,
        16 + num_curves * 12,
        16 + num_points * 4,
        16 + num_points * 8,
        16 + num_points * 12,
    }

    def find_sample_payload(group_off: int, depth: int = 0) -> bytes | None:
        if depth > 5 or group_off == 0:
            return None
        for is_data, child_off in read_group(group_off):
            if is_data:
                if child_off + 8 <= buf_len:
                    raw_size = struct.unpack_from("<Q", buf, child_off)[0]
                    if raw_size in target_lengths and child_off + 8 + raw_size <= buf_len:
                        return buf[child_off + 24 : child_off + 8 + raw_size]
            else:
                res = find_sample_payload(child_off, depth + 1)
                if res is not None:
                    return res
        return None

    extracted: dict[str, np.ndarray] = {}
    visited: set[int] = set()

    def walk(off: int) -> None:
        if off == 0 or off in visited:
            return
        visited.add(off)
        children = read_group(off)
        if not children:
            return

        if children[-1][0]:
            hdr = read_data(children[-1][1])
            if b"groom_group_id" in hdr or b"groom_guide" in hdr:
                prop_children = children[:-1]
                names = parse_prop_names(hdr)
                if len(names) == len(prop_children):
                    for name, (is_d, c_off) in zip(names, prop_children):
                        if is_d or name not in {"groom_group_id", "groom_guide", "groom_id", "groom_color", "groom_root_uv"}:
                            continue
                        payload = find_sample_payload(c_off)
                        if payload is None:
                            continue
                        if name in {"groom_group_id", "groom_guide", "groom_id"} and len(payload) == num_curves * 4:
                            extracted[name] = np.frombuffer(payload, dtype="<i4").copy()
                        elif name == "groom_color" and len(payload) in {num_points * 12, num_curves * 12}:
                            extracted[name] = np.frombuffer(payload, dtype="<f4").reshape(-1, 3).copy()
                        elif name == "groom_root_uv" and len(payload) == num_curves * 8:
                            extracted[name] = np.frombuffer(payload, dtype="<f4").reshape(-1, 2).copy()

        for is_d, c_off in children:
            if not is_d:
                walk(c_off)

    walk(root_off)
    return extracted
