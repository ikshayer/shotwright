"""Focused structural validation tests for mesh geometry accessors."""

from __future__ import annotations

import json
import struct

import pytest

from orchestrator.adapters.assets.gltf import GltfError, inspect_glb


def _glb(document: dict, binary: bytes) -> bytes:
    json_chunk = json.dumps(document, separators=(",", ":")).encode("utf-8")
    json_chunk += b" " * ((-len(json_chunk)) % 4)
    binary_chunk = binary + b"\0" * ((-len(binary)) % 4)
    total = 12 + 8 + len(json_chunk) + 8 + len(binary_chunk)
    return b"".join((
        struct.pack("<4sII", b"glTF", 2, total),
        struct.pack("<II", len(json_chunk), 0x4E4F534A), json_chunk,
        struct.pack("<II", len(binary_chunk), 0x004E4942), binary_chunk,
    ))


def _indexed_mesh(*, attributes: dict, index_count: int = 3) -> bytes:
    binary = b"\0" * 6
    document = {
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": len(binary)}],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(binary)}],
        "accessors": [{
            "bufferView": 0, "componentType": 5123, "count": index_count, "type": "SCALAR",
        }],
        "meshes": [{"primitives": [{"attributes": attributes, "indices": 0}]}],
    }
    return _glb(document, binary)


def test_triangle_primitive_with_indices_still_requires_position() -> None:
    blob = _indexed_mesh(attributes={})

    with pytest.raises(GltfError, match="POSITION"):
        inspect_glb(blob, require_mesh_texture=False)


def test_index_accessor_count_must_fit_its_buffer_view() -> None:
    binary = b"\0" * (3 * 12 + 6)
    document = {
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": len(binary)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": 3 * 12},
            {"buffer": 0, "byteOffset": 3 * 12, "byteLength": 6},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
            {"bufferView": 1, "componentType": 5123, "count": 300, "type": "SCALAR"},
        ],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
    }
    blob = _glb(document, binary)

    with pytest.raises(GltfError, match="exceeds its bufferView"):
        inspect_glb(blob, require_mesh_texture=False)
