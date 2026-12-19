"""Focused structural validation tests for mesh geometry accessors."""

from __future__ import annotations

import json
import struct

import pytest

from orchestrator.adapters.assets.gltf import GltfError, inspect_glb, measure_native_bounds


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


def _json_only_glb(document: dict) -> bytes:
    json_chunk = json.dumps(document, separators=(",", ":")).encode("utf-8")
    json_chunk += b" " * ((-len(json_chunk)) % 4)
    total = 12 + 8 + len(json_chunk)
    return b"".join((
        struct.pack("<4sII", b"glTF", 2, total),
        struct.pack("<II", len(json_chunk), 0x4E4F534A), json_chunk,
    ))


_PNG_MAGIC = b"\x89PNG\r\n\x1a\n" + b"\0" * 8


def _data_uri(mime: str, payload: bytes) -> str:
    import base64

    return f"data:{mime};base64,{base64.b64encode(payload).decode('ascii')}"


def _embedded_triangle(*, image_uri: str | None = None, buffer_uri: str | None = None) -> bytes:
    """One triangle whose positions live in a data: URI buffer, with an optional image."""
    positions = struct.pack("<9f", 0, 0, 0, 1, 0, 0, 0, 1, 0)
    document: dict = {
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": len(positions),
                     "uri": buffer_uri or _data_uri("application/octet-stream", positions)}],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(positions)}],
        "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
                       "min": [0, 0, 0], "max": [1, 1, 0]}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
    }
    if image_uri is not None:
        document["images"] = [{"uri": image_uri}]
    return _json_only_glb(document)


def test_generic_mode_accepts_embedded_data_uri_buffers_and_images() -> None:
    raw = _embedded_triangle(image_uri=_data_uri("image/png", _PNG_MAGIC))
    info = inspect_glb(raw, require_mesh_texture=False, allow_data_uris=True)
    assert info.face_count == 1 and info.image_count == 1 and info.buffer_count == 1


def test_strict_mode_still_refuses_embedded_data_uris() -> None:
    with pytest.raises(GltfError, match="self-contained"):
        inspect_glb(_embedded_triangle(), require_mesh_texture=False)


@pytest.mark.parametrize("where", ["buffer", "image"])
def test_generic_mode_still_refuses_external_uris(where: str) -> None:
    raw = (_embedded_triangle(buffer_uri="geometry.bin") if where == "buffer"
           else _embedded_triangle(image_uri="textures/wall.png"))
    with pytest.raises(GltfError, match="external URI|without URI"):
        inspect_glb(raw, require_mesh_texture=False, allow_data_uris=True)


def test_generic_mode_checks_embedded_image_bytes_against_their_mime_type() -> None:
    raw = _embedded_triangle(image_uri=_data_uri("image/png", b"not a png at all"))
    with pytest.raises(GltfError, match="image bytes or MIME"):
        inspect_glb(raw, require_mesh_texture=False, allow_data_uris=True)


def test_generic_mode_refuses_a_data_uri_shorter_than_its_byte_length() -> None:
    short = _data_uri("application/octet-stream", b"\0" * 8)
    with pytest.raises(GltfError, match="shorter than its byteLength"):
        inspect_glb(_embedded_triangle(buffer_uri=short), require_mesh_texture=False,
                    allow_data_uris=True)


def test_native_model_bounds_transform_gltf_y_up_without_guessing_semantic_front() -> None:
    vertices = (
        (-1.0, -2.0, -3.0), (1.0, -2.0, -3.0), (1.0, 2.0, -3.0),
        (-1.0, -2.0, 3.0), (1.0, 2.0, 3.0), (-1.0, 2.0, 3.0),
    )
    binary = b"".join(struct.pack("<3f", *vertex) for vertex in vertices)
    raw = _glb({
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
        "buffers": [{"byteLength": len(binary)}],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(binary)}],
        "accessors": [{
            "bufferView": 0,
            "componentType": 5126,
            "count": len(vertices),
            "type": "VEC3",
            "min": [-1.0, -2.0, -3.0],
            "max": [1.0, 2.0, 3.0],
        }],
    }, binary)

    measured = measure_native_bounds(inspect_glb(raw, require_mesh_texture=False))

    assert measured is not None
    assert measured["bounds_min_m"] == (-1.0, -3.0, -2.0)
    assert measured["bounds_max_m"] == (1.0, 3.0, 2.0)
    assert measured["dimensions_m"] == (2.0, 6.0, 4.0)
    assert measured["up_axis"] == "+Z", "glTF +Y up must map to Shotwright Location +Z up"
    assert measured["front_axis"] is None, "geometry bounds do not establish a model's semantic front"
