"""S1 item 3: acquire_asset tells the AI what it got (maps, paths, native model size).

Written from the S1 brief only. Provider HTTP is faked; no network, Blender or GPU.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import struct
import time

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from orchestrator.adapters.assets import gltf
from orchestrator.api import OPERATIONS
from orchestrator.domain.entities import Asset
from orchestrator.store.json_store import RecordNotFound

from .conftest import TOKEN, TOKEN_HEADER
from .test_asset_sourcing import FakePolyHavenModelHTTP, _fake_http, _op, _seed_project


def _acquire_url(app: FastAPI) -> str:
    return _op(app, "acquire_asset").path.replace("{project_id}", "p1")


def _post(client: TestClient, app: FastAPI, body: dict):
    return client.post(_acquire_url(app), headers={TOKEN_HEADER: TOKEN}, json=body)


def _glb(document: dict, binary: bytes) -> bytes:
    json_chunk = json.dumps(document, separators=(",", ":")).encode("utf-8")
    json_chunk += b" " * ((-len(json_chunk)) % 4)
    bin_chunk = binary + b"\0" * ((-len(binary)) % 4)
    total = 12 + 8 + len(json_chunk) + 8 + len(bin_chunk)
    return b"".join((
        struct.pack("<4sII", b"glTF", 2, total),
        struct.pack("<I4s", len(json_chunk), b"JSON"), json_chunk,
        struct.pack("<I4s", len(bin_chunk), b"BIN\0"), bin_chunk,
    ))


def _box_glb(*, count: int | None = None, with_minmax: bool = True) -> bytes:
    # Native glTF space is +Y up: 2 m wide (x), 1 m tall (y), 0.5 m deep (z).
    vertices = ((-1.0, 0.0, -0.25), (1.0, 0.0, -0.25), (1.0, 1.0, 0.25))
    binary = b"".join(struct.pack("<3f", *v) for v in vertices)
    accessor = {
        "bufferView": 0, "componentType": 5126,
        "count": len(vertices) if count is None else count, "type": "VEC3",
    }
    if with_minmax:
        accessor.update({"min": [-1.0, 0.0, -0.25], "max": [1.0, 1.0, 0.25]})
    return _glb({
        "asset": {"version": "2.0"},
        "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
        "buffers": [{"byteLength": len(binary)}],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(binary)}],
        "accessors": [accessor],
    }, binary)


# --- invalid map name -------------------------------------------------------------------


def test_invalid_map_name_error_lists_every_valid_name_and_registers_nothing(
    app: FastAPI, client: TestClient, monkeypatch,
) -> None:
    store = _seed_project(app.state.settings.project_root)
    _fake_http(monkeypatch)

    response = _post(client, app, {
        "provider": "polyhaven", "source_asset_id": "chair-safe", "asset_id": "tex-bad",
        "asset_type": "texture", "resolution": "1k", "map": "Sparkle", "format": "png",
        "expected_version": 0,
    })

    assert 400 <= response.status_code < 500, response.text
    message = response.text
    for valid in ("Diffuse", "nor_gl", "Roughness"):
        assert valid in message, f"error did not list valid map {valid!r}: {message}"
    with pytest.raises(RecordNotFound):
        store.load(Asset, "tex-bad")


def test_valid_map_name_is_accepted(app: FastAPI, client: TestClient, monkeypatch) -> None:
    _seed_project(app.state.settings.project_root)
    _fake_http(monkeypatch)
    response = _post(client, app, {
        "provider": "polyhaven", "source_asset_id": "chair-safe", "asset_id": "tex-ok",
        "asset_type": "texture", "resolution": "1k", "map": "nor_gl", "format": "png",
        "expected_version": 0,
    })
    assert response.status_code == 200, response.text


# --- texture file path ------------------------------------------------------------------


def test_texture_asset_path_is_not_under_models(app: FastAPI, client: TestClient, monkeypatch) -> None:
    store = _seed_project(app.state.settings.project_root)
    _fake_http(monkeypatch)

    response = _post(client, app, {
        "provider": "polyhaven", "source_asset_id": "chair-safe", "asset_id": "tex-path",
        "asset_type": "texture", "resolution": "1k", "map": "Diffuse", "format": "png",
        "expected_version": 0,
    })

    assert response.status_code == 200, response.text
    body = Asset.model_validate(response.json())
    assert body.file_path
    assert not body.file_path.startswith("assets/models"), body.file_path
    assert "texture" in body.file_path.casefold()
    stored = store.load(Asset, "tex-path")
    assert stored.file_path == body.file_path
    assert store._root.resolve(stored.file_path).is_file()


# --- native GLB bounds ------------------------------------------------------------------


def test_model_acquisition_reports_native_dimensions_and_up_axis(
    app: FastAPI, client: TestClient, monkeypatch,
) -> None:
    _seed_project(app.state.settings.project_root)
    for module_name in ("orchestrator.adapters.assets.http", "orchestrator.service.sourcing"):
        monkeypatch.setattr(importlib.import_module(module_name), "AssetHTTP", FakePolyHavenModelHTTP)

    response = _post(client, app, {
        "provider": "polyhaven", "source_asset_id": "model-with-bounds",
        "asset_id": "mdl", "asset_type": "model", "resolution": "1k", "expected_version": 0,
    })

    assert response.status_code == 200, response.text
    geometry = response.json()["model_geometry"]
    assert geometry is not None
    # The fixture is 1.0 x 1.5 x 2.0 m regardless of how axes are labelled.
    assert sorted(geometry["dimensions_m"]) == [1.0, 1.5, 2.0]
    assert geometry["up_axis"]


def test_gltf_bounds_of_a_tiny_valid_glb_are_read_without_a_scan() -> None:
    raw = _box_glb()
    measured = gltf.measure_native_bounds(
        gltf.inspect_glb(raw, require_mesh_texture=False, allow_data_uris=True),
    )
    assert measured is not None
    assert sorted(measured["dimensions_m"]) == [0.5, 1.0, 2.0]
    assert measured["up_axis"]
    assert "front_axis" in measured


# --- malformed / truncated GLB ----------------------------------------------------------


@pytest.mark.parametrize("mutate", [
    lambda raw: raw[:10],                       # truncated header
    lambda raw: raw[: len(raw) // 2],           # truncated body
    lambda raw: b"NOPE" + raw[4:],              # bad magic
    lambda raw: raw[:8] + struct.pack("<I", 2**31) + raw[12:],   # declared length lies
    lambda raw: raw[:12] + struct.pack("<I", 2**31 - 1) + raw[16:],  # JSON chunk length lies
    lambda raw: b"",
], ids=["short-header", "truncated", "bad-magic", "lying-total", "lying-chunk", "empty"])
def test_malformed_glb_is_rejected_with_a_clean_error(mutate) -> None:
    raw = mutate(_box_glb())
    started = time.monotonic()
    with pytest.raises(gltf.GltfError):
        gltf.inspect_glb(raw, max_bytes=1_000_000, require_mesh_texture=False, allow_data_uris=True)
    assert time.monotonic() - started < 5


def test_accessor_claiming_a_huge_count_does_not_allocate_or_crash() -> None:
    raw = _box_glb(count=2**31 - 1, with_minmax=False)
    started = time.monotonic()
    try:
        info = gltf.inspect_glb(
            raw, max_bytes=1_000_000, require_mesh_texture=False, allow_data_uris=True,
        )
        measured = gltf.measure_native_bounds(info)
    except gltf.GltfError:
        return  # clean rejection is acceptable
    # Otherwise the bounds must be unavailable rather than invented from missing bytes.
    assert measured is None
    assert time.monotonic() - started < 5


class _BrokenModelHTTP(FakePolyHavenModelHTTP):
    """Same Poly Haven model fixture, but the glTF document is truncated mid-JSON."""

    def __init__(self, settings):
        super().__init__(settings)
        broken = self.gltf[: len(self.gltf) // 2]
        url = "https://dl.polyhaven.org/files/model.gltf"
        self.binary[url] = broken
        entry = self.files["gltf"]["1k"]["gltf"]
        entry["size"] = len(broken)
        entry["md5"] = hashlib.md5(broken).hexdigest()


def test_acquiring_a_malformed_model_fails_cleanly_and_registers_nothing(
    app: FastAPI, client: TestClient, monkeypatch,
) -> None:
    store = _seed_project(app.state.settings.project_root)
    for module_name in ("orchestrator.adapters.assets.http", "orchestrator.service.sourcing"):
        monkeypatch.setattr(importlib.import_module(module_name), "AssetHTTP", _BrokenModelHTTP)

    response = _post(client, app, {
        "provider": "polyhaven", "source_asset_id": "model-with-bounds",
        "asset_id": "broken", "asset_type": "model", "resolution": "1k", "expected_version": 0,
    })

    assert response.status_code != 200, response.text
    assert response.headers["content-type"].startswith("application/json"), response.text
    with pytest.raises(RecordNotFound):
        store.load(Asset, "broken")


# --- documentation ----------------------------------------------------------------------


def test_acquire_asset_description_documents_map_names_and_formats() -> None:
    text = next(op for op in OPERATIONS if op.name == "acquire_asset").summary
    for cue in ("Diffuse", "nor_gl", "Rough", "hdri", "hdr"):
        assert cue in text, f"acquire_asset text omitted {cue!r}"
