"""S4 spec-independent tests for the get_surface_map_preview MCP tool."""

from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from orchestrator.api import mcp
from orchestrator.api.app import create_app
from orchestrator.api.routes import OPERATIONS
from orchestrator.domain.entities import Asset, Project
from orchestrator.platform.containment import ProjectRoot
from orchestrator.platform.settings import Settings
from orchestrator.store.json_store import ProjectStore
from tests.api.conftest import LOOPBACK_BASE, TOKEN, TOKEN_HEADER
from tests.api.test_mcp_adapter import AppTransport, _rpc, _tool_result
from tests.service.test_surface_maps import _material_asset


@pytest.fixture
def api(tmp_path: Path):
    project_root = tmp_path / "projects"
    path = project_root / "p1"
    path.mkdir(parents=True)
    app = create_app(settings=Settings.model_validate({"project_root": project_root}), token=TOKEN)
    root = ProjectRoot(path)
    store = ProjectStore(root)
    store.save(Project(project_id="p1", title="S4 preview", output_profile="dvr-2005"), expected_version=0)
    client = TestClient(app, base_url=LOOPBACK_BASE, raise_server_exceptions=False)
    client.__enter__()
    try:
        yield client, root, store
    finally:
        client.__exit__(None, None, None)


def _call(client: TestClient, material_id: str) -> dict[str, Any]:
    server = mcp.McpServer(AppTransport(client))
    response = server.handle(_rpc(
        "tools/call",
        params={"name": "pipeline_get_surface_map_preview",
                "arguments": {"project_id": "p1", "material_asset_id": material_id}},
    ))
    assert response is not None
    return _tool_result(response)


def _manifest_maps(root: ProjectRoot, material_id: str) -> dict[str, dict[str, str]]:
    return json.loads(root.read_text(f"assets/materials/{material_id}/material.json"))["maps"]


def test_registered_material_returns_an_image(api) -> None:
    client, root, store = api
    _material_asset(root, store, "mat-oak")
    result = _call(client, "mat-oak")
    assert result["isError"] is False
    images = [item for item in result["content"] if item["type"] == "image"]
    assert len(images) == 1
    assert images[0]["mimeType"] == "image/png"
    assert base64.b64decode(images[0]["data"])[:8] == b"\x89PNG\r\n\x1a\n"
    text = result["content"][0]["text"]
    assert "data_base64" not in text


@pytest.mark.parametrize("material_id", ["no-such-material", "../etc/passwd", "bad id", "mat/../x", "..\\x"])
def test_unknown_or_unsafe_ids_are_refused(api, material_id: str) -> None:
    client, root, store = api
    _material_asset(root, store, "mat-oak")
    result = _call(client, material_id)
    assert result["isError"] is True
    assert "data" not in json.dumps([c for c in result["content"] if c["type"] == "image"])


def test_non_material_asset_is_refused(api) -> None:
    client, root, store = api
    store.save(Asset(asset_id="a-reference", type="reference", generated=False, license="CC0"), expected_version=0)
    assert _call(client, "a-reference")["isError"] is True


def test_asset_typed_texture_is_refused(api) -> None:
    client, root, store = api
    _material_asset(root, store, "mat-wrongtype", asset_type="texture")
    assert _call(client, "mat-wrongtype")["isError"] is True


@pytest.mark.parametrize("role", ["diffuse", "normal", "roughness", "specular"])
def test_missing_map_is_refused(api, role: str) -> None:
    client, root, store = api
    _material_asset(root, store, "mat-oak")
    root.resolve(_manifest_maps(root, "mat-oak")[role]["path"]).unlink()
    assert _call(client, "mat-oak")["isError"] is True


@pytest.mark.parametrize("role", ["diffuse", "normal"])
def test_corrupt_map_is_refused(api, role: str) -> None:
    client, root, store = api
    _material_asset(root, store, "mat-oak")
    root.write_bytes(_manifest_maps(root, "mat-oak")[role]["path"], b"not a png at all")
    assert _call(client, "mat-oak")["isError"] is True


def test_map_with_wrong_hash_is_refused(api) -> None:
    client, root, store = api
    _material_asset(root, store, "mat-oak", corrupt_role="diffuse")
    assert _call(client, "mat-oak")["isError"] is True


def test_manifest_path_trick_is_refused(api) -> None:
    client, root, store = api
    _material_asset(root, store, "mat-oak")
    secret = b"secret outside the run directory"
    root.write_bytes("incoming/secret.png", secret)
    manifest_rel = "assets/materials/mat-oak/material.json"
    manifest = json.loads(root.read_text(manifest_rel))
    manifest["maps"]["diffuse"] = {
        "path": "props/surface-maps/mat-oak/../../../incoming/secret.png",
        "sha256": hashlib.sha256(secret).hexdigest(),
    }
    data = (json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode()
    root.write_bytes(manifest_rel, data)
    asset = store.load(Asset, "mat-oak")
    store.save(asset.model_copy(update={"checksum": hashlib.sha256(data).hexdigest()}),
               expected_version=store.load_with_version(Asset, "mat-oak")[1])
    result = _call(client, "mat-oak")
    assert result["isError"] is True
    assert secret.decode() not in json.dumps(result)


def test_tool_is_listed_with_image_metadata_and_stage_gating(api) -> None:
    client, _root, _store = api
    operations = {operation.name: operation for operation in OPERATIONS}
    preview = operations["get_surface_map_preview"]
    assert preview.method == "GET" and preview.returns_images is True
    assert "matfuse" in operations["generate_surface_maps"].requires_stages
    manifest = client.get("/tool-manifest", headers={TOKEN_HEADER: TOKEN}).json()
    listed = {tool["name"]: tool for tool in manifest["tools"]}
    hidden = manifest.get("hidden_tools", {})
    assert "get_surface_map_preview" in listed or "get_surface_map_preview" in hidden
    if "get_surface_map_preview" in listed:
        assert listed["get_surface_map_preview"]["returns_images"] is True
    server = mcp.McpServer(AppTransport(client))
    tools = server.handle(_rpc("tools/list"))["result"]["tools"]
    assert ("pipeline_get_surface_map_preview" in {t["name"] for t in tools}) == (
        "get_surface_map_preview" in listed
    )
