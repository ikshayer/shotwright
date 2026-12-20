"""S5 texture conversion through the callable MCP surface and reopened project."""

from __future__ import annotations

import hashlib
import io
import json

import pytest
from PIL import Image

from orchestrator.api import mcp
from orchestrator.domain.entities import Asset, GenerationRun
from orchestrator.service.assets import register_asset_record
from orchestrator.service.dependencies import create_location
from orchestrator.store.json_store import ProjectStore, RecordNotFound
from tests.api.conftest import TOKEN, TOKEN_HEADER
from tests.api.test_mcp_adapter import AppTransport, _rpc
from tests.api.test_props_api import props_api  # noqa: F401 -- shared fixture
from tests.location_support import make_location


def _reference(root, store, *, provider="comfyui-z-image", asset_type="reference", run=True):
    # Every pixel has a different colour. Orientation and edges both matter for labels.
    image = Image.new("RGB", (8, 4))
    image.putdata([(x * 25, y * 65, 100) for y in range(4) for x in range(8)])
    out = io.BytesIO()
    image.save(out, format="PNG")
    path = "props/references/ref-page/run-page/reference.png"
    root.write_bytes(path, out.getvalue())
    with store.command():
        source = register_asset_record(
            store, file_path=path, asset_id="ref-page", asset_type=asset_type,
            generated=True, provider=provider, license="fixture-source-license",
            model_or_voice_license="fixture-model-license", reuse_scope="internal",
            attribution="Fixture Studio", attribution_surface_required=True,
            source_url="https://example.invalid/fixture",
        )
        if run:
            store.save(GenerationRun(
                run_id="run-page", tool="comfyui", tool_version="fixture", invocation="{}",
                output_paths=[path], output_hashes={path: source.checksum}, status="completed",
            ), expected_version=0)
    return source, image


def _call(client, **values):
    name = "create_texture_from_reference"
    server = mcp.McpServer(AppTransport(client))
    tools = server.handle(_rpc("tools/list"))["result"]["tools"]
    assert "pipeline_" + name in {item["name"] for item in tools}
    manifest = client.get("/tool-manifest", headers={TOKEN_HEADER: TOKEN}).json()
    route = next(item["http"] for item in manifest["tools"] if item["name"] == name)
    assert route["body"] == "json"
    values = {"project_id": "p1", "reference_asset_id": "ref-page", "physical_size_m": [0.21, 0.15],
              "expected_version": 0, **values}
    arguments = {param: values.pop(param) for param in route["path_params"]}
    response = server.handle(_rpc("tools/call", params={
        "name": "pipeline_" + name, "arguments": {**arguments, "payload": values},
    }))
    return json.loads(response["result"]["content"][0]["text"])


def _field_values(tree):
    for item in tree.values():
        if isinstance(item, dict):
            yield from _field_values(item)
        else:
            yield item


@pytest.mark.parametrize("crop", [None, [0.25, 0, 0.75, 0.5]])
def test_texture_from_reviewed_reference_reopens_with_pixels_rights_and_lineage(props_api, crop):
    client, _, _, root, store, runner = props_api
    source, image = _reference(root, store)
    review = client.get("/projects/p1/props/references/ref-page", headers={TOKEN_HEADER: TOKEN})
    assert review.status_code == 200
    options = {"asset_id": "texture-page", "crop_rect": crop} if crop else {}
    response = _call(client, tiling_intent="seamless", **options)
    assert 200 <= response["http_status"] < 300, response
    asset_id = response["body"]["asset_id"]
    if crop:
        assert asset_id == "texture-page"
    assert asset_id and asset_id != source.asset_id

    reopened = ProjectStore(root)
    texture = reopened.load(Asset, asset_id)
    assert texture.type == "texture"
    assert texture.file_path.startswith("assets/textures/")
    for field in ("source_url", "provider", "license", "model_or_voice_license", "attribution",
                  "attribution_surface_required", "reuse_scope", "generated"):
        assert getattr(texture, field) == getattr(source, field)
    assert reopened.load(Asset, source.asset_id) == source
    assert hashlib.sha256(root.read_bytes(source.file_path)).hexdigest() == source.checksum
    data = root.read_bytes(texture.file_path)
    assert hashlib.sha256(data).hexdigest() == texture.checksum
    expected = image.crop((2, 0, 6, 2)) if crop else image
    with Image.open(io.BytesIO(data)) as actual:
        assert actual.size == expected.size
        assert actual.convert("RGB").tobytes() == expected.tobytes()
    values = list(_field_values(texture.model_dump(mode="json")))
    for value in ("ref-page", "run-page", source.checksum, [0.21, 0.15], "seamless"):
        assert value in values
    if crop:
        assert crop in values

    location = make_location("study", structure_asset_ids=[asset_id],
                             material_overrides={"Page": {"maps": {"base_color": asset_id}}})
    assert create_location(reopened, location).structure_asset_ids == [asset_id]
    assert runner.submissions == []
    duplicate = _call(client, asset_id=asset_id)
    assert duplicate["http_status"] == 409
    assert reopened.load(Asset, asset_id) == texture


@pytest.mark.parametrize("failure", [
    "missing", "external-provider", "wrong-type", "missing-run", "tampered",
    "negative-size", "crop-reversed", "crop-outside", "version",
])
def test_unverified_source_or_invalid_texture_inputs_leave_no_asset(props_api, failure):
    client, _, _, root, store, _ = props_api
    if failure != "missing":
        source, _ = _reference(
            root, store, provider="different" if failure == "external-provider" else "comfyui-z-image",
            asset_type="texture" if failure == "wrong-type" else "reference", run=failure != "missing-run",
        )
        if failure == "tampered":
            root.write_bytes(source.file_path, root.read_bytes(source.file_path) + b"changed")
    changes = {
        "negative-size": {"physical_size_m": [0.1, -1]},
        "crop-reversed": {"crop_rect": [0.8, 0, 0.2, 1]},
        "crop-outside": {"crop_rect": [0, 0, 1.1, 1]},
        "version": {"expected_version": 1},
    }.get(failure, {})
    result = _call(client, asset_id="bad-texture", **changes)
    assert 400 <= result["http_status"] < 500, result
    with pytest.raises(RecordNotFound):
        store.load(Asset, "bad-texture")
    assert not list(root.resolve("assets/textures/bad-texture").glob("*"))
