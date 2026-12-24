"""S5 patch 2: create_texture_from_reference over MCP (crop size, intent, provenance, refusals)."""

from __future__ import annotations

import io
import json

import pytest
from PIL import Image

from orchestrator.domain.entities import Asset
from orchestrator.service.dependencies import create_location
from orchestrator.store.json_store import ProjectStore, RecordNotFound
from tests.api.test_mcp_adapter import _rpc
from tests.api.test_props_api import props_api  # noqa: F401 -- shared fixture
from tests.api.test_s5_texture_spec_independent import _call, _field_values, _reference
from tests.location_support import make_location


def _walk(tree):
    return list(_field_values(tree))


def test_crop_sets_output_size_and_metadata_records_size_and_tiling(props_api):
    client, _, _, root, store, _ = props_api
    source, _ = _reference(root, store)  # 8 x 4 pixels
    response = _call(
        client, asset_id="tex-crop", crop_rect=[0.0, 0.25, 0.5, 1.0],
        physical_size_m=[1.2, 0.6], tiling_intent="repeat",
    )
    assert 200 <= response["http_status"] < 300, response
    texture = ProjectStore(root).load(Asset, "tex-crop")
    with Image.open(io.BytesIO(root.read_bytes(texture.file_path))) as image:
        assert image.size == (4, 3)
    values = _walk(texture.model_dump(mode="json"))
    assert [1.2, 0.6] in values and "repeat" in values
    assert texture.type == "texture"


def test_uncropped_texture_keeps_reference_size_and_defaults_tiling(props_api):
    client, _, _, root, store, _ = props_api
    _reference(root, store)
    response = _call(client, asset_id="tex-full")
    assert 200 <= response["http_status"] < 300, response
    texture = ProjectStore(root).load(Asset, "tex-full")
    with Image.open(io.BytesIO(root.read_bytes(texture.file_path))) as image:
        assert image.size == (8, 4)
    assert "tiling" in json.dumps(texture.model_dump(mode="json")).lower()


def test_licence_and_provenance_carry_over_and_texture_is_location_structure_asset(props_api):
    client, _, _, root, store, _ = props_api
    source, _ = _reference(root, store)
    response = _call(client, asset_id="tex-lic")
    assert 200 <= response["http_status"] < 300, response
    reopened = ProjectStore(root)
    texture = reopened.load(Asset, "tex-lic")
    assert texture.license == "fixture-source-license"
    assert texture.model_or_voice_license == "fixture-model-license"
    assert texture.attribution == "Fixture Studio"
    assert texture.generated is True
    assert texture.provider == source.provider
    assert texture.source_url == source.source_url
    values = _walk(texture.model_dump(mode="json"))
    assert "ref-page" in values and "run-page" in values
    loc = create_location(reopened, make_location("rug-room", structure_asset_ids=["tex-lic"]))
    assert loc.structure_asset_ids == ["tex-lic"]


@pytest.mark.parametrize("change", [
    {"reference_asset_id": "nope"},
    {"crop_rect": [0.5, 0.0, 0.5, 1.0]},      # zero width
    {"crop_rect": [0.0, 0.5, 1.0, 0.5]},      # zero height
    {"crop_rect": [-0.1, 0.0, 1.0, 1.0]},     # below range
    {"crop_rect": [0.0, 0.0, 1.0, 1.5]},      # above range
    {"physical_size_m": [0, 1.0]},
    {"physical_size_m": [1.0, 0]},
    {"physical_size_m": [-1.0, 1.0]},
    {"physical_size_m": [1.0]},
    {"tiling_intent": "bogus"},
])
def test_bad_inputs_are_refused_and_register_nothing(props_api, change):
    client, _, _, root, store, _ = props_api
    _reference(root, store)
    result = _call(client, asset_id="tex-bad", **change)
    assert 400 <= result["http_status"] < 500, result
    with pytest.raises(RecordNotFound):
        store.load(Asset, "tex-bad")


def test_non_reference_asset_is_refused(props_api):
    client, _, _, root, store, _ = props_api
    _reference(root, store, asset_type="texture")
    result = _call(client, asset_id="tex-bad")
    assert 400 <= result["http_status"] < 500, result
    with pytest.raises(RecordNotFound):
        store.load(Asset, "tex-bad")


def test_tool_is_listed_with_a_summary_that_explains_inputs(props_api):
    client, *_ = props_api
    from orchestrator.api import mcp
    from tests.api.test_mcp_adapter import AppTransport

    tools = mcp.McpServer(AppTransport(client)).handle(_rpc("tools/list"))["result"]["tools"]
    tool = next(t for t in tools if t["name"] == "pipeline_create_texture_from_reference")
    text = json.dumps(tool).lower()
    for needle in ("physical_size_m", "crop_rect", "metre"):
        assert needle in text
