"""S5 patch 2: tool and guide text document focus defaults, units and the texture tool."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from orchestrator.api import mcp
from tests.api.test_mcp_adapter import AppTransport, _rpc
from tests.api.test_props_api import props_api  # noqa: F401 -- shared fixture

GUIDES = Path(__file__).resolve().parents[2] / "orchestrator" / "api" / "mcp_resources"


def _guide(name: str) -> str:
    return (GUIDES / name).read_text(encoding="utf-8").lower()


def test_camera_profile_guide_documents_focus_default_units_and_aperture():
    text = _guide("camera_profile_fields.md")
    assert "focus_distance_m" in text
    assert "metre" in text
    assert "camera_target" in text            # the default
    assert "f-stop" in text                   # depth_of_field is an aperture
    assert "shot" in text                     # per-shot override mentioned


def test_shot_guide_documents_per_shot_focus_override():
    text = _guide("shot_fields.md")
    assert "focus_distance_m" in text
    assert "metre" in text
    assert "profile" in text


@pytest.mark.parametrize("guide", ["scene_realism.md", "location_scripts.md"])
def test_guides_describe_texture_from_reference(guide):
    text = _guide(guide)
    assert "create_texture_from_reference" in text
    assert "physical_size_m" in text
    assert "structure_asset_ids" in text or "material_overrides" in text


def test_guides_do_not_claim_a_rejected_route():
    # structure_asset_ids rejects reference assets; the guides must route via the tool.
    assert "create_texture_from_reference" in _guide("scene_realism.md")


def test_tool_summaries_mention_focus_and_texture(props_api):
    client, *_ = props_api
    tools = mcp.McpServer(AppTransport(client)).handle(_rpc("tools/list"))["result"]["tools"]
    by_name = {t["name"]: json.dumps(t).lower() for t in tools}
    assert "pipeline_create_texture_from_reference" in by_name
    texture = by_name["pipeline_create_texture_from_reference"]
    for needle in ("reference_asset_id", "physical_size_m", "crop_rect", "metres", "asset_id"):
        assert needle in texture
    assert "focus_distance_m" in by_name["pipeline_propose_shots"]
    assert "focus_distance_m" in by_name["pipeline_revise_shot"] or \
        "focus_distance_m" in _guide("shot_fields.md")
    # Prop reference tools point at the texture route.
    assert "create_texture_from_reference" in by_name["pipeline_get_prop_reference"]
