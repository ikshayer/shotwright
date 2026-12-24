"""Guidance round B for the MCP server, written from the spec (items 1-5), not the code.

Item 1: sound is almost never procedural. Item 2: props are generated or downloaded, not
scripted. Item 3: no internal codes in AI-facing text. Item 4: shorter field references that
keep every field the tools point to. Item 5: a worked clock-overlay PostProfile for
``consumer-2002`` that the real route accepts.
"""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from orchestrator.api import mcp
from orchestrator.domain.entities import Project
from tests.api.conftest import TOKEN_HEADER, TOKEN
from tests.api.test_mcp_adapter import AppTransport, _rpc

RESOURCES_DIR = Path(mcp.__file__).resolve().parent / "mcp_resources"


def _resource_text(slug: str) -> str:
    resource = next(r for r in mcp.REFERENCE_RESOURCES if r.slug == slug)
    return (RESOURCES_DIR / resource.file).read_text(encoding="utf-8")


def _all_resource_texts() -> dict[str, str]:
    return {r.slug: _resource_text(r.slug) for r in mcp.REFERENCE_RESOURCES}


def _tools(client: TestClient) -> dict[str, dict[str, Any]]:
    server = mcp.McpServer(AppTransport(client))
    response = server.handle(_rpc("tools/list"))
    assert response is not None and "result" in response, response
    return {tool["name"]: tool for tool in response["result"]["tools"]}


def _tool(tools: dict[str, dict[str, Any]], suffix: str) -> dict[str, Any]:
    matches = [tool for name, tool in tools.items() if name.endswith(suffix)]
    assert matches, f"no tool ending in {suffix!r}: {sorted(tools)}"
    return matches[0]


# --- item 1 -------------------------------------------------------------------------------

def test_sound_design_states_the_no_procedural_rule_near_the_top() -> None:
    text = _resource_text("sound-design")
    head = text[:2500].lower()
    assert "procedural" in head, "the no-procedural rule is not near the top"
    assert "generate_stable_audio" in head
    assert "freesound" in head or "recorded" in head
    assert re.search(r"never|do not|don't|last resort|only as", head), (
        "the rule must be stated as a rule, not a mention"
    )
    assert "recorded" in text.lower() and "freesound" in text.lower()


def test_generate_episode_sound_description_says_it_is_fake_and_limits_it(
    client: TestClient,
) -> None:
    description = _tool(_tools(client), "generate_episode_sound")["description"].lower()
    assert "synthetic" in description or "fake" in description
    assert "generate_stable_audio" in description
    assert "faint" in description and ("bed" in description or "floor" in description)


def test_the_job_waiting_tool_the_guidance_names_exists(client: TestClient) -> None:
    assert _tool(_tools(client), "wait_for_job")


def test_horror_direction_points_sound_sources_at_the_rule() -> None:
    text = _resource_text("horror-direction").lower()
    assert "sound-design" in text and "procedural" in text


# --- item 2 -------------------------------------------------------------------------------

# generate_surface_maps is an optional extra material Asset, so only the mesh path is ordered.
PROP_CHAIN = ("generate_prop_reference", "generate_prop_mesh", "register_prop")


def test_scene_realism_describes_the_prop_path_in_order() -> None:
    text = _resource_text("scene-realism")
    positions = [text.find(name) for name in PROP_CHAIN]
    assert all(position >= 0 for position in positions), dict(zip(PROP_CHAIN, positions))
    assert positions == sorted(positions), "prop path steps are out of order"
    assert "generate_surface_maps" in text
    lowered = text.lower()
    assert "search" in lowered and "acquire" in lowered, "download route is missing"
    assert re.search(r"report_jobs|wait_for_job", text), "no pointer for waiting on jobs"
    assert re.search(r"structure", lowered) and re.search(r"(not|never)\b[^.]{0,20}\bprops", lowered)


def test_location_scripts_say_structure_not_props_and_point_to_the_prop_path() -> None:
    text = _resource_text("location-scripts")
    lowered = text.lower()
    assert "structure" in lowered
    # S1 softened "never build props" to: sourced/generated models read better than hand-built
    # prop geometry (scripted architectural connectors and trim remain allowed).
    assert re.search(
        r"(not|never)\b[^.]{0,40}\bprops?|hand-built (prop|geometry)|better than hand-built",
        lowered,
    ), "location-scripts must steer props away from hand-built script geometry"
    assert "scene-realism" in text or "generate_prop_mesh" in text


# --- item 3 -------------------------------------------------------------------------------

INTERNAL_CODES = [
    re.compile(r"\bFR-\d+"),
    re.compile(r"\bAT-\d+"),
    re.compile(r"\bE-\d{3}\b"),
    re.compile(r"PRD\s*§"),
    re.compile(r"\bdocs/"),
    re.compile(r"\bspikes?[/ -]\d+", re.IGNORECASE),
]


@pytest.mark.parametrize("slug", [r.slug for r in mcp.REFERENCE_RESOURCES])
def test_resources_contain_no_internal_codes(slug: str) -> None:
    text = _resource_text(slug)
    for pattern in INTERNAL_CODES:
        found = pattern.findall(text)
        assert not found, f"{slug} still contains {pattern.pattern}: {found[:3]}"


def test_tool_descriptions_and_server_instructions_contain_no_internal_codes(
    client: TestClient,
) -> None:
    tools = _tools(client)
    server = mcp.McpServer(AppTransport(client))
    init = server.handle(_rpc("initialize", params={
        "protocolVersion": "2025-06-18", "capabilities": {},
        "clientInfo": {"name": "t", "version": "1"},
    }))
    assert init is not None
    texts = {name: tool.get("description", "") for name, tool in tools.items()}
    texts["<instructions>"] = init["result"].get("instructions", "")
    for name, text in texts.items():
        for pattern in INTERNAL_CODES:
            assert not pattern.search(text), f"{name}: {pattern.pattern}"


# --- item 4 -------------------------------------------------------------------------------

def test_field_references_are_short_and_have_no_schema_dump() -> None:
    limits = {"camera-profile-fields": 15_000, "script-fields": 12_000, "shot-fields": 12_000}
    for slug, limit in limits.items():
        text = _resource_text(slug)
        assert len(text) < limit, f"{slug} is {len(text)} chars, limit {limit}"
        assert '"$defs"' not in text and '"properties": {' not in text, slug


def test_field_references_keep_the_fields_tools_refer_the_ai_to() -> None:
    texts = _all_resource_texts()
    assert "camera_motion" in texts["shot-fields"]
    for field in ("camera_position", "camera_target"):
        assert field in texts["camera-profile-fields"], f"{field} missing"
    assert "font_relative" in texts["camera-profile-fields"]
    assert any("build_script" in text for text in texts.values()), "build_script unexplained"
    # Every Shot/Camera field a tool description sends the AI to a reference for is present.
    assert "overlay_model" in texts["camera-profile-fields"]
    assert "anomaly" in texts["shot-fields"]


# --- item 5 -------------------------------------------------------------------------------

def _worked_example() -> dict[str, Any]:
    text = _resource_text("camera-profile-fields")
    section = text[text.index("consumer-2002"):]
    blocks = re.findall(r"```json\n(.*?)\n```", section, re.DOTALL)
    candidates = [json.loads(block) for block in blocks]
    for candidate in candidates:
        profile = candidate.get("post_profile") if isinstance(candidate, dict) else None
        if isinstance(profile, dict) and profile.get("overlay"):
            return candidate
    pytest.fail("no worked PostProfile clock-overlay example found in camera-profile-fields")


def test_worked_clock_overlay_example_is_accepted_by_create_post_profile(
    app: FastAPI, client: TestClient,
) -> None:
    headers = {TOKEN_HEADER: TOKEN}
    created = client.post(
        "/projects", headers=headers,
        json=Project(project_id="dated", title="Dated", output_profile="consumer-2002")
        .model_dump(mode="json"),
    )
    assert created.status_code == 200, created.text
    # The seeded post profile (not the camera profile) carries the ffmpeg pin to copy.
    seeded_files = [p for p in app.state.settings.project_root.rglob("consumer-2002.json")
                    if "post_profiles" in p.parts]
    assert seeded_files, "no seeded consumer-2002 post profile"
    ffmpeg_pin = json.loads(seeded_files[0].read_text("utf-8"))["pinned_binaries"]["ffmpeg"]

    body = copy.deepcopy(_worked_example())
    pins = body["post_profile"].setdefault("pinned_binaries", {})
    pins["ffmpeg"] = ffmpeg_pin  # the example tells the AI to copy this value
    name = body["post_profile"]["name"]
    response = client.post(f"/projects/dated/post-profiles/{name}", headers=headers, json=body)
    assert response.status_code == 200, (
        f"the documented example is rejected: {response.status_code} {response.text}"
    )
    again = client.post(f"/projects/dated/post-profiles/{name}", headers=headers, json=body)
    assert again.status_code == 409, "profiles are never overwritten"
