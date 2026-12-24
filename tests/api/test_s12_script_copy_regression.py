"""Regression tests for S12 script-copy texture retention and docs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from orchestrator.api.routes import OPERATIONS
from orchestrator.domain.entities import Location
from orchestrator.platform.containment import ProjectRoot
from orchestrator.store.json_store import ProjectStore
from tests.api.conftest import TOKEN, TOKEN_HEADER
from tests.api.test_s11b_spec_independent import _texture
from tests.api.test_s12_script_copy_spec_independent import (
    _SOURCE_SCRIPT,
    _TARGET_SCRIPT,
    _override,
)
from tests.service.test_surface_maps import _model_asset

_AUTH = {TOKEN_HEADER: TOKEN}


@pytest.fixture
def store(app: FastAPI, client: TestClient) -> ProjectStore:
    response = client.post("/projects", headers=_AUTH, json={"project_id": "p1", "title": "S12 reg"})
    assert response.status_code == 200, response.text
    project = ProjectStore(ProjectRoot(app.state.settings.project_root / "p1"))
    for asset_id in ("brick", "stone", "towel", "rug"):
        _texture(project, asset_id)
    _model_asset(project._root, project)
    return project


def _ok(response) -> dict[str, Any]:
    assert response.status_code == 200, response.text
    data = response.json()
    return data.get("body", data)


def _seed_pair(client: TestClient) -> None:
    _ok(client.post(
        "/projects/p1/locations/src",
        headers=_AUTH,
        json={"location": {
            "location_id": "src",
            "build_script": _SOURCE_SCRIPT,
            "structure_asset_ids": ["brick", "stone"],
            "material_overrides": {"Plaster": _override("brick")},
        }},
    ))
    _ok(client.post(
        "/projects/p1/locations/target",
        headers=_AUTH,
        json={"location": {
            "location_id": "target",
            "build_script": _TARGET_SCRIPT,
            "structure_asset_ids": ["stone", "towel", "rug"],
            "material_overrides": {"TowelCloth": _override("towel")},
        }},
    ))


def test_revise_with_script_patch_keeps_target_assets_and_reports_dropped_override(
    client: TestClient, store: ProjectStore,
) -> None:
    _seed_pair(client)
    reply = _ok(client.post(
        "/projects/p1/locations/target/revise",
        headers=_AUTH,
        json={
            "expected_version": 1,
            "script_source_location_id": "src",
            "script_patch": [{"old_text": "STATE = 'wet'", "new_text": "STATE = 'dry'"}],
        },
    ))

    head = store.load(Location, "target")
    assert "STATE = 'dry'" in head.build_script
    assert head.structure_asset_ids == ["brick", "stone", "towel", "rug"]
    assert reply["script_source"]["kept_structure_asset_ids"] == ["towel", "rug"]
    assert reply["script_source"]["dropped_material_overrides"] == ["TowelCloth"]


def test_revise_with_placement_ops_keeps_target_assets_and_reports_dropped_override(
    client: TestClient, store: ProjectStore,
) -> None:
    _seed_pair(client)
    reply = _ok(client.post(
        "/projects/p1/locations/target/revise",
        headers=_AUTH,
        json={
            "expected_version": 1,
            "script_source_location_id": "src",
            "placement_additions": [{
                "asset_id": "prop-enamel-pot",
                "position": [0.0, 0.0, 0.0],
                "dimensions": [0.4, 0.3, 0.25],
            }],
        },
    ))

    head = store.load(Location, "target")
    assert len(head.placements) == 1
    assert head.structure_asset_ids == ["brick", "stone", "towel", "rug"]
    assert reply["script_source"]["kept_structure_asset_ids"] == ["towel", "rug"]
    assert reply["script_source"]["dropped_material_overrides"] == ["TowelCloth"]


def test_revise_with_location_body_without_assets_keeps_target_assets(
    client: TestClient, store: ProjectStore,
) -> None:
    _seed_pair(client)
    reply = _ok(client.post(
        "/projects/p1/locations/target/revise",
        headers=_AUTH,
        json={
            "expected_version": 1,
            "script_source_location_id": "src",
            "location": {"camera_rigs": ["cam-a"]},
        },
    ))

    head = store.load(Location, "target")
    assert head.camera_rigs == ["cam-a"]
    assert head.structure_asset_ids == ["brick", "stone", "towel", "rug"]
    assert reply["script_source"]["kept_structure_asset_ids"] == ["towel", "rug"]
    assert reply["script_source"]["dropped_material_overrides"] == ["TowelCloth"]


def test_explicit_material_overrides_not_reported_as_dropped(
    client: TestClient, store: ProjectStore,
) -> None:
    _seed_pair(client)
    reply = _ok(client.post(
        "/projects/p1/locations/target/revise",
        headers=_AUTH,
        json={
            "expected_version": 1,
            "script_source_location_id": "src",
            "changes": {"material_overrides": {"TowelCloth": _override("towel")}},
        },
    ))

    assert "dropped_material_overrides" not in reply["script_source"]
    assert set(store.load(Location, "target").material_overrides) == {"TowelCloth"}


def test_docs_and_tool_description_name_kept_and_dropped_script_source_fields() -> None:
    revise_summary = next(op for op in OPERATIONS if op.name == "revise_location").summary
    root = Path(__file__).resolve().parents[2]
    mcp_contract = (root / "orchestrator" / "api" / "MCP_CONTRACT.md").read_text(encoding="utf-8")
    location_ref = (
        root / "orchestrator" / "api" / "mcp_resources" / "location_scripts.md"
    ).read_text(encoding="utf-8")

    for text in (revise_summary, mcp_contract, location_ref):
        assert "kept_structure_asset_ids" in text
        assert "dropped_material_overrides" in text
