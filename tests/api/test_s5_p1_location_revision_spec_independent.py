"""Independent spec tests for S5 patch 1, location read and per-placement edits (item 2).

Written from the patch spec only: get_location returns the current version compactly,
revise_location supports per-placement edits (swap, add, remove) that create a new version
and stale dependent shots, full-list replacement still works, bad indices are refused, and
the tool text says what merges and what replaces.
"""

from __future__ import annotations

from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from orchestrator.api.app import create_app
from orchestrator.api.routes import OPERATIONS
from orchestrator.domain.base import ShotStatus
from orchestrator.domain.entities import Location, Shot
from orchestrator.platform.settings import Settings
from orchestrator.platform.setup import STAGE_REGISTRY

from .conftest import TOKEN, TOKEN_HEADER
from .test_mcp_agent_feedback_round1_spec_independent import _new_store
from .test_mcp_agent_feedback_round2_spec_independent import (
    _approve_shot_in_hall,
    _create_hall,
    _save_model_asset,
)

_AUTH = {TOKEN_HEADER: TOKEN}
_SCRIPT_MARK = "S5_UNIQUE_SCRIPT_MARKER"
_SCRIPT = "import bpy\n# " + _SCRIPT_MARK + "\n" + "# pad\n" * 400


def _all_ready(_settings: Settings) -> dict[str, Any]:
    return {
        "stages": [
            {"stage": spec.stage_id, "status": "ready", "reason": "test"}
            for spec in STAGE_REGISTRY
        ]
    }


@pytest.fixture
def app(settings: Settings) -> FastAPI:
    return create_app(settings=settings, token=TOKEN, setup_status_provider=_all_ready)


def _revise(client: TestClient, version: int, **body: Any) -> Any:
    return client.post(
        "/projects/p1/locations/hall/revise", headers=_AUTH,
        json={"expected_version": version, **body},
    )


def _placement(asset_id: str, x: float) -> dict[str, Any]:
    return {
        "asset_id": asset_id, "position": [x, 0, 0], "dimensions": [0.5, 0.5, 0.5],
        "weathering": {"dust": 0.3},
    }


def test_get_location_after_revisions_returns_current_placements_compactly(
    client: TestClient, settings: Settings,
) -> None:
    store = _new_store(settings)
    _save_model_asset(store, "a")
    _save_model_asset(store, "b")
    assert _create_hall(
        client, placements=[_placement("a", 0), _placement("a", 1)], script=_SCRIPT,
    ).status_code == 200
    assert _revise(client, 1, placement_edits=[
        {"index": 1, "set": {"asset_id": "b"}},
    ]).status_code == 200
    assert _revise(client, 2, placement_removals=[0]).status_code == 200
    assert _revise(client, 3, placement_additions=[
        {"asset_id": "a", "position": [9, 9, 0], "dimensions": [1, 1, 1]},
    ]).status_code == 200

    got = client.get("/projects/p1/locations/hall", headers=_AUTH)

    assert got.status_code == 200, got.text
    body = got.json()
    assert body["version"] == 4
    assert [p["asset_id"] for p in body["placements"]] == ["b", "a"]
    assert body["placements"][1]["position"] == [9, 9, 0]
    assert _SCRIPT_MARK not in got.text
    assert len(got.content) < len(_SCRIPT)
    with_script = client.get(
        "/projects/p1/locations/hall", params={"include_script": "true"}, headers=_AUTH,
    )
    assert _SCRIPT_MARK in with_script.text


def test_swapping_an_asset_keeps_transform_and_weathering_and_takes_new_nominal_dimensions(
    client: TestClient, settings: Settings,
) -> None:
    store = _new_store(settings)
    _save_model_asset(store, "old")
    _save_model_asset(store, "new", nominal_dimensions=(2.0, 2.0, 2.0))
    original = {
        "asset_id": "old", "position": [1.5, 2.5, 0.25], "rotation_degrees": [0, 0, 45],
        "dimensions": [0.4, 0.6, 0.8], "weathering": {"dust": 0.4},
    }
    assert _create_hall(client, placements=[original, _placement("old", 5)]).status_code == 200

    response = _revise(client, 1, placement_edits=[{"index": 0, "set": {"asset_id": "new"}}])

    assert response.status_code == 200, response.text
    current = store.load(Location, "hall")
    assert (current.version, current.supersedes) == (2, 1)
    swapped, untouched = current.placements
    assert swapped.asset_id == "new"
    assert swapped.position == (1.5, 2.5, 0.25)
    assert swapped.rotation_degrees == (0, 0, 45)
    assert swapped.dimensions == (2.0, 2.0, 2.0)  # the new asset's registered nominal dimensions
    assert swapped.weathering is not None and swapped.weathering.dust == 0.4
    assert untouched.asset_id == "old" and untouched.position == (5, 0, 0)


def test_placement_edit_marks_dependent_shots_stale_and_creates_a_new_version(
    client: TestClient, settings: Settings,
) -> None:
    store = _new_store(settings)
    _save_model_asset(store, "a")
    _save_model_asset(store, "b")
    assert _create_hall(client, placements=[_placement("a", 0)]).status_code == 200
    _approve_shot_in_hall(store)

    response = _revise(client, 1, placement_edits=[{"index": 0, "set": {"asset_id": "b"}}])

    assert response.status_code == 200, response.text
    assert store.load(Shot, "hall-shot", episode_id="hall-episode").status is ShotStatus.STALE
    assert store.load(Location, "hall").version == 2


def test_removing_the_only_placement_and_adding_back_works(
    client: TestClient, settings: Settings,
) -> None:
    store = _new_store(settings)
    _save_model_asset(store, "a")
    assert _create_hall(client, placements=[_placement("a", 0)]).status_code == 200

    assert _revise(client, 1, placement_removals=[0]).status_code == 200
    assert store.load(Location, "hall").placements == []
    added = _revise(client, 2, placement_additions=[
        {"asset_id": "a", "position": [3, 0, 0], "dimensions": [1, 1, 1]},
    ])
    assert added.status_code == 200, added.text
    assert len(store.load(Location, "hall").placements) == 1


def test_full_list_replacement_through_changes_still_works(
    client: TestClient, settings: Settings,
) -> None:
    store = _new_store(settings)
    _save_model_asset(store, "a")
    _save_model_asset(store, "b")
    assert _create_hall(
        client, placements=[_placement("a", 0), _placement("a", 1)],
    ).status_code == 200

    response = _revise(client, 1, changes={"placements": [_placement("b", 7)]})

    assert response.status_code == 200, response.text
    placements = store.load(Location, "hall").placements
    assert [p.asset_id for p in placements] == ["b"]


@pytest.mark.parametrize("index", [2, 99, -1])
def test_out_of_range_edit_index_is_refused_clearly_without_a_new_version(
    client: TestClient, settings: Settings, index: int,
) -> None:
    store = _new_store(settings)
    _save_model_asset(store, "a")
    assert _create_hall(
        client, placements=[_placement("a", 0), _placement("a", 1)],
    ).status_code == 200

    response = _revise(client, 1, placement_edits=[
        {"index": index, "set": {"position": [1, 1, 1]}},
    ])

    assert 400 <= response.status_code < 500, response.text
    if index >= 0:
        assert "existing placement" in response.text and "0 through 1" in response.text
    assert store.load(Location, "hall").version == 1


def test_revise_location_text_states_merge_versus_replace_and_the_read_tool() -> None:
    summary = next(op.summary for op in OPERATIONS if op.name == "revise_location")
    lowered = summary.lower()
    assert "merge" in lowered
    assert "replace" in lowered
    assert "placement_edits" in summary
    assert "get_location" in summary
    assert "dimensions" in lowered


def test_get_location_is_a_registered_read_only_tool() -> None:
    operation = next(op for op in OPERATIONS if op.name == "get_location")
    assert operation.method == "GET"
    assert "include_script" in operation.summary
