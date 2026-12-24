"""S12 section 2, written from the brief only: a script copy keeps the target's textures.

The real app and project store run; no Blender, GPU, servers or generation.
"""

from __future__ import annotations

from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from orchestrator.domain.entities import Location
from orchestrator.platform.containment import ProjectRoot
from orchestrator.store.json_store import ProjectStore

from .conftest import TOKEN, TOKEN_HEADER
from .test_s11b_spec_independent import _texture

_AUTH = {TOKEN_HEADER: TOKEN}
_SOURCE_SCRIPT = "import bpy\n# shared room with a STATE switch\nSTATE = 'wet'\n"
_TARGET_SCRIPT = "import bpy\n# the target's old script\n"


@pytest.fixture
def store(app: FastAPI, client: TestClient) -> ProjectStore:
    response = client.post("/projects", headers=_AUTH, json={"project_id": "p1", "title": "S12"})
    assert response.status_code == 200, response.text
    project = ProjectStore(ProjectRoot(app.state.settings.project_root / "p1"))
    for asset_id in ("brick", "stone", "towel", "rug"):
        _texture(project, asset_id)
    return project


def _ok(response) -> dict[str, Any]:
    assert response.status_code == 200, response.text
    data = response.json()
    return data.get("body", data)


def _override(asset_id: str) -> dict[str, Any]:
    return {"maps": {"base_color": asset_id}}


def _create(client: TestClient, location_id: str, extra: dict[str, Any] | None = None, **fields: Any):
    return client.post(
        f"/projects/p1/locations/{location_id}", headers=_AUTH,
        json={"location": {"location_id": location_id, **fields}, **(extra or {})},
    )


def _copy_onto_target(client: TestClient, **body: Any) -> dict[str, Any]:
    return _ok(client.post(
        "/projects/p1/locations/target/revise", headers=_AUTH,
        json={"expected_version": 1, "script_source_location_id": "src", **body},
    ))


def _pair(
    client: TestClient, *, source_assets: list[str], target_assets: list[str],
    source_overrides: dict[str, Any] | None = None,
    target_overrides: dict[str, Any] | None = None,
) -> None:
    _ok(_create(client, "src", build_script=_SOURCE_SCRIPT, structure_asset_ids=source_assets,
                material_overrides=source_overrides or {}))
    _ok(_create(client, "target", build_script=_TARGET_SCRIPT, structure_asset_ids=target_assets,
                material_overrides=target_overrides or {}))


def _head(store: ProjectStore, location_id: str) -> Location:
    return store.load(Location, location_id)


def test_assets_only_the_target_had_follow_the_sources_list(client, store) -> None:
    _pair(client, source_assets=["brick", "stone"], target_assets=["towel", "stone", "rug"])

    reply = _copy_onto_target(client)

    head = _head(store, "target")
    assert head.build_script == _SOURCE_SCRIPT
    ids = head.structure_asset_ids
    assert ids[:2] == ["brick", "stone"]
    assert sorted(ids[2:]) == ["rug", "towel"]
    assert len(ids) == len(set(ids))
    assert sorted(reply["script_source"]["kept_structure_asset_ids"]) == ["rug", "towel"]
    assert reply["script_source"]["location_id"] == "src"
    assert reply["script_source"]["version"] == 1
    assert "dropped_material_overrides" not in reply["script_source"]


def test_a_source_with_no_assets_leaves_the_targets_textures(client, store) -> None:
    _pair(client, source_assets=[], target_assets=["towel"])

    reply = _copy_onto_target(client)

    assert _head(store, "target").structure_asset_ids == ["towel"]
    assert reply["script_source"]["kept_structure_asset_ids"] == ["towel"]


@pytest.mark.parametrize("target_assets", [[], ["brick"], ["stone", "brick"]],
                         ids=["none", "subset", "same-set"])
def test_nothing_to_keep_leaves_both_report_keys_out(client, store, target_assets) -> None:
    _pair(client, source_assets=["brick", "stone"], target_assets=target_assets)

    reply = _copy_onto_target(client)

    assert _head(store, "target").structure_asset_ids == ["brick", "stone"]
    assert reply["script_source"] == {"location_id": "src", "version": 1}


@pytest.mark.parametrize("field", ["changes", "location"])
@pytest.mark.parametrize("explicit", [["rug"], [], ["stone", "brick"]],
                         ids=["other", "empty", "reordered"])
def test_an_explicit_asset_list_wins_completely(client, store, field, explicit) -> None:
    _pair(client, source_assets=["brick", "stone"], target_assets=["towel"])

    reply = _copy_onto_target(client, **{field: {"structure_asset_ids": explicit}})

    assert _head(store, "target").structure_asset_ids == explicit
    assert "kept_structure_asset_ids" not in reply["script_source"]


def test_a_dropped_material_override_is_named(client, store) -> None:
    _pair(
        client, source_assets=["brick"], target_assets=["brick", "towel"],
        source_overrides={"Plaster": _override("brick")},
        target_overrides={"TowelCloth": _override("towel")},
    )

    reply = _copy_onto_target(client)

    assert reply["script_source"]["dropped_material_overrides"] == ["TowelCloth"]
    assert reply["script_source"]["kept_structure_asset_ids"] == ["towel"]
    head = _head(store, "target")
    assert set(head.material_overrides) == {"Plaster"}
    assert head.structure_asset_ids == ["brick", "towel"]


def test_overrides_the_source_also_names_are_not_reported_as_dropped(client, store) -> None:
    overrides = {"Plaster": _override("brick")}
    _pair(client, source_assets=["brick"], target_assets=["brick"],
          source_overrides=overrides, target_overrides=overrides)

    reply = _copy_onto_target(client)

    assert "dropped_material_overrides" not in reply["script_source"]


def test_the_source_is_never_changed(client, store) -> None:
    _pair(
        client, source_assets=["brick"], target_assets=["towel"],
        source_overrides={"Plaster": _override("brick")},
        target_overrides={"TowelCloth": _override("towel")},
    )
    before = _head(store, "src")

    _copy_onto_target(client)

    assert _head(store, "src") == before


def test_create_location_from_a_script_source_is_unchanged(client, store) -> None:
    _ok(_create(client, "src", build_script=_SOURCE_SCRIPT, structure_asset_ids=["brick"],
                material_overrides={"Plaster": _override("brick")}))

    reply = _ok(_create(client, "copy", {"script_source_location_id": "src"}))

    assert reply["script_source"] == {"location_id": "src", "version": 1}
    assert _head(store, "copy").structure_asset_ids == ["brick"]
    assert set(_head(store, "copy").material_overrides) == {"Plaster"}
