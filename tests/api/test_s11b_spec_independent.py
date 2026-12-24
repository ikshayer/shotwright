"""S11b items 1, 2, 3 and 6, written from the brief only.

The real app and project store run; no Blender, GPU, servers or generation.
"""

from __future__ import annotations

import hashlib
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from orchestrator.api.routes import OPERATIONS
from orchestrator.domain.entities import Asset, Location
from orchestrator.platform.containment import ProjectRoot
from orchestrator.store.json_store import ProjectStore
from tests.service.test_surface_maps import _model_asset

from .conftest import TOKEN, TOKEN_HEADER

_AUTH = {TOKEN_HEADER: TOKEN}
_SCRIPT = "import bpy\n# room\nLAMP_WATTS = 60\n"
_OTHER_SCRIPT = "import bpy\n# other room\nLAMP_WATTS = 15\n"


@pytest.fixture
def store(app: FastAPI, client: TestClient) -> ProjectStore:
    for project_id in ("p1", "p2"):
        response = client.post(
            "/projects", headers=_AUTH, json={"project_id": project_id, "title": "S11b"},
        )
        assert response.status_code == 200, response.text
    return ProjectStore(ProjectRoot(app.state.settings.project_root / "p1"))


def _ok(response) -> dict[str, Any]:
    assert response.status_code == 200, response.text
    data = response.json()
    return data.get("body", data)


def _create(client: TestClient, location_id: str, body: dict[str, Any] | None = None, *,
            project: str = "p1", **fields: Any):
    return client.post(
        f"/projects/{project}/locations/{location_id}", headers=_AUTH,
        json={"location": {"location_id": location_id, **fields}, **(body or {})},
    )


def _revise(client: TestClient, location_id: str, **body: Any):
    return client.post(f"/projects/p1/locations/{location_id}/revise", headers=_AUTH, json=body)


def _head(store: ProjectStore, location_id: str) -> Location:
    return store.load(Location, location_id)


def _texture(store: ProjectStore, asset_id: str) -> None:
    content = b"\x89PNG\r\n\x1a\n" + asset_id.encode()
    relative = f"assets/textures/{asset_id}.png"
    store._root.make_dir("assets/textures")
    store._root.write_bytes(relative, content)
    store.save(Asset(
        asset_id=asset_id, type="texture", generated=False, license="CC0",
        file_path=relative, checksum=hashlib.sha256(content).hexdigest(),
    ), expected_version=0)


def _source(client: TestClient, store: ProjectStore) -> None:
    """Location 'src' v1 with a structure asset and a material override."""
    _texture(store, "brick")
    _ok(_create(
        client, "src", build_script=_SCRIPT, structure_asset_ids=["brick"],
        material_overrides={"Plaster": {"maps": {"base_color": "brick"}}},
    ))


def _placement(x: float, **extra: Any) -> dict[str, Any]:
    return {"asset_id": "prop-enamel-pot", "position": [x, 0.0, 0.0],
            "dimensions": [0.4, 0.3, 0.25], **extra}


# -- 1. script reuse -----------------------------------------------------------------------


def test_create_copies_script_assets_and_overrides_from_the_current_version(client, store) -> None:
    _source(client, store)
    reply = _ok(_create(client, "copy", {"script_source_location_id": "src"}))

    assert reply["script_source"] == {"location_id": "src", "version": 1}
    copy, source = _head(store, "copy"), _head(store, "src")
    assert copy.build_script == _SCRIPT
    assert copy.structure_asset_ids == ["brick"]
    assert copy.material_overrides == source.material_overrides
    assert copy.placements == []


def test_create_from_an_explicit_older_version_and_later_edits_change_nothing(client, store) -> None:
    _source(client, store)
    _ok(_revise(client, "src", expected_version=1,
                changes={"build_script": _OTHER_SCRIPT, "structure_asset_ids": [],
                         "material_overrides": {}}))

    old = _ok(_create(client, "old", {"script_source_location_id": "src",
                                      "script_source_version": 1}))
    new = _ok(_create(client, "new", {"script_source_location_id": "src"}))

    assert old["script_source"] == {"location_id": "src", "version": 1}
    assert new["script_source"] == {"location_id": "src", "version": 2}
    assert _head(store, "old").build_script == _SCRIPT
    assert _head(store, "old").structure_asset_ids == ["brick"]
    assert _head(store, "new").build_script == _OTHER_SCRIPT
    assert _head(store, "new").structure_asset_ids == []

    _ok(_revise(client, "src", expected_version=2,
                changes={"build_script": "import bpy\n# third\n"}))
    assert _head(store, "new").build_script == _OTHER_SCRIPT


def test_revise_copies_the_script_then_applies_the_patch(client, store) -> None:
    _source(client, store)
    _ok(_create(client, "target", build_script=_OTHER_SCRIPT))

    reply = _ok(_revise(
        client, "target", expected_version=1, script_source_location_id="src",
        script_patch=[{"old_text": "LAMP_WATTS = 60", "new_text": "LAMP_WATTS = 25"}],
    ))

    assert reply["script_source"] == {"location_id": "src", "version": 1}
    head = _head(store, "target")
    assert head.build_script == _SCRIPT.replace("60", "25")
    assert head.structure_asset_ids == ["brick"]
    assert set(head.material_overrides) == {"Plaster"}
    assert _head(store, "src").build_script == _SCRIPT
    assert {"build_script", "structure_asset_ids", "material_overrides"} <= set(
        reply["location"]["changed_fields"])


def test_create_applies_script_patch_to_the_copied_script(client, store) -> None:
    _source(client, store)
    response = _create(client, "dressed", {
        "script_source_location_id": "src",
        "script_patch": [{"old_text": "LAMP_WATTS = 60", "new_text": "LAMP_WATTS = 5"}],
    })
    _ok(response)
    assert _head(store, "dressed").build_script == _SCRIPT.replace("60", "5")


def test_fields_in_a_location_object_are_applied_and_win_over_the_copied_ones(client, store) -> None:
    _source(client, store)
    _texture(store, "tile")
    _ok(_create(client, "target", build_script=_OTHER_SCRIPT))

    _ok(_revise(client, "target", expected_version=1, script_source_location_id="src",
                location={"structure_asset_ids": ["tile"], "material_overrides": {},
                          "camera_rigs": ["door"]}))

    head = _head(store, "target")
    assert head.build_script == _SCRIPT
    assert head.structure_asset_ids == ["tile"]
    assert head.material_overrides == {}
    assert head.camera_rigs == ["door"]


@pytest.mark.parametrize(("source", "version", "named"), [
    ("nowhere", None, "nowhere"),
    ("src", 7, "7"),
    ("foreign", None, "foreign"),
], ids=["unknown-id", "unknown-version", "other-project"])
def test_an_unknown_source_is_named_and_changes_nothing(client, store, source, version, named) -> None:
    _source(client, store)
    _ok(_create(client, "foreign", project="p2", build_script=_SCRIPT))
    _ok(_create(client, "target", build_script=_OTHER_SCRIPT))
    extra = {"script_source_location_id": source}
    if version is not None:
        extra["script_source_version"] = version

    created = _create(client, "copy", dict(extra))
    revised = _revise(client, "target", expected_version=1, **extra)

    for response in (created, revised):
        assert 400 <= response.status_code < 500, response.text
        assert named in response.text and source in response.text, response.text
    assert client.get("/projects/p1/locations/copy", headers=_AUTH).status_code == 404
    assert _head(store, "target").version == 1
    assert _head(store, "target").build_script == _OTHER_SCRIPT


def test_a_bound_asset_that_cannot_come_along_is_never_silently_dropped(client, store) -> None:
    _source(client, store)
    store._root.resolve("assets/textures/brick.png").unlink()

    response = _create(client, "copy", {"script_source_location_id": "src"})

    assert "brick" in response.text, response.text
    if response.status_code == 200:
        assert _head(store, "copy").structure_asset_ids == ["brick"]


# -- 2. short revise reply -----------------------------------------------------------------


def _room(client: TestClient, store: ProjectStore, count: int = 5) -> None:
    _model_asset(store._root, store)
    _ok(_create(client, "room", build_script=_SCRIPT,
                placements=[_placement(float(i)) for i in range(count)]))


def _full(client: TestClient) -> dict[str, Any]:
    body = _ok(client.get("/projects/p1/locations/room", headers=_AUTH))
    return body.get("location", body)


def _xs(client: TestClient) -> list[float]:
    return [p["position"][0] for p in _full(client)["placements"]]


def _assert_changed(client: TestClient, reply: dict[str, Any], indexes: set[int]) -> None:
    location = reply["location"]
    full = _full(client)["placements"]
    assert "placements" not in location and "build_script" not in location
    assert location["placement_count"] == len(full)
    rows = location["changed_placements"]
    assert sorted(row["index"] for row in rows) == sorted(indexes), rows
    for row in rows:
        assert row["placement"] == full[row["index"]], row


def test_indexes_are_new_list_positions_when_one_call_removes_edits_and_adds(client, store) -> None:
    _room(client, store)
    reply = _ok(_revise(
        client, "room", expected_version=1,
        placement_removals=[0, 2],
        placement_edits=[{"index": 3, "set": {"position": [33.0, 0.0, 0.0]}}],
        placement_additions=[_placement(50.0), _placement(51.0)],
    ))

    assert _xs(client) == [1.0, 33.0, 4.0, 50.0, 51.0]
    _assert_changed(client, reply, {1, 3, 4})
    assert "invalidated" in reply
    location = reply["location"]
    assert location["location_id"] == "room" and location["version"] == 2
    assert set(location["changed_fields"]) == {"placements"}


def test_an_added_twin_of_an_existing_placement_is_still_reported(client, store) -> None:
    _room(client, store, 3)
    reply = _ok(_revise(
        client, "room", expected_version=1,
        placement_removals=[0], placement_additions=[_placement(1.0)],
    ))
    assert _xs(client) == [1.0, 2.0, 1.0]
    _assert_changed(client, reply, {2})


def test_editing_one_of_two_identical_placements_reports_that_one(client, store) -> None:
    _room(client, store, 2)
    _ok(_revise(client, "room", expected_version=1, placement_additions=[_placement(1.0)]))
    reply = _ok(_revise(
        client, "room", expected_version=2,
        placement_edits=[{"index": 2, "set": {"position": [9.0, 0.0, 0.0]}}],
    ))
    assert _xs(client) == [0.0, 1.0, 9.0]
    _assert_changed(client, reply, {2})


def test_removal_or_script_patch_alone_reports_no_placements(client, store) -> None:
    _room(client, store)
    removed = _ok(_revise(client, "room", expected_version=1, placement_removals=[1]))
    _assert_changed(client, removed, set())
    patched = _ok(_revise(
        client, "room", expected_version=removed["location"]["expected_version"],
        script_patch=[{"old_text": "LAMP_WATTS = 60", "new_text": "LAMP_WATTS = 61"}],
    ))
    _assert_changed(client, patched, set())
    assert set(patched["location"]["changed_fields"]) == {"build_script"}
    assert patched["location"]["placement_count"] == 4


def test_the_fingerprint_follows_the_script_and_the_token_can_be_used(client, store) -> None:
    _room(client, store, 1)
    first = _ok(_revise(client, "room", expected_version=1,
                        changes={"camera_rigs": ["a"]}))["location"]
    second = _ok(_revise(client, "room", expected_version=first["expected_version"],
                         changes={"build_script": _OTHER_SCRIPT}))["location"]
    third = _ok(_revise(client, "room", expected_version=second["expected_version"],
                        changes={"build_script": _SCRIPT}))["location"]

    assert first["build_script_fingerprint"]
    assert first["build_script_fingerprint"] != second["build_script_fingerprint"]
    assert first["build_script_fingerprint"] == third["build_script_fingerprint"]
    assert third["version"] == 4


# -- 3. payload is optional when nothing is required ---------------------------------------


def _split_by_required_fields() -> tuple[list, list]:
    optional, required = [], []
    for operation in OPERATIONS:
        if operation.method == "GET" or operation.request_model is None or operation.upload:
            continue
        schema = operation.request_model.model_json_schema()
        (required if schema.get("required") else optional).append(operation)
    return optional, required


def _url(path: str) -> str:
    for part in ("project_id", "episode_id", "shot_id", "job_id", "run_id", "asset_id",
                 "location_id", "camera_id", "script_id", "reference_id", "profile_id"):
        path = path.replace("{" + part + "}", "p1" if part == "project_id" else "x")
    while "{" in path:
        start, end = path.index("{"), path.index("}")
        path = path[:start] + "x" + path[end + 1:]
    return path


def test_the_manifest_marks_payload_required_only_when_a_field_is(client) -> None:
    tools = {t["name"]: t for t in client.get("/tool-manifest", headers=_AUTH).json()["tools"]}
    optional, required = _split_by_required_fields()
    assert "cancel_job" in {o.name for o in optional}
    wrong = []
    for operations, expected in ((optional, False), (required, True)):
        for operation in operations:
            tool = tools.get(operation.name)
            if tool is None:
                continue
            schema = tool.get("input_schema") or tool.get("inputSchema")
            assert "payload" in schema["properties"], operation.name
            if ("payload" in schema.get("required", [])) is not expected:
                wrong.append((operation.name, expected))
    assert not wrong, wrong


def test_a_missing_body_is_the_same_as_an_empty_one_or_is_refused(client, store) -> None:
    optional, required = _split_by_required_fields()
    differing, accepted = [], []
    for operation in optional:
        url = _url(operation.path)
        bare = client.request(operation.method, url, headers=_AUTH)
        empty = client.request(operation.method, url, headers=_AUTH, json={})
        if bare.status_code != empty.status_code:
            differing.append((operation.name, bare.status_code, empty.status_code, bare.text[:200]))
    for operation in required:
        bare = client.request(operation.method, _url(operation.path), headers=_AUTH)
        if bare.status_code not in (400, 422):
            accepted.append((operation.name, bare.status_code))
    assert not differing, differing
    assert not accepted, accepted


# -- 6. all-null shading overrides ---------------------------------------------------------


@pytest.mark.parametrize("value", [
    {"metallic": None, "roughness": None}, {"metallic": None}, {"roughness": None},
], ids=["both-null", "metallic-null", "roughness-null"])
def test_all_null_shading_overrides_mean_none(client, store, value) -> None:
    _model_asset(store._root, store)
    _ok(_create(client, "room", build_script=_SCRIPT,
                placements=[_placement(0.0, shading_overrides=value)]))
    assert _head(store, "room").placements[0].shading_overrides is None


def test_all_null_in_an_edit_clears_overrides_and_partial_null_keeps_the_value(client, store) -> None:
    _model_asset(store._root, store)
    _ok(_create(client, "room", build_script=_SCRIPT, placements=[
        _placement(0.0, shading_overrides={"metallic": None, "roughness": 0.4}),
    ]))
    kept = _head(store, "room").placements[0].shading_overrides
    assert kept is not None and kept.roughness == 0.4 and kept.metallic is None

    _ok(_revise(client, "room", expected_version=1, placement_edits=[
        {"index": 0, "set": {"shading_overrides": {"metallic": None, "roughness": None}}},
    ]))
    assert _head(store, "room").placements[0].shading_overrides is None
