"""S1 item 6: revise_location accepts a patch of exact-text replacements.

Written from the S1 brief only; no Blender, servers or GPU.
"""

from __future__ import annotations

import hashlib
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from orchestrator.domain.entities import Location
from orchestrator.platform.containment import ProjectRoot
from orchestrator.store.json_store import ProjectStore

from .conftest import TOKEN, TOKEN_HEADER, operations

_AUTH = {TOKEN_HEADER: TOKEN}
_SCRIPT = (
    "import bpy\n"
    "# wall\n"
    "bpy.ops.mesh.primitive_cube_add(size=2)\n"
    "WALL_COLOUR = 'plaster'\n"
    "LAMP_WATTS = 60\n"
    "# floor\n"
    "FLOOR_COLOUR = 'oak'\n"
    "FILLER = '" + "z" * 2500 + "'\n"
)


@pytest.fixture
def store(app: FastAPI, client: TestClient) -> ProjectStore:
    create = next(op for op in operations(app) if op.name == "create_project")
    response = client.request(
        create.method, create.path, headers=_AUTH,
        json={"project_id": "p1", "title": "Patches"},
    )
    assert response.status_code == 200, response.text
    root = ProjectRoot(app.state.settings.project_root)
    loc = client.post(
        "/projects/p1/locations/hall", headers=_AUTH,
        json={"location": {"location_id": "hall", "build_script": _SCRIPT}},
    )
    assert loc.status_code == 200, loc.text
    return ProjectStore(ProjectRoot(root.resolve("p1")))


def _revise(client: TestClient, body: dict[str, Any]):
    return client.post("/projects/p1/locations/hall/revise", headers=_AUTH, json=body)


def _patch(*pairs: tuple[str, str]) -> list[dict[str, str]]:
    return [{"old_text": old, "new_text": new} for old, new in pairs]


def _unchanged(store: ProjectStore) -> None:
    head = store.load(Location, "hall")
    assert head.build_script == _SCRIPT
    assert head.version == 1


def test_patch_applies_several_exact_replacements_in_one_revision(
    client: TestClient, store: ProjectStore,
) -> None:
    response = _revise(client, {
        "expected_version": 1,
        "script_patch": _patch(
            ("WALL_COLOUR = 'plaster'", "WALL_COLOUR = 'peeling paint'"),
            ("LAMP_WATTS = 60", "LAMP_WATTS = 40"),
        ),
    })

    assert response.status_code == 200, response.text
    head = store.load(Location, "hall")
    assert head.build_script == (
        _SCRIPT.replace("'plaster'", "'peeling paint'").replace("= 60", "= 40")
    )
    assert head.version == 2


def test_patch_response_has_a_short_fingerprint_and_no_script(
    client: TestClient, store: ProjectStore,
) -> None:
    response = _revise(client, {
        "expected_version": 1,
        "script_patch": _patch(("FLOOR_COLOUR = 'oak'", "FLOOR_COLOUR = 'lino'")),
    })

    assert response.status_code == 200, response.text
    text = response.text
    assert "z" * 100 not in text
    assert "bpy.ops.mesh" not in text
    assert "build_script" not in response.json()
    new_script = store.load(Location, "hall").build_script
    digest = hashlib.sha256(new_script.encode("utf-8")).hexdigest()
    assert digest not in text, "the response should carry a short fingerprint, not the full hash"
    assert digest[:8] in text or digest[:12] in text or digest[:16] in text
    assert len(text) < 2000


@pytest.mark.parametrize("patch", [
    _patch(("this text is not in the script", "x")),
    _patch(("_COLOUR", "_TINT")),   # occurs twice: ambiguous
    _patch(("WALL_COLOUR = 'plaster'", "WALL_COLOUR = 'tile'"),
           ("LAMP_WATTS = 60", "LAMP_WATTS = 40"),
           ("missing marker", "x")),   # one bad edit refuses the whole patch
    # ambiguous only once the earlier edit has run: edits apply sequentially
    _patch(("LAMP_WATTS = 60", "FLOOR_COLOUR = 'oak'"), ("FLOOR_COLOUR = 'oak'", "FLOOR_COLOUR = 'lino'")),
    _patch(("LAMP_WATTS = 60", "A"), ("LAMP_WATTS = 60", "B")),   # same text twice
], ids=["missing", "ambiguous", "one-bad-of-many", "ambiguous-after-earlier-edit", "duplicate"])
def test_a_bad_patch_is_refused_and_the_script_is_unchanged(
    client: TestClient, store: ProjectStore, patch: list[dict[str, str]],
) -> None:
    response = _revise(client, {"expected_version": 1, "script_patch": patch})

    assert 400 <= response.status_code < 500, response.text
    _unchanged(store)


def test_later_edit_sees_the_result_of_an_earlier_edit(
    client: TestClient, store: ProjectStore,
) -> None:
    response = _revise(client, {
        "expected_version": 1,
        "script_patch": _patch(
            ("WALL_COLOUR = 'plaster'", "WALL_COLOUR = 'tile'"),
            ("'tile'", "'slate'"),
        ),
    })

    assert response.status_code == 200, response.text
    head = store.load(Location, "hall")
    assert "WALL_COLOUR = 'slate'" in head.build_script
    assert "'tile'" not in head.build_script
    assert head.version == 2


def test_patch_still_honours_expected_version(client: TestClient, store: ProjectStore) -> None:
    first = _revise(client, {
        "expected_version": 1,
        "script_patch": _patch(("LAMP_WATTS = 60", "LAMP_WATTS = 50")),
    })
    assert first.status_code == 200, first.text

    stale = _revise(client, {
        "expected_version": 1,
        "script_patch": _patch(("LAMP_WATTS = 50", "LAMP_WATTS = 30")),
    })

    assert stale.status_code in {409, 412, 422}, stale.text
    head = store.load(Location, "hall")
    assert head.version == 2
    assert "LAMP_WATTS = 50" in head.build_script


def test_full_script_replacement_remains_available(client: TestClient, store: ProjectStore) -> None:
    response = _revise(client, {
        "expected_version": 1,
        "changes": {"build_script": "import bpy\n# brand new\n"},
    })

    assert response.status_code == 200, response.text
    assert store.load(Location, "hall").build_script == "import bpy\n# brand new\n"


def test_patch_cannot_be_combined_with_a_full_replacement(
    client: TestClient, store: ProjectStore,
) -> None:
    response = _revise(client, {
        "expected_version": 1,
        "changes": {"build_script": "import bpy\n"},
        "script_patch": _patch(("LAMP_WATTS = 60", "LAMP_WATTS = 40")),
    })

    assert 400 <= response.status_code < 500, response.text
    _unchanged(store)
