"""S1 item 4: a project can be created without an output profile (no implicit degradation).

Written from the S1 brief only; no servers, Blender or GPU.
"""

from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from orchestrator.domain.entities import CameraProfile, Episode, PostProfile, Project, Shot
from orchestrator.platform.containment import ProjectRoot
from orchestrator.service.compose import derive_postprofile_spec_for_shot
from orchestrator.store.json_store import ProjectStore, RecordNotFound
from tests.location_support import create_built_location

from .conftest import TOKEN, TOKEN_HEADER, operations


def _create(app: FastAPI, client: TestClient, body: dict):
    op = next(item for item in operations(app) if item.name == "create_project")
    return client.request(op.method, op.path, json=body, headers={TOKEN_HEADER: TOKEN})


def _store(app: FastAPI, project_id: str) -> ProjectStore:
    root = ProjectRoot(app.state.settings.project_root)
    return ProjectStore(ProjectRoot(root.resolve(project_id)))


def test_create_project_works_with_only_an_id_and_a_title(app: FastAPI, client: TestClient) -> None:
    response = _create(app, client, {"project_id": "stills", "title": "Stills"})

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["project_id"] == "stills"
    assert body.get("output_profile") is None
    assert _store(app, "stills").load(Project).output_profile is None


def test_create_project_still_accepts_an_explicit_output_profile(
    app: FastAPI, client: TestClient,
) -> None:
    response = _create(app, client, {
        "project_id": "lofi", "title": "Lo-fi", "output_profile": "dvr-2005",
    })

    assert response.status_code == 200, response.text
    assert response.json()["output_profile"] == "dvr-2005"
    assert _store(app, "lofi").load(Project).output_profile == "dvr-2005"


def test_a_blank_output_profile_is_still_rejected(app: FastAPI, client: TestClient) -> None:
    response = _create(app, client, {"project_id": "blank", "title": "Blank", "output_profile": "  "})

    assert 400 <= response.status_code < 500, response.text


def test_creation_schema_does_not_require_an_output_profile() -> None:
    from orchestrator.api import OPERATIONS

    operation = next(op for op in OPERATIONS if op.name == "create_project")
    field = operation.request_model.model_fields["output_profile"]
    assert not field.is_required()


def test_degrading_in_a_project_without_a_profile_names_the_missing_profile(
    app: FastAPI, client: TestClient,
) -> None:
    assert _create(app, client, {"project_id": "nolook", "title": "No look"}).status_code == 200
    store = _store(app, "nolook")
    store.save(Episode(episode_id="ep1", project_id="nolook", number=1, duration_target_sec=30),
               expected_version=0)
    store.create(CameraProfile(camera_id="cam", profile_name="Plain camera", camera_mode="non_cctv"))
    create_built_location(store)
    shot = Shot(shot_id="s1", episode_id="ep1", location_id="loc-test", duration_sec=5,
                camera_profile="cam")
    store.create(shot)

    with pytest.raises((RecordNotFound, ValueError, LookupError)) as caught:
        derive_postprofile_spec_for_shot(store, store.load(Shot, "s1", episode_id="ep1"))

    message = str(caught.value).casefold()
    assert "profile" in message
    assert "output" in message or "postprofile" in message or "degrad" in message
    # The failure is a clear message, not a stray internal error from a None lookup.
    assert "nonetype" not in message
    assert store.load(Project).output_profile is None
    with pytest.raises(RecordNotFound):
        store.load(PostProfile, "None")
