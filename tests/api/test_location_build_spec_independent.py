"""Independent spec tests: build_location request, gating, and removed-room vocabulary."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from orchestrator.api import mcp
from orchestrator.api.app import create_app
from orchestrator.api.routes import ASYNC_ADAPTER_OPERATIONS, OPERATIONS
from orchestrator.domain.entities import Shot
from tests.api.conftest import TOKEN, TOKEN_HEADER
from orchestrator.platform.settings import Settings

TOKEN = "location-build-spec-token"
BASE = "http://127.0.0.1:8765"
_VIEW = {"position": [1.0, -5.0, 2.0], "target": [0.0, 0.0, 1.0], "lens_mm": 35.0}


def _operation(name: str):
    return next(item for item in OPERATIONS if item.name == name)


def _status_provider(statuses: dict[str, str]):
    def provide(settings: Settings) -> dict[str, Any]:
        from orchestrator.platform.setup import STAGE_REGISTRY

        return {"stages": [
            {"stage": stage.stage_id, "status": statuses.get(stage.stage_id, "ready"),
             "reason": f"{stage.stage_id} fixture status"}
            for stage in STAGE_REGISTRY
        ]}
    return provide


# --- request validation ---------------------------------------------------------

@pytest.mark.parametrize("version", [0, -1])
def test_expected_version_must_be_a_positive_version(version: int) -> None:
    model = _operation("build_location").request_model
    with pytest.raises(ValidationError):
        model.model_validate({"expected_version": version})


def test_expected_version_is_required() -> None:
    with pytest.raises(ValidationError):
        _operation("build_location").request_model.model_validate({"preview_views": []})


def test_preview_views_default_to_none_and_cap_at_six() -> None:
    model = _operation("build_location").request_model
    assert len(model.model_validate({"expected_version": 1}).preview_views) == 0
    assert len(model.model_validate({"expected_version": 1, "preview_views": [_VIEW] * 6}).preview_views) == 6
    with pytest.raises(ValidationError):
        model.model_validate({"expected_version": 1, "preview_views": [_VIEW] * 7})


@pytest.mark.parametrize("bad", [
    {**_VIEW, "lens_mm": 0},
    {**_VIEW, "lens_mm": -5},
    {**_VIEW, "lens_mm": 301},
    {**_VIEW, "target": _VIEW["position"]},
    {**_VIEW, "position": [float("inf"), 0, 0]},
    {**_VIEW, "position": [1.0, 2.0]},
    {**_VIEW, "extra": 1},
    {**_VIEW, "name": "x" * 65},
])
def test_malformed_preview_views_are_rejected(bad: dict) -> None:
    with pytest.raises(ValidationError):
        _operation("build_location").request_model.model_validate(
            {"expected_version": 1, "preview_views": [bad]}
        )


# --- gating ---------------------------------------------------------------------

def test_build_location_is_queued_and_requires_both_stages() -> None:
    operation = _operation("build_location")
    assert operation.name in ASYNC_ADAPTER_OPERATIONS
    assert set(operation.requires_stages) == {"blender", "location_sandbox"}
    assert _operation("get_location_build_report").returns_images is True


@pytest.mark.parametrize("unready", ["blender", "location_sandbox"])
def test_tool_is_hidden_unless_both_stages_are_ready(tmp_path: Path, unready: str) -> None:
    settings = Settings(project_root=tmp_path)
    app = create_app(settings, TOKEN, setup_status_provider=_status_provider({unready: "missing"}))
    with TestClient(app, base_url=BASE) as client:
        manifest = client.get("/tool-manifest", headers={TOKEN_HEADER: TOKEN}).json()
    names = {tool["name"] for tool in manifest["tools"]}
    assert "build_location" not in names
    assert manifest["hidden_tools"]["build_location"]


def test_tool_is_listed_when_both_stages_are_ready(tmp_path: Path) -> None:
    app = create_app(Settings(project_root=tmp_path), TOKEN, setup_status_provider=_status_provider({}))
    with TestClient(app, base_url=BASE) as client:
        manifest = client.get("/tool-manifest", headers={TOKEN_HEADER: TOKEN}).json()
    assert "build_location" in {tool["name"] for tool in manifest["tools"]}


def test_a_direct_request_while_the_sandbox_is_unready_is_refused_naming_the_stage(
    tmp_path: Path,
) -> None:
    settings = Settings(project_root=tmp_path)
    provider = _status_provider({"location_sandbox": "missing"})
    app = create_app(settings, TOKEN, setup_status_provider=provider)
    with TestClient(app, base_url=BASE, raise_server_exceptions=False) as client:
        response = client.post(
            "/projects/p/locations/hall/build",
            headers={TOKEN_HEADER: TOKEN},
            json={"expected_version": 1},
        )
    assert response.status_code != 202
    assert "location_sandbox" in response.text


# --- removed-room vocabulary ----------------------------------------------------

_REMOVED = ("american_living_room", "living room", "living_room", "base_shell", "scene_look")


def test_no_operation_description_mentions_the_removed_room() -> None:
    offenders = [
        (op.name, term)
        for op in OPERATIONS
        for term in _REMOVED
        if term in f"{op.summary} {getattr(op, 'description', '') or ''}".casefold()
    ]
    assert offenders == []


def test_no_mcp_resource_mentions_the_removed_room() -> None:
    folder = Path(mcp.__file__).with_name("mcp_resources")
    offenders = [
        (path.name, term)
        for path in folder.glob("*.md")
        for term in _REMOVED
        if term in path.read_text(encoding="utf-8").casefold()
    ]
    assert offenders == []


def test_shot_has_no_scene_look_field() -> None:
    assert "scene_look" not in Shot.model_fields
    with pytest.raises(ValidationError):
        Shot(shot_id="s", episode_id="e", duration_sec=2, scene_look="bright", camera_profile="dvr-2005")
