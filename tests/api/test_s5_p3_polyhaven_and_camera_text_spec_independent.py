"""S5 patch 3 items 4 and 5: Poly Haven map names and camera-profile tool text.

Written from the patch spec only. Provider HTTP is faked; no network.
"""

from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from orchestrator.api import OPERATIONS, mcp
from orchestrator.domain.entities import Asset
from orchestrator.service import sourcing
from orchestrator.store.json_store import RecordNotFound

from .conftest import TOKEN, TOKEN_HEADER
from .test_asset_sourcing import FakeHTTP, _fake_http, _op, _seed_project
from .test_mcp_adapter import AppTransport, _rpc

_REAL_NAMES = ("Diffuse", "nor_gl", "Rough")


class _RealNamesHTTP(FakeHTTP):
    """Poly Haven's own map names: the roughness map is called ``Rough``."""

    def get_json(self, url: str, *, authenticated: bool = False):
        data = super().get_json(url, authenticated=authenticated)
        if "/files/" in url and isinstance(data, dict):
            return {("Rough" if name == "Roughness" else name): value for name, value in data.items()}
        return data


def _acquire(client: TestClient, app: FastAPI, map_name: str, asset_id: str):
    url = _op(app, "acquire_asset").path.replace("{project_id}", "p1")
    return client.post(url, headers={TOKEN_HEADER: TOKEN}, json={
        "provider": "polyhaven", "source_asset_id": "chair-safe", "asset_id": asset_id,
        "asset_type": "texture", "resolution": "1k", "map": map_name, "format": "png",
        "expected_version": 0,
    })


@pytest.fixture
def real_names(monkeypatch):
    _fake_http(monkeypatch)
    module = __import__("orchestrator.adapters.assets.http", fromlist=["AssetHTTP"])
    monkeypatch.setattr(module, "AssetHTTP", _RealNamesHTTP)
    monkeypatch.setattr(sourcing, "AssetHTTP", _RealNamesHTTP)


@pytest.mark.parametrize("requested", ["Rough", "Roughness", "rough", "roughness", "ROUGHNESS"])
def test_roughness_names_and_aliases_resolve_to_rough(
    app: FastAPI, client: TestClient, real_names, requested: str,
) -> None:
    _seed_project(app.state.settings.project_root)
    response = _acquire(client, app, requested, "tex-rough")
    assert response.status_code == 200, response.text
    assert "rough" in response.text.casefold()


@pytest.mark.parametrize("requested", ["Normal", "normal", "nor_gl", "NormalGL"])
def test_normal_aliases_resolve_to_a_normal_map(
    app: FastAPI, client: TestClient, real_names, requested: str,
) -> None:
    _seed_project(app.state.settings.project_root)
    response = _acquire(client, app, requested, "tex-nor")
    assert response.status_code == 200, response.text
    assert "nor_gl" in response.text


@pytest.mark.parametrize("requested", ["Albedo", "Color", "BaseColor", "diffuse"])
def test_albedo_aliases_resolve_to_diffuse(
    app: FastAPI, client: TestClient, real_names, requested: str,
) -> None:
    _seed_project(app.state.settings.project_root)
    response = _acquire(client, app, requested, "tex-alb")
    assert response.status_code == 200, response.text
    assert "diffuse" in response.text.casefold()


def test_an_unknown_name_is_refused_and_the_error_lists_the_real_names(
    app: FastAPI, client: TestClient, real_names,
) -> None:
    store = _seed_project(app.state.settings.project_root)
    response = _acquire(client, app, "Sparkle", "tex-bad")
    assert 400 <= response.status_code < 500, response.text
    for name in _REAL_NAMES:
        assert name in response.text, f"{name} missing from: {response.text}"
    with pytest.raises(RecordNotFound):
        store.load(Asset, "tex-bad")


def test_the_acquire_asset_text_uses_the_real_roughness_map_name(client: TestClient) -> None:
    summary = next(op.summary for op in OPERATIONS if op.name == "acquire_asset")
    assert "Rough" in summary


# --- camera profile tool text -----------------------------------------------------------


def _descriptions(client: TestClient) -> dict[str, str]:
    response = mcp.McpServer(AppTransport(client)).handle(_rpc("tools/list"))
    assert response is not None and "result" in response
    return {tool["name"]: tool.get("description", "") for tool in response["result"]["tools"]}


@pytest.mark.parametrize("name", ["create_camera_profile", "revise_camera_profile"])
def test_camera_profile_operation_summary_mentions_focus_distance_within_the_limit(name: str) -> None:
    summary = next(op.summary for op in OPERATIONS if op.name == name)
    assert "focus_distance_m" in summary
    assert len(summary) <= 1500, len(summary)


@pytest.mark.parametrize("name", ["create_camera_profile", "revise_camera_profile"])
def test_camera_profile_mcp_tool_description_mentions_focus_distance_within_the_limit(
    client: TestClient, name: str,
) -> None:
    description = _descriptions(client)[mcp.TOOL_PREFIX + name]
    assert "focus_distance_m" in description
    assert len(description) <= 1500, len(description)
