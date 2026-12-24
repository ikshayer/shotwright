"""S3 items 4, 5 and 6: honest asset search and acquisition results.

Written from the S3 brief only. Provider HTTP is faked; no sockets, Blender or GPU.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from orchestrator.adapters.assets.models import AssetSearchRequest
from orchestrator.api import OPERATIONS
from orchestrator.domain.entities import Project
from orchestrator.platform.containment import ProjectRoot
from orchestrator.platform.settings import Settings
from orchestrator.service.sourcing import search_assets
from orchestrator.store.json_store import ProjectStore

from .conftest import TOKEN, TOKEN_HEADER
from .test_asset_sourcing import _fake_http, _op, _seed_project

ENV_NAME = "S3_TEST_SKETCHFAB_TOKEN"
SECRET = "sf-S3-SECRET-token-0123456789abcdef"
CC0_UID = "7c23a1ba438d4306920229c12afcb5f9"


class FakeSketchfabHTTP:
    """Two models, both marked downloadable by Sketchfab itself."""

    def get_json(self, url: str, *, authenticated: bool = False) -> dict[str, Any]:
        if url.endswith("/v3/licenses"):
            return {"results": [{
                "uri": f"https://api.sketchfab.com/v3/licenses/{CC0_UID}", "slug": "cc0",
                "url": "https://creativecommons.org/publicdomain/zero/1.0/",
            }]}
        if "/v3/search" in url:
            return {"results": [
                {
                    "uid": uid * 32, "name": f"Cast iron radiator {uid}", "isDownloadable": True,
                    "user": {"displayName": "Artist", "profileUrl": "https://sketchfab.com/a"},
                    "license": {"uid": CC0_UID, "slug": "cc0"},
                }
                for uid in ("a", "b")
            ], "next": None}
        raise AssertionError(f"unexpected Sketchfab request: {url}")

    def get_bytes(self, url: str, **_kwargs: Any) -> bytes:  # pragma: no cover
        raise AssertionError(f"search must not download: {url}")


def _store(settings: Settings) -> ProjectStore:
    store = ProjectStore(ProjectRoot(settings.project_root))
    store.save(Project(project_id="p1", title="S3", output_profile="dvr-2005"), expected_version=0)
    return store


def _search(settings: Settings, **fields: Any) -> dict[str, Any]:
    request = AssetSearchRequest(provider="sketchfab", q="radiator", asset_type="model", **fields)
    result = search_assets(_store(settings), settings, request, http=FakeSketchfabHTTP())
    return result.model_dump(mode="json")


@pytest.fixture
def bare_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    monkeypatch.delenv(ENV_NAME, raising=False)
    root = tmp_path / "project"
    root.mkdir()
    return Settings(project_root=root)


@pytest.fixture
def token_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    monkeypatch.setenv(ENV_NAME, SECRET)
    root = tmp_path / "project"
    root.mkdir()
    return Settings(project_root=root, credentials={"sketchfab": ENV_NAME})


# --- 4. Sketchfab results that cannot be downloaded -------------------------------------------


def test_without_a_token_sketchfab_results_are_marked_not_downloadable_with_a_reason(
    bare_settings: Settings,
) -> None:
    results = _search(bare_settings)["results"]

    assert len(results) == 2
    for item in results:
        assert item["downloadable"] is False
        reason = json.dumps(item).casefold()
        assert "token" in reason, "the result must say why it cannot be downloaded"


def test_with_a_token_sketchfab_results_are_downloadable(token_settings: Settings) -> None:
    results = _search(token_settings)["results"]

    assert len(results) == 2
    assert all(item["downloadable"] is True for item in results)
    assert SECRET not in json.dumps(results)


def test_default_search_does_not_hide_undownloadable_results(bare_settings: Settings) -> None:
    assert AssetSearchRequest(provider="sketchfab", q="x", asset_type="model").downloadable_only is False
    assert len(_search(bare_settings)["results"]) == 2


def test_downloadable_only_filters_undownloadable_results(bare_settings: Settings) -> None:
    assert _search(bare_settings, downloadable_only=True)["results"] == []


def test_downloadable_only_keeps_downloadable_results(token_settings: Settings) -> None:
    assert len(_search(token_settings, downloadable_only=True)["results"]) == 2


@pytest.mark.parametrize("operation", ["search_assets", "asset_browser"])
def test_the_tool_description_mentions_downloadable_only(operation: str) -> None:
    summary = next(op for op in OPERATIONS if op.name == operation).summary.casefold()

    assert "downloadable_only" in summary
    assert "default" in summary


def test_the_http_search_accepts_downloadable_only(
    app: FastAPI, client: TestClient, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _seed_project(app.state.settings.project_root)
    _fake_http(monkeypatch)
    route = _op(app, "search_assets")

    response = client.get(
        route.path.replace("{project_id}", "p1"), headers={TOKEN_HEADER: TOKEN},
        params={"provider": "polyhaven", "q": "chair", "asset_type": "texture",
                "downloadable_only": "true"},
    )

    assert response.status_code == 200, response.text
    assert response.json()["results"], "Poly Haven needs no token, so its results are downloadable"


# --- 5. texture search lists the acceptable map names ------------------------------------------


def test_texture_search_results_list_the_exact_provider_map_names(
    app: FastAPI, client: TestClient, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _seed_project(app.state.settings.project_root)
    _fake_http(monkeypatch)
    route = _op(app, "search_assets")

    response = client.get(
        route.path.replace("{project_id}", "p1"), headers={TOKEN_HEADER: TOKEN},
        params={"provider": "polyhaven", "q": "chair", "asset_type": "texture"},
    )

    assert response.status_code == 200, response.text
    result = response.json()["results"][0]
    assert sorted(result["available_maps"]) == ["Diffuse", "Roughness", "nor_gl"]


def test_every_listed_map_name_is_accepted_by_acquire_asset(
    app: FastAPI, client: TestClient, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _seed_project(app.state.settings.project_root)
    _fake_http(monkeypatch)
    search = _op(app, "search_assets")
    acquire = _op(app, "acquire_asset")
    listed = client.get(
        search.path.replace("{project_id}", "p1"), headers={TOKEN_HEADER: TOKEN},
        params={"provider": "polyhaven", "q": "chair", "asset_type": "texture"},
    ).json()["results"][0]["available_maps"]

    for index, map_name in enumerate(listed):
        response = client.post(
            acquire.path.replace("{project_id}", "p1"), headers={TOKEN_HEADER: TOKEN},
            json={"provider": "polyhaven", "source_asset_id": "chair-safe",
                  "asset_id": f"tex-{index}", "asset_type": "texture", "resolution": "1k",
                  "map": map_name, "format": "png", "expected_version": 0},
        )
        assert response.status_code == 200, (map_name, response.text)


# --- 6. final asset ids are reported against the requested id ----------------------------------


def _ids_in_mappings(body: dict[str, Any]) -> dict[str, str]:
    """Collect {final_id: requested_id} from every dict that names both, wherever it sits."""
    found: dict[str, str] = {}

    def visit(node: Any) -> None:
        if isinstance(node, dict):
            requested = [v for k, v in node.items() if "requested" in k and isinstance(v, str)]
            final = [v for k, v in node.items() if "final" in k and isinstance(v, str)]
            if requested and final:
                found[final[0]] = requested[0]
            for value in node.values():
                visit(value)
        elif isinstance(node, list):
            for value in node:
                visit(value)

    visit(body)
    return found


def test_a_map_set_result_maps_the_requested_id_to_each_final_id(
    app: FastAPI, client: TestClient, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _seed_project(app.state.settings.project_root)
    _fake_http(monkeypatch)
    route = _op(app, "acquire_asset")

    response = client.post(
        route.path.replace("{project_id}", "p1"), headers={TOKEN_HEADER: TOKEN},
        json={"provider": "polyhaven", "source_asset_id": "chair-safe", "asset_id": "wallpaper",
              "asset_type": "texture", "resolution": "1k", "maps": ["Diffuse", "Roughness"],
              "format": "png", "expected_version": 0},
    )

    assert response.status_code == 200, response.text
    body = response.json()
    final_ids = [row["asset_id"] for row in body["assets"]]
    assert len(final_ids) == 2
    mapping = _ids_in_mappings(body)
    for final_id in final_ids:
        assert mapping.get(final_id) == "wallpaper", (
            f"{final_id!r} is not mapped back to the requested id: {body}"
        )


def test_the_acquire_description_says_ids_may_be_suffixed_and_to_use_the_returned_one() -> None:
    summary = next(op for op in OPERATIONS if op.name == "acquire_asset").summary.casefold()

    assert "suffix" in summary
    assert "returned" in summary
