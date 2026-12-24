"""HTTP, CLI, manifest and MCP conformance for Freesound (contract Â§6, A1.7, A1.11).

Only the HTTP seam is faked. Acquisition goes through the real ``register_asset``, and the
Asset is reopened from a fresh store.
"""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from orchestrator.api import manifest as manifest_module
from orchestrator.api import mcp
from orchestrator.api.app import create_app
from orchestrator.domain.entities import Asset, Project
from orchestrator.platform.containment import ProjectRoot
from orchestrator.platform.errors import JobError, JobErrorKind
from orchestrator.platform.settings import Settings
from orchestrator.store.json_store import ProjectStore
from tests.adapters.freesound import _support as sup
from tests.adapters.freesound._support import (
    BY3_URL_HTTP,
    BY4_URL_HTTPS,
    CC0_URL_HTTP,
    FakeFreesound,
    make_env,
    make_wav_bytes,
    parse_wav,
    requires_ffmpeg,
    sound_meta,
)

from .conftest import TOKEN, TOKEN_HEADER, operations
from .test_mcp_adapter import AppTransport, _all_ready_setup_status, _rpc
from .test_parity import _cli, _command_names


def _authed_get(client, *args, **kwargs):
    """Provider reads call out to providers, so they need the loopback token (A3)."""
    return client.get(*args, headers={TOKEN_HEADER: TOKEN}, **kwargs)

SEARCH = "search_freesound"
ACQUIRE = "acquire_freesound_sound"


@pytest.fixture
def settings(project_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    return make_env(tmp_path, monkeypatch).settings


@pytest.fixture
def app(settings: Settings) -> FastAPI:
    return create_app(
        settings=settings, token=TOKEN, setup_status_provider=_all_ready_setup_status,
    )


def _op(app: FastAPI, name: str):
    return next(item for item in operations(app) if item.name == name)


def _url(app: FastAPI, name: str, project_id: str = "p1") -> str:
    return _op(app, name).path.replace("{project_id}", project_id)


def _seed_project(root: Path, project_id: str = "p1") -> ProjectStore:
    parent = ProjectRoot(root)
    parent.make_dir(project_id)
    store = ProjectStore(ProjectRoot(parent.resolve(project_id)))
    store.save(Project(project_id=project_id, title="Freesound tests", output_profile="dvr-2005"), expected_version=0)
    return store


def _install_fake(monkeypatch, sounds: list[dict], originals: dict | None = None):
    """Replace FreesoundHTTP wherever the service might have bound it."""

    class ApiFake(FakeFreesound):
        instances: list[ApiFake] = []  # noqa: RUF012

        def __init__(self, _settings: Any = None, **_kwargs: Any) -> None:
            super().__init__(sounds, originals or {})
            type(self).instances.append(self)

    for name in (
        "orchestrator.adapters.freesound",
        "orchestrator.adapters.freesound.http",
        "orchestrator.service.freesound",
    ):
        try:
            module = importlib.import_module(name)
        except ModuleNotFoundError:
            continue
        if hasattr(module, "FreesoundHTTP"):
            monkeypatch.setattr(module, "FreesoundHTTP", ApiFake)
    return ApiFake


def _touched(fake_type) -> bool:
    return any(item.json_calls or item.original_calls for item in fake_type.instances)


# --------------------------------------------------------------------------- search


def test_search_returns_typed_results_filtered_by_licence(
    app: FastAPI, client: TestClient, monkeypatch
) -> None:
    _seed_project(app.state.settings.project_root)
    _install_fake(monkeypatch, [
        sound_meta(1, license_url=CC0_URL_HTTP, name="Zero"),
        sound_meta(2, license_url=BY3_URL_HTTP, name="Three"),
        sound_meta(3, license_url="https://creativecommons.org/licenses/by-nc/4.0/", name="NC"),
    ])
    response = _authed_get(client,
        _url(app, SEARCH), params={"q": "rain", "licence": "any", "limit": 5, "page": 1}
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert {item["sound_id"] for item in body["results"]} == {1, 2}
    assert {item["licence"] for item in body["results"]} == {"CC0-1.0", "CC-BY-3.0"}
    assert body["credit"] == "Sounds from Freesound"
    assert body["credit_url"] == "https://freesound.org"
    assert body["api_terms_basis"] == "non_commercial"
    assert "NC" not in json.dumps(body)


@pytest.mark.parametrize("params", [
    {}, {"q": ""}, {"q": "x", "limit": 51}, {"q": "x", "page": 11}, {"q": "x", "page": 0},
    {"q": "x", "licence": "by-nc"}, {"q": "x", "sort": "created_desc"},
    {"q": "x", "max_duration_sec": 601}, {"q": "x", "min_duration_sec": 9, "max_duration_sec": 9},
])
def test_search_validates_the_query_before_any_provider_io(
    app: FastAPI, client: TestClient, monkeypatch, params: dict
) -> None:
    _seed_project(app.state.settings.project_root)
    fake_type = _install_fake(monkeypatch, [])
    response = _authed_get(client, _url(app, SEARCH), params=params)
    assert response.status_code == 422, response.text
    assert not _touched(fake_type)


def test_search_of_an_unknown_project_is_404_before_provider_io(
    app: FastAPI, client: TestClient, monkeypatch
) -> None:
    fake_type = _install_fake(monkeypatch, [])
    response = _authed_get(client, _url(app, SEARCH, "missing"), params={"q": "rain"})
    assert response.status_code == 404, response.text
    assert not _touched(fake_type)


def test_a_missing_token_file_is_422_provider_configuration_error(
    app: FastAPI, client: TestClient
) -> None:
    """No fake: the real HTTP layer finds no token file, and the mapped response must say so."""
    _seed_project(app.state.settings.project_root)
    response = _authed_get(client, _url(app, SEARCH), params={"q": "rain"})
    assert response.status_code == 422, response.text
    body = response.json()
    assert body["error"] == "provider_configuration_error"
    assert body["details"]["provider"] == "freesound"
    assert "freesound-login" in body["message"]


def test_a_configuration_error_from_the_service_maps_to_422(
    app: FastAPI, client: TestClient, monkeypatch
) -> None:
    _seed_project(app.state.settings.project_root)

    class Broken(FakeFreesound):
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            super().__init__()

        def get_json(self, path, params=None):
            raise sup.configuration_error_cls()("run shotwright freesound-login")

    for name in ("orchestrator.adapters.freesound", "orchestrator.adapters.freesound.http",
                 "orchestrator.service.freesound"):
        module = importlib.import_module(name)
        if hasattr(module, "FreesoundHTTP"):
            monkeypatch.setattr(module, "FreesoundHTTP", Broken)
    response = _authed_get(client, _url(app, SEARCH), params={"q": "rain"})
    assert response.status_code == 422, response.text
    assert response.json()["error"] == "provider_configuration_error"


def test_provider_rate_limit_is_reported_with_its_closed_kind(
    app: FastAPI, client: TestClient, monkeypatch
) -> None:
    _seed_project(app.state.settings.project_root)

    class Limited(FakeFreesound):
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            super().__init__()

        def get_json(self, path, params=None):
            raise JobError(JobErrorKind.PROVIDER_RATE_LIMIT, "Provider rate limit reached")

    for name in ("orchestrator.adapters.freesound", "orchestrator.adapters.freesound.http",
                 "orchestrator.service.freesound"):
        module = importlib.import_module(name)
        if hasattr(module, "FreesoundHTTP"):
            monkeypatch.setattr(module, "FreesoundHTTP", Limited)
    response = _authed_get(client, _url(app, SEARCH), params={"q": "rain"})
    assert response.status_code in (409, 422, 429), response.text
    assert response.json()["kind"] == "provider_rate_limit"


# --------------------------------------------------------------------------- acquire


def _acquire_body(**overrides: Any) -> dict[str, Any]:
    return {"sound_id": 77, "asset_id": "rain-roof", "expected_version": 0, **overrides}


def _wav_fixture(license_url: str = BY4_URL_HTTPS, **meta: Any):
    wav = make_wav_bytes(rate=8000, channels=1, seconds=0.1)
    return (
        [sound_meta(77, license_url=license_url, samplerate=8000.0, duration=0.1,
                    filesize=len(wav), **meta)],
        {77: (wav, "wav")},
        wav,
    )


def test_acquire_is_token_protected_before_body_parse_or_provider_io(
    app: FastAPI, client: TestClient, monkeypatch
) -> None:
    _seed_project(app.state.settings.project_root)
    fake_type = _install_fake(monkeypatch, [])
    response = client.post(_url(app, ACQUIRE), content=b"not-json")
    assert response.status_code == 401, response.text
    assert not _touched(fake_type)


@requires_ffmpeg
def test_acquire_registers_rights_and_attribution_that_survive_reopening(
    app: FastAPI, client: TestClient, monkeypatch
) -> None:
    store = _seed_project(app.state.settings.project_root)
    sounds, originals, _wav = _wav_fixture(BY3_URL_HTTP)
    _install_fake(monkeypatch, sounds, originals)
    response = client.post(
        _url(app, ACQUIRE), headers={TOKEN_HEADER: TOKEN}, json=_acquire_body()
    )
    assert response.status_code == 200, response.text
    registered = Asset.model_validate(response.json())
    reopened = store.load(Asset, "rain-roof")
    assert registered.model_dump(mode="json") == reopened.model_dump(mode="json")
    assert reopened.type == "audio" and reopened.generated is False
    assert reopened.provider == "freesound" and reopened.license == "CC-BY-3.0"
    assert reopened.attribution_surface_required is True
    assert reopened.reuse_scope == "project"
    assert reopened.source_url == "https://freesound.org/people/rainman/sounds/77/"
    assert reopened.attribution == (
        '"Rain on roof" by rainman (https://freesound.org/people/rainman/sounds/77/), '
        "licensed under CC BY 3.0 (https://creativecommons.org/licenses/by/3.0/)"
    )
    data = store._root.read_bytes(reopened.file_path)
    facts = parse_wav(data)
    assert (facts.bits, facts.rate, facts.channels) == (16, 8000, 1)
    import hashlib

    assert hashlib.sha256(data).hexdigest() == reopened.checksum


@requires_ffmpeg
def test_acquire_defaults_the_asset_id_from_the_sound_id(
    app: FastAPI, client: TestClient, monkeypatch
) -> None:
    store = _seed_project(app.state.settings.project_root)
    sounds, originals, _wav = _wav_fixture(CC0_URL_HTTP)
    _install_fake(monkeypatch, sounds, originals)
    response = client.post(
        _url(app, ACQUIRE), headers={TOKEN_HEADER: TOKEN},
        json={"sound_id": 77, "expected_version": 0},
    )
    assert response.status_code == 200, response.text
    assert store.load(Asset, "freesound-77").attribution_surface_required is False


@pytest.mark.parametrize("body", [
    {"sound_id": 77},
    {"sound_id": 77, "expected_version": "0"},
    {"sound_id": 77, "expected_version": 0.0},
    {"sound_id": 77, "expected_version": True},
    {"sound_id": 77, "expected_version": 1},
    {"sound_id": 77, "expected_version": None},
    {"expected_version": 0},
    {"sound_id": 0, "expected_version": 0},
    {"sound_id": 77, "expected_version": 0, "asset_id": "Bad Id"},
    {"sound_id": 77, "expected_version": 0, "licence": "CC0-1.0"},
])
def test_acquire_validates_the_body_before_provider_io(
    app: FastAPI, client: TestClient, monkeypatch, body: dict
) -> None:
    _seed_project(app.state.settings.project_root)
    fake_type = _install_fake(monkeypatch, [])
    response = client.post(_url(app, ACQUIRE), headers={TOKEN_HEADER: TOKEN}, json=body)
    assert response.status_code == 422, response.text
    assert not _touched(fake_type)


@pytest.mark.parametrize("license_url", [
    "https://creativecommons.org/licenses/by-nc/4.0/",
    "http://creativecommons.org/licenses/sampling+/1.0/",
    "https://example.com/license",
])
def test_acquire_refuses_unacceptable_licences_before_download(
    app: FastAPI, client: TestClient, monkeypatch, license_url: str
) -> None:
    store = _seed_project(app.state.settings.project_root)
    sounds, originals, _wav = _wav_fixture(license_url)
    fake_type = _install_fake(monkeypatch, sounds, originals)
    response = client.post(
        _url(app, ACQUIRE), headers={TOKEN_HEADER: TOKEN}, json=_acquire_body()
    )
    assert 400 <= response.status_code < 500, response.text
    assert response.json()["kind"] == "unresolved_license"
    assert all(item.original_calls == [] for item in fake_type.instances)
    assert not (store._root.path / "assets" / "registry" / "rain-roof.json").exists()


@requires_ffmpeg
def test_acquire_of_an_existing_asset_id_conflicts_before_provider_io(
    app: FastAPI, client: TestClient, monkeypatch
) -> None:
    store = _seed_project(app.state.settings.project_root)
    store.save(Asset(
        asset_id="rain-roof", type="audio", generated=True, license="x", reuse_scope="project",
    ), expected_version=0)
    sounds, originals, _wav = _wav_fixture()
    fake_type = _install_fake(monkeypatch, sounds, originals)
    response = client.post(
        _url(app, ACQUIRE), headers={TOKEN_HEADER: TOKEN}, json=_acquire_body()
    )
    assert response.status_code in (409, 422), response.text
    assert not _touched(fake_type)


# --------------------------------------------------------------------------- manifest, CLI and MCP


def test_freesound_operations_are_in_the_route_table_with_their_documented_routes(
    app: FastAPI,
) -> None:
    search, acquire = _op(app, SEARCH), _op(app, ACQUIRE)
    assert (search.method, search.path) == (
        "GET", "/projects/{project_id}/assets/freesound/search",
    )
    assert (acquire.method, acquire.path) == (
        "POST", "/projects/{project_id}/assets/freesound/acquire",
    )
    assert acquire.mutating and not search.mutating


def test_both_freesound_operations_are_manifest_tools_and_login_is_not(app: FastAPI) -> None:
    result = manifest_module.build_manifest(app)
    tools = result["tools"] if isinstance(result, dict) else result
    names = {str(tool["name"]).replace("-", "_") for tool in tools}
    assert {SEARCH, ACQUIRE} <= names
    assert not any("login" in name for name in names), sorted(names)
    assert "freesound_login" not in names


def test_both_freesound_operations_are_mcp_tools_and_login_is_not(
    app: FastAPI, client: TestClient
) -> None:
    server = mcp.McpServer(AppTransport(client))
    listing = server.handle(_rpc("tools/list"))
    assert listing is not None
    names = {tool["name"] for tool in listing["result"]["tools"]}
    assert {f"{mcp.TOOL_PREFIX}{SEARCH}", f"{mcp.TOOL_PREFIX}{ACQUIRE}"} <= names
    assert not any("login" in name for name in names), sorted(names)


def test_freesound_login_is_the_one_cli_only_command(app: FastAPI) -> None:
    cli_module = importlib.import_module("orchestrator.api.cli")
    assert set(cli_module.CLI_ONLY_COMMANDS) == {"freesound-login", "setup", "start", "stop"}
    names = {name.replace(" ", "-") for name in _command_names(_cli())}
    assert "freesound-login" in names
    route_names = {op.name.replace("_", "-") for op in operations(app)}
    assert "freesound-login" not in route_names
    assert {"search-freesound", "acquire-freesound-sound"} <= names


def test_freesound_login_help_needs_no_credentials_or_network() -> None:
    from click.testing import CliRunner

    result = CliRunner().invoke(_cli(), ["freesound-login", "--help"])
    assert result.exit_code == 0, result.output


def test_search_cli_uses_the_typed_data_transport(
    app: FastAPI, settings: Settings, monkeypatch, capsys
) -> None:
    _seed_project(settings.project_root)
    _install_fake(monkeypatch, [sound_meta(5, license_url=CC0_URL_HTTP, name="Zero")])
    cli_module = importlib.import_module("orchestrator.api.cli")
    code = cli_module.main(
        ["search-freesound", "--project-id", "p1", "--data", json.dumps({"q": "rain"}), "--json"],
        settings=settings,
    )
    captured = capsys.readouterr()
    assert code == 0, captured.err
    payload = json.loads(captured.out)
    assert payload["results"][0]["sound_id"] == 5
    assert payload["credit"] == "Sounds from Freesound"
