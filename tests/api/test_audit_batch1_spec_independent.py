"""Audit batch 1 API findings (A1, A2, A3, A4), written from the fix brief.

A1  project_id / path-segment ids are rejected or resolved to one canonical key.
A2  blocking operations run off the asyncio event loop.
A3  reads that can spawn processes or call providers need the loopback token.
A4  MCP long synchronous operations get a longer transport timeout, and a client-side
    timeout is reported as a timeout, not as "server may not be running".
"""
from __future__ import annotations

import asyncio
import importlib
import socket
import urllib.error
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from orchestrator.api import mcp
from orchestrator.api.routes import OPERATIONS
from orchestrator.domain.entities import Episode, Project
from orchestrator.platform.containment import ProjectRoot
from orchestrator.platform.settings import Settings
from orchestrator.store.json_store import ProjectStore

from .conftest import TOKEN, TOKEN_HEADER, WRONG_TOKEN, operations, valid_request_kwargs

# --------------------------------------------------------------------------------- A1


@pytest.fixture
def stored_project(settings: Settings) -> Path:
    project_root = ProjectRoot(settings.project_root)
    project_root.make_dir("Proj1")
    store = ProjectStore(ProjectRoot(project_root.resolve("Proj1")))
    store.save(Project(project_id="Proj1", title="alias test", output_profile="dvr-2005"),
               expected_version=0)
    return settings.project_root / "Proj1"


def _episode_body(project_id: str = "Proj1") -> dict[str, Any]:
    return {"episode": {"episode_id": "ep1", "project_id": project_id, "number": 1,
                        "duration_target_sec": 30}}


@pytest.mark.parametrize("alias", [
    "Proj1.", "Proj1%20", "Proj1%5C", "%5CProj1", "%2E%2E%5CProj1", "Proj1%3Aads",
    "CON", "Proj1~1", "..%5Cevil",
])
def test_a1_odd_spellings_of_a_project_id_are_rejected_on_mutation(
    client: TestClient, auth: dict[str, str], stored_project: Path, alias: str,
) -> None:
    response = client.post(f"/projects/{alias}/episodes", json=_episode_body(), headers=auth)
    assert 400 <= response.status_code < 500, response.text
    assert not (stored_project / "episodes").exists(), "alias reached the real project"


@pytest.mark.parametrize("alias", ["Proj1.", "Proj1%20", "Proj1%5C", "%2E%2E%5CProj1"])
def test_a1_odd_spellings_of_a_project_id_are_not_resolved_on_read(
    client: TestClient, stored_project: Path, alias: str,
) -> None:
    response = client.get(f"/projects/{alias}")
    assert 400 <= response.status_code < 500, response.text


def test_a1_case_alias_is_rejected_or_canonicalised_never_a_second_key(
    client: TestClient, auth: dict[str, str], stored_project: Path,
) -> None:
    response = client.post("/projects/PROJ1/episodes", json=_episode_body("Proj1"), headers=auth)
    assert response.status_code < 500, response.text
    if response.status_code < 300:
        # Canonicalised: the record lives in the stored project under the stored id.
        store = ProjectStore(ProjectRoot(stored_project))
        assert store.load(Episode, "ep1").project_id == "Proj1"
    else:
        assert response.status_code in (400, 404, 409, 422)


def test_a1_exact_stored_id_still_works(
    client: TestClient, auth: dict[str, str], stored_project: Path,
) -> None:
    response = client.post("/projects/Proj1/episodes", json=_episode_body(), headers=auth)
    assert response.status_code in (200, 201), response.text
    assert client.get("/projects/Proj1").json()["project_id"] == "Proj1"


@pytest.mark.parametrize("bad", ["..\\evil", "a/b", "evil.", "CON", "x:y"])
def test_a1_create_project_rejects_unsafe_ids(
    client: TestClient, auth: dict[str, str], settings: Settings, bad: str,
) -> None:
    response = client.post("/projects", headers=auth, json={
        "project_id": bad, "title": "t", "output_profile": "dvr-2005"})
    assert 400 <= response.status_code < 500, response.text
    assert [p.name for p in settings.project_root.iterdir()] == []


def test_a1_mcp_path_guard_matches_the_api_guard() -> None:
    http = {"method": "GET", "path": "/projects/{project_id}", "path_params": ["project_id"],
            "query_params": [], "body": None}
    for bad in ("..", "a/b", "a\\b", "proj.", "proj ", "CON", "p:ads", ""):
        with pytest.raises(ValueError):
            mcp._route(http, {"project_id": bad})
    method_path = mcp._route(http, {"project_id": "Proj1"})
    assert "Proj1" in method_path[1]


# --------------------------------------------------------------------------------- A2


def test_a2_operations_run_off_the_event_loop(
    app, client: TestClient, auth: dict[str, str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    api_app = importlib.import_module("orchestrator.api.app")
    seen: dict[str, str] = {}

    def fake_invoke(self: Any, name: str, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            asyncio.get_running_loop()
            seen[name] = "event-loop"
        except RuntimeError:
            seen[name] = "worker-thread"
        return {}

    monkeypatch.setattr(api_app.OperationContext, "invoke", fake_invoke)
    monkeypatch.setattr(api_app.OperationContext, "ensure_project_reconciled",
                        lambda self, name, data: None)
    for op in operations(app):
        if op.name == "wait_for_job":  # long poll with its own bounded executor
            continue
        client.request(op.method, op.url(), headers=auth, **valid_request_kwargs(app, op))
    assert seen, "no operation reached the dispatcher"
    on_loop = sorted(name for name, where in seen.items() if where == "event-loop")
    assert on_loop == [], f"blocking dispatch ran on the event loop: {on_loop}"
    # The named audit offenders, when reachable on this machine's stage gating.
    for name in ("acquire_asset", "cancel_job", "create_asset", "inspect_take_pauses",
                 "build_location", "review_audio"):
        if name in seen:
            assert seen[name] == "worker-thread", name


# --------------------------------------------------------------------------------- A3

_GATED_NAMES = (
    "setup_status", "search_assets", "list_asset_categories", "asset_browser",
    "asset_preview", "search_freesound", "inspect_take_pauses", "inspect_output",
    "contact_sheet", "measure_output", "measure_asset",
)


def _read_op(app, name: str):
    return next(op for op in operations(app) if op.name == name)


@pytest.mark.parametrize("name", _GATED_NAMES)
def test_a3_process_or_provider_triggering_reads_need_the_token(
    app, client: TestClient, name: str,
) -> None:
    op = _read_op(app, name)
    kwargs = valid_request_kwargs(app, op)
    assert client.request(op.method, op.url(), **kwargs).status_code == 401
    wrong = client.request(op.method, op.url(), headers={TOKEN_HEADER: WRONG_TOKEN}, **kwargs)
    assert wrong.status_code == 401


@pytest.mark.parametrize("path", ["/tool-manifest", "/setup-status"])
def test_a3_manifest_and_setup_status_are_authenticated(client: TestClient, path: str) -> None:
    assert client.get(path).status_code == 401
    assert client.get(path, headers={TOKEN_HEADER: WRONG_TOKEN}).status_code == 401
    assert client.get(path, headers={TOKEN_HEADER: TOKEN}).status_code == 200


def test_a3_cheap_reads_stay_open(client: TestClient) -> None:
    assert client.get("/health").status_code == 200
    assert client.get("/projects").status_code == 200


# --------------------------------------------------------------------------------- A4


class _RecordingOpener:
    def __init__(self, error: BaseException | None = None) -> None:
        self.timeouts: list[float] = []
        self.error = error

    def open(self, request: Any, timeout: float) -> Any:
        self.timeouts.append(timeout)
        if self.error is not None:
            raise self.error
        raise urllib.error.HTTPError(request.full_url, 200, "ok", {}, None)  # type: ignore[arg-type]


def _transport(opener: _RecordingOpener, timeout: float = 120.0) -> mcp.LoopbackTransport:
    transport = mcp.LoopbackTransport("http://127.0.0.1:1", TOKEN, timeout=timeout)
    transport._opener = opener  # type: ignore[assignment]
    return transport


def _op_path(name: str, **ids: str) -> tuple[str, str]:
    op = next(o for o in OPERATIONS if o.name == name)
    path = op.path
    for key in ("project_id", "episode_id", "shot_id"):
        path = path.replace("{" + key + "}", ids.get(key, "p1" if key == "project_id" else "x"))
    return op.method, path


@pytest.mark.parametrize("name", [
    "acquire_asset", "acquire_freesound_sound", "export", "register_external_master",
])
def test_a4_long_synchronous_operations_get_a_longer_transport_timeout(name: str) -> None:
    opener = _RecordingOpener()
    method, path = _op_path(name)
    try:
        _transport(opener).request(method, path, json_body={})
    except Exception:  # the fake answers with an HTTP error; only the timeout matters here
        pass
    assert opener.timeouts and opener.timeouts[0] >= 300.0, opener.timeouts


def test_a4_ordinary_operations_keep_the_default_timeout() -> None:
    opener = _RecordingOpener()
    try:
        _transport(opener).request("GET", "/projects")
    except Exception:
        pass
    assert opener.timeouts == [120.0]


@pytest.mark.parametrize("error", [
    TimeoutError("timed out"),
    socket.timeout("timed out"),
    urllib.error.URLError(TimeoutError("timed out")),
])
def test_a4_a_client_timeout_is_reported_as_a_timeout(error: BaseException) -> None:
    method, path = _op_path("export")
    with pytest.raises(mcp.TransportError) as caught:
        _transport(_RecordingOpener(error)).request(method, path, json_body={})
    message = str(caught.value).lower()
    assert "timed out" in message or "timeout" in message
    assert "report_jobs" in message or "check" in message
    assert "may not be running" not in message


def test_a4_a_refused_connection_still_says_the_server_may_not_be_running() -> None:
    with pytest.raises(mcp.TransportError) as caught:
        _transport(_RecordingOpener(ConnectionRefusedError("refused"))).request("GET", "/health")
    assert "may not be running" in str(caught.value)
