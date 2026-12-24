"""MCP startup manifest timeout and setup-status cache behaviour, written from the spec only.

Spec points covered:
1. /health+auth probe stays ~2 s; /tool-manifest at startup has its own longer limit,
   capped by the startup budget; slow-manifest servers are adopted; silent ones error.
2. A server failing authentication is still refused.
3. Routine manifest re-listing is served from a ~10 s setup-status cache.
4. A new adapter's first manifest fetch bypasses the cache (fresh readiness).
5. Calling a stage-gated tool re-checks only its own declared stages (all alternatives).
6. pipeline_setup_status is fresh for all stages and refreshes the cache.
7. The freshness request needs the loopback token.
"""

from __future__ import annotations

import http.server
import json
import socket
import threading
import time
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

import importlib

app_module = importlib.import_module("orchestrator.api.app")
from orchestrator.api import mcp
from orchestrator.api.app import create_app
from orchestrator.platform.settings import Settings
from orchestrator.platform.setup import STAGE_REGISTRY

from .conftest import LOOPBACK_BASE, TOKEN, TOKEN_HEADER

# --------------------------------------------------------------------------- fake server


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class _FakeShotwright:
    """In-process loopback server that looks like Shotwright, with tunable manifest delay."""

    def __init__(self, *, expected_token: str = TOKEN, manifest_delay: float = 0.0) -> None:
        self.expected_token = expected_token
        self.manifest_delay = manifest_delay
        self.stop = threading.Event()
        self.port = _free_port()
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                return

            def _send(self, status: int, payload: Any) -> None:
                body = json.dumps(payload).encode()
                try:
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                except OSError:
                    pass

            def _authed(self) -> bool:
                return self.headers.get("X-Loopback-Token") == outer.expected_token

            def do_GET(self) -> None:  # noqa: N802
                if self.path.startswith("/health"):
                    self._send(200, {
                        "service": "shotwright",
                        "status": "ok",
                        "instance_id": "fake-instance",
                        "jobs_outlive_ai_session": True,
                    })
                elif self.path.startswith("/server-info"):
                    if not self._authed():
                        self._send(401, {"error": "unauthorized"})
                        return
                    self._send(200, {
                        "service": "shotwright",
                        "settings_file": None,
                        "project_root": str(Path.cwd() / "projects"),
                        "settings_changed": False,
                        "idle_shutdown_enabled": False,
                    })
                elif self.path.startswith("/tool-manifest"):
                    if outer.stop.wait(outer.manifest_delay):
                        return
                    if not self._authed():
                        self._send(401, {"error": "unauthorized"})
                        return
                    self._send(200, {"tools": []})
                else:
                    self._send(404, {"error": "not_found"})

            def do_POST(self) -> None:  # noqa: N802
                if self.path.startswith("/health"):
                    if not self._authed():
                        self._send(401, {"error": "unauthorized"})
                    else:
                        self._send(405, {"error": "http_error"})
                else:
                    self._send(404, {"error": "not_found"})

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", self.port), Handler)
        self.httpd.daemon_threads = True
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def __enter__(self) -> _FakeShotwright:
        self.thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop.set()
        self.httpd.shutdown()
        self.httpd.server_close()


# --------------------------------------------------------------------------- 1 and 2


def test_slow_manifest_server_is_adopted_by_startup_probe() -> None:
    """Real-machine bug: /health instant, /tool-manifest takes 3 s; must still be adopted."""
    with _FakeShotwright(manifest_delay=3.0) as server:
        started = time.monotonic()
        state = mcp._probe_server_state(server.base_url, TOKEN, timeout=30.0)
        elapsed = time.monotonic() - started
    assert state == "ready"
    assert elapsed >= 2.5


def test_ensure_server_running_adopts_slow_manifest_server_without_owning() -> None:
    with _FakeShotwright(manifest_delay=3.0) as server:
        owned = mcp._ensure_server_running(
            server.base_url, TOKEN, settings_path=None, startup_timeout=30.0,
        )
    assert owned is None


def test_silent_manifest_gives_clear_error_within_manifest_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(mcp, "_MANIFEST_PROBE_TIMEOUT_SECONDS", 0.8)
    with _FakeShotwright(manifest_delay=30.0) as server:
        started = time.monotonic()
        with pytest.raises(mcp._AutoStartError) as info:
            mcp._probe_server_state(server.base_url, TOKEN, timeout=30.0)
        elapsed = time.monotonic() - started
    assert elapsed < 5.0
    assert "tool-manifest" in str(info.value)


def test_manifest_wait_never_exceeds_startup_budget() -> None:
    with _FakeShotwright(manifest_delay=60.0) as server:
        started = time.monotonic()
        with pytest.raises(mcp._AutoStartError):
            mcp._ensure_server_running(
                server.base_url, TOKEN, settings_path=None, startup_timeout=1.5,
            )
        elapsed = time.monotonic() - started
    assert elapsed < 4.0


def test_manifest_probe_limit_is_longer_than_health_limit_and_health_stays_bounded() -> None:
    assert mcp._HEALTH_PROBE_TIMEOUT_SECONDS <= 2.0
    assert mcp._MANIFEST_PROBE_TIMEOUT_SECONDS >= 15.0


def test_foreign_server_failing_authentication_is_refused_even_if_slow() -> None:
    with _FakeShotwright(expected_token="other-" + TOKEN, manifest_delay=0.5) as server:
        with pytest.raises(mcp._AutoStartError) as info:
            mcp._probe_server_state(server.base_url, TOKEN, timeout=30.0)
    assert "rejected" in str(info.value).lower()
    assert TOKEN not in str(info.value)


def test_ensure_server_running_refuses_foreign_server() -> None:
    with _FakeShotwright(expected_token="other-" + TOKEN) as server:
        with pytest.raises(mcp._AutoStartError):
            mcp._ensure_server_running(
                server.base_url, TOKEN, settings_path=None, startup_timeout=10.0,
            )


# --------------------------------------------------------------------------- app fixtures


class _Readiness:
    """Fake status provider; records every full run and every per-stage check."""

    def __init__(self) -> None:
        self.statuses: dict[str, str] = {}
        self.full_calls = 0
        self.stage_calls: list[tuple[str, ...]] = []

    def _row(self, stage_id: str) -> dict[str, Any]:
        status = self.statuses.get(stage_id, "ready")
        return {"stage": stage_id, "status": status, "reason": f"{stage_id} fake status: {status}"}

    def full(self, _settings: Settings) -> dict[str, Any]:
        self.full_calls += 1
        return {"stages": [self._row(spec.stage_id) for spec in STAGE_REGISTRY]}

    def for_stages(
        self, _settings: Settings, stage_ids: Sequence[str], **_kw: Any,
    ) -> list[dict[str, Any]]:
        self.stage_calls.append(tuple(stage_ids))
        return [self._row(stage_id) for stage_id in stage_ids]

    @property
    def stages_checked_individually(self) -> set[str]:
        return {stage for call in self.stage_calls for stage in call}


@pytest.fixture
def readiness(monkeypatch: pytest.MonkeyPatch) -> _Readiness:
    fake = _Readiness()
    monkeypatch.setattr(app_module, "get_setup_status", fake.full)
    monkeypatch.setattr(app_module, "get_setup_status_for_stages", fake.for_stages)
    return fake


@pytest.fixture
def client(settings: Settings, readiness: _Readiness) -> Iterator[TestClient]:
    app = create_app(settings=settings, token=TOKEN)
    with TestClient(app, base_url=LOOPBACK_BASE) as test_client:
        yield test_client


class _Transport:
    def __init__(self, client: TestClient) -> None:
        self.client = client
        self.calls: list[tuple[str, str, Any]] = []

    def request(self, method: str, path: str, *, query=None, json_body=None) -> mcp.HttpResponse:
        self.calls.append((method, path, query))
        response = self.client.request(
            method, path, params=query, json=json_body, headers={TOKEN_HEADER: TOKEN},
        )
        return mcp.HttpResponse(
            response.status_code, response.headers.get("content-type", ""), response.content,
        )

    def manifest_fetches(self) -> list[Any]:
        return [query for method, path, query in self.calls
                if method == "GET" and path == "/tool-manifest"]


def _rpc(method: str, *, request_id: int = 1, params: Any = None) -> dict[str, Any]:
    message: dict[str, Any] = {"jsonrpc": "2.0", "id": request_id, "method": method}
    if params is not None:
        message["params"] = params
    return message


def _list_names(server: mcp.McpServer) -> set[str]:
    reply = server.handle(_rpc("tools/list"))
    assert reply is not None
    return {tool["name"] for tool in reply["result"]["tools"]}


def _call(server: mcp.McpServer, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
    reply = server.handle(_rpc(
        "tools/call", request_id=2, params={"name": name, "arguments": arguments or {}},
    ))
    assert reply is not None
    assert "result" in reply, reply
    return reply["result"]


# --------------------------------------------------------------------------- 3


def test_second_listing_within_cache_window_does_not_rerun_readiness(
    client: TestClient, readiness: _Readiness,
) -> None:
    server = mcp.McpServer(_Transport(client))
    _list_names(server)
    full_after_first = readiness.full_calls
    individual_after_first = len(readiness.stage_calls)
    assert full_after_first >= 1

    _list_names(server)
    _list_names(server)

    assert readiness.full_calls == full_after_first
    assert len(readiness.stage_calls) == individual_after_first


def test_plain_http_manifest_requests_share_cached_status(
    client: TestClient, readiness: _Readiness,
) -> None:
    auth = {TOKEN_HEADER: TOKEN}
    assert client.get("/tool-manifest", headers=auth).status_code == 200
    first = readiness.full_calls
    assert client.get("/tool-manifest", headers=auth).status_code == 200
    assert readiness.full_calls == first


def test_cached_listing_does_not_show_stage_change_inside_window(
    client: TestClient, readiness: _Readiness,
) -> None:
    readiness.statuses["trellis"] = "skipped"
    server = mcp.McpServer(_Transport(client))
    assert "pipeline_generate_prop_mesh" not in _list_names(server)
    readiness.statuses["trellis"] = "ready"
    assert "pipeline_generate_prop_mesh" not in _list_names(server)


# --------------------------------------------------------------------------- 4


def test_first_manifest_fetch_of_new_adapter_asks_for_fresh_readiness(
    client: TestClient, readiness: _Readiness,
) -> None:
    readiness.statuses["trellis"] = "skipped"
    first = mcp.McpServer(_Transport(client))
    assert "pipeline_generate_prop_mesh" not in _list_names(first)

    readiness.statuses["trellis"] = "ready"
    transport = _Transport(client)
    second = mcp.McpServer(transport)
    assert "pipeline_generate_prop_mesh" in _list_names(second)

    first_query = dict(transport.manifest_fetches()[0] or [])
    assert first_query.get("fresh") == "true"


def test_later_listings_of_same_adapter_do_not_force_fresh(
    client: TestClient, readiness: _Readiness,
) -> None:
    transport = _Transport(client)
    server = mcp.McpServer(transport)
    _list_names(server)
    _list_names(server)
    queries = transport.manifest_fetches()
    assert len(queries) == 2
    assert "fresh" not in dict(queries[1] or [])


# --------------------------------------------------------------------------- 5


def _generate_media_args() -> dict[str, Any]:
    return {"project_id": "p1", "payload": {"request": {"prompt": "x"}}}


def test_comfyui_only_tool_call_rechecks_only_comfyui(
    client: TestClient, readiness: _Readiness,
) -> None:
    server = mcp.McpServer(_Transport(client))
    assert "pipeline_generate_media" in _list_names(server)
    readiness.stage_calls.clear()

    _call(server, "pipeline_generate_media", _generate_media_args())

    checked = readiness.stages_checked_individually
    assert "comfyui" in checked
    assert "agy_review" not in checked
    assert "qwen_review" not in checked


def test_alternative_stage_tool_call_rechecks_all_alternatives_and_not_unrelated(
    client: TestClient, readiness: _Readiness,
) -> None:
    server = mcp.McpServer(_Transport(client))
    assert "pipeline_review_audio" in _list_names(server)
    readiness.stage_calls.clear()

    _call(server, "pipeline_review_audio", {"project_id": "p1"})

    checked = readiness.stages_checked_individually
    assert {"agy_review", "qwen_review"} <= checked
    assert "comfyui" not in checked


def test_stage_blocked_after_listing_is_refused_at_call_time(
    client: TestClient, readiness: _Readiness,
) -> None:
    transport = _Transport(client)
    server = mcp.McpServer(transport)
    assert "pipeline_generate_media" in _list_names(server)

    readiness.statuses["comfyui"] = "missing"
    result = _call(server, "pipeline_generate_media", _generate_media_args())

    assert result["isError"] is True
    text = result["content"][0]["text"]
    assert "comfyui" in text and "missing" in text
    assert not any(path == "/projects/p1/media/generate" for _m, path, _q in transport.calls)


def test_stage_ready_after_listing_is_allowed_at_call_time(
    client: TestClient, readiness: _Readiness,
) -> None:
    readiness.statuses["comfyui"] = "skipped"
    transport = _Transport(client)
    server = mcp.McpServer(transport)
    assert "pipeline_generate_media" not in _list_names(server)

    readiness.statuses["comfyui"] = "ready"
    _call(server, "pipeline_generate_media", _generate_media_args())

    assert any(
        method == "POST" and path == "/projects/p1/media/generate"
        for method, path, _q in transport.calls
    )


def test_alternative_tool_refused_only_when_every_alternative_blocked(
    client: TestClient, readiness: _Readiness,
) -> None:
    transport = _Transport(client)
    server = mcp.McpServer(transport)
    assert "pipeline_review_audio" in _list_names(server)

    readiness.statuses["agy_review"] = "missing"
    readiness.statuses["qwen_review"] = "missing"
    result = _call(server, "pipeline_review_audio", {"project_id": "p1"})
    assert result["isError"] is True
    text = result["content"][0]["text"]
    assert "agy_review" in text and "qwen_review" in text
    assert not any(method == "POST" and "audio-reviews" in path for method, path, _q in transport.calls)


# --------------------------------------------------------------------------- 6


def test_setup_status_tool_is_fresh_for_all_stages_and_refreshes_cache(
    client: TestClient, readiness: _Readiness,
) -> None:
    readiness.statuses["trellis"] = "skipped"
    readiness.statuses["comfyui"] = "missing"
    server = mcp.McpServer(_Transport(client))
    names = _list_names(server)
    assert "pipeline_generate_prop_mesh" not in names
    assert "pipeline_generate_media" not in names

    readiness.statuses["trellis"] = "ready"
    readiness.statuses["comfyui"] = "ready"
    # Still cached inside the window.
    assert "pipeline_generate_prop_mesh" not in _list_names(server)

    full_before = readiness.full_calls
    result = _call(server, "pipeline_setup_status")
    assert result["isError"] is False
    text = result["content"][0]["text"]
    assert "trellis fake status: ready" in text
    assert "comfyui fake status: ready" in text
    assert "trellis fake status: skipped" not in text
    assert readiness.full_calls > full_before

    after = _list_names(server)
    assert "pipeline_generate_prop_mesh" in after
    assert "pipeline_generate_media" in after


def test_setup_status_http_route_returns_every_stage_fresh(
    client: TestClient, readiness: _Readiness,
) -> None:
    assert client.get("/tool-manifest", headers={TOKEN_HEADER: TOKEN}).status_code == 200
    readiness.statuses["matfuse"] = "misconfigured"
    response = client.get("/setup-status", headers={TOKEN_HEADER: TOKEN})
    assert response.status_code == 200
    rows = {row["stage"]: row for row in response.json()["stages"]}
    assert {spec.stage_id for spec in STAGE_REGISTRY} <= rows.keys()
    assert rows["matfuse"]["status"] == "misconfigured"


# --------------------------------------------------------------------------- 7


@pytest.mark.parametrize(
    ("params", "headers"),
    [
        ({"fresh": "true"}, {}),
        ({}, {"X-Shotwright-Fresh-Readiness": "true"}),
        ({"fresh": "true"}, {TOKEN_HEADER: "wrong-" + TOKEN}),
        ({"refresh_operation": "generate_media"}, {}),
    ],
)
def test_fresh_readiness_request_without_valid_token_is_rejected(
    client: TestClient, readiness: _Readiness, params: dict[str, str], headers: dict[str, str],
) -> None:
    assert client.get("/tool-manifest", headers={TOKEN_HEADER: TOKEN}).status_code == 200
    full_before = readiness.full_calls
    stage_before = len(readiness.stage_calls)

    response = client.get("/tool-manifest", params=params, headers=headers)

    assert response.status_code in {401, 403}
    assert readiness.full_calls == full_before
    assert len(readiness.stage_calls) == stage_before


def test_fresh_readiness_request_with_token_forces_new_check(
    client: TestClient, readiness: _Readiness,
) -> None:
    assert client.get("/tool-manifest", headers={TOKEN_HEADER: TOKEN}).status_code == 200
    full_before = readiness.full_calls
    response = client.get("/tool-manifest", params={"fresh": "true"}, headers={TOKEN_HEADER: TOKEN})
    assert response.status_code == 200
    assert readiness.full_calls > full_before
