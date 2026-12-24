"""Round 1a item B4: the MCP adapter recovers a dead auto-started server, once per call.

Written from the round 1a brief only. The "server" is a small in-process HTTP server on a
loopback port that the test starts and stops; the adapter talks to it over real sockets, so a
stopped server produces a genuine connection-refused error.
"""

from __future__ import annotations

import json
import socket
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest
from fastapi import FastAPI

from orchestrator.api import manifest as manifest_module
from orchestrator.api import mcp
from orchestrator.api.app import create_app
from orchestrator.platform.settings import Settings
from orchestrator.platform.setup import STAGE_REGISTRY

from .conftest import TOKEN, TOKEN_HEADER
from .test_mcp_adapter import _rpc


def _all_ready(_settings: Settings) -> dict[str, Any]:
    return {"stages": [
        {"stage": spec.stage_id, "status": "ready", "reason": "test"} for spec in STAGE_REGISTRY
    ]}


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class FakeServer:
    """Start/stop-able stand-in for the Shotwright server on one fixed port."""

    def __init__(self, port: int, manifest: dict[str, Any]) -> None:
        self.port, self.manifest = port, manifest
        self.health_status = 200
        self.requests: list[str] = []
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def running(self) -> bool:
        return self._server is not None

    def start(self) -> None:
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                owner.requests.append(self.path)
                if self.headers.get(TOKEN_HEADER) != TOKEN:
                    self._reply(401, {"error": "unauthorized"})
                elif self.path.startswith("/tool-manifest"):
                    self._reply(200, owner.manifest)
                elif self.path.startswith("/health"):
                    self._reply(owner.health_status, {"status": "ok"})
                else:
                    self._reply(404, {"error": "not_found"})

            def _reply(self, status: int, body: dict[str, Any]) -> None:
                data = json.dumps(body).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args: object) -> None:
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", self.port), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._thread.join(timeout=5)  # type: ignore[union-attr]
            self._server = None


@pytest.fixture(scope="module")
def real_manifest(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    root = tmp_path_factory.mktemp("manifest-project")
    settings = Settings(project_root=root)
    settings.binaries.comfyui_root = root / "no-comfyui"
    app: FastAPI = create_app(settings=settings, token=TOKEN, setup_status_provider=_all_ready)
    return manifest_module.build_manifest(app)


@pytest.fixture
def fake_server(real_manifest: dict[str, Any]) -> Iterator[FakeServer]:
    server = FakeServer(_free_port(), real_manifest)
    yield server
    server.stop()


def _mcp(fake_server: FakeServer, restart=None) -> mcp.McpServer:
    transport = mcp.LoopbackTransport(f"http://127.0.0.1:{fake_server.port}", TOKEN, timeout=5.0)
    return mcp.McpServer(transport, restart_server=restart)


def _call_health(server: mcp.McpServer) -> dict[str, Any]:
    response = server.handle(_rpc("tools/call", params={
        "name": mcp.TOOL_PREFIX + "health", "arguments": {},
    }))
    assert response is not None and "result" in response, response
    return response["result"]


def _text(result: dict[str, Any]) -> str:
    return " ".join(
        block.get("text", "") for block in result.get("content", []) if block.get("type") == "text"
    )


def test_connection_refused_on_an_auto_started_server_restarts_it_once(
    fake_server: FakeServer,
) -> None:
    restarts: list[int] = []

    def restart() -> None:
        restarts.append(1)
        fake_server.start()

    server = _mcp(fake_server, restart)
    result = _call_health(server)
    assert restarts == [1], "exactly one restart for the one failing call"
    assert not result.get("isError"), _text(result)
    assert "ok" in _text(result)


def test_the_result_says_the_server_was_restarted_and_running_jobs_were_recovered_as_failed(
    fake_server: FakeServer,
) -> None:
    server = _mcp(fake_server, restart=fake_server.start)
    text = _text(_call_health(server)).lower()
    assert "restart" in text
    assert "failed" in text and "job" in text


def test_a_later_call_after_a_successful_restart_does_not_restart_again(
    fake_server: FakeServer,
) -> None:
    restarts: list[int] = []

    def restart() -> None:
        restarts.append(1)
        fake_server.start()

    server = _mcp(fake_server, restart)
    _call_health(server)
    second = _call_health(server)
    assert restarts == [1]
    assert "restart" not in _text(second).lower()


def test_a_server_that_dies_again_later_is_restarted_again_for_that_later_call(
    fake_server: FakeServer,
) -> None:
    restarts: list[int] = []

    def restart() -> None:
        restarts.append(1)
        fake_server.start()

    server = _mcp(fake_server, restart)
    _call_health(server)
    fake_server.stop()  # the server dies a second time
    result = _call_health(server)
    assert restarts == [1, 1]
    assert not result.get("isError"), _text(result)


def test_a_restart_that_does_not_bring_the_server_back_is_tried_once_per_call(
    fake_server: FakeServer,
) -> None:
    restarts: list[int] = []
    server = _mcp(fake_server, lambda: restarts.append(1))  # "restart" starts nothing
    result = _call_health(server)
    assert restarts == [1], "one restart per call, never a loop"
    assert result.get("isError") is True
    assert "restart" in _text(result).lower()


def test_a_restart_that_raises_is_reported_without_crashing_the_adapter(
    fake_server: FakeServer,
) -> None:
    def broken_restart() -> None:
        raise RuntimeError("could not spawn the server")

    server = _mcp(fake_server, broken_restart)
    result = _call_health(server)
    assert result.get("isError") is True
    assert "could not spawn the server" in _text(result)
    # The adapter is still alive and answers the next request.
    assert server.handle(_rpc("ping")) is not None


def test_an_external_server_is_not_restarted_and_the_failure_is_explained(
    fake_server: FakeServer,
) -> None:
    server = _mcp(fake_server, restart=None)
    result = _call_health(server)
    text = _text(result)
    assert result.get("isError") is True
    assert str(fake_server.port) in text or "cannot reach" in text.lower()
    assert "was automatically restarted" not in text.lower()
    assert not fake_server.running, "an adapter that did not start the server must not start one"


def test_other_failures_do_not_trigger_a_restart(fake_server: FakeServer) -> None:
    fake_server.start()
    fake_server.health_status = 500
    restarts: list[int] = []
    server = _mcp(fake_server, lambda: restarts.append(1))
    result = _call_health(server)
    assert restarts == []
    assert "restart" not in _text(result).lower()


def test_a_healthy_server_is_never_restarted(fake_server: FakeServer) -> None:
    fake_server.start()
    restarts: list[int] = []
    server = _mcp(fake_server, lambda: restarts.append(1))
    result = _call_health(server)
    assert restarts == []
    assert not result.get("isError"), _text(result)


def test_the_manifest_request_itself_also_recovers_a_dead_server(fake_server: FakeServer) -> None:
    server = _mcp(fake_server, restart=fake_server.start)
    response = server.handle(_rpc("tools/list"))
    assert response is not None and "result" in response, response
    assert any(tool["name"] == mcp.TOOL_PREFIX + "health" for tool in response["result"]["tools"])


def test_connection_refused_without_a_restart_hook_on_tools_list_is_a_clear_error(
    fake_server: FakeServer,
) -> None:
    server = _mcp(fake_server, restart=None)
    response = server.handle(_rpc("tools/list"))
    assert response is not None
    text = json.dumps(response).lower()
    assert "error" in response
    assert "reach" in text or "refused" in text or "start" in text
