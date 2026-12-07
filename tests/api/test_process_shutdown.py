"""Application lifespan and stdio cleanup close their locally owned resources."""

from __future__ import annotations

import io
import threading
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from orchestrator.api.app import create_app
from orchestrator.api.mcp import McpServer, serve_stdio
from orchestrator.platform.settings import Settings
from orchestrator.service.runner import AdapterKind, AdapterRegistry, JobRunner
from tests.api.conftest import LOOPBACK_BASE, TOKEN


class CloseSpyAdapter:
    def __init__(self) -> None:
        self.close_calls = 0

    def invoke(self, request: Any, job: Any, *, queue: Any) -> Any:
        raise AssertionError("the shutdown test does not submit a job")

    def close(self) -> None:
        self.close_calls += 1


def test_testclient_context_closes_job_runner_and_adapters(tmp_path: Path) -> None:
    settings = Settings(project_root=tmp_path)
    adapter = CloseSpyAdapter()
    runner = JobRunner(
        lambda _project_id: None,  # type: ignore[arg-type]
        settings,
        queue_for=lambda _project_id: None,  # type: ignore[arg-type]
        adapters=AdapterRegistry({AdapterKind.RENDER: adapter}),
    )
    app = create_app(settings=settings, token=TOKEN, job_runner=runner)

    with TestClient(app, base_url=LOOPBACK_BASE):
        pass

    assert adapter.close_calls == 1
    assert runner._closed is True


def test_mcp_stdio_eof_closes_locally_owned_transport() -> None:
    closed = threading.Event()

    class CloseableTransport:
        def request(self, *args: Any, **kwargs: Any) -> Any:
            raise AssertionError("EOF must not contact the HTTP server")

        def close(self) -> None:
            closed.set()

    server = McpServer(CloseableTransport())  # type: ignore[arg-type]
    serve_stdio(server, io.BytesIO(), io.BytesIO())

    assert closed.is_set()


@pytest.mark.parametrize("error_type", [RuntimeError, KeyboardInterrupt])
def test_mcp_stdio_closes_transport_when_input_raises(error_type: type[BaseException]) -> None:
    closed = threading.Event()

    class CloseableTransport:
        def request(self, *args: Any, **kwargs: Any) -> Any:
            raise AssertionError("input failure must not contact the HTTP server")

        def close(self) -> None:
            closed.set()

    class BrokenInput:
        def __iter__(self):
            raise error_type("test input failure")

    server = McpServer(CloseableTransport())  # type: ignore[arg-type]
    with pytest.raises(error_type):
        serve_stdio(server, BrokenInput(), io.BytesIO())  # type: ignore[arg-type]

    assert closed.is_set()
