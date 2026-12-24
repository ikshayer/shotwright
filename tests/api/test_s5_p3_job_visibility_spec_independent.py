"""S5 patch 3 item 3: elapsed time and queue visibility over MCP report_jobs / wait_for_job.

Written from the patch spec only. Jobs are journal records; nothing starts a worker.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from orchestrator.api import mcp
from orchestrator.api.app import create_app
from orchestrator.domain.entities import Job, Project
from orchestrator.jobs.journal import append_job
from orchestrator.platform.containment import ProjectRoot
from orchestrator.platform.settings import Settings
from orchestrator.platform.setup import STAGE_REGISTRY
from orchestrator.service.dependencies import create_project
from orchestrator.store.json_store import ProjectStore

from .conftest import TOKEN
from .test_mcp_adapter import AppTransport, _rpc


def _all_ready(_settings: Settings) -> dict[str, Any]:
    return {"stages": [
        {"stage": spec.stage_id, "status": "ready", "reason": "test"} for spec in STAGE_REGISTRY
    ]}


@pytest.fixture
def app(settings: Settings) -> FastAPI:
    return create_app(settings=settings, token=TOKEN, setup_status_provider=_all_ready)


@pytest.fixture
def server(client: TestClient) -> mcp.McpServer:
    return mcp.McpServer(AppTransport(client))


def _ago(seconds: float) -> str:
    return (datetime.now(timezone.utc) - timedelta(seconds=seconds)).isoformat()


def _store(settings: Settings) -> ProjectStore:
    root = ProjectRoot(settings.project_root)
    root.make_dir("p1")
    store = ProjectStore(ProjectRoot(root.resolve("p1")))
    create_project(store, Project(project_id="p1", title="S5p3", output_profile="dvr-2005"))
    return store


def _call(server: mcp.McpServer, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    response = server.handle(_rpc(
        "tools/call", request_id=7, params={"name": name, "arguments": arguments},
    ))
    assert response is not None and "result" in response, response
    result = response["result"]
    assert not result.get("isError"), result
    text = "\n".join(b["text"] for b in result["content"] if b.get("type") == "text")
    payload = json.loads(text)
    return payload.get("body", payload)


def _seed(store: ProjectStore) -> None:
    """A mesh job running for 60 s after 40 s in the queue, and two queued jobs behind it."""
    append_job(store._root, Job(
        job_id="run" + "a" * 29, type="prop_mesh", state="running", progress=0.3,
        run_id="run-mesh", episode_id="episode-mesh", shot_id="shot-mesh",
        target_id="target-mesh",
        current_phase="generating_mesh", created_at=_ago(100), started_at=_ago(60),
    ))
    append_job(store._root, Job(
        job_id="q1" + "b" * 30, type="prop_turntable", state="queued", current_phase="queued",
        created_at=_ago(50),
    ))
    append_job(store._root, Job(
        job_id="q2" + "c" * 30, type="render", state="queued", current_phase="queued",
        created_at=_ago(30), waiting_for="RAM: 10.5 of 11.0 GB free",
    ))


def _row(rows: list[dict[str, Any]], prefix: str) -> dict[str, Any]:
    return next(row for row in rows if row["job_id"].startswith(prefix))


def test_running_job_elapsed_is_measured_from_its_start_not_its_submission(
    server: mcp.McpServer, settings: Settings,
) -> None:
    _seed(_store(settings))
    listed = _row(_call(server, "pipeline_report_jobs", {"project_id": "p1"})["jobs"], "run")

    assert 55 <= listed["elapsed_sec"] <= 75, listed["elapsed_sec"]
    assert {"job_id", "type", "state", "elapsed_sec", "error"} <= set(listed)
    assert listed["error"] is None
    assert listed["run_id"] == "run-mesh"
    assert listed["episode_id"] == "episode-mesh"
    assert listed["shot_id"] == "shot-mesh"
    assert listed["target_id"] == "target-mesh"

    running = _call(server, "pipeline_report_jobs", {
        "project_id": "p1", "job_id": "run" + "a" * 29,
    })["jobs"][0]
    assert 35 <= running["queued_sec"] <= 50, running["queued_sec"]
    assert 95 <= running["since_submitted_sec"] <= 115, running["since_submitted_sec"]
    assert running.get("jobs_ahead", 0) == 0


def test_queued_jobs_show_waiting_time_position_and_reason(
    server: mcp.McpServer, settings: Settings,
) -> None:
    _seed(_store(settings))
    rows = _call(server, "pipeline_report_jobs", {"project_id": "p1"})["jobs"]
    first, second = _row(rows, "q1"), _row(rows, "q2")

    assert first["state"] == "queued" and second["state"] == "queued"
    assert first["elapsed_sec"] == 0 and second["elapsed_sec"] == 0
    assert {"queued_sec", "jobs_ahead", "error"} <= set(first)
    assert {"queued_sec", "jobs_ahead", "waiting_for", "error"} <= set(second)
    assert first["error"] is None and second["error"] is None

    first_detail = _call(server, "pipeline_report_jobs", {
        "project_id": "p1", "job_id": "q1" + "b" * 30,
    })["jobs"][0]
    second_detail = _call(server, "pipeline_report_jobs", {
        "project_id": "p1", "job_id": "q2" + "c" * 30,
    })["jobs"][0]
    assert 45 <= first["queued_sec"] <= 65
    assert 25 <= second["queued_sec"] <= 45
    # The slim list keeps the details needed to explain why queued work is waiting.
    assert first["jobs_ahead"] == 1
    assert second["jobs_ahead"] == 2
    assert second["waiting_for"] == "RAM: 10.5 of 11.0 GB free"
    assert "waiting_for" not in first

    assert 45 <= first_detail["queued_sec"] <= 65 and 45 <= first_detail["since_submitted_sec"] <= 65
    assert 25 <= second_detail["queued_sec"] <= 45
    # One unfinished job (the running mesh) is ahead of the first; two are ahead of the second.
    assert first_detail["jobs_ahead"] == 1
    assert second_detail["jobs_ahead"] == 2
    assert second_detail["waiting_for"] == "RAM: 10.5 of 11.0 GB free"
    assert not first_detail.get("waiting_for")


def test_wait_for_job_reports_the_same_fields_for_a_queued_job(
    server: mcp.McpServer, settings: Settings,
) -> None:
    _seed(_store(settings))
    queued = _call(server, "pipeline_wait_for_job", {
        "project_id": "p1", "job_id": "q2" + "c" * 30, "timeout_sec": 1,
    })
    assert queued["timed_out"] is True and queued["state"] == "queued"
    assert queued["jobs_ahead"] == 2
    assert 25 <= queued["queued_sec"] <= 45
    assert 25 <= queued["since_submitted_sec"] <= 45
    assert queued["waiting_for"] == "RAM: 10.5 of 11.0 GB free"


def test_wait_for_job_reports_elapsed_and_queue_time_for_a_running_job(
    server: mcp.McpServer, settings: Settings,
) -> None:
    _seed(_store(settings))
    running = _call(server, "pipeline_wait_for_job", {
        "project_id": "p1", "job_id": "run" + "a" * 29, "timeout_sec": 1,
    })
    assert running["state"] == "running"
    assert 55 <= running["elapsed_sec"] <= 75
    assert 35 <= running["queued_sec"] <= 50
    assert "jobs_ahead" not in running or running["jobs_ahead"] == 0


def test_a_finished_job_keeps_its_queue_and_run_times_apart(
    server: mcp.McpServer, settings: Settings,
) -> None:
    store = _store(settings)
    append_job(store._root, Job(
        job_id="done" + "d" * 28, type="render", state="completed", progress=1.0,
        current_phase="completed", created_at=_ago(200), started_at=_ago(150),
        finished_at=_ago(90),
    ))
    done = _call(server, "pipeline_wait_for_job", {"project_id": "p1", "job_id": "done" + "d" * 28})
    assert 55 <= done["elapsed_sec"] <= 65
    assert 45 <= done["queued_sec"] <= 55
    assert 105 <= done["since_submitted_sec"] <= 115
