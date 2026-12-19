"""Round 1a items A5/A6 (what the driving AI sees about a job) and B2 (storage loss).

Written from the round 1a brief only. Jobs are journal records; nothing starts a worker.
"""

from __future__ import annotations

import errno
import json
import os
import re
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path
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

from .conftest import TOKEN, TOKEN_HEADER
from .test_mcp_adapter import AppTransport, _rpc

_AUTH = {TOKEN_HEADER: TOKEN}
_REPO = Path(__file__).resolve().parents[2]
_BANNED = re.compile(r"budget|wall[- ]clock|watchdog|throughput floor|vram thrash", re.IGNORECASE)


def _all_ready(_settings: Settings) -> dict[str, Any]:
    return {"stages": [
        {"stage": spec.stage_id, "status": "ready", "reason": "test"} for spec in STAGE_REGISTRY
    ]}


@pytest.fixture
def app(settings: Settings) -> FastAPI:
    return create_app(settings=settings, token=TOKEN, setup_status_provider=_all_ready)


def _new_store(settings: Settings, project_id: str = "p1") -> ProjectStore:
    root = ProjectRoot(settings.project_root)
    root.make_dir(project_id)
    store = ProjectStore(ProjectRoot(root.resolve(project_id)))
    create_project(store, Project(project_id=project_id, title="R1a", output_profile="dvr-2005"))
    return store


def _ago(seconds: float) -> str:
    return (datetime.now(timezone.utc) - timedelta(seconds=seconds)).isoformat()


def _running_job(store: ProjectStore, job_id: str = "slow", **fields: Any) -> None:
    append_job(store._root, Job(
        job_id=job_id, type=fields.pop("type", "render"), state="running",
        progress=fields.pop("progress", 0.42), current_phase=fields.pop("current_phase", "rendering"),
        started_at=_ago(fields.pop("age", 120)), **fields,
    ))


def _rows(body: Any) -> list[dict[str, Any]]:
    if isinstance(body, dict):
        for key in ("jobs", "records", "result"):
            if isinstance(body.get(key), list):
                return body[key]
        raise AssertionError(f"no job list in {body}")
    return body


# --- A5: elapsed time, progress and phase are always visible ---------------------------


def test_wait_for_job_exposes_elapsed_progress_and_phase_while_running(
    client: TestClient, settings: Settings,
) -> None:
    store = _new_store(settings)
    _running_job(store, age=120, progress=0.42, current_phase="rendering")
    response = client.get("/projects/p1/jobs/slow/wait", params={"timeout_sec": 1}, headers=_AUTH)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["timed_out"] is True
    assert body["state"] == "running"
    assert body["progress"] == pytest.approx(0.42)
    assert body["current_phase"] == "rendering"
    assert body["elapsed_sec"] >= 100, "elapsed time since start must be reported, not zero"


def test_report_jobs_exposes_elapsed_progress_and_phase(
    client: TestClient, settings: Settings,
) -> None:
    store = _new_store(settings)
    _running_job(store, age=300, progress=0.7, current_phase="encoding")
    response = client.get("/projects/p1/jobs", headers=_AUTH)
    assert response.status_code == 200, response.text
    row = next(item for item in _rows(response.json()) if item["job_id"] == "slow")
    assert row["state"] == "running"
    assert row["progress"] == pytest.approx(0.7)
    assert row["current_phase"] == "encoding"
    assert row["elapsed_sec"] >= 250


def test_a_finished_jobs_elapsed_time_is_its_run_time_not_time_since(
    client: TestClient, settings: Settings,
) -> None:
    store = _new_store(settings)
    append_job(store._root, Job(
        job_id="done", type="render", state="completed", progress=1.0, current_phase="completed",
        started_at=_ago(1000), finished_at=_ago(940),
    ))
    body = client.get("/projects/p1/jobs/done/wait", params={"timeout_sec": 1}, headers=_AUTH).json()
    assert body["timed_out"] is False
    assert 55 <= body["elapsed_sec"] <= 65


def test_a_queued_job_reports_zero_elapsed_and_its_phase(
    client: TestClient, settings: Settings,
) -> None:
    store = _new_store(settings)
    append_job(store._root, Job(job_id="waiting", type="render", state="queued",
                                current_phase="queued"))
    row = next(
        item for item in _rows(client.get("/projects/p1/jobs", headers=_AUTH).json())
        if item["job_id"] == "waiting"
    )
    assert row["elapsed_sec"] == 0
    assert row["current_phase"] == "queued"
    assert "progress" in row


def test_usage_seconds_recorded_on_a_job_are_visible_in_its_report(
    client: TestClient, settings: Settings,
) -> None:
    store = _new_store(settings)
    append_job(store._root, Job(
        job_id="usage", type="render", state="completed", progress=1.0,
        started_at=_ago(60), finished_at=_ago(10), resource_metrics={"gpu_seconds": 41.5},
    ))
    row = next(
        item for item in _rows(client.get("/projects/p1/jobs", headers=_AUTH).json())
        if item["job_id"] == "usage"
    )
    assert row["resource_metrics"]["gpu_seconds"] == pytest.approx(41.5)


# --- A5: texts say jobs run until done or cancelled, and name no removed mechanism -----


def _tool_descriptions(client: TestClient) -> dict[str, str]:
    server = mcp.McpServer(AppTransport(client))
    response = server.handle(_rpc("tools/list"))
    assert response is not None and "result" in response
    return {tool["name"]: tool.get("description", "") for tool in response["result"]["tools"]}


def test_wait_and_report_tool_texts_say_jobs_run_until_done_or_cancelled(client: TestClient) -> None:
    tools = _tool_descriptions(client)
    for name in ("wait_for_job", "report_jobs"):
        text = tools[mcp.TOOL_PREFIX + name].lower()
        assert "cancel" in text, name
        assert "elapsed" in text and "progress" in text, name
    wait_text = tools[mcp.TOOL_PREFIX + "wait_for_job"].lower()
    assert "until" in wait_text


def test_no_tool_description_mentions_budgets_wall_clocks_or_the_watchdog(client: TestClient) -> None:
    offenders = {
        name: match.group(0)
        for name, text in _tool_descriptions(client).items()
        if (match := _BANNED.search(text))
    }
    assert not offenders, offenders


def test_no_mcp_resource_mentions_budgets_wall_clocks_or_the_watchdog() -> None:
    offenders: dict[str, str] = {}
    for path in sorted((_REPO / "orchestrator" / "api" / "mcp_resources").glob("*.md")):
        match = _BANNED.search(path.read_text(encoding="utf-8"))
        if match:
            offenders[path.name] = match.group(0)
    assert not offenders, offenders


def test_the_job_contracts_no_longer_describe_a_stall_watchdog_or_gpu_budget() -> None:
    offenders: dict[str, str] = {}
    for relative in (
        "orchestrator/adapters/PROGRESS_CONTRACT.md",
        "orchestrator/jobs/CONTRACT.md",
        "orchestrator/jobs/ADMISSION_CONTRACT.md",
    ):
        text = (_REPO / relative).read_text(encoding="utf-8")
        match = re.search(r"vram thrash|per-shot (gpu|budget)|gpu-minute|startup allowance", text, re.I)
        if match:
            offenders[relative] = match.group(0)
    assert not offenders, offenders


def test_the_server_instructions_say_jobs_run_until_done_or_cancelled() -> None:
    text = (_REPO / "orchestrator" / "api" / "mcp.py").read_text(encoding="utf-8").lower()
    assert "until done or cancelled" in text or "until they complete or you cancel" in text


# --- A6: duration hints are honest ----------------------------------------------------


def test_the_scene_duration_hint_no_longer_claims_a_fraction_of_a_second(
    client: TestClient, settings: Settings,
) -> None:
    store = _new_store(settings)
    _running_job(store, "scene-job", type="scene", progress=0.1, current_phase="running")
    row = next(
        item for item in _rows(client.get("/projects/p1/jobs", headers=_AUTH).json())
        if item["job_id"] == "scene-job"
    )
    hint = str(row.get("expected_duration_hint") or "")
    assert "0.3-2.1" not in hint and "2.1 s" not in hint
    # A build with placed props took 6 to 12 minutes; a number may only appear if it is a
    # claim in minutes, never the old sub-three-second figure.
    assert not re.search(r"~?\s*0\.\d+\s*-\s*\d+(\.\d+)?\s*s\b", hint)


# --- B2: lost storage is retryable, an unknown project is a 404 -----------------------


def test_a_missing_project_root_is_a_retryable_503_storage_unavailable(
    client: TestClient, settings: Settings,
) -> None:
    _new_store(settings)
    shutil.rmtree(settings.project_root)  # the drive went away
    response = client.get("/projects/p1/jobs", headers=_AUTH)
    assert response.status_code == 503, response.text
    body = response.json()
    assert body["retryable"] is True
    assert "storage unavailable" in body["message"].lower()
    assert "does not exist" not in body["message"].replace("project_root", "").split("unavailable")[0]


def test_the_wait_route_also_reports_unavailable_storage_not_a_missing_project(
    client: TestClient, settings: Settings,
) -> None:
    _new_store(settings)
    shutil.rmtree(settings.project_root)
    response = client.get("/projects/p1/jobs/anything/wait", params={"timeout_sec": 1}, headers=_AUTH)
    assert response.status_code == 503, response.text
    assert response.json()["retryable"] is True


def _flaky_project_stat(monkeypatch: pytest.MonkeyPatch, code: int) -> None:
    real_stat = os.stat

    def flaky_stat(path, *args, **kwargs):
        if os.path.basename(os.fspath(path).rstrip("\\/")) == "p1":
            raise OSError(code, "The device is not ready")
        return real_stat(path, *args, **kwargs)

    monkeypatch.setattr(os, "stat", flaky_stat)


def test_an_os_error_reading_the_project_folder_is_a_503_not_a_404(
    client: TestClient, settings: Settings, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _new_store(settings)
    _flaky_project_stat(monkeypatch, errno.EBADF)  # an error pathlib.is_dir() reports as False
    response = client.get("/projects/p1/jobs", headers=_AUTH)
    assert response.status_code == 503, response.text
    assert response.json()["retryable"] is True


def test_any_os_error_reading_the_project_folder_is_a_503_never_a_500(
    client: TestClient, settings: Settings, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _new_store(settings)
    _flaky_project_stat(monkeypatch, errno.EIO)
    response = client.get("/projects/p1/jobs", headers=_AUTH)
    assert response.status_code == 503, response.text
    assert response.json()["retryable"] is True


def test_an_unknown_project_on_readable_storage_is_still_a_404(
    client: TestClient, settings: Settings,
) -> None:
    _new_store(settings)
    response = client.get("/projects/no-such-project/jobs", headers=_AUTH)
    assert response.status_code == 404, response.text
    assert "does not exist" in response.json()["message"]


def test_the_project_works_again_once_the_storage_comes_back(
    client: TestClient, settings: Settings,
) -> None:
    store = _new_store(settings)
    _running_job(store)
    backup = settings.project_root.parent / "p1-backup"
    shutil.move(str(settings.project_root), str(backup))
    assert client.get("/projects/p1/jobs", headers=_AUTH).status_code == 503
    shutil.move(str(backup), str(settings.project_root))
    response = client.get("/projects/p1/jobs", headers=_AUTH)
    assert response.status_code == 200, response.text
    assert any(row["job_id"] == "slow" for row in _rows(response.json()))


def test_storage_loss_error_is_valid_json_with_a_remediation_hint(
    client: TestClient, settings: Settings,
) -> None:
    _new_store(settings)
    shutil.rmtree(settings.project_root)
    response = client.get("/projects/p1/jobs", headers=_AUTH)
    body = json.loads(response.text)
    assert body.get("remediation"), "the AI needs to be told what to do about lost storage"
