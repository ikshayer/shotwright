"""Independent spec tests for S5 patch 1, job results (item 1).

Written from the patch spec only: wait_for_job / report_jobs return compact results over
MCP (small, deduplicated warnings with frame counts), full detail stays available and on
disk, report_jobs has a default cap, newest-first order, an omitted count and paging, and
job ids accept unique 8+ hex prefixes.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from orchestrator.api import mcp
from orchestrator.api.app import create_app
from orchestrator.api.routes import OPERATIONS
from orchestrator.domain.entities import Job, Project
from orchestrator.jobs.journal import append_job, read_job
from orchestrator.platform.containment import ProjectRoot
from orchestrator.platform.settings import Settings
from orchestrator.platform.setup import STAGE_REGISTRY
from orchestrator.service.dependencies import create_project
from orchestrator.store.json_store import ProjectStore

from .conftest import TOKEN, TOKEN_HEADER
from .test_mcp_adapter import AppTransport, _rpc

_AUTH = {TOKEN_HEADER: TOKEN}
_FRAMES = 400
_BOUND_BYTES = 20_000


def _all_ready(_settings: Settings) -> dict[str, Any]:
    return {
        "stages": [
            {"stage": spec.stage_id, "status": "ready", "reason": "test"}
            for spec in STAGE_REGISTRY
        ]
    }


@pytest.fixture
def app(settings: Settings) -> FastAPI:
    return create_app(settings=settings, token=TOKEN, setup_status_provider=_all_ready)


@pytest.fixture
def server(client: TestClient) -> mcp.McpServer:
    return mcp.McpServer(AppTransport(client))


def _store(settings: Settings) -> ProjectStore:
    root = ProjectRoot(settings.project_root)
    root.make_dir("p1")
    store = ProjectStore(ProjectRoot(root.resolve("p1")))
    create_project(store, Project(project_id="p1", title="S5", output_profile="dvr-2005"))
    return store


def _tool(server: mcp.McpServer, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    response = server.handle(_rpc(
        "tools/call", request_id=3, params={"name": name, "arguments": arguments},
    ))
    assert response is not None and "result" in response, response
    return response["result"]


def _text_bytes(result: dict[str, Any]) -> int:
    return sum(
        len(block["text"].encode("utf-8"))
        for block in result["content"] if block.get("type") == "text"
    )


def _text(result: dict[str, Any]) -> str:
    return "\n".join(b["text"] for b in result["content"] if b.get("type") == "text")


def _heavy_result() -> dict[str, Any]:
    messages = {
        n: f"Camera sees no Location structure surface at frame {n}"
        for n in range(1, _FRAMES + 1)
    }
    return {
        "output_id": "out-heavy",
        "output_path": "renders/out-heavy/still.png",
        "warnings": [messages[n] for n in range(1, _FRAMES + 1)],
        "warning_details": [
            {"code": "camera_sees_no_structure", "message": messages[n], "frame": n}
            for n in range(1, _FRAMES + 1)
        ],
        "geometry_checks": [
            {
                "frame": n,
                "camera_position": [0.0, 0.0, 1.5],
                "visible_mesh_names": [f"Mesh{i}" for i in range(20)],
                "nearest_frustum_ray_hits": [{"distance_m": 1.0, "mesh": "Wall"}] * 12,
            }
            for n in range(1, _FRAMES + 1)
        ],
    }


def _seed_heavy(store: ProjectStore, job_id: str, job_type: str) -> None:
    result = _heavy_result()
    append_job(store._root, Job(
        job_id=job_id, type=job_type, state="completed", progress=1.0,
        current_phase="complete", created_at="2026-12-19T10:00:00Z",
        started_at="2026-12-19T10:00:01Z", finished_at="2026-12-19T10:00:05Z",
        warnings=result["warnings"], result=result,
    ))


@pytest.mark.parametrize("job_type", ["scene", "render_still"])
def test_wait_for_job_over_mcp_is_small_and_keeps_deduplicated_warning_counts(
    server: mcp.McpServer, settings: Settings, job_type: str,
) -> None:
    store = _store(settings)
    job_id = "aa" * 16
    _seed_heavy(store, job_id, job_type)

    result = _tool(server, "pipeline_wait_for_job", {"project_id": "p1", "job_id": job_id})

    assert not result.get("isError"), result
    assert _text_bytes(result) < _BOUND_BYTES
    text = _text(result)
    assert "camera_sees_no_structure" in text
    assert str(_FRAMES) in text  # the count of affected frames survives
    assert "out-heavy" in text
    # the 400 per-frame warning strings are collapsed, not repeated
    assert text.count("Camera sees no Location structure surface at frame") < 10
    assert "geometry_checks" not in text or '"geometry_checks": [' not in text


@pytest.mark.parametrize("job_type", ["scene", "render_still"])
def test_report_jobs_over_mcp_is_small_for_heavy_records(
    server: mcp.McpServer, settings: Settings, job_type: str,
) -> None:
    store = _store(settings)
    for index in range(3):
        _seed_heavy(store, f"{index:02x}" * 16, job_type)

    result = _tool(server, "pipeline_report_jobs", {"project_id": "p1"})

    assert not result.get("isError"), result
    assert _text_bytes(result) < _BOUND_BYTES
    assert "out-heavy" in _text(result)
    assert "geometry_checks" not in _text(result)
    selected = _tool(server, "pipeline_report_jobs", {
        "project_id": "p1", "job_id": f"{0:02x}" * 16,
    })
    assert not selected.get("isError"), selected
    assert "camera_sees_no_structure" in _text(selected)


def test_detail_flag_returns_full_per_frame_data_and_disk_record_is_untouched(
    server: mcp.McpServer, settings: Settings,
) -> None:
    store = _store(settings)
    job_id = "bb" * 16
    _seed_heavy(store, job_id, "scene")

    compact = _tool(server, "pipeline_wait_for_job", {"project_id": "p1", "job_id": job_id})
    full = _tool(
        server, "pipeline_wait_for_job", {"project_id": "p1", "job_id": job_id, "detail": True},
    )
    assert _text_bytes(full) > 10 * _text_bytes(compact)
    full_report = _tool(
        server, "pipeline_report_jobs", {"project_id": "p1", "job_id": job_id, "detail": True},
    )
    assert _text_bytes(full_report) > _BOUND_BYTES

    # Reading the compact view must not rewrite the stored record.
    stored = read_job(store._root, job_id)
    assert stored is not None
    assert len(stored["result"]["geometry_checks"]) == _FRAMES
    assert len(stored["result"]["warning_details"]) == _FRAMES


def test_report_jobs_without_filters_caps_orders_newest_first_and_pages(
    client: TestClient, settings: Settings,
) -> None:
    store = _store(settings)
    for index in range(130):
        append_job(store._root, Job(
            job_id=f"{index:032x}", type="location_build", state="completed",
            created_at=f"2026-12-19T{index // 60:02d}:{index % 60:02d}:00Z",
        ))

    first = client.get("/projects/p1/jobs", headers=_AUTH).json()
    assert len(first["jobs"]) == 20
    assert first["total"] == 130
    assert first["omitted"] == 110
    assert first["jobs"][0]["job_id"] == f"{129:032x}"  # newest first
    created = [row["created_at"] for row in first["jobs"]]
    assert created == sorted(created, reverse=True)

    second = client.get(
        "/projects/p1/jobs", params={"offset": first["next_offset"]}, headers=_AUTH,
    ).json()
    assert second["jobs"][0]["job_id"] == f"{109:032x}"
    ids = {row["job_id"] for row in first["jobs"]} | {row["job_id"] for row in second["jobs"]}
    assert len(ids) == 40  # pages do not overlap

    capped = client.get("/projects/p1/jobs", params={"limit": 100}, headers=_AUTH).json()
    assert len(capped["jobs"]) == 100
    over = client.get("/projects/p1/jobs", params={"limit": 101}, headers=_AUTH)
    assert over.status_code == 422 or len(over.json()["jobs"]) <= 100


def test_seven_character_prefix_is_not_accepted_as_a_prefix(
    client: TestClient, settings: Settings,
) -> None:
    store = _store(settings)
    job_id = "1234567" + "8" + "0" * 24
    append_job(store._root, Job(job_id=job_id, type="location_build", state="completed"))

    short = client.get("/projects/p1/jobs", params={"job_id": job_id[:7]}, headers=_AUTH)
    if short.status_code == 200:
        assert short.json()["jobs"] == []
    else:
        assert 400 <= short.status_code < 500
    waited = client.get(f"/projects/p1/jobs/{job_id[:7]}/wait", headers=_AUTH)
    assert 400 <= waited.status_code < 500
    assert waited.status_code != 409 or job_id not in waited.text

    ok = client.get("/projects/p1/jobs", params={"job_id": job_id[:8]}, headers=_AUTH)
    assert ok.status_code == 200
    assert [row["job_id"] for row in ok.json()["jobs"]] == [job_id]


def test_ambiguous_prefix_over_mcp_is_an_error_naming_every_match(
    server: mcp.McpServer, settings: Settings,
) -> None:
    store = _store(settings)
    ids = ["cafe0123" + "a" * 24, "cafe0123" + "b" * 24, "cafe0123" + "c" * 24]
    for job_id in ids:
        append_job(store._root, Job(job_id=job_id, type="location_build", state="completed"))

    result = _tool(server, "pipeline_wait_for_job", {"project_id": "p1", "job_id": "cafe0123"})
    assert result["isError"] is True
    text = _text(result)
    for job_id in ids:
        assert job_id in text


def test_job_tool_text_says_how_to_get_the_detail_and_about_prefixes() -> None:
    for name in ("wait_for_job", "report_jobs"):
        summary = next(op.summary for op in OPERATIONS if op.name == name)
        assert "detail" in summary, name
        assert "prefix" in summary.lower(), name
    report = next(op.summary for op in OPERATIONS if op.name == "report_jobs")
    assert "20" in report
    assert json.dumps(report)  # sanity: plain text
