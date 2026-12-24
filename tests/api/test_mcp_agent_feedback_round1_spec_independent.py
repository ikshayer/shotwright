"""Independent spec tests for the first fresh-agent MCP test fixes (items 1-8).

Written from the fix list only: read_reference tool, camera_position guidance, a retryable
"still running" answer for an unfinished location build, report_jobs filters, closed empty
payloads, removal of apply_typed_feedback, near-black location preview warnings, and the
draft_script "what is missing" note.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from orchestrator.api import manifest as manifest_module
from orchestrator.api import mcp
from orchestrator.api.app import create_app
from orchestrator.api.routes import OPERATIONS
from orchestrator.domain.entities import (
    CameraProfile,
    Episode,
    GenerationRun,
    Job,
    Location,
    Project,
    Shot,
)
from orchestrator.jobs.journal import append_job, read_job
from orchestrator.platform.containment import ProjectRoot
from orchestrator.platform.errors import JobError
from orchestrator.platform.settings import Settings
from orchestrator.platform.setup import STAGE_REGISTRY
from orchestrator.service.compose import compose_render_request, location_build_input_hashes
from orchestrator.service.dependencies import create_project
from orchestrator.service.runner import get_location_build_report
from orchestrator.store.json_store import ProjectStore
from tests.location_support import make_location, seed_structure_build

from .conftest import LOOPBACK_BASE, TOKEN, TOKEN_HEADER
from .test_mcp_adapter import AppTransport, _rpc
from .test_parity import _cli, _runner_and_command

_AUTH = {TOKEN_HEADER: TOKEN}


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


def _operation(name: str):
    return next(op for op in OPERATIONS if op.name == name)


def _new_store(settings: Settings, project_id: str = "p1") -> ProjectStore:
    root = ProjectRoot(settings.project_root)
    root.make_dir(project_id)
    store = ProjectStore(ProjectRoot(root.resolve(project_id)))
    create_project(
        store, Project(project_id=project_id, title="Round1", output_profile="dvr-2005"),
    )
    return store


# --- 1. read_reference ----------------------------------------------------------------


def _tools(server: mcp.McpServer) -> dict[str, dict[str, Any]]:
    response = server.handle(_rpc("tools/list"))
    assert response is not None and "result" in response, response
    return {tool["name"]: tool for tool in response["result"]["tools"]}


def _call(server: mcp.McpServer, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    response = server.handle(_rpc(
        "tools/call", request_id=7, params={"name": name, "arguments": arguments},
    ))
    assert response is not None and "result" in response, response
    return response["result"]


def _resource_text(server: mcp.McpServer, slug: str) -> str:
    response = server.handle(_rpc(
        "resources/read", params={"uri": mcp.RESOURCE_URI_PREFIX + slug},
    ))
    assert response is not None and "result" in response, response
    return response["result"]["contents"][0]["text"]


def test_read_reference_is_listed_read_only_and_names_every_reference(
    server: mcp.McpServer,
) -> None:
    tool = _tools(server).get("read_reference")
    assert tool is not None, "tools/list must expose read_reference"
    assert tool["annotations"]["readOnlyHint"] is True
    for resource in mcp.REFERENCE_RESOURCES:
        assert resource.slug in tool["description"]


def test_read_reference_returns_the_same_text_as_each_resource(
    server: mcp.McpServer,
) -> None:
    for resource in mcp.REFERENCE_RESOURCES:
        result = _call(server, "read_reference", {"name": resource.slug})
        assert not result.get("isError"), result
        assert result["content"][0]["type"] == "text"
        assert result["content"][0]["text"] == _resource_text(server, resource.slug)


def test_read_reference_unknown_name_errors_and_lists_valid_names(
    server: mcp.McpServer,
) -> None:
    result = _call(server, "read_reference", {"name": "no-such-reference"})
    assert result["isError"] is True
    message = result["content"][0]["text"]
    for resource in mcp.REFERENCE_RESOURCES:
        assert resource.slug in message


def test_read_reference_works_without_contacting_the_orchestrator() -> None:
    class Forbidden:
        def request(self, *args: Any, **kwargs: Any) -> mcp.HttpResponse:
            pytest.fail("read_reference must be served locally")

    result = _call(mcp.McpServer(Forbidden()), "read_reference", {"name": "location-scripts"})
    assert not result.get("isError"), result
    assert result["content"][0]["text"]


def test_server_instructions_say_references_are_available_through_read_reference(
    server: mcp.McpServer,
) -> None:
    response = server.handle(_rpc(
        "initialize", params={"protocolVersion": "2025-06-18", "capabilities": {}},
    ))
    assert response is not None
    assert "read_reference" in response["result"]["instructions"]


def test_resources_are_still_served(server: mcp.McpServer) -> None:
    response = server.handle(_rpc("resources/list"))
    assert response is not None and "result" in response
    uris = {item["uri"] for item in response["result"]["resources"]}
    assert uris == {mcp.RESOURCE_URI_PREFIX + r.slug for r in mcp.REFERENCE_RESOURCES}


# --- 2. camera_position guidance --------------------------------------------------------


@pytest.mark.parametrize("name", ["create_project", "propose_shots"])
def test_descriptions_explain_camera_position_before_build_scene(name: str) -> None:
    description = _operation(name).summary
    assert "camera_position" in description
    assert "[x, y, z]" in description
    assert "create_camera_profile" in description
    assert "revise_camera_profile" in description
    assert "build_scene" in description


def test_build_scene_missing_camera_error_names_both_tools_and_the_shape(
    settings: Settings,
) -> None:
    store = _new_store(settings)
    store.save(Episode(
        episode_id="ep1", project_id="p1", number=1, duration_target_sec=10,
    ), expected_version=0)
    store.create(make_location("loc1"))
    seed_structure_build(store, store.load(Location, "loc1"))
    store.create(Shot(
        shot_id="s1", episode_id="ep1", location_id="loc1", duration_sec=2,
        camera_profile="dvr-2005",
    ))
    assert store.load(CameraProfile, "dvr-2005").camera_position is None

    with pytest.raises(JobError) as caught:
        compose_render_request(
            store, shot_id="s1", episode_id="ep1", run_id="r1", mode="master",
        )
    message = str(caught.value)
    assert "camera_position" in message
    assert "create_camera_profile" in message
    assert "revise_camera_profile" in message
    assert "[x, y, z]" in message


# --- 3. get_location_build_report during a build ----------------------------------------


def _location_job(store: ProjectStore, state: str, run_id: str = "build-running-1") -> None:
    store.create(make_location("loc1"))
    append_job(store._root, Job(
        job_id="job-build-1", type="location_build", run_id=run_id,
        target_id="loc1", state=state,
    ))


def _report_url(run_id: str) -> str:
    return f"/projects/p1/locations/loc1/builds/{run_id}"


@pytest.mark.parametrize("state", ["queued", "running"])
def test_unfinished_build_report_is_a_retryable_still_running_answer(
    client: TestClient, settings: Settings, state: str,
) -> None:
    store = _new_store(settings)
    _location_job(store, state)

    response = client.get(_report_url("build-running-1"), headers=_AUTH)

    assert response.status_code == 409, response.text
    body = response.json()
    assert body["kind"] == "not_finished"
    assert body["retryable"] is True
    assert "still" in body["message"]
    assert state in body["message"]
    assert "build-running-1" in body["message"]
    assert "wait_for_job" in body["message"]
    assert "does not exist" not in body["message"]


def test_unknown_build_run_still_answers_404(
    client: TestClient, settings: Settings,
) -> None:
    store = _new_store(settings)
    _location_job(store, "running")

    response = client.get(_report_url("never-existed"), headers=_AUTH)

    assert response.status_code == 404, response.text


# --- 4. report_jobs filters -----------------------------------------------------------


def _jobs(client: TestClient, **params: Any) -> Any:
    response = client.get("/projects/p1/jobs", params=params, headers=_AUTH)
    assert response.status_code == 200, response.text
    return response.json()


def _job_rows(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, dict):
        for key in ("jobs", "records", "result"):
            if isinstance(payload.get(key), list):
                return payload[key]
        raise AssertionError(f"no job list in {payload}")
    return payload


@pytest.fixture
def three_jobs(client: TestClient, settings: Settings) -> None:
    store = _new_store(settings)
    for job_id, state, created_at in (
        ("job-a", "queued", "2026-12-18T10:00:00Z"),
        ("job-b", "running", "2026-12-18T11:00:00Z"),
        ("job-c", "queued", "2026-12-18T12:00:00Z"),
    ):
        append_job(store._root, Job(
            job_id=job_id, type="location_build", state=state, created_at=created_at,
        ))


def test_report_jobs_unfiltered_lists_every_job_sorted(
    client: TestClient, three_jobs: None,
) -> None:
    payload = _jobs(client)
    rows = _job_rows(payload)
    assert [row["job_id"] for row in rows] == ["job-c", "job-b", "job-a"]
    assert payload["total"] == 3
    assert payload["returned"] == 3
    assert payload["offset"] == 0
    assert payload["limit"] == 20
    assert payload["omitted"] == 0
    assert payload["next_offset"] is None


def test_report_jobs_filters_by_job_id(client: TestClient, three_jobs: None) -> None:
    rows = _job_rows(_jobs(client, job_id="job-b"))
    assert [row["job_id"] for row in rows] == ["job-b"]
    assert _job_rows(_jobs(client, job_id="job-missing")) == []


def test_report_jobs_filters_by_state(client: TestClient, three_jobs: None) -> None:
    rows = _job_rows(_jobs(client, state="queued"))
    assert [row["job_id"] for row in rows] == ["job-c", "job-a"]
    assert _job_rows(_jobs(client, state="failed")) == []


def test_report_jobs_combines_filters(client: TestClient, three_jobs: None) -> None:
    assert _job_rows(_jobs(client, job_id="job-a", state="running")) == []
    rows = _job_rows(_jobs(client, job_id="job-a", state="queued"))
    assert [row["job_id"] for row in rows] == ["job-a"]


def test_report_jobs_description_mentions_filters_and_job_id_from_202() -> None:
    description = _operation("report_jobs").summary
    assert "job_id" in description
    assert "state" in description
    assert "job_type" in description
    assert "slim" in description
    assert "202" in description
    # S11a: queued short jobs go first; submission order holds within each class.
    assert "queued short jobs" in description
    assert "submission order holds within each class" in description
    status_text = _operation("wait_for_job").summary
    assert "queued short jobs" in status_text
    assert "submission order holds within each class" in status_text


def test_report_jobs_tool_exposes_both_filters(app: FastAPI) -> None:
    tools = {t["name"]: t for t in manifest_module.build_manifest(app)["tools"]}
    properties = tools["report_jobs"]["input_schema"]["properties"]
    assert {"job_id", "state", "job_type", "detail", "limit", "offset"} <= set(properties)
    assert tools["report_jobs"]["input_schema"]["required"] == ["project_id"]


def test_wait_for_job_tool_exposes_detail_flag(app: FastAPI) -> None:
    tools = {t["name"]: t for t in manifest_module.build_manifest(app)["tools"]}
    properties = tools["wait_for_job"]["input_schema"]["properties"]
    assert "detail" in properties


@pytest.mark.parametrize("job_type", ["scene", "render", "export"])
def test_job_reports_are_compact_by_default_and_full_detail_is_opt_in(
    client: TestClient, settings: Settings, job_type: str,
) -> None:
    store = _new_store(settings)
    warning_12 = "Camera is inside solid geometry at frame 12"
    warning_13 = "Camera is inside solid geometry at frame 13"
    result = {
        "output_id": "out-123",
        "output_kind": job_type,
        "output_path": "renders/out-123/master.mp4",
        "warnings": [warning_12, warning_13],
        "warning_details": [
            {"code": "camera_inside_solid", "message": warning_12, "frame": 12},
            {"code": "camera_inside_solid", "message": warning_13, "frame": 13},
        ],
        "geometry_checks": [
            {"frame": frame, "nearest_frustum_ray_hits": [{"distance_m": 1.0}] * 9}
            for frame in range(1, 241)
        ],
        "placement_report": [
            {"object_name": f"Prop{index}", "world_bounds_m": {"min": [0, 0, 0], "max": [1, 1, 1]}}
            for index in range(80)
        ],
    }
    job_id = "compact-job-record"
    append_job(store._root, Job(
        job_id=job_id, type=job_type, state="completed", progress=1.0,
        attempts=2, required_vram_gb=2.5, required_ram_gb=3.0, required_disk_gb=1.25,
        run_id="run-compact", episode_id="episode-compact",
        shot_id="shot-compact", target_id="target-compact",
        current_phase="complete", created_at="2026-12-18T10:00:00Z",
        started_at="2026-12-18T10:00:01Z", finished_at="2026-12-18T10:00:04Z",
        warnings=[warning_12, warning_13], result=result,
    ))

    default_report = client.get("/projects/p1/jobs", headers=_AUTH)
    assert default_report.status_code == 200, default_report.text
    row = _job_rows(default_report.json())[0]
    assert row["state"] == "completed"
    assert row["progress"] == 1.0
    assert row["current_phase"] == "complete"
    assert row["elapsed_sec"] == pytest.approx(3.0, abs=0.01)
    assert row["output_ids"] == ["out-123"]
    assert row["output_path"] == "renders/out-123/master.mp4"
    assert row["error"] is None
    assert row["run_id"] == "run-compact"
    assert row["episode_id"] == "episode-compact"
    assert row["shot_id"] == "shot-compact"
    assert row["target_id"] == "target-compact"
    assert row["attempts"] == 2
    assert row["required_vram_gb"] == 2.5
    assert row["required_ram_gb"] == 3.0
    assert row["required_disk_gb"] == 1.25
    assert row["warnings_summary"] == {"camera_inside_solid": 2}
    assert {
        "job_id", "type", "state", "created_at", "started_at", "finished_at",
        "elapsed_sec", "progress", "current_phase", "error", "output_ids", "output_path",
        "run_id", "episode_id", "shot_id", "target_id", "queued_sec",
        "warnings_summary",
    } <= set(row)
    # One job_id query retains the prior compact detail, including warning summaries.
    selected_report = client.get(
        "/projects/p1/jobs", params={"job_id": job_id}, headers=_AUTH,
    )
    assert selected_report.status_code == 200, selected_report.text
    selected = _job_rows(selected_report.json())[0]
    assert selected["result"]["output_id"] == "out-123"
    assert selected["result"]["output_path"] == "renders/out-123/master.mp4"
    assert "geometry_checks" not in selected["result"]
    assert "placement_report" not in selected["result"]
    summary = selected["warnings_summary"]
    assert summary["total"] == 2
    assert summary["unique"] == 1
    warning = summary["items"][0]
    assert warning["code"] == "camera_inside_solid"
    assert warning["frame_count"] == 2
    assert warning["frame_range"] == [12, 13]
    assert len(default_report.text) < 10_000

    # Compact formatting is a presentation choice: the on-disk journal still owns the
    # per-frame records, and callers can request the complete result over the API.
    stored = read_job(store._root, job_id)
    assert stored is not None
    assert len(stored["result"]["geometry_checks"]) == 240
    detail_report = client.get(
        "/projects/p1/jobs", params={"detail": "true"}, headers=_AUTH,
    )
    assert detail_report.status_code == 200, detail_report.text
    detailed = _job_rows(detail_report.json())[0]
    assert len(detailed["result"]["geometry_checks"]) == 240
    assert len(detailed["result"]["placement_report"]) == 80

    default_wait = client.get(f"/projects/p1/jobs/{job_id}/wait", headers=_AUTH)
    assert default_wait.status_code == 200, default_wait.text
    assert "geometry_checks" not in default_wait.json()["result"]
    detailed_wait = client.get(
        f"/projects/p1/jobs/{job_id}/wait", params={"detail": "true"}, headers=_AUTH,
    )
    assert detailed_wait.status_code == 200, detailed_wait.text
    assert len(detailed_wait.json()["result"]["geometry_checks"]) == 240


def test_placement_report_duplicate_warning_counts_once_and_keeps_its_frame(
    client: TestClient, settings: Settings,
) -> None:
    store = _new_store(settings)
    detail_message = (
        "Placement 'desk' intersects 'wall' (measured minimum translation 0.1 m; "
        "move +X by >= 10.0 cm)"
    )
    placement_row_message = (
        "intersects 'wall' (measured minimum translation 0.1 m; move +X by >= 10.0 cm)"
    )
    append_job(store._root, Job(
        job_id="placement-warning",
        type="scene",
        state="completed",
        progress=1.0,
        warnings=[detail_message],
        result={
            "warnings": [detail_message],
            "warning_details": [{
                "code": "placement_intersection",
                "message": detail_message,
                "frame": 42,
                "object_name": "desk",
            }],
            "placement_report": [{
                "object_name": "desk",
                "frame": 42,
                "warnings": [placement_row_message],
            }],
        },
    ))

    response = client.get(
        "/projects/p1/jobs", params={"job_id": "placement-warning"}, headers=_AUTH,
    )
    assert response.status_code == 200, response.text
    row = _job_rows(response.json())[0]
    summary = row["warnings_summary"]
    assert summary["total"] == 1
    assert summary["unique"] == 1
    assert len(summary["items"]) == 1
    warning = summary["items"][0]
    assert warning["code"] == "placement_intersection"
    assert warning["frame_count"] == 1
    assert warning["first_frame"] == 42


def test_report_jobs_pages_newest_first_and_reports_omitted_count(
    client: TestClient, settings: Settings,
) -> None:
    store = _new_store(settings)
    for index in range(23):
        append_job(store._root, Job(
            job_id=f"{index:032x}", type="location_build", state="completed",
            created_at=f"2026-12-18T10:{index:02d}:00Z",
        ))

    first = _jobs(client)
    assert first["total"] == 23
    assert first["returned"] == 20
    assert first["offset"] == 0
    assert first["limit"] == 20
    assert first["omitted"] == 3
    assert first["next_offset"] == 20
    first_ids = [row["job_id"] for row in first["jobs"]]
    assert first_ids == [f"{index:032x}" for index in reversed(range(3, 23))]

    last = _jobs(client, offset=20, limit=20)
    assert last["total"] == 23
    assert last["returned"] == 3
    assert [row["job_id"] for row in last["jobs"]] == [
        f"{index:032x}" for index in reversed(range(3))
    ]


def test_report_jobs_orders_fractional_iso_timestamps_by_instant_across_offsets(
    client: TestClient, settings: Settings,
) -> None:
    store = _new_store(settings)
    stamps = (
        ("offset-latest", "2026-12-20T10:00:00.500-05:00"),
        ("utc-middle", "2026-12-20T15:00:00.250Z"),
        ("utc-oldest", "2026-12-20T14:59:59.750Z"),
    )
    for job_id, created_at in stamps:
        append_job(store._root, Job(
            job_id=job_id, type="location_build", state="completed", created_at=created_at,
        ))

    first = _jobs(client, limit=2)
    assert [row["job_id"] for row in first["jobs"]] == ["offset-latest", "utc-middle"]
    assert first["total"] == 3
    assert first["returned"] == 2
    assert first["next_offset"] == 2
    last = _jobs(client, limit=2, offset=2)
    assert [row["job_id"] for row in last["jobs"]] == ["utc-oldest"]


def test_report_and_wait_accept_unique_job_id_prefixes(
    client: TestClient, settings: Settings,
) -> None:
    store = _new_store(settings)
    exact_id = "12345678" + "0" * 24
    append_job(store._root, Job(
        job_id=exact_id, type="location_build", state="completed", progress=1.0,
    ))

    report = _jobs(client, job_id=exact_id[:8])
    assert report["total"] == 1
    assert report["jobs"][0]["job_id"] == exact_id
    waited = client.get(f"/projects/p1/jobs/{exact_id[:8]}/wait", headers=_AUTH)
    assert waited.status_code == 200, waited.text
    assert waited.json()["job_id"] == exact_id


def test_ambiguous_job_id_prefix_returns_all_matching_ids(
    client: TestClient, settings: Settings,
) -> None:
    store = _new_store(settings)
    first = "abcdef12" + "0" * 24
    second = "abcdef12" + "1" * 24
    for job_id in (first, second):
        append_job(store._root, Job(
            job_id=job_id, type="location_build", state="completed", progress=1.0,
        ))

    report = client.get(
        "/projects/p1/jobs", params={"job_id": "abcdef12"}, headers=_AUTH,
    )
    assert report.status_code == 409, report.text
    assert first in report.text and second in report.text

    waited = client.get("/projects/p1/jobs/abcdef12/wait", headers=_AUTH)
    assert waited.status_code == 409, waited.text
    assert first in waited.text and second in waited.text


# --- 5. payload-less operations --------------------------------------------------------

PAYLOAD_LESS = ("build_scene", "render_preview", "render_master", "degrade_media")
# S2a: the render operations also accept optional render options; the still-render
# options are explicit, the master ones follow the CameraProfile when omitted.
RENDER_OPTION_FIELDS = {
    "render_preview": {"width", "height", "display_aspect_ratio", "fps", "engine", "samples"},
    "render_master": {"width", "height", "display_aspect_ratio", "fps", "engine", "samples"},
}


def _op_url(name: str) -> str:
    return _operation(name).path.format(project_id="nope", episode_id="e", shot_id="s")


@pytest.mark.parametrize("name", PAYLOAD_LESS)
def test_payload_less_operation_rejects_unknown_fields(
    client: TestClient, name: str,
) -> None:
    response = client.post(_op_url(name), json={"shot_id": "s", "bogus": 1}, headers=_AUTH)
    assert response.status_code == 422, response.text


@pytest.mark.parametrize("name", PAYLOAD_LESS)
def test_payload_less_operation_accepts_an_empty_object(
    client: TestClient, name: str,
) -> None:
    # Validation passes; the project does not exist, so the answer is a plain 404.
    response = client.post(_op_url(name), json={}, headers=_AUTH)
    assert response.status_code == 404, response.text


@pytest.mark.parametrize("name", PAYLOAD_LESS)
def test_payload_less_operation_schema_is_closed_and_declares_only_honoured_fields(
    app: FastAPI, name: str,
) -> None:
    spec = app.openapi()
    body = spec["paths"][_operation(name).path]["post"]["requestBody"]
    schema = body["content"]["application/json"]["schema"]
    name_of_schema = schema["$ref"].rsplit("/", 1)[-1]
    definition = spec["components"]["schemas"][name_of_schema]
    properties = set(definition.get("properties", {}))
    expected = set(RESERVATION_FIELDS) | {"resources"}
    if name == "degrade_media":
        expected |= {"record_version", "shot_version", "request"}
    expected |= RENDER_OPTION_FIELDS.get(name, set())
    assert properties == expected
    assert definition["additionalProperties"] is False
    assert not definition.get("required")
    assert "not implemented" not in json.dumps(definition).lower()


RESERVATION_FIELDS = ("required_vram_gb", "required_ram_gb", "required_disk_gb")


@pytest.mark.parametrize("name", PAYLOAD_LESS)
def test_reservation_fields_are_accepted_by_the_schema(
    client: TestClient, name: str,
) -> None:
    for payload in (
        {"required_ram_gb": 8},
        {"resources": {"required_vram_gb": 4, "required_ram_gb": 8, "required_disk_gb": 1}},
        {"required_vram_gb": 0, "resources": {"required_disk_gb": 2.5}},
    ):
        response = client.post(_op_url(name), json=payload, headers=_AUTH)
        assert response.status_code == 404, (payload, response.text)


@pytest.mark.parametrize("name", PAYLOAD_LESS)
@pytest.mark.parametrize("field", RESERVATION_FIELDS)
def test_negative_reservation_is_rejected(
    client: TestClient, name: str, field: str,
) -> None:
    top = client.post(_op_url(name), json={field: -1}, headers=_AUTH)
    assert top.status_code == 422, top.text
    nested = client.post(_op_url(name), json={"resources": {field: -1}}, headers=_AUTH)
    assert nested.status_code == 422, nested.text


@pytest.mark.parametrize("name", PAYLOAD_LESS)
@pytest.mark.parametrize("literal", ["NaN", "Infinity", "-Infinity"])
def test_non_finite_reservation_is_rejected(
    client: TestClient, name: str, literal: str,
) -> None:
    for text in (
        '{"required_vram_gb": %s}' % literal,
        '{"resources": {"required_ram_gb": %s}}' % literal,
    ):
        response = client.post(
            _op_url(name), content=text,
            headers={**_AUTH, "Content-Type": "application/json"},
        )
        assert response.status_code == 422, (text, response.text)


@pytest.mark.parametrize("name", PAYLOAD_LESS)
def test_unknown_field_inside_resources_is_rejected(
    client: TestClient, name: str,
) -> None:
    response = client.post(
        _op_url(name), json={"resources": {"required_gpu_gb": 1}}, headers=_AUTH,
    )
    assert response.status_code == 422, response.text


@pytest.mark.parametrize("name", PAYLOAD_LESS)
def test_description_says_payload_is_optional_and_names_optional_fields(name: str) -> None:
    description = _operation(name).summary
    if name in RENDER_OPTION_FIELDS:
        # The render operations document their optional render options instead of the
        # reservation fields; master also says the payload is optional.
        for option in ("width", "height", "display_aspect_ratio", "fps"):
            assert option in description
        if name == "render_master":
            assert "payload is optional" in description.lower()
        return
    assert "payload is optional" in description.lower()
    assert "required_ram_gb" in description
    assert "resources" in description
    if name == "degrade_media":
        assert "record_version" in description
        assert "shot_version" in description


def test_degrade_media_rejects_a_mismatched_request_shot_id(
    client: TestClient, settings: Settings,
) -> None:
    store = _new_store(settings)
    store.save(Episode(
        episode_id="e", project_id="p1", number=1, duration_target_sec=10,
    ), expected_version=0)
    store.create(make_location("loc1"))
    store.create(Shot(
        shot_id="s", episode_id="e", location_id="loc1", duration_sec=2,
        camera_profile="dvr-2005",
    ))
    url = _op_url("degrade_media").replace("/nope/", "/p1/")
    response = client.post(
        url, json={"request": {"shot_id": "some-other-shot"}}, headers=_AUTH,
    )
    assert response.status_code in {400, 409, 422}, response.text
    assert "shot" in response.text.lower()


def test_degrade_media_accepts_matching_request_shot_id_in_schema(
    client: TestClient,
) -> None:
    response = client.post(
        _op_url("degrade_media"), json={"request": {"shot_id": "s", "shot_version": 1}},
        headers=_AUTH,
    )
    assert response.status_code == 404, response.text


def test_no_schema_still_claims_adapters_are_unimplemented(app: FastAPI) -> None:
    assert "adapters are not implemented yet" not in json.dumps(app.openapi())


def test_generate_media_schema_names_the_prompt_and_shot() -> None:
    description = _operation("generate_media").summary
    assert "prompt" in description
    assert "shot_id" in description


# --- 6. apply_typed_feedback is gone ---------------------------------------------------


def test_apply_typed_feedback_is_not_an_operation_route_tool_or_description(
    app: FastAPI,
) -> None:
    assert all(op.name != "apply_typed_feedback" for op in OPERATIONS)
    assert not any(
        "feedback" in getattr(route, "path", "").lower() for route in app.routes
    )
    tools = {t["name"] for t in manifest_module.build_manifest(app)["tools"]}
    assert "apply_typed_feedback" not in tools
    assert not any("apply_typed_feedback" in op.summary for op in OPERATIONS)


def test_apply_typed_feedback_is_not_a_cli_command() -> None:
    runner, command = _runner_and_command(_cli())
    result = runner.invoke(command, ["--help"])
    assert "build-scene" in result.output, result.output
    assert "apply-typed-feedback" not in result.output
    assert "apply_typed_feedback" not in result.output


def test_apply_typed_feedback_request_is_not_found(client: TestClient) -> None:
    response = client.post("/projects/p1/feedback", json={}, headers=_AUTH)
    assert response.status_code in {404, 405}


# --- 7. near-black location previews ---------------------------------------------------


def _png(gray: int) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), (gray, gray, gray)).save(buffer, format="PNG")
    return buffer.getvalue()


def _png_with_bright_window() -> bytes:
    buffer = io.BytesIO()
    image = Image.new("RGB", (8, 8), (0, 0, 0))
    for y in range(2):
        for x in range(4):
            image.putpixel((x, y), (255, 255, 255))
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _seed_build_with_preview(
    store: ProjectStore,
    gray: int,
    *,
    image_bytes: bytes | None = None,
    lights: list[dict[str, Any]] | None = None,
    log_text: str | None = None,
) -> str:
    run_id = f"build-preview-{gray}"
    store.create(make_location("loc1"))
    location = store.load(Location, "loc1")
    root = store._root
    prefix = f"generations/{run_id}"
    root.make_dir(prefix)
    log_path = f"{prefix}/blender.log"
    report_payload = {
        "success": True,
        "materials": [{"name": "Plaster"}],
        "lights": lights or [],
        "overall_bounds": {"min": [-3, -2, 0], "max": [3, 2, 2.7]},
        "previews": [{"path": f"{prefix}/previews/plan.png"}],
        "stdout_tail": "LOG_DUPLICATED_STDOUT_TOKEN",
        "stderr_tail": "LOG_DUPLICATED_STDERR_TOKEN",
    }
    files = {
        f"{prefix}/structure.blend": b"BLENDER-v500 fake structure",
        f"{prefix}/previews/plan.png": image_bytes or _png(gray),
        f"{prefix}/report.json": json.dumps(report_payload).encode(),
    }
    if log_text is not None:
        files[log_path] = log_text.encode("utf-8")
    (Path(root.resolve(prefix)) / "previews").mkdir(exist_ok=True)
    hashes = {}
    for path, data in files.items():
        root.write_bytes(path, data)
        hashes[path] = hashlib.sha256(data).hexdigest()
    store.save(GenerationRun(
        run_id=run_id, tool="blender_location_build", tool_version="test",
        invocation="location=loc1@1", output_paths=list(hashes), output_hashes=hashes,
        log_path=log_path if log_text is not None else None,
        status="completed", target_kind="location", target_id="loc1",
        input_hashes=location_build_input_hashes(store, location),
        target_version=location.version, completion_order=1,
    ), expected_version=0)
    return run_id


def _warnings(report: dict[str, Any]) -> list[str]:
    found = report.get("warnings") or []
    return [str(item) for item in found]


@pytest.mark.parametrize("gray", [0, 8])
def test_near_black_preview_produces_a_light_warning(settings: Settings, gray: int) -> None:
    store = _new_store(settings)
    run_id = _seed_build_with_preview(store, gray)

    report = get_location_build_report(store, location_id="loc1", run_id=run_id)

    warnings = _warnings(report)
    assert warnings, report
    assert any("light" in w.lower() or "world" in w.lower() for w in warnings)
    assert report["images"], "the preview must still be returned"


def test_normally_lit_preview_has_no_luminance_warning(settings: Settings) -> None:
    store = _new_store(settings)
    run_id = _seed_build_with_preview(store, 128)

    report = get_location_build_report(store, location_id="loc1", run_id=run_id)

    assert _warnings(report) == []
    assert base64.b64decode(report["images"][0]["data_base64"]) == _png(128)


def test_a_bright_window_does_not_hide_an_underexposed_view_with_authored_lights(
    settings: Settings,
) -> None:
    store = _new_store(settings)
    run_id = _seed_build_with_preview(
        store, 0, image_bytes=_png_with_bright_window(),
        lights=[{"name": "Ceiling lamp", "type": "POINT", "energy": 60.0}],
    )

    report = get_location_build_report(store, location_id="loc1", run_id=run_id)

    assert report["images"], "the preview image must remain available with a warning"
    warnings = " ".join(_warnings(report)).casefold()
    assert "underexposed" in warnings
    assert "light exists" in warnings or "lights exist" in warnings
    assert "ceiling lamp" in warnings and "60" in warnings
    preview = report["previews"][0]
    assert "median_luma" in preview or "near_black_fraction" in preview, (
        "per-view luminance statistics should explain the darkness warning"
    )


def test_location_report_hides_logs_by_default_and_returns_them_once_on_request(
    settings: Settings,
) -> None:
    store = _new_store(settings)
    full_log = "FULL_BLENDER_LOG_TOKEN\nrender finished\n"
    run_id = _seed_build_with_preview(store, 128, log_text=full_log)

    summary = get_location_build_report(store, location_id="loc1", run_id=run_id)
    assert "log_text" not in summary
    assert "stdout_tail" not in summary and "stderr_tail" not in summary
    assert "LOG_DUPLICATED_STDOUT_TOKEN" not in json.dumps(summary)
    assert "LOG_DUPLICATED_STDERR_TOKEN" not in json.dumps(summary)
    assert summary["success"] is True
    assert summary["previews"] and summary["images"]

    with_logs = get_location_build_report(
        store, location_id="loc1", run_id=run_id, include_logs=True,
    )
    assert json.dumps(full_log)[1:-1] in json.dumps(with_logs)  # JSON-escaped newlines
    assert json.dumps(with_logs).count("FULL_BLENDER_LOG_TOKEN") == 1
    assert "stdout_tail" not in with_logs and "stderr_tail" not in with_logs
    assert "LOG_DUPLICATED_STDOUT_TOKEN" not in json.dumps(with_logs)
    assert "LOG_DUPLICATED_STDERR_TOKEN" not in json.dumps(with_logs)


def test_location_scripts_reference_explains_preview_has_no_automatic_lighting() -> None:
    text = mcp._read_reference_text(
        next(r for r in mcp.REFERENCE_RESOURCES if r.slug == "location-scripts"),
    ).lower()
    assert "adds no automatic fill light" in text
    assert "add practical lights" in text
    assert "near-black" in text
    assert "16" in text


# --- 8. draft_script with only a logline -----------------------------------------------


def _find_notes(node: Any) -> list[str]:
    found: list[str] = []
    if isinstance(node, dict):
        for key, value in node.items():
            if "note" in key.lower() and isinstance(value, str):
                found.append(value)
            found.extend(_find_notes(value))
    elif isinstance(node, list):
        for item in node:
            found.extend(_find_notes(item))
    return found


def test_draft_script_with_only_a_logline_succeeds_and_names_what_is_missing(
    client: TestClient, settings: Settings,
) -> None:
    store = _new_store(settings)
    store.save(Episode(
        episode_id="ep1", project_id="p1", number=1, duration_target_sec=30,
    ), expected_version=0)

    response = client.post(
        "/projects/p1/episodes/ep1/scripts/draft",
        json={"script": {"script_id": "sc1", "episode_id": "ep1", "logline": "A door opens."}},
        headers=_AUTH,
    )

    assert response.status_code in {200, 201}, response.text
    notes = " ".join(_find_notes(response.json())).lower()
    assert notes, response.json()
    assert "beats" in notes
    assert "derive_script_scene_plan" in notes
    assert "scene" in notes
