"""Independent spec tests for the second fresh-agent MCP test fixes (items 1-11).

Written from the fix list only. Nothing here starts a real GPU worker, Blender or setup:
jobs are journal records or fake workers, the Vulkan probe reads synthetic
``--gpu-device help`` text, and the idle-shutdown server runs with a patched job probe.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import socket
import threading
import time
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image
from pydantic import ValidationError

from orchestrator.api import manifest as manifest_module, mcp
from orchestrator.api.app import _slim_job_list_row, create_app
from orchestrator.api.errors import ProjectStorageUnavailable
from orchestrator.api.routes import OPERATIONS
from orchestrator.domain.base import FramingStatus, ShotStatus
from orchestrator.domain.entities import (
    Asset,
    CameraProfile,
    Episode,
    GenerationRun,
    Job,
    Location,
    ModelGeometry,
    ModelFrame,
    Project,
    Review,
    Shot,
)
from orchestrator.jobs.journal import append_job, read_job
from orchestrator.platform import doctor as doctor_module
from orchestrator.platform.containment import ProjectRoot
from orchestrator.platform.errors import JobErrorKind
from orchestrator.platform.settings import Settings
from orchestrator.platform.setup import STAGE_REGISTRY
from orchestrator.service.approval import approve_shot
from orchestrator.service.compose import (
    compose_render_request,
    compose_scene_for_location,
    location_build_input_hashes,
)
from orchestrator.service.dependencies import create_project
from orchestrator.service.runner import JobRunner
from orchestrator.store.json_store import ProjectStore
from tests.jobs.test_queue import (  # noqa: F401  (autouse fixture: no long sleeps)
    _cap_sleep,
    build as build_queue,
    make_job,
    persisted,
)
from tests.location_support import DEFAULT_BOUNDS, make_location

from .conftest import LOOPBACK_BASE, TOKEN, TOKEN_HEADER
from .test_mcp_adapter import AppTransport, _rpc

_AUTH = {TOKEN_HEADER: TOKEN}
_REPO = Path(__file__).resolve().parents[2]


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


def _new_store(settings: Settings, project_id: str = "p1") -> ProjectStore:
    root = ProjectRoot(settings.project_root)
    root.make_dir(project_id)
    store = ProjectStore(ProjectRoot(root.resolve(project_id)))
    create_project(
        store, Project(project_id=project_id, title="Round2", output_profile="dvr-2005"),
    )
    return store


def _tools(server: mcp.McpServer) -> dict[str, dict[str, Any]]:
    response = server.handle(_rpc("tools/list"))
    assert response is not None and "result" in response, response
    return {tool["name"]: tool for tool in response["result"]["tools"]}


def _rows(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, dict):
        for key in ("jobs", "records", "result"):
            if isinstance(payload.get(key), list):
                return payload[key]
        raise AssertionError(f"no job list in {payload}")
    return payload


def _keys(node: Any) -> set[str]:
    found: set[str] = set()
    if isinstance(node, dict):
        for key, value in node.items():
            found.add(str(key))
            found |= _keys(value)
    elif isinstance(node, list):
        for item in node:
            found |= _keys(item)
    return found


def _values_for(node: Any, predicate) -> list[Any]:
    found: list[Any] = []
    if isinstance(node, dict):
        for key, value in node.items():
            if predicate(str(key)):
                found.append(value)
            found.extend(_values_for(value, predicate))
    elif isinstance(node, list):
        for item in node:
            found.extend(_values_for(item, predicate))
    return found


# --- 2. wait_for_job ------------------------------------------------------------------


def _wait_url(job_id: str, project_id: str = "p1") -> str:
    return f"/projects/{project_id}/jobs/{job_id}/wait"


def test_wait_for_job_is_a_registered_read_only_operation() -> None:
    operation = next((op for op in OPERATIONS if op.name == "wait_for_job"), None)
    assert operation is not None
    assert operation.method == "GET"
    assert not operation.mutating


def test_wait_for_job_is_an_mcp_tool_with_project_and_job_required(
    server: mcp.McpServer,
) -> None:
    tool = _tools(server).get(mcp.TOOL_PREFIX + "wait_for_job")
    assert tool is not None
    schema = tool["inputSchema"]
    assert {"project_id", "job_id"} <= set(schema.get("required", []))
    assert "timeout_sec" in schema["properties"]


def test_wait_for_job_timeout_default_is_60_and_max_300(app: FastAPI) -> None:
    spec = app.openapi()
    parameters = spec["paths"]["/projects/{project_id}/jobs/{job_id}/wait"]["get"]["parameters"]
    timeout = next(p for p in parameters if p["name"] == "timeout_sec")
    schema = timeout["schema"]
    assert schema.get("default") == 60
    assert "300" in json.dumps(timeout) or "300" in next(
        op.summary for op in OPERATIONS if op.name == "wait_for_job")


@pytest.mark.parametrize("value", ["301", "-1", "nan"])
def test_wait_for_job_rejects_out_of_range_timeouts(
    client: TestClient, settings: Settings, value: str,
) -> None:
    store = _new_store(settings)
    append_job(store._root, Job(job_id="j1", type="location_build", state="queued"))
    response = client.get(_wait_url("j1"), params={"timeout_sec": value}, headers=_AUTH)
    assert response.status_code == 422, response.text


def test_wait_for_job_returns_promptly_for_a_finished_job(
    client: TestClient, settings: Settings,
) -> None:
    store = _new_store(settings)
    append_job(store._root, Job(job_id="done", type="location_build", state="completed",
                                progress=1.0))
    started = time.monotonic()
    response = client.get(_wait_url("done"), params={"timeout_sec": 30}, headers=_AUTH)
    assert response.status_code == 200, response.text
    assert time.monotonic() - started < 5.0
    body = response.json()
    assert body["job_id"] == "done"
    assert body["state"] == "completed"
    assert body["timed_out"] is False


def test_wait_for_job_reports_timed_out_when_the_job_stays_unfinished(
    client: TestClient, settings: Settings,
) -> None:
    store = _new_store(settings)
    append_job(store._root, Job(job_id="slow", type="location_build", state="running"))
    started = time.monotonic()
    response = client.get(_wait_url("slow"), params={"timeout_sec": 1}, headers=_AUTH)
    elapsed = time.monotonic() - started
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["timed_out"] is True
    assert body["state"] == "running"
    assert 0.5 <= elapsed < 8.0


def test_wait_for_job_returns_when_the_job_finishes_during_the_wait(
    client: TestClient, settings: Settings,
) -> None:
    store = _new_store(settings)
    append_job(store._root, Job(job_id="soon", type="location_build", state="running"))

    def finish() -> None:
        time.sleep(0.4)
        append_job(store._root, Job(job_id="soon", type="location_build",
                                    state="completed", progress=1.0))

    threading.Thread(target=finish, daemon=True).start()
    started = time.monotonic()
    response = client.get(_wait_url("soon"), params={"timeout_sec": 30}, headers=_AUTH)
    assert response.status_code == 200, response.text
    assert time.monotonic() - started < 10.0
    assert response.json()["state"] == "completed"
    assert response.json()["timed_out"] is False


def test_wait_for_job_for_an_unknown_job_is_a_404(
    client: TestClient, settings: Settings,
) -> None:
    _new_store(settings)
    response = client.get(_wait_url("nope"), params={"timeout_sec": 1}, headers=_AUTH)
    assert response.status_code == 404, response.text


def test_waiting_does_not_block_other_requests(
    client: TestClient, settings: Settings,
) -> None:
    store = _new_store(settings)
    append_job(store._root, Job(job_id="slow", type="location_build", state="running"))
    results: dict[str, Any] = {}

    def waiter() -> None:
        results["wait"] = client.get(_wait_url("slow"), params={"timeout_sec": 4}, headers=_AUTH)

    thread = threading.Thread(target=waiter, daemon=True)
    thread.start()
    time.sleep(0.5)
    started = time.monotonic()
    other = client.get("/projects/p1/jobs", headers=_AUTH)
    other_elapsed = time.monotonic() - started
    thread.join(timeout=30)

    assert other.status_code == 200, other.text
    assert other_elapsed < 2.5, "a waiting request must not block other requests"
    assert results["wait"].json()["timed_out"] is True


def test_the_loopback_transport_allows_a_wait_to_outlast_its_per_call_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    transport = mcp.LoopbackTransport("http://127.0.0.1:1", TOKEN, timeout=5.0)
    seen: list[float] = []

    class _Response:
        status = 200
        headers = {"Content-Type": "application/json"}

        def __enter__(self) -> _Response:
            return self

        def __exit__(self, *_exc: object) -> None:
            return None

        def read(self) -> bytes:
            return b"{}"

    def fake_open(_request: object, timeout: float | None = None) -> _Response:
        seen.append(float(timeout))
        return _Response()

    monkeypatch.setattr(transport._opener, "open", fake_open)
    transport.request("GET", "/projects/p1/jobs/j1/wait", query=[("timeout_sec", "120")])
    transport.request("GET", "/projects/p1/jobs")
    assert seen[0] > 120.0
    assert seen[1] == 5.0


_POLL = re.compile(r"poll\w*\s+(?:pipeline_)?report_jobs", re.IGNORECASE)


def test_no_operation_still_says_to_poll_report_jobs() -> None:
    offenders = [op.name for op in OPERATIONS if _POLL.search(op.summary)]
    assert offenders == []


def test_asynchronous_tools_point_at_wait_for_job(server: mcp.McpServer) -> None:
    tools = _tools(server).values()
    assert not [t["name"] for t in tools if _POLL.search(t["description"])]
    asynchronous = [t for t in tools if "202" in t["description"]]
    assert asynchronous, "expected asynchronous tools in tools/list"
    for tool in asynchronous:
        assert "wait_for_job" in tool["description"], tool["name"]


# --- 3. job timing ---------------------------------------------------------------------

_ISO_UTC = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?(Z|\+00:00)$")


def _parse(stamp: str) -> datetime:
    return datetime.fromisoformat(stamp.replace("Z", "+00:00"))


def test_queue_stamps_created_started_and_finished_in_order(tmp_path: Path) -> None:
    env = build_queue(tmp_path)
    job = make_job()
    seen: dict[str, Any] = {}

    def work(j: Job) -> str:
        seen.update(persisted(env.root, j.job_id))
        return "artifact"

    env.queue.run(job, work)

    assert seen["created_at"] and seen["started_at"]
    assert seen["finished_at"] is None
    final = persisted(env.root, job.job_id)
    for key in ("created_at", "started_at", "finished_at"):
        assert _ISO_UTC.match(final[key]), (key, final[key])
    assert _parse(final["created_at"]) <= _parse(final["started_at"]) <= _parse(final["finished_at"])


def test_report_jobs_rows_carry_timestamps_and_elapsed_seconds(
    client: TestClient, settings: Settings,
) -> None:
    store = _new_store(settings)
    append_job(store._root, Job(
        job_id="timed", type="location_build", state="completed", progress=1.0,
        created_at="2026-12-17T10:00:00Z", started_at="2026-12-17T10:00:02Z",
        finished_at="2026-12-17T10:00:14.500Z",
    ))
    append_job(store._root, Job(job_id="waiting", type="location_build", state="queued"))

    rows = {row["job_id"]: row for row in _rows(
        client.get("/projects/p1/jobs", headers=_AUTH).json())}

    timed = rows["timed"]
    assert timed["created_at"] == "2026-12-17T10:00:00Z"
    assert timed["started_at"] == "2026-12-17T10:00:02Z"
    assert timed["finished_at"] == "2026-12-17T10:00:14.500Z"
    assert timed["elapsed_sec"] == pytest.approx(12.5, abs=0.01)
    waiting = rows["waiting"]
    assert {"elapsed_sec", "error"} <= set(waiting)
    # This queued seed has no source timestamps, so slim rows omit those null values.
    assert not {"created_at", "started_at", "finished_at"} & set(waiting)


def test_a_running_job_reports_growing_elapsed_seconds(
    client: TestClient, settings: Settings,
) -> None:
    store = _new_store(settings)
    started = datetime.utcnow().replace(microsecond=0)
    stamp = started.isoformat() + "Z"
    append_job(store._root, Job(
        job_id="live", type="location_build", state="running",
        created_at=stamp, started_at=stamp,
    ))
    first = _rows(client.get("/projects/p1/jobs", headers=_AUTH).json())[0]["elapsed_sec"]
    # Wait on the clock the elapsed time is measured with: a CI machine can adjust it.
    read_at, limit = datetime.utcnow(), time.monotonic() + 30
    while (datetime.utcnow() - read_at).total_seconds() < 0.6 and time.monotonic() < limit:
        time.sleep(0.05)
    second = _rows(client.get("/projects/p1/jobs", headers=_AUTH).json())[0]["elapsed_sec"]
    assert _slim_job_list_row({"elapsed_sec": 0.74})["elapsed_sec"] == 0.74
    assert second > first >= 0


def test_wait_for_job_record_has_the_same_timing_fields(
    client: TestClient, settings: Settings,
) -> None:
    store = _new_store(settings)
    append_job(store._root, Job(
        job_id="t", type="location_build", state="completed", progress=1.0,
        created_at="2026-12-17T10:00:00Z", started_at="2026-12-17T10:00:01Z",
        finished_at="2026-12-17T10:00:03Z",
    ))
    body = client.get(_wait_url("t"), headers=_AUTH).json()
    assert body["elapsed_sec"] == pytest.approx(2.0, abs=0.01)
    assert body["finished_at"] == "2026-12-17T10:00:03Z"


@pytest.mark.parametrize("job_id", ["deadbeef", "f" * 32])
def test_wait_for_job_exact_retained_id_survives_unavailable_storage_lookup(
    client: TestClient,
    settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
    job_id: str,
) -> None:
    _new_store(settings)
    context = client.app.state.context
    runner = context.job_runner
    runner._failed_unpersisted[("p1", job_id)] = Job(
        job_id=job_id,
        type="scene",
        state="failed",
        error_kind=JobErrorKind.INTERNAL.value,
        error_message="retained unpersisted failure",
    )

    def unavailable(_project_id: str) -> ProjectStore:
        raise OSError("project store lookup is unavailable")

    monkeypatch.setattr(runner, "store_for", unavailable)
    monkeypatch.setattr(
        context,
        "_project_root",
        lambda _project_id: (_ for _ in ()).throw(
            ProjectStorageUnavailable("project root lookup is unavailable")
        ),
    )
    response = client.get(f"/projects/p1/jobs/{job_id}/wait", headers=_AUTH)

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["job_id"] == job_id
    assert body["state"] == "failed"
    assert body["error_message"] == "retained unpersisted failure"


# --- 4. progress -----------------------------------------------------------------------


def test_a_running_job_persists_intermediate_progress(tmp_path: Path) -> None:
    env = build_queue(tmp_path)
    job = make_job(job_id="prog")
    advanced = threading.Event()
    release = threading.Event()
    observed: list[float] = []

    def work(j: Job) -> str:
        time.sleep(0.3)  # real work comes before the first progress step
        j.progress = 0.5
        advanced.set()
        release.wait(timeout=10)
        return "artifact"

    runner = threading.Thread(target=lambda: env.queue.run(job, work), daemon=True)
    runner.start()
    assert advanced.wait(timeout=10)
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        record = read_job(env.root, "prog")  # the public reader a real client sees
        assert record is not None, "the running job has no persisted journal"
        observed.append(float(record["progress"]))
        if record["progress"] >= 0.5:
            break
        time.sleep(0.02)
    release.set()
    runner.join(timeout=15)

    assert max(observed) >= 0.5, "intermediate progress was never visible while running"


# --- 5. smaller outputs ----------------------------------------------------------------


def _png(gray: int) -> bytes:
    import io

    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), (gray, gray, gray)).save(buffer, format="PNG")
    return buffer.getvalue()


OBJECT_COUNT = 120


def _seed_build(store: ProjectStore, run_id: str = "build-round2") -> str:
    store.create(make_location("loc1"))
    location = store.load(Location, "loc1")
    root = store._root
    prefix = f"generations/{run_id}"
    root.make_dir(prefix)
    (Path(root.resolve(prefix)) / "previews").mkdir(exist_ok=True)
    files = {
        f"{prefix}/structure.blend": b"BLENDER-v500 fake structure",
        f"{prefix}/previews/plan.png": _png(128),
        f"{prefix}/previews/corner.png": _png(140),
        f"{prefix}/report.json": json.dumps({
            "success": True,
            "materials": [{"name": "Plaster"}],
            "objects": [{"name": f"Obj{i:03d}", "kind": "box"} for i in range(OBJECT_COUNT)],
            "lights": [{"name": "Lamp"}],
            "overall_bounds": {"min": [-3, -2, 0], "max": [3, 2, 2.7]},
            "warnings": ["a seeded warning"],
            "previews": [
                {"path": f"{prefix}/previews/plan.png"},
                {"path": f"{prefix}/previews/corner.png"},
            ],
        }).encode(),
    }
    hashes = {}
    for path, data in files.items():
        root.write_bytes(path, data)
        hashes[path] = hashlib.sha256(data).hexdigest()
    store.save(GenerationRun(
        run_id=run_id, tool="blender_location_build", tool_version="test",
        invocation="location=loc1@1", output_paths=list(hashes), output_hashes=hashes,
        status="completed", target_kind="location", target_id="loc1",
        input_hashes=location_build_input_hashes(store, location),
        target_version=location.version, completion_order=1,
    ), expected_version=0)
    return run_id


def _report(client: TestClient, run_id: str, **params: Any) -> Any:
    return client.get(f"/projects/p1/locations/loc1/builds/{run_id}", params=params,
                      headers=_AUTH)


def test_location_report_summary_keeps_previews_and_omits_objects(
    client: TestClient, settings: Settings,
) -> None:
    run_id = _seed_build(_new_store(settings))
    response = _report(client, run_id)
    assert response.status_code == 200, response.text
    body = response.json()
    assert len(body["images"]) == 2
    assert len(body["previews"]) == 2
    assert not body.get("objects")
    assert "Obj000" not in response.text
    assert body["warnings"] == ["a seeded warning"]
    assert body["overall_bounds"]["max"] == [3, 2, 2.7]


def test_location_report_objects_detail_is_paginated_and_keeps_previews(
    client: TestClient, settings: Settings,
) -> None:
    run_id = _seed_build(_new_store(settings))

    first = _report(client, run_id, detail="objects")
    assert first.status_code == 200, first.text
    objects = first.json()["objects"]
    assert 0 < len(objects) < OBJECT_COUNT, "a long object list must be paginated"
    assert objects[0]["name"] == "Obj000"
    assert len(first.json()["images"]) == 2

    page = _report(client, run_id, detail="objects", objects_offset=100, objects_limit=30)
    assert page.status_code == 200, page.text
    names = [item["name"] for item in page.json()["objects"]]
    assert names == [f"Obj{i:03d}" for i in range(100, OBJECT_COUNT)]
    assert len(page.json()["images"]) == 2


@pytest.mark.parametrize("params", [
    {"detail": "everything"}, {"detail": "objects", "objects_limit": 0},
    {"detail": "objects", "objects_limit": 100000}, {"detail": "objects", "objects_offset": -1},
])
def test_location_report_rejects_bad_detail_arguments(
    client: TestClient, settings: Settings, params: dict[str, Any],
) -> None:
    run_id = _seed_build(_new_store(settings))
    assert _report(client, run_id, **params).status_code == 422


_SCRIPT = "import bpy\nbpy.ops.mesh.primitive_cube_add(size=2)\n# " + "x" * 3000 + "\n"


def _location_body(location_id: str = "hall", script: str = _SCRIPT) -> dict[str, Any]:
    return {"location": {"location_id": location_id, "build_script": script}}


def _save_model_asset(
    store: ProjectStore,
    asset_id: str,
    *,
    nominal_dimensions: tuple[float, float, float] | None = None,
    model_geometry_dimensions: tuple[float, float, float] | None = None,
) -> None:
    relative = f"assets/models/{asset_id}/model.glb"
    data = f"fake glb bytes for {asset_id}".encode()
    store._root.write_bytes(relative, data)
    frame = None
    if nominal_dimensions is not None:
        frame = ModelFrame(
            front_yaw_deg=0,
            nominal_dimensions_m=nominal_dimensions,
            turntable_run_id=f"turntable-{asset_id}",
            sheet_sha256="a" * 64,
            source_run_id=f"run-{asset_id}",
            source_reference_asset_id=f"ref-{asset_id}",
        )
    geometry = None
    if model_geometry_dimensions is not None:
        geometry = ModelGeometry(
            bounds_min_m=(0.0, 0.0, 0.0),
            bounds_max_m=model_geometry_dimensions,
            dimensions_m=model_geometry_dimensions,
        )
    store.save(Asset(
        asset_id=asset_id,
        type="model",
        generated=True,
        license="CC0-1.0",
        file_path=relative,
        checksum=hashlib.sha256(data).hexdigest(),
        model_frame=frame,
        model_geometry=geometry,
    ), expected_version=0)


def _create_hall(
    client: TestClient,
    *,
    placements: list[dict[str, Any]] | None = None,
    structure_asset_ids: list[str] | None = None,
    script: str = _SCRIPT,
) -> Any:
    location: dict[str, Any] = {"location_id": "hall", "build_script": script}
    if placements is not None:
        location["placements"] = placements
    if structure_asset_ids is not None:
        location["structure_asset_ids"] = structure_asset_ids
    return client.post(
        "/projects/p1/locations/hall", headers=_AUTH, json={"location": location},
    )


def _approve_shot_in_hall(store: ProjectStore) -> Shot:
    store.save(Episode(
        episode_id="hall-episode", project_id="p1", number=1, duration_target_sec=20,
    ), expected_version=0)
    shot_id = "hall-shot"
    shot = Shot(
        shot_id=shot_id,
        episode_id="hall-episode",
        location_id="hall",
        dependencies=["hall"],
        camera_profile="dvr-2005",
        duration_sec=4.0,
    )
    store.create(shot)
    for status in (ShotStatus.PLANNED, ShotStatus.BLOCKING, ShotStatus.BUILDING, ShotStatus.REVIEW):
        changes: dict[str, Any] = {"status": status}
        if status is ShotStatus.BUILDING:
            changes["framing_status"] = FramingStatus.APPROVED
        shot = shot.model_copy(update=changes)
        store.update(
            shot,
            expected_version=store.load_with_version(
                Shot, shot_id, episode_id="hall-episode",
            )[1],
        )
    shot = store.load(Shot, shot_id, episode_id="hall-episode")
    store.save(Review(
        review_id="review-hall-shot",
        target_id=shot_id,
        target_version=shot.version,
        target_kind="shot",
        episode_id="hall-episode",
        actor="creator",
        created_at=datetime.now(UTC),
        approval_state=ShotStatus.APPROVED,
    ), expected_version=0)
    return approve_shot(
        store,
        shot_id,
        episode_id="hall-episode",
        review_id="review-hall-shot",
        expected_version=store.load_with_version(
            Shot, shot_id, episode_id="hall-episode",
        )[1],
    )


def test_create_location_does_not_echo_the_build_script(
    client: TestClient, settings: Settings,
) -> None:
    store = _new_store(settings)
    response = client.post("/projects/p1/locations/hall", json=_location_body(), headers=_AUTH)
    assert response.status_code == 200, response.text
    assert "build_script" not in _keys(response.json())
    assert "x" * 200 not in response.text
    fingerprints = _values_for(response.json(), lambda key: "fingerprint" in key.casefold())
    assert len(fingerprints) == 1 and isinstance(fingerprints[0], str), response.json()
    assert 8 <= len(fingerprints[0]) <= 16
    full_hash = hashlib.sha256(_SCRIPT.encode()).hexdigest()
    assert full_hash.startswith(fingerprints[0])
    assert full_hash not in response.text
    assert str(len(_SCRIPT)) in {str(v) for v in _values_for(
        response.json(), lambda k: "length" in k.lower())}
    assert store.load(Location, "hall").build_script == _SCRIPT


def test_revise_location_does_not_echo_the_build_script_and_stores_it(
    client: TestClient, settings: Settings,
) -> None:
    store = _new_store(settings)
    client.post("/projects/p1/locations/hall", json=_location_body(), headers=_AUTH)
    new_script = _SCRIPT + "# revised\n"

    response = client.post("/projects/p1/locations/hall/revise", headers=_AUTH, json={
        "expected_version": 1, "changes": {"build_script": new_script},
    })

    assert response.status_code == 200, response.text
    assert "build_script" not in _keys(response.json())
    assert "x" * 200 not in response.text
    fingerprints = _values_for(
        response.json(), lambda key: "fingerprint" in key.casefold(),
    )
    assert len(fingerprints) == 1 and isinstance(fingerprints[0], str), response.json()
    fingerprint = fingerprints[0]
    assert 8 <= len(fingerprint) <= 16, f"script fingerprint should be short: {fingerprint!r}"
    assert hashlib.sha256(new_script.encode()).hexdigest().startswith(fingerprint)
    assert hashlib.sha256(new_script.encode()).hexdigest() not in response.text
    assert store.load(Location, "hall").build_script == new_script


def test_revise_location_applies_exact_script_text_replacements_and_returns_a_fingerprint(
    client: TestClient, settings: Settings,
) -> None:
    store = _new_store(settings)
    client.post("/projects/p1/locations/hall", json=_location_body(), headers=_AUTH)
    expected_script = _SCRIPT.replace("size=2", "size=3", 1)

    response = client.post("/projects/p1/locations/hall/revise", headers=_AUTH, json={
        "expected_version": 1,
        "script_patch": [{"old_text": "size=2", "new_text": "size=3"}],
    })

    assert response.status_code == 200, response.text
    revised = store.load(Location, "hall")
    assert revised.build_script == expected_script
    assert (revised.version, revised.supersedes) == (2, 1)
    assert "build_script" not in _keys(response.json())
    fingerprints = _values_for(response.json(), lambda key: "fingerprint" in key.casefold())
    assert len(fingerprints) == 1
    assert 8 <= len(fingerprints[0]) <= 16
    assert hashlib.sha256(expected_script.encode()).hexdigest().startswith(fingerprints[0])
    assert "x" * 200 not in response.text


@pytest.mark.parametrize("script_patch", [
    [{"old_text": "not present in this script", "new_text": "changed"}],
    [{"old_text": "x", "new_text": "changed"}],
    [
        {"old_text": "size=2", "new_text": "size=3"},
        {"old_text": "not present in this script", "new_text": "changed"},
    ],
])
def test_revise_location_rejects_missing_or_ambiguous_script_patch_without_mutation(
    client: TestClient, settings: Settings, script_patch: list[dict[str, str]],
) -> None:
    store = _new_store(settings)
    client.post("/projects/p1/locations/hall", json=_location_body(), headers=_AUTH)
    before = store.load(Location, "hall")

    response = client.post("/projects/p1/locations/hall/revise", headers=_AUTH, json={
        "expected_version": 1,
        "script_patch": script_patch,
    })

    assert 400 <= response.status_code < 500, response.text
    after = store.load(Location, "hall")
    assert after.build_script == before.build_script
    assert (after.version, after.supersedes) == (before.version, before.supersedes)


def test_report_jobs_omits_tracebacks_unless_asked(
    client: TestClient, settings: Settings,
) -> None:
    store = _new_store(settings)
    trace = "Traceback (most recent call last):\n  File \"C:\\srv\\secret\\worker.py\", line 3"
    append_job(store._root, Job(
        job_id="bad", type="location_build", state="failed",
        error_kind="out_of_memory", error_message="ran out of memory",
        error_traceback=trace,
    ))

    default = client.get("/projects/p1/jobs", headers=_AUTH)
    row = _rows(default.json())[0]
    assert "Traceback" not in default.text
    assert "secret" not in default.text
    assert row["error"] == {
        "error_kind": "out_of_memory",
        "message": "ran out of memory",
    }
    assert row["error_kind"] == "out_of_memory"
    assert row["error_message"] == "ran out of memory"

    asked = client.get(
        "/projects/p1/jobs",
        params={"job_id": "bad", "include_traceback": "true"},
        headers=_AUTH,
    )
    assert "Traceback" in asked.text

    waited = client.get(_wait_url("bad"), headers=_AUTH)
    assert "Traceback" not in waited.text
    assert waited.json()["error_kind"] == "out_of_memory"
    asked_wait = client.get(_wait_url("bad"), params={"include_traceback": "true"}, headers=_AUTH)
    assert "Traceback" in asked_wait.text


# --- 6. camera_target ------------------------------------------------------------------


def _camera(**fields: Any) -> CameraProfile:
    return CameraProfile(camera_id="cam", profile_name="p", camera_mode="non_cctv", **fields)


def test_camera_target_accepts_a_point_distinct_from_the_position() -> None:
    profile = _camera(camera_position=(0, -4, 1.5), camera_target=(0, 0, 1.2))
    assert profile.camera_target == (0, 0, 1.2)


def test_camera_target_equal_to_position_is_rejected() -> None:
    with pytest.raises(ValidationError):
        _camera(camera_position=(1.0, 2.0, 1.5), camera_target=(1.0, 2.0, 1.5))


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_camera_target_must_be_finite(bad: float) -> None:
    with pytest.raises(ValidationError):
        _camera(camera_position=(0, 0, 1), camera_target=(0, bad, 1))


def test_a_stored_profile_without_camera_target_loads_unchanged() -> None:
    stored = _camera(camera_position=(0, -4, 1.5)).model_dump(mode="json")
    stored.pop("camera_target", None)
    loaded = CameraProfile.model_validate(stored)
    assert loaded.camera_target is None
    assert loaded.camera_position == (0, -4, 1.5)


def test_camera_target_is_described_with_the_centre_of_bounds_default() -> None:
    description = CameraProfile.model_json_schema()["properties"]["camera_target"]["description"]
    assert "centre" in description.lower() or "center" in description.lower()


def test_camera_profile_tool_descriptions_mention_camera_target() -> None:
    for name in ("create_camera_profile", "revise_camera_profile"):
        summary = next(op.summary for op in OPERATIONS if op.name == name)
        assert "camera_target" in summary, name


def test_scene_aims_at_the_target_when_set_and_the_bounds_centre_otherwise() -> None:
    location = make_location("loc-test")
    aimed = compose_scene_for_location(
        location, bounds=DEFAULT_BOUNDS, camera_target=(1.0, 0.5, 1.1))
    default = compose_scene_for_location(location, bounds=DEFAULT_BOUNDS)
    assert aimed.camera_target == (1.0, 0.5, 1.1)
    assert default.camera_target == (0.0, 0.0, 1.35)


def test_compose_render_request_uses_the_profile_camera_target(tmp_path: Path) -> None:
    from tests.service.test_compose import _store_with_shot

    store, shot, _token = _store_with_shot(tmp_path, create_camera_profile=False)
    store.create(CameraProfile(
        camera_id="cam-profile-1", profile_name="Fixture", camera_mode="cctv",
        field_of_view_mm=21.25, camera_position=(0.0, -4.0, 1.5), camera_target=(1.0, 0.5, 1.1),
    ))
    request = compose_render_request(
        store, shot_id=shot.shot_id, episode_id=shot.episode_id, run_id="run-aaaa", mode="master")
    assert tuple(request.scene.camera_target) == (1.0, 0.5, 1.1)


# --- 7. camera_motion ------------------------------------------------------------------


def _shot(**fields: Any) -> Shot:
    return Shot(shot_id="s", episode_id="e", location_id="loc", duration_sec=2,
                camera_profile="dvr-2005", **fields)


def test_camera_motion_rejects_an_invented_value_and_lists_the_allowed_ones() -> None:
    with pytest.raises(ValidationError) as caught:
        _shot(camera_motion="handheld_walk")
    message = str(caught.value)
    assert "locked" in message
    assert "handheld" in message
    assert "handheld_walk" in message


@pytest.mark.parametrize("value", ["locked", "handheld", None])
def test_camera_motion_accepts_the_supported_values_and_none(value: str | None) -> None:
    assert _shot(camera_motion=value).camera_motion == value


def test_shot_schema_lists_the_camera_motion_values() -> None:
    description = json.dumps(Shot.model_json_schema()["properties"]["camera_motion"])
    assert "locked" in description and "handheld" in description


def test_propose_shots_rejects_an_invented_camera_motion_and_lists_the_allowed_ones(
    client: TestClient, settings: Settings,
) -> None:
    store = _new_store(settings)
    store.save(Episode(episode_id="e", project_id="p1", number=1, duration_target_sec=30),
               expected_version=0)
    response = client.post("/projects/p1/episodes/e/shots/propose", headers=_AUTH, json={
        "shots": [{"shot_id": "s", "episode_id": "e", "location_id": "loc", "duration_sec": 2,
                   "camera_profile": "dvr-2005", "camera_motion": "handheld_walk"}],
    })
    assert response.status_code == 422, response.text
    assert "locked" in response.text and "handheld" in response.text


# --- 8. revise_location ----------------------------------------------------------------


def test_revise_location_derives_version_and_supersedes(
    client: TestClient, settings: Settings,
) -> None:
    store = _new_store(settings)
    client.post("/projects/p1/locations/hall", json=_location_body(), headers=_AUTH)

    response = client.post("/projects/p1/locations/hall/revise", headers=_AUTH, json={
        "expected_version": 1,
        "location": {"location_id": "hall", "build_script": _SCRIPT + "# v2\n"},
    })

    assert response.status_code == 200, response.text
    revised = store.load(Location, "hall")
    assert revised.version == 2
    assert revised.supersedes == 1


def test_revise_location_accepts_a_partial_change_and_keeps_the_rest(
    client: TestClient, settings: Settings,
) -> None:
    store = _new_store(settings)
    client.post("/projects/p1/locations/hall", json=_location_body(), headers=_AUTH)

    response = client.post("/projects/p1/locations/hall/revise", headers=_AUTH, json={
        "expected_version": 1, "changes": {"camera_rigs": ["rig-a"]},
    })

    assert response.status_code == 200, response.text
    revised = store.load(Location, "hall")
    assert revised.camera_rigs == ["rig-a"]
    assert revised.build_script == _SCRIPT
    assert (revised.version, revised.supersedes) == (2, 1)


def test_revise_location_with_a_stale_expected_version_is_a_conflict(
    client: TestClient, settings: Settings,
) -> None:
    _new_store(settings)
    client.post("/projects/p1/locations/hall", json=_location_body(), headers=_AUTH)
    body = {"expected_version": 1, "changes": {"camera_rigs": ["rig-a"]}}
    assert client.post("/projects/p1/locations/hall/revise", headers=_AUTH,
                       json=body).status_code == 200
    assert client.post("/projects/p1/locations/hall/revise", headers=_AUTH,
                       json=body).status_code == 409


def test_revise_location_refuses_an_empty_revision(
    client: TestClient, settings: Settings,
) -> None:
    _new_store(settings)
    client.post("/projects/p1/locations/hall", json=_location_body(), headers=_AUTH)
    response = client.post("/projects/p1/locations/hall/revise", headers=_AUTH,
                           json={"expected_version": 1})
    assert response.status_code == 422


def test_get_location_returns_compact_head_and_script_on_request(
    client: TestClient, settings: Settings,
) -> None:
    store = _new_store(settings)
    _save_model_asset(store, "structure")
    script = _SCRIPT + "# LIGHT DEFINITION: stair-bulb\n"
    placements = [{
        "asset_id": "structure",
        "position": [1.0, 2.0, 0.0],
        "dimensions": [0.4, 0.5, 0.6],
    }]
    created = _create_hall(
        client, placements=placements, structure_asset_ids=["structure"], script=script,
    )
    assert created.status_code == 200, created.text

    compact = client.get("/projects/p1/locations/hall", headers=_AUTH)
    assert compact.status_code == 200, compact.text
    body = compact.json()
    assert body["location_id"] == "hall"
    assert body["version"] == 1
    assert len(body["placements"]) == 1
    assert body["placements"][0]["asset_id"] == placements[0]["asset_id"]
    assert body["placements"][0]["position"] == placements[0]["position"]
    assert body["placements"][0]["dimensions"] == placements[0]["dimensions"]
    assert body["structure_asset_ids"] == ["structure"]
    assert "build_script" not in body
    assert body["build_script_sha256"] == hashlib.sha256(script.encode()).hexdigest()
    assert body["build_script_length"] == len(script)
    source_path, separator, pointer = body["build_script_path"].partition("#")
    assert separator == "#"
    assert source_path == "locations/hall/v0001.json"
    assert pointer == "/build_script"
    source_record = json.loads(Path(store._root.resolve(source_path)).read_text(encoding="utf-8"))
    assert source_record["build_script"] == script
    assert hashlib.sha256(source_record["build_script"].encode()).hexdigest() == body[
        "build_script_sha256"
    ]

    detailed = client.get(
        "/projects/p1/locations/hall", params={"include_script": "true"}, headers=_AUTH,
    )
    assert detailed.status_code == 200, detailed.text
    assert detailed.json()["build_script"] == script
    assert "LIGHT DEFINITION: stair-bulb" in detailed.text
    assert hashlib.sha256(store.load(Location, "hall").build_script.encode()).hexdigest() == body[
        "build_script_sha256"
    ]


def test_revise_location_edits_adds_and_removes_placements_without_resending_the_list(
    client: TestClient, settings: Settings,
) -> None:
    store = _new_store(settings)
    _save_model_asset(store, "prop-old")
    _save_model_asset(store, "prop-replacement")
    _save_model_asset(store, "prop-new", nominal_dimensions=(1.25, 0.75, 0.5))
    _save_model_asset(
        store, "prop-new-geometry", model_geometry_dimensions=(0.8, 0.45, 0.6),
    )
    original = [
        {
            "asset_id": "prop-old", "position": [0, 0, 0],
            "dimensions": [0.4, 0.5, 0.6], "weathering": {"dust": 0.25},
        },
        {
            "asset_id": "prop-old", "position": [1, 0, 0],
            "dimensions": [0.7, 0.8, 0.9],
        },
    ]
    created = _create_hall(client, placements=original)
    assert created.status_code == 200, created.text
    _approve_shot_in_hall(store)

    revised = client.post("/projects/p1/locations/hall/revise", headers=_AUTH, json={
        "expected_version": 1,
        "changes": {"camera_rigs": ["rig-a"]},
        "placement_edits": [{
            "index": 0,
            "set": {"asset_id": "prop-replacement", "position": [2, 3, 4]},
        }],
        "placement_removals": [1],
        "placement_additions": [
            {"asset_id": "prop-new", "position": [5, 6, 7]},
            {"asset_id": "prop-new-geometry", "position": [8, 9, 10]},
        ],
    })

    assert revised.status_code == 200, revised.text
    assert revised.json()["invalidated"] == ["hall-shot"]
    current = store.load(Location, "hall")
    assert (current.version, current.supersedes) == (2, 1)
    assert store.load(Shot, "hall-shot", episode_id="hall-episode").status is ShotStatus.STALE
    assert current.camera_rigs == ["rig-a"]
    assert len(current.placements) == 3
    swapped = current.placements[0]
    assert swapped.asset_id == "prop-replacement"
    assert swapped.position == (2, 3, 4)
    assert swapped.dimensions == (0.4, 0.5, 0.6)
    assert swapped.weathering is not None and swapped.weathering.dust == 0.25
    added = current.placements[1]
    assert added.asset_id == "prop-new"
    assert added.position == (5, 6, 7)
    assert added.dimensions == (1.25, 0.75, 0.5)
    added_from_geometry = current.placements[2]
    assert added_from_geometry.asset_id == "prop-new-geometry"
    assert added_from_geometry.dimensions == (0.8, 0.45, 0.6)

    # The original full-list replacement remains available through `changes`.
    replacement_list = [{
        "asset_id": "prop-old", "position": [9, 8, 7], "dimensions": [0.1, 0.2, 0.3],
    }]
    replace = client.post("/projects/p1/locations/hall/revise", headers=_AUTH, json={
        "expected_version": 2, "changes": {"placements": replacement_list},
    })
    assert replace.status_code == 200, replace.text
    replaced = store.load(Location, "hall")
    assert (replaced.version, replaced.supersedes) == (3, 2)
    assert len(replaced.placements) == 1
    assert replaced.placements[0].asset_id == "prop-old"
    assert replaced.placements[0].dimensions == (0.1, 0.2, 0.3)


@pytest.mark.parametrize("placement_patch", [
    {
        "placement_edits": [
            {"index": 0, "set": {"position": [1, 0, 0]}},
            {"index": 0, "set": {"position": [2, 0, 0]}},
        ],
    },
    {
        "placement_edits": [{"index": 0, "set": {"position": [1, 0, 0]}}],
        "placement_removals": [0],
    },
    {"placement_removals": [2]},
])
def test_revise_location_rejects_invalid_or_overlapping_placement_indices(
    client: TestClient, settings: Settings, placement_patch: dict[str, Any],
) -> None:
    store = _new_store(settings)
    _save_model_asset(store, "prop-old")
    created = _create_hall(client, placements=[{
        "asset_id": "prop-old", "position": [0, 0, 0], "dimensions": [0.4, 0.5, 0.6],
    }])
    assert created.status_code == 200, created.text
    before = store.load(Location, "hall")

    response = client.post("/projects/p1/locations/hall/revise", headers=_AUTH, json={
        "expected_version": 1, **placement_patch,
    })

    assert 400 <= response.status_code < 500 and response.status_code != 409, response.text
    after = store.load(Location, "hall")
    assert after == before


def test_location_tool_text_explains_read_script_and_placement_patch_semantics() -> None:
    summaries = {operation.name: operation.summary for operation in OPERATIONS}
    assert "get_location" in summaries
    assert "include_script" in summaries["get_location"]
    revise_text = summaries["revise_location"].casefold()
    for cue in (
        "placement_edits", "placement_additions", "placement_removals",
        "changes.placements", "dimension", "replace", "merge",
    ):
        assert cue.casefold() in revise_text, summaries["revise_location"]


def test_get_location_mcp_schema_exposes_include_script(app: FastAPI) -> None:
    tools = {tool["name"]: tool for tool in manifest_module.build_manifest(app)["tools"]}
    assert "get_location" in tools
    assert "include_script" in tools["get_location"]["input_schema"]["properties"]


# --- 9. install_default_overlay_font ---------------------------------------------------

_FONT_URL = "/projects/p1/assets/fonts/install-default"
_FONT_RELATIVE = "assets/fonts/overlay.ttf"


def test_installing_the_default_font_twice_is_idempotent(
    client: TestClient, settings: Settings,
) -> None:
    _new_store(settings)
    first = client.post(_FONT_URL, json={}, headers=_AUTH)
    second = client.post(_FONT_URL, json={}, headers=_AUTH)

    assert first.status_code == 200, first.text
    assert second.status_code == 200, second.text
    assert "already" in second.text.lower()
    assert second.json().get("already_installed") is True


def test_installing_the_font_restores_a_deleted_file(
    client: TestClient, settings: Settings,
) -> None:
    store = _new_store(settings)
    assert client.post(_FONT_URL, json={}, headers=_AUTH).status_code == 200
    Path(store._root.resolve(_FONT_RELATIVE)).unlink()

    response = client.post(_FONT_URL, json={}, headers=_AUTH)

    assert response.status_code == 200, response.text
    assert response.json().get("already_installed") is False
    assert Path(store._root.resolve(_FONT_RELATIVE)).is_file()


def test_a_differing_font_file_is_a_409_naming_the_file_and_hashes_never_a_500(
    client: TestClient, settings: Settings,
) -> None:
    store = _new_store(settings)
    assert client.post(_FONT_URL, json={}, headers=_AUTH).status_code == 200
    path = Path(store._root.resolve(_FONT_RELATIVE))
    path.write_bytes(b"not the pinned font")
    existing = hashlib.sha256(b"not the pinned font").hexdigest()

    response = client.post(_FONT_URL, json={}, headers=_AUTH)

    assert response.status_code == 409, response.text
    assert "overlay.ttf" in response.text
    assert existing in response.text
    assert re.search(r"[0-9a-f]{64}", response.text.replace(existing, ""))
    assert path.read_bytes() == b"not the pinned font", "a differing file is never overwritten"


# --- 10. Vulkan adapter selection ------------------------------------------------------

_AMD_IGPU = "  0  1002/150e/1  AMD Radeon(TM) 890M Graphics"
_NVIDIA = "  1  10de/2c05/1  NVIDIA GeForce RTX 5070 Ti"
_SOFTWARE = "  2  10005/0/0  llvmpipe (LLVM 15.0.7, 256 bits)"


def _selected(*lines: str) -> dict[str, Any] | None:
    text = "Available Vulkan devices:\n" + "\n".join(lines) + "\n"
    return doctor_module.select_preferred_vulkan_adapter(
        doctor_module.parse_blender_vulkan_adapters(text))


def test_the_parser_reads_every_adapter_line() -> None:
    adapters = doctor_module.parse_blender_vulkan_adapters(
        "Available Vulkan devices:\n" + "\n".join((_AMD_IGPU, _NVIDIA, _SOFTWARE)) + "\n")
    assert len(adapters) == 3
    assert {a["name"] for a in adapters} >= {"NVIDIA GeForce RTX 5070 Ti"}


@pytest.mark.parametrize("lines", [
    (_AMD_IGPU, _NVIDIA), (_NVIDIA, _AMD_IGPU), (_SOFTWARE, _AMD_IGPU, _NVIDIA),
    (_AMD_IGPU, _SOFTWARE, _NVIDIA),
])
def test_a_discrete_nvidia_gpu_beats_an_integrated_amd_one(lines: tuple[str, ...]) -> None:
    chosen = _selected(*lines)
    assert chosen is not None
    assert "5070" in chosen["name"]
    assert chosen["device_id"].startswith("10de")


@pytest.mark.parametrize("lines", [(_SOFTWARE, _AMD_IGPU), (_AMD_IGPU, _SOFTWARE)])
def test_a_software_rasterizer_is_never_chosen_when_a_gpu_exists(lines: tuple[str, ...]) -> None:
    chosen = _selected(*lines)
    assert chosen is not None
    assert "llvmpipe" not in chosen["name"].lower()


def test_no_adapters_selects_nothing() -> None:
    assert _selected() is None


def test_the_probe_reports_the_chosen_adapter_from_help_text(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    text = ("Available Vulkan devices:\n" + "\n".join((_AMD_IGPU, _NVIDIA, _SOFTWARE)) + "\n")
    monkeypatch.setattr(
        doctor_module, "_run_bounded", lambda *_a, **_k: (0, text.encode()))
    probe = doctor_module.probe_blender_vulkan_adapters(tmp_path / "blender.exe")
    assert probe["status"] == "ok"
    assert "5070" in probe["selected_name"]
    assert probe["selected_device_id"].startswith("10de")


def test_settings_have_a_blender_vulkan_device_that_defaults_to_unset() -> None:
    assert Settings().binaries.blender_vulkan_device is None


# --- 11. remediation texts -------------------------------------------------------------


def test_out_of_memory_remediation_no_longer_offers_a_lower_memory_option() -> None:
    text = JobErrorKind.OUT_OF_MEMORY.policy.remediation.lower()
    assert "lower-memory" not in text
    assert "lower memory option" not in text
    assert text.strip()


def test_no_python_source_still_offers_a_lower_memory_option() -> None:
    offenders = [
        str(path.relative_to(_REPO))
        for path in (_REPO / "orchestrator").rglob("*.py")
        if "lower-memory option" in path.read_text(encoding="utf-8", errors="replace").lower()
    ]
    assert offenders == []


def test_no_message_tells_the_agent_to_start_comfyui_through_the_orchestrator() -> None:
    offenders = [
        str(path.relative_to(_REPO))
        for path in (_REPO / "orchestrator").rglob("*.py")
        if "start it through the orchestrator" in path.read_text(
            encoding="utf-8", errors="replace").lower()
    ]
    assert offenders == []


# --- 1. job lifetime, idle shutdown, /shutdown -----------------------------------------


def test_the_idle_shutdown_setting_defaults_to_ten_minutes_and_must_be_positive_finite() -> None:
    assert Settings().server.idle_shutdown_seconds == 600
    for bad in (0, -5, float("nan"), float("inf")):
        with pytest.raises(ValidationError):
            Settings(server={"idle_shutdown_seconds": bad})


def test_the_mcp_instructions_describe_the_job_lifetime(server: mcp.McpServer) -> None:
    response = server.handle(_rpc("initialize", params={
        "protocolVersion": "2024-11-05", "capabilities": {},
        "clientInfo": {"name": "t", "version": "0"}}))
    assert response is not None and "result" in response, response
    text = response["result"]["instructions"].lower()
    assert "idle" in text
    assert "job" in text


def test_shutdown_requires_the_token(client: TestClient) -> None:
    assert client.post("/shutdown").status_code in {401, 403}
    wrong = client.post("/shutdown", headers={TOKEN_HEADER: "wrong-token-wrong-token-0000"})
    assert wrong.status_code in {401, 403}


def test_shutdown_with_the_token_reports_unfinished_jobs(client: TestClient) -> None:
    response = client.post("/shutdown", headers=_AUTH)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["shutting_down"] is True
    assert body["unfinished_jobs"] == []


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@pytest.fixture
def idle_server(
    settings: Settings, monkeypatch: pytest.MonkeyPatch,
) -> Iterator[dict[str, Any]]:
    """Run serve() with a short idle period and a controllable 'a job is running' flag."""
    import importlib

    app_module = importlib.import_module("orchestrator.api.app")

    busy = {"value": False}
    monkeypatch.setattr(app_module, "ensure_process_job_object", lambda: None)
    monkeypatch.setattr(JobRunner, "has_active_or_pending_jobs", lambda self: busy["value"])
    settings.server.port = _free_port()
    errors: list[BaseException] = []

    def run() -> None:
        try:
            app_module.serve(settings, TOKEN, idle_shutdown=True, idle_shutdown_seconds=0.5)
        except BaseException as exc:  # noqa: BLE001 - surfaced by the test
            errors.append(exc)

    thread = threading.Thread(target=run, daemon=True)
    state = {"thread": thread, "busy": busy, "errors": errors, "port": settings.server.port}
    yield state
    busy["value"] = False
    thread.join(timeout=20)


def _wait_listening(port: int, timeout: float = 20.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                return True
        except OSError:
            time.sleep(0.1)
    return False


def test_the_server_stays_up_while_a_job_runs_and_stops_after_the_idle_period(
    idle_server: dict[str, Any],
) -> None:
    thread: threading.Thread = idle_server["thread"]
    idle_server["busy"]["value"] = True
    thread.start()
    assert _wait_listening(idle_server["port"]), idle_server["errors"]

    time.sleep(2.5)  # several idle periods with no requests, but a job is running
    assert thread.is_alive(), "the server must not stop while a job is queued or running"

    idle_server["busy"]["value"] = False
    thread.join(timeout=20)
    assert not thread.is_alive(), "the server must stop once it has been idle with no jobs"
    assert not idle_server["errors"], idle_server["errors"]
