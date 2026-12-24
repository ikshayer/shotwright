"""S11b items 3, 4 and 5 against the real API, JobRunner and BlenderAdapter.

Written from the brief only. Blender, the Location build and the prop workers are fakes.
A room's structure depends on its script and checksummed structure assets; placements,
materials and environment are applied when the shot's scene is composed.
"""

from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from orchestrator.api import mcp
from orchestrator.api.app import create_app
from orchestrator.domain.entities import Asset, GenerationRun, Location
from orchestrator.platform.errors import JobError, JobErrorKind
from orchestrator.platform.settings import Settings
from orchestrator.platform.setup import STAGE_REGISTRY
from orchestrator.service.runner import AdapterKind, AdapterRegistry, AdapterResult
from orchestrator.store.json_store import RecordNotFound
from tests.api.conftest import LOOPBACK_BASE, TOKEN
from tests.api.test_mcp_adapter import AppTransport, _rpc
from tests.api.test_props_api import _seed_reference
from tests.location_support import (
    DEFAULT_RUN_ID,
    TRIVIAL_BUILD_SCRIPT,
    _fake_blend_bytes,
    seed_structure_build,
)
from tests.service.test_prop_mesh_and_register import _save_mesh_and_turntable, _save_reference
from tests.service.test_s8_pinned_render_spec_independent import _AUTH, _WAIT, _Studio, _png
from tests.service.test_s8_queue_recovery_spec_independent import _bounded, _build_location
from tests.service.test_surface_maps import _model_asset

_A = TRIVIAL_BUILD_SCRIPT
_B = TRIVIAL_BUILD_SCRIPT + "# variant B\n"
_C = TRIVIAL_BUILD_SCRIPT + "# variant C\n"
_LOCATION = "/projects/p1/locations/loc-test"
_SHOT = "/projects/p1/episodes/ep1/shots/s1"
_HDR = b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 1 +X 1\n" + bytes((128, 96, 64, 129))


class _Builder:
    """Builds the Location version the job was submitted with."""

    def __init__(self, rooms: "_Rooms") -> None:
        self.rooms = rooms
        self.gate: threading.Event | None = None
        self.fail = False
        self.repeat_bytes_of: str | None = None

    def invoke(self, request, job, *, queue, cancel=None):
        if self.gate is not None:
            assert self.gate.wait(_WAIT), "build never released"
        if self.fail:
            raise JobError(JobErrorKind.INVALID_MANIFEST, "fake build failure")
        result = _build_location(
            self.rooms.root, self.rooms.store, request.record_id, request.record_version,
            job.run_id,
        )
        if self.repeat_bytes_of is not None:
            self.rooms.root.write_bytes(result.blend_path, _fake_blend_bytes(self.repeat_bytes_of))
        return AdapterResult(artifact_path=result.report_path, value=result)

    def close(self) -> None:
        pass


class _PropWorker:
    """A prop job that can be held, and then fails: nothing here makes a real image."""

    def __init__(self) -> None:
        self.gates: list[threading.Event | None] = []
        self.entered = threading.Event()

    def invoke(self, request, job, *, queue, cancel=None):
        gate = self.gates.pop(0) if self.gates else None
        self.entered.set()
        if gate is not None:
            assert gate.wait(_WAIT), "prop job never released"
        raise JobError(JobErrorKind.INVALID_MANIFEST, "fake prop failure")

    def render_turntable_managed(self, request, job, *, queue, cancel=None):
        return self.invoke(request, job, queue=queue, cancel=cancel)

    def close(self) -> None:
        pass


class _Rooms(_Studio):
    def __init__(self, tmp_path: Path) -> None:
        super().__init__(tmp_path, with_asset=True)
        self.builder = _Builder(self)
        self.props = _PropWorker()
        self.runner.adapters = AdapterRegistry({
            **self.runner.adapters._adapters,
            AdapterKind.LOCATION_BUILD: self.builder,
            AdapterKind.PROP_REFERENCE: self.props,
            AdapterKind.PROP_TURNTABLE: self.props,
        })
        self.gates: list[threading.Event] = []
        app = create_app(
            settings=Settings(project_root=tmp_path), token=TOKEN, job_runner=self.runner,
            setup_status_provider=lambda _s: {"stages": [
                {"stage": spec.stage_id, "status": "ready", "reason": "test"}
                for spec in STAGE_REGISTRY
            ]},
        )
        self.client = TestClient(app, base_url=LOOPBACK_BASE, raise_server_exceptions=False)

    def gate(self) -> threading.Event:
        event = threading.Event()
        self.gates.append(event)
        return event

    def close(self) -> None:
        self.blocker.release.set()
        for event in self.gates:
            event.set()
        _bounded(lambda: self.runner.shutdown(timeout_seconds=8), "teardown shutdown")

    def call(self, method: str, url: str, body: Any = None):
        if body is None:
            return self.client.request(method, url, headers=_AUTH)
        return self.client.request(method, url, json=body, headers=_AUTH)

    def submit(self, url: str, body: Any = None) -> dict[str, Any]:
        response = self.call("POST", url, body if body is not None else {})
        assert response.status_code in (200, 202), response.text
        data = response.json()
        return data.get("body", data)

    def token(self) -> int:
        return self.store.load_with_version(Location, "loc-test")[1]

    def revise(self, **body: Any) -> None:
        response = self.call("POST", f"{_LOCATION}/revise",
                             {"expected_version": self.token(), **body})
        assert response.status_code == 200, response.text

    def script(self, text: str) -> None:
        self.revise(changes={"build_script": text})

    def build_location(self) -> str:
        data = self.submit(f"{_LOCATION}/build", {"expected_version": self.token()})
        self.drain()
        job = self.job(data["job_id"])
        assert job["state"] == "completed", job
        return data["run_id"]

    def receipt(self) -> dict[str, Any]:
        return json.loads(self.root.read_text(self.scene_output().relative_path))

    def scene_uses(self, run_id: str) -> None:
        """build_scene succeeds on that structure build and on the current Location."""
        self.build()
        structure = self.receipt()["location_structure"]
        assert structure["build_run_id"] == run_id, structure
        head = self.store.load(Location, "loc-test")
        assert structure["location_version"] == head.version, structure
        assert structure["sha256"] == hashlib.sha256(
            self.root.read_bytes(f"generations/{run_id}/structure.blend")).hexdigest()

    def scene_refused(self) -> str:
        """build_scene composes nothing, refused at submission or as a failed job."""
        before = len(self.store.list_shot_outputs("s1", episode_id="ep1"))
        response = self.call("POST", f"{_SHOT}/scene", {})
        text = response.text
        if response.status_code < 400:
            data = response.json()
            self.drain()
            job = self.job(data.get("body", data)["job_id"])
            assert job["state"] == "failed", job
            text = json.dumps(job)
        assert len(self.store.list_shot_outputs("s1", episode_id="ep1")) == before
        return text

    def renders(self) -> None:
        job_id = self.submit(f"{_SHOT}/still")["job_id"]
        self.drain()
        assert self.job(job_id)["state"] == "completed", self.job(job_id)

    def render_refused(self, operation: str = "still") -> None:
        plans = len(self.popen.render_plans)
        response = self.call("POST", f"{_SHOT}/{operation}", {})
        if response.status_code < 400:
            data = response.json()
            self.drain()
            job = self.job(data.get("body", data)["job_id"])
            assert job["state"] == "failed", job
        assert len(self.popen.render_plans) == plans, "an outdated scene was rendered"

    def asset(self, asset_id: str, content: bytes, *, kind: str = "texture",
              suffix: str = "png") -> None:
        """Register an asset, or replace its content under the same id."""
        relative = f"assets/test/{asset_id}.{suffix}"
        self.root.make_dir("assets/test")
        self.root.write_bytes(relative, content)
        record = Asset(
            asset_id=asset_id, type=kind, generated=False, license="CC0",
            file_path=relative, checksum=hashlib.sha256(content).hexdigest(),
        )
        try:
            _head, token = self.store.load_with_version(Asset, asset_id)
        except Exception:  # noqa: BLE001 - not registered yet
            token = 0
        self.store.save(record, expected_version=token)


@pytest.fixture
def rooms(tmp_path: Path):
    made = _Rooms(tmp_path)
    yield made
    made.close()


# -- 5. changes that are applied at scene composition --------------------------------------


def _move(rooms: _Rooms) -> str:
    rooms.revise(placement_edits=[{"index": 0, "set": {"position": [1.375, 2.0, 0.0]}}])
    return "1.375"


def _resize(rooms: _Rooms) -> str:
    rooms.revise(placement_edits=[{"index": 0, "set": {"dimensions": [0.4375, 0.3, 0.25]}}])
    return "0.4375"


def _material(rooms: _Rooms) -> str:
    rooms.asset("new-paint", _png(8))
    rooms.revise(changes={"material_overrides": {"Plaster": {"maps": {"base_color": "new-paint"}}}})
    return "new-paint"


def _environment(rooms: _Rooms) -> str:
    rooms.asset("dusk-sky", _HDR, kind="hdri", suffix="hdr")
    rooms.revise(changes={"environment": {"asset_id": "dusk-sky", "strength": 0.4375}})
    return "dusk-sky"


@pytest.mark.parametrize("change", [_move, _resize, _material, _environment],
                         ids=["placement", "dimensions", "material", "environment"])
def test_a_composition_change_needs_a_new_scene_but_no_new_structure(rooms, change) -> None:
    rooms.build()
    rooms.renders()
    old_plan = json.dumps(rooms.receipt()["plan"])

    marker = change(rooms)

    assert marker not in old_plan
    for operation in ("still", "preview", "master"):
        rooms.render_refused(operation)
    rooms.scene_uses(DEFAULT_RUN_ID)
    assert marker in json.dumps(rooms.receipt()["plan"]), "the scene used old settings"
    rooms.renders()
    assert marker in json.dumps(rooms.popen.render_plans[-1])


def test_a_scene_queued_before_a_placement_change_is_not_rendered_after_it(rooms) -> None:
    rooms.hold()
    job_id = rooms.submit(f"{_SHOT}/scene")["job_id"]
    marker = _move(rooms)
    rooms.release()

    if rooms.job(job_id)["state"] == "completed" and marker not in json.dumps(rooms.receipt()["plan"]):
        rooms.render_refused()
    rooms.scene_uses(DEFAULT_RUN_ID)
    rooms.renders()


# -- 5. changes to what the structure is built from ----------------------------------------


def test_a_changed_script_needs_a_new_build_and_is_named(rooms) -> None:
    rooms.build()
    rooms.script(_B)
    _move(rooms)

    assert "script" in rooms.scene_refused().lower()
    rooms.render_refused()
    run_b = rooms.build_location()
    rooms.scene_uses(run_b)
    rooms.renders()


def test_reverting_reuses_only_the_build_of_that_exact_text(rooms) -> None:
    rooms.build()
    rooms.script(_B)
    run_b = rooms.build_location()
    rooms.scene_uses(run_b)

    rooms.script(_A)  # v3: B is the newest build and must not be used
    rooms.render_refused()
    rooms.scene_uses(DEFAULT_RUN_ID)
    rooms.renders()

    rooms.script(_C)  # v4: never built
    assert "script" in rooms.scene_refused().lower()
    rooms.render_refused()

    rooms.script(_B)  # v5
    rooms.scene_uses(run_b)
    rooms.renders()

    rooms.script(_A)  # v6, with a placement change on top
    marker = _move(rooms)  # v7
    rooms.scene_uses(DEFAULT_RUN_ID)
    assert marker in json.dumps(rooms.receipt()["plan"])


def test_adding_and_removing_a_structure_asset_needs_a_build_and_names_it(rooms) -> None:
    rooms.asset("brick", b"\x89PNG\r\n\x1a\nbrick")
    rooms.build()

    rooms.revise(changes={"structure_asset_ids": ["brick"]})
    assert "brick" in rooms.scene_refused()
    rooms.render_refused()
    run_with = rooms.build_location()
    rooms.scene_uses(run_with)

    rooms.revise(changes={"structure_asset_ids": []})
    rooms.scene_uses(DEFAULT_RUN_ID)  # exactly the inputs of the first build again


def test_new_content_under_the_same_asset_id_needs_a_build_and_names_it(rooms) -> None:
    rooms.asset("brick", b"\x89PNG\r\n\x1a\nfirst")
    rooms.revise(changes={"structure_asset_ids": ["brick"]})
    run_first = rooms.build_location()
    rooms.scene_uses(run_first)

    rooms.asset("brick", b"\x89PNG\r\n\x1a\nsecond")

    rooms.render_refused()

    assert "brick" in rooms.scene_refused()
    _move(rooms)  # an unrelated revision must not make the old build acceptable
    assert "brick" in rooms.scene_refused()
    run_second = rooms.build_location()
    rooms.scene_uses(run_second)


def test_a_structure_asset_file_changed_on_disk_is_not_accepted(rooms) -> None:
    rooms.asset("brick", b"\x89PNG\r\n\x1a\nfirst")
    rooms.revise(changes={"structure_asset_ids": ["brick"]})
    rooms.scene_uses(rooms.build_location())

    rooms.root.write_bytes("assets/test/brick.png", b"tampered")

    assert "brick" in rooms.scene_refused()


@pytest.mark.parametrize("damage", ["tampered", "missing"])
def test_a_damaged_structure_blend_is_never_composed(rooms, damage: str) -> None:
    blend = f"generations/{DEFAULT_RUN_ID}/structure.blend"
    if damage == "tampered":
        rooms.root.write_bytes(blend, b"BLENDER-v500 something else")
    else:
        rooms.root.resolve(blend).unlink()
    _move(rooms)

    rooms.scene_refused()


@pytest.mark.parametrize("head_built", [True, False], ids=["head-built", "head-unbuilt"])
def test_a_build_of_an_older_version_finishing_last_is_not_used(rooms, head_built: bool) -> None:
    rooms.script(_C)
    rooms.script(_A + "# old\n")
    gate = rooms.builder.gate = rooms.gate()
    old = rooms.submit(f"{_LOCATION}/build", {"expected_version": rooms.token()})
    rooms.script(_B)
    run_b = None
    if head_built:
        run_b = seed_structure_build(
            rooms.store, rooms.store.load(Location, "loc-test"), run_id="build-b",
        ).run_id
    gate.set()
    rooms.drain()

    if head_built:
        rooms.scene_uses(run_b)
        rooms.renders()
        _move(rooms)
        rooms.scene_uses(run_b)
    else:
        assert "script" in rooms.scene_refused().lower()
    assert old["run_id"] != run_b


def _unordered_build(rooms: _Rooms, run_id: str) -> None:
    """A matching completed build record that carries no completion_order."""
    save = rooms.store.save

    def without_order(run, **kwargs):
        return save(run.model_copy(update={"completion_order": None}), **kwargs)

    rooms.store.save = without_order
    try:
        seed_structure_build(
            rooms.store, rooms.store.load(Location, "loc-test"), run_id=run_id,
        )
    finally:
        rooms.store.save = save


def test_an_ordered_build_wins_over_an_unordered_matching_one(rooms) -> None:
    _unordered_build(rooms, "build-unordered")

    rooms.scene_uses(DEFAULT_RUN_ID)
    rooms.renders()


def test_several_unordered_builds_ask_for_a_rebuild_which_clears_it(rooms) -> None:
    rooms.script(_B)
    _unordered_build(rooms, "build-first")
    _unordered_build(rooms, "build-second")

    assert "build_location" in rooms.scene_refused()
    rebuilt = rooms.build_location()
    rooms.scene_uses(rebuilt)
    rooms.renders()


@pytest.mark.parametrize("rendered_first", [False, True], ids=["unrendered", "rendered"])
def test_an_identical_rebuild_keeps_a_scene_that_reused_the_first_build(
    rooms, rendered_first: bool,
) -> None:
    _move(rooms)  # the Location is now newer than the build it reuses
    rooms.scene_uses(DEFAULT_RUN_ID)
    if rendered_first:
        rooms.renders()

    rooms.builder.repeat_bytes_of = DEFAULT_RUN_ID
    rooms.build_location()

    rooms.renders()
    assert DEFAULT_RUN_ID in json.dumps(rooms.popen.render_plans[-1])


# -- 3. cancel_job with no payload ---------------------------------------------------------


@pytest.mark.parametrize("surface", ["http-no-body", "mcp-no-payload"])
def test_cancel_job_needs_no_payload(rooms, surface: str) -> None:
    rooms.hold()
    job_id = rooms.submit(f"{_SHOT}/scene")["job_id"]

    if surface == "http-no-body":
        response = rooms.call("POST", f"/projects/p1/jobs/{job_id}/cancel")
        assert response.status_code in (200, 202), response.text
    else:
        server = mcp.McpServer(AppTransport(rooms.client))
        server.handle(_rpc("tools/list"))
        reply = server.handle(_rpc("tools/call", params={
            "name": "pipeline_cancel_job",
            "arguments": {"project_id": "p1", "job_id": job_id},
        }))
        assert reply is not None and "result" in reply, reply
        assert reply["result"]["isError"] is False, reply
    rooms.release()

    assert rooms.job(job_id)["state"] == "cancelled", rooms.job(job_id)


# -- 4. still running, failed, or nothing --------------------------------------------------


def _not_finished(response, job_id: str, state: str) -> None:
    assert response.status_code == 409, response.text
    body = response.json()
    assert body["kind"] == "not_finished", body
    details = body["details"]
    assert details["job_id"] == job_id and details["state"] == state, body
    assert "run_id" in details, body
    assert job_id in body["message"], body


def _names_failed_job(response, job_id: str) -> None:
    assert response.status_code >= 400, response.text
    assert job_id in response.text and "fail" in response.text.lower(), response.text


def _reference_url(asset_id: str) -> str:
    return f"/projects/p1/props/references/{asset_id}"


def _reference(rooms: _Rooms, asset_id: str = "pot-ref") -> str:
    return rooms.submit("/projects/p1/props/references",
                        {"asset_id": asset_id, "subject": "a pot", "seed": 1})["job_id"]


def test_prop_reference_queued_running_then_failed(rooms) -> None:
    rooms.hold()
    gate = rooms.gate()
    rooms.props.gates = [gate]
    job_id = _reference(rooms)
    _not_finished(rooms.call("GET", _reference_url("pot-ref")), job_id, "queued")

    rooms.blocker.release.set()
    assert rooms.props.entered.wait(_WAIT)
    _not_finished(rooms.call("GET", _reference_url("pot-ref")), job_id, "running")

    gate.set()
    rooms.drain()
    assert rooms.job(job_id)["state"] == "failed", rooms.job(job_id)
    _names_failed_job(rooms.call("GET", _reference_url("pot-ref")), job_id)
    assert rooms.call("GET", _reference_url("never-asked")).status_code == 404


def test_a_newer_running_job_wins_over_an_older_failed_one(rooms) -> None:
    old = _reference(rooms)
    rooms.drain()
    assert rooms.job(old)["state"] == "failed"

    gate = rooms.gate()
    rooms.props.gates = [gate]
    rooms.props.entered.clear()
    new = _reference(rooms)
    assert rooms.props.entered.wait(_WAIT)

    _not_finished(rooms.call("GET", _reference_url("pot-ref")), new, "running")
    gate.set()
    rooms.drain()
    _names_failed_job(rooms.call("GET", _reference_url("pot-ref")), new)


def test_a_newer_success_wins_over_an_older_failed_job(rooms) -> None:
    old = _reference(rooms, "ref-1")
    rooms.drain()
    assert rooms.job(old)["state"] == "failed"

    _seed_reference(rooms.root, rooms.store, asset_id="ref-1")

    response = rooms.call("GET", _reference_url("ref-1"))
    assert response.status_code == 200, response.text


def test_a_cancelled_job_is_not_reported_as_still_coming(rooms) -> None:
    rooms.hold()
    job_id = _reference(rooms)
    assert rooms.call("POST", f"/projects/p1/jobs/{job_id}/cancel").status_code in (200, 202)
    rooms.release()
    assert rooms.job(job_id)["state"] == "cancelled"

    response = rooms.call("GET", _reference_url("pot-ref"))

    assert response.status_code >= 400 and "not_finished" not in response.text, response.text


def test_turntable_queued_then_failed(rooms) -> None:
    _save_reference(rooms.root, rooms.store)
    _save_mesh_and_turntable(rooms.root, rooms.store)
    rooms.hold()
    data = rooms.submit("/projects/p1/props/meshes/mesh-run-1/turntable")
    url = f"/projects/p1/props/turntables/{data['run_id']}"

    _not_finished(rooms.call("GET", url), data["job_id"], "queued")
    rooms.release()
    assert rooms.job(data["job_id"])["state"] == "failed", rooms.job(data["job_id"])
    _names_failed_job(rooms.call("GET", url), data["job_id"])
    assert rooms.call("GET", "/projects/p1/props/turntables/never-asked").status_code == 404


@pytest.mark.parametrize("receipt", [False, True], ids=["no-record", "failed-record"])
def test_a_cancelled_turntable_names_its_job(rooms, receipt: bool) -> None:
    _save_reference(rooms.root, rooms.store)
    _save_mesh_and_turntable(rooms.root, rooms.store)
    rooms.hold()
    data = rooms.submit("/projects/p1/props/meshes/mesh-run-1/turntable")
    cancelled = rooms.call("POST", f"/projects/p1/jobs/{data['job_id']}/cancel")
    assert cancelled.status_code in (200, 202), cancelled.text
    rooms.release()
    assert rooms.job(data["job_id"])["state"] == "cancelled"
    if receipt:
        try:
            rooms.store.load(GenerationRun, data["run_id"])
        except RecordNotFound:
            rooms.store.save(GenerationRun(
                run_id=data["run_id"], tool="blender", tool_version="fixture",
                invocation="{}", status="failed",
            ), expected_version=0)

    response = rooms.call("GET", f"/projects/p1/props/turntables/{data['run_id']}")

    assert response.status_code >= 400, response.text
    assert data["job_id"] in response.text and "not_finished" not in response.text, response.text


@pytest.mark.parametrize("fails", [False, True], ids=["succeeds", "fails"])
def test_location_build_report_before_and_after_the_build(rooms, fails: bool) -> None:
    rooms.script(_B)
    rooms.hold()
    rooms.builder.fail = fails
    data = rooms.submit(f"{_LOCATION}/build", {"expected_version": rooms.token()})
    url = f"{_LOCATION}/builds/{data['run_id']}"

    _not_finished(rooms.call("GET", url), data["job_id"], "queued")
    assert rooms.call("GET", f"{_LOCATION}/builds/never-asked").status_code == 404
    rooms.release()

    response = rooms.call("GET", url)
    if fails:
        _names_failed_job(response, data["job_id"])
    else:
        assert response.status_code == 200, response.text
