"""S8 review findings 1 to 4: queue recovery and late scenes.

Written from the review scenarios. The real JobRunner and JobQueue (and, for the late scene,
the real API and BlenderAdapter) run against fake workers. Every interleaving is forced
through events or observed state, and every wait has a deadline.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from orchestrator.adapters.blender.location_builder import LocationBuildResult
from orchestrator.domain.base import ShotStatus
from orchestrator.domain.entities import CameraProfile, Location, ShotOutputKind
from orchestrator.jobs.journal import read_job
from orchestrator.platform.errors import JobError, JobErrorKind
from orchestrator.service.compose import location_build_input_hashes
from orchestrator.service.runner import (
    AdapterKind,
    AdapterRegistry,
    AdapterRequest,
    AdapterResult,
    JobRunner,
)
from tests.location_support import render_request
from tests.service.conftest import Environment
from tests.service.test_adapter_integration import _shot
from tests.service.test_s8_pinned_render_spec_independent import _AUTH, _Studio

_WAIT = 10.0
_TERMINAL = {"completed", "failed", "cancelled"}


def _until(predicate, what: str, timeout: float = _WAIT):
    deadline = time.monotonic() + timeout
    pause = threading.Event()
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        pause.wait(0.02)
    raise AssertionError(f"timed out waiting for {what}")


def _bounded(action, what: str, timeout: float = 3 * _WAIT):
    """Run a blocking runner call on a helper thread so that a deadlock fails the test."""
    results: list = []
    errors: list[BaseException] = []

    def run() -> None:
        try:
            results.append(action())
        except BaseException as error:  # noqa: BLE001 - re-raised on the test thread.
            errors.append(error)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(timeout)
    assert not thread.is_alive(), f"{what} hung"
    if errors:
        raise errors[0]
    return results[0]


def _drain(runner) -> None:
    def drain() -> None:
        try:
            runner.drain()
        except JobError:
            pass  # job outcomes are asserted from the journal
    _bounded(drain, "drain")


def _build_location(root, store, location_id: str, version: int, run_id: str) -> LocationBuildResult:
    """What a successful sandboxed build leaves behind: a distinct blend and a report."""
    location = store.load(Location, location_id, version=version)
    prefix = f"generations/{run_id}"
    root.make_dir(prefix)
    root.write_bytes(f"{prefix}/structure.blend", b"BLENDER-v500 structure " + run_id.encode())
    report = {
        "success": True,
        "materials": [{"name": "Plaster"}, {"name": "Floor"}],
        "overall_bounds": {"min": [-3.0, -2.0, 0.0], "max": [3.0, 2.0, 2.7]},
    }
    root.write_text(f"{prefix}/report.json", json.dumps(report))
    return LocationBuildResult(
        success=True, location_id=location_id, location_version=version, run_id=run_id,
        script_sha256=hashlib.sha256(location.build_script.encode("utf-8")).hexdigest(),
        input_hashes=location_build_input_hashes(store, location),
        blend_path=f"{prefix}/structure.blend", report_path=f"{prefix}/report.json",
        preview_paths=(), log_path="", exit_code=0, stdout_tail="", stderr_tail="",
        traceback=None, report=report,
    )


class _Workers:
    """One fake worker for every kind, over any number of projects."""

    def __init__(self, projects: dict[str, Environment]) -> None:
        self.projects = projects
        self.condition = threading.Condition()
        self.started: list[str] = []
        self.held: dict[str, threading.Event] = {}  # record_id -> release
        self.on_attempt: dict[str, object] = {}  # job_id -> hook(attempt_number)

    def get(self, _kind):
        return self

    def close(self) -> None:
        pass

    def attempts(self, job) -> int:
        with self.condition:
            return self.started.count(job.job_id)

    def wait_started(self, job) -> None:
        with self.condition:
            assert self.condition.wait_for(lambda: job.job_id in self.started, _WAIT), (
                f"job never started; started: {self.started}"
            )

    def _enter(self, job) -> None:
        with self.condition:
            self.started.append(job.job_id)
            attempt = self.started.count(job.job_id)
            self.condition.notify_all()
        hook = self.on_attempt.get(job.job_id)
        if hook is not None:
            hook(attempt)

    def invoke(self, request, job, *, queue):
        env = next(env for env in self.projects.values() if env._queue is queue)
        self._enter(job)
        gate = self.held.get(request.record_id if request.binding != "shot" else job.job_id)
        if gate is not None:
            assert gate.wait(3 * _WAIT), "test never released the fake worker"
        if request.kind is AdapterKind.LOCATION_BUILD:
            result = _build_location(
                env.root, env.store, request.record_id,
                env.store.load(Location, request.record_id).version, job.run_id,
            )
            return AdapterResult(artifact_path=result.report_path, value=result)
        if request.kind is AdapterKind.PROP_MESH:
            return SimpleNamespace(mesh_path="props/x.glb", result_path="props/x.json")
        relative = f"renders/s1/{job.job_id}.mkv"
        env.root.write_bytes(relative, b"fake artifact " + job.job_id.encode())
        return AdapterResult(
            artifact_path=relative,
            value={"engine_id": "BLENDER_EEVEE", "engine_build": "fake-build"},
        )

    def render_turntable_managed(self, request, job, *, queue, cancel=None):
        self._enter(job)
        return SimpleNamespace(image_path="props/x.png")


class _Rig:
    def __init__(self, tmp_path: Path, *names: str) -> None:
        self.envs = {name: Environment(tmp_path / name) for name in names}
        for env in self.envs.values():
            env._queue.admission_wait_seconds = None  # production waits without a deadline
            _shot(env.store)
        self.workers = _Workers(self.envs)
        self.runner = JobRunner(
            lambda project_id: self.envs[project_id].store, self.envs[names[0]].settings,
            queue_for=lambda project_id: self.envs[project_id]._queue,
            adapters=self.workers, clock=lambda: 1000.0,
        )

    def close(self) -> None:
        for gate in self.workers.held.values():
            gate.set()
        for env in self.envs.values():
            env.host.ram_gb = 10_000.0
        try:
            _bounded(lambda: self.runner.shutdown(timeout_seconds=5), "teardown shutdown")
        except BaseException:  # noqa: BLE001 - teardown only; the test already judged it.
            pass

    # -- submissions -----------------------------------------------------------------------

    def render(self, project: str, **resources):
        payload = render_request(
            shot_id="s1", shot_version=1, run_id="run-payload", duration_sec=5, mode="master",
            camera_profile=CameraProfile(
                camera_id="dvr-2005", profile_name="Fixture DVR camera", camera_mode="cctv",
            ),
        )
        return self.runner.submit(project, self.envs[project].request(payload=payload, **resources))

    def turntable(self, project: str, name: str = "t1"):
        return self.runner.submit(project, AdapterRequest(
            kind=AdapterKind.PROP_TURNTABLE, payload={}, record_id=name, record_version=0,
            episode_id=None, binding="project",
        ))

    def mesh(self, project: str, name: str):
        return self.runner.submit(project, AdapterRequest(
            kind=AdapterKind.PROP_MESH, payload={}, record_id=name, record_version=0,
            episode_id=None, binding="project",
        ))

    def location_build(self, project: str, run_id: str, **resources):
        _location, token = self.envs[project].store.load_with_version(Location, "loc-test")
        return self.runner.submit(project, AdapterRequest(
            kind=AdapterKind.LOCATION_BUILD, payload={"run_id": run_id}, record_id="loc-test",
            record_version=token, episode_id=None, binding="location", **resources,
        ))

    # -- reading ---------------------------------------------------------------------------

    def record(self, project: str, job) -> dict:
        for _ in range(50):
            try:
                return read_job(self.envs[project].root, job.job_id)
            except (FileNotFoundError, PermissionError):
                threading.Event().wait(0.02)
        return read_job(self.envs[project].root, job.job_id)

    def until_state(self, project: str, job, *states: str) -> None:
        _until(
            lambda: self.record(project, job)["state"] in states,
            f"job to reach {states}; record: {self.record(project, job)}",
        )

    def until_waiting(self, project: str, job) -> None:
        _until(lambda: self.record(project, job).get("waiting_for"), "job to report waiting_for")


@pytest.fixture
def make_rig(tmp_path: Path):
    rigs: list[_Rig] = []

    def make(*names: str) -> _Rig:
        rigs.append(_Rig(tmp_path, *names))
        return rigs[-1]

    yield make
    for rig in rigs:
        rig.close()


# --- 1. a memory-waiting Location build yields to a turntable ----------------------------


def test_waiting_location_build_yields_to_a_turntable_and_runs_once(make_rig) -> None:
    rig = make_rig("p1", "p2")
    build = rig.location_build("p1", "build-waiting", required_ram_gb=30.0)
    rig.until_waiting("p1", build)
    assert rig.workers.attempts(build) == 0
    other = rig.render("p2")

    turntable = rig.turntable("p1")
    rig.workers.wait_started(turntable)
    rig.until_state("p1", turntable, *_TERMINAL)
    assert rig.workers.attempts(build) == 0, "the build ran while memory was still short"
    assert rig.record("p1", build)["state"] == "queued"

    rig.envs["p1"].host.ram_gb = 40.0
    rig.until_state("p1", build, *_TERMINAL)
    rig.until_state("p2", other, *_TERMINAL)
    _drain(rig.runner)

    assert rig.record("p1", build)["state"] == "completed", rig.record("p1", build)
    assert rig.record("p2", other)["state"] == "completed", rig.record("p2", other)
    assert rig.workers.attempts(build) == 1


# --- 2. cancelled while waiting for the GPU ----------------------------------------------


class _WatchedLock:
    """The runner's GPU lock, reporting when a thread finds it taken."""

    def __init__(self, lock) -> None:
        self.lock = lock
        self.contended = threading.Event()

    def acquire(self, *args, **kwargs) -> bool:
        if self.lock.acquire(blocking=False):
            return True
        self.contended.set()
        return self.lock.acquire(*args, **kwargs)

    def release(self) -> None:
        self.lock.release()

    def locked(self) -> bool:
        return self.lock.locked()

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *_exc) -> None:
        self.release()


@pytest.mark.parametrize("victim_kind", ["turntable", "render"])
def test_cancel_while_waiting_for_the_gpu_leaves_nothing_behind(make_rig, victim_kind) -> None:
    rig = make_rig("p1", "p2")
    watched = _WatchedLock(rig.runner._gpu_lock)
    rig.runner._gpu_lock = watched
    release = rig.workers.held["holder"] = threading.Event()
    holder = rig.mesh("p1", "holder")
    rig.workers.wait_started(holder)
    assert not watched.contended.is_set()

    victim = rig.turntable("p2") if victim_kind == "turntable" else rig.render("p2")
    assert watched.contended.wait(_WAIT), "project B never waited for the GPU"

    _bounded(lambda: rig.runner.cancel("p2", victim.job_id, wait_timeout=5.0), "cancel")
    rig.until_state("p2", victim, *_TERMINAL)
    assert rig.record("p2", victim)["state"] == "cancelled", rig.record("p2", victim)
    _until(
        lambda: ("p2", victim.job_id) not in rig.runner._active,
        "the cancelled job to stop being tracked as active",
    )

    later = rig.render("p2")
    release.set()
    rig.until_state("p2", later, *_TERMINAL)
    assert rig.record("p2", later)["state"] == "completed", rig.record("p2", later)
    assert rig.workers.attempts(victim) == 0
    _drain(rig.runner)
    assert not rig.runner.has_active_or_pending_jobs()

    started = time.monotonic()
    unconfirmed = _bounded(lambda: rig.runner.shutdown(timeout_seconds=8), "shutdown")
    assert time.monotonic() - started < 8, "shutdown used up its whole deadline"
    assert unconfirmed == []


# --- 3. a retry that finds memory short --------------------------------------------------


def test_retry_waiting_for_memory_is_not_stuck_by_a_turntable(make_rig) -> None:
    rig = make_rig("p1")
    env = rig.envs["p1"]
    condition = threading.Condition()
    checks: list[str] = []
    preflight = env._queue.preflight

    def counted(job) -> None:
        with condition:
            checks.append(job.job_id)
            condition.notify_all()
        preflight(job)

    env._queue.preflight = counted

    first_attempt = threading.Event()
    gate = threading.Event()

    def fail_first(attempt: int) -> None:
        if attempt == 1:
            first_attempt.set()
            assert gate.wait(_WAIT)
            env.host.ram_gb = 1.0
            raise JobError(JobErrorKind.WORKER_UNREACHABLE, "fake retryable worker failure")

    # Hold the queue so that the hook is registered before the render can start.
    release = rig.workers.held["holder"] = threading.Event()
    holder = rig.mesh("p1", "holder")
    rig.workers.wait_started(holder)
    job = rig.render("p1", required_ram_gb=10.0)
    rig.workers.on_attempt[job.job_id] = fail_first
    release.set()
    assert first_attempt.wait(_WAIT), "the render never started"
    gate.set()
    rig.until_waiting("p1", job)  # second admission, after the retry delay
    assert rig.workers.attempts(job) == 1

    turntable = rig.turntable("p1")
    with condition:
        seen = checks.count(job.job_id)
        assert condition.wait_for(
            lambda: checks.count(job.job_id) >= seen + 2 or turntable.job_id in rig.workers.started,
            _WAIT,
        ), "the retried job stopped checking for memory"

    env.host.ram_gb = 20.0
    rig.until_state("p1", job, *_TERMINAL)
    rig.until_state("p1", turntable, *_TERMINAL)
    assert rig.record("p1", job)["state"] == "completed", rig.record("p1", job)
    assert rig.workers.attempts(job) == 2
    assert rig.workers.attempts(turntable) == 1
    _drain(rig.runner)
    assert not rig.runner.has_active_or_pending_jobs()


# --- 4. a late first scene ---------------------------------------------------------------


class _LocationWorker:
    def __init__(self, studio) -> None:
        self.studio = studio

    def invoke(self, request, job, *, queue, cancel=None):
        result = _build_location(
            self.studio.root, self.studio.store, request.record_id,
            self.studio.store.load(Location, request.record_id).version, job.run_id,
        )
        return AdapterResult(artifact_path=result.report_path, value=result)

    def close(self) -> None:
        pass


def _queued_rebuild(studio: _Studio):
    _location, token = studio.store.load_with_version(Location, "loc-test")
    return studio.runner.submit("p1", AdapterRequest(
        kind=AdapterKind.LOCATION_BUILD, payload={"run_id": "build-b"}, record_id="loc-test",
        record_version=token, episode_id=None, binding="location",
    ))


def _staleness(studio: _Studio) -> tuple[ShotStatus, set]:
    """What the existing Location-structure mechanism reports about the Shot."""
    fenced = {
        (row["shot_id"], row["version"], row["scope"])
        for plan in studio.store.cascades()
        if plan["entity_type"] == "LocationStructure"
        for row in plan["affected"]
    }
    return studio.shot().status, fenced


def test_first_scene_finishing_after_a_rebuild_is_kept_but_stale(tmp_path: Path) -> None:
    studios: dict[str, _Studio] = {}
    try:
        for order in ("scene-then-rebuild", "rebuild-before-late-scene"):
            (tmp_path / order).mkdir()
            studio = studios[order] = _Studio(tmp_path / order, with_asset=False)
            studio.runner.adapters = AdapterRegistry({
                **studio.runner.adapters._adapters,
                AdapterKind.LOCATION_BUILD: _LocationWorker(studio),
            })
            assert studio.shot().status is ShotStatus.BLOCKING
            assert not studio.store.list_shot_outputs(
                "s1", episode_id="ep1", kind=ShotOutputKind.SCENE,
            )
            studio.hold()
            if order == "scene-then-rebuild":
                scene_job = studio.post("build_scene")
                rebuild = _queued_rebuild(studio)
            else:
                rebuild = _queued_rebuild(studio)
                scene_job = studio.post("build_scene")  # composed while A is still selected
            studio.release()  # FIFO: the jobs finish in submission order

            assert studio.job(rebuild.job_id)["state"] == "completed", studio.job(rebuild.job_id)
            job = studio.job(scene_job)
            assert job["state"] == "completed", job

        late = studios["rebuild-before-late-scene"]
        receipt = json.loads(late.root.read_text(late.scene_output().relative_path))
        assert late.root.resolve(receipt["blend_path"]).is_file(), "the scene was not kept"
        assert receipt["location_structure"]["build_run_id"] != "build-b"
        assert receipt["location_current_at_completion"] is False, (
            "a scene on a superseded build was reported as current"
        )
        expected = _staleness(studios["scene-then-rebuild"])
        assert ("s1", 1, "location_structure") in expected[1]
        assert _staleness(late) == expected, "the late scene was not put through staleness"

        for studio in studios.values():
            plans = len(studio.popen.render_plans)
            rendered = studio.client.post(_render_still_url(), json={}, headers=_AUTH)
            assert rendered.status_code >= 400, rendered.text
            assert "rebuild the scene" in rendered.text, rendered.text
            assert len(studio.popen.render_plans) == plans

        # The way out that the rejection asks for works.
        late.build()
        still = late.post("render_still")
        late.drain()
        assert late.job(still)["state"] == "completed", late.job(still)
    finally:
        for studio in studios.values():
            studio.blocker.release.set()
            _bounded(lambda: studio.runner.shutdown(timeout_seconds=8), "teardown shutdown")


def _render_still_url() -> str:
    from orchestrator.api.routes import OPERATIONS

    operation = next(o for o in OPERATIONS if o.name == "render_still")
    return operation.path.format(project_id="p1", episode_id="ep1", shot_id="s1")
