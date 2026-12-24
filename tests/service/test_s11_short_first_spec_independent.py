"""S11a: short work (turntables, builds, stills, previews) goes first in the job queue.

Written from the round brief. The real JobRunner and JobQueue run against a fake worker;
no Blender, GPU or ComfyUI. Admission polls run at 20 ms instead of 1 s.
"""

from __future__ import annotations

import json
import random
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from orchestrator.api import mcp
from orchestrator.api.app import create_app
from orchestrator.domain.entities import CameraProfile, Location, Shot, ShotStatus
from orchestrator.jobs.journal import read_job
from orchestrator.jobs.lease import MemoryReading
from orchestrator.jobs.queue import AdmissionShortage
from orchestrator.platform.errors import JobError, JobErrorKind, RetryPolicy
from orchestrator.platform.settings import Settings
from orchestrator.service.runner import AdapterKind, AdapterRequest, AdapterResult, JobRunner
from tests.api.conftest import LOOPBACK_BASE, TOKEN
from tests.api.test_mcp_adapter import AppTransport, _rpc
from tests.location_support import make_location, render_request
from tests.service.conftest import Environment
from tests.service.test_adapter_integration import _advance_shot, _shot
from tests.service.test_s8_queue_recovery_spec_independent import _build_location

_WAIT = 10.0
_TERMINAL = {"completed", "failed", "cancelled"}
_GPU = {"render", "location_build", "prop_mesh", "prop_turntable"}
_FED = MemoryReading(used_mb=1200, total_mb=11940, free_mb=10740)
_STARVED = MemoryReading(used_mb=9000, total_mb=11940, free_mb=2940)


def _until(predicate, what, timeout: float = _WAIT):
    deadline = time.monotonic() + timeout
    pause = threading.Event()
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        pause.wait(0.01)
    raise AssertionError(f"timed out waiting for {what() if callable(what) else what}")


class _Rig:
    """Two projects, one runner, one fake worker for every kind.

    While ``gated`` each job blocks in the worker until the test releases it.
    """

    def __init__(self, tmp_path: Path) -> None:
        self.envs = {name: Environment(tmp_path / name) for name in ("p1", "p2")}
        self.condition = threading.Condition()
        self.started: list[str] = []
        self.gates: dict[str, threading.Event] = {}
        self.gated = True
        self.running: dict[str, str] = {}  # job_id -> project
        self.gpu_running: set[str] = set()
        self.violations: list[str] = []
        self.polls: dict[str, int] = {}
        self.serial = 0
        # name (shot id or target id) -> scripted behaviour
        self.fail_before: set[str] = set()
        self.fail_after: set[str] = set()
        self.shortages: dict[str, int] = {}
        self.delays: dict[str, float] = {}
        self.jobs: dict[str, tuple[str, object, str]] = {}  # job_id -> (project, job, name)
        self.idle: set[str] = set()  # projects whose host RAM an idle worker is holding
        self.reclaims: list[str] = []  # thread name of each call that looked for idle workers
        self.hooks: dict[str, object] = {}  # name -> run once after a passing admission check
        for env in self.envs.values():
            env._queue.admission_wait_seconds = None  # production waits without a deadline
            _shot(env.store)
            self._instrument(env._queue)
        self.runner = JobRunner(
            lambda project_id: self.envs[project_id].store, self.envs["p1"].settings,
            queue_for=lambda project_id: self.envs[project_id]._queue,
            adapters=self, clock=lambda: 1000.0,
        )

    def _instrument(self, queue) -> None:
        await_admission = queue.await_admission

        def fast(job, admit, **kwargs):
            kwargs["poll_seconds"] = 0.02
            return await_admission(job, admit, **kwargs)

        queue.await_admission = fast
        for method in ("preflight", "preflight_cpu"):
            setattr(queue, method, self._watched(getattr(queue, method)))

    def _watched(self, preflight):
        def checked(job):
            if threading.current_thread().name.startswith("adapter-"):
                with self.condition:
                    self.polls[job.job_id] = self.polls.get(job.job_id, 0) + 1
                    self.condition.notify_all()
                name = job.shot_id or job.target_id
                if name in self.fail_before:
                    raise JobError(JobErrorKind.INVALID_MANIFEST, f"scripted failure of {name}")
                if self.shortages.get(name, 0) > 0:
                    self.shortages[name] -= 1
                    raise AdmissionShortage(
                        JobErrorKind.OUT_OF_MEMORY, "scripted shortage",
                        shortage="VRAM: scripted", resource="vram", job_id=job.job_id,
                    )
            preflight(job)
            if threading.current_thread().name.startswith("adapter-"):
                hook = self.hooks.pop(job.shot_id or job.target_id, None)
                if hook is not None:
                    hook()

        return checked

    def idle_worker(self, project: str = "p1") -> None:
        """An idle worker holds host RAM: 20 GB is free until it is stopped."""
        with self.condition:
            self.idle.add(project)
            self.ram(20.0, project)
        self.envs[project]._queue.reclaim_idle_workers = lambda: self._reclaim(project)

    def _reclaim(self, project: str) -> list[tuple[str, float]]:
        caller = threading.current_thread().name
        with self.condition:
            self.reclaims.append(caller)
            if self.gpu_running:
                self.violations.append(f"idle workers stopped while a GPU job ran ({caller})")
            if project not in self.idle:
                return []
            self.idle.discard(project)
            self.ram(40.0, project)
            self.condition.notify_all()
        return [("idle fake server", 20.0)]

    # -- fake adapter registry and worker ----------------------------------------------------

    def get(self, _kind):
        return self

    def close(self) -> None:
        pass

    def _enter(self, job, queue) -> None:
        project = next(name for name, env in self.envs.items() if env._queue is queue)
        name = job.shot_id or job.target_id
        gpu = job.type in _GPU
        with self.condition:
            if project in self.running.values():
                self.violations.append(f"two jobs of {project} ran at once ({job.type} {name})")
            if gpu and self.gpu_running:
                self.violations.append(f"two GPU jobs ran at once ({job.type} {name})")
            self.running[job.job_id] = project
            if gpu:
                self.gpu_running.add(job.job_id)
            gate = self.gates.setdefault(job.job_id, threading.Event())
            if not self.gated:
                gate.set()
            self.started.append(job.job_id)
            self.condition.notify_all()
        try:
            assert gate.wait(3 * _WAIT), "test never released the fake worker"
            threading.Event().wait(self.delays.get(name, 0.0))
        finally:
            with self.condition:
                self.running.pop(job.job_id, None)
                self.gpu_running.discard(job.job_id)
                if gpu and queue.reclaim_idle_workers is not None:
                    self.idle_worker(project)  # this job's worker stays resident
                self.condition.notify_all()
        if name in self.fail_after:
            raise JobError(JobErrorKind.INVALID_MANIFEST, f"scripted adapter failure of {name}")

    def invoke(self, request, job, *, queue, cancel=None):
        self._enter(job, queue)
        env = next(env for env in self.envs.values() if env._queue is queue)
        if request.kind is AdapterKind.LOCATION_BUILD:
            result = _build_location(
                env.root, env.store, request.record_id,
                env.store.load(Location, request.record_id).version, job.run_id,
            )
            return AdapterResult(artifact_path=result.report_path, value=result)
        if request.kind is AdapterKind.PROP_MESH:
            return SimpleNamespace(mesh_path="props/x.glb", result_path="props/x.json")
        if request.kind is AdapterKind.EXPORT:
            directory = f"exports/exp-{job.job_id[:8]}"
            paths = {
                "output_path": f"{directory}/project/delivery.mp4",
                "manifest_path": f"{directory}/manifest.json",
                "receipt_path": f"{directory}/export.json",
            }
            for path in paths.values():
                env.root.write_bytes(path, b"{}\n")
            return AdapterResult(
                artifact_path=paths["output_path"],
                value={
                    "export_id": f"exp-{job.job_id[:8]}", "package_path": f"{directory}/project",
                    "publication_blockers": [], **paths,
                },
            )
        relative = f"renders/{job.shot_id}/{job.job_id}.mkv"
        env.root.write_bytes(relative, b"fake artifact " + job.job_id.encode())
        return AdapterResult(
            artifact_path=relative,
            value={"engine_id": "BLENDER_EEVEE", "engine_build": "fake-build"},
        )

    def render_turntable_managed(self, request, job, *, queue, cancel=None):
        self._enter(job, queue)
        return SimpleNamespace(image_path="props/x.png")

    # -- submissions -----------------------------------------------------------------------

    def submit(self, kind: str, project: str = "p1", *, name: str | None = None, **resources):
        env = self.envs[project]
        self.serial += 1
        if kind in ("still", "preview", "master", "scene"):
            name = name or f"shot{self.serial}"
            shot = Shot(shot_id=name, episode_id="ep1", location_id="loc-test", duration_sec=5,
                        camera_profile="dvr-2005")
            env.store.create(shot)
            _advance_shot(env.store, shot, ShotStatus.BLOCKING)
            payload = render_request(
                shot_id=name, shot_version=1, run_id=f"run{self.serial}", duration_sec=5,
                mode="master" if kind == "scene" else kind,
                camera_profile=CameraProfile(
                    camera_id="dvr-2005", profile_name="Fixture DVR camera", camera_mode="cctv",
                ),
            )
            request = env.request(
                AdapterKind.SCENE if kind == "scene" else AdapterKind.RENDER,
                record_id=name, payload=payload, **resources,
            )
        elif kind in ("mesh", "turntable"):
            name = name or f"prop{self.serial}"
            request = AdapterRequest(
                kind=AdapterKind.PROP_MESH if kind == "mesh" else AdapterKind.PROP_TURNTABLE,
                payload={}, record_id=name, record_version=0, episode_id=None,
                binding="project", **resources,
            )
        elif kind == "location":
            name = name or f"loc{self.serial}"
            env.store.create(make_location(name))
            _location, token = env.store.load_with_version(Location, name)
            request = AdapterRequest(
                kind=AdapterKind.LOCATION_BUILD, payload={"run_id": f"build{self.serial}"},
                record_id=name, record_version=token, episode_id=None, binding="location",
                **resources,
            )
        else:
            assert kind == "export", kind
            name = None
            request = env.request(AdapterKind.EXPORT, record_id="ep1", record_version=1,
                                  episode_id="ep1", **resources)
        job = self.runner.submit(project, request)
        self.jobs[job.job_id] = (project, job, name)
        return job

    # -- observing and driving -------------------------------------------------------------

    def record(self, job) -> dict:
        project = self.jobs[job.job_id][0]
        for _ in range(100):
            try:
                return read_job(self.envs[project].root, job.job_id)
            except (FileNotFoundError, PermissionError):
                threading.Event().wait(0.01)
        return read_job(self.envs[project].root, job.job_id)

    def until_state(self, job, *states):
        _until(lambda: self.record(job)["state"] in states,
               lambda: f"{states}; record: {self.record(job)}")

    def until_waiting(self, job):
        _until(lambda: self.record(job).get("waiting_for"),
               lambda: f"waiting_for; record: {self.record(job)}")

    def until_owner(self, job, project: str = "p1"):
        _until(lambda: self.runner._project_owner.get(project) == (project, job.job_id),
               f"{job.type} to take the project turn")

    def wait_polls(self, job, more: int = 5):
        with self.condition:
            target = self.polls.get(job.job_id, 0) + more
            assert self.condition.wait_for(lambda: self.polls.get(job.job_id, 0) >= target, _WAIT), (
                f"{job.type} stopped checking for resources; record: {self.record(job)}"
            )

    def wait_started(self, *jobs):
        ids = [job.job_id for job in jobs]
        with self.condition:
            assert self.condition.wait_for(lambda: len(self.started) >= len(ids), _WAIT), (
                f"expected {self.labels(ids)}; started {self.labels(self.started)}"
            )
            assert self.started == ids, (
                f"expected {self.labels(ids)}; started {self.labels(self.started)}"
            )

    def labels(self, ids) -> list[str]:
        return [f"{self.jobs[i][1].type}:{self.jobs[i][2]}" for i in ids]

    def release(self, job) -> None:
        with self.condition:
            self.gates.setdefault(job.job_id, threading.Event()).set()

    def release_all(self) -> None:
        with self.condition:
            self.gated = False
            for gate in self.gates.values():
                gate.set()

    def step_through(self, *jobs, done: int = 0) -> None:
        """Release jobs one at a time and check that exactly this order starts."""
        for index in range(done, len(jobs)):
            self.wait_started(*jobs[: index + 1])
            self.release(jobs[index])
        self.drain()
        self.wait_started(*jobs)

    def drain(self, timeout: float = 3 * _WAIT) -> None:
        errors: list[BaseException] = []

        def drain() -> None:
            try:
                self.runner.drain()
            except BaseException as error:  # noqa: BLE001 - re-raised below.
                errors.append(error)

        thread = threading.Thread(target=drain, daemon=True)
        thread.start()
        thread.join(timeout)
        assert not thread.is_alive(), "runner never drained (deadlock or lost wake-up): " + repr([
            (record["type"], record["state"], record.get("waiting_for"))
            for record in (self.record(job) for _p, job, _n in self.jobs.values())
            if record["state"] not in _TERMINAL
        ])
        errors = [error for error in errors if not isinstance(error, JobError)]
        assert not errors, errors

    def ram(self, gb: float, project: str = "p1") -> None:
        self.envs[project].host.ram_gb = gb

    def vram(self, reading: MemoryReading, project: str = "p1") -> None:
        self.envs[project].nvml.device_memory = lambda: reading

    def starve(self, resource: str) -> dict[str, float]:
        if resource == "ram":
            return {"required_ram_gb": 30.0}
        self.vram(_STARVED)
        return {"required_vram_gb": 8.0}

    def feed(self, resource: str) -> None:
        self.ram(40.0) if resource == "ram" else self.vram(_FED)

    def shutdown(self) -> None:
        self.release_all()
        self.shortages.clear()
        for name in self.envs:
            self.ram(10_000.0, name)
            self.vram(_FED, name)
        thread = threading.Thread(
            target=lambda: self.runner.shutdown(timeout_seconds=5), daemon=True,
        )
        thread.start()
        thread.join(8)


@pytest.fixture
def rig(tmp_path: Path):
    built = _Rig(tmp_path)
    yield built
    built.shutdown()


def _assert_completed(rig, *jobs) -> None:
    for job in jobs:
        if job.type in ("prop_mesh", "prop_turntable"):
            continue  # a fake prop result cannot be persisted; only scheduling matters
        record = rig.record(job)
        assert record["state"] == "completed", record


# --- 1 to 3: order ---------------------------------------------------------------------------


def test_all_short_jobs_go_first_in_submission_order_without_interrupting(rig) -> None:
    running = rig.submit("mesh")
    rig.wait_started(running)
    longs = [rig.submit("master"), rig.submit("export"), rig.submit("mesh")]
    shorts = [rig.submit(k) for k in ("location", "scene", "still", "preview", "turntable")]

    rig.wait_started(running)
    assert rig.record(running)["state"] == "running"

    rig.step_through(running, *shorts, *longs)
    _assert_completed(rig, *shorts, *longs)
    assert not rig.violations, rig.violations


def test_short_and_long_interleaved_keep_their_order_inside_each_class(rig) -> None:
    running = rig.submit("export")
    rig.wait_started(running)
    longs, shorts = [], []
    for long_kind, short_kind in zip(
        ("mesh", "master", "export", "mesh", "master"),
        ("preview", "turntable", "still", "scene", "location"),
    ):
        longs.append(rig.submit(long_kind))
        shorts.append(rig.submit(short_kind))
    rig.step_through(running, *shorts, *longs)
    assert not rig.violations, rig.violations


@pytest.mark.parametrize("short_kind", ["still", "preview"])
def test_a_master_is_long_although_it_shares_the_render_adapter(rig, short_kind) -> None:
    running = rig.submit("mesh")
    rig.wait_started(running)
    master = rig.submit("master")
    short = rig.submit(short_kind)
    rig.step_through(running, short, master)
    _assert_completed(rig, short, master)


@pytest.mark.parametrize("build_kind", ["location", "scene"])
def test_a_build_followed_by_its_still_keeps_that_order(rig, build_kind) -> None:
    running = rig.submit("mesh")
    rig.wait_started(running)
    master = rig.submit("master")
    build = rig.submit(build_kind)
    still = rig.submit("still")
    rig.step_through(running, build, still, master)
    _assert_completed(rig, build, still, master)


# --- 4: short jobs never give way to each other ----------------------------------------------


@pytest.mark.parametrize(("waiting_kind", "resource"), [
    ("still", "vram"), ("still", "ram"), ("turntable", "vram"), ("turntable", "ram"),
    ("preview", "vram"), ("scene", "ram"), ("location", "ram"), ("location", "vram"),
])
def test_a_short_job_waiting_for_memory_is_not_overtaken_by_later_short_jobs(
    rig, waiting_kind, resource,
) -> None:
    waiting = rig.submit(waiting_kind, **rig.starve(resource))
    rig.until_waiting(waiting)
    later = [rig.submit(k) for k in ("turntable", "scene", "still", "location")]
    long_job = rig.submit("export")

    rig.wait_polls(waiting)
    assert rig.started == [], rig.labels(rig.started)
    assert rig.record(waiting)["state"] == "queued"

    rig.feed(resource)
    rig.step_through(waiting, *later, long_job)
    _assert_completed(rig, waiting)
    assert not rig.violations, rig.violations


def test_a_short_job_waiting_for_the_gpu_is_not_overtaken_by_a_later_cpu_short(rig) -> None:
    holder = rig.submit("mesh", "p2")
    rig.wait_started(holder)
    still = rig.submit("still")
    rig.until_owner(still)
    scene = rig.submit("scene")
    with rig.condition:
        overtook = rig.condition.wait_for(lambda: len(rig.started) > 1, 0.5)
    assert not overtook, rig.labels(rig.started)
    rig.step_through(holder, still, scene)


# --- 5: a waiting long job gives way ----------------------------------------------------------


@pytest.mark.parametrize("short_kind", ["scene", "turntable", "still", "location"])
@pytest.mark.parametrize("long_kind", ["master", "mesh"])
def test_a_long_job_waiting_for_the_gpu_slot_gives_way(rig, long_kind, short_kind) -> None:
    holder = rig.submit("mesh", "p2")
    rig.wait_started(holder)
    long_job = rig.submit(long_kind)
    rig.until_owner(long_job)
    short = rig.submit(short_kind)

    if short_kind == "scene":
        # Needs no GPU: it must run while the other project still holds the slot.
        rig.wait_started(holder, short)
        rig.release(short)
        rig.until_state(short, *_TERMINAL)
        rig.release(holder)
        rig.step_through(holder, short, long_job, done=2)
    else:
        rig.until_owner(short)
        rig.wait_started(holder)
        rig.step_through(holder, short, long_job)
    _assert_completed(rig, short, long_job)
    assert rig.started.count(long_job.job_id) == 1
    assert not rig.violations, rig.violations


@pytest.mark.parametrize("short_kind", ["scene", "turntable", "still", "preview", "location"])
@pytest.mark.parametrize(("long_kind", "resource"), [
    ("master", "vram"), ("mesh", "vram"),
    ("master", "ram"), ("mesh", "ram"), ("export", "ram"),
])
def test_a_long_job_waiting_for_memory_gives_way_and_then_runs_once(
    rig, long_kind, resource, short_kind,
) -> None:
    long_job = rig.submit(long_kind, **rig.starve(resource))
    rig.until_waiting(long_job)
    short = rig.submit(short_kind)
    rig.wait_started(short)
    assert rig.record(long_job)["state"] == "queued"

    rig.feed(resource)
    rig.wait_polls(short, 0)
    rig.wait_started(short)  # memory is back, but running work is not interrupted
    rig.step_through(short, long_job)
    _assert_completed(rig, short, long_job)
    assert rig.started.count(long_job.job_id) == 1
    assert not rig.violations, rig.violations


# --- an idle worker holds the RAM a CPU-only short job needs -----------------------------------


def test_an_idle_worker_is_stopped_for_a_cpu_short_job(rig) -> None:
    rig.idle_worker()
    scene = rig.submit("scene", required_ram_gb=30.0)
    rig.wait_started(scene)
    rig.step_through(scene)
    _assert_completed(rig, scene)
    assert rig.reclaims, "the job ran without any idle worker being stopped"
    assert not rig.runner._gpu_lock.locked()


@pytest.mark.parametrize("long_kind", ["master", "mesh"])
def test_an_idle_worker_is_stopped_for_a_cpu_short_job_a_long_job_gave_way_to(
    rig, long_kind,
) -> None:
    rig.idle_worker()
    queue = rig.envs["p1"]._queue
    stop_idle = queue.reclaim_idle_workers
    long_ids: list[str] = []

    def keeping_its_own_worker():
        # A GPU job never stops its own resident worker, so it gains nothing here.
        caller = threading.current_thread().name
        return [] if any(job_id in caller for job_id in long_ids) else stop_idle()

    queue.reclaim_idle_workers = keeping_its_own_worker
    long_job = rig.submit(long_kind, required_ram_gb=30.0)
    long_ids.append(long_job.job_id)
    rig.until_waiting(long_job)
    scene = rig.submit("scene", required_ram_gb=30.0)

    rig.wait_started(scene)
    rig.step_through(scene, long_job)
    _assert_completed(rig, scene, long_job)
    assert not rig.violations, rig.violations
    assert not rig.runner._gpu_lock.locked()


def test_idle_workers_are_left_alone_while_another_job_holds_the_gpu_slot(rig) -> None:
    holder = rig.submit("mesh", "p2")
    rig.wait_started(holder)
    rig.idle_worker()
    scene = rig.submit("scene", required_ram_gb=30.0)
    rig.until_waiting(scene)
    rig.wait_polls(scene)
    assert rig.reclaims == [], "a worker was stopped under another job's GPU slot"
    assert rig.started == [holder.job_id]

    rig.release(holder)
    rig.wait_started(holder, scene)
    rig.step_through(holder, scene, done=1)
    _assert_completed(rig, scene)
    assert not rig.violations, rig.violations


# --- a short job arrives during a passing admission check --------------------------------------


@pytest.mark.parametrize("short_kind", ["scene", "still", "turntable", "location"])
@pytest.mark.parametrize("long_kind", ["master", "mesh", "export"])
def test_a_short_job_submitted_during_a_passing_admission_check_starts_first(
    rig, long_kind, short_kind,
) -> None:
    inside, resume = threading.Event(), threading.Event()

    def hold() -> None:
        inside.set()
        assert resume.wait(_WAIT), "test never resumed the admission check"

    # Export has no shot or target name, so its hook is keyed by None.
    name = None if long_kind == "export" else "the-long-job"
    rig.hooks[name] = hold
    long_job = rig.submit(long_kind, name=name)
    assert inside.wait(_WAIT), "the long job never reached its admission check"
    short = rig.submit(short_kind)
    resume.set()

    rig.step_through(short, long_job)
    _assert_completed(rig, short, long_job)
    assert rig.started.count(long_job.job_id) == 1
    assert not rig.violations, rig.violations


# --- a long job waiting to retry keeps its turn ------------------------------------------------


@pytest.mark.parametrize("retry_wait", ["backoff-delay", "memory"])
def test_a_long_job_waiting_to_retry_keeps_the_turn_and_is_reported_ahead(
    rig, tmp_path, monkeypatch, retry_wait,
) -> None:
    delaying, resume = threading.Event(), threading.Event()
    if retry_wait == "memory":
        resume.set()  # no delay; the second attempt then waits for memory

    def held_delay(_policy, _failed_attempts) -> float:
        delaying.set()
        assert resume.wait(2 * _WAIT), "test never ended the retry delay"
        return 0.0

    monkeypatch.setattr(RetryPolicy, "delay_before_retry", held_delay)
    rig.gated = False
    attempts: list[str] = []
    enter = rig._enter
    name = "the-retrier"

    def fail_once(job, queue) -> None:
        enter(job, queue)
        attempts.append(job.job_id)
        if len(attempts) == 1:
            if retry_wait == "memory":
                rig.shortages[name] = 10**9
            raise JobError(JobErrorKind.WORKER_UNREACHABLE, "scripted, retryable")

    rig._enter = fail_once
    long_job = rig.submit("master", name=name)
    try:
        assert delaying.wait(_WAIT), f"no retry: {rig.record(long_job)}"
        if retry_wait == "memory":
            rig.until_waiting(long_job)
        short = rig.submit("still")
        rig.until_state(short, "queued")
        with rig.condition:
            overtook = rig.condition.wait_for(lambda: short.job_id in rig.started, 0.5)
        assert not overtook, "a short job ran while the long job held its retry"
        report = _report(rig, tmp_path)
        if retry_wait == "memory":
            assert report[long_job.job_id]["state"] == "queued", report[long_job.job_id]
        # A job still reported as running has no jobs_ahead at all.
        assert report[long_job.job_id].get("jobs_ahead", 0) == 0, report[long_job.job_id]
        assert report[short.job_id]["jobs_ahead"] == 1, report[short.job_id]
    finally:
        rig.shortages[name] = 0
        resume.set()
    rig.drain()
    rig.wait_started(long_job, long_job, short)
    _assert_completed(rig, long_job, short)


# --- 6: liveness under random load ------------------------------------------------------------

_KINDS = (
    "mesh", "export", "master", "still", "preview", "scene", "location", "turntable",
)


@pytest.mark.parametrize(("seed", "memory"), [
    (11, "comes-and-goes"), (2024, "comes-and-goes"), (31337, "comes-and-goes"),
    (90210, "comes-and-goes"), (424242, "comes-and-goes"), (7777777, "comes-and-goes"),
    (5, "idle-worker"), (606, "idle-worker"), (70707, "idle-worker"),
])
def test_random_load_always_finishes_and_never_overlaps(rig, seed, memory) -> None:
    print(f"stress seed {seed} ({memory})")
    rng = random.Random(seed)
    stop = threading.Event()
    cancel_requested: set[str] = set()
    cancel_threads: list[threading.Thread] = []

    def submit(project: str, *, wave: int):
        kind = rng.choice(_KINDS)
        name = f"{kind}-{wave}-{rig.serial}"
        resources = {}
        if kind != "export":
            roll = rng.random()
            if roll < 0.08:
                rig.fail_before.add(name)
            elif roll < 0.16:
                rig.fail_after.add(name)
            if rng.random() < 0.25:
                rig.shortages[name] = rng.randint(1, 8)
            rig.delays[name] = rng.random() * 0.01
        # With an idle worker, only jobs whose waits stop workers may need the RAM.
        needy = memory == "comes-and-goes" or kind != "export"
        if rng.random() < 0.2 and needy:
            resources["required_ram_gb"] = 30.0  # short whenever the host has only 20 GB
        return rig.submit(kind, project, name=name, **resources)

    def cancel(job) -> None:
        if job.job_id in cancel_requested:
            return
        cancel_requested.add(job.job_id)
        project = rig.jobs[job.job_id][0]
        thread = threading.Thread(
            target=lambda: rig.runner.cancel(project, job.job_id, wait_timeout=0.0), daemon=True,
        )
        cancel_threads.append(thread)
        thread.start()

    def memory_comes_and_goes() -> None:
        chaos = random.Random(seed + 1)
        while not stop.is_set():
            project = chaos.choice(("p1", "p2"))
            rig.ram(chaos.choice((20.0, 40.0)), project)
            stop.wait(chaos.random() * 0.05)
        for project in rig.envs:
            rig.ram(40.0, project)

    rig.gated = False
    if memory == "idle-worker":
        for project in rig.envs:
            rig.idle_worker(project)
        memory_comes_and_goes = stop.wait
    chaos_thread = threading.Thread(target=memory_comes_and_goes, daemon=True)
    chaos_thread.start()
    try:
        for index in range(36):
            submit(("p1", "p2")[index % 2], wave=1)
            if rng.random() < 0.3:
                cancel(rng.choice([job for _p, job, _n in rig.jobs.values()]))
            if rng.random() < 0.5:
                stop.wait(rng.random() * 0.03)
        # Cancel some jobs that are seen waiting for resources.
        for _ in range(12):
            waiting = [
                job for _p, job, _n in list(rig.jobs.values())
                if rig.record(job).get("waiting_for")
            ]
            if waiting and rng.random() < 0.7:
                cancel(rng.choice(waiting))
            submit(rng.choice(("p1", "p2")), wave=2)
            stop.wait(rng.random() * 0.03)
    finally:
        stop.set()
        chaos_thread.join(_WAIT)

    try:
        rig.drain(timeout=25)
    except AssertionError as error:
        raise AssertionError(f"seed {seed}: {error}") from error
    for thread in cancel_threads:
        thread.join(_WAIT)
        assert not thread.is_alive(), f"seed {seed}: a cancel call hung"

    assert not rig.violations, f"seed {seed}: {rig.violations}"
    for job_id, (_project, job, name) in rig.jobs.items():
        record = rig.record(job)
        runs = rig.started.count(job_id)
        context = f"seed {seed}: {job.type} {name} runs={runs} {record}"
        assert record["state"] in _TERMINAL, context
        assert runs <= 1, context
        if record["state"] == "completed":
            assert runs == 1, context
        if job_id not in cancel_requested:
            assert record["state"] != "cancelled", context
            if name in rig.fail_before:
                assert runs == 0 and record["state"] == "failed", context
            elif name in rig.fail_after:
                assert runs == 1 and record["state"] == "failed", context
            else:
                assert runs == 1, context
                if job.type not in ("prop_mesh", "prop_turntable"):
                    assert record["state"] == "completed", context
    assert not rig.runner.has_active_or_pending_jobs(), f"seed {seed}"
    assert not rig.runner._gpu_lock.locked(), f"seed {seed}: GPU slot left locked"


# --- 7 and 8: the job report ------------------------------------------------------------------


def _report(rig, tmp_path) -> dict[str, dict]:
    app = create_app(
        settings=Settings(project_root=tmp_path), token=TOKEN, job_runner=rig.runner,
        setup_status_provider=lambda _s: {"stages": []},
    )
    client = TestClient(app, base_url=LOOPBACK_BASE, raise_server_exceptions=False)
    response = mcp.McpServer(AppTransport(client)).handle(_rpc(
        "tools/call", request_id=1,
        params={"name": "pipeline_report_jobs",
                "arguments": {"project_id": "p1", "limit": 100}},
    ))
    assert response is not None and not response["result"].get("isError"), response
    body = json.loads("".join(
        block["text"] for block in response["result"]["content"] if block.get("type") == "text"
    ))
    rows = body.get("body", body)["jobs"]
    return {
        job_id: row
        for job_id in rig.jobs
        for row in rows
        if job_id.startswith(row["job_id"])
    }


def test_jobs_ahead_agrees_with_the_real_start_order_of_a_mixed_queue(rig, tmp_path) -> None:
    running = rig.submit("mesh")
    rig.wait_started(running)
    queued = [
        rig.submit(k) for k in (
            "master", "location", "export", "scene", "mesh", "still", "preview", "master",
            "turntable",
        )
    ]
    report = _report(rig, tmp_path)
    ahead = {job.job_id: report[job.job_id].get("jobs_ahead") for job in queued}

    rig.release_all()
    rig.drain()

    assert len(rig.started) == len(queued) + 1
    assert ahead == {job_id: position for position, job_id in enumerate(rig.started) if position}


def test_jobs_ahead_counts_a_waiting_long_job_behind_later_short_jobs(rig, tmp_path) -> None:
    waiting = rig.submit("master", required_ram_gb=30.0)
    rig.until_waiting(waiting)
    first = rig.submit("still")
    rig.wait_started(first)
    second = rig.submit("scene")

    report = _report(rig, tmp_path)
    assert report[second.job_id]["jobs_ahead"] == 1
    assert report[waiting.job_id]["jobs_ahead"] == 2

    rig.ram(40.0)
    rig.step_through(first, second, waiting)


_DAMAGE = {
    "missing": None,
    "empty": b"",
    "truncated": b'{"schema_version": 1, "payload": {"mode": "st',
    "not-utf8": b"\xff\xfe\x00garbage",
    "a-list": b"[1, 2]",
    "no-payload": b"{}",
    "payload-number": b'{"payload": 5}',
    "request-null": b'{"payload": {"request": null}}',
    "mode-number": b'{"payload": {"mode": 7}}',
    "mode-null": b'{"payload": {"mode": null}}',
    "mode-list": b'{"payload": {"mode": ["still"]}}',
    "mode-object": b'{"payload": {"mode": {"name": "still"}}}',
}


@pytest.mark.parametrize("damage", list(_DAMAGE))
@pytest.mark.parametrize("render_kind", ["still", "master"])
def test_the_report_survives_a_missing_or_damaged_request_file(
    rig, tmp_path, render_kind, damage,
) -> None:
    running = rig.submit("mesh")
    rig.wait_started(running)
    render = rig.submit(render_kind)
    other = rig.submit("export")
    saved = rig.envs["p1"].root.path / "state" / "jobs" / "requests" / f"{render.job_id}.json"
    assert saved.is_file(), "the fixture no longer matches where requests are saved"
    original = saved.read_bytes()
    if _DAMAGE[damage] is None:
        saved.unlink()
    else:
        saved.write_bytes(_DAMAGE[damage])

    try:
        report = _report(rig, tmp_path)
    finally:
        saved.write_bytes(original)

    assert set(report) == {running.job_id, render.job_id, other.job_id}
    assert report[render.job_id]["state"] == "queued"
    assert sorted(report[j.job_id]["jobs_ahead"] for j in (render, other)) == [1, 2]
    rig.release_all()
    rig.drain()
