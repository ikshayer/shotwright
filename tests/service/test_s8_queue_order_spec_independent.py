"""S11a/S8 item 1: queued short jobs go ahead of queued or waiting long jobs.

Written from the spec. The real JobRunner and JobQueue run against a fake worker
that blocks each job on its own event, so start order is deterministic.
"""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from orchestrator.api import mcp
from orchestrator.api.app import create_app
from orchestrator.jobs.lease import MemoryReading
from orchestrator.platform.errors import JobError
from orchestrator.platform.settings import Settings
from orchestrator.service.runner import AdapterResult
from tests.api.conftest import LOOPBACK_BASE, TOKEN
from tests.api.test_mcp_adapter import AppTransport, _rpc
from tests.service.conftest import Environment
from tests.service.test_adapter_integration import (  # noqa: F401  (autouse fixture)
    _render_payloads,
    _shot,
)

_WAIT = 8.0
_TERMINAL = {"completed", "failed", "cancelled"}


class _Gated:
    """One fake worker for every kind: each job records its start, then waits for release."""

    def __init__(self, base) -> None:
        self.base = base
        self.condition = threading.Condition()
        self.started: list[str] = []
        self.gates: dict[str, threading.Event] = {}
        self.open = False
        self.active = 0
        self.max_active = 0

    def _enter(self, job) -> None:
        with self.condition:
            gate = self.gates.setdefault(job.job_id, threading.Event())
            if self.open:
                gate.set()
            self.started.append(job.job_id)
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            self.condition.notify_all()
        released = gate.wait(3 * _WAIT)
        with self.condition:
            self.active -= 1
            self.condition.notify_all()
        if not released:
            raise AssertionError("test never released the fake worker")

    def wait_started(self, count: int) -> list[str]:
        with self.condition:
            assert self.condition.wait_for(lambda: len(self.started) >= count, _WAIT), (
                f"only {len(self.started)} of {count} jobs started"
            )
            return list(self.started)

    def release(self, job) -> None:
        with self.condition:
            self.gates.setdefault(job.job_id, threading.Event()).set()

    def release_all(self) -> None:
        with self.condition:
            self.open = True
            for gate in self.gates.values():
                gate.set()

    def invoke(self, request, job, *, queue, cancel=None):
        self._enter(job)
        kind = request.kind.value
        if kind == "prop_mesh":
            return SimpleNamespace(mesh_path="props/x.glb", result_path="props/x.json")
        if kind == "export":
            eid = f"exp-{job.job_id[:8]}"
            directory = f"exports/{eid}"
            output_path = f"{directory}/project/delivery.mp4"
            manifest_path = f"{directory}/manifest.json"
            receipt_path = f"{directory}/export.json"
            self.base.root.write_bytes(output_path, b"fake export " + job.job_id.encode())
            self.base.root.write_text(manifest_path, "{}\n")
            self.base.root.write_text(receipt_path, "{}\n")
            return AdapterResult(
                artifact_path=output_path,
                value={
                    "export_id": eid,
                    "package_path": f"{directory}/project",
                    "output_path": output_path,
                    "manifest_path": manifest_path,
                    "receipt_path": receipt_path,
                    "publication_blockers": [],
                },
            )
        relative = f"renders/s1/{job.job_id}.mkv"
        self.base.root.write_bytes(relative, b"fake artifact " + job.job_id.encode())
        return AdapterResult(
            artifact_path=relative,
            value={"engine_id": "BLENDER_EEVEE", "engine_build": "fake-build"},
        )

    def render_turntable_managed(self, request, job, *, queue, cancel=None):
        self._enter(job)
        return SimpleNamespace(image_path="props/x.png")

    def close(self) -> None:
        self.base.close()


@pytest.fixture
def env(tmp_path) -> Environment:
    # The API addresses a project by its folder name.
    built = Environment(tmp_path / "p1")
    # Production waits for resources without a deadline; the shared fixture does not wait.
    built._queue.admission_wait_seconds = None
    return built


@pytest.fixture
def workers(env):
    gated = _Gated(env.adapter)
    env.registry.adapter = gated
    _shot(env.store)
    yield gated
    gated.release_all()
    env.host.ram_gb = 10_000.0
    env.host.disk_gb = 10_000.0
    env.nvml.device_memory = lambda: MemoryReading(used_mb=1200, total_mb=11940, free_mb=10740)
    try:
        env.runner.shutdown(timeout_seconds=10)
    except Exception:  # noqa: BLE001 - teardown only; the test already judged the behaviour.
        pass


def _turntable(env, name: str, **resources):
    return env.runner.submit("p1", env.AdapterRequest(
        kind=env.AdapterKind.PROP_TURNTABLE, payload={}, record_id=name, record_version=0,
        episode_id=None, binding="project", **resources,
    ))


def _mesh(env, name: str, **resources):
    return env.runner.submit("p1", env.AdapterRequest(
        kind=env.AdapterKind.PROP_MESH, payload={}, record_id=name, record_version=0,
        episode_id=None, binding="project", **resources,
    ))


def _render(env, **resources):
    return env.runner.submit("p1", env.request(**resources))


def _export(env, **resources):
    return env.runner.submit("p1", env.request(
        env.AdapterKind.EXPORT, record_id="ep1", record_version=1, episode_id="ep1", **resources,
    ))


_LONG = {"render": _render, "mesh": lambda env, **kw: _mesh(env, "mesh-long", **kw), "export": _export}


def _until(predicate, what: str):
    deadline = time.monotonic() + _WAIT
    pause = threading.Event()
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        pause.wait(0.02)
    raise AssertionError(f"timed out waiting for {what}")


def _persisted(env, job):
    # The shared helper scans every file; the GPU lease file can vanish between the scan
    # and the read, so that one race is retried.
    for _ in range(50):
        try:
            return env.persisted_job(job.job_id)
        except FileNotFoundError:
            threading.Event().wait(0.02)
    return env.persisted_job(job.job_id)


def _state(env, job) -> str:
    return _persisted(env, job).state


def _until_state(env, job, *states):
    _until(lambda: _state(env, job) in states, f"job to reach {states}; is {_state(env, job)}")


def _until_waiting(env, job):
    _until(lambda: _persisted(env, job).waiting_for, "job to report waiting_for")


def _finish(env, workers) -> None:
    workers.release_all()
    drainer_error: list[BaseException] = []

    def drain() -> None:
        try:
            env.runner.drain()
        except JobError:
            pass  # fake prop results may fail to persist; scheduling is what is tested
        except BaseException as error:  # noqa: BLE001
            drainer_error.append(error)

    thread = threading.Thread(target=drain, daemon=True)
    thread.start()
    thread.join(3 * _WAIT)
    assert not thread.is_alive(), "runner never drained (deadlock or lost wakeup)"
    assert not drainer_error, drainer_error


# --- order between and within the classes ------------------------------------------------


@pytest.mark.parametrize("long_kind", ["render", "mesh", "export"])
def test_turntables_start_before_earlier_queued_long_jobs_without_interrupting(
    env, workers, long_kind,
) -> None:
    running = _LONG[long_kind](env)
    workers.wait_started(1)
    a, b = _LONG[long_kind](env), _LONG[long_kind](env)
    t1, t2 = _turntable(env, "t1"), _turntable(env, "t2")

    assert workers.started == [running.job_id], "nothing may start beside the running job"
    assert _state(env, running) == "running"

    expected = [running, t1, t2, a, b]
    for index, job in enumerate(expected):
        order = workers.wait_started(index + 1)
        assert order == [item.job_id for item in expected[: index + 1]]
        assert workers.active == 1
        workers.release(job)
    _finish(env, workers)
    assert workers.max_active == 1, "jobs overlapped on the execution lane"


def test_order_holds_within_each_class_over_many_submissions(env, workers) -> None:
    running = _render(env)
    workers.wait_started(1)
    longs, shorts = [], []
    for index in range(6):
        longs.append(_render(env) if index % 2 else _mesh(env, f"m{index}"))
        shorts.append(_turntable(env, f"t{index}"))

    _finish(env, workers)

    assert workers.started == [job.job_id for job in (running, *shorts, *longs)]
    assert workers.max_active == 1


def test_a_turntable_submitted_later_still_goes_ahead_of_queued_longs(env, workers) -> None:
    running = _render(env)
    workers.wait_started(1)
    a, b = _render(env), _render(env)
    t1 = _turntable(env, "t1")
    workers.release(running)
    workers.wait_started(2)
    t2 = _turntable(env, "t2")  # arrives while t1 runs
    _finish(env, workers)
    assert workers.started == [running.job_id, t1.job_id, t2.job_id, a.job_id, b.job_id]


# --- going ahead of a long job that only waits for resources -----------------------------


def _starve(env, resource: str) -> dict[str, float]:
    if resource == "ram":
        return {"required_ram_gb": 30.0}
    if resource == "disk":
        return {"required_disk_gb": 200.0}
    env.nvml.device_memory = lambda: MemoryReading(used_mb=9000, total_mb=11940, free_mb=2940)
    return {"required_vram_gb": 8.0}


def _feed(env, resource: str) -> None:
    if resource == "ram":
        env.host.ram_gb = 40.0
    elif resource == "disk":
        env.host.disk_gb = 1000.0
    else:
        env.nvml.device_memory = lambda: MemoryReading(used_mb=1200, total_mb=11940, free_mb=10740)


@pytest.mark.parametrize(("long_kind", "resource"), [
    ("render", "ram"), ("render", "vram"), ("render", "disk"),
    ("mesh", "ram"), ("mesh", "vram"), ("export", "ram"), ("export", "disk"),
])
def test_turntable_passes_a_resource_waiting_long_job_which_later_runs_once(
    env, workers, long_kind, resource,
) -> None:
    waiting = _LONG[long_kind](env, **_starve(env, resource))
    _until_waiting(env, waiting)
    assert workers.started == []

    short = _turntable(env, "t1")
    workers.wait_started(1)
    assert workers.started == [short.job_id]
    assert _state(env, waiting) == "queued"
    workers.release(short)
    _until_state(env, short, *_TERMINAL)

    _feed(env, resource)
    _finish(env, workers)

    assert workers.started == [short.job_id, waiting.job_id], "the long job must run exactly once"
    if long_kind != "mesh":
        assert _state(env, waiting) == "completed", _persisted(env, waiting).error_message
    assert workers.max_active == 1


def test_a_later_long_job_does_not_overtake_a_waiting_one(env, workers) -> None:
    waiting = _render(env, required_ram_gb=30.0)
    _until_waiting(env, waiting)
    later = _render(env)  # fits in memory, but is the same class
    shorts = []
    for index in range(3):
        short = _turntable(env, f"t{index}")
        shorts.append(short)
        workers.wait_started(index + 1)
        assert workers.started[-1] == short.job_id
        workers.release(short)
        _until_state(env, short, *_TERMINAL)
    assert later.job_id not in workers.started

    env.host.ram_gb = 40.0
    _finish(env, workers)

    assert workers.started == [*(s.job_id for s in shorts), waiting.job_id, later.job_id]


def test_memory_freeing_while_a_turntable_runs_does_not_start_the_long_job_beside_it(
    env, workers,
) -> None:
    waiting = _render(env, required_ram_gb=30.0)
    _until_waiting(env, waiting)
    short = _turntable(env, "t1")
    workers.wait_started(1)
    env.host.ram_gb = 40.0
    # Give the waiting job several admission polls in which it could wrongly start.
    with workers.condition:
        overlapped = workers.condition.wait_for(lambda: len(workers.started) > 1, 2.5)
    assert not overlapped, "the long job ran beside a turntable holding the GPU"
    workers.release(short)
    _finish(env, workers)
    assert workers.started == [short.job_id, waiting.job_id]
    assert workers.max_active == 1


# --- cancellation and shutdown ------------------------------------------------------------


@pytest.mark.parametrize("victim_name", ["a", "b", "t1", "t2"])
def test_cancelling_a_queued_job_of_either_class_does_not_block_the_rest(
    env, workers, victim_name,
) -> None:
    running = _render(env)
    workers.wait_started(1)
    jobs = {"a": _render(env), "b": _mesh(env, "b"),
            "t1": _turntable(env, "t1"), "t2": _turntable(env, "t2")}
    env.runner.cancel("p1", jobs[victim_name].job_id)
    _finish(env, workers)

    expected = [jobs[n].job_id for n in ("t1", "t2", "a", "b") if n != victim_name]
    assert workers.started == [running.job_id, *expected]
    assert _state(env, jobs[victim_name]) == "cancelled"


@pytest.mark.parametrize("long_kind", ["render", "export"])
def test_cancelling_the_waiting_long_job_lets_the_next_ones_run(env, workers, long_kind) -> None:
    waiting = _LONG[long_kind](env, required_ram_gb=30.0)
    _until_waiting(env, waiting)
    later = _render(env)
    env.runner.cancel("p1", waiting.job_id)
    _until_state(env, waiting, "cancelled")
    short = _turntable(env, "t1")
    _finish(env, workers)
    assert sorted(workers.started) == sorted([later.job_id, short.job_id])
    assert _state(env, later) == "completed"


@pytest.mark.parametrize("long_kind", ["render", "export", "mesh"])
def test_cancelling_a_long_job_that_stepped_aside_for_a_turntable(env, workers, long_kind) -> None:
    waiting = _LONG[long_kind](env, required_ram_gb=30.0)
    _until_waiting(env, waiting)
    short = _turntable(env, "t1")
    workers.wait_started(1)
    later = _render(env)

    env.runner.cancel("p1", waiting.job_id)
    _until_state(env, waiting, *_TERMINAL)  # must not need the turntable to finish
    assert _state(env, waiting) == "cancelled", _persisted(env, waiting).error_message

    _finish(env, workers)
    assert workers.started == [short.job_id, later.job_id]
    assert _state(env, later) == "completed"


def test_cancelling_a_memory_waiting_turntable_unblocks_the_long_jobs(env, workers) -> None:
    short = _turntable(env, "t1", required_ram_gb=30.0)
    _until_waiting(env, short)
    long_job = _render(env)
    env.runner.cancel("p1", short.job_id)
    _until_state(env, short, "cancelled")
    _finish(env, workers)
    assert workers.started == [long_job.job_id]
    assert _state(env, long_job) == "completed"


def test_cancelling_the_running_turntable_leaves_the_waiting_long_job_waiting(
    env, workers,
) -> None:
    waiting = _render(env, required_ram_gb=30.0)
    _until_waiting(env, waiting)
    short = _turntable(env, "t1")
    workers.wait_started(1)
    env.runner.cancel("p1", short.job_id, wait_timeout=0.0)
    workers.release(short)
    _until_state(env, short, *_TERMINAL)
    env.host.ram_gb = 40.0
    _finish(env, workers)
    assert workers.started == [short.job_id, waiting.job_id]
    assert _state(env, waiting) == "completed"


@pytest.mark.parametrize("with_turntable", [False, True])
def test_shutdown_while_a_long_job_waits_leaves_no_stuck_job(env, workers, with_turntable) -> None:
    waiting = _render(env, required_ram_gb=30.0)
    _until_waiting(env, waiting)
    jobs = [waiting, _render(env)]
    if with_turntable:
        short = _turntable(env, "t1")
        workers.wait_started(1)
        jobs.append(short)
    result: list[list[str]] = []
    stopper = threading.Thread(
        target=lambda: result.append(env.runner.shutdown(timeout_seconds=6)), daemon=True,
    )
    stopper.start()
    if with_turntable:
        _until_state(env, waiting, "cancelled")
        workers.release_all()
    stopper.join(3 * _WAIT)
    assert not stopper.is_alive(), "shutdown hung"
    # The returned "unconfirmed" list is not asserted: it is filled from each job's state
    # at the instant of the cancel request, which predates this round.
    assert result, "shutdown raised"
    assert not env.runner.has_active_or_pending_jobs(), "a job stayed stuck in the runner"
    for job in jobs:
        assert _state(env, job) in _TERMINAL


# --- jobs_ahead reports the real order ----------------------------------------------------


def _jobs_ahead(env, tmp_path) -> dict[str, int]:
    app = create_app(
        settings=Settings(project_root=tmp_path), token=TOKEN, job_runner=env.runner,
        setup_status_provider=lambda _s: {"stages": []},
    )
    client = TestClient(app, base_url=LOOPBACK_BASE, raise_server_exceptions=False)
    response = mcp.McpServer(AppTransport(client)).handle(_rpc(
        "tools/call", request_id=1,
        params={"name": "pipeline_report_jobs", "arguments": {"project_id": "p1"}},
    ))
    assert response is not None and not response["result"].get("isError"), response
    import json

    body = json.loads("".join(
        b["text"] for b in response["result"]["content"] if b.get("type") == "text"
    ))
    rows = body.get("body", body)["jobs"]
    return {row["job_id"]: row.get("jobs_ahead", 0) for row in rows if row["state"] == "queued"}


def _ahead_of(snapshot: dict[str, int], job) -> int:
    matches = [v for k, v in snapshot.items() if job.job_id.startswith(k) or k.startswith(job.job_id)]
    assert len(matches) == 1, f"job not reported as queued: {snapshot}"
    return matches[0]


def test_jobs_ahead_matches_the_order_jobs_actually_start(env, workers, tmp_path) -> None:
    running = _render(env)
    workers.wait_started(1)
    a, b = _render(env), _mesh(env, "b")
    t1, t2 = _turntable(env, "t1"), _turntable(env, "t2")

    snapshot = _jobs_ahead(env, tmp_path)

    assert [_ahead_of(snapshot, j) for j in (t1, t2, a, b)] == [1, 2, 3, 4]
    _finish(env, workers)
    assert workers.started == [running.job_id, t1.job_id, t2.job_id, a.job_id, b.job_id]


def test_jobs_ahead_of_a_turntable_ignores_a_waiting_long_job(env, workers, tmp_path) -> None:
    waiting = _render(env, required_ram_gb=30.0)
    _until_waiting(env, waiting)
    t1 = _turntable(env, "t1")
    workers.wait_started(1)
    t2 = _turntable(env, "t2")

    snapshot = _jobs_ahead(env, tmp_path)

    assert _ahead_of(snapshot, t2) == 1  # only the running t1
    assert _ahead_of(snapshot, waiting) == 2  # t1 and t2 both go first
    env.host.ram_gb = 40.0
    _finish(env, workers)
    assert workers.started == [t1.job_id, t2.job_id, waiting.job_id]
