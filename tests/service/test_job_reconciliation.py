"""Restart recovery and runtime ownership, with no adapter or GPU processes."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import psutil
import pytest

from orchestrator.domain.base import ShotStatus
from orchestrator.domain.entities import Episode, GenerationRun, Job, Project, Shot
from orchestrator.domain.state import TransitionContext, check_transition
from orchestrator.jobs.journal import append_job, read_job
from orchestrator.jobs.runtime_ownership import RUNTIME_OWNER_FILE
from orchestrator.platform.containment import ProjectRoot
from orchestrator.platform.settings import Settings
from orchestrator.service.runner import (
    AdapterKind,
    AdapterRegistry,
    AdapterRequest,
    JobRunner,
    _write_recovery_request,
)
from orchestrator.store.json_store import ProjectStore, VersionConflict


def _environment(tmp_path: Path) -> SimpleNamespace:
    project_path = tmp_path / "project"
    project_path.mkdir(parents=True)
    root = ProjectRoot(project_path)
    store = ProjectStore(root)
    store.save(Project(project_id="p1", title="reconciliation test"), expected_version=0)
    settings = Settings(project_root=project_path)
    runner = JobRunner(
        lambda _project_id: store,
        settings,
        queue_for=lambda _project_id: None,
        adapters=AdapterRegistry(),
    )
    return SimpleNamespace(root=root, store=store, settings=settings, runner=runner)


def _dead_process_identity() -> tuple[int, float]:
    process = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        pid = process.pid
        created = psutil.Process(pid).create_time()
        process.terminate()
        process.wait(timeout=10)
        return pid, created
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=10)


def _live_process() -> tuple[subprocess.Popen[bytes], float]:
    process = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return process, psutil.Process(process.pid).create_time()


def _journal_job(root: ProjectRoot, job: Job, request: AdapterRequest | None = None) -> None:
    root.make_dir("state/jobs")
    if request is not None:
        _write_recovery_request(root, job.job_id, request)
    append_job(root, job)


def _queued_scene_job(env: SimpleNamespace, job_id: str) -> tuple[Job, AdapterRequest]:
    job = Job(
        job_id=job_id,
        type=AdapterKind.SCENE.value,
        owner_pid=env.runner.owner_pid,
        owner_create_time=env.runner.owner_create_time,
        shot_id="missing-shot",
        episode_id="missing-episode",
        run_id=f"scene-run-{job_id}",
        state="queued",
    )
    request = _scene_request()
    _journal_job(env.root, job, request)
    with env.runner._condition:
        env.runner._pending.append(("p1", request, job))
    return job, request


def _stop_dispatcher(env: SimpleNamespace) -> None:
    with env.runner._condition:
        env.runner._closed = True
        env.runner._condition.notify_all()
    env.runner._worker.join(timeout=2)
    assert not env.runner._worker.is_alive(), "job dispatcher did not stop"


def _scene_request() -> AdapterRequest:
    return AdapterRequest(
        kind=AdapterKind.SCENE,
        payload={"request": {"shot_id": "missing-shot"}},
        record_id="missing-shot",
        record_version=1,
        episode_id="missing-episode",
    )


def _write_runtime_owner(
    root: ProjectRoot,
    relative: str,
    pid: int,
    created: float,
    *,
    worker_state: str = "stopped",
) -> None:
    root.make_dir(relative)
    root.write_text(
        f"{relative}/{RUNTIME_OWNER_FILE}",
        json.dumps({
            "schema_version": 1,
            "owner_pid": pid,
            "owner_create_time": created,
            "worker_state": worker_state,
            "worker_pid": None,
            "worker_create_time": None,
        }),
    )


def test_dead_prop_job_discards_staged_mesh_and_writes_terminal_receipt(tmp_path: Path) -> None:
    from orchestrator.adapters.comfyui.trellis_runner import TrellisMeshRequest

    env = _environment(tmp_path)
    owner_pid, owner_created = _dead_process_identity()
    job = Job(
        job_id="dead-prop-job",
        type=AdapterKind.PROP_MESH.value,
        owner_pid=owner_pid,
        owner_create_time=owner_created,
        target_id="mesh-run-1",
        run_id="mesh-run-1",
        attempts=1,
        state="running",
    )
    request = AdapterRequest(
        kind=AdapterKind.PROP_MESH,
        payload={"request": TrellisMeshRequest(
            run_id="mesh-run-1",
            reference_asset_id="ref-1",
            reference_path="props/references/ref-1/run-ref/reference.png",
            reference_sha256="a" * 64,
            detail="standard",
            seed=70707,
        )},
        record_id="mesh-run-1",
        record_version=0,
        binding="project",
    )
    staged_mesh = "props/meshes/mesh-run-1/mesh.glb"
    env.root.write_bytes(staged_mesh, b"partial mesh")
    _journal_job(env.root, job, request)

    env.root.make_dir("jobs")
    env.root.write_with("jobs/gpu_lease.lock", lambda path: path.open("xb").close())
    env.root.write_text("jobs/gpu_lease.json", json.dumps({
        "pid": owner_pid,
        "pid_create_time": owner_created,
        "heartbeat": time.monotonic() - 120,
        "ttl": 1,
        "token": "old-lease",
    }))

    try:
        report = env.runner.reconcile_project("p1", store=env.store)
        recovered = Job.model_validate(read_job(env.root, job.job_id))
        receipt = env.store.load(GenerationRun, "mesh-run-1")

        assert recovered.state == "failed"
        assert recovered.error_kind == "worker_unreachable"
        assert str(owner_pid) in (recovered.error_message or "")
        assert not env.root.resolve(staged_mesh).exists()
        assert receipt.status == "failed"
        assert report["failed_jobs"][0]["job_id"] == job.job_id
        assert report["stale_gpu_lease_released"] is True
        assert not env.root.resolve("jobs/gpu_lease.json").exists()
        assert env.root.resolve("jobs/gpu_lease.lock").exists()
    finally:
        env.runner.close()


def test_job_owned_by_live_other_process_is_left_queued_or_running(tmp_path: Path) -> None:
    env = _environment(tmp_path)
    owner, created = _live_process()
    job = Job(
        job_id="live-owner-job",
        type=AdapterKind.SCENE.value,
        owner_pid=owner.pid,
        owner_create_time=created,
        shot_id="missing-shot",
        episode_id="missing-episode",
        run_id="scene-run",
        state="running",
        attempts=1,
    )
    _journal_job(env.root, job)
    try:
        report = env.runner.reconcile_project("p1", store=env.store)
        current = read_job(env.root, job.job_id)
        assert current is not None and current["state"] == "running"
        assert report["failed_jobs"] == []
        assert report["protected_jobs"] == [{
            "job_id": job.job_id,
            "state": "running",
            "owner_pid": owner.pid,
            "owner_create_time": created,
            "reason": "owner process is alive",
        }]
    finally:
        owner.terminate()
        owner.wait(timeout=10)
        env.runner.close()


def test_reused_pid_with_different_creation_time_is_reconciled_as_dead(tmp_path: Path) -> None:
    env = _environment(tmp_path)
    owner, created = _live_process()
    job = Job(
        job_id="reused-pid-job",
        type=AdapterKind.SCENE.value,
        owner_pid=owner.pid,
        owner_create_time=created - 2,
        shot_id="missing-shot",
        episode_id="missing-episode",
        run_id="scene-run",
        state="running",
        attempts=1,
    )
    _journal_job(env.root, job, _scene_request())
    try:
        report = env.runner.reconcile_project("p1", store=env.store)
        recovered = read_job(env.root, job.job_id)
        assert recovered is not None and recovered["state"] == "failed"
        assert recovered["owner_pid"] == owner.pid
        assert report["failed_jobs"][0]["job_id"] == job.job_id
        assert report["protected_jobs"] == []
    finally:
        owner.terminate()
        owner.wait(timeout=10)
        env.runner.close()


def test_dead_shot_job_uses_the_existing_shot_failure_transition(tmp_path: Path) -> None:
    env = _environment(tmp_path)
    owner_pid, owner_created = _dead_process_identity()
    shot = Shot(
        shot_id="s1", episode_id="ep1", duration_sec=5, status=ShotStatus.BUILDING,
    )
    shot = shot.model_copy(update={"status": ShotStatus.DRAFT})
    env.store.create(shot)
    for next_status in (ShotStatus.PLANNED, ShotStatus.BLOCKING, ShotStatus.BUILDING):
        check_transition(
            shot.status,
            next_status,
            TransitionContext(framing_status=shot.framing_status),
        )
        _current, token = env.store.load_with_version(Shot, "s1", episode_id="ep1")
        env.store.update(shot.model_copy(update={"status": next_status}), expected_version=token)
        shot = env.store.load(Shot, "s1", episode_id="ep1")
    job = Job(
        job_id="dead-scene-job",
        type=AdapterKind.SCENE.value,
        owner_pid=owner_pid,
        owner_create_time=owner_created,
        shot_id="s1",
        episode_id="ep1",
        run_id="scene-run",
        state="running",
        attempts=1,
    )
    request = AdapterRequest(
        kind=AdapterKind.SCENE,
        payload={"request": {"shot_id": "s1", "run_id": "scene-run"}},
        record_id="s1",
        record_version=1,
        episode_id="ep1",
    )
    _journal_job(env.root, job, request)
    try:
        env.runner.reconcile_project("p1", store=env.store)
        assert env.store.load(Shot, "s1", episode_id="ep1").status is ShotStatus.FAILED
    finally:
        env.runner.close()


def test_dead_shot_job_does_not_fail_a_shot_with_another_live_job(
    tmp_path: Path,
) -> None:
    env = _environment(tmp_path)
    dead_pid, dead_created = _dead_process_identity()
    live_owner, live_created = _live_process()
    shot = Shot(shot_id="s1", episode_id="ep1", duration_sec=5)
    env.store.create(shot)
    for next_status in (ShotStatus.PLANNED, ShotStatus.BLOCKING, ShotStatus.BUILDING):
        check_transition(
            shot.status,
            next_status,
            TransitionContext(framing_status=shot.framing_status),
        )
        _current, token = env.store.load_with_version(Shot, "s1", episode_id="ep1")
        env.store.update(shot.model_copy(update={"status": next_status}), expected_version=token)
        shot = env.store.load(Shot, "s1", episode_id="ep1")

    dead_request = AdapterRequest(
        kind=AdapterKind.SCENE,
        payload={"request": {"shot_id": "s1", "run_id": "dead-run"}},
        record_id="s1",
        record_version=1,
        episode_id="ep1",
    )
    live_request = AdapterRequest(
        kind=AdapterKind.SCENE,
        payload={"request": {"shot_id": "s1", "run_id": "live-run"}},
        record_id="s1",
        record_version=1,
        episode_id="ep1",
    )
    dead_job = Job(
        job_id="a-dead-scene-job",
        type=AdapterKind.SCENE.value,
        owner_pid=dead_pid,
        owner_create_time=dead_created,
        shot_id="s1",
        episode_id="ep1",
        run_id="dead-run",
        state="running",
        attempts=1,
    )
    live_job = Job(
        job_id="z-live-scene-job",
        type=AdapterKind.SCENE.value,
        owner_pid=live_owner.pid,
        owner_create_time=live_created,
        shot_id="s1",
        episode_id="ep1",
        run_id="live-run",
        state="running",
        attempts=1,
    )
    _journal_job(env.root, dead_job, dead_request)
    _journal_job(env.root, live_job, live_request)

    try:
        report = env.runner.reconcile_project("p1", store=env.store)

        assert env.store.load(Shot, "s1", episode_id="ep1").status is ShotStatus.BUILDING
        assert read_job(env.root, dead_job.job_id)["state"] == "failed"
        assert read_job(env.root, live_job.job_id)["state"] == "running"
        assert report["failed_jobs"][0]["job_id"] == dead_job.job_id
        assert report["failed_jobs"][0]["shot_failure_skipped"]["protected_by"] == [
            live_job.job_id,
        ]
    finally:
        live_owner.terminate()
        live_owner.wait(timeout=10)
        env.runner.close()


def test_dead_shot_job_does_not_protect_shot_for_live_tts_sidecar(
    tmp_path: Path,
) -> None:
    env = _environment(tmp_path)
    dead_pid, dead_created = _dead_process_identity()
    live_owner, live_created = _live_process()
    shot = Shot(shot_id="s1", episode_id="ep1", duration_sec=5)
    env.store.create(shot)
    for next_status in (ShotStatus.PLANNED, ShotStatus.BLOCKING, ShotStatus.BUILDING):
        check_transition(
            shot.status,
            next_status,
            TransitionContext(framing_status=shot.framing_status),
        )
        _current, token = env.store.load_with_version(Shot, "s1", episode_id="ep1")
        env.store.update(shot.model_copy(update={"status": next_status}), expected_version=token)
        shot = env.store.load(Shot, "s1", episode_id="ep1")

    dead_job = Job(
        job_id="dead-scene-with-live-tts",
        type=AdapterKind.SCENE.value,
        owner_pid=dead_pid,
        owner_create_time=dead_created,
        shot_id="s1",
        episode_id="ep1",
        run_id="scene-run",
        state="running",
        attempts=1,
    )
    dead_request = AdapterRequest(
        kind=AdapterKind.SCENE,
        payload={"request": {"shot_id": "s1", "run_id": "scene-run"}},
        record_id="s1",
        record_version=1,
        episode_id="ep1",
    )
    live_tts = Job(
        job_id="live-tts-sidecar",
        type=AdapterKind.AUDIO_POST.value,
        owner_pid=live_owner.pid,
        owner_create_time=live_created,
        shot_id="s1",
        episode_id="ep1",
        run_id="tts-run",
        state="running",
        attempts=1,
    )
    _journal_job(env.root, dead_job, dead_request)
    _journal_job(env.root, live_tts)

    try:
        report = env.runner.reconcile_project("p1", store=env.store)

        assert env.store.load(Shot, "s1", episode_id="ep1").status is ShotStatus.FAILED
        assert read_job(env.root, dead_job.job_id)["state"] == "failed"
        assert read_job(env.root, live_tts.job_id)["state"] == "running"
        assert report["failed_jobs"][0]["job_id"] == dead_job.job_id
        assert "shot_failure_skipped" not in report["failed_jobs"][0]
    finally:
        live_owner.terminate()
        live_owner.wait(timeout=10)
        env.runner.close()


@pytest.mark.parametrize("owner_status", ["alive", "dead", "ambiguous"])
def test_cancel_refuses_nonterminal_job_owned_by_another_process(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    owner_status: str,
) -> None:
    env = _environment(tmp_path)
    owner_pid = 81234
    job = Job(
        job_id=f"foreign-{owner_status}-job",
        type=AdapterKind.SCENE.value,
        owner_pid=owner_pid,
        owner_create_time=123.5,
        shot_id="s1",
        episode_id="ep1",
        run_id="scene-run",
        state="running",
    )
    _journal_job(env.root, job)
    before = env.root.resolve(f"state/jobs/{job.job_id}.jsonl").read_bytes()
    monkeypatch.setattr(
        "orchestrator.service.runner.process_identity_status",
        lambda _pid, _created: owner_status,
    )

    try:
        with pytest.raises(VersionConflict) as raised:
            env.runner.cancel("p1", job.job_id)

        message = str(raised.value)
        assert str(owner_pid) in message
        if owner_status == "dead":
            assert "reconcile_jobs" in message
        elif owner_status == "ambiguous":
            assert "recorded owner identity" in message
            assert "force_recover_job is limited" in message
            assert "cancel through the owning process or wait" in message
        else:
            assert "cancel through the process that owns the job" in message
        assert env.root.resolve(f"state/jobs/{job.job_id}.jsonl").read_bytes() == before
    finally:
        env.runner.close()


def test_cancel_queued_job_does_not_deadlock_with_reconciliation_lock_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A reconciling writer may hold the job lock while cancellation journals."""
    from contextlib import contextmanager

    from orchestrator.jobs import journal
    from orchestrator.service import runner as runner_module

    env = _environment(tmp_path)
    # Stop the real dispatcher so this test controls the queued state precisely.
    with env.runner._condition:
        env.runner._closed = True
        env.runner._condition.notify_all()
    env.runner._worker.join(timeout=2)
    assert not env.runner._worker.is_alive()

    job = Job(
        job_id="lock-order-cancel",
        type=AdapterKind.SCENE.value,
        owner_pid=env.runner.owner_pid,
        owner_create_time=env.runner.owner_create_time,
        shot_id="missing-shot",
        episode_id="missing-episode",
        run_id="scene-run",
        state="queued",
    )
    request = _scene_request()
    _journal_job(env.root, job, request)
    with env.runner._condition:
        env.runner._pending.append(("p1", request, job))

    reconcile_has_job_lock = threading.Event()
    reconcile_waiting_for_condition = threading.Event()
    allow_reconcile_condition = threading.Event()
    cancel_entered_append = threading.Event()
    real_job_record_lock = journal.job_record_lock
    real_append_job = runner_module.append_job

    @contextmanager
    def observed_job_record_lock(root, job_id, **kwargs):
        with real_job_record_lock(root, job_id, **kwargs):
            if threading.current_thread().name == "reconciler":
                reconcile_has_job_lock.set()
            yield

    class GatedCondition:
        def __init__(self) -> None:
            self._condition = threading.Condition()

        def __enter__(self):
            if threading.current_thread().name == "reconciler":
                reconcile_waiting_for_condition.set()
                assert allow_reconcile_condition.wait(timeout=5)
            self._condition.acquire()
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            self._condition.release()

        def wait(self, timeout=None):
            return self._condition.wait(timeout)

        def notify_all(self):
            return self._condition.notify_all()

    def observed_append_job(root, current_job, **kwargs):
        if threading.current_thread().name == "canceller":
            cancel_entered_append.set()
        return real_append_job(root, current_job, **kwargs)

    monkeypatch.setattr(runner_module, "job_record_lock", observed_job_record_lock)
    monkeypatch.setattr(runner_module, "append_job", observed_append_job)
    env.runner._condition = GatedCondition()

    reconcile_thread = threading.Thread(
        target=lambda: env.runner.reconcile_project("p1", store=env.store),
        name="reconciler",
        daemon=True,
    )
    cancel_results: list[Job] = []
    cancel_errors: list[BaseException] = []

    def cancel_job() -> None:
        try:
            cancel_results.append(env.runner.cancel("p1", job.job_id))
        except BaseException as exc:  # captured so the main thread can assert it
            cancel_errors.append(exc)

    cancel_thread = threading.Thread(target=cancel_job, name="canceller", daemon=True)
    reconcile_thread.start()
    assert reconcile_has_job_lock.wait(timeout=2)
    assert reconcile_waiting_for_condition.wait(timeout=2)
    cancel_thread.start()
    try:
        assert cancel_entered_append.wait(timeout=2)
    finally:
        # On the broken order, cancel is holding the condition while waiting for the
        # reconciler's OS lock; on the fixed order, it is waiting with no condition held.
        allow_reconcile_condition.set()
    reconcile_thread.join(timeout=3)
    cancel_thread.join(timeout=3)
    assert not reconcile_thread.is_alive(), "reconciliation deadlocked with cancel"
    assert not cancel_thread.is_alive(), "cancel deadlocked with reconciliation"
    assert not cancel_errors
    assert cancel_results and cancel_results[0].state == "cancelled"
    assert read_job(env.root, job.job_id)["state"] == "cancelled"

    with env.runner._condition:
        env.runner._pending.clear()
        env.runner._cancelled.clear()
    env.runner.close()


def _assert_completion_waits_for_queued_cancel_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    operation: str,
) -> None:
    from orchestrator.service import runner as runner_module

    env = _environment(tmp_path)
    _stop_dispatcher(env)
    job, _request = _queued_scene_job(env, f"gated-cancel-{operation}")

    append_entered = threading.Event()
    allow_append = threading.Event()
    observer_waiting = threading.Event()
    observer_started = threading.Event()
    observer_done = threading.Event()
    cancel_results: list[Job] = []
    cancel_errors: list[BaseException] = []
    observed_results: list[Job | None] = []
    observed_errors: list[BaseException] = []
    real_append_job = runner_module.append_job

    def gated_append_job(root, current_job, **kwargs):
        if threading.current_thread().name == "queued-canceller":
            append_entered.set()
            if not allow_append.wait(timeout=5):
                raise TimeoutError("test did not release queued cancellation append")
        return real_append_job(root, current_job, **kwargs)

    class ObservedCondition(threading.Condition):
        def wait(self, timeout=None):
            if threading.current_thread().name == "completion-observer":
                observer_waiting.set()
            return super().wait(timeout)

    monkeypatch.setattr(runner_module, "append_job", gated_append_job)
    env.runner._condition = ObservedCondition()

    def cancel_job() -> None:
        try:
            cancel_results.append(env.runner.cancel("p1", job.job_id))
        except BaseException as exc:  # captured for assertions in the main thread
            cancel_errors.append(exc)

    def observe_completion() -> None:
        observer_started.set()
        try:
            if operation == "wait":
                observed_results.append(env.runner.wait("p1", job.job_id))
            else:
                env.runner.drain()
                observed_results.append(None)
        except BaseException as exc:  # captured for assertions in the main thread
            observed_errors.append(exc)
        finally:
            observer_done.set()

    cancel_thread = threading.Thread(
        target=cancel_job, name="queued-canceller", daemon=True,
    )
    dispatcher_thread = threading.Thread(
        target=env.runner._dispatch, name="gated-test-dispatcher", daemon=True,
    )
    observer_thread = threading.Thread(
        target=observe_completion, name="completion-observer", daemon=True,
    )
    try:
        cancel_thread.start()
        assert append_entered.wait(timeout=2), "cancel did not reach its gated journal append"
        dispatcher_thread.start()

        pending_deadline = time.monotonic() + 2
        with env.runner._condition:
            while any(
                queued_project == "p1" and queued_job.job_id == job.job_id
                for queued_project, _, queued_job in env.runner._pending
            ):
                remaining = pending_deadline - time.monotonic()
                assert remaining > 0, "dispatcher did not remove the cancelled queued job"
                env.runner._condition.wait(remaining)

        observer_thread.start()
        assert observer_started.wait(timeout=2)
        assert observer_waiting.wait(timeout=0.5), (
            f"{operation} returned while the cancelled job's snapshot was still being written"
        )
        assert not observer_done.is_set(), (
            f"{operation} returned before the cancelled job's snapshot was written"
        )
    finally:
        allow_append.set()
        for thread in (cancel_thread, dispatcher_thread, observer_thread):
            if thread.ident is not None:
                thread.join(timeout=3)
        env.runner.close()

    assert not cancel_thread.is_alive(), "cancel did not finish after its append was released"
    assert not dispatcher_thread.is_alive(), "dispatcher did not finish the cancelled job"
    assert not observer_thread.is_alive(), f"{operation} did not finish after the append"
    assert not cancel_errors
    assert not observed_errors
    assert cancel_results and cancel_results[0].state == "cancelled"
    assert observer_done.is_set()
    if operation == "wait":
        assert observed_results and observed_results[0] is not None
        assert observed_results[0].state == "cancelled"
    assert read_job(env.root, job.job_id)["state"] == "cancelled"


def test_wait_waits_for_reserved_queued_cancel_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _assert_completion_waits_for_queued_cancel_snapshot(
        tmp_path, monkeypatch, operation="wait",
    )


def test_drain_waits_for_reserved_queued_cancel_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _assert_completion_waits_for_queued_cancel_snapshot(
        tmp_path, monkeypatch, operation="drain",
    )


def test_submission_racing_shutdown_is_journalled_cancelled_before_error(
    tmp_path: Path,
) -> None:
    env = _environment(tmp_path)
    env.store.save(
        Episode(episode_id="ep1", project_id="p1", number=1, duration_target_sec=30),
        expected_version=0,
    )
    env.store.create(Shot(shot_id="s1", episode_id="ep1", duration_sec=5))

    preflight_entered = threading.Event()
    release_preflight = threading.Event()

    class Queue:
        def preflight(self, _job: Job) -> None:
            preflight_entered.set()
            assert release_preflight.wait(timeout=3)

        def preflight_cpu(self, job: Job) -> None:
            self.preflight(job)

    env.runner.queue_for = lambda _project_id: Queue()
    request = AdapterRequest(
        kind=AdapterKind.SCENE,
        payload={},
        record_id="s1",
        record_version=1,
        episode_id="ep1",
    )
    results: list[Job] = []
    errors: list[BaseException] = []

    def submit_job() -> None:
        try:
            results.append(env.runner.submit("p1", request))
        except BaseException as exc:  # captured for assertions in the main thread
            errors.append(exc)

    submit_thread = threading.Thread(target=submit_job, name="shutdown-submit", daemon=True)
    submit_thread.start()
    try:
        assert preflight_entered.wait(timeout=3)
        with env.runner._condition:
            env.runner._closing = True
        release_preflight.set()
        submit_thread.join(timeout=3)
        assert not submit_thread.is_alive()
        assert not results
        assert len(errors) == 1
        assert isinstance(errors[0], RuntimeError)
        assert "submission was cancelled" in str(errors[0])

        job_paths = list(env.root.resolve("state/jobs").glob("*.jsonl"))
        assert len(job_paths) == 1
        job_record = read_job(env.root, job_paths[0].stem)
        assert job_record is not None
        assert job_record["state"] == "cancelled"
        assert job_record["error_kind"] == "cancelled"
    finally:
        release_preflight.set()
        submit_thread.join(timeout=3)
        env.runner.close()


def test_shutdown_bounds_queued_cancel_lock_wait_and_leaves_job_recoverable(
    tmp_path: Path,
) -> None:
    from orchestrator.jobs.journal import job_record_lock

    env = _environment(tmp_path)
    _stop_dispatcher(env)
    job, _request = _queued_scene_job(env, "shutdown-locked-queued-job")

    lock_held = threading.Event()
    release_lock = threading.Event()
    holder_errors: list[BaseException] = []

    def hold_job_lock() -> None:
        try:
            with job_record_lock(env.root, job.job_id):
                lock_held.set()
                if not release_lock.wait(timeout=5):
                    raise TimeoutError("test did not release the held job lock")
        except BaseException as exc:  # captured for assertions in the main thread
            holder_errors.append(exc)

    lock_thread = threading.Thread(
        target=hold_job_lock, name="job-lock-holder", daemon=True,
    )
    shutdown_results: list[list[str]] = []
    shutdown_errors: list[BaseException] = []
    shutdown_started = threading.Event()

    def run_shutdown() -> None:
        shutdown_started.set()
        try:
            shutdown_results.append(env.runner.shutdown(
                timeout_seconds=0.15,
                adapter_close_timeout_seconds=0.15,
            ))
        except BaseException as exc:  # captured for assertions in the main thread
            shutdown_errors.append(exc)

    shutdown_thread = threading.Thread(
        target=run_shutdown, name="bounded-shutdown", daemon=True,
    )
    try:
        lock_thread.start()
        assert lock_held.wait(timeout=2), "test thread did not acquire the per-job lock"
        shutdown_started_at = time.monotonic()
        shutdown_thread.start()
        assert shutdown_started.wait(timeout=2)
        shutdown_thread.join(timeout=1)
        elapsed = time.monotonic() - shutdown_started_at

        assert not shutdown_thread.is_alive(), "shutdown blocked on a held per-job journal lock"
        assert elapsed < 1.0, f"shutdown exceeded its bounded test window: {elapsed:.3f}s"
        assert not shutdown_errors
        assert shutdown_results == [[job.job_id]]
        assert read_job(env.root, job.job_id)["state"] == "queued"
        with env.runner._condition:
            assert not env.runner._job_is_tracked_locked(("p1", job.job_id))

        release_lock.set()
        lock_thread.join(timeout=2)
        assert not lock_thread.is_alive(), "test lock holder did not release the job lock"
        assert not holder_errors

        report = env.runner.reconcile_project("p1", store=env.store)
        assert read_job(env.root, job.job_id)["state"] == "failed"
        assert report["failed_jobs"][0]["job_id"] == job.job_id
    finally:
        release_lock.set()
        for thread in (lock_thread, shutdown_thread):
            if thread.ident is not None:
                thread.join(timeout=3)
        env.runner.close()


def test_force_recovery_refuses_recorded_ambiguous_owner_without_writing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = _environment(tmp_path)
    job = Job(
        job_id="ambiguous-recorded-owner",
        type=AdapterKind.SCENE.value,
        owner_pid=81234,
        owner_create_time=123.5,
        shot_id="missing-shot",
        episode_id="missing-episode",
        run_id="ambiguous-scene-run",
        state="running",
    )
    _journal_job(env.root, job, _scene_request())
    journal_path = env.root.resolve(f"state/jobs/{job.job_id}.jsonl")
    before = journal_path.read_bytes()
    monkeypatch.setattr(
        "orchestrator.service.runner.process_identity_status",
        lambda _pid, _created: "ambiguous",
    )
    try:
        with pytest.raises(VersionConflict, match="recorded owner identity"):
            env.runner.force_recover_job(
                "p1", job.job_id, confirm_owner_stopped=True,
            )
        assert journal_path.read_bytes() == before
        assert read_job(env.root, job.job_id)["state"] == "running"
        report = env.runner.reconcile_project("p1", store=env.store)
        hint = report["protected_jobs"][0]["recovery_hint"]
        assert "force_recover_job" in hint
        assert "recorded owner identity" in hint
        assert "Cancel through the owning process or wait" in hint
        assert journal_path.read_bytes() == before
    finally:
        env.runner.close()


def test_cancel_reports_untracked_self_recovery_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = _environment(tmp_path)
    job = Job(
        job_id="self-recovery-failure-cancel",
        type=AdapterKind.SCENE.value,
        owner_pid=env.runner.owner_pid,
        owner_create_time=env.runner.owner_create_time,
        shot_id="missing-shot",
        episode_id="missing-episode",
        run_id="scene-run",
        state="running",
    )
    _journal_job(env.root, job, _scene_request())

    def fail_recovery(*_args, **_kwargs) -> None:
        raise OSError("temporary terminal receipt write failure")

    monkeypatch.setattr(env.runner, "_persist_recovered_terminal", fail_recovery)
    try:
        with pytest.raises(VersionConflict, match="temporary terminal receipt write failure"):
            env.runner.cancel("p1", job.job_id)
        assert read_job(env.root, job.job_id)["state"] == "running"
    finally:
        env.runner.close()


def test_force_recovery_returns_recovery_failure_message_separately(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = _environment(tmp_path)
    job = Job(
        job_id="legacy-force-recovery-failure",
        type=AdapterKind.SCENE.value,
        shot_id="missing-shot",
        episode_id="missing-episode",
        run_id="legacy-scene-run",
        state="running",
    )
    record = job.model_dump(mode="json")
    record.pop("owner_pid")
    record.pop("owner_create_time")
    env.root.append_line(
        f"state/jobs/{job.job_id}.jsonl",
        json.dumps(record, sort_keys=True),
    )
    _write_recovery_request(env.root, job.job_id, _scene_request())

    def fail_recovery(*_args, **_kwargs) -> None:
        raise OSError("temporary terminal receipt write failure")

    monkeypatch.setattr(env.runner, "_persist_recovered_terminal", fail_recovery)
    try:
        result = env.runner.force_recover_job(
            "p1", job.job_id, confirm_owner_stopped=True,
        )
        assert result["recovery_status"] == "recovery_failed"
        assert result["message"] == (
            "terminal recovery hook failed: OSError: temporary terminal receipt write failure"
        )
        assert "error_message" not in result
        assert read_job(env.root, job.job_id)["state"] == "running"
    finally:
        env.runner.close()


@pytest.mark.parametrize("failure_mode", ["raise", "note"])
def test_reconciliation_does_not_finalize_after_terminal_hook_failure(
    tmp_path: Path,
    monkeypatch,
    failure_mode: str,
) -> None:
    env = _environment(tmp_path)
    owner_pid, owner_created = _dead_process_identity()
    job = Job(
        job_id=f"dead-retry-{failure_mode}",
        type=AdapterKind.SCENE.value,
        owner_pid=owner_pid,
        owner_create_time=owner_created,
        shot_id="missing-shot",
        episode_id="missing-episode",
        run_id="scene-run",
        state="running",
        attempts=1,
    )
    _journal_job(env.root, job, _scene_request())
    original = env.runner._persist_recovered_terminal
    calls = 0

    def fail_once(store, recovered_job, request, error, **kwargs) -> None:
        nonlocal calls
        calls += 1
        if calls == 1 and failure_mode == "raise":
            raise OSError("temporary terminal receipt write failure")
        if calls == 1:
            error.add_note("temporary terminal receipt write failure")
            return
        original(store, recovered_job, request, error, **kwargs)

    monkeypatch.setattr(env.runner, "_persist_recovered_terminal", fail_once)
    try:
        first_report = env.runner.reconcile_project("p1", store=env.store)
        current = read_job(env.root, job.job_id)
        assert current is not None and current["state"] == "running"
        assert first_report["failed_jobs"] == []
        expected_message = (
            "terminal recovery hook failed: OSError: temporary terminal receipt write failure"
            if failure_mode == "raise"
            else "temporary terminal receipt write failure"
        )
        assert first_report["recovery_failed"] == [{
            "job_id": job.job_id,
            "message": expected_message,
        }]

        second_report = env.runner.reconcile_project("p1", store=env.store)
        recovered = read_job(env.root, job.job_id)
        assert recovered is not None and recovered["state"] == "failed"
        assert second_report["failed_jobs"][0]["job_id"] == job.job_id
        assert calls == 2
    finally:
        env.runner.close()


def test_cancel_pending_audio_review_writes_report_before_terminal_snapshot(
    tmp_path: Path,
) -> None:
    env = _environment(tmp_path)

    class Queue:
        def preflight(self, _job: Job) -> None:
            pass

    env.runner.queue_for = lambda _project_id: Queue()
    audio_review_id = "pending-audio-review"
    snapshot = {
        "target": {
            "kind": "asset",
            "asset_id": "asset-1",
            "path": "audio/source.wav",
            "sha256": "a" * 64,
        },
        "brief": "A steady room tone.",
        "brief_sha256": "b" * 64,
        "brief_actor": "creator",
        "mode": "audio",
        "source_path": "audio/source.wav",
        "start_sec": 0.0,
        "duration_sec": 1.0,
    }
    request = AdapterRequest(
        kind=AdapterKind.AUDIO_REVIEW,
        payload={"audio_review_id": audio_review_id, "snapshot": snapshot},
        record_id=audio_review_id,
        record_version=0,
    )

    try:
        with env.runner._condition:
            submitted = env.runner.submit("p1", request)
            returned = env.runner.cancel("p1", submitted.job_id)
            assert returned.state == "queued"
            current = read_job(env.root, submitted.job_id)
            assert current is not None and current["state"] == "queued"
            assert not env.root.resolve(f"audio_reviews/{audio_review_id}.json").exists()

        final = env.runner.wait("p1", submitted.job_id)
        report = json.loads(env.root.read_text(
            f"audio_reviews/{audio_review_id}.json", encoding="utf-8",
        ))
        assert final.state == "cancelled"
        assert report["status"] == "cancelled"
    finally:
        env.runner.close()


@pytest.mark.parametrize("recovery_method", ["reconcile", "cancel"])
def test_pending_audio_review_journal_failure_does_not_stop_dispatcher(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    recovery_method: str,
) -> None:
    from orchestrator.service import runner as runner_module

    env = _environment(tmp_path)

    class Queue:
        attempt_limit = None

        def preflight(self, _job: Job) -> None:
            pass

        def preflight_cpu(self, _job: Job) -> None:
            pass

        def _persist(self, job: Job) -> None:
            append_job(env.root, job)

        def _transition(self, job: Job, state: str, *, error=None) -> None:
            job.state = state
            if error is not None:
                job.error_kind = error.kind.value
                job.error_message = error.message
            append_job(env.root, job)

    class FailingAdapter:
        def __init__(self) -> None:
            self.ran = threading.Event()

        def invoke(self, _request, _job, *, queue):
            self.ran.set()
            raise RuntimeError("second job reached the adapter")

        def close(self) -> None:
            pass

    queue = Queue()
    env.runner.queue_for = lambda _project_id: queue
    adapter = FailingAdapter()
    env.runner.adapters.register(AdapterKind.SCENE, adapter)
    request = AdapterRequest(
        kind=AdapterKind.AUDIO_REVIEW,
        payload={"audio_review_id": "failed-journal-review", "snapshot": {
            "target": {
                "kind": "asset",
                "asset_id": "asset-1",
                "path": "audio/source.wav",
                "sha256": "a" * 64,
            },
            "brief": "A steady room tone.",
            "brief_sha256": "b" * 64,
            "brief_actor": "creator",
            "mode": "audio",
            "source_path": "audio/source.wav",
            "start_sec": 0.0,
            "duration_sec": 1.0,
        }},
        record_id="failed-journal-review",
        record_version=0,
    )
    original_append = runner_module.append_job
    failed_job_id: str | None = None

    def fail_cancelled_audio_snapshot(root, job, **kwargs):
        if job.job_id == failed_job_id and job.state == "cancelled":
            raise OSError("audio review journal write failed")
        return original_append(root, job, **kwargs)

    monkeypatch.setattr(runner_module, "append_job", fail_cancelled_audio_snapshot)

    try:
        with env.runner._condition:
            submitted = env.runner.submit("p1", request)
            failed_job_id = submitted.job_id
            env.runner.cancel("p1", submitted.job_id)
            shot = Shot(
                shot_id="second-job-shot",
                episode_id="ep1",
                duration_sec=5,
            )
            env.store.create(shot)
            for next_status in (
                ShotStatus.PLANNED,
                ShotStatus.BLOCKING,
                ShotStatus.BUILDING,
            ):
                current_shot = env.store.load(Shot, shot.shot_id, episode_id=shot.episode_id)
                check_transition(
                    current_shot.status,
                    next_status,
                    TransitionContext(framing_status=current_shot.framing_status),
                )
                _current, token = env.store.load_with_version(
                    Shot, shot.shot_id, episode_id=shot.episode_id,
                )
                env.store.update(
                    current_shot.model_copy(update={"status": next_status}),
                    expected_version=token,
                )
            shot = env.store.load(Shot, shot.shot_id, episode_id=shot.episode_id)
            next_request = AdapterRequest(
                kind=AdapterKind.SCENE,
                payload={"request": {"shot_id": shot.shot_id, "run_id": "second-scene-run"}},
                record_id=shot.shot_id,
                record_version=shot.version,
                episode_id=shot.episode_id,
            )
            second = env.runner.submit("p1", next_request)

        assert adapter.ran.wait(3), "dispatcher stopped after the cancelled review journal failed"
        env.runner.drain()
        second_record = read_job(env.root, second.job_id)
        assert second_record is not None and second_record["state"] == "failed"
        failed_record = read_job(env.root, failed_job_id)
        assert failed_record is not None and failed_record["state"] == "queued"
        assert failed_job_id in caplog.text
        assert "could not persist cancelled pending job" in caplog.text
        if recovery_method == "reconcile":
            recovered = env.runner.reconcile_project("p1", store=env.store)
            assert recovered["failed_jobs"][0]["job_id"] == failed_job_id
            assert recovered["failed_jobs"][0]["owner_status"] == "untracked_self"
        else:
            recovered_job = env.runner.cancel("p1", failed_job_id)
            assert recovered_job.state == "failed"
        final_record = read_job(env.root, failed_job_id)
        assert final_record is not None and final_record["state"] == "failed"
        audio_report = json.loads(env.root.read_text(
            "audio_reviews/failed-journal-review.json", encoding="utf-8",
        ))
        assert audio_report["status"] == "cancelled"
    finally:
        with env.runner._condition:
            env.runner._pending.clear()
            env.runner._condition.notify_all()
        env.runner.close()


def test_submission_reservation_closes_journal_to_enqueue_reconciliation_window(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from orchestrator.service import runner as runner_module

    env = _environment(tmp_path)

    class Queue:
        def preflight(self, _job: Job) -> None:
            pass

    env.runner.queue_for = lambda _project_id: Queue()
    request = AdapterRequest(
        kind=AdapterKind.AUDIO_REVIEW,
        payload={"audio_review_id": "submit-window-review", "snapshot": {
            "target": {
                "kind": "asset",
                "asset_id": "asset-1",
                "path": "audio/source.wav",
                "sha256": "a" * 64,
            },
            "brief": "A steady room tone.",
            "brief_sha256": "b" * 64,
            "brief_actor": "creator",
            "mode": "audio",
            "source_path": "audio/source.wav",
            "start_sec": 0.0,
            "duration_sec": 1.0,
        }},
        record_id="submit-window-review",
        record_version=0,
    )
    journal_written = threading.Event()
    allow_submit_to_enqueue = threading.Event()
    submitted: list[Job] = []
    submit_errors: list[BaseException] = []
    original_append = runner_module.append_job

    def pause_after_journal(root, job, **kwargs) -> None:
        original_append(root, job, **kwargs)
        if job.job_id not in {item.job_id for item in submitted} and not journal_written.is_set():
            journal_written.set()
            assert allow_submit_to_enqueue.wait(5), "submit did not leave the journal/enqueue window"

    monkeypatch.setattr(runner_module, "append_job", pause_after_journal)

    def submit() -> None:
        try:
            submitted.append(env.runner.submit("p1", request))
        except BaseException as exc:  # noqa: BLE001 - surfaced in the main test thread.
            submit_errors.append(exc)

    thread = threading.Thread(target=submit, daemon=True)
    thread.start()
    try:
        assert journal_written.wait(5), "submit did not append its initial job snapshot"
        job_id = next(path.stem for path in env.root.resolve("state/jobs").glob("*.jsonl"))
        report = env.runner.reconcile_project("p1", store=env.store)
        current = read_job(env.root, job_id)
        assert current is not None and current["state"] == "queued"
        assert report["failed_jobs"] == []
        assert report["protected_jobs"] == [{
            "job_id": job_id,
            "state": "queued",
            "owner_pid": env.runner.owner_pid,
            "owner_create_time": env.runner.owner_create_time,
            "reason": "job is reserved by this runner while submission is in progress",
            "tracking_status": "submitting",
        }]
    finally:
        allow_submit_to_enqueue.set()
        thread.join(timeout=5)
        assert not thread.is_alive()
    try:
        assert not submit_errors
        assert submitted and submitted[0].job_id == job_id
    finally:
        env.runner.close()


def test_force_recovery_fails_legacy_job_without_inventing_receipts(tmp_path: Path) -> None:
    env = _environment(tmp_path)
    job = Job(
        job_id="legacy-force-recover",
        type=AdapterKind.SCENE.value,
        shot_id="missing-shot",
        episode_id="missing-episode",
        run_id="legacy-scene-run",
        state="running",
        attempts=1,
    )
    record = job.model_dump(mode="json")
    record.pop("owner_pid")
    record.pop("owner_create_time")
    env.root.make_dir("state/jobs")
    env.root.append_line(
        f"state/jobs/{job.job_id}.jsonl",
        json.dumps(record, sort_keys=True),
    )
    try:
        result = env.runner.force_recover_job(
            "p1", job.job_id, confirm_owner_stopped=True,
        )
        recovered = read_job(env.root, job.job_id)
        assert recovered is not None and recovered["state"] == "failed"
        assert "force-recovered by the operator" in recovered["error_message"]
        assert "no receipts could be replayed" in recovered["error_message"]
        assert result["receipts_replayed"] is False
        assert result["state"] == "failed"
        assert result["error_message"] == recovered["error_message"]
        assert "message" not in result
        assert not env.root.resolve("audio_reviews").exists()
        assert not env.root.resolve("generations").exists()
    finally:
        env.runner.close()


def test_force_recovery_refuses_a_provably_alive_owner_without_writing(tmp_path: Path) -> None:
    env = _environment(tmp_path)
    job = Job(
        job_id="live-force-owner",
        type=AdapterKind.SCENE.value,
        owner_pid=env.runner.owner_pid,
        owner_create_time=env.runner.owner_create_time,
        shot_id="s1",
        episode_id="ep1",
        state="running",
    )
    _journal_job(env.root, job)
    before = env.root.resolve(f"state/jobs/{job.job_id}.jsonl").read_bytes()
    try:
        with pytest.raises(VersionConflict, match="recorded owner identity that is alive"):
            env.runner.force_recover_job(
                "p1", job.job_id, confirm_owner_stopped=True,
            )
        assert env.root.resolve(f"state/jobs/{job.job_id}.jsonl").read_bytes() == before
    finally:
        env.runner.close()


@pytest.mark.parametrize("tracking_state", ["pending", "active", "finalizing", "submitting"])
def test_force_recovery_refuses_jobs_tracked_by_this_runner(
    tmp_path: Path,
    tracking_state: str,
) -> None:
    env = _environment(tmp_path)
    job = Job(
        job_id=f"tracked-force-{tracking_state}",
        type=AdapterKind.SCENE.value,
        shot_id="s1",
        episode_id="ep1",
        state="queued" if tracking_state == "pending" else "running",
    )
    _journal_job(env.root, job)
    before = env.root.resolve(f"state/jobs/{job.job_id}.jsonl").read_bytes()
    key = ("p1", job.job_id)
    with env.runner._condition:
        if tracking_state == "pending":
            env.runner._pending.append(("p1", _scene_request(), job))
        elif tracking_state == "active":
            env.runner._active[key] = _scene_request()
        elif tracking_state == "finalizing":
            env.runner._finalizing.add(key)
        else:
            env.runner._submitting.add(key)
    try:
        with pytest.raises(VersionConflict, match="pending, active|being submitted"):
            env.runner.force_recover_job(
                "p1", job.job_id, confirm_owner_stopped=True,
            )
        assert env.root.resolve(f"state/jobs/{job.job_id}.jsonl").read_bytes() == before
    finally:
        with env.runner._condition:
            env.runner._pending.clear()
            env.runner._active.pop(key, None)
            env.runner._finalizing.discard(key)
            env.runner._submitting.discard(key)
        env.runner.close()


def test_force_recovery_refuses_a_held_job_lock_without_writing(tmp_path: Path) -> None:
    env = _environment(tmp_path)
    job = Job(
        job_id="locked-force-recovery",
        type=AdapterKind.SCENE.value,
        shot_id="s1",
        episode_id="ep1",
        state="queued",
    )
    record = job.model_dump(mode="json")
    record.pop("owner_pid")
    record.pop("owner_create_time")
    env.root.make_dir("state/jobs")
    env.root.append_line(
        f"state/jobs/{job.job_id}.jsonl",
        json.dumps(record, sort_keys=True),
    )
    journal = env.root.resolve(f"state/jobs/{job.job_id}.jsonl")
    before = journal.read_bytes()
    lock_path = env.root.resolve(f"state/jobs/{job.job_id}.lock")
    script = (
        "import sys, time\n"
        "from pathlib import Path\n"
        "from orchestrator.jobs.lease import _ProcessLock\n"
        "lock = _ProcessLock(Path(sys.argv[1]))\n"
        "lock.__enter__()\n"
        "print('locked', flush=True)\n"
        "time.sleep(60)\n"
    )
    process = subprocess.Popen(
        [sys.executable, "-c", script, str(lock_path)],
        cwd=Path(__file__).parents[2],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    try:
        assert process.stdout is not None
        assert process.stdout.readline().strip() == "locked"
        with pytest.raises(VersionConflict, match="journal write is in progress"):
            env.runner.force_recover_job(
                "p1", job.job_id, confirm_owner_stopped=True,
            )
        assert journal.read_bytes() == before
    finally:
        process.terminate()
        process.wait(timeout=10)
        if process.stdout is not None:
            process.stdout.close()
        env.runner.close()


def test_pending_audio_review_report_failure_is_journalled_and_logged(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from orchestrator.service import audio_review

    env = _environment(tmp_path)

    class Queue:
        def preflight(self, _job: Job) -> None:
            pass

    def fail_report(*_args, **_kwargs) -> None:
        raise OSError("audio report disk failure")

    monkeypatch.setattr("orchestrator.service.runner._kind_queue", lambda *_args: Queue())
    monkeypatch.setattr(audio_review, "persist_minimal_audio_review_if_missing", fail_report)
    request = AdapterRequest(
        kind=AdapterKind.AUDIO_REVIEW,
        payload={"audio_review_id": "report-failure-review", "snapshot": {
            "target": {
                "kind": "asset",
                "asset_id": "asset-1",
                "path": "audio/source.wav",
                "sha256": "a" * 64,
            },
            "brief": "A steady room tone.",
            "brief_sha256": "b" * 64,
            "brief_actor": "creator",
            "mode": "audio",
            "source_path": "audio/source.wav",
            "start_sec": 0.0,
            "duration_sec": 1.0,
        }},
        record_id="report-failure-review",
        record_version=0,
    )

    try:
        with env.runner._condition:
            submitted = env.runner.submit("p1", request)
            env.runner.cancel("p1", submitted.job_id)

        final = env.runner.wait("p1", submitted.job_id)
        record = read_job(env.root, submitted.job_id)
        assert final.state == "cancelled"
        assert record is not None and record["state"] == "cancelled"
        assert "audio report disk failure" in record["error_message"]
        assert submitted.job_id in caplog.text
        assert "audio review terminal report persistence failed" in caplog.text
    finally:
        env.runner.close()


def test_dead_tts_job_rehydrates_request_and_persists_failed_take_receipt(tmp_path: Path) -> None:
    from orchestrator.adapters.tts import IndexTts2Request

    env = _environment(tmp_path)
    owner_pid, owner_created = _dead_process_identity()
    tts_request = IndexTts2Request(
        shot_id="s1",
        shot_version=1,
        run_id="tts-run",
        text="A short line",
        speaker_asset_id="speaker",
        speaker_path="assets/audio/speaker/source.wav",
        speaker_sha256="0" * 64,
        speaker_consent="synthetic",
        emotion={"mode": "none"},
    )
    job = Job(
        job_id="dead-tts-job",
        type=AdapterKind.TTS_INDEXTTS2.value,
        owner_pid=owner_pid,
        owner_create_time=owner_created,
        shot_id="s1",
        episode_id="ep1",
        run_id="tts-run",
        state="running",
        attempts=1,
    )
    request = AdapterRequest(
        kind=AdapterKind.TTS_INDEXTTS2,
        payload={"request": tts_request, "expected_version": 1},
        record_id="s1",
        record_version=1,
        episode_id="ep1",
    )
    _journal_job(env.root, job, request)
    try:
        env.runner.reconcile_project("p1", store=env.store)
        assert env.store.load(GenerationRun, "tts-run").status == "failed"
    finally:
        env.runner.close()


def test_dead_stable_audio_job_persists_failed_audio_receipt(tmp_path: Path) -> None:
    from orchestrator.adapters.comfyui.audio_workflow import StableAudioRequest

    env = _environment(tmp_path)
    owner_pid, owner_created = _dead_process_identity()
    audio_request = StableAudioRequest(
        shot_id="s1",
        episode_id="ep1",
        shot_version=1,
        run_id="audio-run",
        prompt="A distant hum",
        seconds=2.0,
        seed=17,
    )
    job = Job(
        job_id="dead-audio-job",
        type=AdapterKind.GENERATE_AUDIO.value,
        owner_pid=owner_pid,
        owner_create_time=owner_created,
        shot_id="s1",
        episode_id="ep1",
        run_id="audio-run",
        state="running",
        attempts=1,
    )
    request = AdapterRequest(
        kind=AdapterKind.GENERATE_AUDIO,
        payload={"request": audio_request, "expected_version": 1},
        record_id="s1",
        record_version=1,
        episode_id="ep1",
    )
    _journal_job(env.root, job, request)
    try:
        env.runner.reconcile_project("p1", store=env.store)
        assert env.store.load(GenerationRun, "audio-run").status == "failed"
    finally:
        env.runner.close()


def test_old_journal_without_owner_identity_loads_but_remains_ambiguous(tmp_path: Path) -> None:
    env = _environment(tmp_path)
    old_job = Job(
        job_id="old-job",
        type=AdapterKind.SCENE.value,
        shot_id="missing-shot",
        episode_id="missing-episode",
        run_id="scene-run",
        state="queued",
    )
    old_record = old_job.model_dump(mode="json")
    old_record.pop("owner_pid")
    old_record.pop("owner_create_time")
    env.root.make_dir("state/jobs")
    env.root.append_line(
        f"state/jobs/{old_job.job_id}.jsonl",
        json.dumps(old_record, sort_keys=True),
    )
    try:
        loaded = read_job(env.root, old_job.job_id)
        assert loaded is not None
        assert Job.model_validate(loaded).owner_pid is None
        report = env.runner.reconcile_project("p1", store=env.store)
        current = read_job(env.root, old_job.job_id)
        assert current is not None and current["state"] == "queued"
        assert report["protected_jobs"][0]["reason"] == "owner identity is missing or cannot be verified"
        assert "force_recover_job" in report["protected_jobs"][0]["recovery_hint"]
        assert report["failed_jobs"] == []
    finally:
        env.runner.close()


def test_orphan_runtime_cleanup_preserves_live_owner_and_never_follows_link(tmp_path: Path) -> None:
    env = _environment(tmp_path)
    dead_pid, dead_created = _dead_process_identity()
    owner, live_created = _live_process()
    orphan = "runtime/trellis-orphan"
    live = "runtime/comfyui-live"
    outside = tmp_path / "outside"
    outside.mkdir()
    outside_file = outside / "keep.txt"
    outside_file.write_text("outside", encoding="utf-8")
    _write_runtime_owner(env.root, orphan, dead_pid, dead_created)
    _write_runtime_owner(env.root, live, owner.pid, live_created)
    env.root.write_text(f"{orphan}/staged.txt", "orphan")
    link = env.root.path / orphan / "external"
    try:
        os.symlink(outside, link, target_is_directory=True)
    except OSError:
        if os.name != "nt":
            raise
        command = subprocess.list2cmdline(["mklink", "/J", str(link), str(outside)])
        subprocess.run(["cmd.exe", "/c", command], check=True, capture_output=True, text=True)
    try:
        report = env.runner.reconcile_project("p1", store=env.store)
        assert not env.root.resolve(orphan).exists()
        assert env.root.resolve(live).is_dir()
        assert outside_file.read_text(encoding="utf-8") == "outside"
        assert [item["path"] for item in report["runtime_removed"]] == [orphan]
        assert any(item["path"] == live for item in report["runtime_skipped"])
    finally:
        owner.terminate()
        owner.wait(timeout=10)
        env.runner.close()


def test_starting_runtime_cleanup_requires_dead_owners_kill_on_close_job(
    tmp_path: Path, monkeypatch,
) -> None:
    from orchestrator.jobs import runtime_ownership
    from orchestrator.jobs.runtime_ownership import cleanup_orphan_runtimes, record_runtime_owner

    project = tmp_path / "project"
    project.mkdir()
    root = ProjectRoot(project)
    protected = "runtime/comfyui-starting-unprotected"
    killable = "runtime/comfyui-starting-killable"

    monkeypatch.setattr(runtime_ownership, "process_identity_status", lambda *_args: "dead")
    monkeypatch.setattr(runtime_ownership, "process_in_kill_on_close_job", lambda: False)
    root.make_dir(protected)
    record_runtime_owner(root, protected, worker_state="starting")

    monkeypatch.setattr(runtime_ownership, "process_in_kill_on_close_job", lambda: True)
    root.make_dir(killable)
    record_runtime_owner(root, killable, worker_state="starting")

    report = cleanup_orphan_runtimes(root)

    assert not root.resolve(killable).exists()
    assert root.resolve(protected).is_dir()
    assert [item["path"] for item in report["removed"]] == [killable]
    assert [item["path"] for item in report["skipped"]] == [protected]
    assert "unknown" in report["skipped"][0]["reason"]


def test_runtime_root_link_cannot_redirect_cleanup_elsewhere_in_project(tmp_path: Path) -> None:
    from orchestrator.jobs.runtime_ownership import cleanup_orphan_runtimes

    project = tmp_path / "project"
    project.mkdir()
    root = ProjectRoot(project)
    redirected = project / "runtime-target"
    candidate = redirected / "comfyui-outside-runtime"
    candidate.mkdir(parents=True)
    dead_pid, dead_created = _dead_process_identity()
    (candidate / RUNTIME_OWNER_FILE).write_text(json.dumps({
        "schema_version": 1,
        "owner_pid": dead_pid,
        "owner_create_time": dead_created,
        "worker_state": "not_started",
        "worker_pid": None,
        "worker_create_time": None,
    }), encoding="utf-8")
    runtime_root = project / "runtime"
    try:
        os.symlink(redirected, runtime_root, target_is_directory=True)
    except OSError:
        if os.name != "nt":
            raise
        command = subprocess.list2cmdline(["mklink", "/J", str(runtime_root), str(redirected)])
        subprocess.run(["cmd.exe", "/c", command], check=True, capture_output=True, text=True)

    report = cleanup_orphan_runtimes(root)

    assert candidate.is_dir()
    assert [item["path"] for item in report["skipped"]] == ["runtime"]


def test_kill_on_close_inference_never_removes_a_runtime_whose_worker_is_alive(
    tmp_path: Path,
) -> None:
    import json

    from orchestrator.jobs.runtime_ownership import RUNTIME_OWNER_FILE, cleanup_orphan_runtimes

    project = tmp_path / "project"
    project.mkdir()
    root = ProjectRoot(project)
    owner_pid, owner_created = _dead_process_identity()
    worker, worker_created = _live_process()
    relative = "runtime/comfyui-live-worker"
    root.make_dir(relative)
    root.write_text(f"{relative}/{RUNTIME_OWNER_FILE}", json.dumps({
        "schema_version": 1,
        "owner_pid": owner_pid,
        "owner_create_time": owner_created,
        "owner_kill_on_close": True,
        "worker_state": "running",
        "worker_pid": worker.pid,
        "worker_create_time": worker_created,
    }))
    try:
        report = cleanup_orphan_runtimes(root)
        assert root.resolve(relative).is_dir()
        assert report["removed"] == []
        assert report["skipped"] == [{"path": relative, "reason": "adapter worker process is alive"}]
    finally:
        worker.terminate()
        worker.wait(timeout=10)


def test_reconcile_project_discovery_refuses_old_json_job_record(tmp_path: Path) -> None:
    from orchestrator.api.app import create_app
    from orchestrator.jobs.journal import JobJournalError

    env = _environment(tmp_path)
    env.root.make_dir("state/jobs/requests")
    env.root.write_text("state/jobs/requests/req-1.json", json.dumps({"kind": "render"}))
    legacy_snapshot = Job(
        job_id="old-job",
        type=AdapterKind.SCENE.value,
        state="completed",
    ).model_dump(mode="json")
    env.root.write_text("state/jobs/old-job.json", json.dumps(legacy_snapshot))

    # Server startup must not fail when an unsupported old job record sits on disk.
    app = create_app(Settings(project_root=tmp_path), token="test-token", job_runner=env.runner)
    assert app is not None

    try:
        with pytest.raises(JobJournalError) as caught:
            env.runner.reconcile_project("p1", store=env.store)
        message = str(caught.value)
        assert "state/jobs/old-job.json" in message
        assert "no longer supported" in message
    finally:
        env.runner.close()


def test_reconcile_project_allows_request_payload_json(tmp_path: Path) -> None:
    env = _environment(tmp_path)
    env.root.make_dir("state/jobs/requests")
    env.root.write_text("state/jobs/requests/req-only.json", json.dumps({"kind": "render"}))
    job = Job(
        job_id="valid-job",
        type=AdapterKind.SCENE.value,
        state="completed",
    )
    _journal_job(env.root, job)
    try:
        report = env.runner.reconcile_project("p1", store=env.store)
        assert report["errors"] == []
        assert report["failed_jobs"] == []
    finally:
        env.runner.close()
