"""A retained-slot watcher may only act on the attempt that created it."""

from __future__ import annotations

import json
import threading
from pathlib import Path

import pytest

from orchestrator.jobs.gpu_slot import GpuExecutionSlot, mark_retained_gpu_slot_released
from orchestrator.jobs.lease import GpuLease
from orchestrator.platform.errors import JobError, JobErrorKind
from tests.jobs.test_queue import build, make_job


@pytest.mark.parametrize("pause_at", ["before_recovery", "before_release"])
def test_old_recovery_cannot_stop_or_release_the_next_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pause_at: str,
) -> None:
    env = build(tmp_path)
    slot = GpuExecutionSlot(env.root)
    lease = GpuLease(
        env.root, env.settings, nvml=env.nvml, worker=env.worker,
        clock=env.lease_clock, pid_alive=lambda _pid: True, execution_slot=slot,
    )
    env.queue.lease = lease
    old_job = make_job(job_id="retained-first")
    next_job = make_job(job_id="subsequent-attempt")

    # The first attempt finishes, but worker cleanup fails once, retaining the
    # real lease record and shared OS slot. Subsequent explicit cleanup can work.
    original_unload = env.worker.unload
    unload_failed = False

    def fail_first_unload() -> None:
        nonlocal unload_failed
        if not unload_failed:
            unload_failed = True
            env.worker.calls.append("unload-failed")
            raise JobError(JobErrorKind.WORKER_UNREACHABLE, "first worker stop unconfirmed")
        original_unload()

    def confirmed_stopped() -> bool:
        env.worker.calls.append("confirm_stopped")
        return True

    monkeypatch.setattr(env.worker, "unload", fail_first_unload)
    monkeypatch.setattr(env.worker, "confirm_stopped", confirmed_stopped, raising=False)
    monkeypatch.setattr(
        env.worker, "snapshot_descendants", lambda: env.worker.calls.append("snapshot"), raising=False,
    )

    parked = threading.Event()
    allow_recovery = threading.Event()
    recovery_threads: list[threading.Thread] = []
    original_run = threading.Thread.run

    def gated_thread_run(thread: threading.Thread) -> None:
        if thread.name == f"gpu-slot-recovery-{old_job.job_id}":
            recovery_threads.append(thread)
            if pause_at == "before_recovery":
                parked.set()
                assert allow_recovery.wait(timeout=10)
        original_run(thread)

    monkeypatch.setattr(threading.Thread, "run", gated_thread_run)

    if pause_at == "before_release":
        original_release = lease._release_locked

        def gated_release(*args: object, **kwargs: object) -> object:
            # Pause after the watcher has confirmed exit and reached the release
            # boundary. A check preceding this boundary alone is insufficient.
            if threading.current_thread() in recovery_threads:
                parked.set()
                assert allow_recovery.wait(timeout=10)
            return original_release(*args, **kwargs)

        monkeypatch.setattr(lease, "_release_locked", gated_release)

    second_entered = threading.Event()
    finish_second = threading.Event()
    takeover_started = threading.Event()
    outcomes: list[object] = []

    def second_work(_job: object) -> str:
        second_entered.set()
        assert finish_second.wait(timeout=10)
        return "second artifact"

    def take_next_attempt() -> None:
        try:
            # Complete the old cleanup explicitly, then acquire through the same
            # queue. The old asynchronous watcher is still suspended.
            takeover_started.set()
            lease.release(1024, 0.2)
            outcomes.append(env.queue.run(next_job, second_work))
        except Exception as exc:  # noqa: BLE001 - report errors from the test thread.
            outcomes.append(exc)

    next_thread = threading.Thread(target=take_next_attempt, daemon=True)
    try:
        with pytest.raises(JobError):
            env.queue.run(old_job, lambda _job: "first artifact")
        assert old_job.gpu_slot_retained and slot.is_held()
        old_token = json.loads(env.root.read_text("jobs/gpu_lease.json"))["token"]
        assert parked.wait(timeout=3), "retained recovery did not reach its gate"

        next_thread.start()
        assert takeover_started.wait(timeout=3)
        if pause_at == "before_release" and not second_entered.wait(timeout=2):
            # A correct implementation may serialize the release boundary with
            # normal lease turnover. In that case let the protected recovery
            # finish so the next attempt can acquire; it must still be safe.
            allow_recovery.set()
        assert second_entered.wait(timeout=3), f"second attempt did not start: {outcomes!r}"
        next_token = json.loads(env.root.read_text("jobs/gpu_lease.json"))["token"]
        assert next_token != old_token
        assert slot.is_held()
        worker_calls_before = list(env.worker.calls)

        allow_recovery.set()
        recovery_thread, = recovery_threads
        recovery_thread.join(timeout=3)
        assert not recovery_thread.is_alive(), "stale recovery did not retire"
        assert env.worker.calls == worker_calls_before, "old recovery acted on the next worker"
        assert slot.is_held(), "old recovery relinquished the next attempt's GPU slot"
        assert json.loads(env.root.read_text("jobs/gpu_lease.json"))["token"] == next_token

        finish_second.set()
        next_thread.join(timeout=3)
        assert not next_thread.is_alive()
        assert outcomes == ["second artifact"]
        assert not slot.is_held()
    finally:
        allow_recovery.set()
        finish_second.set()
        env.queue._recovery_stop.set()
        if next_thread.ident is not None:
            next_thread.join(timeout=3)
        for thread in recovery_threads:
            thread.join(timeout=3)
        slot.release()
        mark_retained_gpu_slot_released(env.root.path, old_job.job_id)


def test_retained_attempt_yields_no_release_once_a_later_attempt_holds_the_slot(
    tmp_path: Path,
) -> None:
    env = build(tmp_path)
    slot = GpuExecutionSlot(env.root)
    lease = GpuLease(
        env.root, env.settings, nvml=env.nvml, worker=env.worker,
        clock=env.lease_clock, pid_alive=lambda _pid: True, execution_slot=slot,
    )
    lease.acquire(1.0)
    old_attempt = lease.attempt
    assert old_attempt is not None
    with lease.retained_attempt(old_attempt) as release:
        assert release is not None, "the original attempt is still the holder"
    lease.release(1024, 0.2)
    lease.acquire(1.0)
    try:
        assert lease.attempt is not old_attempt
        with lease.retained_attempt(old_attempt) as release:
            assert release is None, "a stale attempt must not be handed the next attempt's release"
        assert slot.is_held()
    finally:
        lease.release(1024, 0.2)
