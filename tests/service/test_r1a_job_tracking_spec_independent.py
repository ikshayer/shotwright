"""Round 1a items B3 (jobs lost from tracking) and B8 (premature degrade error).

Written from the round 1a brief only; the runner is driven through its public methods with
the fake adapter from tests/service/conftest.py.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest

from orchestrator.domain.base import ShotStatus
from orchestrator.domain.entities import Job
from orchestrator.jobs.journal import append_job, job_record_lock, read_job
from orchestrator.jobs.lease import MemoryReading, current_process_identity
from orchestrator.platform.errors import JobError, JobErrorKind
from orchestrator.service.runner import ResultNotFinished
from tests.service.test_adapter_integration import (  # noqa: F401  (autouse fixture)
    _render_payloads,
    _shot,
)
from tests.service.test_job_reconciliation import _environment

_TERMINAL = {"completed", "failed", "cancelled"}


def _blocking_submit(env, **kwargs):
    job = env.runner.submit("p1", env.request(**kwargs))
    assert env.adapter.entered.wait(5), "the fake adapter never started the job"
    return job


# --- B3a: a failure-path exception still ends in a terminal state -----------------------


def _wait_until_idle(env) -> None:
    deadline = time.monotonic() + 10
    while env.runner.has_active_or_pending_jobs():
        assert time.monotonic() < deadline, "the runner never went idle"
        time.sleep(0.02)


def test_oserror_on_the_failure_path_still_leaves_a_terminal_job(
    env, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _shot(env.store)
    env.adapter.raise_error = JobError(JobErrorKind.INTERNAL, "adapter blew up")
    env.adapter.release.set()

    def broken_handler(*_args, **_kwargs):
        raise OSError("disk went away while writing the failure receipts")

    monkeypatch.setattr(env.runner, "_handle_execute_terminal_failure", broken_handler)
    job = env.runner.submit("p1", env.request())
    _wait_until_idle(env)

    record = read_job(env.root, job.job_id)
    assert record is not None
    if record["state"] not in _TERMINAL:
        # The brief allows one alternative: the job must be recoverable as failed on read.
        waited, timed_out = env.runner.wait_for_job("p1", job.job_id, timeout_sec=3)
        assert not timed_out
        assert waited["state"] == "failed"
    else:
        assert record["state"] == "failed"


def test_a_failed_job_never_stays_running_at_progress_085_in_the_journal(
    env, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _shot(env.store)
    env.adapter.raise_error = JobError(JobErrorKind.INTERNAL, "adapter blew up")
    env.adapter.release.set()
    monkeypatch.setattr(
        env.runner, "_handle_execute_terminal_failure",
        lambda *_a, **_k: (_ for _ in ()).throw(OSError("receipt write failed")),
    )
    job = env.runner.submit("p1", env.request())
    _wait_until_idle(env)
    waited, timed_out = env.runner.wait_for_job("p1", job.job_id, timeout_sec=3)
    assert not timed_out
    assert waited["state"] in _TERMINAL


def test_a_plain_adapter_failure_is_journalled_failed_with_its_cause(env) -> None:
    _shot(env.store)
    env.adapter.raise_error = JobError(JobErrorKind.INTERNAL, "distinctive adapter failure text")
    env.adapter.release.set()
    job = env.runner.submit("p1", env.request())
    env.runner.drain()
    record = read_job(env.root, job.job_id)
    assert record["state"] == "failed"
    assert "distinctive adapter failure text" in str(record.get("error_message"))


# --- B3b: wait_for_job recovers an untracked self-owned job ----------------------------


def _self_owned(env, job_id: str, *, state: str = "running", progress: float = 0.85) -> Job:
    pid, created = current_process_identity()
    assert (pid, created) == (env.runner.owner_pid, env.runner.owner_create_time)
    job = Job(
        job_id=job_id, type="scene", state=state, progress=progress,
        owner_pid=pid, owner_create_time=created,
        shot_id="missing-shot", episode_id="missing-episode", run_id=f"run-{job_id}",
    )
    env.root.make_dir("state/jobs")
    append_job(env.root, job)
    return job


def test_wait_for_job_on_an_untracked_self_owned_job_returns_failed_promptly(
    tmp_path: Path,
) -> None:
    env = _environment(tmp_path / "recon")
    try:
        job = _self_owned(env, "lost-from-tracking")
        started = time.monotonic()
        record, timed_out = env.runner.wait_for_job("p1", job.job_id, timeout_sec=30)
        elapsed = time.monotonic() - started
        assert timed_out is False, "an untracked job must not be reported as merely timed out"
        assert record["state"] == "failed"
        assert elapsed < 10, f"recovery took {elapsed:.1f}s of a 30s wait"
        message = str(record.get("error_message") or "").lower()
        assert "untracked" in message or "no longer tracked" in message or "recovered" in message
    finally:
        env.runner.close()


def test_the_recovery_from_wait_for_job_is_durable(tmp_path: Path) -> None:
    env = _environment(tmp_path / "recon")
    try:
        job = _self_owned(env, "lost-durable")
        env.runner.wait_for_job("p1", job.job_id, timeout_sec=30)
        assert read_job(env.root, job.job_id)["state"] == "failed"
    finally:
        env.runner.close()


def test_a_job_owned_by_another_live_process_is_not_declared_failed_by_wait(
    tmp_path: Path,
) -> None:
    import subprocess
    import sys

    import psutil

    env = _environment(tmp_path / "recon")
    other = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    try:
        job = Job(
            job_id="someone-elses", type="scene", state="running",
            owner_pid=other.pid, owner_create_time=psutil.Process(other.pid).create_time(),
            shot_id="missing-shot", episode_id="missing-episode", run_id="run-other",
        )
        env.root.make_dir("state/jobs")
        append_job(env.root, job)
        record, timed_out = env.runner.wait_for_job("p1", job.job_id, timeout_sec=0.5)
        assert timed_out is True
        assert record["state"] == "running"
    finally:
        other.terminate()
        other.wait(timeout=10)
        env.runner.close()


def test_a_legitimately_queued_job_is_not_misreported_as_lost(env) -> None:
    _shot(env.store)
    first = _blocking_submit(env)
    second = env.runner.submit("p1", env.request())
    try:
        record, timed_out = env.runner.wait_for_job("p1", second.job_id, timeout_sec=0.6)
        assert timed_out is True
        assert record["state"] in {"queued", "running"}
        assert record.get("error_kind") is None
        assert first.job_id != second.job_id
    finally:
        env.adapter.release.set()
        env.runner.drain()


def test_gpu_submission_queues_while_active_shotwright_work_uses_resources(
    env,
) -> None:
    """Transient free VRAM/RAM at submit must not reject work behind the GPU lease."""
    _shot(env.store)
    first = _blocking_submit(env)
    original_probe = env.nvml.device_memory
    queued = None
    try:
        # Model the active Shotwright job's allocation plus a tight host-memory moment.
        env.nvml.device_memory = lambda: MemoryReading(  # type: ignore[method-assign]
            used_mb=10_500, total_mb=11_940, free_mb=1_440,
        )
        env.host.ram_gb = 1.5
        queued = env.runner.submit(
            "p1", env.request(required_vram_gb=5.0, required_ram_gb=8.0),
        )
        queued_state = queued.state
    finally:
        env.nvml.device_memory = original_probe  # type: ignore[method-assign]
        env.host.ram_gb = 20.0
        env.adapter.release.set()
        env.runner.drain()

    assert queued is not None
    assert queued.job_id != first.job_id
    assert queued_state == "queued", "the second GPU job should wait behind the active lease"
    assert env.persisted_job(queued.job_id).state == "completed"


def test_gpu_submission_rejects_a_reservation_above_physical_device_capacity(env) -> None:
    """Only a physically impossible VRAM reservation remains a synchronous refusal."""
    _shot(env.store)

    with pytest.raises(JobError) as caught:
        env.runner.submit("p1", env.request(required_vram_gb=12.0))

    assert caught.value.kind is JobErrorKind.OUT_OF_MEMORY
    message = caught.value.message.casefold()
    assert "total" in message or "physical" in message or "device" in message


def test_same_kind_jobs_start_in_fifo_submission_order(env, monkeypatch: pytest.MonkeyPatch) -> None:
    """Dispatcher thread scheduling must not reorder equal-kind/equal-priority jobs."""
    _shot(env.store)
    started: list[str] = []
    original_invoke = env.adapter.invoke

    def record_start(request, job, *, queue):
        started.append(job.job_id)
        return original_invoke(request, job, queue=queue)

    monkeypatch.setattr(env.adapter, "invoke", record_start)
    submitted = [_blocking_submit(env)]
    submitted.extend(env.runner.submit("p1", env.request()) for _ in range(5))
    try:
        env.adapter.release.set()
        env.runner.drain()
    finally:
        env.adapter.release.set()
        env.runner.drain()

    assert len({job.type for job in submitted}) == 1
    assert started == [job.job_id for job in submitted], (
        "same-kind jobs started in a different order than they were accepted: "
        f"submitted={[job.job_id for job in submitted]!r}, started={started!r}"
    )
    assert all(env.persisted_job(job.job_id).state == "completed" for job in submitted)


def test_a_running_tracked_job_is_not_misreported_as_lost(env) -> None:
    _shot(env.store)
    job = _blocking_submit(env)
    try:
        record, timed_out = env.runner.wait_for_job("p1", job.job_id, timeout_sec=0.5)
        assert timed_out is True
        assert record["state"] == "running"
    finally:
        env.adapter.release.set()
        env.runner.drain()
    assert env.persisted_job(job.job_id).state == "completed"


# --- B3c: a cancel whose journal write timed out leaves queue and journal in agreement --


def test_a_queued_cancel_whose_write_times_out_does_not_strand_the_job_as_queued(env) -> None:
    _shot(env.store)
    first = _blocking_submit(env)
    second = env.runner.submit("p1", env.request())

    holding = threading.Event()
    release = threading.Event()

    def hold_lock() -> None:
        with job_record_lock(env.root, second.job_id):
            holding.set()
            release.wait(10)

    holder = threading.Thread(target=hold_lock, daemon=True)
    holder.start()
    assert holding.wait(5)
    try:
        env.runner.cancel("p1", second.job_id, deadline=time.monotonic() + 0.3)
    finally:
        release.set()
        holder.join(5)
        env.adapter.release.set()
    env.runner.drain()

    assert env.persisted_job(first.job_id).state == "completed"
    final = read_job(env.root, second.job_id)
    assert final["state"] in {"cancelled", "completed", "failed"}, (
        f"the cancelled queued job was left {final['state']!r} in the journal"
    )
    if final["state"] == "cancelled":
        assert env.adapter.invocations == 1, "a cancelled queued job must not run"


# --- B8: degrade_media while the master is still running names that job ---------------


def test_degrade_while_the_master_job_is_running_names_the_job_and_its_state(env) -> None:
    _shot(env.store, status=ShotStatus.BUILDING)
    master = _blocking_submit(env, kind=env.AdapterKind.RENDER)
    try:
        with pytest.raises(ResultNotFinished) as caught:
            env.runner.submit(
                "p1", env.request(kind=env.AdapterKind.DEGRADE, payload={}),
            )
        error = caught.value
        assert master.job_id in str(error)
        assert error.job_id == master.job_id
        assert error.state in {"running", "queued"}
        assert error.state in str(error)
        assert error.remediation
    finally:
        env.adapter.release.set()
        env.runner.drain()


def test_degrade_with_no_master_job_at_all_keeps_the_plain_no_master_error(env) -> None:
    _shot(env.store, status=ShotStatus.BUILDING)
    with pytest.raises(JobError) as caught:
        env.runner.submit("p1", env.request(kind=env.AdapterKind.DEGRADE, payload={}))
    assert "no master output" in caught.value.message
    assert not isinstance(caught.value, ResultNotFinished)


def test_the_not_finished_error_maps_to_a_retryable_409_with_the_job_id() -> None:
    from orchestrator.api.errors import describe

    status, body = describe(ResultNotFinished(
        "master render job 'abc' is still running", job_id="abc", state="running",
        remediation="wait for it",
    ))
    assert status == 409
    assert body["retryable"] is True
    assert body["details"]["job_id"] == "abc"
    assert body["details"]["state"] == "running"
