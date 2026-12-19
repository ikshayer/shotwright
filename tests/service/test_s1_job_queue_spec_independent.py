"""S1 items 1 and 2: GPU submissions are queued (not refused) and start in FIFO order.

Written from the S1 brief only. Driven through the runner's public methods with the fake
adapter, fake NVML and fake host from tests/service/conftest.py (device total: 11940 MB).
"""

from __future__ import annotations

import pytest

from orchestrator.jobs.lease import MemoryReading
from orchestrator.platform.errors import JobError, JobErrorKind
from tests.service.test_adapter_integration import (  # noqa: F401  (autouse fixture)
    _render_payloads,
    _shot,
)

_TERMINAL = {"completed", "failed", "cancelled"}


def _blocking_submit(env, **kwargs):
    job = env.runner.submit("p1", env.request(**kwargs))
    assert env.adapter.entered.wait(5), "the fake adapter never started the job"
    return job


def _record_starts(env, monkeypatch: pytest.MonkeyPatch, *, fail_ids: frozenset[str] = frozenset()):
    started: list[str] = []
    original_invoke = env.adapter.invoke

    def invoke(request, job, *, queue):
        started.append(job.job_id)
        if job.job_id in fail_ids:
            raise JobError(JobErrorKind.INTERNAL, "earlier job failed on purpose")
        return original_invoke(request, job, queue=queue)

    monkeypatch.setattr(env.adapter, "invoke", invoke)
    return started


def test_gpu_submit_is_accepted_while_own_job_holds_most_of_the_vram(env) -> None:
    _shot(env.store)
    running = _blocking_submit(env)
    original_probe = env.nvml.device_memory
    # Shotwright's own running job has taken nearly the whole 11.94 GB card.
    env.nvml.device_memory = lambda: MemoryReading(  # type: ignore[method-assign]
        used_mb=10_500, total_mb=11_940, free_mb=1_440,
    )
    try:
        queued = env.runner.submit("p1", env.request(required_vram_gb=5.0))
        assert queued.job_id != running.job_id
        assert queued.state == "queued"
    finally:
        env.nvml.device_memory = original_probe  # type: ignore[method-assign]
        env.adapter.release.set()
        env.runner.drain()
    assert env.persisted_job(queued.job_id).state in _TERMINAL


def test_gpu_submit_with_no_gpu_work_running_is_also_accepted_when_free_vram_is_low(env) -> None:
    _shot(env.store)
    env.nvml.device_memory = lambda: MemoryReading(  # type: ignore[method-assign]
        used_mb=11_000, total_mb=11_940, free_mb=940,
    )
    job = env.runner.submit("p1", env.request(required_vram_gb=5.0))
    assert job.state == "queued"
    env.adapter.release.set()
    env.runner.drain()
    final = env.persisted_job(job.job_id)
    assert final.state in _TERMINAL
    if final.state == "failed":
        # A genuine shortage at start must say what was short, not fail silently.
        assert final.error_kind == JobErrorKind.OUT_OF_MEMORY.value
        assert final.error_message


def test_gpu_submit_is_refused_when_the_request_exceeds_total_card_vram(env) -> None:
    _shot(env.store)
    with pytest.raises(JobError) as caught:
        env.runner.submit("p1", env.request(required_vram_gb=16.0))
    assert caught.value.kind is JobErrorKind.OUT_OF_MEMORY
    assert caught.value.message


def test_a_request_just_under_total_card_vram_is_never_refused_at_submit(env) -> None:
    _shot(env.store)
    job = env.runner.submit("p1", env.request(required_vram_gb=11.0))
    assert job.state == "queued"
    env.adapter.release.set()
    env.runner.drain()


def test_same_kind_jobs_start_in_submission_order(env, monkeypatch: pytest.MonkeyPatch) -> None:
    _shot(env.store)
    started = _record_starts(env, monkeypatch)
    jobs = [_blocking_submit(env)]
    jobs.extend(env.runner.submit("p1", env.request()) for _ in range(6))
    env.adapter.release.set()
    env.runner.drain()

    assert started == [job.job_id for job in jobs]
    assert all(env.persisted_job(job.job_id).state == "completed" for job in jobs)


def test_a_cancelled_queued_job_does_not_block_or_reorder_later_jobs(
    env, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _shot(env.store)
    started = _record_starts(env, monkeypatch)
    first = _blocking_submit(env)
    second = env.runner.submit("p1", env.request())
    third = env.runner.submit("p1", env.request())
    fourth = env.runner.submit("p1", env.request())

    env.runner.cancel("p1", second.job_id)
    env.adapter.release.set()
    env.runner.drain()

    assert env.persisted_job(second.job_id).state == "cancelled"
    assert started == [first.job_id, third.job_id, fourth.job_id]
    assert env.persisted_job(third.job_id).state == "completed"
    assert env.persisted_job(fourth.job_id).state == "completed"


def test_a_failing_earlier_job_does_not_block_later_jobs(
    env, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _shot(env.store)
    # Job ids are not known before submission, so the first job to start is the one that fails.
    failed_once: list[str] = []
    original_invoke = env.adapter.invoke

    def invoke(request, job, *, queue):
        if not failed_once:
            failed_once.append(job.job_id)
            raise JobError(JobErrorKind.INTERNAL, "earlier job failed on purpose")
        return original_invoke(request, job, queue=queue)

    monkeypatch.setattr(env.adapter, "invoke", invoke)
    env.adapter.release.set()
    first = env.runner.submit("p1", env.request())
    second = env.runner.submit("p1", env.request())
    third = env.runner.submit("p1", env.request())
    env.runner.drain()

    assert env.persisted_job(first.job_id).state == "failed"
    assert env.persisted_job(second.job_id).state == "completed"
    assert env.persisted_job(third.job_id).state == "completed"
    assert failed_once == [first.job_id]
