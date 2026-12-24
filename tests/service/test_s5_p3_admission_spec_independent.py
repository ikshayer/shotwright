"""S5 patch 3 item 1: a job short of RAM, VRAM or disk waits instead of failing at once.

Written from the patch spec only. Real JobRunner and JobQueue; the host and NVML probes
are fakes whose readings the test changes while a job is waiting.
"""

from __future__ import annotations

import time

import pytest

from orchestrator.jobs.lease import MemoryReading
from orchestrator.platform.errors import JobError, JobErrorKind
from tests.service.test_adapter_integration import (  # noqa: F401  (autouse fixture)
    _render_payloads,
    _shot,
)

_TERMINAL = {"completed", "failed", "cancelled"}


@pytest.fixture
def waiting_env(env):
    env._queue.admission_wait_seconds = 20.0
    return env


def _until(predicate, *, seconds: float = 6.0) -> bool:
    """Bounded poll on an observable condition (the job's persisted record)."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return predicate()


def _is_waiting(env, job_id: str) -> bool:
    return bool(env.persisted_job(job_id).waiting_for)


def _finish(env) -> None:
    env.adapter.release.set()
    env.runner.drain()


@pytest.mark.parametrize("cpu_kind", [False, True])
def test_a_job_short_of_ram_waits_with_a_reason_then_runs(waiting_env, cpu_kind) -> None:
    env = waiting_env
    _shot(env.store)
    env.host.ram_gb = 10.5
    kind = env.AdapterKind.SCENE if cpu_kind else env.AdapterKind.RENDER
    job = env.runner.submit("p1", env.request(kind, required_ram_gb=11.0))

    assert _until(lambda: _is_waiting(env, job.job_id)), "job never showed a waiting_for reason"
    waiting = env.persisted_job(job.job_id)
    assert waiting.state != "failed"
    assert "RAM" in waiting.waiting_for
    assert "10.5" in waiting.waiting_for and "11" in waiting.waiting_for
    assert not env.adapter.started

    env.host.ram_gb = 16.0
    assert env.adapter.entered.wait(6), "job was not admitted once enough RAM was free"
    _finish(env)
    final = env.persisted_job(job.job_id)
    assert final.state == "completed"
    assert not final.waiting_for


def test_a_job_short_of_vram_waits_then_runs(waiting_env) -> None:
    env = waiting_env
    _shot(env.store)
    env.nvml.device_memory = lambda: MemoryReading(  # type: ignore[method-assign]
        used_mb=11_000, total_mb=11_940, free_mb=940,
    )
    job = env.runner.submit("p1", env.request(required_vram_gb=5.0))

    assert _until(lambda: _is_waiting(env, job.job_id))
    assert "VRAM" in env.persisted_job(job.job_id).waiting_for

    env.nvml.device_memory = lambda: MemoryReading(  # type: ignore[method-assign]
        used_mb=1_000, total_mb=11_940, free_mb=10_940,
    )
    assert env.adapter.entered.wait(6)
    _finish(env)
    assert env.persisted_job(job.job_id).state == "completed"


def test_a_job_short_of_disk_waits_then_runs(waiting_env) -> None:
    env = waiting_env
    _shot(env.store)
    env.host.disk_gb = 3.0
    job = env.runner.submit("p1", env.request(required_disk_gb=40.0))

    assert _until(lambda: _is_waiting(env, job.job_id))
    assert "disk" in env.persisted_job(job.job_id).waiting_for.lower()

    env.host.disk_gb = 500.0
    assert env.adapter.entered.wait(6)
    _finish(env)
    assert env.persisted_job(job.job_id).state == "completed"


def test_a_ram_need_above_machine_total_fails_at_once_and_clearly(waiting_env, monkeypatch) -> None:
    env = waiting_env
    _shot(env.store)
    monkeypatch.setattr(env.host, "total_ram_gb", lambda: 32.0, raising=False)
    monkeypatch.setattr(env.host, "total_disk_gb", lambda _p: 1000.0, raising=False)
    started = time.monotonic()
    try:
        job = env.runner.submit("p1", env.request(required_ram_gb=64.0))
    except JobError as refused:
        assert refused.kind is JobErrorKind.OUT_OF_MEMORY
        assert "64" in refused.message and "32" in refused.message
    else:
        assert _until(lambda: env.persisted_job(job.job_id).state in _TERMINAL, seconds=4.0)
        final = env.persisted_job(job.job_id)
        assert final.state == "failed"
        assert final.error_kind == JobErrorKind.OUT_OF_MEMORY.value
        assert "64" in final.error_message and "32" in final.error_message
        assert not final.waiting_for
    assert time.monotonic() - started < 5.0, "an impossible need must not wait"
    env.adapter.release.set()
    env.runner.drain()


def test_a_vram_need_above_card_total_fails_at_once(waiting_env) -> None:
    env = waiting_env
    _shot(env.store)
    with pytest.raises(JobError) as caught:
        env.runner.submit("p1", env.request(required_vram_gb=16.0))
    assert caught.value.kind is JobErrorKind.OUT_OF_MEMORY
    assert "16" in caught.value.message


def test_a_disk_need_above_volume_total_fails_at_once(waiting_env, monkeypatch) -> None:
    env = waiting_env
    _shot(env.store)
    monkeypatch.setattr(env.host, "total_ram_gb", lambda: 64.0, raising=False)
    monkeypatch.setattr(env.host, "total_disk_gb", lambda _p: 200.0, raising=False)
    try:
        job = env.runner.submit("p1", env.request(required_disk_gb=900.0))
    except JobError as refused:
        assert refused.kind is JobErrorKind.DISK_EXHAUSTED
        assert "200" in refused.message
    else:
        assert _until(lambda: env.persisted_job(job.job_id).state in _TERMINAL, seconds=4.0)
        final = env.persisted_job(job.job_id)
        assert final.state == "failed"
        assert final.error_kind == JobErrorKind.DISK_EXHAUSTED.value
    env.adapter.release.set()
    env.runner.drain()


def test_cancelling_a_waiting_job_is_prompt(waiting_env) -> None:
    env = waiting_env
    _shot(env.store)
    env.host.ram_gb = 4.0
    job = env.runner.submit("p1", env.request(required_ram_gb=11.0))
    assert _until(lambda: _is_waiting(env, job.job_id))

    env.runner.cancel("p1", job.job_id)

    assert _until(lambda: env.persisted_job(job.job_id).state in _TERMINAL, seconds=4.0)
    final = env.persisted_job(job.job_id)
    assert final.state == "cancelled"
    assert not env.adapter.started
    env.runner.drain()


def test_two_waiting_jobs_are_never_admitted_beyond_the_limit(waiting_env) -> None:
    env = waiting_env
    _shot(env.store)
    # Host RAM reads as `machine_gb` minus 11 GB for each job the fake worker is running, so
    # a second job admitted alongside the first would be over the limit.
    machine_gb = [4.0]
    env.host.free_ram_gb = lambda: machine_gb[0] - 11.0 * env.adapter.active  # type: ignore[method-assign]
    first = env.runner.submit("p1", env.request(required_ram_gb=11.0))
    second = env.runner.submit("p1", env.request(required_ram_gb=11.0))
    assert _until(lambda: _is_waiting(env, first.job_id))
    assert not env.adapter.started

    machine_gb[0] = 12.0  # room for exactly one job
    assert env.adapter.entered.wait(6)
    # Give the second job real opportunities to be (wrongly) admitted while the first runs.
    deadline = time.monotonic() + 1.5
    while time.monotonic() < deadline:
        assert env.adapter.invocations == 1, "second job admitted while the first held the RAM"
        time.sleep(0.05)
    assert env.persisted_job(second.job_id).state == "queued"

    env.adapter.release.set()
    env.runner.drain()
    assert env.adapter.max_active == 1
    assert env.persisted_job(first.job_id).state == "completed"
    assert env.persisted_job(second.job_id).state == "completed"
