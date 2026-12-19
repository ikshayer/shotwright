"""Legacy startup-watchdog settings are ignored; progress stays observational."""

from __future__ import annotations

import math
import threading
from pathlib import Path

import pytest

from orchestrator.domain.entities import Job
from orchestrator.platform.errors import JobError, JobErrorKind
from orchestrator.platform.settings import Settings
from tests.jobs.test_lease import Clock, make_settings
from tests.jobs.test_queue import build, make_job, persisted


@pytest.mark.parametrize("allowance", [-1.0, math.nan, math.inf, -math.inf])
def test_legacy_startup_allowance_does_not_block_job_execution(
    tmp_path: Path, allowance: float
) -> None:
    env = build(tmp_path)
    calls: list[str] = []
    job = make_job()

    env.queue.run(job, lambda _j: calls.append("worker"), startup_allowance_seconds=allowance)

    assert calls == ["worker"]
    assert persisted(env.root, job.job_id)["state"] == "completed"


@pytest.mark.parametrize("allowance", [-1.0, math.nan, math.inf, -math.inf])
def test_legacy_startup_allowance_setting_is_ignored(allowance: float) -> None:
    settings = make_settings(resources={"startup_allowance_seconds": allowance})
    assert not hasattr(settings.resources, "startup_allowance_seconds")


@pytest.mark.parametrize("floor", [math.nan, math.inf, -math.inf])
def test_legacy_throughput_floor_setting_is_ignored(floor: float) -> None:
    settings = make_settings(resources={"throughput_floor_per_second": floor})
    assert not hasattr(settings.resources, "throughput_floor_per_second")


def test_job_completes_with_legacy_limit_settings_ignored(tmp_path: Path) -> None:
    env = build(
        tmp_path,
        resources={"throughput_floor_per_second": 0.0},
        budget={"gpu_minutes_per_shot": 1e9, "gpu_minutes_per_episode": 1e9,
                "per_shot_wall_clock_seconds": 1e9},
        queue_clock=Clock(step=1000.0),
    )
    job = make_job()
    assert env.queue.run(job, lambda _j: "finished", startup_allowance_seconds=0.0) == "finished"
    assert persisted(env.root, job.job_id)["state"] == "completed"


def test_worker_can_report_progress_after_silent_startup_and_complete(tmp_path: Path) -> None:
    env = build(tmp_path, queue_clock=Clock(step=0.001))

    def work(job: Job) -> str:
        job.progress = 0.5
        return "done"

    assert env.queue.run(make_job(), work) == "done"


def test_silent_startup_strictly_before_allowance_then_progress_completes(tmp_path: Path) -> None:
    env = build(tmp_path, queue_clock=Clock(step=0.001))

    def delayed_progress(job: Job) -> str:
        # A delay before the first progress update is ordinary work.
        threading.Event().wait(timeout=0.02)
        job.progress = 0.5
        return "done"

    assert env.queue.run(make_job(), delayed_progress) == "done"


def test_immediate_first_progress_is_accepted_with_zero_startup_allowance(tmp_path: Path) -> None:
    env = build(tmp_path, queue_clock=Clock(step=0.1))

    def immediate_progress(job: Job) -> str:
        job.progress = 0.5
        # Keep the worker active long enough for the watcher to observe its first sample.
        threading.Event().wait(timeout=0.05)
        return "done"

    assert env.queue.run(make_job(), immediate_progress) == "done"


def test_no_first_progress_does_not_automatically_stop_worker(tmp_path: Path) -> None:
    env = build(tmp_path, queue_clock=Clock(step=0.001))
    terminate_calls: list[bool] = []
    env.worker.terminate = lambda: (terminate_calls.append(True), True)[1]  # type: ignore[method-assign]

    def silent(_job: Job) -> None:
        threading.Event().wait(timeout=0.02)

    assert env.queue.run(make_job(), silent) is None
    assert terminate_calls == []


def test_no_first_progress_completes_and_releases_lease(tmp_path: Path) -> None:
    env = build(tmp_path, queue_clock=Clock(step=0.001))

    def silent(_job: Job) -> None:
        threading.Event().wait(timeout=0.02)

    env.queue.run(make_job(), silent)
    from tests.jobs.test_queue import lease_is_free

    assert lease_is_free(env)


def test_silence_after_first_progress_does_not_automatically_stop_worker(tmp_path: Path) -> None:
    env = build(tmp_path, queue_clock=Clock(step=0.1))
    terminate_calls: list[bool] = []
    env.worker.terminate = lambda: (terminate_calls.append(True), True)[1]  # type: ignore[method-assign]

    def silent_after_startup(job: Job) -> None:
        job.progress = 0.25
        threading.Event().wait(timeout=0.02)

    assert env.queue.run(make_job(), silent_after_startup) is None
    assert terminate_calls == []


def test_slow_progress_rate_does_not_automatically_stop_worker(tmp_path: Path) -> None:
    env = build(tmp_path, queue_clock=Clock(step=0.1))
    terminate_calls: list[bool] = []
    env.worker.terminate = lambda: (terminate_calls.append(True), True)[1]  # type: ignore[method-assign]

    def slow_progress(job: Job) -> None:
        job.progress = 0.25
        # A slow update remains observational.
        threading.Event().wait(timeout=0.02)
        job.progress = 0.2501

    assert env.queue.run(make_job(), slow_progress) is None
    assert terminate_calls == []


def test_worker_job_error_keeps_correlation_fields(tmp_path: Path) -> None:
    env = build(tmp_path, queue_clock=Clock(step=0.001))
    job = make_job(job_id="job-correlated", shot_id="shot-correlated", run_id="run-correlated")

    def fail(_job: Job) -> None:
        raise JobError(JobErrorKind.INVALID_MANIFEST, "worker failed during startup")

    with pytest.raises(JobError) as info:
        env.queue.run(job, fail)
    assert info.value.kind is JobErrorKind.INVALID_MANIFEST
    assert info.value.job_id == "job-correlated"
    assert info.value.shot_id == "shot-correlated"
    assert info.value.run_id == "run-correlated"


def test_elapsed_time_does_not_stop_a_silent_worker(tmp_path: Path) -> None:
    env = build(
        tmp_path,
        queue_clock=Clock(step=1000.0),
    )
    terminate_calls: list[bool] = []
    env.worker.terminate = lambda: (terminate_calls.append(True), True)[1]  # type: ignore[method-assign]

    def startup_stall(_job: Job) -> None:
        threading.Event().wait(timeout=0.02)

    assert env.queue.run(make_job(), startup_stall) is None
    assert terminate_calls == []


def test_startup_allowance_is_not_a_resource_setting() -> None:
    assert not hasattr(Settings().resources, "startup_allowance_seconds")
