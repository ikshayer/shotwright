"""Additional queue assertions that render progress stays observational."""

from __future__ import annotations

import threading

from orchestrator.domain.entities import Job
from orchestrator.jobs.journal import read_job
from orchestrator.platform.settings import Settings
from tests.jobs.test_lease import Clock
from tests.jobs.test_queue import build, make_job


def test_startup_allowance_and_throughput_floor_are_not_resource_settings() -> None:
    resources = Settings().resources
    assert not hasattr(resources, "startup_allowance_seconds")
    assert not hasattr(resources, "throughput_floor_per_second")


def test_queue_does_not_turn_silence_into_failure(tmp_path) -> None:
    env = build(
        tmp_path,
        queue_clock=Clock(step=0.001),
    )
    job = make_job(job_id="queue-silent-worker")

    def remain_silent(_job: Job) -> str:
        threading.Event().wait(timeout=0.02)
        return "completed after silence"

    assert env.queue.run(job, remain_silent) == "completed after silence"
    record = read_job(env.root, job.job_id)
    assert record is not None and record.get("state") == "completed"
    assert record.get("error_origin") is None
