"""S3 items 1 and 3: a GPU that cannot be seen is its own, terminal error kind.

Written from the S3 brief only. NVML is replaced by a probe that fails like a powered-off
discrete card ("NVMLError_NoPermission"); the adapter is the shared fake. No Blender, GPU or
server is started.
"""

from __future__ import annotations

from typing import Any

import pytest

from orchestrator.jobs.lease import LazyNvmlProbe
from orchestrator.platform.errors import JobError, JobErrorKind
from tests.service.test_s2a_still_job_spec_independent import _seed_blocking_shot


class NVMLError_NoPermission(Exception):  # noqa: N801 - mirrors pynvml's class name.
    pass


def _invisible_gpu() -> LazyNvmlProbe:
    def factory() -> Any:
        raise NVMLError_NoPermission("Insufficient Permissions")

    return LazyNvmlProbe(factory)


def _hide_gpu(env: Any) -> None:
    probe = _invisible_gpu()
    env.lease.nvml = probe
    env._queue.nvml = probe


def _run_to_failure(env: Any, kind: Any):
    _seed_blocking_shot(env)
    env.adapter.release.set()
    job = env.runner.submit("p1", env.request(kind, required_vram_gb=2.0))
    env.runner.drain()
    return env.persisted_job(job.job_id)


# --- 1. error kind --------------------------------------------------------------------------


def test_gpu_unavailable_is_a_terminal_error_kind() -> None:
    kind = JobErrorKind("gpu_unavailable")

    assert kind.value == "gpu_unavailable"
    assert kind.retryable is False
    assert kind.policy.retry is None


def test_the_error_names_what_the_host_must_check() -> None:
    error = JobError(JobErrorKind("gpu_unavailable"), "NVML is not permitted")
    text = (error.message + " " + error.remediation).casefold()

    assert "mains power" in text
    assert "nvidia-smi" in text
    assert "gpu mode" in text or "gpu-mode" in text
    assert error.retryable is False
    assert error.to_log_record()["error_kind"] == "gpu_unavailable"
    assert error.to_log_record()["retryable"] is False


@pytest.mark.parametrize("kind_name", ["RENDER", "GENERATE"])
def test_a_gpu_job_that_cannot_see_the_gpu_fails_as_gpu_unavailable(env: Any, kind_name: str) -> None:
    _hide_gpu(env)

    job = _run_to_failure(env, getattr(env.AdapterKind, kind_name))

    assert job.state == "failed"
    assert job.error_kind == "gpu_unavailable", (kind_name, job.error_kind, job.error_message)
    message = (job.error_message or "").casefold()
    assert "mains power" in message
    assert "nvidia-smi" in message
    assert env.adapter.invocations == 0, "the adapter must not start without a measurable GPU"
    assert job.attempts <= 1, "a terminal error must not be retried"


def test_the_queue_admission_path_converts_nvml_failures_for_every_job_type(env: Any) -> None:
    """The shared point (lease/queue admission), not each caller, classifies the failure."""
    from orchestrator.domain.entities import Job

    _hide_gpu(env)
    for job_type in ("flux_still", "trellis_prop", "location_build"):
        attempts: list[int] = []
        with pytest.raises(JobError) as caught:
            env._queue.run(
                Job(job_id=f"job-{job_type}", type=job_type),
                lambda _job: attempts.append(1),
            )
        assert caught.value.kind is JobErrorKind("gpu_unavailable"), job_type
        assert caught.value.retryable is False
        assert attempts == [], "the work function must not run without a GPU"


def test_the_error_kind_is_not_worker_unreachable(env: Any) -> None:
    _hide_gpu(env)

    job = _run_to_failure(env, env.AdapterKind.RENDER)

    assert job.error_kind != "worker_unreachable"


# --- 3. build_location keeps working without the GPU ------------------------------------------


def _location_request(env: Any):
    from orchestrator.domain.entities import Location, Project
    from tests.location_support import make_location

    env.store.save(Project(project_id="p1", title="Loc", output_profile="dvr-2005"), expected_version=0)
    env.store.create(make_location("loc-test"))
    token = env.store.load_with_version(Location, "loc-test")[1]
    return env.AdapterRequest(
        kind=env.AdapterKind.LOCATION_BUILD,
        payload={"run_id": "run-loc", "preview_views": []},
        record_id="loc-test", record_version=token, episode_id=None, binding="location",
    )


def test_location_build_without_a_gpu_still_reaches_the_adapter_without_a_lease(env: Any) -> None:
    _hide_gpu(env)
    env.adapter.release.set()

    env.runner.submit("p1", _location_request(env))
    env.runner.drain()

    assert env.adapter.invocations == 1, "the structure preview must still run"
    assert env.adapter.lease_states_during_invoke == [False], "no GPU lease for the CPU preview"


def test_location_build_without_a_gpu_warns_that_it_ran_without_the_gpu(env: Any) -> None:
    _hide_gpu(env)
    env.adapter.release.set()

    job = env.runner.submit("p1", _location_request(env))
    env.runner.drain()

    persisted = env.persisted_job(job.job_id)
    assert persisted.error_kind != "gpu_unavailable"
    warnings = " ".join(persisted.warnings).casefold()
    assert "gpu" in warnings and "cpu" in warnings, persisted.warnings


def test_location_build_with_a_gpu_takes_the_lease_and_carries_no_cpu_warning(env: Any) -> None:
    env.adapter.release.set()

    job = env.runner.submit("p1", _location_request(env))
    env.runner.drain()

    assert env.adapter.lease_states_during_invoke == [True]
    assert not any("cpu" in warning.casefold() for warning in env.persisted_job(job.job_id).warnings)


def test_scene_render_still_requires_the_gpu_when_location_build_does_not(env: Any) -> None:
    _hide_gpu(env)

    job = _run_to_failure(env, env.AdapterKind.RENDER)

    assert job.error_kind == "gpu_unavailable"
    assert env.adapter.invocations == 0
