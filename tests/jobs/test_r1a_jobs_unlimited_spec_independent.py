"""Round 1a items A1 and A2: jobs run until done or cancelled; no budget, wall clock or
stall guess; real-danger admission stays; large projects warn instead of refusing.

Written from the round 1a brief and docs/ai-freedom/plan.md section 1 only.
"""

from __future__ import annotations

import pathlib
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from orchestrator.domain.entities import Job
from orchestrator.platform.errors import JobError, JobErrorKind
from orchestrator.platform.settings import Settings
from tests.jobs.test_lease import Clock
from tests.jobs.test_queue import (  # noqa: F401  (autouse fixture: no long sleeps)
    _cap_sleep,
    build,
    make_job,
    persisted,
)

_REPO = Path(__file__).resolve().parents[2]
_HOUR = 3600.0


# --- A1: silence is never a failure ---------------------------------------------------


def test_job_with_no_progress_for_many_fake_hours_is_not_killed(tmp_path: Path) -> None:
    # Every clock read advances ten fake hours, and the worker never reports progress.
    env = build(tmp_path, queue_clock=Clock(step=10 * _HOUR))
    job = make_job(job_id="silent-for-hours")

    def silent(_job: Job) -> str:
        threading.Event().wait(timeout=0.05)
        return "finished"

    assert env.queue.run(job, silent) == "finished"
    record = persisted(env.root, job.job_id)
    assert record["state"] == "completed"
    assert record.get("error_kind") is None
    assert record.get("error_message") in (None, "")


def test_quiet_job_never_gets_a_stall_or_thrash_failure_message(tmp_path: Path) -> None:
    env = build(tmp_path, queue_clock=Clock(step=_HOUR))
    job = make_job(job_id="quiet")
    # Progress is pinned at zero for the whole run; the fake clock moves hours per read.
    assert env.queue.run(job, lambda _j: "ok") == "ok"
    record = persisted(env.root, job.job_id)
    blob = " ".join(str(value).lower() for value in record.values())
    for phrase in ("thrash", "stall", "throughput", "budget", "wall clock", "wall-clock"):
        assert phrase not in blob, phrase


def test_no_vram_thrash_budget_or_wall_clock_failure_text_remains_in_the_product() -> None:
    offenders: list[str] = []
    for path in sorted((_REPO / "orchestrator").rglob("*.py")):
        text = path.read_text(encoding="utf-8", errors="replace").lower()
        for phrase in ("vram thrash", "thrash suspected", "_fail_throughput_stall"):
            if phrase in text:
                offenders.append(f"{path.relative_to(_REPO)}: {phrase}")
    assert not offenders, offenders


def test_settings_carry_no_budget_or_stall_thresholds() -> None:
    settings = Settings()
    assert "budget" not in Settings.model_fields
    assert not hasattr(settings, "budget")
    for name in ("throughput_floor_per_second", "startup_allowance_seconds"):
        assert not hasattr(settings.resources, name), name
    assert not hasattr(settings.location_sandbox, "wall_clock_seconds")


def test_many_hours_of_gpu_use_never_trip_a_per_shot_or_episode_ceiling(tmp_path: Path) -> None:
    # Old ceilings were 20 GPU-minutes per shot and 240 per episode. Run twenty jobs of
    # the same shot, each recording an hour of GPU time.
    env = build(tmp_path, queue_clock=Clock(step=_HOUR))
    for index in range(20):
        job = make_job(job_id=f"long-{index}", shot_id="shot-1", episode_id="ep-1")
        assert env.queue.run(job, lambda _j: "ok") == "ok"
        assert persisted(env.root, job.job_id)["state"] == "completed"


def test_usage_seconds_are_still_recorded_on_the_job(tmp_path: Path) -> None:
    env = build(tmp_path, queue_clock=Clock(step=30.0))
    job = make_job(job_id="usage")
    env.queue.run(job, lambda _j: "ok")
    metrics = persisted(env.root, job.job_id).get("resource_metrics") or {}
    recorded = [value for key, value in metrics.items() if "second" in key]
    assert recorded, f"no seconds-used metric recorded: {metrics}"
    assert max(float(value) for value in recorded) > 0.0


def test_usage_is_recorded_for_a_failed_job_too(tmp_path: Path) -> None:
    env = build(tmp_path, queue_clock=Clock(step=30.0))
    env.queue.attempt_limit = 1
    job = make_job(job_id="usage-failed")

    def fail(_job: Job) -> str:
        raise JobError(JobErrorKind.INTERNAL, "adapter failed")

    with pytest.raises(JobError):
        env.queue.run(job, fail)
    metrics = persisted(env.root, job.job_id).get("resource_metrics") or {}
    assert any("second" in key and float(value) > 0 for key, value in metrics.items()), metrics


def test_transient_errors_are_still_retried_with_a_sane_bounded_count(tmp_path: Path) -> None:
    env = build(tmp_path)
    attempts: list[int] = []

    def always_rate_limited(_job: Job) -> str:
        attempts.append(1)
        raise JobError(JobErrorKind.PROVIDER_RATE_LIMIT, "429")

    job = make_job(job_id="transient")
    with pytest.raises(JobError):
        env.queue.run(job, always_rate_limited)
    assert 2 <= len(attempts) <= 10, "transient errors retry, but not forever"
    assert persisted(env.root, job.job_id)["state"] == "failed"


# --- A1: real danger still refuses ----------------------------------------------------


def test_low_free_disk_still_refuses_admission(tmp_path: Path) -> None:
    env = build(tmp_path)
    env.host.disk_gb = 0.5
    called: list[int] = []
    with pytest.raises(JobError) as info:
        env.queue.run(make_job(job_id="no-disk"), lambda _j: called.append(1))
    assert info.value.kind is JobErrorKind.DISK_EXHAUSTED
    assert called == []
    assert persisted(env.root, "no-disk")["state"] == "failed"


def test_low_free_ram_still_refuses_admission(tmp_path: Path) -> None:
    env = build(tmp_path)
    env.host.ram_gb = 0.5
    called: list[int] = []
    with pytest.raises(JobError) as info:
        env.queue.run(make_job(job_id="no-ram", required_ram_gb=8.0), lambda _j: called.append(1))
    assert info.value.kind is JobErrorKind.OUT_OF_MEMORY
    assert called == []


def test_low_free_vram_still_refuses_admission(tmp_path: Path) -> None:
    # Admission is checked once the job owns the GPU lease (not at submission). Memory the
    # lease cannot reclaim, e.g. held by another application, must still refuse the job.
    env = build(tmp_path)
    env.nvml.used_mb = 11500
    env.worker.idle_mb = 11500
    with pytest.raises(JobError) as info:
        env.queue.run(make_job(job_id="no-vram", required_vram_gb=6.0), lambda _j: "never")
    assert info.value.kind is JobErrorKind.OUT_OF_MEMORY
    assert persisted(env.root, "no-vram")["state"] == "failed"


def test_lease_is_released_after_a_long_quiet_job(tmp_path: Path) -> None:
    from tests.jobs.test_queue import lease_is_free

    env = build(tmp_path, queue_clock=Clock(step=_HOUR))
    env.queue.run(make_job(job_id="lease"), lambda _j: "ok")
    assert lease_is_free(env)


# --- A1: cancel still stops a running job ---------------------------------------------


def test_cancel_still_stops_a_running_job(tmp_path: Path) -> None:
    from orchestrator.service.runner import AdapterResult
    from tests.service.conftest import Environment
    from tests.service.test_adapter_integration import _shot

    env = Environment(tmp_path / "project")
    _shot(env.store)
    entered = threading.Event()

    class CooperativeAdapter:
        def __init__(self) -> None:
            self.cancelled = lambda: False

        def set_cancel_check(self, check) -> None:
            self.cancelled = check

        def invoke(self, request, job, *, queue):
            entered.set()
            for _ in range(2000):
                if self.cancelled():
                    raise JobError(JobErrorKind.CANCELLED, "cancelled by the AI", job_id=job.job_id)
                threading.Event().wait(0.005)
            return AdapterResult(artifact_path="renders/s1/master.mkv", value={})

        def close(self) -> None:
            pass

    env.registry.adapter = CooperativeAdapter()
    job = env.runner.submit("p1", env.request())
    assert entered.wait(5)
    # No progress and a long (real) silence is not a reason to stop; only cancel is.
    threading.Event().wait(0.2)
    assert env.persisted_job(job.job_id).state == "running"
    env.runner.cancel("p1", job.job_id)
    env.runner.drain()
    assert env.persisted_job(job.job_id).state == "cancelled"
    env.runner.close()


# --- A2: project size warns, free disk refuses ----------------------------------------


@pytest.fixture
def huge_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "huge.bin").write_bytes(b"x")
    real_stat = pathlib.Path.stat

    def fake_stat(self: Path, *args: object, **kwargs: object):
        result = real_stat(self, *args, **kwargs)
        if self.name == "huge.bin":
            return SimpleNamespace(
                st_size=120 * 1024**3, st_mode=result.st_mode, st_mtime=result.st_mtime,
                st_ctime=result.st_ctime, st_atime=result.st_atime, st_mtime_ns=result.st_mtime_ns,
                st_ino=result.st_ino, st_dev=result.st_dev, st_nlink=result.st_nlink,
            )
        return result

    monkeypatch.setattr(pathlib.Path, "stat", fake_stat)


def test_a_large_project_is_not_refused_but_warns(tmp_path: Path, huge_file: None) -> None:
    env = build(tmp_path)
    job = make_job(job_id="big-project")
    env.queue.preflight(job)  # must not raise: there is no project-size ceiling any more
    assert job.warnings, "a very large project must produce a warning on the job"
    assert any("project" in warning.lower() or "storage" in warning.lower() for warning in job.warnings)


def test_a_job_in_a_large_project_runs_to_completion_and_keeps_the_warning(
    tmp_path: Path, huge_file: None,
) -> None:
    env = build(tmp_path)
    job = make_job(job_id="big-project-run")
    assert env.queue.run(job, lambda _j: "ok") == "ok"
    record = persisted(env.root, job.job_id)
    assert record["state"] == "completed"
    assert record["warnings"]


def test_no_project_size_ceiling_setting_exists() -> None:
    dumped = Settings().model_dump()
    assert "disk_ceiling_gb" not in str(dumped)
    assert "disk_ceiling" not in Settings().model_dump_json()


def test_small_project_with_plenty_of_disk_has_no_warning(tmp_path: Path) -> None:
    env = build(tmp_path)
    job = make_job(job_id="small")
    env.queue.preflight(job)
    assert not job.warnings


def test_a_nearly_full_disk_warns_without_refusing(tmp_path: Path) -> None:
    env = build(tmp_path)
    env.host.disk_gb = 10.5  # just above the default 10 GB refusal floor
    job = make_job(job_id="nearly-full")
    env.queue.preflight(job)
    assert job.warnings


def test_free_disk_below_the_minimum_still_refuses(tmp_path: Path) -> None:
    env = build(tmp_path)
    env.host.disk_gb = 9.0  # below the default 10 GB floor
    with pytest.raises(JobError) as info:
        env.queue.preflight(make_job(job_id="below-min"))
    assert info.value.kind is JobErrorKind.DISK_EXHAUSTED


def test_min_free_disk_gb_setting_is_honoured(tmp_path: Path) -> None:
    refused = build(tmp_path, resources={"min_free_disk_gb": 50.0})
    refused.host.disk_gb = 40.0
    with pytest.raises(JobError) as info:
        refused.queue.preflight(make_job(job_id="floor-50"))
    assert info.value.kind is JobErrorKind.DISK_EXHAUSTED

    (tmp_path / "second").mkdir()
    allowed = build(tmp_path / "second", resources={"min_free_disk_gb": 2.0})
    allowed.host.disk_gb = 40.0
    allowed.queue.preflight(make_job(job_id="floor-2"))
