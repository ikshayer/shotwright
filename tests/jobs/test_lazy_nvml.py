"""NVML is opened on first GPU query, so CPU-only stages run on machines without an NVIDIA driver."""

from __future__ import annotations

import pytest

from orchestrator.jobs.lease import LazyNvmlProbe, MemoryReading, ProcessUsage
from orchestrator.platform.errors import JobError, JobErrorKind


class _Probe:
    def device_memory(self) -> MemoryReading:
        return MemoryReading(used_mb=100.0, total_mb=1000.0, free_mb=900.0)

    def process_usage(self) -> list[ProcessUsage]:
        return [ProcessUsage(7, "worker", 50.0)]


class NVMLError_LibraryNotFound(Exception):  # noqa: N801 - mirrors pynvml's class name.
    pass


def test_building_the_probe_does_not_open_nvml() -> None:
    opened: list[int] = []
    LazyNvmlProbe(lambda: opened.append(1) or _Probe())
    assert opened == []


def test_queries_open_nvml_once_and_delegate() -> None:
    opened: list[int] = []
    probe = LazyNvmlProbe(lambda: opened.append(1) or _Probe())
    assert probe.device_memory().free_mb == 900.0
    assert probe.process_usage() == [ProcessUsage(7, "worker", 50.0)]
    assert opened == [1]


def test_missing_nvml_is_a_typed_job_error_and_is_retried_on_the_next_query() -> None:
    attempts: list[int] = []

    def factory() -> _Probe:
        attempts.append(1)
        if len(attempts) == 1:
            raise NVMLError_LibraryNotFound("NVML Shared Library Not Found")
        return _Probe()

    probe = LazyNvmlProbe(factory)
    with pytest.raises(JobError) as caught:
        probe.device_memory()
    assert caught.value.kind is JobErrorKind.WORKER_UNREACHABLE
    assert "NVML" in str(caught.value)
    assert probe.device_memory().used_mb == 100.0
    assert attempts == [1, 1]
