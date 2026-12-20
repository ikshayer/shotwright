"""S5 patch 3 item 3: a running TRELLIS mesh job reports its phase, time in phase and a
progress value that keeps moving, so a hang is distinguishable from slow work.

Written from the patch spec only. ComfyUI's history is faked; time is a fake clock that
each ``sleep`` advances, so a 13-minute run takes no real time.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from orchestrator.adapters.comfyui import trellis_runner
from orchestrator.domain.entities import Job

_POLL_SECONDS = 30.0  # fake time advanced per history poll
_DONE_AFTER_POLLS = 26  # 13 minutes of fake time


class _FakeClock:
    def __init__(self) -> None:
        self.now = 10_000.0

    def monotonic(self) -> float:
        return self.now

    def time(self) -> float:
        return 1_800_000_000.0 + self.now

    def sleep(self, seconds: float) -> None:
        self.now += _POLL_SECONDS  # every poll interval stands for 30 s of waiting


class _FakeTransport:
    def __init__(self, job: Job, finish_after: int) -> None:
        self.job, self.finish_after = job, finish_after
        self.polls = 0
        self.samples: list[tuple[float, str | None, dict]] = []

    def request(self, method, path, body=None, timeout=None):
        self.polls += 1
        self.samples.append((self.job.progress, self.job.current_phase, dict(self.job.resource_metrics)))
        prompt_id = path.rsplit("/", 1)[-1]
        if self.polls > self.finish_after:
            return {prompt_id: {"status": {"completed": True, "status_str": "success"}}}
        return {}


def _run_wait(monkeypatch: pytest.MonkeyPatch, finish_after: int = _DONE_AFTER_POLLS):
    adapter = object.__new__(trellis_runner.TrellisAdapter)
    adapter._cancel = None
    adapter._queue = None
    adapter._token = None
    adapter._active_prompt = None
    adapter._control = SimpleNamespace(child_pid=1234)
    clock = _FakeClock()
    monkeypatch.setattr(trellis_runner, "time", SimpleNamespace(
        monotonic=clock.monotonic, time=clock.time, sleep=clock.sleep,
    ))
    job = Job(job_id="mesh1", type="prop_mesh", state="running", progress=0.1)
    adapter.transport = _FakeTransport(job, finish_after)
    adapter._wait_history("prompt-1", job)
    return job, adapter.transport


def test_a_running_mesh_job_reports_a_phase_and_time_in_phase(monkeypatch) -> None:
    job, transport = _run_wait(monkeypatch)
    progress, phase, metrics = transport.samples[3]  # a few polls in
    assert phase and phase != "queued"
    assert "phase_started_epoch" in metrics or "time_in_phase_sec" in metrics
    assert isinstance(metrics.get("typical_phase_sec"), (int, float)) and metrics["typical_phase_sec"] > 0


def test_progress_never_sits_at_one_value_for_the_run(monkeypatch) -> None:
    job, transport = _run_wait(monkeypatch)
    values = [sample[0] for sample in transport.samples]
    assert len(set(round(value, 6) for value in values)) >= 10, values
    assert values == sorted(values), "progress must never move backwards"
    assert max(values) < 1.0, "progress must not claim completion before the mesh is done"


def test_progress_is_still_moving_after_the_old_85_percent_plateau(monkeypatch) -> None:
    """The old counter reached its cap within about a minute and then never changed."""
    job, transport = _run_wait(monkeypatch)
    # Poll index 12 is six minutes into the phase, index 24 is twelve minutes in.
    six_minutes = transport.samples[12][0]
    twelve_minutes = transport.samples[24][0]
    assert twelve_minutes > six_minutes
    last_minutes = [sample[0] for sample in transport.samples[-6:]]
    assert len(set(round(v, 6) for v in last_minutes)) > 1


def test_progress_at_start_is_low_and_reflects_elapsed_phase_time(monkeypatch) -> None:
    job, transport = _run_wait(monkeypatch)
    assert transport.samples[1][0] < 0.5
    assert transport.samples[1][0] < transport.samples[12][0]
