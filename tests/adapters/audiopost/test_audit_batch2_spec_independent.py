"""Audit batch 2 finding M1: supervised FFmpeg passes in the audio-post adapter."""

from __future__ import annotations

import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from orchestrator.adapters.audiopost import runner as audiopost_runner
from orchestrator.adapters.audiopost.runner import AudioPostAdapter
from orchestrator.platform.containment import ProjectRoot
from orchestrator.platform.errors import JobError, JobErrorKind
from orchestrator.platform.settings import Settings


class HangingProcess:
    """An FFmpeg stand-in that never finishes until it is told to die."""

    pid = 4_000_000

    def __init__(self) -> None:
        self.stopped = False
        self.calls: list[str] = []

    def communicate(self, input=None, timeout=None):  # noqa: A002
        if self.stopped:
            return b"", b""
        raise subprocess.TimeoutExpired("ffmpeg", timeout or 0)

    @property
    def returncode(self):
        return -9 if self.stopped else None

    def poll(self):
        return 0 if self.stopped else None

    def wait(self, timeout=None):
        return 0 if self.stopped else None

    def terminate(self) -> None:
        self.calls.append("terminate")
        self.stopped = True

    def kill(self) -> None:
        self.calls.append("kill")
        self.stopped = True


def _adapter(tmp_path: Path, proc: HangingProcess) -> tuple[AudioPostAdapter, object]:
    root = ProjectRoot(tmp_path)
    settings = Settings(project_root=tmp_path)
    adapter = AudioPostAdapter(root, settings, popen=lambda *a, **k: proc)
    run = audiopost_runner._Run(SimpleNamespace(shot_id="shot-1", run_id="run-1"), SimpleNamespace(job_id="j"))
    return adapter, run


def test_m1_cancel_stops_a_running_ffmpeg_pass(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(audiopost_runner, "_POLL_SECONDS", 0.02)
    proc = HangingProcess()
    adapter, run = _adapter(tmp_path, proc)
    polls = {"n": 0}

    def cancel() -> bool:
        polls["n"] += 1
        return polls["n"] > 3

    with pytest.raises(JobError) as info:
        adapter._run(run, ["ffmpeg", "-version"], cancel=cancel)
    assert info.value.kind is JobErrorKind.CANCELLED
    assert proc.stopped, "the FFmpeg process must be killed on cancel"


def test_m1_a_hung_ffmpeg_pass_runs_until_cancelled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(audiopost_runner, "_POLL_SECONDS", 0.02)
    proc = HangingProcess()
    adapter, run = _adapter(tmp_path, proc)
    import threading

    cancel_flag = [False]

    def stop_later() -> None:
        threading.Event().wait(0.15)
        assert not proc.stopped, "FFmpeg pass must not be killed by a fixed deadline; jobs run until done or cancelled"
        cancel_flag[0] = True

    timer = threading.Thread(target=stop_later, daemon=True)
    timer.start()
    with pytest.raises(JobError) as info:
        adapter._run(run, ["ffmpeg", "-version"], cancel=lambda: cancel_flag[0])
    timer.join(5)
    assert info.value.kind is JobErrorKind.CANCELLED
    assert proc.stopped, "the FFmpeg process must be killed when cancelled"


def test_m1_close_kills_in_flight_ffmpeg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import threading

    monkeypatch.setattr(audiopost_runner, "_POLL_SECONDS", 0.02)
    proc = HangingProcess()
    adapter, run = _adapter(tmp_path, proc)
    outcome: list[BaseException] = []

    def work() -> None:
        try:
            adapter._run(run, ["ffmpeg", "-version"])
        except BaseException as exc:  # noqa: BLE001 - recorded for the assertion
            outcome.append(exc)

    thread = threading.Thread(target=work)
    thread.start()
    # Give the pass time to start, then shut the adapter down.
    for _ in range(100):
        if proc.calls == [] and not proc.stopped:
            threading.Event().wait(0.02)
            break
    adapter.close()
    thread.join(5)
    assert not thread.is_alive()
    assert proc.stopped
    assert outcome and isinstance(outcome[0], JobError)
