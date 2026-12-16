"""Agy runner limits and owned dummy-process lifecycle tests."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Sequence

import psutil
import pytest

from orchestrator.adapters.agy.runner import AgyRunner, SubprocessBackend
from orchestrator.domain.entities import Project
from orchestrator.platform.containment import ProjectRoot
from orchestrator.platform.errors import JobErrorKind
from orchestrator.platform.settings import Settings
from orchestrator.store.json_store import ProjectStore


def test_agy_runner_refuses_intervals_longer_than_1800_seconds_before_backend_call(tmp_path: Path) -> None:
    project_path = tmp_path / "p1"
    project_path.mkdir()
    root = ProjectRoot(project_path)
    store = ProjectStore(root)
    store.save(Project(project_id="p1", title="Long interval guard", output_profile="dvr-2005"), expected_version=0)
    repo_path = tmp_path / "repository"
    repo_path.mkdir()
    executable = tmp_path / "fake-agy.exe"
    executable.write_text("test sentinel; never executed", encoding="utf-8")
    executable.chmod(0o755)

    class NeverRunBackend:
        def __init__(self) -> None:
            self.calls: list[Sequence[str]] = []

        def run(self, command: Sequence[str], **_kwargs: Any) -> SimpleNamespace:
            self.calls.append(command)
            raise AssertionError("agy backend must not run for an overlong interval")

    backend = NeverRunBackend()
    runner = AgyRunner(
        root,
        Settings(project_root=tmp_path, agy_review={
            "executable": str(executable), "model": "gemini-4-hydrogen-high",
            "timeout_sec": 1800, "upload_consent": True,
        }),
        backend=backend,
        repository_root=ProjectRoot(repo_path),
    )
    brief = "A long synthetic review interval."
    snapshot = {
        "backend": "agy", "requested_backend": "agy",
        "target": {"kind": "asset", "asset_id": "long", "sha256": "a" * 64, "demuxer": "wav"},
        "brief": brief, "brief_sha256": hashlib.sha256(brief.encode("utf-8")).hexdigest(),
        "brief_actor": "agent", "mode": "audio", "start_sec": 0.0,
        "duration_sec": 1800.1, "media_duration_seconds": 3600.0,
        "expected_events": None,
    }

    with pytest.raises(Exception) as caught:
        runner.run(
            snapshot, audio_review_id="too-long", source_path=tmp_path / "missing.wav",
        )

    assert getattr(caught.value, "kind", None) == JobErrorKind.INVALID_MANIFEST
    assert backend.calls == []


def _cleanup_dummy_pids(pids: list[int]) -> None:
    # Safety cleanup is limited to PIDs written by this test's own dummy process.
    for pid in pids:
        if psutil.pid_exists(pid):
            try:
                psutil.Process(pid).kill()
            except psutil.NoSuchProcess:
                pass


def _run_dummy_tree(tmp_path: Path, *, termination: str) -> tuple[object, list[int]]:
    child_code = "import time; time.sleep(60)"
    child_pid_file = tmp_path / f"dummy-child-{termination}.pid"
    parent_pid_file = tmp_path / f"dummy-parent-{termination}.pid"
    ready_file = tmp_path / f"dummy-ready-{termination}.txt"
    parent_code = (
        "import json, os, subprocess, sys, time\n"
        "from pathlib import Path\n"
        f"Path({str(parent_pid_file)!r}).write_text(str(os.getpid()), encoding='utf-8')\n"
        f"child = subprocess.Popen([sys.executable, '-c', {child_code!r}], "
        "stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n"
        f"Path({str(child_pid_file)!r}).write_text(str(child.pid), encoding='utf-8')\n"
        "print(json.dumps({'parent_pid': os.getpid(), 'child_pid': child.pid}), flush=True)\n"
        f"Path({str(ready_file)!r}).write_text('ready', encoding='utf-8')\n"
        "time.sleep(60)\n"
    )

    def cancel_after_spawn() -> bool:
        return ready_file.exists()

    cancel = cancel_after_spawn if termination == "cancel" else None
    timeout_sec = 5 if termination == "cancel" else 2
    try:
        outcome = SubprocessBackend().run(
            [sys.executable, "-c", parent_code],
            cwd=tmp_path,
            stdin_text="",
            timeout_sec=timeout_sec,
            cancel=cancel,
        )
        pids = json.loads(outcome.stdout)
        return outcome, [pids["parent_pid"], pids["child_pid"]]
    except BaseException:
        known_pids: list[int] = []
        for pid_file in (parent_pid_file, child_pid_file):
            if pid_file.is_file():
                try:
                    known_pids.append(int(pid_file.read_text(encoding="utf-8")))
                except ValueError:
                    pass
        _cleanup_dummy_pids(known_pids)
        raise


def _wait_until_dead(pids: list[int]) -> bool:
    deadline = time.monotonic() + 8.0
    while any(psutil.pid_exists(pid) for pid in pids) and time.monotonic() < deadline:
        time.sleep(0.05)
    return not any(psutil.pid_exists(pid) for pid in pids)


@pytest.mark.parametrize("termination", ["timeout", "cancel"])
def test_subprocess_backend_terminates_dummy_parent_and_child_tree(
    tmp_path: Path, termination: str,
) -> None:
    outcome, owned_pids = _run_dummy_tree(tmp_path, termination=termination)
    try:
        assert outcome.timed_out is (termination == "timeout")
        assert outcome.cancelled is (termination == "cancel")
        assert _wait_until_dead(owned_pids), (
            f"owned dummy process tree survived {termination}: {owned_pids}"
        )
    finally:
        _cleanup_dummy_pids(owned_pids)