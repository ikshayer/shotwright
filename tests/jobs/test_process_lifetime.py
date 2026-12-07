"""Process lifetime guard tests use sleeping Python children only; no runtime or GPU."""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import time
from pathlib import Path

import psutil
import pytest

from orchestrator.jobs import process_lifetime

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_assign_failure_warns_and_does_not_fail_startup(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    class FailedAssignmentApi:
        closed: list[object] = []

        def create_job(self) -> object:
            return 42

        def set_kill_on_close(self, job: object) -> bool:
            return True

        def assign_current_process(self, job: object) -> bool:
            return 0

        def close_handle(self, handle: object) -> None:
            self.closed.append(handle)

    api = FailedAssignmentApi()
    monkeypatch.setattr(process_lifetime, "_IS_WINDOWS", True)
    monkeypatch.setattr(process_lifetime, "_WindowsJobApi", lambda: api)
    monkeypatch.setattr(process_lifetime, "_JOB_HANDLE", None)
    monkeypatch.setattr(process_lifetime, "_SETUP_ATTEMPTED", False)

    with caplog.at_level(logging.WARNING, logger="orchestrator.jobs.process_lifetime"):
        assert process_lifetime.ensure_process_job_object() is False

    assert api.closed == [42]
    assert caplog.text.count("could not assign the orchestrator") == 1
    assert "AssignProcessToJobObject" in caplog.text


@pytest.mark.skipif(os.name != "nt", reason="Windows Job Objects are platform-specific")
@pytest.mark.parametrize("install_through_import", [False, True])
def test_killing_parent_terminates_sleeping_child(
    tmp_path: Path,
    install_through_import: bool,
) -> None:
    parent_script = tmp_path / "parent.py"
    setup = (
        "import orchestrator\n"
        "from orchestrator.jobs.process_lifetime import process_in_kill_on_close_job\n"
        "if not process_in_kill_on_close_job():\n"
        "    raise SystemExit('package import did not install process Job Object')\n"
        if install_through_import else
        "from orchestrator.jobs.process_lifetime import ensure_process_job_object\n"
        "if not ensure_process_job_object():\n"
        "    raise SystemExit('could not install process Job Object')\n"
    )
    parent_script.write_text(
        "import subprocess, sys, time\n"
        + setup
        + "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'])\n"
        "print(child.pid, flush=True)\n"
        "time.sleep(120)\n",
        encoding="utf-8",
    )
    parent = subprocess.Popen(
        [sys.executable, str(parent_script)],
        cwd=REPO_ROOT,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    child_pid: int | None = None
    try:
        assert parent.stdout is not None
        line = parent.stdout.readline()
        assert line, "parent exited without reporting the child PID"
        child_pid = int(line.strip())
        assert psutil.pid_exists(child_pid)

        parent.kill()
        parent.wait(timeout=5)

        deadline = time.monotonic() + 5
        while psutil.pid_exists(child_pid) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert not psutil.pid_exists(child_pid), "child survived its parent's Job Object handle"
    finally:
        if parent.poll() is None:
            parent.kill()
            parent.wait(timeout=5)
        if child_pid is not None and psutil.pid_exists(child_pid):
            try:
                psutil.Process(child_pid).kill()
            except psutil.NoSuchProcess:
                pass
        if parent.stdout is not None:
            parent.stdout.close()


@pytest.mark.skipif(os.name != "nt", reason="Windows Job Objects are platform-specific")
def test_child_process_job_terminates_two_process_tree(tmp_path: Path) -> None:
    """ChildProcessJob.terminate() kills both a launcher and its spawned child."""
    inner_ready = tmp_path / "inner.pid"
    launcher_script = tmp_path / "launcher.py"
    launcher_script.write_text(
        "import os, subprocess, sys, time\n"
        f"marker = {str(inner_ready)!r}\n"
        "child = subprocess.Popen([sys.executable, '-c', "
        "f'import os, pathlib, time; pathlib.Path({marker!r}).write_text(str(os.getpid())); time.sleep(120)'])\n"
        "child.wait()\n",
        encoding="utf-8",
    )
    job = process_lifetime.create_child_kill_on_close_job()
    assert job is not None
    proc = subprocess.Popen(
        [sys.executable, str(launcher_script)],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    inner_pid: int | None = None
    try:
        assert job.assign(int(proc._handle))
        deadline = time.monotonic() + 10.0
        while not (inner_ready.is_file() and inner_ready.read_text(encoding="utf-8").strip()) and time.monotonic() < deadline:
            time.sleep(0.02)
        assert inner_ready.is_file()
        inner_pid = int(inner_ready.read_text(encoding="utf-8").strip())
        assert psutil.pid_exists(proc.pid)
        assert psutil.pid_exists(inner_pid)

        job.terminate(1)
        proc.wait(timeout=5)
        wait_deadline = time.monotonic() + 5.0
        while psutil.pid_exists(inner_pid) and time.monotonic() < wait_deadline:
            time.sleep(0.02)
        assert not psutil.pid_exists(proc.pid)
        assert not psutil.pid_exists(inner_pid)
    finally:
        job.close()
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
        if inner_pid is not None and psutil.pid_exists(inner_pid):
            try:
                psutil.Process(inner_pid).kill()
            except psutil.NoSuchProcess:
                pass
