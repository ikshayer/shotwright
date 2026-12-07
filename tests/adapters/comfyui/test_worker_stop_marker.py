"""The owned ComfyUI worker reports a stop once, so a later close cannot fail on it."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import psutil

from orchestrator.adapters.comfyui.runtime import OwnedComfyWorker


class _ExitedChild:
    pid = 4242

    def poll(self) -> int:
        return 0

    def terminate(self) -> None:  # pragma: no cover - an exited child is never signalled
        raise AssertionError("an exited child must not be terminated")


def test_stop_is_reported_once_and_a_later_close_survives_a_removed_runtime(tmp_path: Path) -> None:
    runtime = tmp_path / "runtime" / "trellis-1"
    runtime.mkdir(parents=True)
    states: list[tuple[str, int | None]] = []

    def record_state(state: str, pid: int | None) -> None:
        # Mirrors record_runtime_owner: a marker update needs its runtime directory.
        if not runtime.is_dir():
            raise FileNotFoundError(f"runtime {runtime} no longer exists")
        states.append((state, pid))

    worker = OwnedComfyWorker(
        lambda: ["python", "main.py"], transport=None,  # type: ignore[arg-type]
        popen=lambda *_a, **_k: None,  # type: ignore[arg-type, return-value]
        runtime_dir=runtime, server_log=runtime / "server.log",
        cwd=tmp_path / "ComfyUI", port=8199, runtime_process_state=record_state,
    )
    worker._child = _ExitedChild()  # type: ignore[assignment]

    assert worker.terminate() is True
    assert states == [("stopped", None)]
    assert worker.child_pid is None

    runtime.rmdir()  # a successful TRELLIS run removes its runtime after the stop
    worker.close()   # must not report the same stop again into the removed runtime
    assert states == [("stopped", None)]


def test_stop_waits_for_real_comfy_child_descendants_before_reporting_stopped(
    tmp_path: Path,
) -> None:
    parent_script = (
        "import subprocess, sys, time\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'])\n"
        "print(child.pid, flush=True)\n"
        "time.sleep(120)\n"
    )
    parent = subprocess.Popen(
        [sys.executable, "-c", parent_script],
        cwd=tmp_path,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    descendant_pid: int | None = None
    try:
        assert parent.stdout is not None
        line = parent.stdout.readline()
        assert line, "ComfyUI parent exited without reporting its child PID"
        descendant_pid = int(line.strip())
        states: list[tuple[str, int | None, bool, bool]] = []

        def is_running(pid: int) -> bool:
            try:
                process = psutil.Process(pid)
                return process.is_running() and process.status() != psutil.STATUS_ZOMBIE
            except psutil.NoSuchProcess:
                return False

        worker = OwnedComfyWorker(
            lambda: [sys.executable, "-c", "pass"],
            transport=None,  # type: ignore[arg-type]
            popen=lambda *_args, **_kwargs: None,  # type: ignore[arg-type, return-value]
            runtime_dir=tmp_path / "runtime",
            server_log=tmp_path / "runtime" / "server.log",
            cwd=tmp_path / "ComfyUI",
            port=8199,
            runtime_process_state=lambda state, pid: states.append(
                (state, pid, is_running(parent.pid), is_running(descendant_pid)),
            ),
        )
        worker._child = parent

        assert worker._stop_child() is True
        assert not is_running(parent.pid)
        assert not is_running(descendant_pid), "the ComfyUI descendant survived the stop"
        assert states == [("stopped", None, False, False)]
        assert worker.child_pid is None
    finally:
        if parent.poll() is None:
            parent.kill()
            parent.wait(timeout=5)
        if descendant_pid is not None:
            try:
                descendant = psutil.Process(descendant_pid)
                if descendant.is_running() and descendant.status() != psutil.STATUS_ZOMBIE:
                    descendant.kill()
                    descendant.wait(timeout=5)
            except psutil.NoSuchProcess:
                pass
        if parent.stdout is not None:
            parent.stdout.close()


def test_stop_retry_keeps_descendant_snapshot_after_parent_exits(
    monkeypatch, tmp_path: Path,
) -> None:
    grandchild_script = "import time; time.sleep(120)"
    child_script = (
        "import subprocess, sys, time\n"
        f"grandchild = subprocess.Popen([sys.executable, '-c', {grandchild_script!r}])\n"
        "print(grandchild.pid, flush=True)\n"
        "time.sleep(120)\n"
    )
    parent_script = (
        "import subprocess, sys, time\n"
        f"child = subprocess.Popen([sys.executable, '-c', {child_script!r}], "
        "stdout=subprocess.PIPE, text=True)\n"
        "assert child.stdout is not None\n"
        "print(child.stdout.readline().strip(), flush=True)\n"
        "time.sleep(120)\n"
    )
    parent = subprocess.Popen(
        [sys.executable, "-c", parent_script],
        cwd=tmp_path,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    grandchild_pid: int | None = None
    original_terminate = psutil.Process.terminate
    failed_terminate = False
    try:
        assert parent.stdout is not None
        line = parent.stdout.readline()
        assert line, "ComfyUI parent exited without reporting its grandchild PID"
        grandchild_pid = int(line.strip())

        def terminate_grandchild_once(process: psutil.Process) -> None:
            nonlocal failed_terminate
            if process.pid == grandchild_pid and not failed_terminate:
                failed_terminate = True
                raise psutil.AccessDenied(process.pid)
            original_terminate(process)

        monkeypatch.setattr(psutil.Process, "terminate", terminate_grandchild_once)
        worker = OwnedComfyWorker(
            lambda: [sys.executable, "-c", "pass"],
            transport=None,  # type: ignore[arg-type]
            popen=lambda *_args, **_kwargs: None,  # type: ignore[arg-type, return-value]
            runtime_dir=tmp_path / "runtime",
            server_log=tmp_path / "runtime" / "server.log",
            cwd=tmp_path / "ComfyUI",
            port=8199,
        )
        worker._child = parent

        assert worker._stop_child() is False
        assert parent.poll() is not None, "the parent should exit on the first stop attempt"
        assert psutil.pid_exists(grandchild_pid), "the grandchild should survive the first attempt"

        assert worker._stop_child() is True
        assert not psutil.pid_exists(grandchild_pid), (
            "a retry must not report stopped while a previously captured descendant survives"
        )
    finally:
        if parent.poll() is None:
            parent.kill()
            parent.wait(timeout=5)
        if grandchild_pid is not None:
            try:
                descendant = psutil.Process(grandchild_pid)
                if descendant.is_running() and descendant.status() != psutil.STATUS_ZOMBIE:
                    descendant.kill()
                    descendant.wait(timeout=5)
            except psutil.NoSuchProcess:
                pass
        if parent.stdout is not None:
            parent.stdout.close()
