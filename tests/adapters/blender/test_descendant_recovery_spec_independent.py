"""Blender supervisor retains ownership evidence beyond launcher and attempt exit."""

from __future__ import annotations

import subprocess
from types import SimpleNamespace

import psutil
import pytest

from orchestrator.adapters.blender.runner import _Supervisor


class _Launcher(subprocess.Popen[bytes]):
    """A Popen-shaped launcher with no underlying OS process."""

    def __init__(self, pid: int) -> None:
        self.pid = pid
        self.returncode = None

    def poll(self) -> int | None:
        return self.returncode

    def wait(self, timeout: float | None = None) -> int:
        if self.returncode is None:
            raise subprocess.TimeoutExpired("fake-blender", timeout)
        return self.returncode


@pytest.mark.parametrize("reuse_last_pid", [False, True])
def test_blender_confirms_stop_only_after_every_captured_descendant_exits(
    monkeypatch: pytest.MonkeyPatch, reuse_last_pid: bool,
) -> None:
    parent_pid, first_pid, last_pid = 8383, 8384, 8385
    live = {parent_pid: 100.0, first_pid: 101.0, last_pid: 102.0}

    class ProcessIdentity:
        """psutil's identity behavior, including a process whose PID gets reused."""

        def __init__(self, pid: int) -> None:
            self.pid = pid
            if pid not in live:
                raise psutil.NoSuchProcess(pid)
            self.created = live[pid]

        def create_time(self) -> float:
            return self.created

        def is_running(self) -> bool:
            return live.get(self.pid) == self.created

        def status(self) -> str:
            if not self.is_running():
                raise psutil.NoSuchProcess(self.pid)
            return psutil.STATUS_RUNNING

        def children(self, recursive: bool = False) -> list[ProcessIdentity]:
            if not self.is_running():
                raise psutil.NoSuchProcess(self.pid)
            if self.pid == parent_pid:
                assert recursive
                return [ProcessIdentity(pid) for pid in (first_pid, last_pid) if pid in live]
            return []

        def __eq__(self, other: object) -> bool:
            return isinstance(other, ProcessIdentity) and (
                self.pid, self.created
            ) == (other.pid, other.created)

        def __hash__(self) -> int:
            return hash((self.pid, self.created))

        def terminate(self) -> None:
            # Simulate an owned descendant whose stop cannot yet be confirmed.
            raise psutil.AccessDenied(self.pid)

        def kill(self) -> None:
            raise psutil.AccessDenied(self.pid)

    monkeypatch.setattr(psutil, "Process", ProcessIdentity)
    launcher = _Launcher(parent_pid)
    supervisor = _Supervisor(lambda *_args, **_kwargs: launcher)
    epoch = supervisor.activate()
    lease = SimpleNamespace(_owned=True, _record={"token": "blender-attempt"})
    supervisor.bind_lease(epoch, lambda: lease)
    attempt_errors: list[Exception] = []

    def attempt() -> None:
        try:
            process = supervisor.launch(["fake-blender"])
            supervisor.snapshot_descendants()
            # The launcher exits before its two descendants. A fresh tree scan
            # starting at the parent can no longer discover either descendant.
            launcher.returncode = 0
            del live[parent_pid]
            supervisor.clear_process(process)
        except Exception as exc:  # noqa: BLE001 - report errors from the attempt thread.
            attempt_errors.append(exc)

    thread = supervisor.begin(epoch, attempt, lease)
    thread.join(timeout=3)
    assert not thread.is_alive()
    assert not attempt_errors
    assert not supervisor.confirm_stopped(), "launcher exit discarded live descendant evidence"

    supervisor.deactivate(epoch)
    assert not supervisor.confirm_stopped(), "attempt cleanup discarded live descendant evidence"

    del live[first_pid]
    assert not supervisor.confirm_stopped(), "one surviving descendant must retain the worker"

    if reuse_last_pid:
        live[last_pid] = 200.0
    else:
        del live[last_pid]
    assert supervisor.confirm_stopped(), "all original descendant identities have now exited"
    if reuse_last_pid:
        assert live[last_pid] == 200.0, "a reused PID is a different, unowned process"
