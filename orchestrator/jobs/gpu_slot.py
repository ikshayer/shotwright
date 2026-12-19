"""Stable cross-process mutex for heavyweight GPU execution."""

from __future__ import annotations

import math
import os
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Self

from orchestrator.platform.containment import ProjectRoot
from orchestrator.platform.errors import JobError, JobErrorKind


_RETAINED_SLOTS_LOCK = threading.Lock()
_RETAINED_SLOTS: dict[tuple[str, str], dict[str, Any]] = {}
_RELEASED_SLOTS: OrderedDict[tuple[str, str], dict[str, Any]] = OrderedDict()
_MAX_RELEASED_HISTORY = 1024


def _slot_root_key(project_root: Path) -> str:
    root = os.path.realpath(project_root)
    if root[:8].casefold() == "\\\\?\\unc\\":
        root = "\\\\" + root[8:]
    elif root.startswith("\\\\?\\"):
        root = root[4:]
    return os.path.normcase(root)


def _slot_job_key(project_root: Path, job_id: str) -> tuple[str, str]:
    return (_slot_root_key(project_root), job_id)


def record_retained_gpu_slot(
    project_root: Path,
    job_id: str,
    *,
    lease_holder_pid: int | None,
    reason: str,
) -> None:
    """Record that a job is still retaining the GPU execution slot while its worker exits."""
    key = _slot_job_key(project_root, job_id)
    now = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    entry = {
        "job_id": job_id,
        "lease_holder_pid": lease_holder_pid,
        "reason": reason,
        "retained_at": now,
    }
    with _RETAINED_SLOTS_LOCK:
        _RELEASED_SLOTS.pop(key, None)
        _RETAINED_SLOTS[key] = entry


def mark_retained_gpu_slot_released(project_root: Path, job_id: str) -> None:
    """Mark a previously retained GPU execution slot as released once worker exit is confirmed."""
    key = _slot_job_key(project_root, job_id)
    now = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    with _RETAINED_SLOTS_LOCK:
        entry = _RETAINED_SLOTS.pop(key, None)
        released = dict(entry) if entry is not None else {"job_id": job_id}
        released["released_at"] = now
        _RELEASED_SLOTS[key] = released
        _RELEASED_SLOTS.move_to_end(key)
        while len(_RELEASED_SLOTS) > _MAX_RELEASED_HISTORY:
            _RELEASED_SLOTS.popitem(last=False)


def retained_gpu_slot_status(project_root: Path, job_id: str) -> str | None:
    """Return 'retained', 'released', or None for a job in this process."""
    key = _slot_job_key(project_root, job_id)
    with _RETAINED_SLOTS_LOCK:
        if key in _RETAINED_SLOTS:
            return "retained"
        if key in _RELEASED_SLOTS:
            return "released"
        return None


def list_retained_gpu_slots(
    project_root: Path | None,
    *,
    additional_roots: Iterable[Path] = (),
) -> list[dict[str, Any]]:
    """Return sanitized retained-slot summaries within a project's root namespace."""
    container = Path(_slot_root_key(project_root)) if project_root is not None else None
    exact_roots = {_slot_root_key(root) for root in additional_roots}
    with _RETAINED_SLOTS_LOCK:
        return [
            dict(entry)
            for (root, _job_id), entry in _RETAINED_SLOTS.items()
            if root in exact_roots or (container is not None and Path(root).is_relative_to(container))
        ]


class GpuSlotBusy(TimeoutError):
    """The shared heavyweight GPU slot was not available before the deadline."""


class GpuExecutionSlot:
    """An OS-backed lock on a stable, project-contained file inode."""

    def __init__(self, root: ProjectRoot, relative: str = "_work/gpu_execution.lock") -> None:
        self.root = root
        self.relative = relative
        root.make_dir(str(Path(relative).parent).replace("\\", "/"))
        path = root.resolve(relative)
        if not path.exists():
            try:
                root.write_with(relative, lambda target: target.open("xb").write(b"0"))
            except (FileExistsError, PermissionError):
                if not root.resolve(relative).exists():
                    raise
        self._path = root.resolve(relative)
        self._handle = None
        # Handoffs serialize with retained-worker cleanup. Keep status queries
        # and bounded waits on the short-lived state lock during that cleanup.
        self._handoff_lock = threading.RLock()
        self._state_lock = threading.Lock()
        self._retained_info: dict[str, Any] | None = None

    @contextmanager
    def locked_owner(self) -> Iterator[object | None]:
        """Pin the current acquisition's identity until the caller finishes its work."""
        with self._handoff_lock:
            yield self._handle

    def is_held(self) -> bool:
        """Whether this slot instance currently holds the OS execution lock."""
        with self._state_lock:
            return self._handle is not None

    def mark_retained(
        self,
        *,
        job_id: str,
        lease_holder_pid: int | None,
        reason: str,
    ) -> None:
        """Mark this held slot as retained pending late worker termination."""
        with self._state_lock:
            if self._handle is None:
                return
            self._retained_info = {
                "job_id": job_id,
                "lease_holder_pid": lease_holder_pid,
                "reason": reason,
            }

    def retained_info(self) -> dict[str, Any] | None:
        """Return retention metadata while this slot is held in retained recovery."""
        with self._state_lock:
            if self._handle is None or self._retained_info is None:
                return None
            return dict(self._retained_info)

    def acquire(
        self,
        timeout_seconds: float | None = 0,
        *,
        cancel_check: Callable[[], bool] | None = None,
    ) -> None:
        deadline: float | None = None
        if timeout_seconds is not None:
            if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float)):
                raise TypeError("GPU slot timeout must be a finite nonnegative number")
            timeout = float(timeout_seconds)
            if not math.isfinite(timeout) or timeout < 0:
                raise ValueError("GPU slot timeout must be a finite nonnegative number")
            deadline = time.monotonic() + timeout
        while True:
            if cancel_check is not None and cancel_check():
                raise JobError(
                    JobErrorKind.CANCELLED,
                    "job cancelled while waiting for the shared GPU execution slot",
                )
            with self._state_lock:
                if self._handle is None:
                    break
                if self._retained_info is None:
                    raise RuntimeError("this GpuExecutionSlot instance already holds the GPU slot")
                retained_job = self._retained_info.get("job_id")
            if deadline is not None and time.monotonic() >= deadline:
                raise GpuSlotBusy(
                    f"shared GPU execution slot is retained while worker for job {retained_job} exits"
                    if retained_job else "shared GPU execution slot is busy"
                )
            wait_step = 0.01 if deadline is None else min(0.01, max(0.0, deadline - time.monotonic()))
            time.sleep(wait_step)
        while True:
            if cancel_check is not None and cancel_check():
                raise JobError(
                    JobErrorKind.CANCELLED,
                    "job cancelled while waiting for the shared GPU execution slot",
                )
            handle = self._path.open("r+b")
            try:
                if os.name == "nt":
                    import msvcrt

                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                handle.close()
                if deadline is not None and time.monotonic() >= deadline:
                    raise GpuSlotBusy("shared GPU execution slot is busy") from exc
                wait_step = 0.01 if deadline is None else min(0.01, max(0.0, deadline - time.monotonic()))
                time.sleep(wait_step)
                continue
            try:
                cancelled = cancel_check is not None and cancel_check()
            except BaseException:
                try:
                    if os.name == "nt":
                        import msvcrt

                        handle.seek(0)
                        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                    else:
                        import fcntl

                        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
                finally:
                    handle.close()
                raise
            if cancelled:
                try:
                    if os.name == "nt":
                        import msvcrt

                        handle.seek(0)
                        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                    else:
                        import fcntl

                        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
                finally:
                    handle.close()
                raise JobError(
                    JobErrorKind.CANCELLED,
                    "job cancelled while waiting for the shared GPU execution slot",
                )
            with self._handoff_lock, self._state_lock:
                if self._handle is not None:
                    # Defensive against concurrent acquire calls on one instance.
                    if os.name == "nt":
                        import msvcrt

                        handle.seek(0)
                        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                    else:
                        import fcntl

                        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
                    handle.close()
                    raise RuntimeError("this GpuExecutionSlot instance already holds the GPU slot")
                self._handle = handle
                self._retained_info = None
            return

    def release(self) -> None:
        with self._handoff_lock, self._state_lock:
            handle = self._handle
            if handle is None:
                self._retained_info = None
                return
            self._handle = None
            self._retained_info = None
        try:
            if os.name == "nt":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        finally:
            handle.close()

    def __enter__(self) -> Self:
        self.acquire(0)
        return self

    def __exit__(self, *_: object) -> None:
        self.release()
