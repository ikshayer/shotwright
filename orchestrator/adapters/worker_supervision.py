"""Shared supervision for one-shot adapter worker processes."""

from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import psutil

from orchestrator.jobs.process_lifetime import is_popen_process, process_tree_exited
from orchestrator.platform.containment import ProjectRoot
from orchestrator.platform.errors import JobError, JobErrorKind

TERMINATE_GRACE_SECONDS = 5.0
ATTEMPT_DRAIN_SECONDS = 10.0


@dataclass
class WorkerAttempt:
    """One invocation's process and the thread supervising it."""

    process: Any = None
    known_descendants: list[psutil.Process] = field(default_factory=list)
    stopped: bool = False
    stops_seen: int = 0
    thread: threading.Thread = field(default_factory=threading.current_thread)
    finished: threading.Event = field(default_factory=threading.Event)


def kill_process_tree(
    process: Any | None,
    *,
    grace_seconds: float = TERMINATE_GRACE_SECONDS,
    known_descendants: list[psutil.Process] | None = None,
) -> bool:
    """Terminate and confirm a process tree, retaining captured descendants across retries."""
    descendants = known_descendants if known_descendants is not None else []
    if process is not None and is_popen_process(process) and process.poll() is None:
        # Only a real child is swept: an injected test double's pid names nothing of ours.
        try:
            discovered = psutil.Process(process.pid).children(recursive=True)
            descendants.extend(child for child in discovered if child not in descendants)
        except psutil.NoSuchProcess:
            pass
        except psutil.AccessDenied:
            return False

    process_stopped = process is None or process.poll() is not None
    if process is not None and not process_stopped:
        try:
            process.terminate()
        except (OSError, psutil.NoSuchProcess, psutil.AccessDenied):
            process_stopped = process.poll() is not None
        if not process_stopped:
            try:
                process.wait(timeout=grace_seconds)
                process_stopped = process.poll() is not None
            except subprocess.TimeoutExpired:
                try:
                    process.kill()
                except (OSError, psutil.NoSuchProcess, psutil.AccessDenied):
                    process_stopped = process.poll() is not None
                if not process_stopped:
                    try:
                        process.wait(timeout=grace_seconds)
                        process_stopped = process.poll() is not None
                    except subprocess.TimeoutExpired:
                        process_stopped = False

    for child in descendants:
        try:
            if child.is_running():
                child.terminate()
        except psutil.NoSuchProcess:
            continue
        except psutil.AccessDenied:
            return False
    try:
        _gone, alive = psutil.wait_procs(descendants, timeout=grace_seconds)
    except psutil.Error:
        return False
    for child in alive:
        try:
            child.kill()
        except psutil.NoSuchProcess:
            continue
        except psutil.AccessDenied:
            return False
    try:
        _gone, alive = psutil.wait_procs(alive, timeout=grace_seconds)
    except psutil.Error:
        return False
    descendants_stopped = True
    for child in descendants:
        try:
            if child.is_running() and child.status() != psutil.STATUS_ZOMBIE:
                descendants_stopped = False
                break
        except psutil.NoSuchProcess:
            continue
        except psutil.Error:
            descendants_stopped = False
            break
    return process_stopped and not alive and descendants_stopped


class PerJobWorkerControl:
    """Lease-facing control for a process launched separately for each job."""

    def __init__(self, worker_name: str = "worker") -> None:
        self.worker_name = worker_name
        self._lock = threading.RLock()
        self._attempt: WorkerAttempt | None = None
        self._unsafe = False
        self._closed = False
        # A stop while a job is still preparing must fence its later launch.
        self._stops = 0

    def pid(self) -> int | None:
        return os.getpid()

    def stop_count(self) -> int:
        with self._lock:
            return self._stops

    def begin(self, stops_seen: int | None = None) -> WorkerAttempt:
        with self._lock:
            if self._closed:
                raise JobError(JobErrorKind.CANCELLED,
                               f"{self.worker_name} worker control is closed")
            if stops_seen is not None and stops_seen != self._stops:
                raise JobError(JobErrorKind.CANCELLED,
                               f"{self.worker_name} worker was stopped before this job began")
            previous = self._attempt
            if previous is not None and previous.process is not None and previous.process.poll() is None:
                raise JobError(JobErrorKind.WORKER_UNREACHABLE,
                               f"a previous {self.worker_name} process is still running; GPU is not free")
            self._unsafe = False
            self._attempt = WorkerAttempt()
            self._attempt.stops_seen = self._stops
            return self._attempt

    def launch(self, attempt: WorkerAttempt, spawn: Callable[[], Any],
               lease_owned: Callable[[], bool],
               cancelled: Callable[[], bool] | None = None) -> Any:
        """Start only while the attempt, job and persisted GPU lease remain active."""
        with self._lock:
            if (attempt.stopped or self._attempt is not attempt
                    or attempt.stops_seen != self._stops):
                raise JobError(JobErrorKind.CANCELLED,
                               f"{self.worker_name} attempt stopped before launch")
            if cancelled is not None and cancelled():
                raise JobError(JobErrorKind.CANCELLED,
                               f"{self.worker_name} job cancelled before launch")
            if not lease_owned():
                raise JobError(JobErrorKind.CANCELLED,
                               f"GPU lease was lost before {self.worker_name} launch")
            attempt.process = spawn()
            return attempt.process

    def finish(self, attempt: WorkerAttempt) -> None:
        attempt.finished.set()

    def terminate(self) -> bool:
        with self._lock:
            self._stops += 1
            attempt = self._attempt
            if attempt is None:
                return not self._unsafe
            attempt.stopped = True
            process = attempt.process
        stopped = True if process is None else kill_process_tree(
            process, known_descendants=attempt.known_descendants,
        )
        if (stopped and attempt.thread is not threading.current_thread()
                and not attempt.finished.wait(ATTEMPT_DRAIN_SECONDS)):
            # The process is gone, but bookkeeping has not finished. The GPU is free.
            pass
        with self._lock:
            self._unsafe = not stopped
        return stopped

    def snapshot_descendants(self) -> None:
        """Record any live recursive descendants while the child is still running."""
        with self._lock:
            if self._attempt is not None:
                process_tree_exited(self._attempt.process, self._attempt.known_descendants)

    def confirm_stopped(self) -> bool:
        """Confirm without killing that the active attempt and its process tree exited."""
        with self._lock:
            attempt = self._attempt
            if attempt is None:
                return not self._unsafe
            if not attempt.finished.is_set() or (
                attempt.thread is not threading.current_thread() and attempt.thread.is_alive()
            ):
                return False
            if not process_tree_exited(attempt.process, attempt.known_descendants):
                return False
            self._unsafe = False
            attempt.known_descendants.clear()
            return True

    def unload(self) -> None:
        if not self.terminate():
            raise JobError(JobErrorKind.WORKER_UNREACHABLE,
                           f"{self.worker_name} process did not stop; GPU lease retained")

    def respawn(self) -> int:
        with self._lock:
            if self._unsafe:
                raise RuntimeError(f"cannot re-arm {self.worker_name} after unresolved process cleanup")
        return os.getpid()

    def close(self) -> None:
        with self._lock:
            self._closed = True
        if not self.terminate():
            raise JobError(JobErrorKind.WORKER_UNREACHABLE,
                           f"{self.worker_name} worker cleanup is unresolved")


def write_json_request(root: ProjectRoot, relative: str, payload: dict[str, Any]) -> None:
    """Write a worker request through the project's containment authority."""
    root.write_bytes(relative, json.dumps(payload, ensure_ascii=False).encode("utf-8"))


def read_json_result(root: ProjectRoot, relative: str) -> dict[str, Any] | None:
    """Read a worker's atomically replaced JSON result, tolerating an in-progress write."""
    path = root.resolve(relative)
    if not path.is_file():
        return None
    try:
        document = json.loads(root.read_text(relative, encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    return document if isinstance(document, dict) else None


def wait_for_worker(
    process: Any,
    attempt: WorkerAttempt,
    *,
    cancel: Callable[[], bool] | None,
    cancellation_message: str,
    deadline: Callable[[], tuple[float, str]],
    on_poll: Callable[[float], None] | None = None,
    poll_seconds: float = 0.2,
    job: Any = None,
    clock: Callable[[], float] = time.monotonic,
) -> int | None:
    """Wait for a worker with a caller-defined deadline and optional progress polling.

    ``deadline`` returns an absolute value from ``clock`` and the terminal message. It can
    be a single fixed deadline (including model load) or switch phases when ``on_poll``
    observes a model-loaded marker.
    """
    while True:
        try:
            process.communicate(timeout=poll_seconds)
            break
        except subprocess.TimeoutExpired:
            pass

        now = clock()
        if attempt.stopped or (cancel is not None and cancel()):
            kill_process_tree(process, known_descendants=attempt.known_descendants)
            raise _job_error(JobErrorKind.CANCELLED, cancellation_message, job)
        if on_poll is not None:
            on_poll(now)
        deadline_at, message = deadline()
        if now > deadline_at:
            kill_process_tree(process, known_descendants=attempt.known_descendants)
            raise _job_error(JobErrorKind.BUDGET_EXCEEDED, message, job)
    return process.returncode


def _job_error(kind: JobErrorKind, message: str, job: Any) -> JobError:
    return JobError(
        kind,
        message,
        job_id=getattr(job, "job_id", None),
        shot_id=getattr(job, "shot_id", None),
        run_id=getattr(job, "run_id", None),
    )
