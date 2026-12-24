"""Persisted exclusive lease for heavyweight GPU work."""

from __future__ import annotations

import errno
import json
import logging
import math
import os
import subprocess
import threading
import time
import urllib.request
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager, nullcontext, suppress
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Protocol, Self

import psutil

from orchestrator.jobs.gpu_slot import (
    GpuExecutionSlot,
    GpuSlotBusy,
    mark_retained_gpu_slot_released,
    record_retained_gpu_slot,
)
from orchestrator.jobs.process_lifetime import process_tree_exited
from orchestrator.platform.containment import ProjectRoot
from orchestrator.platform.errors import GPU_UNAVAILABLE_GUIDANCE, JobError, JobErrorKind
from orchestrator.platform.settings import Settings


@dataclass(frozen=True, slots=True)
class MemoryReading:
    used_mb: float
    total_mb: float
    free_mb: float


@dataclass(frozen=True, slots=True)
class ProcessUsage:
    pid: int
    name: str
    used_mb: float


class NvmlProbe(Protocol):
    def device_memory(self) -> MemoryReading: ...
    def process_usage(self) -> list[ProcessUsage]: ...


class WorkerControl(Protocol):
    def unload(self) -> None: ...
    def terminate(self) -> bool: ...
    def respawn(self) -> int: ...
    def pid(self) -> int | None: ...


class PynvmlProbe:
    """NVML-backed probe; total memory is always read from the device handle."""

    def __init__(self, device_index: int = 0, pynvml_module: object | None = None) -> None:
        if pynvml_module is None:
            import pynvml as pynvml_module  # type: ignore[import-not-found]
        self._nvml = pynvml_module
        self._nvml.nvmlInit()
        self._handle = self._nvml.nvmlDeviceGetHandleByIndex(device_index)

    def device_memory(self) -> MemoryReading:
        info = self._nvml.nvmlDeviceGetMemoryInfo(self._handle)
        total = info.total / (1024 * 1024)
        used = info.used / (1024 * 1024)
        free = info.free / (1024 * 1024)
        if total <= 0 or abs((used + free) - total) > 2:
            raise RuntimeError("NVML returned invalid device memory totals")
        return MemoryReading(used_mb=used, total_mb=total, free_mb=free)

    def process_usage(self) -> list[ProcessUsage]:
        rows: dict[int, float] = {}
        for getter in (
            getattr(self._nvml, "nvmlDeviceGetComputeRunningProcesses", None),
            getattr(self._nvml, "nvmlDeviceGetGraphicsRunningProcesses", None),
        ):
            if getter is None:
                continue
            try:
                processes = getter(self._handle)
            except Exception as exc:
                # NVML reports "no permission" for graphics process lists on some drivers.
                code = getattr(exc, "value", None)
                if code in {getattr(self._nvml, "NVML_ERROR_NOT_SUPPORTED", object()),
                            getattr(self._nvml, "NVML_ERROR_NO_PERMISSION", object())}:
                    continue
                raise
            for process in processes:
                used = getattr(process, "usedGpuMemory", None)
                if used is not None and used >= 0:
                    rows[int(process.pid)] = max(rows.get(int(process.pid), 0.0), used / (1024 * 1024))
        result = []
        for pid, used_mb in rows.items():
            try:
                raw_name = self._nvml.nvmlSystemGetProcessName(pid)
                name = raw_name.decode("utf-8", errors="replace") if isinstance(raw_name, bytes) else str(raw_name)
            except Exception:  # noqa: BLE001 - process metadata can disappear between NVML calls.
                name = f"PID {pid}"
            result.append(ProcessUsage(pid, name, used_mb))
        return sorted(result, key=lambda row: row.pid)


class LazyNvmlProbe:
    """Open NVML on first use instead of when a queue is built.

    CPU-only stages never query the GPU, so they must keep working on a machine without an
    NVIDIA driver. A GPU stage there fails as a terminal ``gpu_unavailable`` job error,
    not as an unclassified exception. A failed open is not cached: a driver that recovers is used.
    """

    def __init__(self, factory: Callable[[], NvmlProbe] = PynvmlProbe) -> None:
        self._factory = factory
        self._probe: NvmlProbe | None = None
        self._lock = threading.Lock()

    def _opened(self) -> NvmlProbe:
        with self._lock:
            if self._probe is None:
                try:
                    self._probe = self._factory()
                except Exception as exc:  # noqa: BLE001 - pynvml raises its own error hierarchy.
                    raise self._unavailable(exc, opening=True) from exc
            return self._probe

    def device_memory(self) -> MemoryReading:
        try:
            return self._opened().device_memory()
        except JobError:
            raise
        except Exception as exc:  # noqa: BLE001 - driver errors can also occur after NVML opens.
            raise self._unavailable(exc) from exc

    def process_usage(self) -> list[ProcessUsage]:
        try:
            return self._opened().process_usage()
        except JobError:
            raise
        except Exception as exc:  # noqa: BLE001 - permission/visibility can fail on process queries too.
            raise self._unavailable(exc) from exc

    @staticmethod
    def _unavailable(exc: BaseException, *, opening: bool = False) -> JobError:
        # Only an NVML open/init failure means the card is invisible or powered off;
        # other read errors keep a neutral message.
        if opening:
            return JobError(
                JobErrorKind.GPU_UNAVAILABLE,
                "GPU admission is unavailable: " + GPU_UNAVAILABLE_GUIDANCE
                + f" NVML probe failed: {type(exc).__name__}: {exc}",
                cause=exc,
            )
        return JobError(
            JobErrorKind.GPU_UNAVAILABLE,
            f"GPU memory could not be read through NVML: {type(exc).__name__}: {exc}",
            cause=exc,
            remediation="Check `nvidia-smi` and the NVIDIA driver; the host must fix this before GPU jobs can run.",
        )


class ComfyWorkerControl:
    """Supervise a ComfyUI worker launched by an explicit command."""

    def __init__(self, command: Sequence[str], *, port: int, cwd: Path | None = None) -> None:
        if not command:
            raise ValueError("ComfyUI launch command must not be empty")
        self._command = tuple(command)
        self._port = port
        self._cwd = cwd
        self._process: subprocess.Popen[bytes] | None = None
        self._known_descendants: list[psutil.Process] = []
        self._lock = threading.Lock()

    def pid(self) -> int | None:
        with self._lock:
            if self._process is not None and self._process.poll() is None:
                return self._process.pid
            return None

    def snapshot_descendants(self) -> None:
        """Record any live recursive descendants while the child is still running."""
        with self._lock:
            process_tree_exited(self._process, self._known_descendants)

    def confirm_stopped(self) -> bool:
        """Confirm that the supervised worker child and any known descendants exited."""
        with self._lock:
            if not process_tree_exited(self._process, self._known_descendants):
                return False
            self._known_descendants.clear()
            self._process = None
            return True

    def unload(self) -> None:
        request = urllib.request.Request(f"http://127.0.0.1:{self._port}/free", data=b"{}", method="POST",
                                         headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=5):
                return
        except OSError as exc:
            raise JobError(JobErrorKind.WORKER_UNREACHABLE, f"ComfyUI unload request failed: {exc}", cause=exc) from exc

    def terminate(self) -> bool:
        with self._lock:
            process = self._process
            descendants = self._known_descendants
        if process is None:
            return process_tree_exited(None, descendants)
        if process.poll() is None:
            try:
                discovered = psutil.Process(process.pid).children(recursive=True)
                descendants.extend(child for child in discovered if child not in descendants)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    return False
        for child in descendants:
            try:
                if child.is_running():
                    child.terminate()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        if descendants:
            try:
                _gone, alive = psutil.wait_procs(descendants, timeout=5)
            except psutil.Error:
                return False
            for child in alive:
                try:
                    child.kill()
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
            if alive:
                try:
                    psutil.wait_procs(alive, timeout=5)
                except psutil.Error:
                    return False
        return self.confirm_stopped()

    def respawn(self) -> int:
        if not self.terminate():
            raise JobError(JobErrorKind.WORKER_UNREACHABLE, "cannot respawn while the old ComfyUI worker is alive")
        process = subprocess.Popen(self._command, cwd=self._cwd, stdin=subprocess.DEVNULL,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        with self._lock:
            self._process = process
            self._known_descendants = []
        return process.pid


#: msvcrt.locking reports a byte range held by another handle as EACCES or EDEADLOCK.
_LOCK_CONTENTION_ERRNOS = frozenset({errno.EACCES, errno.EDEADLOCK})
_LOCK_NONBLOCKING_ERRNOS = frozenset({errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK})
_LOCK_OPEN_RETRY_SECONDS = 5.0
_RECLAIM_CLEANUP_RETRY_SECONDS = 0.05
_RECLAIM_CLEANUP_RETRY_INTERVAL_SECONDS = 0.005
_RECLAIM_CLEANUP_MIN_ATTEMPTS = 3
_LOGGER = logging.getLogger(__name__)


class ProcessLockBusy(RuntimeError):
    """The process lock is held and the caller requested a nonblocking attempt."""


class _ProcessLock:
    """Cross-process lock using the OS byte-range lock APIs."""

    def __init__(
        self,
        path: Path,
        *,
        blocking: bool = True,
        byte_offset: int = 0,
        open_retry_seconds: float = _LOCK_OPEN_RETRY_SECONDS,
    ) -> None:
        self._path, self._blocking = path, blocking
        self._byte_offset = byte_offset
        self._open_retry_seconds = open_retry_seconds
        self._handle = None

    def __enter__(self) -> Self:
        # Only contention is waited out. A lock file that cannot be opened or seeded (no
        # space, a permanent permission error) raises, so a journal write reports the
        # failure instead of retrying forever. A PermissionError while opening is retried
        # briefly: on Windows a scanner or a deleting process can hold the file a moment.
        open_deadline = time.monotonic() + self._open_retry_seconds
        while True:
            try:
                handle = open(self._path, "a+b")
            except PermissionError:
                if not self._blocking:
                    raise ProcessLockBusy(f"process lock is unavailable: {self._path}")
                if time.monotonic() >= open_deadline:
                    raise
                time.sleep(0.005)
                continue
            try:
                if os.name == "nt":
                    import msvcrt
                    # While another handle holds the byte, reading or writing it fails
                    # with EACCES too, so contention can surface before `locking`.
                    handle.seek(0)
                    if handle.read(1) == b"":
                        handle.seek(0)
                        handle.write(b"0")
                        handle.flush()
                    handle.seek(self._byte_offset)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    operation = fcntl.LOCK_EX if self._blocking else fcntl.LOCK_EX | fcntl.LOCK_NB
                    fcntl.flock(handle.fileno(), operation)
            except OSError as exc:
                handle.close()
                if not self._blocking and exc.errno in _LOCK_NONBLOCKING_ERRNOS:
                    raise ProcessLockBusy(f"process lock is held: {self._path}") from exc
                if os.name != "nt" or exc.errno not in _LOCK_CONTENTION_ERRNOS:
                    raise
                time.sleep(0.005)
                continue
            except BaseException:
                handle.close()
                raise
            self._handle = handle
            return self

    def __exit__(self, *_: object) -> None:
        handle = self._handle
        if handle is not None:
            self._handle = None
            try:
                if os.name == "nt":
                    import msvcrt
                    handle.seek(self._byte_offset)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            finally:
                handle.close()


def _gpu_lease_lock(
    path: Path,
    *,
    blocking: bool = True,
    open_retry_seconds: float = _LOCK_OPEN_RETRY_SECONDS,
) -> _ProcessLock:
    # Windows byte-range locks deny overlapping reads, including buffered
    # project scans. Lock beyond the sentinel and read buffer without writing
    # there or extending the file. POSIX flock still locks the whole inode.
    return _ProcessLock(
        path,
        blocking=blocking,
        byte_offset=1 << 30,
        open_retry_seconds=open_retry_seconds,
    )


def pid_is_alive(pid: int) -> bool:
    """Whether ``pid`` is a process that is still running.

    Delegates to psutil, already a dependency, instead of hand-rolling the platform
    check. The Windows path this replaces asked ``OpenProcess`` only whether a handle
    could be opened — and on Windows an exited process keeps an openable handle for as
    long as any parent still holds one, so a dead child reported itself alive. That made
    a GPU lease held by a dead process look live, and on a single-GPU machine an
    unreclaimable lease is a hang rather than a slowdown. Measured on this machine: a
    child observed exiting with returncode 0 was reported alive by the old check and
    dead by psutil.

    A terminated-but-unreaped process is dead for leasing purposes, so a zombie counts
    as dead. When the process exists but cannot be inspected it is reported **alive**:
    refusing to reclaim a lease risks a stall, while reclaiming one whose owner is in
    fact running would put two writers on the same project, which the concurrency
    contract forbids outright.
    """
    if pid <= 0:
        # 0 is not a reclaimable owner on either platform: on POSIX, signalling it
        # addresses the whole process group, and on Windows it is the idle process.
        return False
    try:
        return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False
    except psutil.AccessDenied:
        return True


def current_process_identity() -> tuple[int, float]:
    """Return this process's PID and psutil creation time as a stable identity."""
    try:
        return os.getpid(), process_creation_time(os.getpid())
    except (psutil.NoSuchProcess, psutil.AccessDenied) as exc:
        raise RuntimeError("could not read the current process creation time") from exc


def process_creation_time(pid: int) -> float:
    """Return one process's creation time or raise when it cannot be identified."""
    return psutil.Process(pid).create_time()


def process_identity_status(pid: int | None, create_time: float | None) -> str:
    """Classify a recorded process identity without treating uncertainty as death.

    `dead` includes a reused PID whose current creation time differs. Missing identity
    metadata is deliberately ambiguous, even if its old PID happens to be absent.
    """
    if type(pid) is not int or pid <= 0 or isinstance(create_time, bool):
        return "ambiguous"
    if not isinstance(create_time, (int, float)):
        return "ambiguous"
    try:
        recorded_create_time = float(create_time)
    except (OverflowError, ValueError):
        return "ambiguous"
    if not math.isfinite(recorded_create_time) or recorded_create_time <= 0:
        return "ambiguous"
    try:
        process = psutil.Process(pid)
    except psutil.NoSuchProcess:
        return "dead"
    except (psutil.AccessDenied, OverflowError, ValueError):
        return "ambiguous"
    try:
        current_create_time = process.create_time()
        status = process.status()
    except psutil.NoSuchProcess:
        return "dead"
    except psutil.AccessDenied:
        return "ambiguous"
    if current_create_time != recorded_create_time or status == psutil.STATUS_ZOMBIE:
        return "dead"
    return "alive"


@dataclass(frozen=True, slots=True)
class LeaseAttempt:
    """Stable across heartbeats, including loss of the project lease while the OS slot is held."""

    token: str
    slot_owner: object | None


class GpuLease:
    def __init__(self, root: ProjectRoot, settings: Settings, *, nvml: NvmlProbe,
                 worker: WorkerControl, pid_alive: Callable[[int], bool] = pid_is_alive,
                 clock: Callable[[], float] = time.monotonic, ttl_seconds: float = 30.0,
                 execution_slot: GpuExecutionSlot | None = None) -> None:
        self.root, self.settings, self.nvml, self.worker = root, settings, nvml, worker
        self._pid_alive, self._clock, self.ttl_seconds = pid_alive, clock, ttl_seconds
        self.execution_slot = execution_slot
        self._path = "jobs/gpu_lease.json"
        root.make_dir("jobs")
        if not root.resolve("jobs/gpu_lease.lock").exists():
            try:
                # The OS lock is attached to this file's identity; replacing it atomically
                # could let another process lock a new file while this process holds the old one.
                root.write_with("jobs/gpu_lease.lock", lambda path: path.open("xb").close())
            except (FileExistsError, PermissionError):
                if not root.resolve("jobs/gpu_lease.lock").exists():
                    raise
        self._lock_path = root.resolve("jobs/gpu_lease.lock")
        self._owned = False
        self._record: dict[str, object] | None = None
        self._attempt: LeaseAttempt | None = None
        self._retained_job_id: str | None = None
        self._local_handoff = threading.Lock()
        self.baseline_mb = 0.0

    @property
    def attempt(self) -> LeaseAttempt | None:
        return self._attempt

    @contextmanager
    def _locked_slot(self, *, blocking: bool = True) -> Iterator[object | None]:
        if self.execution_slot is not None:
            with self.execution_slot.locked_owner() as owner:
                yield owner
            return
        # Project-only leases still need to serialize worker callbacks with
        # acquisition on this instance, without locking a file throughout unload.
        if not self._local_handoff.acquire(blocking=blocking):
            raise ProcessLockBusy("GPU lease handoff is in progress")
        try:
            yield None
        finally:
            self._local_handoff.release()

    def _clear_stale_record_locked(self, now: float) -> dict[str, object] | None:
        record = self._read()
        if record is not None:
            pid = record.get("pid")
            expired = _heartbeat_expired(now, record.get("heartbeat", now), record.get("ttl", self.ttl_seconds))
            dead = _lease_owner_is_dead(record, pid, self._pid_alive)
            if expired and dead:
                self._delete_if_same(record)
                record = None
        return record

    def _claim_record_locked(self, *, pid: int, now: float, slot_owner: object | None) -> None:
        try:
            created = psutil.Process(pid).create_time()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            created = None
        token = os.urandom(16).hex()
        new = {
            "pid": pid,
            "pid_create_time": created,
            "heartbeat": now,
            "ttl": self.ttl_seconds,
            "token": token,
        }
        self.root.write_text(self._path, json.dumps(new, sort_keys=True))
        self._record, self._owned = new, True
        self._attempt = LeaseAttempt(token, slot_owner)
        self._retained_job_id = None

    def acquire(
        self,
        timeout_seconds: float | None = None,
        *,
        cancel_check: Callable[[], bool] | None = None,
    ) -> None:
        slot_acquired = False
        if self.execution_slot is not None:
            self.execution_slot.acquire(timeout_seconds, cancel_check=cancel_check)
            slot_acquired = True
        try:
            deadline = None if timeout_seconds is None else self._clock() + timeout_seconds
            while True:
                if cancel_check is not None and cancel_check():
                    raise JobError(
                        JobErrorKind.CANCELLED,
                        "job cancelled while waiting for the GPU lease",
                    )
                # Recovery may be checking a worker or waiting for VRAM to drain.
                with (
                    suppress(ProcessLockBusy),
                    self._locked_slot(blocking=False) as slot_owner,
                    _gpu_lease_lock(self._lock_path, blocking=False),
                ):
                    now = self._clock()
                    record = self._clear_stale_record_locked(now)
                    if record is None:
                        pid = self.worker.pid()
                        if pid is None:
                            raise JobError(JobErrorKind.WORKER_UNREACHABLE, "GPU worker has no live PID")
                        self.baseline_mb = self.nvml.device_memory().used_mb
                        self._claim_record_locked(pid=pid, now=now, slot_owner=slot_owner)
                        return
                if deadline is not None and self._clock() >= deadline:
                    raise JobError(JobErrorKind.WORKER_UNREACHABLE, "timed out waiting for the GPU lease")
                wait_step = 0.01 if deadline is None else min(0.01, max(0.0, deadline - self._clock()))
                time.sleep(wait_step)
        except BaseException:
            if slot_acquired and not self._owned:
                self.execution_slot.release()
            raise

    def _drop_owned_with_retry(self) -> Exception | None:
        """Attempt to drop the owned lease record for a short, bounded time."""
        deadline = time.monotonic() + _RECLAIM_CLEANUP_RETRY_SECONDS
        attempts = 0
        while True:
            attempts += 1
            try:
                with _gpu_lease_lock(self._lock_path, open_retry_seconds=0.0):
                    self._drop_owned_locked()
                return None
            except OSError as exc:
                last_error: Exception = exc
            except JobError as exc:
                return exc
            if attempts >= _RECLAIM_CLEANUP_MIN_ATTEMPTS and time.monotonic() >= deadline:
                return last_error
            time.sleep(_RECLAIM_CLEANUP_RETRY_INTERVAL_SECONDS)

    @contextmanager
    def try_reclaim_hold(
        self,
        *,
        cancel_check: Callable[[], bool] | None = None,
        on_retain: Callable[[LeaseAttempt, Exception], None] | None = None,
    ) -> Iterator[bool]:
        """Briefly hold the GPU slot and lease without touching NVML or a worker.

        Used by CPU-only jobs to stop idle Shotwright workers under the same slot/lease
        exclusion as GPU jobs. Yields False immediately when the slot or lease is busy.
        """
        if self._owned:
            if self._retained_job_id is not None or (
                self.execution_slot is not None and self.execution_slot.retained_info() is not None
            ):
                yield False
                return
            yield True
            return
        slot_acquired = False
        if self.execution_slot is not None:
            try:
                self.execution_slot.acquire(0, cancel_check=cancel_check)
            except GpuSlotBusy:
                yield False
                return
            slot_acquired = True
        claimed = False
        try:
            try:
                with (
                    suppress(ProcessLockBusy),
                    self._locked_slot(blocking=False) as slot_owner,
                    _gpu_lease_lock(self._lock_path, blocking=False),
                ):
                    if cancel_check is not None and cancel_check():
                        raise JobError(
                            JobErrorKind.CANCELLED,
                            "job cancelled while acquiring GPU lease for memory reclaim",
                        )
                    now = self._clock()
                    record = self._clear_stale_record_locked(now)
                    if record is None:
                        pid = self.worker.pid()
                        if pid is None:
                            pid = os.getpid()
                        self._claim_record_locked(pid=pid, now=now, slot_owner=slot_owner)
                        claimed = True
            except OSError as exc:
                _LOGGER.warning("GPU lease unavailable during memory reclaim acquisition: %s", exc)
            if not claimed and not self._owned:
                if slot_acquired:
                    self.execution_slot.release()
                    slot_acquired = False
                yield False
                return
            yield True
        finally:
            retained_cleanup_error: Exception | None = None
            retained_attempt: LeaseAttempt | None = None
            if claimed or self._owned:
                attempt = self._attempt
                with self._locked_slot() as owner:
                    if attempt is not None and attempt is self._attempt and owner is attempt.slot_owner:
                        if self._owned:
                            retained_cleanup_error = self._drop_owned_with_retry()
                        if retained_cleanup_error is None:
                            # Delete the lease record first so no process sees a live
                            # lease claiming this process after the OS slot opens.
                            if self.execution_slot is not None:
                                self.execution_slot.release()
                            self._attempt = None
                        else:
                            retained_attempt = attempt
            elif slot_acquired and not self._owned:
                self.execution_slot.release()
            if retained_cleanup_error is not None and retained_attempt is not None:
                _LOGGER.warning(
                    "GPU lease cleanup failed after memory reclaim; retaining slot for recovery: %s",
                    retained_cleanup_error,
                )
                if on_retain is not None:
                    on_retain(retained_attempt, retained_cleanup_error)

    def heartbeat(self) -> None:
        attempt = self._attempt
        with self._locked_slot(), _gpu_lease_lock(self._lock_path):
            if attempt is not self._attempt or not self._owned or self._record is None:
                raise RuntimeError("cannot heartbeat a lease this instance does not own")
            current = self._read()
            if current is None or current.get("token") != self._record.get("token"):
                self._owned = False
                self._record = None
                raise JobError(JobErrorKind.WORKER_UNREACHABLE, "GPU lease ownership was lost")
            current["heartbeat"] = self._clock()
            self.root.write_text(self._path, json.dumps(current, sort_keys=True))
            self._record = current

    def release(self, floor_mb: float, timeout_seconds: float, *, after_cuda_error: bool = False) -> None:
        attempt = self._attempt
        with self._locked_slot() as owner:
            if attempt is None or attempt is not self._attempt or owner is not attempt.slot_owner:
                return
            self._release_locked(floor_mb, timeout_seconds, after_cuda_error=after_cuda_error)

    def _release_locked(
        self, floor_mb: float = 0.0, timeout_seconds: float = 0.0, *, after_cuda_error: bool = False,
        project_lock_held: bool = False, unload_worker: bool = True,
        open_retry_seconds: float = _LOCK_OPEN_RETRY_SECONDS,
    ) -> None:
        if self._owned:
            if unload_worker:
                self._unload_worker(floor_mb, timeout_seconds, after_cuda_error=after_cuda_error)
            with nullcontext() if project_lock_held else _gpu_lease_lock(
                self._lock_path, open_retry_seconds=open_retry_seconds,
            ):
                self._drop_owned_locked()
        if self.execution_slot is not None:
            self.execution_slot.release()
        if self._retained_job_id is not None:
            mark_retained_gpu_slot_released(self.root.path, self._retained_job_id)
            self._retained_job_id = None
        self._attempt = None

    def _unload_worker(self, floor_mb: float, timeout_seconds: float, *, after_cuda_error: bool) -> None:
        worker_stopped = self.worker.pid() is None
        if not worker_stopped:
            self.worker.unload()
        threshold_mb = self.baseline_mb + floor_mb
        deadline = self._clock() + timeout_seconds
        below = worker_stopped
        while True:
            if self.nvml.device_memory().used_mb <= threshold_mb:
                below = True
                break
            if self._clock() >= deadline:
                break
            time.sleep(min(0.01, max(0.0, deadline - self._clock())))
        if worker_stopped or after_cuda_error or not below:
            if not self.worker.terminate():
                raise JobError(JobErrorKind.WORKER_UNREACHABLE,
                               "GPU worker termination was not confirmed; lease remains held")
            self.worker.respawn()

    def _holds_attempt(self, attempt: LeaseAttempt, owner: object | None) -> bool:
        return (
            attempt is self._attempt and owner is attempt.slot_owner
            and (self.execution_slot is None or owner is not None)
            and (self._record is None or self._record.get("token") == attempt.token)
            and (self._owned or owner is not None)
        )

    def mark_retained(
        self, attempt: LeaseAttempt, *, job_id: str, lease_holder_pid: int | None, reason: str,
    ) -> bool:
        """Register the failed attempt even if reading its project record failed."""
        with self._locked_slot() as owner:
            if not self._holds_attempt(attempt, owner):
                return False
            self._retained_job_id = job_id
            record_retained_gpu_slot(self.root.path, job_id, lease_holder_pid=lease_holder_pid, reason=reason)
            if self.execution_slot is not None:
                self.execution_slot.mark_retained(
                    job_id=job_id, lease_holder_pid=lease_holder_pid, reason=reason,
                )
            return True

    @contextmanager
    def retained_attempt(self, attempt: LeaseAttempt) -> Iterator[Callable[..., None] | None]:
        """Yield a release callback only while the original acquisition is pinned."""
        with self._locked_slot() as owner:
            if not self._holds_attempt(attempt, owner):
                yield None
                return
            with _gpu_lease_lock(self._lock_path, open_retry_seconds=0.0):
                owns_record = self._owned and self._record is not None and self._read() == self._record
                if owner is None:
                    # Without an OS slot, only the project lock can exclude a
                    # different process reclaiming the record during recovery.
                    yield partial(self._release_locked, project_lock_held=True) if owns_record else None
                    return
                if not owns_record:
                    # Release only the original OS slot after confirmed exit.
                    self._record, self._owned = None, False
            # The OS slot and handoff guard exclude a successor while the worker
            # drains. Reopen the project lock only for compare-and-delete.
            yield self._release_locked

    def __enter__(self) -> Self:
        self.acquire(self.settings.resources.vram_release_timeout_seconds)
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        after_cuda_error = isinstance(exc, JobError) and (
            exc.kind is JobErrorKind.OUT_OF_MEMORY or "cuda error" in exc.message.lower()
        )
        self.release(
            self.settings.resources.vram_floor_mb,
            self.settings.resources.vram_release_timeout_seconds,
            after_cuda_error=after_cuda_error,
        )

    def _safe_alive(self, pid: int) -> bool:
        try:
            return self._pid_alive(pid)
        except OSError as exc:
            if getattr(exc, "winerror", None) == 87:
                return False
            raise

    def _read(self) -> dict[str, object] | None:
        try:
            data = json.loads(self.root.read_text(self._path, encoding="utf-8"))
        except FileNotFoundError:
            return None
        if not isinstance(data, dict) or not isinstance(data.get("pid"), int):
            raise JobError(JobErrorKind.INTERNAL, "GPU lease file is corrupt")
        return data

    def _delete_if_same(self, expected: dict[str, object]) -> None:
        current = self._read()
        if current == expected:
            self.root.resolve(self._path).unlink(missing_ok=True)

    def _drop_owned_locked(self) -> None:
        if self._record is None:
            if self._owned:
                raise JobError(JobErrorKind.WORKER_UNREACHABLE, "GPU lease record is unavailable; shared slot remains held")
            return
        current = self._read()
        if current != self._record:
            raise JobError(JobErrorKind.WORKER_UNREACHABLE,
                           "GPU lease ownership cannot be verified; shared slot remains held")
        self._delete_if_same(self._record)
        if self._read() is not None:
            raise JobError(JobErrorKind.WORKER_UNREACHABLE,
                           "GPU lease record removal was not verified; shared slot remains held")
        self._record, self._owned = None, False


def _heartbeat_expired(now: float, heartbeat: object, ttl: object) -> bool:
    """Whether a lease heartbeat is older than its TTL on this boot's monotonic clock.

    The heartbeat is a ``time.monotonic`` reading, which restarts at boot. A heartbeat
    ahead of the current reading was therefore written before a reboot, by a process that
    cannot still be running, so it counts as expired. The owner must still be proven dead.
    """
    elapsed = now - float(heartbeat)
    return elapsed > float(ttl) or elapsed < 0


def _lease_owner_is_dead(
    record: dict[str, object],
    pid: object,
    pid_alive: Callable[[int], bool],
) -> bool:
    """Use recorded creation time when present; keep reused/unknown PIDs held."""
    if type(pid) is not int or pid <= 0:
        return False
    create_time = record.get("pid_create_time")
    if isinstance(create_time, (int, float)) and not isinstance(create_time, bool):
        try:
            recorded_create_time = float(create_time)
        except (OverflowError, ValueError):
            return False
        return process_identity_status(pid, recorded_create_time) == "dead"
    # Legacy lease records have no creation time. They are reclaimable only when the PID
    # is currently absent; a live PID may have been reused, so it remains protected.
    try:
        return not pid_alive(pid)
    except OSError as exc:
        if getattr(exc, "winerror", None) == 87:
            return True
        raise


def reclaim_stale_gpu_lease(
    root: ProjectRoot,
    *,
    clock: Callable[[], float] = time.monotonic,
    pid_alive: Callable[[int], bool] = pid_is_alive,
) -> bool:
    """Remove an expired lease record only when its recorded owner is provably dead.

    The stable `gpu_lease.lock` inode is intentionally retained; the OS releases its
    byte-range/file lock when a process exits, and replacing that inode would create a
    split-brain lock.
    """
    lock_relative = "jobs/gpu_lease.lock"
    lock_path = root.resolve(lock_relative)
    if not lock_path.exists():
        return False
    lease_relative = "jobs/gpu_lease.json"
    with _gpu_lease_lock(lock_path):
        try:
            record = json.loads(root.read_text(lease_relative, encoding="utf-8"))
        except FileNotFoundError:
            return False
        if not isinstance(record, dict) or type(record.get("pid")) is not int:
            raise JobError(JobErrorKind.INTERNAL, "GPU lease file is corrupt")
        now = clock()
        try:
            expired = _heartbeat_expired(now, record.get("heartbeat", now), record.get("ttl", 30.0))
        except (TypeError, ValueError, OverflowError):
            raise JobError(JobErrorKind.INTERNAL, "GPU lease heartbeat or TTL is corrupt") from None
        if not expired or not _lease_owner_is_dead(record, record.get("pid"), pid_alive):
            return False
        current = json.loads(root.read_text(lease_relative, encoding="utf-8"))
        if current == record:
            root.resolve(lease_relative).unlink(missing_ok=True)
            return True
        return False
