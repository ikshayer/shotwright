"""Tie orchestrator child processes to the lifetime of their parent process.

Windows children join the current process's Job Objects unless launched with a
breakaway flag. The orchestrator uses an unnamed kill-on-close job so workers cannot
outlive a crashed or forcibly terminated orchestrator. Linux process-tree supervision is
not implemented here; it needs PR_SET_PDEATHSIG or a process group as a separate item.
"""

from __future__ import annotations

import ctypes
import logging
import os
import subprocess
import threading
from ctypes import wintypes
from typing import Any, Protocol

import psutil

_LOGGER = logging.getLogger(__name__)
_IS_WINDOWS = os.name == "nt"
JOBS_OUTLIVE_AI_SESSION_ENV = "SHOTWRIGHT_JOBS_OUTLIVE_AI_SESSION"
_AI_SESSION_LIFETIME_WARNING = (
    "This host may terminate Shotwright and its jobs when the AI session ends."
)
_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
_JOB_OBJECT_LIMIT_BREAKAWAY_OK = 0x00000800
_JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9


def job_session_lifetime_status() -> dict[str, bool | str]:
    """Describe whether this host is expected to keep jobs alive after an AI session."""
    outlives_session = os.environ.get(JOBS_OUTLIVE_AI_SESSION_ENV, "true").lower() not in {
        "0", "false", "no",
    }
    status: dict[str, bool | str] = {"jobs_outlive_ai_session": outlives_session}
    if not outlives_session:
        status["lifetime_warning"] = _AI_SESSION_LIFETIME_WARNING
    return status


class _JobBasicLimitInformation(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_longlong),
        ("PerJobUserTimeLimit", ctypes.c_longlong),
        ("LimitFlags", wintypes.DWORD),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", wintypes.DWORD),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", wintypes.DWORD),
        ("SchedulingClass", wintypes.DWORD),
    ]


class _IoCounters(ctypes.Structure):
    _fields_ = [
        ("ReadOperationCount", ctypes.c_ulonglong),
        ("WriteOperationCount", ctypes.c_ulonglong),
        ("OtherOperationCount", ctypes.c_ulonglong),
        ("ReadTransferCount", ctypes.c_ulonglong),
        ("WriteTransferCount", ctypes.c_ulonglong),
        ("OtherTransferCount", ctypes.c_ulonglong),
    ]


class _JobExtendedLimitInformation(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", _JobBasicLimitInformation),
        ("IoInfo", _IoCounters),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


class _JobApi(Protocol):
    def create_job(self) -> object: ...
    def set_kill_on_close(self, job: object) -> bool: ...
    def set_kill_on_close_allow_breakaway(self, job: object) -> bool: ...
    def assign_current_process(self, job: object) -> bool: ...
    def close_handle(self, handle: object) -> None: ...


class _WindowsJobApi:
    """Small ctypes boundary so setup failure can be exercised without Win32 calls."""

    def __init__(self) -> None:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        self._create = kernel32.CreateJobObjectW
        self._create.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        self._create.restype = wintypes.HANDLE

        self._set_info = kernel32.SetInformationJobObject
        self._set_info.argtypes = [
            wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD,
        ]
        self._set_info.restype = wintypes.BOOL

        self._assign = kernel32.AssignProcessToJobObject
        self._assign.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        self._assign.restype = wintypes.BOOL

        self._current_process = kernel32.GetCurrentProcess
        self._current_process.argtypes = []
        self._current_process.restype = wintypes.HANDLE

        self._close = kernel32.CloseHandle
        self._close.argtypes = [wintypes.HANDLE]
        self._close.restype = wintypes.BOOL

        self._terminate = kernel32.TerminateJobObject
        self._terminate.argtypes = [wintypes.HANDLE, wintypes.UINT]
        self._terminate.restype = wintypes.BOOL

    def create_job(self) -> object:
        handle = self._create(None, None)
        if not handle:
            raise _win32_failure("CreateJobObjectW")
        return handle

    def set_kill_on_close(self, job: object) -> bool:
        return self._set_limit_flags(job, _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE)

    def set_kill_on_close_allow_breakaway(self, job: object) -> bool:
        """Keep this process tree contained while allowing explicit child breakaway."""
        return self._set_limit_flags(
            job,
            _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE | _JOB_OBJECT_LIMIT_BREAKAWAY_OK,
        )

    def _set_limit_flags(self, job: object, flags: int) -> bool:
        information = _JobExtendedLimitInformation()
        information.BasicLimitInformation.LimitFlags = flags
        return bool(self._set_info(
            job,
            _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
            ctypes.byref(information),
            ctypes.sizeof(information),
        ))

    def assign_process(self, job: object, process_handle: int) -> bool:
        return bool(self._assign(job, process_handle))

    def assign_current_process(self, job: object) -> bool:
        return self.assign_process(job, self._current_process())

    def terminate_job(self, job: object, exit_code: int = 1) -> bool:
        return bool(self._terminate(job, exit_code))

    def close_handle(self, handle: object) -> None:
        self._close(handle)


def _win32_failure(operation: str) -> OSError:
    get_last_error = getattr(ctypes, "get_last_error", None)
    error_code = get_last_error() if callable(get_last_error) else 0
    message = f"{operation} failed"
    if error_code:
        message += f" with Win32 error {error_code}"
    return OSError(error_code, message)


def _configure_kill_on_close_job(api: _JobApi, *, allow_breakaway: bool = False) -> object:
    job = api.create_job()
    try:
        setter = (
            getattr(api, "set_kill_on_close_allow_breakaway", None)
            if allow_breakaway else None
        )
        # Older test doubles expose only set_kill_on_close. The production Windows
        # implementation always exposes the combined setter for Shotwright's own job.
        configured = setter(job) if callable(setter) else api.set_kill_on_close(job)
        if not configured:
            raise _win32_failure("SetInformationJobObject")
        if not api.assign_current_process(job):
            raise _win32_failure("AssignProcessToJobObject")
    except Exception:
        try:
            api.close_handle(job)
        except Exception:  # noqa: BLE001 - preserve the setup failure.
            pass
        raise
    return job


_STATE_LOCK = threading.Lock()
_SETUP_ATTEMPTED = False
_JOB_HANDLE: object | None = None


def ensure_process_job_object() -> bool:
    """Install the Windows kill-on-close Job Object once; warn and continue on failure."""
    global _JOB_HANDLE, _SETUP_ATTEMPTED
    if not _IS_WINDOWS:
        return False
    with _STATE_LOCK:
        if _JOB_HANDLE is not None:
            return True
        if _SETUP_ATTEMPTED:
            return False
        _SETUP_ATTEMPTED = True
        try:
            _JOB_HANDLE = _configure_kill_on_close_job(
                _WindowsJobApi(), allow_breakaway=True,
            )
        except Exception as exc:  # noqa: BLE001 - process containment is a best-effort backstop.
            _LOGGER.warning(
                "could not assign the orchestrator to a kill-on-close Windows Job Object: %s",
                exc,
            )
            return False
        return True


def process_in_kill_on_close_job() -> bool:
    """Whether this process successfully joined the orchestrator's kill-on-close job."""
    return _JOB_HANDLE is not None


class ChildProcessJob:
    """Per-child Windows Job Object for process-tree cleanup and lifetime control."""

    def __init__(
        self,
        *,
        api: _WindowsJobApi | None = None,
        kill_on_close: bool = True,
    ) -> None:
        self._api = api or _WindowsJobApi()
        self._lock = threading.Lock()
        job = self._api.create_job()
        try:
            if kill_on_close and not self._api.set_kill_on_close(job):
                raise _win32_failure("SetInformationJobObject")
        except Exception:
            try:
                self._api.close_handle(job)
            except Exception:  # noqa: BLE001 - preserve the setup failure.
                pass
            raise
        self._handle: object | None = job

    def assign(self, process_handle: int) -> bool:
        """Assign an existing child process handle to this job."""
        with self._lock:
            handle = self._handle
        if handle is None:
            return False
        if not self._api.assign_process(handle, process_handle):
            raise _win32_failure("AssignProcessToJobObject")
        return True

    def terminate(self, exit_code: int = 1) -> None:
        """Terminate every process in the job tree and close the job handle."""
        with self._lock:
            handle = self._handle
            self._handle = None
        if handle is None:
            return
        try:
            if not self._api.terminate_job(handle, exit_code):
                raise _win32_failure("TerminateJobObject")
        finally:
            self._api.close_handle(handle)

    def close(self) -> None:
        """Close the job handle; surviving members follow the configured close policy."""
        with self._lock:
            handle = self._handle
            self._handle = None
        if handle is not None:
            self._api.close_handle(handle)


def is_popen_process(process: object) -> bool:
    """Recognize genuine Popen children even when the launch factory is substituted."""
    try:
        return any(
            candidate.__module__ == subprocess.__name__
            and candidate.__qualname__ == "Popen"
            for candidate in type(process).__mro__
        )
    except Exception:  # noqa: BLE001 - malformed test doubles are not child processes.
        return False


def process_tree_exited(
    process: Any | None,
    known_descendants: list[psutil.Process],
) -> bool:
    """Confirm whether a child process and every observed descendant have exited."""
    if process is not None:
        if is_popen_process(process):
            if process.poll() is None:
                try:
                    discovered = psutil.Process(process.pid).children(recursive=True)
                    known_descendants.extend(
                        child for child in discovered if child not in known_descendants
                    )
                except psutil.NoSuchProcess:
                    pass
                except psutil.AccessDenied:
                    return False
                return False
        elif process.poll() is None:
            return False
    for child in list(known_descendants):
        try:
            if child.is_running() and child.status() != psutil.STATUS_ZOMBIE:
                try:
                    discovered = child.children(recursive=True)
                    known_descendants.extend(
                        grandchild for grandchild in discovered
                        if grandchild not in known_descendants
                    )
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
                return False
        except psutil.NoSuchProcess:
            continue
        except psutil.Error:
            return False
    return True


def create_child_kill_on_close_job() -> ChildProcessJob | None:
    """Create a per-child kill-on-close Job Object on Windows, else None."""
    if not _IS_WINDOWS:
        return None
    try:
        return ChildProcessJob()
    except Exception as exc:  # noqa: BLE001 - process containment is a best-effort backstop.
        _LOGGER.warning(
            "could not create a kill-on-close Windows Job Object for child process: %s",
            exc,
        )
        return None
