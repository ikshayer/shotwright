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
import threading
from ctypes import wintypes
from typing import Protocol

_LOGGER = logging.getLogger(__name__)
_IS_WINDOWS = os.name == "nt"
_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
_JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9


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

    def create_job(self) -> object:
        handle = self._create(None, None)
        if not handle:
            raise _win32_failure("CreateJobObjectW")
        return handle

    def set_kill_on_close(self, job: object) -> bool:
        information = _JobExtendedLimitInformation()
        information.BasicLimitInformation.LimitFlags = _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        return bool(self._set_info(
            job,
            _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
            ctypes.byref(information),
            ctypes.sizeof(information),
        ))

    def assign_current_process(self, job: object) -> bool:
        return bool(self._assign(job, self._current_process()))

    def close_handle(self, handle: object) -> None:
        self._close(handle)


def _win32_failure(operation: str) -> OSError:
    get_last_error = getattr(ctypes, "get_last_error", None)
    error_code = get_last_error() if callable(get_last_error) else 0
    message = f"{operation} failed"
    if error_code:
        message += f" with Win32 error {error_code}"
    return OSError(error_code, message)


def _configure_kill_on_close_job(api: _JobApi) -> object:
    job = api.create_job()
    try:
        if not api.set_kill_on_close(job):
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
            _JOB_HANDLE = _configure_kill_on_close_job(_WindowsJobApi())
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
