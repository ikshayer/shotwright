"""Windows AppContainer launcher for untrusted Location build scripts.

The process has no capabilities, runs in a persistent AppContainer profile, and is
assigned to a kill-on-close Job Object before it is resumed. Only the run's staged
input and writable work/config/temp directories receive grants.
"""

from __future__ import annotations

import ctypes
import errno
import logging
import os
import re
import stat
import subprocess
import threading
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from ctypes import wintypes
from dataclasses import dataclass
from pathlib import Path

from orchestrator.jobs.process_lifetime import ChildProcessJob
from orchestrator.platform.containment import ProjectRoot, is_symlink_or_junction
from orchestrator.platform.errors import JobError, JobErrorKind

_log = logging.getLogger(__name__)
_CACHE_WARNINGS = threading.local()
_WIN32_SHARING_VIOLATION = 32
_WIN32_DIR_NOT_EMPTY = 145
_CACHE_RETRY_DELAYS = (0.05, 0.1, 0.15, 0.2)


@contextmanager
def collect_profile_cache_warnings(target: list[str]) -> Iterator[None]:
    """Capture non-fatal locked-cache warnings generated during profile cleanup."""
    stack = getattr(_CACHE_WARNINGS, "stack", None)
    if stack is None:
        stack = []
        _CACHE_WARNINGS.stack = stack
    stack.append(target)
    try:
        yield
    finally:
        stack.pop()


def _record_cache_warning(message: str) -> None:
    _log.warning("%s", message)
    stack = getattr(_CACHE_WARNINGS, "stack", None)
    if stack:
        bucket = stack[-1]
        if message not in bucket:
            bucket.append(message)


def _is_locked_file_error(exc: OSError) -> bool:
    winerror = getattr(exc, "winerror", None)
    return (
        winerror == _WIN32_SHARING_VIOLATION
        or exc.errno in (errno.EACCES, errno.EBUSY)
        or isinstance(exc, PermissionError)
    )

_SECURITY_CAPABILITIES_ATTRIBUTE = 0x00020009
_HANDLE_LIST_ATTRIBUTE = 0x00020002
_CREATE_SUSPENDED = 0x00000004
_CREATE_UNICODE_ENVIRONMENT = 0x00000400
_EXTENDED_STARTUPINFO_PRESENT = 0x00080000
_CREATE_NO_WINDOW = 0x08000000
_STARTF_USESTDHANDLES = 0x00000100
_GENERIC_WRITE = 0x40000000
_GENERIC_READ = 0x80000000
_FILE_SHARE_READ = 0x00000001
_FILE_SHARE_WRITE = 0x00000002
_CREATE_ALWAYS = 2
_OPEN_EXISTING = 3
_FILE_ATTRIBUTE_NORMAL = 0x00000080
_HANDLE_FLAG_INHERIT = 0x00000001
_STILL_ACTIVE = 259
_INFINITE = 0xFFFFFFFF
_WAIT_OBJECT_0 = 0
_WAIT_TIMEOUT = 258


class _SecurityCapabilities(ctypes.Structure):
    _fields_ = [
        ("AppContainerSid", ctypes.c_void_p),
        ("Capabilities", ctypes.c_void_p),
        ("CapabilityCount", wintypes.DWORD),
        ("Reserved", wintypes.DWORD),
    ]


class _StartupInfo(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("lpReserved", wintypes.LPWSTR),
        ("lpDesktop", wintypes.LPWSTR),
        ("lpTitle", wintypes.LPWSTR),
        ("dwX", wintypes.DWORD),
        ("dwY", wintypes.DWORD),
        ("dwXSize", wintypes.DWORD),
        ("dwYSize", wintypes.DWORD),
        ("dwXCountChars", wintypes.DWORD),
        ("dwYCountChars", wintypes.DWORD),
        ("dwFillAttribute", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("wShowWindow", wintypes.WORD),
        ("cbReserved2", wintypes.WORD),
        ("lpReserved2", ctypes.POINTER(ctypes.c_byte)),
        ("hStdInput", wintypes.HANDLE),
        ("hStdOutput", wintypes.HANDLE),
        ("hStdError", wintypes.HANDLE),
    ]


class _StartupInfoEx(ctypes.Structure):
    _fields_ = [("StartupInfo", _StartupInfo), ("lpAttributeList", ctypes.c_void_p)]


class _ProcessInformation(ctypes.Structure):
    _fields_ = [
        ("hProcess", wintypes.HANDLE),
        ("hThread", wintypes.HANDLE),
        ("dwProcessId", wintypes.DWORD),
        ("dwThreadId", wintypes.DWORD),
    ]


def _win_error(operation: str) -> OSError:
    code = ctypes.get_last_error()
    return OSError(code, f"{operation} failed with Win32 error {code}")


def _userenv():
    try:
        return ctypes.WinDLL("userenv", use_last_error=True)
    except OSError as exc:
        raise JobError(
            JobErrorKind.WORKER_UNREACHABLE,
            f"Windows AppContainer sandbox unavailable: {exc}",
            cause=exc,
        ) from exc


def _kernel32():
    try:
        return ctypes.WinDLL("kernel32", use_last_error=True)
    except OSError as exc:
        raise JobError(
            JobErrorKind.WORKER_UNREACHABLE,
            f"Windows AppContainer sandbox unavailable: {exc}",
            cause=exc,
        ) from exc


def _advapi32():
    try:
        return ctypes.WinDLL("advapi32", use_last_error=True)
    except OSError as exc:
        raise JobError(
            JobErrorKind.WORKER_UNREACHABLE,
            f"Windows AppContainer SID APIs are unavailable: {exc}",
            cause=exc,
        ) from exc


@dataclass
class AppContainerIdentity:
    sid_handle: int
    sid_text: str

    def close(self) -> None:
        if self.sid_handle:
            advapi32 = _advapi32()
            free_sid = advapi32.FreeSid
            free_sid.argtypes = [ctypes.c_void_p]
            free_sid.restype = ctypes.c_void_p
            free_sid(self.sid_handle)
            self.sid_handle = 0


def ensure_appcontainer_profile(profile_name: str) -> AppContainerIdentity:
    """Create the persistent profile once or derive the SID of its existing profile."""
    if os.name != "nt":
        raise JobError(
            JobErrorKind.WORKER_UNREACHABLE,
            "sandbox unavailable on this platform: Location build scripts require Windows AppContainer.",
        )
    userenv = _userenv()
    kernel32 = _kernel32()
    advapi32 = _advapi32()
    create = userenv.CreateAppContainerProfile
    create.argtypes = [
        wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.LPCWSTR,
        ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(ctypes.c_void_p),
    ]
    create.restype = ctypes.c_long
    derive = userenv.DeriveAppContainerSidFromAppContainerName
    derive.argtypes = [wintypes.LPCWSTR, ctypes.POINTER(ctypes.c_void_p)]
    derive.restype = ctypes.c_long
    convert = advapi32.ConvertSidToStringSidW
    convert.argtypes = [ctypes.c_void_p, ctypes.POINTER(wintypes.LPWSTR)]
    convert.restype = wintypes.BOOL
    free_sid = advapi32.FreeSid
    free_sid.argtypes = [ctypes.c_void_p]
    free_sid.restype = ctypes.c_void_p
    local_free = kernel32.LocalFree
    local_free.argtypes = [ctypes.c_void_p]
    local_free.restype = ctypes.c_void_p

    sid = ctypes.c_void_p()
    result = create(
        profile_name,
        f"Shotwright Location build profile {profile_name}",
        "Persistent low-privilege sandbox for Shotwright Blender structure scripts.",
        None, 0, ctypes.byref(sid),
    )
    # HRESULT_FROM_WIN32(ERROR_ALREADY_EXISTS) is the expected persistent-profile path.
    if result & 0xFFFFFFFF == 0x800700B7:
        sid = ctypes.c_void_p()
        result = derive(profile_name, ctypes.byref(sid))
    if result < 0 or not sid.value:
        raise JobError(
            JobErrorKind.WORKER_UNREACHABLE,
            f"could not create or resolve AppContainer profile {profile_name!r} (HRESULT 0x{result & 0xFFFFFFFF:08x}).",
        )
    text = wintypes.LPWSTR()
    try:
        if not convert(sid, ctypes.byref(text)):
            raise _win_error("ConvertSidToStringSidW")
        return AppContainerIdentity(int(sid.value), text.value)
    except Exception:
        free_sid(sid)
        raise
    finally:
        if text:
            local_free(ctypes.cast(text, ctypes.c_void_p))


def check_blender_appcontainer_readiness(blender_exe: Path) -> None:
    """Read-only check that the configured Blender directory grants AppContainer RX."""
    if os.name != "nt":
        raise JobError(
            JobErrorKind.WORKER_UNREACHABLE,
            "sandbox unavailable on this platform: Location build scripts require Windows AppContainer.",
        )
    if not blender_exe.is_file():
        raise JobError(JobErrorKind.WORKER_UNREACHABLE, f"Blender executable is unavailable: {blender_exe}")
    blender_dir = blender_exe.parent
    try:
        checked = subprocess.run(
            ["icacls", str(blender_dir)], capture_output=True, text=True,
            timeout=5.0, check=False, shell=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise JobError(
            JobErrorKind.WORKER_UNREACHABLE,
            f"could not inspect AppContainer read access on Blender directory {blender_dir}: {exc}",
            cause=exc,
        ) from exc
    if checked.returncode != 0:
        detail = (checked.stderr or checked.stdout).strip()
        raise JobError(
            JobErrorKind.WORKER_UNREACHABLE,
            f"could not inspect AppContainer read access on Blender directory {blender_dir}: {detail}",
        )
    if not re.search(r"(?:S-1-15-2-1|ALL APPLICATION PACKAGES):[^\r\n]*\(RX\)", checked.stdout, re.I):
        command = f'icacls "{blender_dir}" /grant *S-1-15-2-1:(OI)(CI)(RX)'
        raise JobError(
            JobErrorKind.WORKER_UNREACHABLE,
            f"Blender directory {blender_dir} is not readable by AppContainers. "
            f"Run this one-time command from an elevated terminal: {command}",
        )


def _remove_profile_reparse(path: Path) -> None:
    """Remove only a reparse entry itself, never the target it points to."""
    info = path.lstat()
    attributes = getattr(info, "st_file_attributes", 0)
    reparse = (
        stat.S_ISLNK(info.st_mode)
        or bool(attributes & 0x400)
        or bool(getattr(info, "st_reparse_tag", 0))
    )
    if not reparse:
        raise ValueError(f"profile path is no longer a reparse entry: {path}")
    is_directory = stat.S_ISDIR(info.st_mode) or bool(attributes & 0x10)
    if is_directory:
        # Remove the link entry without resolving or traversing its target.
        os.rmdir(path)
    else:
        os.unlink(path)


def _is_reparse_entry(path: Path, info: os.stat_result) -> bool:
    attributes = getattr(info, "st_file_attributes", 0)
    return (
        is_symlink_or_junction(path)
        or stat.S_ISLNK(info.st_mode)
        or bool(attributes & 0x400)
        or bool(getattr(info, "st_reparse_tag", 0))
    )


def _profile_candidate(root: ProjectRoot, relative: str) -> Path:
    parts = relative.split("/")
    parent = root.path if len(parts) == 1 else root.resolve("/".join(parts[:-1]))
    return parent / parts[-1]


def _profile_child_name(name: str) -> str:
    """Validate an enumerated leaf without imposing ProjectRoot's caller-name rules."""
    if (not name or name in {".", ".."} or "\x00" in name or "/" in name or "\\" in name
            or (os.name == "nt" and ":" in name)):
        raise ValueError(f"invalid enumerated AppContainer profile entry name: {name!r}")
    return name


def _remove_profile_file_at(parent: Path, name: str) -> None:
    """Unlink a real directory entry without resolving its leaf name."""
    candidate = parent / _profile_child_name(name)
    try:
        info = candidate.lstat()
    except FileNotFoundError:
        return
    if _is_reparse_entry(candidate, info):
        raise ValueError(f"refusing to follow reparse entry while removing profile file: {name}")
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"profile file entry is not a regular file: {name}")
    last_error: PermissionError | None = None
    for attempt_delay in (0.0, *_CACHE_RETRY_DELAYS):
        if attempt_delay > 0:
            time.sleep(attempt_delay)
        try:
            candidate.unlink()
            return
        except FileNotFoundError:
            return
        except PermissionError as original_error:
            last_error = original_error
            try:
                current = candidate.lstat()
            except FileNotFoundError:
                return
            if _is_reparse_entry(candidate, current) or not stat.S_ISREG(current.st_mode):
                raise ValueError(f"refusing to modify non-regular profile cache entry: {name}") from original_error
            readonly = bool(getattr(current, "st_file_attributes", 0) & 0x1) or not bool(
                current.st_mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH)
            )
            if current.st_nlink == 1 and readonly and (current.st_dev, current.st_ino) == (info.st_dev, info.st_ino):
                try:
                    os.chmod(candidate, current.st_mode | stat.S_IWRITE)
                    candidate.unlink()
                    return
                except FileNotFoundError:
                    return
                except PermissionError as chmod_error:
                    last_error = chmod_error
            if not _is_locked_file_error(last_error):
                raise last_error
    assert last_error is not None
    _record_cache_warning(
        f"Left locked AppContainer profile cache file {name!r} after sandboxed process exit: {last_error}"
    )


def _remove_profile_directory_at(parent: Path, name: str) -> None:
    """Remove an empty real directory without resolving its leaf name."""
    candidate = parent / _profile_child_name(name)
    try:
        info = candidate.lstat()
    except FileNotFoundError:
        return
    if _is_reparse_entry(candidate, info):
        raise ValueError(f"refusing to follow reparse entry while removing profile directory: {name}")
    if not stat.S_ISDIR(info.st_mode):
        raise ValueError(f"profile directory entry is not a directory: {name}")
    last_error: OSError | None = None
    for attempt_delay in (0.0, *_CACHE_RETRY_DELAYS):
        if attempt_delay > 0:
            time.sleep(attempt_delay)
        try:
            candidate.rmdir()
            return
        except FileNotFoundError:
            return
        except OSError as original_error:
            last_error = original_error
            winerror = getattr(original_error, "winerror", None)
            if winerror == _WIN32_DIR_NOT_EMPTY or original_error.errno == errno.ENOTEMPTY:
                _record_cache_warning(
                    f"Left non-empty AppContainer profile cache directory {name!r} containing a locked cache file: {original_error}"
                )
                return
            if not isinstance(original_error, PermissionError):
                raise
            try:
                current = candidate.lstat()
            except FileNotFoundError:
                return
            if _is_reparse_entry(candidate, current) or not stat.S_ISDIR(current.st_mode):
                raise ValueError(f"refusing to modify non-directory profile cache entry: {name}") from original_error
            readonly = bool(getattr(current, "st_file_attributes", 0) & 0x1)
            if readonly and (current.st_dev, current.st_ino) == (info.st_dev, info.st_ino):
                try:
                    os.chmod(candidate, current.st_mode | stat.S_IWRITE)
                    candidate.rmdir()
                    return
                except FileNotFoundError:
                    return
                except OSError as chmod_error:
                    last_error = chmod_error
            if not _is_locked_file_error(last_error):
                raise last_error
    assert last_error is not None
    _record_cache_warning(
        f"Left locked AppContainer profile cache directory {name!r} after sandboxed process exit: {last_error}"
    )


def _remove_profile_file(root: ProjectRoot, relative: str) -> None:
    """Unlink one contained file, clearing read-only only for a regular single link."""
    candidate = _profile_candidate(root, relative)
    initial = candidate.lstat()
    if _is_reparse_entry(candidate, initial):
        raise ValueError(f"refusing to follow reparse entry while removing profile file: {relative}")
    root.resolve(relative)  # containment check; operate on the lexical leaf without following it.
    try:
        candidate.unlink()
        return
    except PermissionError as original_error:
        info = candidate.lstat()
        readonly = bool(getattr(info, "st_file_attributes", 0) & 0x1) or not bool(
            info.st_mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH)
        )
        if (
            _is_reparse_entry(candidate, info)
            or not stat.S_ISREG(info.st_mode)
            or info.st_nlink != 1
            or not readonly
        ):
            raise original_error

        # Re-resolve and re-check immediately before changing attributes. Never chmod a
        # link, reparse entry, or multiply-linked file: another name may be a real input.
        current = candidate.lstat()
        if (
            _is_reparse_entry(candidate, current)
            or not stat.S_ISREG(current.st_mode)
            or current.st_nlink != 1
            or (current.st_dev, current.st_ino) != (info.st_dev, info.st_ino)
        ):
            raise original_error
        root.resolve(relative)
        after_resolve = candidate.lstat()
        if (
            _is_reparse_entry(candidate, after_resolve)
            or not stat.S_ISREG(after_resolve.st_mode)
            or after_resolve.st_nlink != 1
            or (after_resolve.st_dev, after_resolve.st_ino) != (current.st_dev, current.st_ino)
        ):
            raise original_error
        os.chmod(candidate, after_resolve.st_mode | stat.S_IWRITE)
        candidate.unlink()


def _remove_profile_directory(root: ProjectRoot, relative: str) -> None:
    """Remove an empty contained directory, clearing only its read-only DOS flag."""
    candidate = _profile_candidate(root, relative)
    initial = candidate.lstat()
    if _is_reparse_entry(candidate, initial):
        raise ValueError(f"refusing to follow reparse entry while removing profile directory: {relative}")
    root.resolve(relative)  # containment check; rmdir does not traverse the leaf entry.
    try:
        candidate.rmdir()
        return
    except PermissionError as original_error:
        info = candidate.lstat()
        readonly = bool(getattr(info, "st_file_attributes", 0) & 0x1)
        if _is_reparse_entry(candidate, info) or not stat.S_ISDIR(info.st_mode) or not readonly:
            raise original_error
        current = candidate.lstat()
        if (
            _is_reparse_entry(candidate, current)
            or not stat.S_ISDIR(current.st_mode)
            or (current.st_dev, current.st_ino) != (info.st_dev, info.st_ino)
        ):
            raise original_error
        root.resolve(relative)
        after_resolve = candidate.lstat()
        if (
            _is_reparse_entry(candidate, after_resolve)
            or not stat.S_ISDIR(after_resolve.st_mode)
            or (after_resolve.st_dev, after_resolve.st_ino) != (current.st_dev, current.st_ino)
        ):
            raise original_error
        os.chmod(candidate, after_resolve.st_mode | stat.S_IWRITE)
        candidate.rmdir()


def _ensure_profile_directory(root: ProjectRoot, relative: str) -> Path:
    """Repair file/reparse cache path components below an AppContainer profile root."""
    parts = relative.split("/")
    for index, part in enumerate(parts):
        current_relative = "/".join(parts[:index + 1])
        parent = root.path if index == 0 else root.resolve("/".join(parts[:index]))
        candidate = parent / part
        if is_symlink_or_junction(candidate):
            _remove_profile_reparse(candidate)
        else:
            try:
                info = candidate.lstat()
            except FileNotFoundError:
                info = None
            if info is not None and _is_reparse_entry(candidate, info):
                raise ValueError(f"unsupported reparse point in AppContainer profile cache: {candidate}")
            if info is not None and not stat.S_ISDIR(info.st_mode):
                if not stat.S_ISREG(info.st_mode):
                    raise ValueError(f"profile cache component is not a regular file or directory: {candidate}")
                _remove_profile_file(root, current_relative)
            elif info is not None:
                root.resolve(current_relative)
        created = root.make_dir(current_relative)
        expected = parent / part
        if os.path.normcase(str(created)) != os.path.normcase(str(expected)):
            raise ValueError(f"profile cache path is redirected by a reparse point: {expected}")
    return root.resolve(relative)


def _clear_profile_cache(root: ProjectRoot, relative: str) -> None:
    """Clear cache contents without following links or leaving the profile root."""
    parent_relative, _, leaf_name = relative.rpartition("/")
    parent = root.resolve(parent_relative) if parent_relative else root.path
    if os.name == "nt":
        # Prefix the contained, absolute parent once, before enumeration. Keep the
        # prefix through every lstat, chmod and deletion so Win32 cannot strip a
        # trailing dot or space and accidentally address a different entry.
        path = str(parent)
        parent = Path("\\\\?\\UNC\\" + path[2:] if path.startswith("\\\\") else "\\\\?\\" + path)
    cache = parent / _profile_child_name(leaf_name)
    pending = [(cache, False)]
    while pending:
        current, visited = pending.pop()
        if is_symlink_or_junction(current):
            _remove_profile_reparse(current)
            continue
        # A failed lookup of an enumerated name must fail the whole cleanup.
        try:
            info = current.lstat()
        except FileNotFoundError:
            continue
        if _is_reparse_entry(current, info):
            raise ValueError(f"unsupported reparse point in AppContainer profile cache: {current}")
        if stat.S_ISDIR(info.st_mode):
            if visited:
                if current != cache:
                    _remove_profile_directory_at(current.parent, current.name)
                continue
            pending.append((current, True))
            for child in current.iterdir():
                pending.append((current / _profile_child_name(child.name), False))
        else:
            if not stat.S_ISREG(info.st_mode):
                raise ValueError(f"profile cache entry is not a regular file or directory: {current}")
            _remove_profile_file_at(current.parent, current.name)


def prepare_profile_caches(profile_name: str) -> Path:
    """Repair old profile cache paths and clear stale, persistent cache contents.

    New Location workers use per-phase caches inside their cleaned staging folders.
    Clearing the profile's NVIDIA subtree also removes residue left by a prior author
    script or an interrupted build. Path repair is rooted at the profile itself, so a
    malformed cache cannot cause cleanup to alter sibling packages or its target.
    """
    local_app_data = os.environ.get("LOCALAPPDATA")
    if not local_app_data:
        raise JobError(JobErrorKind.WORKER_UNREACHABLE, "LOCALAPPDATA is unavailable for the AppContainer profile.")
    try:
        local_root = ProjectRoot(local_app_data)
        packages_path = local_root.path / "Packages"
        if is_symlink_or_junction(packages_path):
            raise ValueError(
                "LOCALAPPDATA/Packages is a reparse point; refusing to repair above the profile"
            )
        if not packages_path.is_dir():
            raise ValueError("LOCALAPPDATA/Packages is missing or is not a regular directory")

        packages_root = ProjectRoot(packages_path)
        profile_path = packages_root.resolve(profile_name)
        profile_entry = packages_root.path / profile_name
        if is_symlink_or_junction(profile_entry):
            raise ValueError(
                "AppContainer profile directory is a reparse point; refusing to repair above the profile"
            )
        if not profile_path.is_dir():
            raise ValueError("AppContainer profile directory is missing or is not a regular directory")

        root = ProjectRoot(profile_path)
        ac_relative = "AC"
        _ensure_profile_directory(root, ac_relative)
        # The AppContainer SID has persistent write access to all of AC, not just its
        # NVIDIA subtree. Clear the whole author-writable profile before and after a
        # run so state cannot accumulate on the profile volume.
        _clear_profile_cache(root, ac_relative)
        nvidia_relative = "AC/NVIDIA"
        _ensure_profile_directory(root, nvidia_relative)
        for name in ("OptixCache", "ComputeCache"):
            cache_path = _ensure_profile_directory(root, f"{nvidia_relative}/{name}")
        return cache_path
    except (OSError, ValueError) as exc:
        raise JobError(
            JobErrorKind.WORKER_UNREACHABLE,
            f"could not repair or clear AppContainer profile caches: {exc}",
            cause=exc,
        ) from exc


def grant_run_access(path: Path, sid: str, *, writable: bool) -> None:
    """Grant access to a host-created, not-yet-sandbox-written directory.

    Callers must grant only fresh directories they created for this phase. In
    particular, never call this for an author-controlled directory after the author
    process has run.
    """
    if is_symlink_or_junction(path) or not path.is_dir():
        raise JobError(
            JobErrorKind.INVALID_MANIFEST,
            f"AppContainer grants require a host-created regular directory: {path}",
        )
    permission = "M" if writable else "RX"
    try:
        checked = subprocess.run(
            ["icacls", str(path), "/grant", f"*{sid}:(OI)(CI)({permission})"],
            capture_output=True, text=True, timeout=10.0, check=False, shell=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise JobError(
            JobErrorKind.WORKER_UNREACHABLE,
            f"could not grant AppContainer {permission} access to the per-run temporary directory {path}: {exc}",
            cause=exc,
        ) from exc
    if checked.returncode != 0:
        detail = (checked.stderr or checked.stdout).strip()
        raise JobError(
            JobErrorKind.WORKER_UNREACHABLE,
            f"could not grant AppContainer {permission} access to the per-run temporary directory {path}: {detail}",
        )


@dataclass
class AppContainerProcess:
    """Popen-like wait surface backed by CreateProcessW and ChildProcessJob."""

    process_handle: int
    job: ChildProcessJob
    _kernel32: object
    returncode: int | None = None
    _closed: bool = False
    _close_requested: bool = False

    def _close_process_handle(self) -> None:
        if self.process_handle:
            self._kernel32.CloseHandle(self.process_handle)
            self.process_handle = 0

    def poll(self) -> int | None:
        if self.returncode is not None:
            return self.returncode
        code = wintypes.DWORD()
        get_code = self._kernel32.GetExitCodeProcess
        get_code.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        get_code.restype = wintypes.BOOL
        if not get_code(self.process_handle, ctypes.byref(code)):
            raise _win_error("GetExitCodeProcess")
        if code.value != _STILL_ACTIVE:
            self.returncode = int(code.value)
            self.close_job()
            if self._close_requested:
                self._close_process_handle()
        return self.returncode

    def wait(self, timeout: float | None = None) -> int:
        if self.returncode is not None:
            return self.returncode
        if timeout is not None and timeout < 0:
            raise ValueError("timeout must be nonnegative")
        milliseconds = _INFINITE if timeout is None else min(0xFFFFFFFE, int(timeout * 1000))
        result = self._kernel32.WaitForSingleObject(self.process_handle, milliseconds)
        if result == _WAIT_TIMEOUT:
            raise subprocess.TimeoutExpired("AppContainer Blender", timeout)
        if result != _WAIT_OBJECT_0:
            raise _win_error("WaitForSingleObject")
        code = self.poll()
        if code is None:
            raise _win_error("GetExitCodeProcess")
        # poll() normally releases this handle when _close_requested is set. Keep
        # wait() independently correct if another path cached returncode while the
        # handle was retained after close(). The helper is idempotent.
        if self._close_requested:
            self._close_process_handle()
        return code

    def communicate(self, timeout: float | None = None) -> tuple[bytes, bytes]:
        self.wait(timeout)
        return b"", b""

    def terminate(self) -> None:
        if self.poll() is None:
            if not self._closed:
                self.job.terminate(1)
            else:
                terminate_process = self._kernel32.TerminateProcess
                terminate_process.argtypes = [wintypes.HANDLE, wintypes.UINT]
                terminate_process.restype = wintypes.BOOL
                if not terminate_process(self.process_handle, 1) and self.poll() is None:
                    raise _win_error("TerminateProcess")

    def kill(self) -> None:
        self.terminate()

    def close_job(self) -> None:
        if not self._closed:
            self._closed = True
            self.job.close()

    def close(self) -> None:
        if self.poll() is None:
            # Closing the kill-on-close Job asks Windows to stop the process, but
            # keep the process handle so retained worker control can poll/kill it.
            self._close_requested = True
            self.close_job()
            return
        self.close_job()
        self._close_process_handle()


def launch_appcontainer_process(
    argv: list[str],
    *,
    profile_sid: int,
    cwd: Path,
    environment: Mapping[str, str],
    stdout_path: Path,
    stderr_path: Path,
) -> AppContainerProcess:
    """Launch with no capabilities; attach to kill-on-close Job Object before resume."""
    if os.name != "nt":
        raise JobError(
            JobErrorKind.WORKER_UNREACHABLE,
            "sandbox unavailable on this platform: Location build scripts require Windows AppContainer.",
        )
    kernel32 = _kernel32()
    kernel32.CreateFileW.argtypes = [
        wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
        wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE,
    ]
    kernel32.CreateFileW.restype = wintypes.HANDLE
    kernel32.SetHandleInformation.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD]
    kernel32.SetHandleInformation.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL
    kernel32.InitializeProcThreadAttributeList.argtypes = [
        ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD, ctypes.POINTER(ctypes.c_size_t),
    ]
    kernel32.InitializeProcThreadAttributeList.restype = wintypes.BOOL
    kernel32.UpdateProcThreadAttribute.argtypes = [
        ctypes.c_void_p, wintypes.DWORD, ctypes.c_size_t, ctypes.c_void_p,
        ctypes.c_size_t, ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t),
    ]
    kernel32.UpdateProcThreadAttribute.restype = wintypes.BOOL
    kernel32.DeleteProcThreadAttributeList.argtypes = [ctypes.c_void_p]
    kernel32.DeleteProcThreadAttributeList.restype = None
    kernel32.CreateProcessW.argtypes = [
        wintypes.LPCWSTR, wintypes.LPWSTR, ctypes.c_void_p, ctypes.c_void_p,
        wintypes.BOOL, wintypes.DWORD, ctypes.c_void_p, wintypes.LPCWSTR,
        ctypes.c_void_p, ctypes.POINTER(_ProcessInformation),
    ]
    kernel32.CreateProcessW.restype = wintypes.BOOL
    kernel32.ResumeThread.argtypes = [wintypes.HANDLE]
    kernel32.ResumeThread.restype = wintypes.DWORD
    kernel32.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
    kernel32.TerminateProcess.restype = wintypes.BOOL

    security_attributes = _SecurityAttributes(
        ctypes.sizeof(_SecurityAttributes), ctypes.c_void_p(), True,
    )
    stdin_handle = kernel32.CreateFileW(
        "NUL", _GENERIC_READ, _FILE_SHARE_READ | _FILE_SHARE_WRITE,
        ctypes.byref(security_attributes), _OPEN_EXISTING, _FILE_ATTRIBUTE_NORMAL, None,
    )
    if stdin_handle == wintypes.HANDLE(-1).value:
        raise _win_error("CreateFileW(stdin NUL)")
    out_handle = kernel32.CreateFileW(
        str(stdout_path), _GENERIC_WRITE, _FILE_SHARE_READ, ctypes.byref(security_attributes),
        _CREATE_ALWAYS, _FILE_ATTRIBUTE_NORMAL, None,
    )
    if out_handle == wintypes.HANDLE(-1).value:
        kernel32.CloseHandle(stdin_handle)
        raise _win_error("CreateFileW(stdout)")
    err_handle = kernel32.CreateFileW(
        str(stderr_path), _GENERIC_WRITE, _FILE_SHARE_READ, ctypes.byref(security_attributes),
        _CREATE_ALWAYS, _FILE_ATTRIBUTE_NORMAL, None,
    )
    if err_handle == wintypes.HANDLE(-1).value:
        kernel32.CloseHandle(stdin_handle)
        kernel32.CloseHandle(out_handle)
        raise _win_error("CreateFileW(stderr)")
    if not kernel32.SetHandleInformation(out_handle, _HANDLE_FLAG_INHERIT, _HANDLE_FLAG_INHERIT):
        kernel32.CloseHandle(stdin_handle)
        kernel32.CloseHandle(out_handle)
        kernel32.CloseHandle(err_handle)
        raise _win_error("SetHandleInformation(stdout)")
    if not kernel32.SetHandleInformation(err_handle, _HANDLE_FLAG_INHERIT, _HANDLE_FLAG_INHERIT):
        kernel32.CloseHandle(stdin_handle)
        kernel32.CloseHandle(out_handle)
        kernel32.CloseHandle(err_handle)
        raise _win_error("SetHandleInformation(stderr)")

    required_size = ctypes.c_size_t()
    kernel32.InitializeProcThreadAttributeList(None, 2, 0, ctypes.byref(required_size))
    attribute_list = ctypes.create_string_buffer(required_size.value)
    attribute_ptr = ctypes.cast(attribute_list, ctypes.c_void_p)
    if not kernel32.InitializeProcThreadAttributeList(attribute_ptr, 2, 0, ctypes.byref(required_size)):
        kernel32.CloseHandle(stdin_handle)
        kernel32.CloseHandle(out_handle)
        kernel32.CloseHandle(err_handle)
        raise _win_error("InitializeProcThreadAttributeList")
    capabilities = _SecurityCapabilities(profile_sid, None, 0, 0)
    if not kernel32.UpdateProcThreadAttribute(
        attribute_ptr, 0, _SECURITY_CAPABILITIES_ATTRIBUTE,
        ctypes.byref(capabilities), ctypes.sizeof(capabilities), None, None,
    ):
        kernel32.DeleteProcThreadAttributeList(attribute_ptr)
        kernel32.CloseHandle(stdin_handle)
        kernel32.CloseHandle(out_handle)
        kernel32.CloseHandle(err_handle)
        raise _win_error("UpdateProcThreadAttribute(SECURITY_CAPABILITIES)")

    inherited_handles = (wintypes.HANDLE * 3)(stdin_handle, out_handle, err_handle)
    if not kernel32.UpdateProcThreadAttribute(
        attribute_ptr, 0, _HANDLE_LIST_ATTRIBUTE,
        ctypes.cast(inherited_handles, ctypes.c_void_p), ctypes.sizeof(inherited_handles), None, None,
    ):
        kernel32.DeleteProcThreadAttributeList(attribute_ptr)
        kernel32.CloseHandle(stdin_handle)
        kernel32.CloseHandle(out_handle)
        kernel32.CloseHandle(err_handle)
        raise _win_error("UpdateProcThreadAttribute(HANDLE_LIST)")

    startup = _StartupInfoEx()
    startup.StartupInfo.cb = ctypes.sizeof(_StartupInfoEx)
    startup.StartupInfo.dwFlags = _STARTF_USESTDHANDLES
    startup.StartupInfo.hStdInput = stdin_handle
    startup.StartupInfo.hStdOutput = out_handle
    startup.StartupInfo.hStdError = err_handle
    startup.lpAttributeList = attribute_ptr
    process_info = _ProcessInformation()
    env_text = "\0".join(f"{key}={value}" for key, value in sorted(environment.items(), key=lambda pair: pair[0].casefold())) + "\0\0"
    env_block = ctypes.create_unicode_buffer(env_text)
    command_line = ctypes.create_unicode_buffer(subprocess.list2cmdline(argv))
    job: ChildProcessJob | None = None
    created = False
    try:
        if not kernel32.CreateProcessW(
            str(Path(argv[0])), command_line, None, None, True,
            _EXTENDED_STARTUPINFO_PRESENT | _CREATE_UNICODE_ENVIRONMENT | _CREATE_SUSPENDED | _CREATE_NO_WINDOW,
            ctypes.cast(env_block, ctypes.c_void_p), str(cwd), ctypes.byref(startup),
            ctypes.byref(process_info),
        ):
            raise _win_error("CreateProcessW(AppContainer)")
        created = True
        job = ChildProcessJob()
        job.assign(process_info.hProcess)
        if kernel32.ResumeThread(process_info.hThread) == 0xFFFFFFFF:
            raise _win_error("ResumeThread")
        return AppContainerProcess(int(process_info.hProcess), job, kernel32)
    except Exception:
        if created:
            kernel32.TerminateProcess(process_info.hProcess, 1)
            kernel32.WaitForSingleObject(process_info.hProcess, 5000)
        if job is not None:
            job.close()
        if created:
            kernel32.CloseHandle(process_info.hProcess)
        raise
    finally:
        kernel32.DeleteProcThreadAttributeList(attribute_ptr)
        kernel32.CloseHandle(stdin_handle)
        kernel32.CloseHandle(out_handle)
        kernel32.CloseHandle(err_handle)
        if created:
            kernel32.CloseHandle(process_info.hThread)


class _SecurityAttributes(ctypes.Structure):
    _fields_ = [
        ("nLength", wintypes.DWORD),
        ("lpSecurityDescriptor", ctypes.c_void_p),
        ("bInheritHandle", wintypes.BOOL),
    ]
