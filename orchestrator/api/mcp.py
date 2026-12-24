"""Stdio MCP adapter over a running orchestrator server.

A pure client of ``orchestrator.api.app.serve``: tools are discovered from the server's
``GET /tool-manifest`` and each call is one loopback HTTP request carrying the loopback
token. It builds no app, job runner or store, so it cannot start a second job runner
beside the server's. See ``MCP_CONTRACT.md``.
"""

from __future__ import annotations

import argparse
import base64
import binascii
import errno
import functools
import http.client
import importlib.metadata
import importlib.resources
import json
import logging
import os
import re
import secrets
import shlex
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, NoReturn, Protocol
from urllib.parse import quote, urlencode, urlsplit

import psutil

from orchestrator.adapters.worker_supervision import kill_process_tree
from orchestrator.jobs.process_lifetime import (
    AI_SESSION_ID_ENV,
    JOBS_OUTLIVE_AI_SESSION_ENV,
    ChildProcessJob,
    is_popen_process,
    process_in_any_job,
    read_available_pipe,
)
from orchestrator.platform.containment import ContainmentError, ensure_root_directory
from orchestrator.platform.loopback_token import (
    INVALID_TOKEN_MESSAGE, TOKEN_ENV, TokenError, is_valid_token, read_token, redact,
)
from orchestrator.platform.settings import (
    INSTANCE_ID_ENV,
    Settings,
    SettingsError,
    default_settings_dir,
    resolve_settings,
)
from orchestrator.platform.worker_env import scrub_worker_environment

TOOL_PREFIX = "pipeline_"
_FRESH_SETUP_STATUS_HEADER = "X-Shotwright-Fresh-Readiness"
_REFRESH_SETUP_OPERATION_HEADER = "X-Shotwright-Refresh-Operation"
_EXPECTED_SETTINGS_HEADER = "X-Shotwright-Expected-Settings-File"
_EXPECTED_PROJECT_ROOT_HEADER = "X-Shotwright-Expected-Project-Root"
_SETTINGS_CHANGED_HEADER = "X-Shotwright-Settings-Changed"
#: Newest first; the first entry is what a client asking for an unknown version gets.
SUPPORTED_PROTOCOL_VERSIONS: tuple[str, ...] = (
    "2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05",
)

_DEFAULT_TIMEOUT_SECONDS = 120.0
_LONG_OPERATION_TIMEOUT_SECONDS = 600.0
_STARTUP_TIMEOUT_SECONDS = 30.0
_LOOPBACK_CONNECT_TIMEOUT_SECONDS = 0.1
_HEALTH_PROBE_TIMEOUT_SECONDS = 2.0
_MANIFEST_PROBE_TIMEOUT_SECONDS = 15.0
_STARTUP_POLL_INTERVAL_SECONDS = 0.05
_CHILD_STOP_TIMEOUT_SECONDS = 5.0
_PATH_SEGMENT_RESERVED_NAMES = frozenset(
    {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"}
    | {f"COM{number}" for number in range(10)}
    | {f"LPT{number}" for number in range(10)}
    | {f"COM{digit}" for digit in "¹²³"}
    | {f"LPT{digit}" for digit in "¹²³"}
)
_PATH_SEGMENT_INVALID_CHARS = frozenset('<>:"/\\|?*') | {chr(code) for code in range(32)}
_PATH_SEGMENT_SHORT_NAME = re.compile(r"~\d")
_LONG_SYNCHRONOUS_PATHS = (
    ("POST", "/projects/{project_id}/assets/acquire"),
    ("POST", "/projects/{project_id}/assets/freesound/acquire"),
    ("POST", "/projects/{project_id}/episodes/{episode_id}/shots/{shot_id}/masters/register"),
)


def _path_segment_problem(segment: str) -> str | None:
    """Return why a routed value is not a safe, single filesystem segment."""
    if segment in {"", ".", ".."}:
        return "must be one non-empty path segment other than '.' or '..'"
    if any(character in _PATH_SEGMENT_INVALID_CHARS for character in segment):
        return "must not contain a separator, control character, or Windows-invalid path character"
    if segment != segment.rstrip(" ."):
        return "must not end in a dot or space"
    if segment.split(".", 1)[0].upper() in _PATH_SEGMENT_RESERVED_NAMES:
        return "must not be a reserved Windows device name"
    if _PATH_SEGMENT_SHORT_NAME.search(segment):
        return "must not use a Windows 8.3 short-name alias"
    return None


def _path_template_matches(template: str, path: str) -> bool:
    template_parts = template.strip("/").split("/")
    path_parts = path.strip("/").split("/")
    return len(template_parts) == len(path_parts) and all(
        expected.startswith("{") and expected.endswith("}") or expected == actual
        for expected, actual in zip(template_parts, path_parts)
    )


def _is_timeout_error(error: BaseException) -> bool:
    current: Any = error
    while True:
        if isinstance(current, (TimeoutError, socket.timeout)):
            return True
        if isinstance(current, urllib.error.URLError):
            reason = current.reason
            if isinstance(reason, str):
                return "timed out" in reason.lower() or "timeout" in reason.lower()
            current = reason
            continue
        return False


def _is_connection_lost_error(error: BaseException) -> bool:
    current: Any = error
    while current is not None:
        if isinstance(
            current,
            (
                ConnectionRefusedError,
                ConnectionResetError,
                ConnectionAbortedError,
                BrokenPipeError,
                http.client.RemoteDisconnected,
            ),
        ):
            return True
        if isinstance(current, urllib.error.URLError):
            reason = current.reason
            if isinstance(reason, str):
                lower = reason.lower()
                return (
                    "connection refused" in lower
                    or "connection reset" in lower
                    or "actively refused" in lower
                    or "remote end closed" in lower
                )
            current = reason
            continue
        return False
    return False


def _is_connection_refused_before_dispatch(error: BaseException) -> bool:
    """Return true only when the TCP connection was refused before HTTP dispatch."""
    current: Any = error
    visited: set[int] = set()
    while current is not None and id(current) not in visited:
        visited.add(id(current))
        if isinstance(current, ConnectionRefusedError):
            return True
        if isinstance(current, OSError) and current.errno == errno.ECONNREFUSED:
            return True
        if isinstance(current, urllib.error.URLError):
            reason = current.reason
            if isinstance(reason, str):
                lower = reason.lower()
                return "connection refused" in lower or "actively refused" in lower
            current = reason
            continue
        # Inspect the actual transport cause. A reset during a retry can have an
        # earlier refusal in its exception context, which says nothing about this call.
        if isinstance(current, ConnectionLostError):
            current = current.__cause__
            continue
        return False
    return False


def _ambiguous_mutation_read_tool(operation_name: str | None, *, asynchronous: bool) -> str:
    """Suggest where to inspect a mutation whose response was lost."""
    if asynchronous:
        return "pipeline_report_jobs"
    read_tools = {
        "record_review": "pipeline_list_reviews",
        "approve_cut": "pipeline_list_reviews",
        "approve_shot": "pipeline_list_reviews",
        "approve_framing": "pipeline_list_reviews",
        "acquire_asset": "pipeline_asset_browser",
        "acquire_freesound_sound": "pipeline_asset_browser",
        "create_project": "pipeline_list_projects",
        "export": "pipeline_report_jobs",
        "generate_media": "pipeline_report_jobs",
        "cancel_job": "pipeline_report_jobs",
        "reconcile_jobs": "pipeline_report_jobs",
    }
    return read_tools.get(operation_name or "", "the corresponding read tool")


_PROBE_MAX_BYTES = 2 * 1024 * 1024
_PROBE_CHUNK_BYTES = 16 * 1024
_LOG_TAIL_MAX_BYTES = 64 * 1024
# Control messages ("started <pid> <create time>", "exited <code>") go to the bootstrap's
# own stdout, a pipe private to this launch. The server writes to stderr, the shared log.
_WINDOWS_AUTOSTART_BOOTSTRAP = (
    "import ctypes, msvcrt, os, subprocess, sys, time\n"
    "from ctypes import wintypes\n"
    "gate = sys.stdin.buffer.read(2)\n"
    "if len(gate) != 2 or gate[0] != 1: raise SystemExit(125)\n"
    "def report(line):\n"
    "    try:\n"
    "        sys.stdout.buffer.write((line + '\\n').encode('ascii'))\n"
    "        sys.stdout.buffer.flush()\n"
    "    except OSError:\n"
    "        pass\n"
    "env = os.environ.copy()\n"
    f"env[{JOBS_OUTLIVE_AI_SESSION_ENV!r}] = 'true' if gate[1] == 1 else 'false'\n"
    "flags = getattr(subprocess, 'CREATE_NO_WINDOW', 0) | getattr(subprocess, 'CREATE_NEW_PROCESS_GROUP', 0)\n"
    "child = subprocess.Popen(sys.argv[1:], stdin=subprocess.DEVNULL, stdout=sys.stderr.buffer, "
    "stderr=subprocess.STDOUT, creationflags=flags, env=env)\n"
    "kernel = ctypes.WinDLL('kernel32', use_last_error=True)\n"
    "class FILETIME(ctypes.Structure): _fields_ = [('low', wintypes.DWORD), ('high', wintypes.DWORD)]\n"
    "created_time, exited_time, kernel_time, user_time = FILETIME(), FILETIME(), FILETIME(), FILETIME()\n"
    "get_times = kernel.GetProcessTimes\n"
    "get_times.argtypes = [wintypes.HANDLE, ctypes.POINTER(FILETIME), ctypes.POINTER(FILETIME), ctypes.POINTER(FILETIME), ctypes.POINTER(FILETIME)]\n"
    "get_times.restype = wintypes.BOOL\n"
    "if not get_times(wintypes.HANDLE(int(child._handle)), ctypes.byref(created_time), ctypes.byref(exited_time), ctypes.byref(kernel_time), ctypes.byref(user_time)): raise OSError(ctypes.get_last_error(), 'GetProcessTimes failed')\n"
    "created = ((int(created_time.high) << 32) | int(created_time.low)) / 10000000.0 - 11644473600.0\n"
    "report(f'started {child.pid} {created:.9f}')\n"
    "peek = kernel.PeekNamedPipe\n"
    "peek.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong, ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong), ctypes.c_void_p]\n"
    "peek.restype = ctypes.c_int\n"
    "stdin_handle = msvcrt.get_osfhandle(sys.stdin.fileno())\n"
    "while True:\n"
    "    exit_code = child.poll()\n"
    "    if exit_code is not None:\n"
    "        report(f'exited {exit_code}')\n"
    "        raise SystemExit(126)\n"
    "    available = ctypes.c_ulong()\n"
    "    if not peek(stdin_handle, None, 0, None, ctypes.byref(available), None):\n"
    "        try: child.terminate()\n"
    "        except OSError: pass\n"
    "        try: child.wait(timeout=2)\n"
    "        except subprocess.TimeoutExpired: child.kill(); child.wait()\n"
    "        raise SystemExit(125)\n"
    "    if available.value:\n"
    "        release = sys.stdin.buffer.read(1)\n"
    "        if release == b'\\x02': break\n"
    "        try: child.terminate()\n"
    "        except OSError: pass\n"
    "        try: child.wait(timeout=2)\n"
    "        except subprocess.TimeoutExpired: child.kill(); child.wait()\n"
    "        raise SystemExit(125)\n"
    "    time.sleep(0.025)\n"
)
_ASYNC_SUFFIX = (
    " Asynchronous: answers 202 with a job record. Jobs continue until completed or cancelled. "
    "Use pipeline_wait_for_job or pipeline_report_jobs to inspect progress, elapsed_sec, "
    "current_phase, and warnings; the AI decides whether to wait again or cancel with "
    "pipeline_cancel_job."
)
_COMPONENT_PREFIX = "#/components/schemas/"
_IMAGE_TYPES = frozenset({"image/png", "image/jpeg", "image/webp"})
_LOGGER = logging.getLogger(__name__)

_PARSE_ERROR = -32700
_INVALID_REQUEST = -32600
_METHOD_NOT_FOUND = -32601
_INVALID_PARAMS = -32602
_INTERNAL_ERROR = -32603
_RESOURCE_NOT_FOUND = -32002

RESOURCE_URI_PREFIX = "shotwright://references/"


@dataclass(frozen=True)
class HttpResponse:
    status: int
    content_type: str  # the Content-Type header, "" if absent
    body: bytes
    #: Identifies a server whose settings file changed since it started.
    settings_changed_instance: str | None = None


@dataclass(frozen=True)
class ReferenceResource:
    slug: str
    file: str
    title: str
    description: str
    schema_model: str | None = None


REFERENCE_RESOURCES: tuple[ReferenceResource, ...] = (
    ReferenceResource(
        "scene-realism",
        "scene_realism.md",
        "Scene realism",
        "Read this before building, dressing or lighting a 3D scene.",
    ),
    ReferenceResource(
        "horror-direction",
        "horror_direction.md",
        "Horror direction",
        "Read this before planning a horror scene or sequence: tension plan, viewer knowledge, "
        "escalation and scares.",
    ),
    ReferenceResource(
        "cinematography",
        "cinematography.md",
        "Cinematography",
        "Read this before framing, moving or lighting a shot or emulating a recording device.",
    ),
    ReferenceResource(
        "sound-design",
        "sound_design.md",
        "Sound design",
        "Read this before spotting, designing, mixing or revising sound.",
    ),
    ReferenceResource(
        "preview-review",
        "preview_review.md",
        "Preview review",
        "Read this before judging a preview, take or edit, or reporting on one.",
    ),
    ReferenceResource(
        "camera-profile-fields",
        "camera_profile_fields.md",
        "CameraProfile fields",
        "Read this before creating or revising a CameraProfile: field semantics, ranges, defaults, "
        "post-only vs rebuild-triggering split, and a worked PostProfile clock-overlay example.",
        schema_model="CameraProfile",
    ),
    ReferenceResource(
        "script-fields",
        "script_fields.md",
        "Script fields",
        "Read this before drafting or revising a Script: Beat directions, Script-owned "
        "Location blueprints, explicit Location reuse, patch rules, and invalidation.",
        schema_model="Script",
    ),
    ReferenceResource(
        "location-scripts",
        "location_scripts.md",
        "Location build scripts",
        "Read this before creating or revising a Location build script or building its structure.",
    ),
    ReferenceResource(
        "shot-fields",
        "shot_fields.md",
        "Shot fields",
        "Read this before proposing or revising a Shot: field semantics, AnomalySpec "
        "variants, patch merge rules, and camera_profile_version clearing.",
        schema_model="Shot",
    ),
)

_REFERENCE_NAMES = tuple(resource.slug for resource in REFERENCE_RESOURCES)


def _read_reference_text(resource: ReferenceResource) -> str:
    """Read the same packaged text used by both MCP resource and tool calls."""
    try:
        return (
            importlib.resources.files("orchestrator.api")
            / "mcp_resources"
            / resource.file
        ).read_text(encoding="utf-8")
    except (OSError, UnicodeError) as error:
        raise _RpcError(
            _INTERNAL_ERROR,
            f"cannot read packaged reference document {resource.file!r}: {error}",
        ) from error


def _read_reference_tool() -> dict[str, Any]:
    names = ", ".join(_REFERENCE_NAMES)
    return {
        "name": "read_reference",
        "description": (
            "Read a reference by name. Valid names: " + names + "."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "enum": list(_REFERENCE_NAMES),
                    "description": "The part after shotwright://references/.",
                },
            },
            "required": ["name"],
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": True},
    }


class TransportError(Exception):
    """The server could not be reached or did not answer in time."""

    #: True when the failure happened before the request was sent.
    not_sent = False


class ConnectionLostError(TransportError):
    """The server connection was refused or reset because the server process stopped."""


class Transport(Protocol):
    def request(
        self,
        method: str,
        path: str,
        *,
        query: list[tuple[str, str]] | None = None,
        json_body: Any = None,
    ) -> HttpResponse:
        """Send one request; ``path`` is already substituted and percent-encoded.

        Any status, 4xx and 5xx included, is returned. Only failing to get a response
        at all raises ``TransportError``.
        """


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Refuse to follow a redirect: urllib would forward the token header to its target.

    Returning None makes urllib raise ``HTTPError`` for the 3xx, which the transport
    turns back into an ordinary response.
    """

    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        return None


@dataclass(frozen=True)
class _Target:
    """The server address and files that the current settings ask for."""

    base_url: str
    settings_path: Path | None
    project_root: Path
    sensitive_names: tuple[str, ...] = ()
    #: ``--project-root``; None when the root comes from the settings file.
    root_override: Path | None = None


class LoopbackTransport:
    """HTTP to the orchestrator; the token only ever reaches ``base_url``.

    With a ``target``, every request names the files it expects, and the server refuses
    others in that same request. Servers too old to do so are caught by a separate
    identity check before the first request and after any failed one.
    """

    def __init__(
        self,
        base_url: str,
        token: str,
        *,
        timeout: float,
        target: _Target | None = None,
        load_target: Callable[[], _Target] | None = None,
        verified: bool = False,
    ) -> None:
        if not is_valid_token(token):
            raise ValueError(INVALID_TOKEN_MESSAGE)
        self._base_url = base_url.rstrip("/")
        self._token = token
        self._timeout = timeout
        self._target = target
        self._load_target = load_target
        self._verified = verified
        self._reported_root = target.project_root if target is not None else None
        self._warned_instances: set[str] = set()
        self._notices: list[str] = []
        # ProxyHandler({}) because urllib otherwise honours HTTP_PROXY and, on Windows,
        # the registry proxy, either of which would hand the token to a third party.
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect)

    def take_notices(self) -> list[str]:
        """Return, once, what the AI should be told about the server it is using."""
        notices, self._notices = self._notices, []
        return notices

    def reload(self) -> _Target:
        """Re-read the settings; the server they name is checked before its next use."""
        self._use(self._read_target())
        assert self._target is not None
        return self._target

    def _read_target(self) -> _Target:
        assert self._load_target is not None
        try:
            return self._load_target()
        except SettingsError as error:
            failure = TransportError(_redact_diagnostic(
                f"cannot re-read the settings: {error}", self._token,
            ))
            failure.not_sent = True
            raise failure from error

    def _use(self, target: _Target) -> None:
        self._target = target
        self._base_url = target.base_url
        self._verified = False

    def _follow_new_address(self, error: TransportError) -> bool:
        """After a refused connection, switch to the address the settings name now."""
        if self._load_target is None or not _is_connection_refused_before_dispatch(error):
            return False
        latest = self._read_target()
        if latest.base_url == self._base_url:
            return False
        self._use(latest)
        return True

    def _check(self, target: _Target) -> None:
        try:
            _probe_server_identity(
                target.base_url,
                self._token,
                expected_settings_path=target.settings_path,
                expected_project_root=target.project_root,
                timeout=min(self._timeout, _STARTUP_TIMEOUT_SECONDS),
            )
        except _ProbeTooLargeError as error:
            raise _ServerIdentityError(
                f"The service at {target.base_url} returned an oversized identity response."
            ) from error
        except (_ServerIdentityError, ConnectionLostError):
            raise
        except TransportError as error:
            raise TransportError(
                f"The Shotwright server at {target.base_url} did not answer in time; it is "
                f"probably busy. Nothing was sent, so retry shortly. ({error})"
            ) from error

    def _verify(self) -> None:
        """Check the server before use, re-reading the settings if it does not match."""
        target = self._target
        if target is None or self._verified:
            return
        try:
            try:
                self._check(target)
            except (_ServerIdentityError, ConnectionLostError):
                if self._load_target is None:
                    raise
                latest = self._read_target()
                if latest == target:
                    raise
                target = latest
                self._check(target)
        except TransportError as error:
            error.not_sent = True
            raise
        self._use(target)
        self._verified = True

    def _root_moved(self) -> bool:
        """Whether the project root differs from the one the AI was last told about."""
        return self._target is not None and (
            _identity_path_key(self._target.project_root)
            != _identity_path_key(self._reported_root)
        )

    def request(
        self,
        method: str,
        path: str,
        *,
        query: list[tuple[str, str]] | None = None,
        json_body: Any = None,
    ) -> HttpResponse:
        for attempt in range(2):
            self._verify()
            if method.upper() != "GET" and self._root_moved():
                assert self._target is not None
                previous, self._reported_root = self._reported_root, self._target.project_root
                error = TransportError(
                    "Nothing was sent. The Shotwright settings changed, and the project root "
                    f"moved from {previous} to {self._reported_root}. If {self._reported_root} "
                    "is the right one, call this again."
                )
                error.not_sent = True
                raise error
            try:
                response = self._send(method, path, query=query, json_body=json_body)
            except TransportError as error:
                self._verified = False
                if attempt or not self._follow_new_address(error):
                    raise
                continue
            if self._target is None or attempt or not _is_identity_refusal(response):
                break
            # Refused before it ran: find out who answers now, then send it again.
            self._verified = False
        # The manifest is read on the adapter's own account, so it tells the AI nothing.
        if method.upper() == "GET" and path != "/tool-manifest" and self._root_moved():
            assert self._target is not None
            self._reported_root = self._target.project_root
            self._notices.append(
                "Note: the Shotwright settings changed. You are now working in the project "
                f"root {self._reported_root}."
            )
        instance = response.settings_changed_instance
        if instance and self._target is not None and instance not in self._warned_instances:
            self._warned_instances.add(instance)
            self._notices.append(_settings_changed_warning(
                self._base_url, self._target.settings_path, self._target.project_root,
                start_root=self._target.root_override,
            ))
        return response

    def _send(
        self,
        method: str,
        path: str,
        *,
        query: list[tuple[str, str]] | None,
        json_body: Any,
    ) -> HttpResponse:
        headers = {"X-Loopback-Token": self._token, "Accept": "application/json"}
        if self._target is not None:
            headers[_EXPECTED_SETTINGS_HEADER] = _identity_path_header(self._target.settings_path)
            headers[_EXPECTED_PROJECT_ROOT_HEADER] = _identity_path_header(self._target.project_root)
        remaining_query = query
        if path == "/tool-manifest" and query:
            remaining_query = []
            for key, value in query:
                if key == "fresh" and value == "true":
                    headers[_FRESH_SETUP_STATUS_HEADER] = "true"
                elif key == "refresh_operation":
                    headers[_REFRESH_SETUP_OPERATION_HEADER] = quote(value, safe="")
                else:
                    remaining_query.append((key, value))
        url = self._base_url + path
        if remaining_query:
            url += "?" + urlencode(remaining_query)
        data: bytes | None = None
        if json_body is not None:
            data = json.dumps(json_body, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            if path.endswith("/wait"):
                wait_sec = 60.0
                for key, value in remaining_query or ():
                    if key == "timeout_sec":
                        try:
                            wait_sec = float(value)
                        except ValueError:
                            pass
                        break
                request_timeout = max(self._timeout, min(max(wait_sec, 0.0), 300.0) + 30.0)
            elif any(
                method.upper() == long_method
                and _path_template_matches(template, path)
                for long_method, template in _LONG_SYNCHRONOUS_PATHS
            ):
                # These operations are synchronous on the server and cannot be
                # cancelled when the MCP client disconnects. Give them a longer
                # bounded client deadline so normal downloads and validation finish.
                request_timeout = max(self._timeout, _LONG_OPERATION_TIMEOUT_SECONDS)
            else:
                request_timeout = self._timeout
            try:
                with self._opener.open(request, timeout=request_timeout) as response:
                    return HttpResponse(
                        response.status, response.headers.get("Content-Type", ""), response.read(),
                        response.headers.get(_SETTINGS_CHANGED_HEADER),
                    )
            except urllib.error.HTTPError as error:
                # Every non-2xx, 3xx included, is a completed exchange rather than a failure.
                with error:
                    return HttpResponse(
                        error.code, error.headers.get("Content-Type", ""), error.read(),
                        error.headers.get(_SETTINGS_CHANGED_HEADER),
                    )
        except (OSError, http.client.HTTPException) as error:
            # URLError, refused connections and timeouts are all OSError. The token is
            # sent as a header and never appears in the URL or in these messages.
            if _is_timeout_error(error):
                raise TransportError(
                    "the request to the orchestrator timed out; the operation may still be "
                    "running. Check pipeline_report_jobs for submitted jobs (including export) "
                    "or the corresponding read tool for other operations before retrying."
                ) from error
            if _is_connection_lost_error(error):
                raise ConnectionLostError(
                    f"cannot reach the orchestrator server at {self._base_url}; it may not be running "
                    "or may have exited during the request "
                    f"({type(error).__name__}: {error})"
                ) from error
            raise TransportError(
                f"cannot reach the orchestrator server at {self._base_url}; it may not be "
                f"running ({type(error).__name__}: {error})"
            ) from error


def _localize_refs(node: Any, referenced: set[str]) -> Any:
    """Copy ``node`` with component references pointed at ``#/$defs/``, noting each name."""
    if isinstance(node, dict):
        copied: dict[str, Any] = {}
        for key, value in node.items():
            if key == "$ref" and isinstance(value, str) and value.startswith(_COMPONENT_PREFIX):
                name = value[len(_COMPONENT_PREFIX):]
                referenced.add(name)
                copied[key] = "#/$defs/" + name
            elif key == "discriminator" and isinstance(value, dict):
                # OpenAPI's discriminator mapping holds the same references as bare
                # strings under no "$ref" key, and would otherwise dangle.
                copied[key] = _localize_discriminator(value, referenced)
            else:
                copied[key] = _localize_refs(value, referenced)
        return copied
    if isinstance(node, list):
        return [_localize_refs(item, referenced) for item in node]
    return node


def _localize_discriminator(discriminator: dict[str, Any], referenced: set[str]) -> dict[str, Any]:
    mapping = discriminator.get("mapping")
    if not isinstance(mapping, dict):
        return dict(discriminator)
    localized: dict[str, Any] = {}
    for tag, target in mapping.items():
        if isinstance(target, str) and target.startswith(_COMPONENT_PREFIX):
            name = target[len(_COMPONENT_PREFIX):]
            referenced.add(name)
            localized[tag] = "#/$defs/" + name
        else:
            localized[tag] = target
    return {**discriminator, "mapping": localized}


def _self_contained(tool: dict[str, Any], schemas: dict[str, Any]) -> dict[str, Any]:
    """The tool's input schema with the transitive closure of its components as ``$defs``."""
    referenced: set[str] = set()
    schema = _localize_refs(tool["input_schema"], referenced)
    defs: dict[str, Any] = {}
    pending = list(referenced)
    while pending:
        name = pending.pop()
        if name in defs:
            continue
        if name not in schemas:
            raise ValueError(
                f"tool {tool['name']!r} references component {name!r}, which the manifest "
                "does not define"
            )
        found: set[str] = set()
        defs[name] = _localize_refs(schemas[name], found)
        pending.extend(found - defs.keys())
    if defs:
        schema["$defs"] = dict(sorted(defs.items()))
    return schema


def _callable_tools(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    """Manifest tools an MCP client may call: uploads are excluded by design."""
    return [tool for tool in manifest["tools"] if tool["http"].get("body") != "multipart"]


def _find_tool(manifest: dict[str, Any], name: str) -> dict[str, Any] | None:
    return next(
        (item for item in _callable_tools(manifest) if TOOL_PREFIX + item["name"] == name),
        None,
    )


def _hidden_tool_error(name: str, hidden: Any) -> dict[str, Any] | None:
    if not isinstance(hidden, list) or not hidden:
        return None
    blockers = "; ".join(
        f"{row.get('stage', 'unknown stage')} is "
        f"{row.get('status', 'misconfigured')}: "
        f"{row.get('reason', 'no readiness reason was reported')}"
        for row in hidden if isinstance(row, dict)
    )
    if not blockers:
        return None
    return _tool_error(
        f"Tool {name!r} is hidden because its required stage(s) are not ready: "
        f"{blockers}. Run pipeline_setup_status to see the current status "
        "and how to enable each stage."
    )


def _require_routable(tool: Any) -> None:
    """Fail discovery, rather than the later call, when a tool cannot be routed."""
    http = tool.get("http") if isinstance(tool, dict) else None
    routable = (
        isinstance(tool, dict)
        and isinstance(tool.get("name"), str)
        and isinstance(http, dict)
        and isinstance(http.get("method"), str)
        and isinstance(http.get("path"), str)
        and isinstance(http.get("path_params"), list)
        and isinstance(http.get("query_params"), list)
        and "body" in http
    )
    if not routable:
        name = tool.get("name") if isinstance(tool, dict) else None
        raise ValueError(
            f"manifest tool {name!r} lacks a name or a complete http routing block "
            "(method, path, path_params, query_params, body)"
        )
    if "requires_stages" in tool and (
        not isinstance(tool["requires_stages"], list)
        or any(not isinstance(stage, str) for stage in tool["requires_stages"])
    ):
        raise ValueError(
            f"manifest tool {tool['name']!r} has invalid requires_stages metadata "
            "(expected a list of stage names)"
        )
    if "requires_any_stages" in tool and (
        not isinstance(tool["requires_any_stages"], list)
        or any(not isinstance(stage, str) for stage in tool["requires_any_stages"])
    ):
        raise ValueError(
            f"manifest tool {tool['name']!r} has invalid requires_any_stages metadata "
            "(expected a list of alternative stage names)"
        )


def tools_from_manifest(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    """Translate a tool manifest into MCP tool definitions without mutating it."""
    for tool in manifest["tools"]:
        _require_routable(tool)
    schemas = manifest.get("components", {}).get("schemas", {})
    tools: list[dict[str, Any]] = []
    for tool in _callable_tools(manifest):
        description = tool.get("description", "")
        if tool.get("asynchronous"):
            description += _ASYNC_SUFFIX
        stage_warnings = tool.get("stage_warnings")
        if isinstance(stage_warnings, list) and stage_warnings:
            notes = "; ".join(
                f"{item['stage']} is unverified ({item.get('next_step') or 'run `shotwright doctor`'})"
                for item in stage_warnings
                if isinstance(item, dict) and isinstance(item.get("stage"), str)
            )
            if notes:
                description += f" Warning: {notes}"
        tools.append({
            "name": TOOL_PREFIX + tool["name"],
            "description": description,
            "inputSchema": _self_contained(tool, schemas),
            "annotations": {"readOnlyHint": tool["http"]["method"] == "GET"},
        })
    return tools


def _package_version() -> str:
    try:
        return importlib.metadata.version("shotwright")
    except importlib.metadata.PackageNotFoundError:
        # Running from a checkout that was never installed; the version is advisory.
        return "0+unknown"


def _error_response(request_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}}


def _tool_error(message: str) -> dict[str, Any]:
    return {
        "content": [{"type": "text", "text": json.dumps({"error": message}, ensure_ascii=False)}],
        "isError": True,
    }


def _query_text(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return value
    if isinstance(value, (int, float)):
        return str(value)
    return json.dumps(value, ensure_ascii=False)


def _query_pairs(name: str, value: Any) -> list[tuple[str, str]]:
    if value is None:
        return []
    items = value if isinstance(value, list) else [value]
    return [(name, _query_text(item)) for item in items if item is not None]


class _RpcError(Exception):
    """A JSON-RPC protocol error raised inside dispatch and rendered by ``handle``."""

    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class McpServer:
    def __init__(
        self,
        transport: Transport,
        *,
        restart_server: Callable[[], bool | None] | None = None,
    ) -> None:
        self._transport = transport
        self._restart_server = restart_server
        self._manifest: dict[str, Any] | None = None
        self._closed = False

    def close(self) -> None:
        """Close locally owned transport resources; the HTTP backend is a separate process."""
        if self._closed:
            return
        self._closed = True
        close = getattr(self._transport, "close", None)
        if callable(close):
            close()

    def handle(self, message: Any) -> dict[str, Any] | None:
        """One decoded JSON-RPC message in; the response, or None for a notification.

        Never raises: the last-resort ``except`` maps an unexpected exception to -32603
        with its message, which is safe because no string reachable here holds the token.
        """
        try:
            if (
                not isinstance(message, dict)
                or message.get("jsonrpc") != "2.0"
                or not isinstance(message.get("method"), str)
            ):
                return _error_response(_echoable_id(message), _INVALID_REQUEST, "not a JSON-RPC 2.0 request")
            if "id" not in message:
                return None
            request_id = message["id"]
            if not _is_id(request_id):
                return _error_response(None, _INVALID_REQUEST, "id must be a string or an integer")
            try:
                result = self._dispatch(message["method"], message.get("params"))
            except _RpcError as error:
                return _error_response(request_id, error.code, error.message)
            except TransportError as error:
                return _error_response(request_id, _INTERNAL_ERROR, str(error))
            return {"jsonrpc": "2.0", "id": request_id, "result": result}
        except Exception as error:  # noqa: BLE001 - last resort, see the docstring
            if not isinstance(message, dict) or "id" not in message:
                # A notification has no reply channel, so stderr is the only place the
                # failure can be reported; dropping it would hide a bug.
                print(f"notification failed: {type(error).__name__}: {error}", file=sys.stderr)
                return None
            return _error_response(
                _echoable_id(message), _INTERNAL_ERROR, f"internal error: {type(error).__name__}: {error}"
            )

    def _dispatch(self, method: str, params: Any) -> dict[str, Any]:
        arguments = params if isinstance(params, dict) else {}
        if method == "initialize":
            requested = arguments.get("protocolVersion")
            resource_uris = ", ".join(
                RESOURCE_URI_PREFIX + resource.slug for resource in REFERENCE_RESOURCES
            )
            return {
                "protocolVersion": (
                    requested if requested in SUPPORTED_PROTOCOL_VERSIONS
                    else SUPPORTED_PROTOCOL_VERSIONS[0]
                ),
                "capabilities": {
                    "tools": {"listChanged": False},
                    "resources": {"subscribe": False, "listChanged": False},
                },
                "serverInfo": {"name": "shotwright", "version": _package_version()},
                "instructions": (
                    f"Each reference is available as an MCP resource or through the "
                    f"read_reference tool; names: {', '.join(_REFERENCE_NAMES)}. "
                    f"Resource URIs: {resource_uris}. "
                    "Read scene-realism before building, dressing or lighting a 3D scene. "
                    "Read horror-direction before planning a horror scene or sequence, "
                    "cinematography before framing, moving or lighting a shot, sound-design "
                    "before spotting or mixing sound, and preview-review before judging a "
                    "preview, take or edit. "
                    "Read camera-profile-fields before creating or revising a CameraProfile. "
                    "Read script-fields before drafting or revising a Script, location-scripts "
                    "before creating or revising a Location build script, and shot-fields "
                    "before proposing or revising a Shot. "
                    "Generation, build, render, and export jobs run until they complete or you cancel them. "
                    "Inspect elapsed_sec, progress, and current_phase with pipeline_wait_for_job "
                    "(call again while work continues) or pipeline_report_jobs; you decide whether "
                    "to keep waiting or stop a job with pipeline_cancel_job. "
                    "A project's jobs start in submission order within two classes—queued short jobs "
                    "(turntables, location/scene builds, stills, previews) go before long jobs; "
                    "a job short of RAM, VRAM or disk "
                    "stays queued with a waiting_for reason (idle Shotwright workers are stopped to "
                    "make room) until the resource is free or you cancel it. "
                    "Tools for stages that are not ready are hidden; call "
                    "pipeline_setup_status to see their status and how to enable them. "
                    "An auto-started Shotwright server shuts itself down only when it has no "
                    "queued or running jobs and no requests, so that never interrupts work. "
                    "Separately, it may be terminated when the AI app closes, and queued and "
                    "running jobs then fail. Before ending a session with unfinished jobs, call "
                    "pipeline_health: if jobs_outlive_ai_session is false, wait for them or tell "
                    "the user. To avoid this, ask the user to run `shotwright start` in their own "
                    "terminal before starting the AI app. `shotwright stop` shuts the server down "
                    "and cancels unfinished jobs."
                ),
            }
        if method == "ping":
            return {}
        if method == "resources/list":
            return {
                "resources": [
                    {
                        "uri": RESOURCE_URI_PREFIX + resource.slug,
                        "name": resource.slug,
                        "title": resource.title,
                        "description": resource.description,
                        "mimeType": "text/markdown",
                    }
                    for resource in REFERENCE_RESOURCES
                ]
            }
        if method == "resources/templates/list":
            return {"resourceTemplates": []}
        if method == "resources/read":
            if not isinstance(params, dict) or not isinstance(params.get("uri"), str):
                raise _RpcError(_INVALID_PARAMS, "resources/read requires a string 'uri'")
            uri = params["uri"]
            resource = next(
                (
                    item for item in REFERENCE_RESOURCES
                    if RESOURCE_URI_PREFIX + item.slug == uri
                ),
                None,
            )
            if resource is None:
                raise _RpcError(_RESOURCE_NOT_FOUND, f"resource not found: {uri!r}")
            text = _read_reference_text(resource)
            return {
                "contents": [
                    {"uri": uri, "mimeType": "text/markdown", "text": text}
                ]
            }
        if method == "tools/list":
            return {"tools": self._refresh_manifest(fresh=self._manifest is None)}
        if method == "tools/call":
            if not isinstance(params, dict):
                raise _RpcError(_INVALID_PARAMS, "tools/call params must be an object")
            return self._call_tool(params)
        raise _RpcError(_METHOD_NOT_FOUND, f"method not found: {method}")

    def _try_restart_server(self) -> None:
        if self._restart_server is None:
            raise RuntimeError(
                "auto-restart is unavailable (connected to an external server or started with --no-auto-start)"
            )
        time.sleep(0.25)
        retained_ownership = self._restart_server()
        if retained_ownership is False:
            # The restart path adopted another live server. It is now external to
            # this adapter, so future failures must not trigger another start attempt.
            self._restart_server = None
        self._manifest = None

    def _refresh_manifest(
        self,
        *,
        fresh: bool = False,
        refresh_operation: str | None = None,
        allow_restart: bool = True,
    ) -> list[dict[str, Any]]:
        """Fetch the manifest fresh, keep it for routing, and return the MCP tools."""
        query: list[tuple[str, str]] = []
        if fresh:
            query.append(("fresh", "true"))
        if refresh_operation is not None:
            query.append(("refresh_operation", refresh_operation))
        try:
            response = self._transport.request(
                "GET", "/tool-manifest", query=query or None,
            )
        except ConnectionLostError as error:
            if not allow_restart:
                raise
            if self._restart_server is None:
                raise TransportError(
                    f"{error}. Auto-restart is disabled (--no-auto-start or external server); "
                    "start or restart shotwright-serve and retry."
                ) from error
            try:
                self._try_restart_server()
                response = self._transport.request(
                    "GET", "/tool-manifest", query=query or None,
                )
            except Exception as restart_error:
                raise TransportError(
                    f"{error}. Automatic server restart failed: {restart_error}"
                ) from restart_error
        if response.status != 200:
            raise _RpcError(
                _INTERNAL_ERROR,
                f"GET /tool-manifest answered HTTP {response.status}; cannot list tools",
            )
        try:
            manifest = json.loads(response.body.decode("utf-8"))
            if not isinstance(manifest, dict) or not isinstance(manifest.get("tools"), list):
                raise ValueError("it is not an object with a 'tools' list")
            tools = tools_from_manifest(manifest)
        except (ValueError, KeyError, TypeError, AttributeError) as error:
            raise _RpcError(
                _INTERNAL_ERROR, f"GET /tool-manifest did not return a usable manifest: {error}"
            ) from error
        tools.append(_read_reference_tool())
        self._manifest = manifest
        return tools

    def _call_tool(self, params: dict[str, Any]) -> dict[str, Any]:
        name = params.get("name")
        if not isinstance(name, str):
            raise _RpcError(_INVALID_PARAMS, "tools/call requires a string 'name'")
        arguments = params.get("arguments")
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, dict):
            raise _RpcError(_INVALID_PARAMS, "'arguments' must be an object")
        if name == "read_reference":
            if set(arguments) != {"name"} or not isinstance(arguments.get("name"), str):
                return _tool_error(
                    "read_reference requires a string 'name'; valid names: "
                    + ", ".join(_REFERENCE_NAMES)
                )
            resource = next(
                (item for item in REFERENCE_RESOURCES if item.slug == arguments["name"]),
                None,
            )
            if resource is None:
                return _tool_error(
                    f"unknown reference {arguments['name']!r}; valid names: "
                    + ", ".join(_REFERENCE_NAMES)
                )
            try:
                text = _read_reference_text(resource)
            except _RpcError as error:
                return _tool_error(error.message)
            return {"content": [{"type": "text", "text": text}]}
        restarted_notice: str | None = None

        def finish(result: dict[str, Any]) -> dict[str, Any]:
            take_notices = getattr(self._transport, "take_notices", None)
            notices = take_notices() if callable(take_notices) else []
            if restarted_notice is not None:
                notices.insert(0, restarted_notice)
            content = result.get("content")
            if isinstance(content, list):
                content.extend({"type": "text", "text": notice} for notice in notices)
            return result

        for attempt in range(2):
            manifest_fetched_for_call = self._manifest is None
            operation_name = name[len(TOOL_PREFIX):] if name.startswith(TOOL_PREFIX) else None
            request_dispatched = False
            method: str | None = None
            tool = None
            try:
                if manifest_fetched_for_call:
                    self._refresh_manifest(
                        fresh=True,
                        refresh_operation=operation_name or "",
                        allow_restart=False,
                    )
                assert self._manifest is not None
                tool = _find_tool(self._manifest, name)
                hidden_tools = self._manifest.get("hidden_tools", {})
                hidden = (
                    hidden_tools.get(operation_name)
                    if operation_name is not None and isinstance(hidden_tools, dict)
                    else None
                )
                requirements = tool.get("requires_stages") if tool is not None else None
                any_requirements = tool.get("requires_any_stages") if tool is not None else None
                stage_gated = (
                    (isinstance(requirements, list) and bool(requirements))
                    or (isinstance(any_requirements, list) and bool(any_requirements))
                    or (isinstance(hidden, list) and bool(hidden))
                )

                # A discovery manifest is a snapshot. Refresh only operations identified as
                # stage-gated, so a cached list can neither dispatch an operation whose stage has
                # become unavailable nor keep blocking one whose stage has become ready.
                if stage_gated and not manifest_fetched_for_call:
                    self._refresh_manifest(
                        refresh_operation=operation_name,
                        allow_restart=False,
                    )
                    assert self._manifest is not None
                    tool = _find_tool(self._manifest, name)
                    hidden_tools = self._manifest.get("hidden_tools", {})
                    hidden = (
                        hidden_tools.get(operation_name)
                        if operation_name is not None and isinstance(hidden_tools, dict)
                        else None
                    )
                if tool is None:
                    hidden_error = _hidden_tool_error(name, hidden)
                    if hidden_error is not None:
                        return finish(hidden_error)
                    if restarted_notice is not None:
                        return finish(_tool_error(f"unknown tool: {name}"))
                    raise _RpcError(_INVALID_PARAMS, f"unknown tool: {name}")
                try:
                    method, path, query, body = _route(tool["http"], arguments)
                except ValueError as error:
                    return finish(_tool_error(str(error)))
                # Set this immediately before transport entry: a refusal at connect
                # time is distinguishable from a reset after the HTTP request was sent.
                request_dispatched = True
                response = self._transport.request(method, path, query=query, json_body=body)
                break
            except ConnectionLostError as error:
                # A manifest refresh can fail before the tool call. Once dispatched,
                # only a GET or a refused connection is safe to send again.
                ambiguous_mutation = (
                    request_dispatched
                    and not error.not_sent
                    and (method is None or method.upper() != "GET")
                    and not _is_connection_refused_before_dispatch(error)
                )
                read_tool = _ambiguous_mutation_read_tool(
                    operation_name, asynchronous=bool(tool and tool.get("asynchronous")),
                )
                if self._restart_server is None:
                    if ambiguous_mutation:
                        return finish(_tool_error(
                            f"Outcome unknown; check with {read_tool} before retrying. "
                            f"{error}. Auto-restart is disabled (--no-auto-start or external server); "
                            "start or restart shotwright-serve after checking the result."
                        ))
                    return finish(_tool_error(
                        f"{error}. Auto-restart is disabled (--no-auto-start or external server); "
                        "start or restart shotwright-serve and retry."
                    ))
                if attempt == 0:
                    try:
                        self._try_restart_server()
                    except Exception as restart_error:  # noqa: BLE001
                        if ambiguous_mutation:
                            return finish(_tool_error(
                                f"Outcome unknown; check with {read_tool} before retrying. "
                                f"{error}. Automatic server restart failed: {restart_error}"
                            ))
                        return finish(_tool_error(
                            f"{error}. Automatic server restart failed: {restart_error}"
                        ))
                    restarted_notice = (
                        "Note: The Shotwright server restarted. If jobs "
                        "were running when the server process exited, they were interrupted "
                        "and will show as failed after reconciliation. Call "
                        "pipeline_reconcile_jobs, or they will be reconciled on the next change."
                    )
                    if ambiguous_mutation:
                        return finish(_tool_error(
                            f"Outcome unknown; check with {read_tool} before retrying."
                        ))
                    continue
                if ambiguous_mutation:
                    return finish(_tool_error(
                        f"Outcome unknown; check with {read_tool} before retrying. "
                        f"{error}. The server exited again after its one restart for this call."
                    ))
                return finish(_tool_error(
                    f"{error}. The server exited again immediately after automatic restart."
                ))
            except _ServerIdentityError as error:
                return finish(_tool_error(str(error)))
            except TransportError as error:
                # Timeouts and incomplete responses can also follow a committed
                # mutation, even when the transport does not request a restart.
                if (
                    request_dispatched and not error.not_sent
                    and method is not None and method.upper() != "GET"
                ):
                    read_tool = _ambiguous_mutation_read_tool(
                        operation_name, asynchronous=bool(tool and tool.get("asynchronous")),
                    )
                    return finish(_tool_error(
                        f"Outcome unknown; check with {read_tool} before retrying. {error}"
                    ))
                return finish(_tool_error(str(error)))
        result = (
            _render_image_envelope(response)
            if tool.get("returns_images") is True and 200 <= response.status < 300
            else _render(response)
        )
        return finish(result)


def _route(
    http: dict[str, Any], arguments: dict[str, Any]
) -> tuple[str, str, list[tuple[str, str]], Any]:
    """Place each argument where the tool's ``http`` block says it goes.

    Raises ``ValueError`` naming the argument when the call cannot be routed.
    """
    path_params: list[str] = http["path_params"]
    query_params: list[str] = http["query_params"]
    has_body = http["body"] == "json"
    declared = {*path_params, *query_params, *(["payload"] if has_body else [])}
    for key in arguments:
        if key not in declared:
            raise ValueError(f"unknown argument {key!r}; this tool accepts {sorted(declared)}")
    path = http["path"]
    for key in path_params:
        value = arguments.get(key)
        if value is None:
            raise ValueError(f"missing required argument {key!r}")
        segment = str(value)
        # Encoding alone does not keep a value inside its segment: the server decodes
        # %2F back to "/" before matching routes, so "p/assets/categories" would reach a
        # different operation with the same verb than the tool the client approved.
        problem = _path_segment_problem(segment)
        if problem is not None:
            raise ValueError(
                f"argument {key!r} must be a single safe path segment: {problem}"
            )
        path = path.replace("{" + key + "}", quote(segment, safe=""))
    query: list[tuple[str, str]] = []
    for key in query_params:
        query.extend(_query_pairs(key, arguments.get(key)))
    body = arguments.get("payload") if has_body else None
    return http["method"], path, query, body


def _render(response: HttpResponse) -> dict[str, Any]:
    media_type = response.content_type.split(";", 1)[0].strip().lower()
    is_error = not 200 <= response.status < 300
    if media_type in _IMAGE_TYPES:
        block: dict[str, Any] = {
            "type": "image",
            "data": base64.b64encode(response.body).decode("ascii"),
            "mimeType": media_type,
        }
    else:
        text = response.body.decode("utf-8", errors="replace")
        if media_type == "application/json" or media_type.endswith("+json"):
            try:
                text = json.dumps(
                    {"http_status": response.status, "body": json.loads(text)}, ensure_ascii=False
                )
            except ValueError:
                pass  # declared JSON but is not: the raw text is the honest answer
        block = {"type": "text", "text": text}
    return {"content": [block], "isError": is_error}


def _render_image_envelope(response: HttpResponse) -> dict[str, Any]:
    """Keep descriptive image metadata in JSON and expose pixels as MCP image blocks."""
    try:
        body = json.loads(response.body)
        if not isinstance(body, dict):
            raise TypeError("response body is not an object")
        entries_key = "images" if "images" in body else "frames"
        entries = body[entries_key]
        if not isinstance(entries, list):
            raise TypeError(f"{entries_key} is not a list")
        images: list[dict[str, str]] = []
        for entry in entries:
            if not isinstance(entry, dict):
                raise TypeError("image entry is not an object")
            data = entry.pop("data_base64")
            mime_type = entry.get("mime_type")
            if not isinstance(data, str) or mime_type not in _IMAGE_TYPES:
                raise TypeError("image entry has invalid data or MIME type")
            try:
                base64.b64decode(data, validate=True)
            except (ValueError, binascii.Error) as error:
                raise TypeError("image entry has invalid base64 data") from error
            images.append({"type": "image", "data": data, "mimeType": mime_type})
    except (ValueError, TypeError, KeyError, AttributeError) as error:
        return _tool_error(f"Invalid image response envelope: {error}")
    summary = json.dumps({"http_status": response.status, "body": body}, ensure_ascii=False)
    return {"content": [{"type": "text", "text": summary}, *images], "isError": False}


def _render_reference_samples(response: HttpResponse) -> dict[str, Any]:
    """Backward-compatible helper name for reference-sample callers."""
    return _render_image_envelope(response)


def _is_id(value: Any) -> bool:
    return isinstance(value, (str, int)) and not isinstance(value, bool)


def _echoable_id(message: Any) -> Any:
    if isinstance(message, dict) and _is_id(message.get("id")):
        return message["id"]
    return None


def _reject_constant(name: str) -> Any:
    # Python's json accepts NaN and Infinity by default; JSON-RPC requires real JSON.
    raise ValueError(f"{name} is not valid JSON")


def serve_stdio(server: McpServer, stdin: BinaryIO, stdout: BinaryIO) -> None:
    """Newline-delimited JSON-RPC over byte streams until end of input.

    Only JSON-RPC lines are ever written to ``stdout``; diagnostics belong on stderr.
    """

    def send(response: dict[str, Any]) -> None:
        # A lone surrogate ("\ud800" is a legal JSON escape) cannot be encoded as UTF-8
        # and would end the loop. It can only occur inside a JSON string, where
        # backslashreplace writes exactly its JSON escape back, so the line stays valid.
        text = json.dumps(response, ensure_ascii=False)
        stdout.write(text.encode("utf-8", errors="backslashreplace") + b"\n")
        stdout.flush()

    try:
        for raw in stdin:
            line = raw.strip()
            if not line:
                continue
            try:
                message = json.loads(line.decode("utf-8"), parse_constant=_reject_constant)
            except (ValueError, RecursionError) as error:  # UnicodeDecodeError is a ValueError
                send(_error_response(None, _PARSE_ERROR, f"parse error: {error}"))
                continue
            if isinstance(message, list):
                send(_error_response(None, _INVALID_REQUEST, "batch requests are not supported"))
                continue
            response = server.handle(message)
            if response is not None:
                send(response)
    finally:
        server.close()


def _base_url(settings: Settings) -> str:
    host = settings.server.host
    if ":" in host:
        host = f"[{host}]"
    return f"http://{host}:{settings.server.port}"


class _NonEchoingParser(argparse.ArgumentParser):
    """Report a bad command line without repeating what was on it.

    argparse's own messages quote the offending values, so a token passed on argv by
    mistake would be copied to stderr, which MCP clients commonly write to a log file.
    The usage line still names every valid option. Raises rather than exiting, so
    ``main`` returns its status like every other failure path.
    """

    def error(self, message: str) -> NoReturn:
        raise _UsageError()


class _UsageError(Exception):
    """The command line was invalid; deliberately carries none of its values."""


class _AutoStartError(Exception):
    """An existing service or auto-started server failed startup verification."""


class _ServerIdentityError(TransportError):
    """The server at the configured address does not use the requested files."""


class _ProbeTooLargeError(Exception):
    """A startup probe response exceeded the bounded byte limit."""


def _shutdown_and_close_socket(sock: socket.socket) -> None:
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass
    try:
        sock.close()
    except OSError:
        pass


class _DeadlineHTTPConnection(http.client.HTTPConnection):
    """HTTPConnection whose socket is hard-closed when an overall wall-clock deadline expires."""

    def __init__(self, host: str, port: int, *, deadline: float) -> None:
        super().__init__(host, port, timeout=max(0.001, deadline - time.monotonic()))
        self._deadline = deadline
        self._abort_lock = threading.Lock()
        self._tracked_sock: socket.socket | None = None
        self.aborted = False
        self.connected = False

    def connect(self) -> None:
        remaining = self._deadline - time.monotonic()
        if remaining <= 0:
            with self._abort_lock:
                self.aborted = True
            raise TimeoutError("probe deadline exceeded")
        # On Windows a closed loopback port can consume two seconds in connect().
        # Leave time for launching a child; a listening socket gets the full HTTP deadline.
        self.timeout = min(remaining, _LOOPBACK_CONNECT_TIMEOUT_SECONDS)
        super().connect()
        self.connected = True
        with self._abort_lock:
            self._tracked_sock = self.sock
            if self.aborted and self.sock is not None:
                sock = self.sock
                self.sock = None
                self._tracked_sock = None
                _shutdown_and_close_socket(sock)
                raise TimeoutError("probe deadline exceeded")
            if self.sock is not None:
                self.sock.settimeout(max(0.001, self._deadline - time.monotonic()))

    def abort(self) -> None:
        with self._abort_lock:
            self.aborted = True
            sock = self._tracked_sock or self.sock
            self._tracked_sock = None
        if sock is not None:
            _shutdown_and_close_socket(sock)

    def release_tracked_socket(self) -> None:
        with self._abort_lock:
            self._tracked_sock = None


def _read_bounded_body(
    response: Any,
    *,
    deadline: float,
    max_bytes: int,
    url: str,
    conn: Any = None,
) -> bytes:
    sock = (
        getattr(conn, "_tracked_sock", None)
        or getattr(conn, "sock", None)
        or getattr(getattr(getattr(response, "fp", None), "raw", None), "_sock", None)
    )
    reader = getattr(response, "read1", None) or response.read
    chunks: list[bytes] = []
    total = 0
    while True:
        if getattr(conn, "aborted", False):
            raise TransportError(f"cannot reach {url} (TimeoutError: probe deadline exceeded)")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TransportError(f"cannot reach {url} (TimeoutError: probe deadline exceeded)")
        if sock is not None:
            try:
                sock.settimeout(remaining)
            except OSError:
                pass
        chunk = reader(min(_PROBE_CHUNK_BYTES, max_bytes + 1 - total))
        if getattr(conn, "aborted", False):
            raise TransportError(f"cannot reach {url} (TimeoutError: probe deadline exceeded)")
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise _ProbeTooLargeError(
                f"service at {url} exceeded {max_bytes}-byte probe response limit; it is not Shotwright"
            )
        chunks.append(chunk)
    return b"".join(chunks)


def _probe_http(
    method: str,
    url: str,
    *,
    headers: dict[str, str] | None = None,
    timeout: float,
    deadline: float | None = None,
    max_bytes: int = _PROBE_MAX_BYTES,
    connection_factory: Callable[[str, int, float], Any] | None = None,
) -> HttpResponse:
    effective_deadline = deadline if deadline is not None else (time.monotonic() + timeout)
    remaining = effective_deadline - time.monotonic()
    if remaining <= 0:
        raise TransportError(f"cannot reach {url} (TimeoutError: probe deadline exceeded)")

    parsed = urlsplit(url)
    if parsed.scheme != "http" or not parsed.hostname:
        raise TransportError(f"cannot reach {url} (ValueError: invalid HTTP probe URL)")
    host = parsed.hostname
    port = parsed.port or 80
    target = parsed.path or "/"
    if parsed.query:
        target = f"{target}?{parsed.query}"

    conn = (
        connection_factory(host, port, effective_deadline)
        if connection_factory is not None
        else _DeadlineHTTPConnection(host, port, deadline=effective_deadline)
    )
    abort_timer = threading.Timer(max(0.0, remaining), conn.abort)
    abort_timer.daemon = True
    abort_timer.start()
    response: Any = None
    try:
        conn.request(method, target, headers=headers or {})
        remaining = effective_deadline - time.monotonic()
        if remaining <= 0 or getattr(conn, "aborted", False):
            raise TransportError(f"cannot reach {url} (TimeoutError: probe deadline exceeded)")
        sock = getattr(conn, "_tracked_sock", None) or getattr(conn, "sock", None)
        if sock is not None:
            try:
                sock.settimeout(remaining)
            except OSError:
                pass
        response = conn.getresponse()
        body = _read_bounded_body(
            response, deadline=effective_deadline, max_bytes=max_bytes, url=url, conn=conn
        )
        content_type = ""
        if hasattr(response, "getheader"):
            content_type = response.getheader("Content-Type", "") or ""
        elif hasattr(response, "headers") and response.headers is not None:
            content_type = response.headers.get("Content-Type", "")
        return HttpResponse(response.status, content_type, body)
    except (OSError, http.client.HTTPException, ValueError) as error:
        # A listening loopback socket accepts at once, however busy its server is, so only
        # a failed connect or a dropped connection means that the server is gone.
        connected = getattr(conn, "connected", True)
        if connected and (getattr(conn, "aborted", False) or time.monotonic() >= effective_deadline):
            raise TransportError(
                f"cannot reach {url} (TimeoutError: probe deadline exceeded)"
            ) from error
        kind = (
            ConnectionLostError
            if not connected or _is_connection_lost_error(error)
            else TransportError
        )
        raise kind(f"cannot reach {url} ({type(error).__name__}: {error})") from error
    finally:
        abort_timer.cancel()
        release = getattr(conn, "release_tracked_socket", None)
        if callable(release):
            release()
        if response is not None:
            close_resp = getattr(response, "close", None)
            if callable(close_resp):
                try:
                    close_resp()
                except OSError:
                    pass
        try:
            conn.close()
        except OSError:
            pass


class _ProbeState(str):
    """Startup probe result carrying public lifetime and authenticated server identity."""

    instance_id: str | None
    jobs_outlive_ai_session: bool | None
    lifetime_warning: str | None
    settings_changed: bool
    idle_shutdown_enabled: bool
    server_info: dict[str, Any]

    def __new__(
        cls,
        state: str,
        *,
        instance_id: str | None = None,
        jobs_outlive_ai_session: bool | None = None,
        lifetime_warning: str | None = None,
        settings_changed: bool = False,
        idle_shutdown_enabled: bool = False,
        server_info: dict[str, Any] | None = None,
    ) -> _ProbeState:
        obj = super().__new__(cls, state)
        obj.instance_id = instance_id
        obj.jobs_outlive_ai_session = jobs_outlive_ai_session
        obj.lifetime_warning = lifetime_warning
        obj.settings_changed = settings_changed
        obj.idle_shutdown_enabled = idle_shutdown_enabled
        obj.server_info = {} if server_info is None else server_info
        return obj


def _resolved_identity_path(path: Path | None) -> Path | None:
    return path.expanduser().resolve(strict=False) if path is not None else None


def _identity_path_header(path: Path | None) -> str:
    rendered = "<built-in-defaults>" if path is None else str(_resolved_identity_path(path))
    return quote(rendered, safe="")


def _identity_path_key(path: Path | None) -> str | None:
    resolved = _resolved_identity_path(path)
    if resolved is None:
        return None
    return os.path.normcase(os.path.normpath(str(resolved)))


def _identity_path_label(path: Path | None) -> str:
    resolved = _resolved_identity_path(path)
    return str(resolved) if resolved is not None else "<built-in defaults; no settings file>"


def _lifecycle_command(
    settings_path: Path | None,
    project_root: Path | None,
    action: str,
    *,
    port: int | None = None,
) -> str:
    """A ``shotwright`` command line that works in PowerShell, cmd and POSIX shells."""
    def quote_argument(value: str) -> str:
        if os.name != "nt":
            return shlex.quote(value)
        # A trailing backslash (a drive root) would otherwise escape the closing quote.
        return f'"{value}\\"' if value.endswith("\\") else f'"{value}"'

    parts = ["shotwright"]
    if settings_path is not None:
        parts.extend(("--settings", quote_argument(str(settings_path))))
    if project_root is not None:
        parts.extend(("--project-root", quote_argument(str(project_root))))
    parts.append(action)
    if port is not None:
        parts.extend(("--port", str(port)))
    return " ".join(parts)


def _stop_instruction(base_url: str, settings_path: Path | None, project_root: Path | None) -> str:
    command = _lifecycle_command(
        settings_path, project_root, "stop", port=urlsplit(base_url).port,
    )
    return (
        f"To stop the server at {base_url} (which cancels its unfinished jobs), use this complete "
        f"command, because a bare `shotwright stop` may reach a different server:\n{command}\n"
    )


def _identity_mismatch_message(
    base_url: str,
    expected_settings_path: Path | None,
    expected_project_root: Path,
    server_info: dict[str, Any],
) -> str:
    actual_settings = server_info.get("settings_file")
    actual_root = server_info.get("project_root")
    server_settings_path = Path(actual_settings) if isinstance(actual_settings, str) else None
    server_project_root = Path(actual_root) if isinstance(actual_root, str) else Path("<unknown>")
    message = (
        f"The Shotwright server at {base_url} uses different files. "
        f"Configured settings file: {_identity_path_label(expected_settings_path)}; "
        f"project root: {_identity_path_label(expected_project_root)}. "
        f"Server settings file: {_identity_path_label(server_settings_path)}; "
        f"project root: {_identity_path_label(server_project_root)}.\n"
        + _stop_instruction(base_url, expected_settings_path, server_project_root)
        + "Then start the intended server:\n"
        + _lifecycle_command(expected_settings_path, expected_project_root, "start")
    )
    # No argument can ask for "no settings file", so such a server can only be matched
    # by a client that has none either.
    if server_settings_path is not None or expected_settings_path is None:
        arguments = [] if server_settings_path is None else ["--settings", str(server_settings_path)]
        arguments += ["--project-root", str(server_project_root)]
        message += (
            "\nOr, to use the running server instead, put this in the Shotwright entry of the AI "
            f'app\'s MCP configuration and restart the AI app: "args": {json.dumps(arguments)}'
        )
    return message + "\nOr configure a different port for the intended server."


def _is_identity_refusal(response: HttpResponse) -> bool:
    if response.status != 409:
        return False
    try:
        value = json.loads(response.body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return False
    return isinstance(value, dict) and value.get("error") == "server_identity_mismatch"


def _decode_server_info(
    response: HttpResponse,
    base_url: str,
    expected_settings_path: Path | None,
    expected_project_root: Path | None,
) -> dict[str, Any]:
    if response.status in {404, 405}:
        raise _ServerIdentityError(
            f"The Shotwright server at {base_url} is from an older version and does not report "
            "its settings file and project root.\n"
            + _stop_instruction(base_url, expected_settings_path, expected_project_root)
            + "Then start the intended server."
        )
    if response.status == 401:
        raise _ServerIdentityError(
            f"The Shotwright server at {base_url} rejected the configured loopback token; "
            f"check {TOKEN_ENV} without printing its value."
        )
    if response.status != 200:
        raise _ServerIdentityError(
            f"The Shotwright server at {base_url} did not provide authenticated server identity "
            f"(HTTP {response.status})."
        )
    try:
        value = json.loads(response.body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise _ServerIdentityError(
            f"The Shotwright server at {base_url} returned invalid server identity JSON."
        ) from error
    if (
        not isinstance(value, dict)
        or value.get("service") != "shotwright"
        or not (value.get("settings_file") is None or isinstance(value.get("settings_file"), str))
        or not isinstance(value.get("project_root"), str)
        or not isinstance(value.get("settings_changed"), bool)
        or not isinstance(value.get("idle_shutdown_enabled"), bool)
    ):
        raise _ServerIdentityError(
            f"The server at {base_url} returned an invalid identity response and cannot be used."
        )
    try:
        Path(value["project_root"]).expanduser().resolve(strict=False)
        if value["settings_file"] is not None:
            Path(value["settings_file"]).expanduser().resolve(strict=False)
    except (OSError, RuntimeError, ValueError) as error:
        raise _ServerIdentityError(
            f"The server at {base_url} returned invalid settings or project paths."
        ) from error
    return value


def _settings_changed_warning(
    base_url: str,
    settings_path: Path | None,
    project_root: Path,
    *,
    start_root: Path | None,
) -> str:
    """``start_root`` is None when a restart must take the project root from the settings."""
    return (
        f"Warning: settings at {_identity_path_label(settings_path)} changed after this server "
        "started; it still uses the older loaded settings. To pick up the change, restart it.\n"
        + _stop_instruction(base_url, settings_path, project_root)
        + "Then start it again:\n"
        + _lifecycle_command(settings_path, start_root, "start")
    )


def _check_identity_paths(
    base_url: str,
    server_info: dict[str, Any],
    *,
    expected_settings_path: Path | None,
    expected_project_root: Path | None,
) -> None:
    if expected_project_root is None:
        return
    actual_settings = server_info.get("settings_file")
    actual_settings_path = Path(actual_settings) if isinstance(actual_settings, str) else None
    actual_project_root = Path(str(server_info["project_root"]))
    if (
        _identity_path_key(expected_settings_path) != _identity_path_key(actual_settings_path)
        or _identity_path_key(expected_project_root) != _identity_path_key(actual_project_root)
    ):
        raise _ServerIdentityError(
            _identity_mismatch_message(
                base_url,
                expected_settings_path,
                expected_project_root,
                server_info,
            )
        )


def _probe_server_identity(
    base_url: str,
    token: str,
    *,
    expected_settings_path: Path | None,
    expected_project_root: Path | None,
    timeout: float,
) -> _ProbeState:
    """Verify that the server at ``base_url`` is Shotwright and uses the expected files."""
    deadline = time.monotonic() + timeout
    health_response = _probe_http("GET", base_url + "/health", timeout=timeout, deadline=deadline)
    if health_response.status != 200:
        raise _ServerIdentityError(
            f"The service at {base_url} is not a healthy Shotwright server "
            f"(GET /health returned HTTP {health_response.status})."
        )
    try:
        health = json.loads(health_response.body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise _ServerIdentityError(
            f"The service at {base_url} returned invalid public /health JSON."
        ) from error
    if not isinstance(health, dict) or health.get("service") != "shotwright":
        raise _ServerIdentityError(f"The service at {base_url} is not Shotwright.")
    response = _probe_http(
        "GET",
        base_url + "/server-info",
        headers={"X-Loopback-Token": token, "Accept": "application/json"},
        timeout=timeout,
        deadline=deadline,
    )
    server_info = _decode_server_info(
        response, base_url, expected_settings_path, expected_project_root,
    )
    _check_identity_paths(
        base_url,
        server_info,
        expected_settings_path=expected_settings_path,
        expected_project_root=expected_project_root,
    )
    outlives = health.get("jobs_outlive_ai_session")
    return _ProbeState(
        "ready",
        instance_id=health.get("instance_id") if isinstance(health.get("instance_id"), str) else None,
        jobs_outlive_ai_session=outlives if isinstance(outlives, bool) else None,
        lifetime_warning=(
            health.get("lifetime_warning")
            if isinstance(health.get("lifetime_warning"), str)
            else None
        ),
        settings_changed=server_info["settings_changed"],
        idle_shutdown_enabled=server_info["idle_shutdown_enabled"],
        server_info=server_info,
    )


def _probe_server_state(
    base_url: str,
    token: str,
    *,
    timeout: float = _STARTUP_TIMEOUT_SECONDS,
    expected_settings_path: Path | None = None,
    expected_project_root: Path | None = None,
) -> _ProbeState:
    """Return ``'absent'`` or a verified ready server; reject unknown identities."""
    probe_deadline = time.monotonic() + timeout

    def request(
        method: str, path: str, limit: float, *, headers: dict[str, str] | None = None,
    ) -> HttpResponse:
        now = time.monotonic()
        deadline = min(probe_deadline, now + limit)
        return _probe_http(
            method, base_url + path, headers=headers, timeout=max(0.0, deadline - now),
            deadline=deadline,
        )

    try:
        health = request("GET", "/health", timeout)
    except _ProbeTooLargeError as exc:
        raise _AutoStartError(str(exc)) from exc
    except ConnectionLostError:
        return _ProbeState("absent")
    except TransportError as exc:
        raise _AutoStartError(
            f"the server at {base_url} did not answer in time; it is probably busy. Nothing was "
            f"started or replaced, so retry shortly. ({exc})"
        ) from exc
    if health.status != 200:
        raise _AutoStartError(
            f"port at {base_url} answered /health with HTTP {health.status}; service is not Shotwright"
        )
    try:
        health_json = json.loads(health.body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise _AutoStartError(
            f"service at {base_url} returned non-JSON /health; it is not Shotwright ({exc})"
        ) from exc
    if (
        not isinstance(health_json, dict)
        or not isinstance(health_json.get("status"), str)
        or health_json.get("service") != "shotwright"
    ):
        raise _AutoStartError(f"service at {base_url} /health response is not Shotwright")
    raw_instance_id = health_json.get("instance_id")
    if raw_instance_id is not None and not isinstance(raw_instance_id, str):
        raise _AutoStartError(f"service at {base_url} /health response is not Shotwright")

    try:
        manifest = request(
            "GET",
            "/tool-manifest",
            _MANIFEST_PROBE_TIMEOUT_SECONDS,
            headers={
                "X-Loopback-Token": token,
                "Accept": "application/json",
                "X-Shotwright-Fresh-Readiness": "true",
            },
        )
    except _ProbeTooLargeError as exc:
        raise _AutoStartError(str(exc)) from exc
    except TransportError as exc:
        raise _AutoStartError(f"service at {base_url} did not answer /tool-manifest: {exc}") from exc
    if manifest.status == 401:
        raise _AutoStartError(
            f"existing Shotwright server at {base_url} rejected ${TOKEN_ENV}; "
            "ensure the server and MCP client share the same token"
        )
    if manifest.status != 200:
        raise _AutoStartError(
            f"service at {base_url} answered /tool-manifest with HTTP {manifest.status}; it is not Shotwright"
        )
    try:
        manifest_json = json.loads(manifest.body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise _AutoStartError(
            f"service at {base_url} returned invalid /tool-manifest JSON; it is not Shotwright ({exc})"
        ) from exc
    if not isinstance(manifest_json, dict) or not isinstance(manifest_json.get("tools"), list):
        raise _AutoStartError(f"service at {base_url} /tool-manifest is not Shotwright")

    try:
        auth_probe = request(
            "POST",
            "/health",
            timeout,
            headers={"X-Loopback-Token": token, "Accept": "application/json"},
        )
    except _ProbeTooLargeError as exc:
        raise _AutoStartError(str(exc)) from exc
    except TransportError as exc:
        raise _AutoStartError(f"service at {base_url} closed during token verification: {exc}") from exc
    if auth_probe.status == 401:
        raise _AutoStartError(
            f"existing Shotwright server at {base_url} rejected ${TOKEN_ENV}; "
            "ensure the server and MCP client share the same token"
        )
    if auth_probe.status != 405:
        raise _AutoStartError(
            f"service at {base_url} rejected auth probe or is not Shotwright (HTTP {auth_probe.status})"
        )
    try:
        auth_json = json.loads(auth_probe.body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise _AutoStartError(
            f"service at {base_url} returned non-JSON auth probe response; it is not Shotwright ({exc})"
        ) from exc
    if not isinstance(auth_json, dict) or auth_json.get("error") != "http_error":
        raise _AutoStartError(
            f"service at {base_url} returned unexpected auth probe response; it is not Shotwright"
        )
    remaining = probe_deadline - time.monotonic()
    if remaining <= 0:
        raise _AutoStartError(f"timed out after {timeout:g}s verifying server identity at {base_url}")
    try:
        return _probe_server_identity(
            base_url,
            token,
            expected_settings_path=expected_settings_path,
            expected_project_root=expected_project_root,
            timeout=remaining,
        )
    except _ProbeTooLargeError as error:
        raise _AutoStartError(str(error)) from error
    except TransportError as error:
        raise _AutoStartError(str(error)) from error


_CHILD_JOBS_LOCK = threading.Lock()
_CHILD_JOBS: dict[int, ChildProcessJob] = {}


def _register_child_job(process: subprocess.Popen[bytes], job: ChildProcessJob) -> None:
    with _CHILD_JOBS_LOCK:
        _CHILD_JOBS[id(process)] = job


def _pop_child_job(process: subprocess.Popen[bytes]) -> ChildProcessJob | None:
    with _CHILD_JOBS_LOCK:
        return _CHILD_JOBS.pop(id(process), None)


def _launch_server_command(
    settings_path: Path | None,
    project_root: Path | None = None,
    *,
    idle_shutdown: bool = True,
) -> list[str]:
    command = [sys.executable, "-m", "orchestrator.api.launch"]
    if idle_shutdown:
        command.append("--idle-shutdown")
    if settings_path is not None:
        command.extend(["--settings", str(settings_path)])
    if project_root is not None:
        command.extend(["--project-root", str(project_root)])
    return command


def _read_log_tail(
    log_path: Path,
    start_offset: int,
    token: str,
    *,
    sensitive_names: Sequence[str] = (),
    max_lines: int = 20,
    max_bytes: int = _LOG_TAIL_MAX_BYTES,
) -> str:
    try:
        with log_path.open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            file_size = handle.tell()
            floor = max(0, start_offset)
            if file_size <= floor:
                return "(no server output recorded)"
            read_from = max(floor, file_size - max_bytes)
            handle.seek(read_from)
            raw = handle.read(file_size - read_from)
    except OSError:
        return "(log file unreadable)"
    text = _redact_diagnostic(raw.decode("utf-8", errors="replace"), token, sensitive_names).strip()
    if not text:
        return "(no server output recorded)"
    return "\n".join(text.splitlines()[-max_lines:])


_SECRET_ENV_NAME = re.compile(
    r"(?:^|_)(?:TOKEN|API_KEY|APIKEY|SECRET|PASSWORD|CREDENTIALS?|ACCESS_KEY|KEY)(?:_|$)",
    re.IGNORECASE,
)


def _redact_diagnostic(text: str, token: str, sensitive_names: Sequence[str] = ()) -> str:
    """Remove the loopback token and values of known secret environment variables."""
    values = {token} if token else set()
    wanted_names = {TOKEN_ENV, "HF_TOKEN", *(name.upper() for name in sensitive_names)}
    for name, value in os.environ.items():
        if value and (name.upper() in wanted_names or _SECRET_ENV_NAME.search(name)):
            values.add(value)
    for value in sorted(values, key=len, reverse=True):
        text = redact(text, value)
    return text


class _BootstrapChannel:
    """The Windows bootstrap's private control pipe: the server it started and its early exit."""

    def __init__(self) -> None:
        self._pending = b""
        self.server: tuple[int, float] | None = None
        self.exit_code: int | None = None

    def read(self, stream: Any) -> None:
        try:
            data = read_available_pipe(stream.fileno())
        except (OSError, ValueError) as error:
            _LOGGER.warning("could not read the startup bootstrap control pipe: %s", error)
            return
        *lines, self._pending = (self._pending + data).split(b"\n")
        for line in lines:
            fields = line.split()
            if fields[:1] == [b"started"]:
                self.server = int(fields[1]), float(fields[2])
            elif fields[:1] == [b"exited"]:
                self.exit_code = int(fields[1])


def _server_process_exit(
    process: psutil.Process, expected_create_time: float,
) -> tuple[bool, int | None]:
    """Check the captured process identity and retain its exit code when available."""
    try:
        if abs(process.create_time() - expected_create_time) > 0.00001:
            return True, None
        if process.is_running():
            return False, None
    except psutil.NoSuchProcess:
        pass
    except psutil.AccessDenied:
        return False, None
    try:
        return True, process.wait(timeout=0)
    except psutil.TimeoutExpired:
        return False, None
    except psutil.Error:
        return True, None


def _release_process(process: subprocess.Popen[bytes]) -> None:
    for stream in (process.stdin, process.stdout, process.stderr):
        if stream is not None:
            try:
                stream.close()
            except OSError:
                pass
    try:
        process.wait(timeout=0)
    except (OSError, subprocess.TimeoutExpired):
        pass
    job = _pop_child_job(process)
    if job is not None:
        try:
            job.close()
        except OSError:
            pass


def _discard_blocked_bootstrap(
    process: subprocess.Popen[bytes],
    job: ChildProcessJob | None,
) -> None:
    """Close an unreleased startup gate and leave no bootstrap or Job handle behind."""
    gate = process.stdin
    if gate is not None:
        try:
            gate.close()
        except OSError:
            pass
        process.stdin = None
    registered_job = _pop_child_job(process)
    job = registered_job or job
    if job is not None:
        try:
            job.close()
        except OSError as error:
            _LOGGER.warning("could not close the unused startup Job Object: %s", error)
    try:
        process.wait(timeout=_CHILD_STOP_TIMEOUT_SECONDS)
    except (OSError, subprocess.TimeoutExpired):
        try:
            process.kill()
        except OSError:
            pass
        try:
            process.wait(timeout=_CHILD_STOP_TIMEOUT_SECONDS)
        except (OSError, subprocess.TimeoutExpired):
            _LOGGER.warning("could not stop the blocked Windows startup bootstrap")
    _release_process(process)


def _capture_process_descendants(
    process: subprocess.Popen[bytes], known_descendants: list[psutil.Process],
) -> None:
    """Remember descendants before a launcher stub exits and loses its process tree."""
    pid = getattr(process, "pid", None)
    if not isinstance(pid, int) or process.poll() is not None:
        return
    try:
        discovered = psutil.Process(pid).children(recursive=True)
    except psutil.NoSuchProcess:
        return
    except psutil.AccessDenied:
        _LOGGER.warning("could not inspect descendants of auto-started Shotwright server")
        return
    known_pids = {child.pid for child in known_descendants}
    known_descendants.extend(child for child in discovered if child.pid not in known_pids)


def _force_kill_process_tree(
    process: subprocess.Popen[bytes],
    *,
    known_descendants: list[psutil.Process] | None = None,
) -> None:
    job = _pop_child_job(process)
    if job is not None:
        try:
            job.terminate(1)
        except OSError as error:
            _LOGGER.warning(
                "could not terminate the auto-started Shotwright Job Object; "
                "falling back to psutil: %s",
                error,
            )
        else:
            try:
                process.wait(timeout=_CHILD_STOP_TIMEOUT_SECONDS)
            except (OSError, subprocess.TimeoutExpired) as error:
                _LOGGER.warning(
                    "could not confirm auto-started Shotwright Job Object shutdown; "
                    "falling back to psutil: %s",
                    error,
                )
            else:
                return
    if is_popen_process(process):
        stopped = kill_process_tree(
            process,
            grace_seconds=_CHILD_STOP_TIMEOUT_SECONDS,
            known_descendants=known_descendants,
        )
        if os.name != "nt":
            # MCP launches POSIX servers in a new session; the group remains addressable
            # after its leader exits, when psutil can no longer discover descendants.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError, OSError):
                pass
        if not stopped:
            _LOGGER.warning("could not confirm shutdown of the auto-started Shotwright process tree")
    else:
        # Keep socketless test doubles and embedders with a wrapped Popen compatible;
        # real adapter launches use the shared psutil process-tree supervisor above.
        if process.poll() is None:
            try:
                process.kill()
            except OSError:
                pass
        try:
            process.wait(timeout=_CHILD_STOP_TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired:
            pass


def _stop_owned_server(
    process: subprocess.Popen[bytes] | None,
    *,
    known_descendants: list[psutil.Process] | None = None,
) -> None:
    if process is None:
        return
    if process.poll() is not None:
        if is_popen_process(process) or known_descendants:
            _force_kill_process_tree(process, known_descendants=known_descendants)
        _release_process(process)
        return
    if process.stdin is not None:
        try:
            process.stdin.close()
        except (OSError, ValueError):
            pass
        try:
            process.wait(timeout=_CHILD_STOP_TIMEOUT_SECONDS)
            if is_popen_process(process) or known_descendants:
                _force_kill_process_tree(process, known_descendants=known_descendants)
            _release_process(process)
            return
        except subprocess.TimeoutExpired:
            pass
    if is_popen_process(process) or known_descendants or process.poll() is None:
        _force_kill_process_tree(process, known_descendants=known_descendants)
    _release_process(process)


def _resolve_autostart_log_dir(settings_path: Path | None, log_dir: Path | None) -> Path:
    if log_dir is not None:
        return log_dir
    if settings_path is not None:
        return Path(os.path.abspath(settings_path.expanduser())).parent
    return default_settings_dir()


def _settle_early_exit(
    process: subprocess.Popen[bytes],
    known_descendants: list[psutil.Process],
    *,
    base_url: str,
    token: str,
    settings_path: Path | None,
    project_root: Path | None,
    sensitive_names: Sequence[str],
    instance_id: str,
    deadline: float,
    failure: str,
    log_path: Path,
    start_offset: int,
) -> subprocess.Popen[bytes] | None:
    """Our launch ended early. Use a healthy server if one answers, else stop ours and raise.

    A concurrent launch may have won the port, so an early exit alone is not a failure.
    """
    probe_error: _AutoStartError | None = None
    state = None
    try:
        state = _probe_server_state(
            base_url, token,
            timeout=max(deadline - time.monotonic(), _HEALTH_PROBE_TIMEOUT_SECONDS),
            expected_settings_path=settings_path,
            expected_project_root=project_root,
        )
    except _AutoStartError as error:
        probe_error = error
    if state == "ready" and getattr(state, "instance_id", None) == instance_id:
        return process
    tail = _read_log_tail(log_path, start_offset, token, sensitive_names=sensitive_names)
    _stop_owned_server(process, known_descendants=known_descendants)
    if state == "ready":
        return None
    if probe_error is not None:
        failure = f"{failure}\n{probe_error}"
    raise _AutoStartError(f"{failure}\nLog: {log_path}\nLast output:\n{tail}") from probe_error


def _ensure_server_running(
    base_url: str,
    token: str,
    *,
    settings_path: Path | None,
    project_root: Path | None = None,
    launch_project_root: Path | None = None,
    sensitive_names: Sequence[str] = (),
    startup_timeout: float = _STARTUP_TIMEOUT_SECONDS,
    log_dir: Path | None = None,
    idle_shutdown: bool = True,
) -> subprocess.Popen[bytes] | None:
    """Connect to a healthy server or launch and own ``shotwright-serve``."""
    deadline = time.monotonic() + startup_timeout
    state = _probe_server_state(
        base_url,
        token,
        timeout=startup_timeout,
        expected_settings_path=settings_path,
        expected_project_root=project_root,
    )
    if state == "ready":
        return None
    if time.monotonic() >= deadline:
        raise _AutoStartError(f"timed out after {startup_timeout:g}s probing /health at {base_url}")

    try:
        config_root = ensure_root_directory(_resolve_autostart_log_dir(settings_path, log_dir))
        log_path = config_root.resolve("shotwright-serve.log")
    except ContainmentError as exc:
        raise _AutoStartError(f"Cannot prepare contained MCP log directory: {exc}") from exc
    start_offset = log_path.stat().st_size if log_path.exists() else 0

    instance_id = secrets.token_hex(16)
    if launch_project_root is None and idle_shutdown:
        command = _launch_server_command(settings_path)
    else:
        command = _launch_server_command(
            settings_path,
            launch_project_root,
            idle_shutdown=idle_shutdown,
        )
    # This trusted service child needs only the credentials named by its Settings,
    # plus its per-instance auth and lifetime controls. Do not copy unrelated tokens,
    # cloud credentials, or Python path injection into its environment. Explicitly
    # configured Freesound names are allowed here; ordinary workers still remove them.
    configured_credentials = tuple(dict.fromkeys(sensitive_names))
    env = scrub_worker_environment(
        sensitive_names=configured_credentials,
        allow_sensitive=configured_credentials,
    )
    env[TOKEN_ENV] = token
    env[INSTANCE_ID_ENV] = instance_id
    env.pop(JOBS_OUTLIVE_AI_SESSION_ENV, None)
    if os.name != "nt":
        # Popen's start_new_session creates a new session before the server runs.
        # The server compares its own SID with this measured client SID at startup.
        env[AI_SESSION_ID_ENV] = str(os.getsid(0))
    # Unbuffered output so a crash's last log lines (and uvicorn's stdout access log) reach shotwright-serve.log.
    env["PYTHONUNBUFFERED"] = "1"
    popen_kwargs: dict[str, Any] = {}
    if os.name == "nt":
        startupinfo = subprocess.STARTUPINFO()
        startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        startupinfo.wShowWindow = subprocess.SW_HIDE
        base_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(
            subprocess, "CREATE_NEW_PROCESS_GROUP", 0
        )
        breakaway_flag = getattr(subprocess, "CREATE_BREAKAWAY_FROM_JOB", 0x01000000)
        popen_kwargs["creationflags"] = base_flags | breakaway_flag
        popen_kwargs["startupinfo"] = startupinfo
        base_executable = getattr(sys, "_base_executable", None)
        if not isinstance(base_executable, str) or not base_executable:
            raise _AutoStartError("sys._base_executable is unavailable for the Windows startup gate")
        launch_command = [base_executable, "-c", _WINDOWS_AUTOSTART_BOOTSTRAP, *command]
    else:
        popen_kwargs["start_new_session"] = True
        launch_command = command
    # The Windows bootstrap stays behind a second gate until the adapter captures the
    # real server PID/create time and sees it healthy. It then exits, so parent-PID tree
    # cleanup cannot find the detached server through a live bootstrap descendant.
    with config_root.open_append_binary("shotwright-serve.log") as log_handle:
        bootstrap_job: ChildProcessJob | None = None
        known_descendants: list[psutil.Process] = []
        try:
            try:
                process = subprocess.Popen(
                    launch_command,
                    env=env,
                    stdin=subprocess.PIPE if os.name == "nt" else subprocess.DEVNULL,
                    stdout=subprocess.PIPE if os.name == "nt" else log_handle,
                    stderr=log_handle if os.name == "nt" else subprocess.STDOUT,
                    **popen_kwargs,
                )
            except PermissionError:
                if os.name != "nt":
                    raise
                # An outer host Job Object can prohibit breakaway even though Shotwright's
                # own job allows it. The server may then be stopped with this MCP host.
                _LOGGER.warning(
                    "the hosting Job Object denied CREATE_BREAKAWAY_FROM_JOB; the "
                    "Shotwright server may not outlive this MCP host/session"
                )
                popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(
                    subprocess, "CREATE_NEW_PROCESS_GROUP", 0
                )
                process = subprocess.Popen(
                    launch_command,
                    env=env,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=log_handle,
                    **popen_kwargs,
                )
        except Exception:
            if bootstrap_job is not None:
                bootstrap_job.close()
            raise

        if os.name == "nt" and is_popen_process(process):
            # Measured before the bootstrap joins any Shotwright job: a job it is in now was
            # inherited from the client's host, and its kill policy cannot be established.
            try:
                detached = not process_in_any_job(int(process._handle))  # type: ignore[attr-defined]
            except OSError as error:
                _LOGGER.warning("could not check the startup bootstrap's Job Objects: %s", error)
                detached = False
            try:
                bootstrap_job = ChildProcessJob(kill_on_close=False)
                bootstrap_job.assign(int(process._handle))  # type: ignore[attr-defined]
                _register_child_job(process, bootstrap_job)
            except Exception as error:  # noqa: BLE001 - never release an uncontained gate.
                _LOGGER.warning(
                    "could not establish the Windows startup Job Object; "
                    "the server was not started: %s",
                    error,
                )
                _discard_blocked_bootstrap(process, bootstrap_job)
                raise _AutoStartError(
                    "Cannot safely auto-start Shotwright: Windows process-tree containment "
                    "could not be established before startup."
                ) from error
            gate = process.stdin
            if gate is None:
                _stop_owned_server(process, known_descendants=known_descendants)
                raise _AutoStartError("Windows startup bootstrap did not expose its gate pipe")
            try:
                gate.write(bytes((1, int(detached))))
                gate.flush()
            except (OSError, ValueError) as error:
                try:
                    gate.close()
                except OSError:
                    pass
                process.stdin = None
                _capture_process_descendants(process, known_descendants)
                _stop_owned_server(process, known_descendants=known_descendants)
                raise _AutoStartError("Could not release the Windows startup bootstrap gate") from error

    windows_bootstrap = os.name == "nt" and is_popen_process(process)
    if os.name != "nt" and is_popen_process(process):
        try:
            server_process: psutil.Process | None = psutil.Process(process.pid)
            server_create_time: float | None = server_process.create_time()
        except psutil.Error:
            server_process = None
            server_create_time = None
    else:
        server_process = None
        server_create_time = None
    bootstrap_released = False
    channel = _BootstrapChannel()
    settle = functools.partial(
        _settle_early_exit, process, known_descendants,
        base_url=base_url, token=token, settings_path=settings_path, project_root=project_root,
        sensitive_names=sensitive_names,
        instance_id=instance_id, deadline=deadline,
        log_path=log_path, start_offset=start_offset,
    )
    _capture_process_descendants(process, known_descendants)
    while True:
        _capture_process_descendants(process, known_descendants)
        exit_code = process.poll()
        if windows_bootstrap and process.stdout is not None:
            # Read after poll, so an exited bootstrap's last message is not missed.
            channel.read(process.stdout)
        if channel.server is not None:
            server_pid, created = channel.server
            if channel.exit_code is not None:
                return settle(failure=(
                    f"auto-started Shotwright server PID {server_pid} (create time {created:.6f}) "
                    f"exited during startup with exit code {channel.exit_code}."
                ))
            if server_process is None:
                try:
                    candidate = psutil.Process(server_pid)
                    if abs(candidate.create_time() - created) <= 0.00001:
                        server_process = candidate
                        server_create_time = created
                except psutil.Error:
                    pass  # already gone: the bootstrap reports its exit code next
        # Until the handoff the Windows bootstrap watches the server and reports its exit.
        watching = not windows_bootstrap or bootstrap_released
        if watching and server_process is not None and server_create_time is not None:
            exited, server_exit_code = _server_process_exit(server_process, server_create_time)
            if exited:
                exit_text = (
                    f"exit code {server_exit_code}"
                    if server_exit_code is not None else "an unavailable exit code"
                )
                return settle(failure=(
                    f"auto-started Shotwright server PID {server_process.pid} "
                    f"(create time {server_create_time:.6f}) exited during startup with {exit_text}."
                ))
        if exit_code is not None and windows_bootstrap and not bootstrap_released:
            return settle(failure=(
                f"Shotwright startup bootstrap exited with code {exit_code} before the server became healthy."
            ))
        if exit_code is not None and os.name != "nt":
            return settle(failure=(
                f"shotwright-serve exited with code {exit_code} before the server became healthy."
            ))
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            _stop_owned_server(process, known_descendants=known_descendants)
            tail = _read_log_tail(log_path, start_offset, token, sensitive_names=sensitive_names)
            raise _AutoStartError(
                f"timed out after {startup_timeout:g}s waiting for shotwright-serve at {base_url}.\n"
                f"Log: {log_path}\nLast output:\n{tail}"
            )
        try:
            probe = _probe_server_state(
                base_url,
                token,
                timeout=remaining,
                expected_settings_path=settings_path,
                expected_project_root=project_root,
            )
        except _AutoStartError as error:
            _stop_owned_server(process, known_descendants=known_descendants)
            tail = _read_log_tail(log_path, start_offset, token, sensitive_names=sensitive_names)
            raise _AutoStartError(f"{error}\nLog: {log_path}\nLast output:\n{tail}") from error
        if probe == "ready":
            reported_id = getattr(probe, "instance_id", None)
            if reported_id == instance_id:
                if windows_bootstrap and not bootstrap_released:
                    if server_process is None or process.stdin is None:
                        time.sleep(min(_STARTUP_POLL_INTERVAL_SECONDS, remaining))
                        continue
                    try:
                        process.stdin.write(b"\x02")
                        process.stdin.flush()
                        process.stdin.close()
                    except (OSError, ValueError) as error:
                        _stop_owned_server(process, known_descendants=known_descendants)
                        raise _AutoStartError(
                            "Could not detach the healthy Windows Shotwright server from its startup bootstrap"
                        ) from error
                    process.stdin = None
                    bootstrap_released = True
                    time.sleep(min(_STARTUP_POLL_INTERVAL_SECONDS, remaining))
                    continue
                if windows_bootstrap and process.poll() is None:
                    # Wait until the acknowledged bootstrap has exited before returning.
                    time.sleep(min(_STARTUP_POLL_INTERVAL_SECONDS, remaining))
                    continue
                if windows_bootstrap and process.stdout is not None:
                    process.stdout.close()  # the bootstrap has exited; its channel is done
                    process.stdout = None
                return process
            # A healthy Shotwright answered with a different (or no) instance id, or our
            # child has already exited: connect as non-owner and stop our own child.
            _stop_owned_server(process, known_descendants=known_descendants)
            return None
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            _stop_owned_server(process, known_descendants=known_descendants)
            tail = _read_log_tail(log_path, start_offset, token, sensitive_names=sensitive_names)
            raise _AutoStartError(
                f"timed out after {startup_timeout:g}s waiting for shotwright-serve at {base_url}.\n"
                f"Log: {log_path}\nLast output:\n{tail}"
            )
        time.sleep(min(_STARTUP_POLL_INTERVAL_SECONDS, remaining))


def main(argv: Sequence[str] | None = None) -> int:
    parser = _NonEchoingParser(
        prog="shotwright-mcp",
        description=f"MCP stdio server for a running orchestrator; the token comes from ${TOKEN_ENV}.",
    )
    parser.add_argument("--settings", help="settings.toml; the server address is read from it")
    parser.add_argument("--project-root", type=Path, help="project root expected from the server")
    parser.add_argument(
        "--timeout", type=float, default=_DEFAULT_TIMEOUT_SECONDS,
        help=(
            "seconds to wait per request and for MCP startup "
            f"(default: %(default)s, startup capped at {_STARTUP_TIMEOUT_SECONDS:g}s)"
        ),
    )
    parser.add_argument(
        "--no-auto-start", action="store_true",
        help="do not launch shotwright-serve; the server identity is still checked before use",
    )
    arguments = list(sys.argv[1:] if argv is None else argv)
    try:
        token = read_token(arguments)
    except TokenError as error:
        print(error, file=sys.stderr)
        return 2
    try:
        args = parser.parse_args(arguments)
    except _UsageError:
        parser.print_usage(sys.stderr)
        print(f"{parser.prog}: invalid arguments (values are not echoed). The token is read "
              f"from ${TOKEN_ENV}, never from the command line.", file=sys.stderr)
        return 2
    if not args.timeout > 0:
        print("--timeout must be a positive number of seconds.", file=sys.stderr)
        return 2
    def load_target() -> _Target:
        # Only the address and files are needed, so the binary and directory checks that
        # guard starting the server itself are skipped.
        resolved = resolve_settings(args.settings, verify_paths=False)
        settings = resolved.settings
        if args.project_root is not None:
            settings = settings.model_copy(update={"project_root": args.project_root})
        project_root = _resolved_identity_path(settings.project_root)
        assert project_root is not None
        return _Target(
            _base_url(settings),
            _resolved_identity_path(resolved.path),
            project_root,
            tuple(settings.credentials.values()),
            args.project_root,
        )

    try:
        target = load_target()
    except SettingsError as error:
        print(_redact_diagnostic(str(error), token), file=sys.stderr)
        return 2
    owned_servers: list[subprocess.Popen[bytes]] = []

    def ensure_server(wanted: _Target) -> subprocess.Popen[bytes] | None:
        return _ensure_server_running(
            wanted.base_url,
            token,
            settings_path=wanted.settings_path,
            project_root=wanted.project_root,
            launch_project_root=args.project_root,
            sensitive_names=wanted.sensitive_names,
            startup_timeout=min(args.timeout, _STARTUP_TIMEOUT_SECONDS),
            log_dir=(
                wanted.settings_path.parent
                if wanted.settings_path is not None
                else default_settings_dir()
            ),
        )

    try:
        if not args.no_auto_start:
            owned_server = ensure_server(target)
            if owned_server is not None:
                owned_servers.append(owned_server)
        initial_state = _probe_server_state(
            target.base_url,
            token,
            timeout=min(args.timeout, _STARTUP_TIMEOUT_SECONDS),
            expected_settings_path=target.settings_path,
            expected_project_root=target.project_root,
        )
        if initial_state == "ready" and initial_state.settings_changed:
            print(_settings_changed_warning(
                target.base_url, target.settings_path, target.project_root,
                start_root=target.root_override,
            ), file=sys.stderr)
    except _AutoStartError as error:
        while owned_servers:
            _stop_owned_server(owned_servers.pop())
        print(
            _redact_diagnostic(str(error), token, target.sensitive_names),
            file=sys.stderr,
        )
        return 2
    except Exception as error:  # noqa: BLE001 - report unexpected startup failures safely.
        while owned_servers:
            _stop_owned_server(owned_servers.pop())
        print(
            _redact_diagnostic(
                f"Shotwright startup failed: {type(error).__name__}: {error}",
                token,
                target.sensitive_names,
            ),
            file=sys.stderr,
        )
        return 2

    transport = LoopbackTransport(
        target.base_url,
        token,
        timeout=args.timeout,
        target=target,
        load_target=load_target,
        verified=initial_state == "ready",
    )

    def _restart_owned_server() -> bool:
        # Ownership is dynamic: a previous restart can discover and adopt another live
        # server. Once that happens this adapter must not start or replace it later.
        if not owned_servers:
            return False
        while owned_servers:
            _release_process(owned_servers.pop())
        restarted = ensure_server(transport.reload())
        if restarted is not None:
            owned_servers.append(restarted)
            return True
        return False

    restart_callback = (
        _restart_owned_server if (not args.no_auto_start and bool(owned_servers)) else None
    )
    try:
        serve_stdio(
            McpServer(transport, restart_server=restart_callback),
            sys.stdin.buffer,
            sys.stdout.buffer,
        )
    except BrokenPipeError:
        pass  # the client closed its end; there is nobody left to answer
    finally:
        while owned_servers:
            _release_process(owned_servers.pop())
    return 0


if __name__ == "__main__":
    sys.exit(main())
