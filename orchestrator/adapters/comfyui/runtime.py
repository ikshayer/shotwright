"""Loopback ComfyUI transport, launch command, and resident worker supervisor."""
from __future__ import annotations

import json
import logging
import math
import os
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
import weakref
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType

import psutil

from orchestrator.adapters.worker_supervision import kill_process_tree
from orchestrator.jobs.process_lifetime import process_tree_exited
from orchestrator.jobs.lease import ComfyWorkerControl
from orchestrator.platform.errors import JobError, JobErrorKind
from orchestrator.platform.settings import Settings
from orchestrator.platform.worker_env import scrub_worker_environment

COMFYUI_VERSION = "0.44.0"

_log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ComfyUIProfile:
    """Install and launch policy for one owned ComfyUI runtime."""

    root: Path
    python_exe: Path
    port: int
    extra_env: Mapping[str, str] = field(default_factory=dict)
    custom_nodes_enabled: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.root, Path) or not self.root.is_absolute():
            raise ValueError("ComfyUI profile root must be an absolute path")
        if not isinstance(self.python_exe, Path) or not self.python_exe.is_absolute():
            raise ValueError("ComfyUI profile Python executable must be an absolute path")
        if type(self.port) is not int or not 1 <= self.port <= 65535:
            raise ValueError("invalid ComfyUI profile port")
        if type(self.custom_nodes_enabled) is not bool:
            raise ValueError("custom_nodes_enabled must be a boolean")
        if not isinstance(self.extra_env, Mapping) or any(
                not isinstance(key, str) or not key or "=" in key or "\0" in key
                or not isinstance(value, str) or "\0" in value
                for key, value in self.extra_env.items()):
            raise ValueError("ComfyUI profile extra_env must map safe names to strings")
        object.__setattr__(self, "extra_env", MappingProxyType(dict(self.extra_env)))


def main_comfyui_profile(settings: Settings) -> ComfyUIProfile:
    """Build the unchanged main ComfyUI profile from existing binary settings."""
    root = settings.binaries.comfyui_root
    return ComfyUIProfile(
        root=root,
        python_exe=root / "python_embeded" / "python.exe",
        port=settings.binaries.comfyui_port,
    )


class HttpTransport:
    def __init__(self, port: int) -> None:
        if not 1 <= port <= 65535:
            raise ValueError("invalid ComfyUI port")
        self.port = port

    def request(self, method: str, path: str, payload: dict | None = None, *, timeout: float = 5.0) -> dict:
        if (not path.startswith("/") or path.startswith("//") or ":" in path or "\\" in path
                or method not in {"GET", "POST"} or not math.isfinite(timeout) or timeout <= 0):
            raise ValueError("only bounded relative API paths are allowed")
        data = None if payload is None else json.dumps(payload, allow_nan=False).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", data=data, method=method,
                                     headers={"Content-Type": "application/json"})
        opener = urllib.request.build_opener(_NoRedirect(), urllib.request.ProxyHandler({}))
        try:
            with opener.open(req, timeout=timeout) as response:
                raw = response.read()
        except urllib.error.HTTPError as exc:
            if exc.code == 429:
                kind = JobErrorKind.PROVIDER_RATE_LIMIT
            elif 400 <= exc.code < 500:
                kind = JobErrorKind.PROVIDER_HTTP_4XX
            else:
                kind = JobErrorKind.WORKER_UNREACHABLE
            raise JobError(kind, f"ComfyUI HTTP {exc.code}", cause=exc) from exc
        except (OSError, urllib.error.URLError, TimeoutError) as exc:
            raise JobError(JobErrorKind.WORKER_UNREACHABLE, f"ComfyUI request failed: {exc}", cause=exc) from exc
        if not raw.strip():
            return {}
        try:
            body = json.loads(raw)
        except (UnicodeDecodeError, ValueError) as exc:
            raise JobError(JobErrorKind.CORRUPT_ARTIFACT, "ComfyUI returned invalid JSON", cause=exc) from exc
        if not isinstance(body, dict):
            raise JobError(JobErrorKind.CORRUPT_ARTIFACT, "ComfyUI response is not a JSON object")
        return body


HISTORY_POLL_TIMEOUT = 30.0
HISTORY_POLL_BACKOFF = 2.0
HISTORY_UNKNOWN_LIVENESS_LIMIT = 600.0


class HistoryPollGuard:
    """Tolerate slow or briefly unreachable ComfyUI history polls while the worker lives.

    A busy worker (CPU/GIL-bound post-processing) can miss a short HTTP timeout; that is not
    a dead worker. Only a worker whose process has exited, or (when liveness is unknowable)
    ten minutes of uninterrupted failures, fails the job. HTTP answers are never swallowed.
    """

    def __init__(self, transport: HttpTransport, worker: object, *,
                 note: Callable[[str], None] | None = None,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.transport, self.worker, self._note, self._clock = transport, worker, note, clock
        self._failing_since: float | None = None

    def poll(self, prompt_id: str) -> dict | None:
        """Return the history response, or None after a transient failure (caller backs off)."""
        try:
            response = self.transport.request("GET", f"/history/{prompt_id}", timeout=HISTORY_POLL_TIMEOUT)
        except JobError as exc:
            if exc.kind is not JobErrorKind.WORKER_UNREACHABLE or str(exc).startswith("ComfyUI HTTP"):
                raise
            now = self._clock()
            if self._failing_since is None:
                self._failing_since = now
            pid = getattr(self.worker, "child_pid", _UNKNOWN)
            if pid is None:
                code = getattr(self.worker, "child_returncode", None)
                raise JobError(JobErrorKind.WORKER_UNREACHABLE,
                               f"ComfyUI worker process exited (exit code {code}) while waiting for history: {exc}",
                               cause=exc) from exc
            if pid is _UNKNOWN and now - self._failing_since >= HISTORY_UNKNOWN_LIVENESS_LIMIT:
                raise JobError(JobErrorKind.WORKER_UNREACHABLE,
                               f"ComfyUI history polls failed continuously for {now - self._failing_since:.0f} s "
                               f"and worker liveness cannot be determined: {exc}", cause=exc) from exc
            message = f"history poll failed ({exc}); worker still running, retrying"
            (self._note or _log.warning)(message)
            return None
        self._failing_since = None
        return response


_UNKNOWN = object()


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args: object, **kwargs: object) -> None:
        return None


def build_command(settings: Settings | None = None, *, profile: ComfyUIProfile | None = None,
                  runtime_dir: Path, model_config: Path, gpu_device: int,
                  memory_mode: str) -> list[str]:
    """Build the launch command for a profile, retaining the legacy main-profile call."""
    if profile is None:
        if settings is None:
            raise ValueError("settings or an explicit ComfyUI profile is required")
        profile = main_comfyui_profile(settings)
    command = [str(profile.python_exe), "-s", "-B",
               str(profile.root / "ComfyUI" / "main.py"), "--listen", "127.0.0.1",
               "--port", str(profile.port), "--disable-auto-launch",
               "--preview-method", "none"]
    if not profile.custom_nodes_enabled:
        command.append("--disable-all-custom-nodes")
    command.extend(["--disable-api-nodes", "--cuda-device", str(gpu_device), "--base-directory", str(runtime_dir),
               "--input-directory", str(runtime_dir / "input"), "--output-directory", str(runtime_dir / "output"),
               "--temp-directory", str(runtime_dir / "temp"), "--user-directory", str(runtime_dir / "user"),
               "--front-end-root", str(runtime_dir / "frontend"), "--extra-model-paths-config", str(model_config),
               "--database-url", "sqlite:///:memory:", "--cache-none"])
    if memory_mode == "lowvram": command.append("--lowvram")
    elif memory_mode == "novram": command.append("--novram")
    elif memory_mode != "normal": raise ValueError("unsupported memory mode")
    if gpu_device < 0: raise ValueError("gpu_device must be nonnegative")
    return command


_PORT_OWNERS_LOCK = threading.Lock()
_PORT_OWNERS: dict[tuple[str, int], weakref.ref[OwnedComfyWorker]] = {}


def _port_owner_key(profile: ComfyUIProfile) -> tuple[str, int]:
    return (os.path.normcase(os.path.realpath(str(profile.root))), profile.port)


def _find_listening_pid(port: int) -> tuple[int | None, str | None]:
    try:
        for conn in psutil.net_connections(kind="inet"):
            if (
                conn.status == psutil.CONN_LISTEN
                and conn.laddr
                and getattr(conn.laddr, "port", None) == port
            ):
                ip = getattr(conn.laddr, "ip", "")
                if ip in {"127.0.0.1", "0.0.0.0", "::1", "::", ""}:
                    pid = conn.pid
                    if pid:
                        try:
                            name = psutil.Process(pid).name()
                        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.Error):
                            name = None
                        return pid, name
    except (psutil.Error, OSError):
        pass
    return None, None


class OwnedComfyWorker(ComfyWorkerControl):
    """Lease supervisor PID is this process; an owned child is started lazily."""
    def __init__(self, command_factory: Callable[[], list[str]], transport: HttpTransport, *,
                 popen: Callable[..., subprocess.Popen[bytes]], runtime_dir: Path, server_log: Path,
                 cwd: Path | None = None, port: int | None = None,
                 profile: ComfyUIProfile | None = None,
                 sensitive_names: Iterable[str] = (),
                 runtime_process_state: Callable[[str, int | None], None] | None = None) -> None:
        if profile is None:
            if cwd is None or port is None:
                raise ValueError("legacy ComfyUI worker construction requires cwd and port")
            root = cwd.parent
            profile = ComfyUIProfile(
                root=root,
                python_exe=root / "python_embeded" / "python.exe",
                port=port,
            )
        else:
            if port is not None and port != profile.port:
                raise ValueError("worker port must match the ComfyUI profile")
            if cwd is not None and cwd != profile.root / "ComfyUI":
                raise ValueError("worker cwd must match the ComfyUI profile root")
            port = profile.port
            cwd = profile.root / "ComfyUI"
        assert cwd is not None and port is not None
        super().__init__([str(profile.python_exe)], port=port, cwd=cwd)
        self.command_factory, self.transport, self._popen = command_factory, transport, popen
        self.profile = profile
        self.sensitive_names = tuple(sensitive_names)
        self.runtime_dir, self.port, self.server_log = runtime_dir, port, server_log
        self.runtime_process_state = runtime_process_state
        self._child: subprocess.Popen[bytes] | None = None
        self._known_descendants: list[psutil.Process] = []
        self._identity: object | None = None
        self._lock = threading.RLock()
        self._closed = False
        self._attempt_thread: threading.Thread | None = None
        self._attempt_stop: threading.Event | None = None
        self._callback_thread: threading.Thread | None = None
        self._callback_epoch: object | None = None
        self._callback_token: str | None = None
        self._epoch: object | None = None
        self._accepting = False
        self._lease_provider: Callable[[], object] | None = None
        self._blocked_tokens: set[str] = set()
        self._interrupt_active: Callable[[], None] | None = None
        self._log_stream = None
        self._unsafe_stop = False
        self._endpoint_verified = False
        self._launch_argv: tuple[str, ...] = ()
        self._gpu_index = 0

    def pid(self) -> int | None:
        return os.getpid()

    @property
    def child_pid(self) -> int | None:
        with self._lock:
            return self._child.pid if self._child is not None and self._child.poll() is None else None

    @property
    def child_returncode(self) -> int | None:
        with self._lock:
            return self._child.poll() if self._child is not None else None

    @property
    def has_unconfirmed_process_tree(self) -> bool:
        """Whether an owned child or captured descendant still needs a stop confirmation."""
        with self._lock:
            return self._child is not None or bool(self._known_descendants)

    @property
    def endpoint_verified(self) -> bool:
        return self._endpoint_verified and self.child_pid is not None

    def verify_endpoint(self) -> dict:
        child = self._child
        if child is None or child.poll() is not None:
            raise JobError(JobErrorKind.WORKER_UNREACHABLE, "owned ComfyUI child is not alive")
        stats = self.transport.request("GET", "/system_stats", timeout=2.0)
        if not isinstance(stats, dict) or not isinstance(stats.get("system"), dict):
            raise JobError(JobErrorKind.CORRUPT_ARTIFACT, "ComfyUI ownership response is malformed")
        system = stats["system"]
        version = str(system.get("comfyui_version", ""))
        if version != COMFYUI_VERSION or not _endpoint_matches(system.get("argv"), self.runtime_dir, self.port, self._gpu_index):
            if not self.terminate(interrupt=False):
                self._unsafe_stop = True
                raise JobError(JobErrorKind.WORKER_UNREACHABLE,
                               "ComfyUI endpoint changed ownership and owned child termination is unconfirmed")
            self._endpoint_verified = False
            raise JobError(JobErrorKind.WORKER_UNREACHABLE, "ComfyUI endpoint no longer matches owned launch")
        self._endpoint_verified = True
        return stats

    def _stop_other_owned_port_workers(self) -> None:
        key = _port_owner_key(self.profile)
        with _PORT_OWNERS_LOCK:
            others: list[OwnedComfyWorker] = []
            for entry_key, ref in list(_PORT_OWNERS.items()):
                worker = ref()
                if worker is None:
                    _PORT_OWNERS.pop(entry_key, None)
                    continue
                if worker is not self and entry_key == key:
                    others.append(worker)
        for other in others:
            if other.child_pid is not None or other.has_unconfirmed_process_tree:
                if not other.terminate(interrupt=False):
                    raise JobError(
                        JobErrorKind.WORKER_UNREACHABLE,
                        f"previous owned ComfyUI child on port {self.port} could not be stopped before hand-off",
                    )

    def _stop_owned_worker_for_pid(self, pid: int | None) -> bool:
        if pid is None:
            return False
        with _PORT_OWNERS_LOCK:
            matches = [
                ref()
                for ref in list(_PORT_OWNERS.values())
                if (w := ref()) is not None and w is not self and w.child_pid == pid
            ]
        stopped_any = False
        for other in matches:
            if not other.terminate(interrupt=False):
                raise JobError(
                    JobErrorKind.WORKER_UNREACHABLE,
                    f"previous owned ComfyUI child (PID {pid}) on port {self.port} could not be stopped before hand-off",
                )
            stopped_any = True
        return stopped_any

    def _register_port_owner(self) -> None:
        key = _port_owner_key(self.profile)
        with _PORT_OWNERS_LOCK:
            _PORT_OWNERS[key] = weakref.ref(self)

    def _unregister_port_owner(self) -> None:
        key = _port_owner_key(self.profile)
        with _PORT_OWNERS_LOCK:
            ref = _PORT_OWNERS.get(key)
            if ref is not None and ref() is self:
                _PORT_OWNERS.pop(key, None)

    def ensure_ready(self, identity: object, guard: Callable[[], None] | None = None) -> dict:
        reusable: subprocess.Popen[bytes] | None = None
        if guard is not None: guard()
        with self._lock:
            if self._closed: raise JobError(JobErrorKind.CANCELLED, "worker is closed")
            if self._child is not None and self._child.poll() is None and self._identity == identity:
                reusable = self._child
            if reusable is not None:
                child = reusable
            else:
                self._endpoint_verified = False
                if self._child is not None and not self._stop_child():
                    self._unsafe_stop = True
                    raise JobError(JobErrorKind.WORKER_UNREACHABLE, "old ComfyUI child could not be stopped")
                self._stop_other_owned_port_workers()
                if _port_open(self.port):
                    pid, proc_name = _find_listening_pid(self.port)
                    if not self._stop_owned_worker_for_pid(pid) or _port_open(self.port):
                        pid, proc_name = _find_listening_pid(self.port)
                        owner_desc = (
                            f" (PID {pid}" + (f", {proc_name}" if proc_name else "") + ")"
                            if pid is not None
                            else ""
                        )
                        remedy = (
                            f"Stop process PID {pid} (e.g. `taskkill /PID {pid} /F` on Windows or `kill {pid}`) "
                            f"to free port {self.port}, or configure another binaries.comfyui_port."
                            if pid is not None
                            else f"Stop the process listening on 127.0.0.1:{self.port} or configure another binaries.comfyui_port."
                        )
                        raise JobError(
                            JobErrorKind.WORKER_UNREACHABLE,
                            f"ComfyUI port {self.port} is occupied by an unowned process{owner_desc}. {remedy}",
                        )
                if guard is not None: guard()
                if self.runtime_process_state is not None:
                    self.runtime_process_state("starting", None)
                try:
                    command = self.command_factory()
                    self._launch_argv = tuple(command)
                    self._gpu_index = _flag_value(command, "--cuda-device", "")
                    self._log_stream = self.server_log.open("ab", buffering=0)
                    self._child = self._popen(command, cwd=str(self._cwd), stdin=subprocess.DEVNULL,
                                              stdout=self._log_stream, stderr=subprocess.STDOUT, shell=False,
                                              env=_offline_env(
                                                  self.runtime_dir, self.profile.extra_env,
                                                  sensitive_names=self.sensitive_names,
                                              ))
                    self._known_descendants = []
                    self._register_port_owner()
                except OSError as exc:
                    if self._log_stream is not None:
                        self._log_stream.close(); self._log_stream = None
                    if self.runtime_process_state is not None:
                        try:
                            self.runtime_process_state("stopped", None)
                        except Exception as marker_error:  # noqa: BLE001 - preserve launch failure and report marker failure.
                            exc.add_note(
                                f"runtime ownership marker update also failed: "
                                f"{type(marker_error).__name__}: {marker_error}"
                            )
                    raise JobError(JobErrorKind.WORKER_UNREACHABLE, f"ComfyUI launch failed: {exc}", cause=exc) from exc
                self._identity = identity
                child = self._child
                if self.runtime_process_state is not None:
                    try:
                        self.runtime_process_state("running", child.pid)
                    except Exception as exc:
                        if not self._stop_child():
                            self._unsafe_stop = True
                            raise JobError(
                                JobErrorKind.WORKER_UNREACHABLE,
                                "ComfyUI child could not be stopped after runtime ownership recording failed",
                                cause=exc,
                            ) from exc
                        raise JobError(
                            JobErrorKind.WORKER_UNREACHABLE,
                            "ComfyUI child runtime ownership could not be recorded",
                            cause=exc,
                        ) from exc
        if guard is not None:
            try: guard()
            except Exception as exc:
                if not self.terminate(interrupt=False):
                    self._unsafe_stop = True
                    raise JobError(JobErrorKind.WORKER_UNREACHABLE,
                                   "ComfyUI child survived a cancelled readiness check", cause=exc) from exc
                raise
        try:
            result = self._wait_ready(child, guard)
            self._endpoint_verified = True
            return result
        except Exception:
            self._endpoint_verified = False
            if not self._stop_child():
                self._unsafe_stop = True
                raise JobError(JobErrorKind.WORKER_UNREACHABLE,
                               "ComfyUI endpoint failed ownership verification and owned child would not stop")
            raise

    def activate(self, epoch: object, lease_provider: Callable[[], object], interrupt: Callable[[], None]) -> None:
        with self._lock:
            if self._accepting:
                raise RuntimeError("ComfyUI supervisor already has an active epoch")
            self._epoch, self._accepting, self._lease_provider = epoch, True, lease_provider
            self._interrupt_active = interrupt

    def begin_attempt(self, epoch: object, token: str, thread: threading.Thread, stop: threading.Event) -> None:
        with self._lock:
            lease = self._lease_provider() if self._lease_provider else None
            record = getattr(lease, "_record", None)
            if (not self._accepting or epoch is not self._epoch or token in self._blocked_tokens
                    or not getattr(lease, "_owned", False) or not isinstance(record, dict)
                    or record.get("token") != token or stop.is_set()):
                raise JobError(JobErrorKind.CANCELLED, "ComfyUI attempt fenced by epoch or lease")
            if self._attempt_thread is not None and self._attempt_thread.is_alive():
                raise RuntimeError("ComfyUI attempt thread is already active")
            self._attempt_thread, self._attempt_stop = thread, stop
            # Starting while holding the admission lock prevents unload/timeout from
            # observing a registered-but-not-started thread and returning before it runs.
            try:
                thread.start()
            except RuntimeError:
                self._attempt_thread, self._attempt_stop = None, None
                raise

    def begin_callback(self, epoch: object, token: str, thread: threading.Thread) -> None:
        with self._lock:
            lease = self._lease_provider() if self._lease_provider else None
            record = getattr(lease, "_record", None)
            if (not self._accepting or epoch is not self._epoch or token in self._blocked_tokens
                    or not getattr(lease, "_owned", False) or not isinstance(record, dict)
                    or record.get("token") != token):
                raise JobError(JobErrorKind.CANCELLED, "ComfyUI queue callback fenced by epoch or lease")
            if self._callback_thread is not None and self._callback_thread.is_alive() and self._callback_thread is not thread:
                raise JobError(JobErrorKind.WORKER_UNREACHABLE, "previous queue callback has not quiesced")
            self._callback_thread, self._callback_epoch, self._callback_token = thread, epoch, token

    def deactivate(self, epoch: object) -> bool:
        with self._lock:
            if self._epoch is not epoch:
                return True
            self._accepting = False
            if self._attempt_stop is not None: self._attempt_stop.set()
            attempt, callback = self._attempt_thread, self._callback_thread
            self._epoch, self._lease_provider = None, None
        current = threading.current_thread()
        for thread in (attempt, callback):
            if thread is not None and thread is not current:
                thread.join(timeout=8)
        return all(thread is None or thread is current or not thread.is_alive() for thread in (attempt, callback))

    def clear_attempt(self, thread: threading.Thread) -> None:
        with self._lock:
            if self._attempt_thread is thread:
                self._attempt_thread, self._attempt_stop = None, None

    def request_stop(self, epoch: object, token: str) -> None:
        with self._lock:
            if epoch is not self._epoch:
                return
            self._blocked_tokens.add(token)
            if self._attempt_stop is not None:
                self._attempt_stop.set()

    def request_queue_stop(self) -> None:
        """Fence the active queue token without blocking on attempt teardown."""
        with self._lock:
            epoch = self._epoch
            lease = self._lease_provider() if self._lease_provider else None
            record = getattr(lease, "_record", None)
            token = record.get("token") if isinstance(record, dict) else None
        if epoch is not None and isinstance(token, str):
            self.request_stop(epoch, token)

    def publish(self, epoch: object, token: str, writer: Callable[[], None]) -> None:
        """Linearize success artifacts against unload and token release."""
        with self._lock:
            lease = self._lease_provider() if self._lease_provider else None
            record = getattr(lease, "_record", None)
            persisted = record.get("token") if isinstance(record, dict) else None
            if (not self._accepting or epoch is not self._epoch or token in self._blocked_tokens
                    or not getattr(lease, "_owned", False) or persisted != token
                    or self._attempt_stop is None or self._attempt_stop.is_set()):
                raise JobError(JobErrorKind.CANCELLED, "success publication fenced by epoch or lease")
            writer()

    def _wait_ready(self, child: subprocess.Popen[bytes], guard: Callable[[], None] | None) -> dict:
        while True:
            if guard is not None:
                guard()
            if child.poll() is not None:
                raise JobError(JobErrorKind.WORKER_UNREACHABLE, f"ComfyUI exited during startup ({child.returncode})")
            try:
                stats = self.transport.request("GET", "/system_stats", timeout=2.0)
            except JobError as exc:
                if exc.kind is not JobErrorKind.WORKER_UNREACHABLE: raise
                time.sleep(.25)
                continue
            system = stats.get("system")
            if not isinstance(system, dict):
                raise JobError(JobErrorKind.CORRUPT_ARTIFACT, "ComfyUI system_stats lacks system metadata")
            version = str(system.get("comfyui_version", stats.get("comfyui_version", "")))
            if version != COMFYUI_VERSION:
                raise JobError(JobErrorKind.WORKER_UNREACHABLE, f"unexpected ComfyUI version {version!r}")
            server_argv = system.get("argv")
            if not _endpoint_matches(server_argv, self.runtime_dir, self.port, self._gpu_index):
                raise JobError(JobErrorKind.WORKER_UNREACHABLE,
                               "ComfyUI endpoint argv does not match this owned launch")
            if child.poll() is not None:
                raise JobError(JobErrorKind.WORKER_UNREACHABLE, "ComfyUI exited after readiness")
            return stats

    def unload(self) -> None:
        if self._unsafe_stop:
            if not self.terminate(interrupt=False):
                raise JobError(JobErrorKind.WORKER_UNREACHABLE,
                               "ComfyUI child shutdown is unconfirmed; GPU lease retained")
            self._unsafe_stop = False
        with self._lock:
            lease = self._lease_provider() if self._lease_provider else None
            record = getattr(lease, "_record", None)
            token = record.get("token") if isinstance(record, dict) else None
            if isinstance(token, str): self._blocked_tokens.add(token)
            thread, callback = self._attempt_thread, self._callback_thread
            stop = self._attempt_stop
            if thread is not None and thread.is_alive() and stop is not None:
                stop.set()
                interrupt = self._interrupt_active
            else:
                interrupt = None
        interrupt_error = None
        if interrupt is not None:
            try: interrupt()
            except Exception as exc:  # noqa: BLE001 - owned child death is the bounded fallback.
                interrupt_error = exc
        if interrupt_error is not None and not self.terminate(interrupt=False):
            self._unsafe_stop = True
            raise JobError(JobErrorKind.WORKER_UNREACHABLE,
                           "ComfyUI interrupt failed and child termination was not confirmed",
                           cause=interrupt_error) from interrupt_error
        if interrupt_error is not None:
            return
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=8)
            if thread.is_alive():
                if not self.terminate(interrupt=False):
                    raise JobError(JobErrorKind.WORKER_UNREACHABLE, "ComfyUI attempt did not quiesce; lease retained")
                thread.join(timeout=5)
                if thread.is_alive():
                    raise JobError(JobErrorKind.WORKER_UNREACHABLE, "ComfyUI attempt did not quiesce after child termination; lease retained")
        if callback is not None and callback is not threading.current_thread():
            callback.join(timeout=8)
            if callback.is_alive():
                if not self.terminate(interrupt=False):
                    raise JobError(JobErrorKind.WORKER_UNREACHABLE, "ComfyUI queue callback did not quiesce; lease retained")
                callback.join(timeout=5)
                if callback.is_alive():
                    raise JobError(JobErrorKind.WORKER_UNREACHABLE, "ComfyUI queue callback remained active; lease retained")
        if not self.has_unconfirmed_process_tree:
            return
        if not self._endpoint_verified:
            if not self.terminate(interrupt=False):
                self._unsafe_stop = True
                raise JobError(JobErrorKind.WORKER_UNREACHABLE,
                               "unverified ComfyUI child shutdown unconfirmed; lease retained")
            return
        self.verify_endpoint()
        self.transport.request("POST", "/free", {"unload_models": True, "free_memory": True}, timeout=5)

    def terminate(self, *, interrupt: bool = True) -> bool:
        with self._lock:
            stop, thread, callback = self._attempt_stop, self._attempt_thread, self._callback_thread
            lease = self._lease_provider() if self._lease_provider else None
            record = getattr(lease, "_record", None)
            token = record.get("token") if isinstance(record, dict) else None
            if isinstance(token, str): self._blocked_tokens.add(token)
            if stop is not None: stop.set()
            callback_thread = callback
            callback_action = self._interrupt_active if interrupt and thread is not None and thread.is_alive() else None
        interrupt_error = None
        if callback_action is not None:
            try: callback_action()
            except Exception as exc:  # noqa: BLE001 - kill the owned child below if remote quiescence failed.
                interrupt_error = exc
        stopped = self._stop_child()
        if not stopped:
            self._unsafe_stop = True
            if interrupt_error is not None:
                raise JobError(JobErrorKind.WORKER_UNREACHABLE,
                               "interrupt failed and owned child termination was unconfirmed",
                               cause=interrupt_error) from interrupt_error
            return False
        self._unsafe_stop = False
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=5)
            if thread.is_alive(): return False
        current = threading.current_thread()
        # The attempt thread may initiate terminate from its own /prompt failure
        # path while the queue callback is waiting for that attempt to finish.
        # The callback owner joins both after this attempt unwinds.
        if callback_thread is not None and callback_thread is not current and callback_thread is not thread and current is not thread:
            callback_thread.join(timeout=5)
            if callback_thread.is_alive(): return False
        return True

    def stop_if_idle(self) -> float | None:
        """Stop this owned child when it serves no job; return the memory it held, in GB.

        None means nothing was stopped: no live child, a job epoch or attempt is active, or
        the stop was not confirmed. Only the process tree Shotwright itself started is touched.
        The idle check and the stop share one hold of the worker lock, which `activate` and
        `ensure_ready` also take, so a job cannot start on a worker that is being stopped.
        """
        with self._lock:
            child = self._child
            if child is None or child.poll() is not None:
                return None
            if self._epoch is not None or self._accepting:
                return None
            if any(t is not None and t.is_alive() for t in (self._attempt_thread, self._callback_thread)):
                return None
            held_bytes = 0
            try:
                tree = psutil.Process(child.pid)
                for process in (tree, *tree.children(recursive=True)):
                    try:
                        held_bytes += process.memory_info().rss
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        continue
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
            if not self.terminate(interrupt=False):
                return None
            self.confirm_stopped()
        return held_bytes / 1024**3

    def mark_unsafe_stop(self) -> None:
        self._unsafe_stop = True

    def snapshot_descendants(self) -> None:
        """Record any live recursive descendants while the child is still running."""
        with self._lock:
            process_tree_exited(self._child, self._known_descendants)

    def confirm_stopped(self) -> bool:
        """Confirm without killing that any owned ComfyUI process tree and threads exited."""
        notify_state = False
        with self._lock:
            attempt, callback = self._attempt_thread, self._callback_thread
            if (attempt is not None and attempt.is_alive()) or (
                callback is not None and callback.is_alive()
            ):
                return False
            child = self._child
            had_owned_tree = child is not None or bool(self._known_descendants)
            if not process_tree_exited(child, self._known_descendants):
                return False
            if self._log_stream is not None:
                self._log_stream.close()
                self._log_stream = None
            self._endpoint_verified = False
            self._unsafe_stop = False
            if had_owned_tree:
                self._child = None
                self._known_descendants.clear()
                notify_state = True
        if notify_state and self.runtime_process_state is not None:
            self.runtime_process_state("stopped", None)
        return True

    def _stop_child(self) -> bool:
        with self._lock:
            child = self._child
            had_owned_tree = child is not None or bool(self._known_descendants)
        stopped = kill_process_tree(child, known_descendants=self._known_descendants)
        if stopped and self._log_stream is not None:
            self._log_stream.close()
            self._log_stream = None
        if stopped:
            self._endpoint_verified = False
            # Forget the exited child so a later close() or respawn() does not report the
            # same stop again: by then a TRELLIS runtime, and its marker, may be gone.
            transitioned = False
            if had_owned_tree:
                with self._lock:
                    if self._child is child:
                        self._child = None
                        self._known_descendants.clear()
                        transitioned = True
            if transitioned and self.runtime_process_state is not None:
                self.runtime_process_state("stopped", None)
        return stopped

    def respawn(self) -> int:
        if not self.terminate(): raise JobError(JobErrorKind.WORKER_UNREACHABLE, "old ComfyUI worker remains alive")
        self._identity = None
        return os.getpid()

    def close(self) -> None:
        self._closed = True
        try:
            if not self.terminate():
                raise JobError(JobErrorKind.WORKER_UNREACHABLE, "ComfyUI child shutdown unconfirmed")
        finally:
            self._unregister_port_owner()


def _port_open(port: int) -> bool:
    with socket.socket() as sock:
        sock.settimeout(.2)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def _flag_value(argv: list[str], flag: str, default: str) -> str:
    try:
        return argv[argv.index(flag) + 1]
    except (ValueError, IndexError):
        return default


def _endpoint_matches(argv: object, runtime_dir: Path, port: int, gpu_device: str) -> bool:
    if not isinstance(argv, list) or not all(isinstance(arg, str) for arg in argv):
        return False
    base = _flag_value(argv, "--base-directory", "")
    actual_port = _flag_value(argv, "--port", "")
    actual_gpu = _flag_value(argv, "--cuda-device", "")
    return (os.path.normcase(os.path.normpath(base)) == os.path.normcase(os.path.normpath(str(runtime_dir)))
            and actual_port == str(port) and actual_gpu == str(gpu_device))


def _offline_env(
    runtime_dir: Path,
    extra_env: Mapping[str, str] | None = None,
    *,
    sensitive_names: Iterable[str] = (),
) -> dict[str, str]:
    env = os.environ.copy()
    cache = runtime_dir / "cache"
    env.update({"PYTHONDONTWRITEBYTECODE": "1", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                "HF_HOME": str(cache), "HF_HUB_CACHE": str(cache / "hub"), "TEMP": str(runtime_dir / "temp"),
                "TMP": str(runtime_dir / "temp"), "TMPDIR": str(runtime_dir / "temp"),
                "XDG_CACHE_HOME": str(cache), "TORCH_HOME": str(cache / "torch"),
                "TRITON_CACHE_DIR": str(cache / "triton"), "CUDA_CACHE_PATH": str(cache / "cuda")})
    if extra_env:
        env.update(extra_env)
    return scrub_worker_environment(env, sensitive_names=sensitive_names)
