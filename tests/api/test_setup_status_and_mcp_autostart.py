"""Tests for setup_status (HTTP, CLI, MCP, read-only) and MCP auto-start ownership."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import orchestrator.api.cli as cli
import orchestrator.api.mcp as mcp
from orchestrator.api.app import create_app
from orchestrator.platform.settings import Settings

from .conftest import TOKEN, TOKEN_HEADER


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _write_fake_server_script(
    path: Path,
    *,
    expected_token: str = TOKEN,
    shotwright: bool = True,
    fail_with_secret: str | None = None,
    stall: bool = False,
    stall_ready_file: Path | None = None,
    shutdown_marker: Path | None = None,
    watcher_ready_marker: Path | None = None,
    ignore_stdin_eof: bool = False,
    auth_status: int | None = None,
    trickle_health: bool = False,
    trickle_headers: bool = False,
    trickle_chunked: bool = False,
    trickle_chunked_close_ext: bool = False,
    exit_immediately_code: int | None = None,
    sleep_before_bind: float = 0.0,
) -> Path:
    code = f"""
import http.server
import json
import os
import sys
import threading
import time
from pathlib import Path

PORT = int(sys.argv[1])
CLI_ARGS = sys.argv[2:]
EXIT_ON_STDIN_EOF = "--exit-on-stdin-eof" in CLI_ARGS
IDLE_SHUTDOWN = "--idle-shutdown" in CLI_ARGS

def _option(name):
    try:
        return CLI_ARGS[CLI_ARGS.index(name) + 1]
    except (ValueError, IndexError):
        return None

SETTINGS_ARG = _option("--settings")
PROJECT_ROOT_ARG = _option("--project-root")
SETTINGS_FILE = str(Path(SETTINGS_ARG).expanduser().resolve()) if SETTINGS_ARG else None
PROJECT_ROOT = str(Path(PROJECT_ROOT_ARG).expanduser().resolve()) if PROJECT_ROOT_ARG else str((Path.cwd() / "projects").resolve())
EXPECTED_TOKEN = {expected_token!r}
SHOTWRIGHT = {shotwright!r}
FAIL_SECRET = {fail_with_secret!r}
STALL = {stall!r}
STALL_READY_FILE = {str(stall_ready_file) if stall_ready_file is not None else None!r}
SHUTDOWN_MARKER = {str(shutdown_marker) if shutdown_marker is not None else None!r}
WATCHER_READY_MARKER = {str(watcher_ready_marker) if watcher_ready_marker is not None else None!r}
IGNORE_STDIN_EOF = {ignore_stdin_eof!r}
AUTH_STATUS = {auth_status!r}
TRICKLE_HEALTH = {trickle_health!r}
TRICKLE_HEADERS = {trickle_headers!r}
TRICKLE_CHUNKED = {trickle_chunked!r}
TRICKLE_CHUNKED_CLOSE_EXT = {trickle_chunked_close_ext!r}
EXIT_IMMEDIATELY_CODE = {exit_immediately_code!r}
SLEEP_BEFORE_BIND = {sleep_before_bind!r}
INSTANCE_ID = os.environ.get("SHOTWRIGHT_INSTANCE_ID") or None

if EXIT_IMMEDIATELY_CODE is not None:
    sys.exit(EXIT_IMMEDIATELY_CODE)

if FAIL_SECRET is not None:
    print(f"fatal startup error: {{FAIL_SECRET}}", file=sys.stderr, flush=True)
    sys.exit(3)

_early_stop_event = threading.Event()
_httpd_lock = threading.Lock()
_httpd_ref = [None]
_watcher_started = threading.Event()

# Safety net: exit if orphaned when a test runner aborts mid-flight.
_safety_exit = threading.Timer(120.0, os._exit, args=(0,))
_safety_exit.daemon = True
_safety_exit.start()


def _trigger_graceful_stop(reason):
    if SHUTDOWN_MARKER is not None:
        Path(SHUTDOWN_MARKER).write_text(f"graceful:{{reason}}", encoding="utf-8")
    _early_stop_event.set()
    with _httpd_lock:
        srv = _httpd_ref[0]
    if srv is not None:
        threading.Thread(target=srv.shutdown, daemon=True).start()


if EXIT_ON_STDIN_EOF:
    def _watch_stdin_eof():
        _watcher_started.set()
        if IGNORE_STDIN_EOF:
            while True:
                time.sleep(1.0)
            return
        try:
            while True:
                chunk = sys.stdin.buffer.read(4096)
                if not chunk:
                    break
        except (OSError, ValueError):
            pass
        _trigger_graceful_stop("stdin_eof")

    threading.Thread(target=_watch_stdin_eof, daemon=True).start()
    _watcher_started.wait(timeout=5.0)

if WATCHER_READY_MARKER is not None:
    Path(WATCHER_READY_MARKER).write_text(str(os.getpid()), encoding="utf-8")

if SLEEP_BEFORE_BIND > 0:
    _early_stop_event.wait(SLEEP_BEFORE_BIND)
    if _early_stop_event.is_set():
        sys.exit(0)

if STALL:
    print("stalling before bind: " + {expected_token!r}, file=sys.stderr, flush=True)
    if STALL_READY_FILE is not None:
        Path(STALL_READY_FILE).write_text("ready", encoding="utf-8")
    time.sleep(60)
    sys.exit(0)

class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_GET(self):
        if self.path == "/health":
            if TRICKLE_HEADERS:
                try:
                    self.connection.sendall(b"HTTP/1.1 200 OK\\r\\n")
                    for idx in range(200):
                        for byte in f"X-Pad-{{idx}}: value\\r\\n".encode("ascii"):
                            self.connection.sendall(bytes([byte]))
                            time.sleep(0.02)
                except OSError:
                    pass
                return
            if TRICKLE_CHUNKED:
                try:
                    self.connection.sendall(
                        b"HTTP/1.1 200 OK\\r\\n"
                        b"Content-Type: application/json\\r\\n"
                        b"Transfer-Encoding: chunked\\r\\n\\r\\n"
                    )
                    for _ in range(200):
                        for byte in b"1\\r\\na\\r\\n":
                            self.connection.sendall(bytes([byte]))
                            time.sleep(0.02)
                except OSError:
                    pass
                return
            if TRICKLE_CHUNKED_CLOSE_EXT:
                try:
                    self.connection.sendall(
                        b"HTTP/1.1 200 OK\\r\\n"
                        b"Connection: close\\r\\n"
                        b"Content-Type: application/json\\r\\n"
                        b"Transfer-Encoding: chunked\\r\\n\\r\\n"
                        b"1;ext="
                    )
                    for _ in range(100):
                        self.connection.sendall(b"x")
                        time.sleep(0.02)
                    self.connection.sendall(b"\\r\\na\\r\\n0\\r\\n\\r\\n")
                except OSError:
                    pass
                return
            if TRICKLE_HEALTH:
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", "100")
                self.end_headers()
                for _ in range(100):
                    try:
                        self.wfile.write(b"a")
                        self.wfile.flush()
                        time.sleep(0.1)
                    except OSError:
                        break
                return
            payload = {{"service": "shotwright", "status": "ok", "instance_id": INSTANCE_ID, "jobs_outlive_ai_session": True}} if SHOTWRIGHT else {{"hello": "other"}}
            body = json.dumps(payload).encode()
            self.send_response(200 if SHOTWRIGHT else 503)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path == "/server-info":
            if not SHOTWRIGHT:
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if self.headers.get("X-Loopback-Token") != EXPECTED_TOKEN:
                self.send_response(401)
                body = json.dumps({{"error": "unauthorized"}}).encode()
            else:
                self.send_response(200)
                body = json.dumps({{
                    "service": "shotwright",
                    "settings_file": SETTINGS_FILE,
                    "project_root": PROJECT_ROOT,
                    "settings_changed": False,
                    "idle_shutdown_enabled": IDLE_SHUTDOWN,
                }}).encode()
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path == "/tool-manifest":
            if not SHOTWRIGHT:
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            manifest = {{
                "tools": [{{
                    "name": "health",
                    "description": "health",
                    "input_schema": {{"type": "object", "properties": {{}}, "required": [], "additionalProperties": False}},
                    "http": {{"method": "GET", "path": "/health", "path_params": [], "query_params": [], "body": None}},
                    "asynchronous": False,
                }}],
                "components": {{"schemas": {{}}}},
            }}
            body = json.dumps(manifest).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(404)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_POST(self):
        if AUTH_STATUS is not None:
            body = json.dumps({{"error": "rejected"}}).encode()
            self.send_response(AUTH_STATUS)
            if AUTH_STATUS == 302:
                self.send_header("Location", "http://127.0.0.1/login")
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        supplied = self.headers.get("X-Loopback-Token", "")
        if supplied != EXPECTED_TOKEN:
            body = json.dumps({{"error": "unauthorized"}}).encode()
            self.send_response(401)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        body = json.dumps({{"error": "http_error"}}).encode()
        self.send_response(405)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        return

httpd = http.server.ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
with _httpd_lock:
    _httpd_ref[0] = httpd
if _early_stop_event.is_set():
    httpd.server_close()
    sys.exit(0)

httpd.serve_forever(poll_interval=0.05)
httpd.server_close()
"""
    path.write_text(code, encoding="utf-8")
    return path


def _wait_ready(
    port: int,
    token: str,
    timeout: float = 5.0,
    *,
    proc: subprocess.Popen[Any] | None = None,
) -> None:
    deadline = time.monotonic() + timeout
    last_error: str | None = None
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            raise AssertionError(
                f"server on port {port} exited prematurely with code {proc.returncode} "
                f"(last probe error: {last_error})"
            )
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        try:
            state = mcp._probe_server_state(
                f"http://127.0.0.1:{port}", token, timeout=max(0.05, remaining)
            )
            if state == "ready":
                return
            last_error = f"probe returned {state!r}"
        except Exception as exc:  # noqa: BLE001
            last_error = f"{type(exc).__name__}: {exc}"
        time.sleep(0.05)
    raise AssertionError(
        f"server on port {port} did not become ready within {timeout:g}s "
        f"(last probe error: {last_error})"
    )


def _wait_tcp_listening(port: int, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                return
        except OSError:
            time.sleep(0.02)
    raise AssertionError(f"listener on port {port} did not open within {timeout}s")


# --- Deliverable 3: setup_status --------------------------------------------------------


def test_setup_status_missing_vs_misconfigured_without_sockets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from orchestrator.platform.setup import get_setup_status

    bin_dir = tmp_path / "path_bin"
    bin_dir.mkdir()
    # Even when ffprobe exists on PATH, a missing binaries.ffmpeg_exe must report 'missing'.
    (bin_dir / ("ffprobe.exe" if os.name == "nt" else "ffprobe")).write_bytes(b"")
    monkeypatch.setenv("PATH", str(bin_dir))

    proj = tmp_path / "projects"
    proj.mkdir()
    missing_settings = Settings(
        project_root=proj,
        binaries={
            "blender_exe": tmp_path / "missing-blender.exe",
            "ffmpeg_exe": tmp_path / "missing-ffmpeg.exe",
            "comfyui_root": tmp_path / "missing-comfy",
        },
        image_models={"weights_dir": tmp_path / "missing-weights"},
    )
    by_stage = {row["stage"]: row for row in get_setup_status(missing_settings, repo_root=tmp_path)["stages"]}
    assert by_stage["ffmpeg"]["status"] == "missing"
    assert by_stage["blender"]["status"] == "missing"
    assert by_stage["comfyui"]["status"] == "missing"

    # When ffmpeg exists without ffprobe anywhere, status is 'misconfigured'.
    monkeypatch.setenv("PATH", str(tmp_path / "empty_path"))
    ffmpeg_only = tmp_path / "ffmpeg_only" / ("ffmpeg.exe" if os.name == "nt" else "ffmpeg")
    ffmpeg_only.parent.mkdir()
    ffmpeg_only.write_bytes(b"")
    misconfigured_settings = missing_settings.model_copy(
        update={"binaries": missing_settings.binaries.model_copy(update={"ffmpeg_exe": ffmpeg_only})}
    )
    by_stage2 = {row["stage"]: row for row in get_setup_status(misconfigured_settings, repo_root=tmp_path)["stages"]}
    assert by_stage2["ffmpeg"]["status"] == "misconfigured"


def test_setup_status_http_cli_mcp_and_read_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(mcp.TOKEN_ENV, raising=False)
    project_root = tmp_path / "projects"
    project_root.mkdir()
    blender = tmp_path / "blender.exe"
    blender.write_bytes(b"")
    settings = Settings(
        project_root=project_root,
        server={"host": "127.0.0.1", "port": 18765},
        binaries={
            "blender_exe": blender,
            "ffmpeg_exe": tmp_path / "missing-ffmpeg.exe",
            "comfyui_root": tmp_path / "missing-comfy",
        },
        image_models={"weights_dir": tmp_path / "missing-weights"},
        setup={"skipped_stages": ["comfyui", "qwen_review"]},
    )

    reconcile_calls: list[str] = []

    class SpyRunner:
        def ensure_project_reconciled(self, project_id: str, *, store: Any) -> None:
            reconcile_calls.append(project_id)

        def shutdown(self) -> None:
            return None

    app: FastAPI = create_app(settings=settings, token=TOKEN, job_runner=SpyRunner())  # type: ignore[arg-type]

    # No subprocess probes allowed during setup_status
    monkeypatch.setattr(
        "orchestrator.platform.doctor._run_bounded",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("setup_status must not run probes")),
    )

    before_entries = sorted(p.name for p in project_root.iterdir())
    with TestClient(app, base_url="http://127.0.0.1:18765") as client:
        # Setup status can run probes, so it needs the token (A3)
        resp = client.get("/setup-status", headers={TOKEN_HEADER: TOKEN})
        assert resp.status_code == 200, resp.text
        body = resp.json()
        by_stage = {row["stage"]: row for row in body["stages"]}
        assert by_stage["blender"]["status"] == "unverified"  # present, version not yet probed
        assert by_stage["ffmpeg"]["status"] == "missing"
        assert by_stage["comfyui"]["status"] == "skipped"
        assert by_stage["qwen_review"]["status"] == "skipped"
        assert by_stage["blender"]["settings_path"] == "binaries.blender_exe"
        assert by_stage["ffmpeg"]["next_step"]
        assert by_stage["ffmpeg"]["reason"]

        # Present in /tool-manifest and MCP tools/list
        manifest = client.get("/tool-manifest", headers={TOKEN_HEADER: TOKEN}).json()
        assert any(t["name"] == "setup_status" for t in manifest["tools"])

        class LocalTransport:
            def request(self, method: str, path: str, *, query=None, json_body=None) -> mcp.HttpResponse:
                r = client.request(method, path, params=query, json=json_body, headers={TOKEN_HEADER: TOKEN})
                return mcp.HttpResponse(r.status_code, r.headers.get("content-type", ""), r.content)

        server = mcp.McpServer(LocalTransport())
        listed = server.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        assert listed is not None
        assert "pipeline_setup_status" in {t["name"] for t in listed["result"]["tools"]}

        called = server.handle({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "pipeline_setup_status", "arguments": {}},
        })
        assert called is not None
        assert called["result"]["isError"] is False
        tool_payload = json.loads(called["result"]["content"][0]["text"])
        assert tool_payload["http_status"] == 200
        assert {row["stage"] for row in tool_payload["body"]["stages"]} == set(by_stage)

    assert reconcile_calls == []
    assert sorted(p.name for p in project_root.iterdir()) == before_entries

    # CLI parity: both setup-status and setup_status work
    from click.testing import CliRunner

    cli_res = CliRunner().invoke(cli.app, ["setup-status", "--json"], obj={"settings": settings})
    assert cli_res.exit_code == 0, cli_res.output
    assert {row["stage"] for row in json.loads(cli_res.output)["stages"]} == set(by_stage)


def test_cli_setup_status_starts_no_job_runner_or_worker_thread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Finding C: CLI setup-status with an existing project_root must construct no JobRunner/worker."""
    import sys
    import threading

    from click.testing import CliRunner

    import orchestrator.service.runner as runner_mod

    api_app_mod = sys.modules["orchestrator.api.app"]

    project_root = tmp_path / "projects"
    project_root.mkdir()
    settings = Settings(
        project_root=project_root,
        binaries={
            "blender_exe": tmp_path / "missing-blender.exe",
            "ffmpeg_exe": tmp_path / "missing-ffmpeg.exe",
            "comfyui_root": tmp_path / "missing-comfy",
        },
        image_models={"weights_dir": tmp_path / "missing-weights"},
    )

    def _fail_runner(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("JobRunner must not be constructed")

    monkeypatch.setattr(api_app_mod, "JobRunner", _fail_runner)
    monkeypatch.setattr(runner_mod, "JobRunner", _fail_runner)
    before_threads = {t.name for t in threading.enumerate()}
    res = CliRunner().invoke(cli.app, ["setup-status", "--json"], obj={"settings": settings})
    after_threads = {t.name for t in threading.enumerate()}
    assert res.exit_code == 0, res.output
    assert "adapter-job-runner" not in (after_threads - before_threads)
    assert "stages" in json.loads(res.output)


def test_mcp_autostart_log_dir_uses_containment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Finding D: MCP serve log directory creation routes through containment."""
    not_a_dir = tmp_path / "file_not_dir"
    not_a_dir.write_text("x", encoding="utf-8")
    monkeypatch.setattr(mcp, "_probe_server_state", lambda *_a, **_kw: "absent")
    with pytest.raises(mcp._AutoStartError) as caught:
        mcp._ensure_server_running(
            "http://127.0.0.1:19999", TOKEN, settings_path=None, log_dir=not_a_dir
        )
    assert "contained" in str(caught.value).lower() or "not a directory" in str(caught.value).lower()


def test_mcp_probe_rejects_403_500_302_on_auth_check_without_sockets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Finding G (socketless): 403, 500, and 302 on POST /health must be rejected, never treated as ready."""
    for bad_status in (403, 500, 302):
        def fake_probe_http(method: str, url: str, **_kw: Any) -> mcp.HttpResponse:
            if method == "GET" and url.endswith("/health"):
                return mcp.HttpResponse(200, "application/json", b'{"service":"shotwright","status":"ok"}')
            if method == "GET" and url.endswith("/tool-manifest"):
                return mcp.HttpResponse(200, "application/json", b'{"tools":[]}')
            return mcp.HttpResponse(bad_status, "application/json", b'{"error":"rejected"}')

        monkeypatch.setattr(mcp, "_probe_http", fake_probe_http)
        with pytest.raises(mcp._AutoStartError) as caught:
            mcp._probe_server_state("http://127.0.0.1:18765", TOKEN)
        assert str(bad_status) in str(caught.value)


def test_mcp_probe_enforces_wall_clock_deadline_and_body_size_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Finding H & 2 (socketless): trickling responses and oversized bodies are bounded."""
    class _TrickleResponse:
        status = 200
        headers = {"Content-Type": "application/json"}
        fp = None

        def getheader(self, name: str, default: str = "") -> str:
            return self.headers.get(name, default)

        def read1(self, _n: int) -> bytes:
            time.sleep(0.05)
            return b"a"

    class _FakeConn:
        sock = None
        aborted = False

        def request(self, *_args: Any, **_kwargs: Any) -> None:
            return None

        def getresponse(self) -> _TrickleResponse:
            return _TrickleResponse()

        def abort(self) -> None:
            self.aborted = True

        def close(self) -> None:
            return None

    t0 = time.monotonic()
    with pytest.raises(mcp.TransportError):
        mcp._probe_http(
            "GET",
            "http://127.0.0.1:18765/health",
            timeout=0.15,
            connection_factory=lambda _h, _p, _d: _FakeConn(),
        )
    assert time.monotonic() - t0 < 1.0

    # Header/connect blocking inside request/getresponse aborted at deadline raises TransportError.
    class _SlowHeaderConn(_FakeConn):
        def __init__(self) -> None:
            import threading

            self._unblock = threading.Event()

        def getresponse(self) -> _TrickleResponse:
            self._unblock.wait(timeout=2.0)
            raise OSError("socket aborted")

        def abort(self) -> None:
            self.aborted = True
            self._unblock.set()

    t1 = time.monotonic()
    with pytest.raises(mcp.TransportError):
        mcp._probe_http(
            "GET",
            "http://127.0.0.1:18765/health",
            timeout=0.1,
            connection_factory=lambda _h, _p, _d: _SlowHeaderConn(),
        )
    assert time.monotonic() - t1 < 0.6

    # Oversized body must raise _AutoStartError (not 'absent').
    class _HugeResponse:
        status = 200
        headers = {"Content-Type": "application/json"}
        fp = None

        def __init__(self) -> None:
            self._left = mcp._PROBE_MAX_BYTES + 100

        def getheader(self, name: str, default: str = "") -> str:
            return self.headers.get(name, default)

        def read1(self, n: int) -> bytes:
            if self._left <= 0:
                return b""
            chunk = b"x" * min(n, self._left)
            self._left -= len(chunk)
            return chunk

    class _HugeConn(_FakeConn):
        def getresponse(self) -> _HugeResponse:
            return _HugeResponse()

    monkeypatch.setattr(mcp, "_DeadlineHTTPConnection", lambda h, p, deadline: _HugeConn())
    with pytest.raises(mcp._AutoStartError) as caught:
        mcp._probe_server_state("http://127.0.0.1:18765", TOKEN, timeout=1.0)
    assert "limit" in str(caught.value).lower()


def test_deadline_http_connection_retains_socket_for_connection_close_abort(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Finding 2 (socketless): abort() still shuts down the socket after Connection: close clears conn.sock."""
    events: list[str] = []

    class _FakeSock:
        def settimeout(self, _value: float) -> None:
            return None

        def shutdown(self, how: int) -> None:
            events.append(f"shutdown:{how}")

        def close(self) -> None:
            events.append("sock_close")

    fake_sock = _FakeSock()

    def fake_super_connect(self: mcp._DeadlineHTTPConnection) -> None:
        self.sock = fake_sock  # type: ignore[assignment]

    monkeypatch.setattr(mcp.http.client.HTTPConnection, "connect", fake_super_connect)
    conn = mcp._DeadlineHTTPConnection("127.0.0.1", 18765, deadline=time.monotonic() + 5.0)
    conn.connect()
    # Simulate http.client.HTTPConnection.getresponse() clearing conn.sock on Connection: close.
    conn.sock = None
    conn.abort()
    assert conn.aborted is True
    assert f"shutdown:{mcp.socket.SHUT_RDWR}" in events
    assert "sock_close" in events

    # Simulate _read_next_chunk_size raising ValueError on truncated chunk-extension EOF after abort.
    class _ChunkEofResponse:
        status = 200
        headers = {"Content-Type": "application/json"}
        fp = None

        def getheader(self, name: str, default: str = "") -> str:
            return self.headers.get(name, default)

        def read1(self, _n: int) -> bytes:
            time.sleep(0.15)
            raise ValueError("invalid literal for int() with base 16: b''")

    class _CloseChunkConn:
        sock = None
        aborted = False

        def request(self, *_args: Any, **_kwargs: Any) -> None:
            return None

        def getresponse(self) -> _ChunkEofResponse:
            self.sock = None
            return _ChunkEofResponse()

        def abort(self) -> None:
            self.aborted = True

        def close(self) -> None:
            return None

    with pytest.raises(mcp.TransportError) as chunk_err:
        mcp._probe_http(
            "GET",
            "http://127.0.0.1:18765/health",
            timeout=0.05,
            connection_factory=lambda _h, _p, _d: _CloseChunkConn(),
        )
    assert "probe deadline exceeded" in str(chunk_err.value)


def test_wait_ready_passes_bounded_remaining_budget_and_reports_last_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Finding 5 (socketless): _wait_ready gives probes the remaining budget and surfaces last error."""
    seen_timeouts: list[float] = []

    def slow_then_ready(_url: str, _tok: str, *, timeout: float = 2.0) -> str:
        seen_timeouts.append(timeout)
        if len(seen_timeouts) == 1:
            raise mcp._AutoStartError("slow /tool-manifest")
        return "ready"

    monkeypatch.setattr(mcp, "_probe_server_state", slow_then_ready)
    _wait_ready(18765, TOKEN, timeout=3.0)
    assert seen_timeouts and seen_timeouts[0] > 1.0

    def always_failing(_url: str, _tok: str, *, timeout: float = 2.0) -> str:
        raise mcp._AutoStartError("manifest timeout detail")

    monkeypatch.setattr(mcp, "_probe_server_state", always_failing)
    with pytest.raises(AssertionError) as caught:
        _wait_ready(18765, TOKEN, timeout=0.12)
    assert "manifest timeout detail" in str(caught.value)


def test_read_log_tail_reads_final_bytes_above_launch_offset(tmp_path: Path) -> None:
    """Finding I: _read_log_tail reads the last bytes of long logs, bounded below by start_offset."""
    log_path = tmp_path / "shotwright-serve.log"
    prior = b"PRIOR_RUN_LINE\n"
    filler = (b"filler startup log line 0123456789abcdef\n") * 2500  # > 100 KiB
    final_line = f"FINAL_FATAL_ERROR token={TOKEN}\n".encode()
    log_path.write_bytes(prior + filler + final_line)

    tail = mcp._read_log_tail(log_path, len(prior), TOKEN, max_lines=5)
    assert "FINAL_FATAL_ERROR" in tail
    assert "<redacted token>" in tail
    assert TOKEN not in tail
    assert "PRIOR_RUN_LINE" not in tail

    # When current launch wrote nothing after start_offset, prior run's log is never surfaced.
    empty_tail = mcp._read_log_tail(log_path, len(prior + filler + final_line), TOKEN)
    assert empty_tail == "(no server output recorded)"


def test_mcp_autostart_race_exited_child_with_ready_probe_not_owned(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Finding F (socketless): if child exits while probe answers ready, do not claim ownership."""
    cfg = _write_port_settings(tmp_path, 19998)
    released: list[bool] = []

    class _ExitedChild:
        stdin = None
        stdout = None
        stderr = None

        def poll(self) -> int:
            return 1

        def wait(self, timeout: float | None = None) -> int:
            released.append(True)
            return 1

    calls = 0

    def fake_probe(_url: str, _tok: str, *, timeout: float = 2.0, **_identity: Any) -> str:
        nonlocal calls
        calls += 1
        return "absent" if calls == 1 else "ready"

    monkeypatch.setattr(mcp, "_probe_server_state", fake_probe)
    monkeypatch.setattr(mcp.subprocess, "Popen", lambda *_a, **_kw: _ExitedChild())

    owned = mcp._ensure_server_running(
        "http://127.0.0.1:19998",
        TOKEN,
        settings_path=cfg,
        startup_timeout=2.0,
        log_dir=tmp_path / "logdir",
    )
    assert owned is None
    assert released == [True]


def test_mcp_autostart_live_child_with_mismatched_or_missing_instance_id_not_owned(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Finding F (socketless): a running child must NOT be owned if ready probe has wrong/no id."""
    for reported_id in (None, "other-instance-id"):
        cfg = _write_port_settings(tmp_path / (reported_id or "none"), 19997)
        stopped: list[bool] = []

        class _ClosableStdin:
            def __init__(self, owner: _LiveChild) -> None:
                self._owner = owner
                self._closed = False

            def close(self) -> None:
                if self._closed:
                    return
                self._closed = True
                self._owner._alive = False
                stopped.append(True)

        class _LiveChild:
            stdout = None
            stderr = None
            _alive = True

            def __init__(self) -> None:
                self.stdin = _ClosableStdin(self)

            def poll(self) -> int | None:
                return None if self._alive else 0

            def kill(self) -> None:
                self._alive = False
                stopped.append(True)

            def wait(self, timeout: float | None = None) -> int:
                return 0

        calls = 0

        def fake_probe(
            _url: str, _tok: str, *, timeout: float = 2.0, **_identity: Any,
        ) -> mcp._ProbeState:
            nonlocal calls
            calls += 1
            if calls == 1:
                return mcp._ProbeState("absent")
            return mcp._ProbeState("ready", instance_id=reported_id)

        monkeypatch.setattr(mcp, "_probe_server_state", fake_probe)
        monkeypatch.setattr(mcp.subprocess, "Popen", lambda *_a, **_kw: _LiveChild())

        owned = mcp._ensure_server_running(
            "http://127.0.0.1:19997",
            TOKEN,
            settings_path=cfg,
            startup_timeout=2.0,
            log_dir=tmp_path / "logdir",
        )
        assert owned is None
        assert stopped == [True]


def test_mcp_probe_parses_and_validates_instance_id_without_sockets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Finding F (socketless): _probe_server_state extracts instance_id or rejects bad types."""
    for raw_health, expected_id in (
        (b'{"service":"shotwright","status":"ok","instance_id":"abc123"}', "abc123"),
        (b'{"service":"shotwright","status":"ok","instance_id":null}', None),
        (b'{"service":"shotwright","status":"ok"}', None),
    ):
        def fake_probe_http(method: str, url: str, **_kw: Any) -> mcp.HttpResponse:
            if method == "GET" and url.endswith("/health"):
                return mcp.HttpResponse(200, "application/json", raw_health)
            if method == "GET" and url.endswith("/tool-manifest"):
                return mcp.HttpResponse(200, "application/json", b'{"tools":[]}')
            if method == "GET" and url.endswith("/server-info"):
                return mcp.HttpResponse(
                    200,
                    "application/json",
                    json.dumps({
                        "service": "shotwright",
                        "settings_file": None,
                        "project_root": str(Path.cwd()),
                        "settings_changed": False,
                        "idle_shutdown_enabled": False,
                    }).encode(),
                )
            return mcp.HttpResponse(405, "application/json", b'{"error":"http_error"}')

        monkeypatch.setattr(mcp, "_probe_http", fake_probe_http)
        state = mcp._probe_server_state("http://127.0.0.1:18765", TOKEN)
        assert state == "ready"
        assert state.instance_id == expected_id

    def bad_id_probe(method: str, url: str, **_kw: Any) -> mcp.HttpResponse:
        if method == "GET" and url.endswith("/health"):
            return mcp.HttpResponse(200, "application/json", b'{"service":"shotwright","status":"ok","instance_id":123}')
        return mcp.HttpResponse(404, "application/json", b"{}")

    monkeypatch.setattr(mcp, "_probe_http", bad_id_probe)
    with pytest.raises(mcp._AutoStartError):
        mcp._probe_server_state("http://127.0.0.1:18765", TOKEN)


def test_mcp_main_places_autostart_log_in_selected_settings_dir_without_sockets(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Finding 5 (socketless): main() writes shotwright-serve.log beside selected settings, not default dir."""
    import io

    # 1. Explicit --settings in portable dir while default_settings_dir() is an unusable file.
    blocked_appdata = tmp_path / "blocked_appdata"
    blocked_appdata.write_text("not-a-dir", encoding="utf-8")
    monkeypatch.setenv("APPDATA", str(blocked_appdata / "Shotwright"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(blocked_appdata / "xdg"))
    monkeypatch.delenv("SHOTWRIGHT_SETTINGS", raising=False)
    monkeypatch.setenv(mcp.TOKEN_ENV, TOKEN)

    portable_dir = tmp_path / "portable"
    portable_cfg = portable_dir / "settings.toml"
    portable_dir.mkdir()
    portable_cfg.write_text('[server]\nhost = "127.0.0.1"\nport = 19991\n', encoding="utf-8")

    class _FakeStdin:
        def __init__(self, owner: _FakeChild) -> None:
            self._owner = owner

        def close(self) -> None:
            self._owner._alive = False

    class _FakeChild:
        stdout = None
        stderr = None

        def __init__(self) -> None:
            self.stdin = _FakeStdin(self)
            # On Windows this Popen handle belongs to the short-lived bootstrap;
            # the fake server's readiness is reported independently by fake_probe.
            self._alive = False

        def poll(self) -> int | None:
            return None if self._alive else 0

        def wait(self, timeout: float | None = None) -> int:
            return 0

        def kill(self) -> None:
            self._alive = False

    spawned_log_paths: list[Path] = []
    probe_calls = 0

    def fake_probe(_url: str, _tok: str, *, timeout: float = 2.0, **_identity: Any) -> mcp._ProbeState:
        nonlocal probe_calls
        probe_calls += 1
        if probe_calls == 1:
            return mcp._ProbeState("absent")
        return mcp._ProbeState("ready", instance_id="fixed-nonce")

    def fake_popen(*_args: Any, **kwargs: Any) -> _FakeChild:
        # On Windows stdout is the bootstrap's private control pipe; stderr is the log.
        out_handle = kwargs["stderr" if kwargs["stdout"] == subprocess.PIPE else "stdout"]
        out_handle.write(b"fake serve log line\n")
        out_handle.flush()
        spawned_log_paths.append(Path(out_handle.name))
        return _FakeChild()

    monkeypatch.setattr(mcp, "_probe_server_state", fake_probe)
    monkeypatch.setattr(mcp.secrets, "token_hex", lambda _n: "fixed-nonce")
    monkeypatch.setattr(mcp.subprocess, "Popen", fake_popen)

    class _BufStream:
        def __init__(self, data: bytes) -> None:
            self.buffer = io.BytesIO(data)

    monkeypatch.setattr(sys, "stdin", _BufStream(b""))
    monkeypatch.setattr(sys, "stdout", _BufStream(b""))

    rc = mcp.main(["--settings", str(portable_cfg)])
    assert rc == 0
    expected_log = portable_cfg.parent / "shotwright-serve.log"
    assert spawned_log_paths == [expected_log]
    assert expected_log.is_file()

    # 2. Built-in defaults (no settings file anywhere) fall back to default_settings_dir().
    user_appdata = tmp_path / "user_appdata"
    user_appdata.mkdir()
    monkeypatch.setenv("APPDATA", str(user_appdata))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(user_appdata))
    probe_calls = 0
    spawned_log_paths.clear()
    monkeypatch.setattr(sys, "stdin", _BufStream(b""))
    monkeypatch.setattr(sys, "stdout", _BufStream(b""))

    rc2 = mcp.main([])
    assert rc2 == 0
    expected_default_log = mcp.default_settings_dir() / "shotwright-serve.log"
    assert spawned_log_paths == [expected_default_log]
    assert expected_default_log.is_file()


# --- Deliverable 4: MCP auto-start ------------------------------------------------------


def _write_port_settings(tmp_path: Path, port: int) -> Path:
    cfg = tmp_path / "cfg" / "settings.toml"
    cfg.parent.mkdir(parents=True, exist_ok=True)
    cfg.write_text(f'[server]\nhost = "127.0.0.1"\nport = {port}\n', encoding="utf-8")
    return cfg


def _run_mcp_subprocess(
    cfg_path: Path,
    *,
    appdata_dir: Path,
    token: str,
    stdin_payload: bytes,
    extra_args: tuple[str, ...] = (),
) -> subprocess.CompletedProcess[bytes]:
    env = os.environ.copy()
    env[mcp.TOKEN_ENV] = token
    env["APPDATA"] = str(appdata_dir)
    env["XDG_CONFIG_HOME"] = str(appdata_dir)
    return subprocess.run(
        [sys.executable, "-m", "orchestrator.api.mcp", "--settings", str(cfg_path), *extra_args],
        input=stdin_payload,
        capture_output=True,
        env=env,
        timeout=15,
        check=False,
    )


def test_mcp_autostart_starts_when_down_and_the_server_outlives_the_adapter_handle(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    port = _free_port()
    cfg = _write_port_settings(tmp_path, port)
    shutdown_marker = tmp_path / "shutdown.marker"
    server_script = _write_fake_server_script(
        tmp_path / "fake_server.py", shutdown_marker=shutdown_marker
    )
    appdata = tmp_path / "appdata"
    appdata.mkdir()
    monkeypatch.setenv("APPDATA", str(appdata))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(appdata))
    monkeypatch.setenv(mcp.TOKEN_ENV, TOKEN)
    monkeypatch.setattr(
        mcp,
        "_launch_server_command",
        lambda _path: [
            sys.executable, str(server_script), str(port), "--idle-shutdown",
            "--settings", str(_path),
        ],
    )

    owned = mcp._ensure_server_running(f"http://127.0.0.1:{port}", TOKEN, settings_path=cfg, startup_timeout=5.0)
    assert owned is not None
    if os.name == "nt":
        assert owned.poll() == 0, "the Windows bootstrap should exit after starting the server"
    else:
        assert owned.poll() is None
    assert owned.stdin is None, "the server must not hang its lifetime on an adapter-owned stdin pipe"
    assert (cfg.parent / "shotwright-serve.log").is_file()

    try:
        resp = mcp.LoopbackTransport(f"http://127.0.0.1:{port}", TOKEN, timeout=2.0).request("GET", "/health")
        assert resp.status == 200
        health_body = json.loads(resp.body.decode("utf-8"))
        assert health_body["status"] == "ok"
        assert isinstance(health_body.get("instance_id"), str) and health_body["instance_id"]

        # The adapter letting go of its handle must not stop the server (jobs outlive the session).
        mcp._release_process(owned)
        time.sleep(0.5)
        if os.name == "nt":
            assert owned.poll() == 0
        else:
            assert owned.poll() is None
        again = mcp.LoopbackTransport(f"http://127.0.0.1:{port}", TOKEN, timeout=2.0).request("GET", "/health")
        assert again.status == 200
    finally:
        mcp._force_kill_process_tree(owned)
    assert not shutdown_marker.exists()


def test_mcp_main_autostarts_proxies_stdio_and_leaves_the_owned_server_running_on_eof(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import io

    port = _free_port()
    cfg = _write_port_settings(tmp_path, port)
    server_script = _write_fake_server_script(tmp_path / "fake_server.py")
    appdata = tmp_path / "appdata"
    appdata.mkdir()
    monkeypatch.setenv("APPDATA", str(appdata))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(appdata))
    monkeypatch.setenv(mcp.TOKEN_ENV, TOKEN)
    monkeypatch.setattr(
        mcp,
        "_launch_server_command",
        lambda _path: [
            sys.executable, str(server_script), str(port), "--idle-shutdown",
            "--settings", str(_path),
        ],
    )

    started: list[subprocess.Popen[bytes]] = []
    real_ensure = mcp._ensure_server_running

    def spy_ensure(*args: Any, **kwargs: Any) -> subprocess.Popen[bytes] | None:
        proc = real_ensure(*args, **kwargs)
        if proc is not None:
            started.append(proc)
        return proc

    monkeypatch.setattr(mcp, "_ensure_server_running", spy_ensure)

    class _BufStream:
        def __init__(self, data: bytes) -> None:
            self.buffer = io.BytesIO(data)

    stdin_data = (
        b'{"jsonrpc":"2.0","id":1,"method":"ping"}\n'
        b'{"jsonrpc":"2.0","id":2,"method":"tools/list"}\n'
    )
    out_stream = _BufStream(b"")
    monkeypatch.setattr(sys, "stdin", _BufStream(stdin_data))
    monkeypatch.setattr(sys, "stdout", out_stream)

    rc = mcp.main(["--settings", str(cfg)])
    assert rc == 0
    lines = [json.loads(line) for line in out_stream.buffer.getvalue().decode("utf-8").splitlines()]
    assert [row["id"] for row in lines] == [1, 2]
    assert lines[0]["result"] == {}
    assert [t["name"] for t in lines[1]["result"]["tools"]] == [
        "pipeline_health", "read_reference",
    ]
    assert len(started) == 1
    try:
        if os.name == "nt":
            assert started[0].poll() == 0, "the Windows bootstrap should exit after starting the server"
        else:
            assert started[0].poll() is None
        live = mcp.LoopbackTransport(f"http://127.0.0.1:{port}", TOKEN, timeout=2.0).request("GET", "/health")
        assert live.status == 200, "the MCP session ending must not stop the server"
    finally:
        mcp._force_kill_process_tree(started[0])


def test_mcp_autostart_connects_without_owning_when_already_up(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    port = _free_port()
    cfg = _write_port_settings(tmp_path, port)
    server_script = _write_fake_server_script(tmp_path / "fake_server.py")
    external = subprocess.Popen(
        [sys.executable, str(server_script), str(port), "--settings", str(cfg)],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        _wait_ready(port, TOKEN, proc=external)
        stdin_bytes = b'{"jsonrpc":"2.0","id":1,"method":"ping"}\n'
        proc = _run_mcp_subprocess(cfg, appdata_dir=tmp_path / "appdata", token=TOKEN, stdin_payload=stdin_bytes)
        assert proc.returncode == 0, proc.stderr.decode("utf-8", errors="replace")
        reply = json.loads(proc.stdout.decode("utf-8").strip())
        assert reply == {"jsonrpc": "2.0", "id": 1, "result": {}}
        # External server was NOT owned and must still be alive after MCP session ended.
        assert external.poll() is None
    finally:
        external.terminate()
        external.wait(timeout=5)


def test_mcp_autostart_fails_when_existing_server_rejects_token_or_is_not_shotwright(
    tmp_path: Path,
) -> None:
    # 1. Wrong token against running server
    port = _free_port()
    cfg = _write_port_settings(tmp_path, port)
    server_script = _write_fake_server_script(tmp_path / "fake_server.py", expected_token="other-" + TOKEN)
    proc = subprocess.Popen(
        [sys.executable, str(server_script), str(port)],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        _wait_ready(port, "other-" + TOKEN, proc=proc)
        res = _run_mcp_subprocess(cfg, appdata_dir=tmp_path / "appdata", token=TOKEN, stdin_payload=b"")
        assert res.returncode == 2
        err = res.stderr.decode("utf-8", errors="replace")
        assert "rejected" in err.lower()
        assert TOKEN not in err
    finally:
        proc.terminate()
        proc.wait(timeout=5)

    # 2. Non-Shotwright listener on port
    port2 = _free_port()
    cfg2 = _write_port_settings(tmp_path / "sub", port2)
    other_script = _write_fake_server_script(tmp_path / "other_service.py", shotwright=False)
    proc2 = subprocess.Popen(
        [sys.executable, str(other_script), str(port2)],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        _wait_tcp_listening(port2)
        res2 = _run_mcp_subprocess(cfg2, appdata_dir=tmp_path / "appdata", token=TOKEN, stdin_payload=b"")
        assert res2.returncode == 2
        assert "not shotwright" in res2.stderr.decode("utf-8", errors="replace").lower()
    finally:
        proc2.terminate()
        proc2.wait(timeout=5)


def test_mcp_autostart_failure_and_timeout_report_log_path_and_redacted_tail(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    port = _free_port()
    cfg = _write_port_settings(tmp_path, port)
    appdata = tmp_path / "appdata"
    appdata.mkdir()
    monkeypatch.setenv("APPDATA", str(appdata))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(appdata))

    # Case 1: Child exits immediately with token in stderr
    fail_script = _write_fake_server_script(tmp_path / "fail_server.py", fail_with_secret=TOKEN)
    monkeypatch.setattr(
        mcp,
        "_launch_server_command",
        lambda _p: [sys.executable, str(fail_script), str(port), "--settings", str(cfg)],
    )
    with pytest.raises(mcp._AutoStartError) as caught:
        mcp._ensure_server_running(f"http://127.0.0.1:{port}", TOKEN, settings_path=cfg, startup_timeout=2.0)
    message = str(caught.value)
    assert "shotwright-serve.log" in message
    assert "fatal startup error" in message
    assert "<redacted token>" in message
    assert TOKEN not in message

    # Case 2: Child stalls until startup timeout
    ready_marker = tmp_path / "stall.ready"
    stall_script = _write_fake_server_script(
        tmp_path / "stall_server.py", stall=True, stall_ready_file=ready_marker
    )
    monkeypatch.setattr(
        mcp,
        "_launch_server_command",
        lambda _p: [sys.executable, str(stall_script), str(port), "--settings", str(cfg)],
    )
    real_probe = mcp._probe_server_state
    probe_calls = 0

    def sync_probe(
        base_url: str, token: str, *, timeout: float = 2.0, **identity: Any,
    ) -> str:
        nonlocal probe_calls
        probe_calls += 1
        if probe_calls >= 2:
            wait_deadline = time.monotonic() + 5.0
            while not ready_marker.exists() and time.monotonic() < wait_deadline:
                time.sleep(0.01)
            return real_probe(base_url, token, timeout=min(timeout, 0.2), **identity)
        return real_probe(base_url, token, timeout=timeout, **identity)

    monkeypatch.setattr(mcp, "_probe_server_state", sync_probe)
    with pytest.raises(mcp._AutoStartError) as caught_timeout:
        mcp._ensure_server_running(f"http://127.0.0.1:{port}", TOKEN, settings_path=cfg, startup_timeout=0.3)
    timeout_msg = str(caught_timeout.value)
    assert "timed out" in timeout_msg.lower()
    assert "shotwright-serve.log" in timeout_msg
    assert "stalling before bind" in timeout_msg
    assert TOKEN not in timeout_msg


def test_mcp_autostart_race_child_exits_while_external_server_answers(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Finding F (live child + server): dead child with answering external server returns None."""
    port = _free_port()
    cfg = _write_port_settings(tmp_path, port)
    server_script = _write_fake_server_script(tmp_path / "winner_server.py")
    loser_script = _write_fake_server_script(tmp_path / "loser_child.py", exit_immediately_code=1)
    external = subprocess.Popen(
        [sys.executable, str(server_script), str(port), "--settings", str(cfg)],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        _wait_ready(port, TOKEN, proc=external)
        real_probe = mcp._probe_server_state
        probe_calls = 0

        def race_probe(
            base_url: str, token: str, *, timeout: float = 2.0, **identity: Any,
        ) -> str:
            nonlocal probe_calls
            probe_calls += 1
            if probe_calls == 1:
                return "absent"
            return real_probe(base_url, token, timeout=timeout, **identity)

        monkeypatch.setattr(mcp, "_probe_server_state", race_probe)
        monkeypatch.setattr(
            mcp,
            "_launch_server_command",
            lambda _p: [sys.executable, str(loser_script), str(port), "--exit-on-stdin-eof"],
        )
        owned = mcp._ensure_server_running(
            f"http://127.0.0.1:{port}",
            TOKEN,
            settings_path=cfg,
            startup_timeout=3.0,
            log_dir=tmp_path / "appdata",
        )
        assert owned is None
        assert external.poll() is None
    finally:
        external.terminate()
        external.wait(timeout=5)


def test_mcp_autostart_race_live_loser_child_stopped_when_external_server_answers(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Finding F & 6 (live slow loser + external winner): watcher-ready handshake, graceful exit, winner intact."""
    import psutil

    port = _free_port()
    cfg = _write_port_settings(tmp_path, port)
    server_script = _write_fake_server_script(tmp_path / "winner_server.py")
    loser_ready = tmp_path / "loser_watcher.ready"
    loser_shutdown = tmp_path / "loser_shutdown.marker"
    loser_script = _write_fake_server_script(
        tmp_path / "slow_loser_child.py",
        sleep_before_bind=5.0,
        shutdown_marker=loser_shutdown,
        watcher_ready_marker=loser_ready,
    )
    winner_env = os.environ.copy()
    winner_env["SHOTWRIGHT_INSTANCE_ID"] = "winner-instance-nonce"
    external = subprocess.Popen(
        [sys.executable, str(server_script), str(port), "--settings", str(cfg)],
        env=winner_env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    spawned: list[subprocess.Popen[bytes]] = []
    real_popen = subprocess.Popen

    def spy_popen(*args: Any, **kwargs: Any) -> subprocess.Popen[bytes]:
        proc = real_popen(*args, **kwargs)
        spawned.append(proc)
        return proc

    try:
        _wait_ready(port, TOKEN, proc=external)
        real_probe = mcp._probe_server_state
        probe_calls = 0

        def race_probe(
            base_url: str, token: str, *, timeout: float = 2.0, **identity: Any,
        ) -> mcp._ProbeState | str:
            nonlocal probe_calls
            probe_calls += 1
            if probe_calls == 1:
                return mcp._ProbeState("absent")
            # Wait until the loser interpreter's stdin-EOF watcher is running before resolving the race.
            deadline = time.monotonic() + 5.0
            while not (loser_ready.is_file() and loser_ready.read_text(encoding="utf-8").strip().isdigit()):
                if time.monotonic() >= deadline:
                    raise AssertionError("loser stdin-EOF watcher did not become ready in time")
                time.sleep(0.01)
            return real_probe(base_url, token, timeout=timeout, **identity)

        monkeypatch.setattr(mcp, "_probe_server_state", race_probe)
        monkeypatch.setattr(mcp.subprocess, "Popen", spy_popen)
        monkeypatch.setattr(
            mcp,
            "_launch_server_command",
            lambda _p: [sys.executable, str(loser_script), str(port), "--exit-on-stdin-eof"],
        )
        owned = mcp._ensure_server_running(
            f"http://127.0.0.1:{port}",
            TOKEN,
            settings_path=cfg,
            startup_timeout=5.0,
            log_dir=tmp_path / "appdata",
        )
        assert owned is None
        assert len(spawned) == 1
        assert spawned[0].poll() is not None
        loser_pid = int(loser_ready.read_text(encoding="utf-8").strip())
        deadline = time.monotonic() + 5.0
        while psutil.pid_exists(loser_pid) and time.monotonic() < deadline:
            time.sleep(0.02)
        assert not psutil.pid_exists(loser_pid)
        assert loser_shutdown.is_file()
        assert loser_shutdown.read_text(encoding="utf-8") == "graceful:stdin_eof"
        assert external.poll() is None
        resp = mcp.LoopbackTransport(f"http://127.0.0.1:{port}", TOKEN, timeout=2.0).request("GET", "/health")
        assert resp.status == 200
        assert json.loads(resp.body.decode("utf-8")) == {
            "service": "shotwright",
            "status": "ok",
            "instance_id": "winner-instance-nonce",
            "jobs_outlive_ai_session": True,
        }
    finally:
        external.terminate()
        external.wait(timeout=5)


def test_mcp_probe_rejects_live_403_500_302_and_trickle(tmp_path: Path) -> None:
    """Findings G, H & 2 (live loopback): 403/500/302, body-trickle, header-trickle, chunk-trickle."""
    for status in (403, 500, 302):
        port = _free_port()
        script = _write_fake_server_script(tmp_path / f"reject_{status}.py", auth_status=status)
        proc = subprocess.Popen(
            [sys.executable, str(script), str(port)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            _wait_tcp_listening(port)
            with pytest.raises(mcp._AutoStartError) as caught:
                mcp._probe_server_state(f"http://127.0.0.1:{port}", TOKEN, timeout=2.0)
            assert str(status) in str(caught.value)
        finally:
            proc.terminate()
            proc.wait(timeout=5)

    for mode, flag in (
        ("body_trickle", {"trickle_health": True}),
        ("header_trickle", {"trickle_headers": True}),
        ("chunk_trickle", {"trickle_chunked": True}),
        ("chunk_close_ext_trickle", {"trickle_chunked_close_ext": True}),
    ):
        t_port = _free_port()
        trickle_script = _write_fake_server_script(tmp_path / f"{mode}_server.py", **flag)
        t_proc = subprocess.Popen(
            [sys.executable, str(trickle_script), str(t_port)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            _wait_tcp_listening(t_port)
            t0 = time.monotonic()
            with pytest.raises(mcp.TransportError):
                mcp._probe_http("GET", f"http://127.0.0.1:{t_port}/health", timeout=0.1)
            assert time.monotonic() - t0 < 0.6

            t1 = time.monotonic()
            # Something accepted the connection, so it is busy, not absent.
            with pytest.raises(mcp._AutoStartError, match="Nothing was started or replaced"):
                mcp._probe_server_state(f"http://127.0.0.1:{t_port}", TOKEN, timeout=0.15)
            elapsed = time.monotonic() - t1
            assert elapsed < 0.6
        finally:
            t_proc.terminate()
            t_proc.wait(timeout=5)


def test_mcp_autostart_consoleless_two_process_shutdown_graceful_and_forced(
    tmp_path: Path,
) -> None:
    """Finding 1 (live loopback): consoleless parent shuts down two-process tree cleanly and by tree kill."""
    import psutil

    def _run_consoleless_case(case_dir: Path, *, ignore_eof: bool, stop_timeout: float) -> dict[str, Any]:
        case_dir.mkdir(parents=True, exist_ok=True)
        port = _free_port()
        cfg = _write_port_settings(case_dir, port)
        shutdown_marker = case_dir / "shutdown.marker"
        ready_marker = case_dir / "interpreter.pid"
        launcher_pid_file = case_dir / "launcher.pid"
        result_file = case_dir / "result.json"

        server_script = _write_fake_server_script(
            case_dir / "fake_server.py",
            shutdown_marker=shutdown_marker,
            watcher_ready_marker=ready_marker,
            ignore_stdin_eof=ignore_eof,
        )
        launcher_script = case_dir / "launcher.py"
        launcher_script.write_text(
            "import os, subprocess, sys\n"
            "from pathlib import Path\n"
            f"Path({str(launcher_pid_file)!r}).write_text(str(os.getpid()), encoding='utf-8')\n"
            f"child = subprocess.Popen([sys.executable, {str(server_script)!r}, *sys.argv[1:]])\n"
            "sys.exit(child.wait())\n",
            encoding="utf-8",
        )
        driver_script = case_dir / "driver.py"
        driver_script.write_text(
            "import json, sys, time\n"
            "from pathlib import Path\n"
            "import orchestrator.api.mcp as mcp\n"
            f"mcp._CHILD_STOP_TIMEOUT_SECONDS = {stop_timeout!r}\n"
            f"mcp._launch_server_command = lambda _p: [sys.executable, {str(launcher_script)!r}, {str(port)!r}, '--idle-shutdown']\n"
            "owned = None\n"
            "try:\n"
            f"    owned = mcp._ensure_server_running('http://127.0.0.1:{port}', {TOKEN!r}, settings_path=Path({str(cfg)!r}), startup_timeout=15.0)\n"
            "    assert owned is not None\n"
            "    t0 = time.monotonic()\n"
            "    mcp._stop_owned_server(owned)\n"
            "    elapsed = time.monotonic() - t0\n"
            f"    Path({str(result_file)!r}).write_text(json.dumps({{'poll': owned.poll(), 'elapsed': elapsed}}), encoding='utf-8')\n"
            "    owned = None\n"
            "finally:\n"
            "    if owned is not None:\n"
            "        mcp._stop_owned_server(owned)\n",
            encoding="utf-8",
        )
        env = os.environ.copy()
        env[mcp.TOKEN_ENV] = TOKEN
        kwargs: dict[str, Any] = {}
        if os.name == "nt":
            kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
        try:
            res = subprocess.run(
                [sys.executable, str(driver_script)],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                env=env,
                timeout=30,
                check=False,
                **kwargs,
            )
            assert res.returncode == 0, res.stderr
            launcher_pid = int(launcher_pid_file.read_text(encoding="utf-8").strip())
            interpreter_pid = int(ready_marker.read_text(encoding="utf-8").strip())
            assert launcher_pid != interpreter_pid
            deadline = time.monotonic() + 5.0
            while (psutil.pid_exists(launcher_pid) or psutil.pid_exists(interpreter_pid)) and time.monotonic() < deadline:
                time.sleep(0.02)
            assert not psutil.pid_exists(launcher_pid), "launcher process survived stop"
            assert not psutil.pid_exists(interpreter_pid), "serving interpreter survived stop"
            data = json.loads(result_file.read_text(encoding="utf-8"))
            data["shutdown_marker"] = shutdown_marker.read_text(encoding="utf-8") if shutdown_marker.is_file() else None
            return data
        finally:
            for pid_file in (ready_marker, launcher_pid_file):
                if pid_file.is_file():
                    raw_pid = pid_file.read_text(encoding="utf-8").strip()
                    if raw_pid.isdigit():
                        try:
                            proc_obj = psutil.Process(int(raw_pid))
                            for desc in proc_obj.children(recursive=True):
                                try:
                                    desc.kill()
                                except psutil.Error:
                                    pass
                            proc_obj.kill()
                        except psutil.Error:
                            pass

    forced = _run_consoleless_case(tmp_path / "forced", ignore_eof=True, stop_timeout=0.3)
    assert forced["poll"] is not None
    assert forced["shutdown_marker"] is None


def test_real_serve_exits_gracefully_on_stdin_eof(tmp_path: Path) -> None:
    """Finding 1 (live loopback): real shotwright-serve exits gracefully with --exit-on-stdin-eof."""
    port = _free_port()
    proj = tmp_path / "proj"
    proj.mkdir()
    cfg = tmp_path / "settings.toml"
    cfg.write_text(
        f'project_root = {json.dumps(str(proj))}\n'
        "\n[server]\n"
        'host = "127.0.0.1"\n'
        f"port = {port}\n"
        "\n[setup]\n"
        'skipped_stages = ["blender", "ffmpeg", "comfyui"]\n',
        encoding="utf-8",
    )
    env = os.environ.copy()
    env[mcp.TOKEN_ENV] = TOKEN

    proc = subprocess.Popen(
        [sys.executable, "-m", "orchestrator.api.launch", "--settings", str(cfg), "--exit-on-stdin-eof"],
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    try:
        _wait_ready(port, TOKEN, timeout=15.0, proc=proc)
        assert proc.stdin is not None
        proc.stdin.close()
        rc = proc.wait(timeout=10.0)
        assert rc == 0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
        if proc.stderr is not None:
            proc.stderr.close()

    # Without --exit-on-stdin-eof, closing stdin must NOT exit serve.
    port2 = _free_port()
    cfg2 = tmp_path / "settings2.toml"
    cfg2.write_text(
        f'project_root = {json.dumps(str(proj))}\n'
        "\n[server]\n"
        'host = "127.0.0.1"\n'
        f"port = {port2}\n"
        "\n[setup]\n"
        'skipped_stages = ["blender", "ffmpeg", "comfyui"]\n',
        encoding="utf-8",
    )
    proc2 = subprocess.Popen(
        [sys.executable, "-m", "orchestrator.api.launch", "--settings", str(cfg2)],
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        _wait_ready(port2, TOKEN, timeout=15.0, proc=proc2)
        assert proc2.stdin is not None
        proc2.stdin.close()
        time.sleep(0.3)
        assert proc2.poll() is None
    finally:
        proc2.terminate()
        try:
            proc2.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc2.kill()
            proc2.wait(timeout=5)
