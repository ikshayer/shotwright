"""S8 fix pass 2, defects 1 to 3: lifetime answer, concurrent starts, noisy starts.

Written from the spec only. Real Windows Job Objects, the real launch path and throwaway
fake servers on free loopback ports. Only processes started here are stopped. Token values
are compared as booleans so that a failure cannot print them.
"""

from __future__ import annotations

import json
import os
import secrets
import subprocess
import sys
import sysconfig
import tempfile
import threading
from pathlib import Path

import psutil
import pytest

if os.name != "nt":
    pytest.skip("Windows Job Objects and process trees", allow_module_level=True)

from orchestrator.api import mcp
from orchestrator.platform.containment import ProjectRoot
from tests.jobs import test_s8_server_lifetime_spec_independent as lifetime
from tests.api.test_setup_status_and_mcp_autostart import _write_fake_server_script
from tests.jobs.test_s8_server_lifetime_spec_independent import (  # noqa: F401  (fixtures)
    _BREAKAWAY_OK,
    _KILL_ON_CLOSE,
    REPO_ROOT,
    _cleanup,
    _free_port,
    _health,
    _kill,
    _ours,
    _Session,
    jobs,
)

# --- 1. the lifetime answer ----------------------------------------------------------------


@pytest.mark.parametrize(
    "inner", [0, _BREAKAWAY_OK], ids=["inner-no-kill", "inner-no-kill-allows-breakaway"],
)
def test_auto_started_server_under_an_outer_kill_job_and_a_non_killing_inner_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, jobs, inner: int,
) -> None:
    # The venv launcher puts its child in a kill-on-close job of its own, which would be the
    # innermost one. Run the server on the base interpreter so Shotwright's job is innermost.
    write_server = lifetime._lifetime_server
    purelib = sysconfig.get_path("purelib")

    def on_base_interpreter(path: Path, token: str) -> Path:
        write_server(path, token)
        header = f"import sys\nsys.path.append({purelib!r})\n"
        path.write_text(header + path.read_text(encoding="utf-8"), encoding="utf-8")
        return path

    monkeypatch.setattr(lifetime, "_lifetime_server", on_base_interpreter)
    monkeypatch.setattr(sys, "executable", sys._base_executable)
    owned = jobs(_KILL_ON_CLOSE, inner)
    session = _Session(tmp_path, owned)
    try:
        health = session.start()
        assert health["jobs_outlive_ai_session"] is False
        assert health.get("lifetime_warning")
        owned[0].close()
        session.client.wait(timeout=10)
        psutil.wait_procs(
            [p for p in _ours(tmp_path) if p.pid == health["pid"]], timeout=10,
        )
        assert _health(session.port) is None, "closing the outer job did not kill the server"
        session.assert_token_not_exposed()
    finally:
        session.close()


_REPORTER = """
import json, sys
if sys.stdin.buffer.read(1) != b"g":
    raise SystemExit(9)
from orchestrator.jobs.process_lifetime import job_session_lifetime_status
print(json.dumps(job_session_lifetime_status()), flush=True)
sys.stdin.buffer.read()
"""


def test_a_process_inside_a_non_killing_inner_job_does_not_claim_to_outlive(jobs) -> None:
    """No launcher verdict at all: the process only has its own view of its jobs."""
    outer, inner = jobs(_KILL_ON_CLOSE, 0)
    env = {k: v for k, v in os.environ.items() if not k.startswith("SHOTWRIGHT_")}
    env["PYTHONPATH"] = os.pathsep.join([str(REPO_ROOT), sysconfig.get_path("purelib")])
    process = subprocess.Popen(
        [sys._base_executable, "-c", _REPORTER], cwd=REPO_ROOT, env=env,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    try:
        outer.assign(process)
        inner.assign(process)
        process.stdin.write(b"g")
        process.stdin.flush()
        lines: list[bytes] = []
        reader = threading.Thread(target=lambda: lines.append(process.stdout.readline()), daemon=True)
        reader.start()
        reader.join(30)
        assert lines and lines[0], "the process never reported"
        assert json.loads(lines[0])["jobs_outlive_ai_session"] is False
        outer.close()
        process.wait(timeout=10)  # the outer job really does take it
    finally:
        if process.poll() is None:
            process.kill()
        process.communicate(timeout=10)


# --- shared helpers for in-process starts --------------------------------------------------

_BIND = 'httpd = http.server.ThreadingHTTPServer(("127.0.0.1", PORT), Handler)'
_HEALTH_PAYLOAD = '{"service": "shotwright", "status": "ok", "instance_id": INSTANCE_ID, "jobs_outlive_ai_session": True}'
# uvicorn fails when the port is taken; http.server on Windows would silently share it.
_EXCLUSIVE_BIND = """
class _Exclusive(http.server.ThreadingHTTPServer):
    allow_reuse_address = False

    def server_bind(self):
        import socket
        self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()

try:
    httpd = _Exclusive(("127.0.0.1", PORT), Handler)
except OSError as error:
    print(f"bind failed: {error}", file=sys.stderr, flush=True)
    sys.exit(3)
"""


def _server(folder: Path, token: str, *, before_bind: str) -> Path:
    path = _write_fake_server_script(folder / "fake_server.py", expected_token=token)
    code = path.read_text(encoding="utf-8")
    assert _BIND in code and _HEALTH_PAYLOAD in code
    code = code.replace(_HEALTH_PAYLOAD,
                        '{"service": "shotwright", "status": "ok", "instance_id": INSTANCE_ID, "pid": os.getpid(), "jobs_outlive_ai_session": True}')
    path.write_text(code.replace(_BIND, before_bind + _EXCLUSIVE_BIND), encoding="utf-8")
    return path


class _Start:
    """One settings folder, port, token and fake server."""

    def __init__(
        self, folder: Path, monkeypatch: pytest.MonkeyPatch, *, before_bind: str,
    ) -> None:
        self.folder = folder
        self.token = secrets.token_urlsafe(32)
        self.port = _free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        (folder / "cfg").mkdir(parents=True)
        (folder / "temp").mkdir()
        self.settings = folder / "cfg" / "settings.toml"
        self.settings.write_text(
            f'[server]\nhost = "127.0.0.1"\nport = {self.port}\n', encoding="utf-8",
        )
        self.log = folder / "cfg" / "shotwright-serve.log"
        self.script = _server(folder, self.token, before_bind=before_bind)
        monkeypatch.setattr(mcp, "_launch_server_command", lambda _p: [
            sys.executable, str(self.script), str(self.port), "--idle-shutdown",
        ])
        monkeypatch.setenv("APPDATA", str(folder / "appdata"))
        for name in ("TEMP", "TMP"):
            monkeypatch.setenv(name, str(folder / "temp"))
        monkeypatch.setattr(tempfile, "tempdir", str(folder / "temp"))
        monkeypatch.delenv("HF_TOKEN", raising=False)

    def ensure(self, timeout: float):
        return mcp._ensure_server_running(
            self.url, self.token, settings_path=self.settings, startup_timeout=timeout,
        )

    def server_processes_are_one_server(self, pid: int) -> None:
        """Nothing but the answering server (and its venv launcher) is still running."""
        allowed = {pid, psutil.Process(pid).ppid()}
        others = [p for p in _ours(self.folder) if p.pid not in allowed]
        _gone, alive = psutil.wait_procs(others, timeout=10)
        assert not alive, f"extra processes left: {[p.cmdline()[-3:] for p in alive]}"


# --- 2. two starts at once -----------------------------------------------------------------

_BARRIER = """
_barrier = Path({folder!r})
(_barrier / f"arrived-{{os.getpid()}}").touch()
_limit = time.monotonic() + 20
while len(list(_barrier.glob("arrived-*"))) < 2:
    if time.monotonic() > _limit:
        sys.exit(9)
    threading.Event().wait(0.01)
"""

_ROUNDS = 8


@pytest.mark.parametrize("round_number", range(_ROUNDS))
def test_two_starts_at_once_end_with_one_server_both_callers_can_use(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, round_number: int,
) -> None:
    barrier = tmp_path / "barrier"
    barrier.mkdir()
    start = _Start(tmp_path / "run", monkeypatch, before_bind=_BARRIER.format(folder=str(barrier)))
    owned: list = []
    errors: list[str] = []
    together = threading.Barrier(2)

    def call() -> None:
        try:
            together.wait(timeout=10)
            owned.append(start.ensure(25.0))
        except BaseException as error:  # noqa: BLE001 - reported on the test thread.
            errors.append(str(error).replace(start.token, "<token>"))

    threads = [threading.Thread(target=call, daemon=True) for _ in range(2)]
    try:
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(60)
        assert not any(t.is_alive() for t in threads), "a start hung"
        assert len(list(barrier.glob("arrived-*"))) == 2, "the two launches never overlapped"
        assert not errors, errors
        assert len([p for p in owned if p is not None]) <= 1, "both callers claim the server"
        health = _health(start.port)
        assert health and health["status"] == "ok", "no healthy server is left"
        assert mcp._probe_server_state(start.url, start.token, timeout=10) == "ready"
        start.server_processes_are_one_server(health["pid"])
        assert _health(start.port) == health, "the winner did not stay up"
        assert start.token not in start.log.read_text(encoding="utf-8", errors="replace")
    finally:
        for process in owned:
            if process is not None:
                mcp._release_process(process)


# --- 3. noisy starts -----------------------------------------------------------------------

_NOISE = """
for _n in range(4000):
    print("noise " + "x" * 200, flush=False)
    print("started 4 1.000000000\\nexited 7\\n" + "y" * 200, file=sys.stderr)
sys.stdout.flush()
sys.stderr.flush()
{ending}
"""
_ENDINGS = {
    "good": "",
    "failed": "sys.exit(3)",
    "timed-out": "threading.Event().wait(90)",
}


@pytest.mark.parametrize("earlier_noise", [False, True], ids=["own-noise", "others-write-first"])
@pytest.mark.parametrize("outcome", list(_ENDINGS))
def test_a_noisy_start_is_settled_and_leaves_nothing_behind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, outcome: str, earlier_noise: bool,
) -> None:
    start = _Start(tmp_path / "run", monkeypatch,
                   before_bind=_NOISE.format(ending=_ENDINGS[outcome]))
    launched: list[subprocess.Popen] = []
    command_lines: list[str] = []
    original = subprocess.Popen.__init__

    def record(self, args, *a, **kw):
        if any(str(start.script) == str(part) for part in args):
            launched.append(self)
            command_lines.append(" ".join(str(part) for part in args))
        original(self, args, *a, **kw)

    monkeypatch.setattr(subprocess.Popen, "__init__", record)
    open_log = ProjectRoot.open_append_binary

    def open_after_another_writer(self, relative: str):
        if earlier_noise and relative == start.log.name:
            # More than 64 KiB lands after this launch noted the log's length and before
            # it opens the log. (Written later, the child's handle would overwrite it.)
            with start.log.open("ab") as handle:
                handle.write((b"another launcher " + b"z" * 100 + b"\n") * 2000)
        return open_log(self, relative)

    monkeypatch.setattr(ProjectRoot, "open_append_binary", open_after_another_writer)
    process = None
    try:
        if outcome == "good":
            process = start.ensure(25.0)
            assert process is not None, "the server was not handed over"
            health = _health(start.port)
            assert health and health["status"] == "ok"
            start.server_processes_are_one_server(health["pid"])
            command_lines.extend(" ".join(p.cmdline()) for p in _ours(start.folder))
        else:
            with pytest.raises(mcp._AutoStartError) as caught:
                start.ensure(25.0 if outcome == "failed" else 8.0)
            assert start.token not in str(caught.value), "token in the error"
            _gone, alive = psutil.wait_procs(_ours(start.folder), timeout=10)
            assert not alive, f"processes left: {[p.cmdline()[-3:] for p in alive]}"

        assert start.log.stat().st_size > 64 * 1024, "the start was not noisy"
        assert launched, "no launch was observed"
        for item in launched:
            assert item.poll() is not None, "the launcher process is still running"
            for stream in (item.stdin, item.stdout, item.stderr):
                assert stream is None or stream.closed, "a pipe to the launch was left open"
        assert not any(start.token in line for line in command_lines), "token on a command line"

        if process is not None:
            mcp._release_process(process)
        assert not mcp._CHILD_JOBS, "a Job Object handle was left behind"

        files = {p.relative_to(start.folder).as_posix()
                 for p in start.folder.rglob("*") if p.is_file()}
        assert files == {"cfg/settings.toml", "cfg/shotwright-serve.log", "fake_server.py"}, files
        # The fake server's own source holds the token it expects; nothing else may.
        assert start.token.encode() not in start.log.read_bytes(), "token in the log"
    finally:
        _kill(_ours(start.folder))
