"""S9 part 1: ``shotwright start``, written from the spec only.

Real CLI processes and real Shotwright servers, with scratch settings, a scratch project root,
a made-up token and free loopback ports. Only processes started by these tests are stopped.
Token values are compared as booleans so that a failure cannot print them.
"""

from __future__ import annotations

import http.server
import json
import os
import secrets
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import psutil
import pytest

if os.name != "nt":
    pytest.skip("Windows Job Objects and process trees", allow_module_level=True)

from tests.jobs.test_s8_server_lifetime_spec_independent import (  # noqa: F401  (fixtures)
    _BREAKAWAY_OK,
    _KILL_ON_CLOSE,
    REPO_ROOT,
    _environment_traps_breakaway,
    _free_port,
    _health,
    _kill,
    _ours,
    jobs,
)

_PYTHON = sys.executable
_RUN_LIMIT = 60


def listener_pids(port: int) -> set[int]:
    return {
        row.pid for row in psutil.net_connections(kind="tcp")
        if row.status == psutil.CONN_LISTEN and row.laddr.port == port
    }


def same_path_text(path: Path, text: str) -> bool:
    """Whether ``text`` names ``path``, ignoring case, separators and JSON escaping."""
    def fold(value: str) -> str:
        return value.replace("\\\\", "\\").replace("\\", "/").lower()

    return fold(str(path)) in fold(text)


class Rig:
    """One scratch settings folder, project root, token and free port."""

    def __init__(self, folder: Path, *, port: int | None = None, idle: float | None = None,
                 token: str | None = None, root: Path | None = None) -> None:
        self.folder = folder
        self.token = token or secrets.token_urlsafe(32)
        self.port = port or _free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        self.appdata = folder / "appdata"
        self.settings = self.appdata / "Shotwright" / "settings.toml"
        self.settings.parent.mkdir(parents=True, exist_ok=True)
        self.root = root or folder / "projects"
        self.root.mkdir(parents=True, exist_ok=True)
        self.log = self.settings.parent / "shotwright-serve.log"
        self.write_settings(idle=idle)

    def write_settings(self, *, idle: float | None = None, root: str | None = None) -> None:
        idle_line = "" if idle is None else f"idle_shutdown_seconds = {idle}\n"
        self.settings.write_text(
            f"project_root = {json.dumps(root if root is not None else str(self.root))}\n"
            f'\n[server]\nhost = "127.0.0.1"\nport = {self.port}\n{idle_line}'
            '\n[setup]\nskipped_stages = ["blender", "ffmpeg", "comfyui"]\n',
            encoding="utf-8",
        )

    def env(self, **extra: str) -> dict[str, str]:
        env = {
            key: value for key, value in os.environ.items()
            if not key.upper().startswith("SHOTWRIGHT_") and key.upper() != "HF_TOKEN"
        }
        env.update({
            "SHOTWRIGHT_TOKEN": self.token,
            "APPDATA": str(self.appdata),
            "PYTHONPATH": str(REPO_ROOT),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONIOENCODING": "utf-8",
        })
        env.update(extra)
        return env

    def argv(self, command: str, *args: str, settings: str | None = None,
             root: str | None = None, flags: bool = True) -> list[str]:
        argv = [_PYTHON, "-m", "orchestrator.api"]
        if flags:
            argv += ["--settings", settings or str(self.settings)]
            if root is not None:
                argv += ["--project-root", root]
        return [*argv, command, *args]

    def cli(self, command: str, *args: str, **where) -> subprocess.CompletedProcess[str]:
        done = subprocess.run(
            self.argv(command, *args, **where), cwd=REPO_ROOT, env=self.env(),
            stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8",
            errors="replace", timeout=_RUN_LIMIT,
        )
        self.assert_no_token(done.stdout + done.stderr, "CLI output")
        return done

    def start_json(self, **where) -> dict:
        done = self.cli("start", "--json", **where)
        assert done.returncode == 0, f"start failed: {done.stdout}\n{done.stderr}"
        return json.loads(done.stdout)

    def assert_no_token(self, text: str, where: str) -> None:
        exposed = self.token in text
        assert not exposed, f"token exposed in {where}"

    def assert_token_not_on_disk_or_command_lines(self) -> None:
        for process in _ours(self.folder):
            try:
                line = " ".join(process.cmdline())
            except psutil.NoSuchProcess:
                continue
            self.assert_no_token(line, "a command line")
        for path in self.folder.rglob("*"):
            # The settings file is the test's own input (one test puts the token in it).
            if path.is_file() and path != self.settings:
                self.assert_no_token(path.read_text(encoding="utf-8", errors="replace"), path.name)

    def server_pid(self) -> int:
        pids = listener_pids(self.port)
        assert len(pids) == 1, f"expected one listener on the port, found {len(pids)}"
        return pids.pop()

    def assert_nothing_running(self) -> None:
        psutil.wait_procs(_ours(self.folder), timeout=15)
        left = _ours(self.folder)
        assert not left, f"processes left: {[p.cmdline()[1:6] for p in left]}"
        assert not listener_pids(self.port), "a listener was left behind"


@pytest.fixture
def rig(tmp_path: Path):
    made = Rig(tmp_path)
    yield made
    _kill(_ours(tmp_path))


class CommandLineRecorder:
    """Samples the command lines of this test's processes while a command runs."""

    def __init__(self, rig: Rig) -> None:
        self.rig = rig
        self.lines: set[str] = set()
        self._done = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._done.is_set():
            for process in _ours(self.rig.folder):
                try:
                    self.lines.add(" ".join(process.cmdline()))
                except psutil.NoSuchProcess:
                    pass
            self._done.wait(0.05)

    def __enter__(self) -> CommandLineRecorder:
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._done.set()
        self._thread.join(20)
        for line in self.lines:
            self.rig.assert_no_token(line, "a command line during start")


# Stands in for an AI app's shell: a process already inside the job runs ``shotwright start``,
# so the job is outside the venv launcher's own one, as it is in real use.
_SHELL = (
    "import subprocess, sys\n"
    "sys.stdin.buffer.read(1)\n"
    "sys.exit(subprocess.run(sys.argv[1:], stdin=subprocess.DEVNULL).returncode)\n"
)


def start_inside(rig: Rig, job, *args: str) -> str:
    """Run ``shotwright start`` from a shell process inside ``job`` and return its stdout."""
    process = subprocess.Popen(
        [sys._base_executable, "-c", _SHELL, *rig.argv("start", *args)], cwd=REPO_ROOT,
        env=rig.env(), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    try:
        job.assign(process)
        out, err = process.communicate(b"g", timeout=_RUN_LIMIT)
    except BaseException:
        process.kill()
        raise
    text = (out + err).decode("utf-8", errors="replace")
    rig.assert_no_token(text, "CLI output")
    assert process.returncode == 0, text
    return out.decode("utf-8", errors="replace")


def stays_up(rig: Rig, pid: int, seconds: float) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if listener_pids(rig.port) != {pid}:
            return False
        threading.Event().wait(0.25)
    return _health(rig.port) is not None


# --- 1. returns healthy, with the facts -----------------------------------------------------


def test_start_returns_a_healthy_server_and_prints_the_facts(rig: Rig) -> None:
    with CommandLineRecorder(rig) as recorder:
        done = rig.cli("start")
    assert done.returncode == 0, done.stderr
    health = _health(rig.port)
    assert health and health["status"] == "ok", "start returned without a healthy server"
    out = done.stdout
    assert rig.url in out
    assert same_path_text(rig.settings, out), out
    assert same_path_text(rig.root, out), out
    assert "shotwright" in out and " stop" in out, "no instruction for stopping it"
    assert recorder.lines, "no command line was observed"
    rig.assert_token_not_on_disk_or_command_lines()

    again = rig.start_json()

    assert rig.cli("stop").returncode == 0
    rig.assert_nothing_running()
    fresh = rig.start_json()
    for facts, state in ((again, "already_running"), (fresh, "started")):
        assert facts["state"] == state
        assert facts["url"] == rig.url
        assert same_path_text(rig.settings, facts["settings_file"])
        assert same_path_text(rig.root, facts["project_root"])
        assert any(isinstance(v, str) and v.rstrip().endswith("stop") for v in facts.values())
        assert isinstance(facts["jobs_outlive_ai_session"], bool)


def test_start_resolves_the_default_settings_and_a_project_root_override(rig: Rig) -> None:
    facts = rig.start_json(flags=False)  # per-user default settings file
    assert same_path_text(rig.settings, facts["settings_file"])
    assert same_path_text(rig.root, facts["project_root"])
    assert rig.cli("stop", flags=False).returncode == 0
    rig.assert_nothing_running()

    other = rig.folder / "other-projects"
    other.mkdir()
    facts = rig.start_json(root=str(other))
    assert same_path_text(other, facts["project_root"]), facts["project_root"]


# --- 2. survives the caller, ignores idleness -----------------------------------------------


def test_the_server_outlives_the_start_process_and_never_idles_out(tmp_path: Path) -> None:
    rig = Rig(tmp_path, idle=0.5)
    idle_server = None
    try:
        # Control: the same settings do stop an idle-shutdown (auto-started) server.
        idle_server = subprocess.Popen(
            [_PYTHON, "-m", "orchestrator.api.launch", "--idle-shutdown", "--settings",
             str(rig.settings)],
            cwd=REPO_ROOT, env=rig.env(), stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        assert idle_server.wait(timeout=45) == 0, "the control server did not idle out"

        assert rig.start_json()["state"] == "started"  # the CLI process has exited
        assert stays_up(rig, rig.server_pid(), 6.0), "the started server stopped by itself"

        stopped = rig.cli("stop")
        assert stopped.returncode == 0, stopped.stderr
        rig.assert_nothing_running()
    finally:
        if idle_server is not None and idle_server.poll() is None:
            idle_server.kill()
        _kill(_ours(tmp_path))


def test_the_server_survives_closing_the_job_that_ran_start(rig: Rig, jobs) -> None:
    if _environment_traps_breakaway():
        pytest.skip("this test runner is inside a job that no child can leave")
    (job,) = jobs(_KILL_ON_CLOSE | _BREAKAWAY_OK)
    facts = json.loads(start_inside(rig, job, "--json"))
    assert facts["state"] == "started" and facts["jobs_outlive_ai_session"] is True
    pid = rig.server_pid()
    job.close()
    assert stays_up(rig, pid, 2.0), "the server died with the job that ran start"


# --- 3. running it again --------------------------------------------------------------------


def test_running_start_again_says_so_and_starts_nothing(rig: Rig) -> None:
    rig.start_json()
    pid = rig.server_pid()
    processes = {p.pid for p in _ours(rig.folder)}
    done = rig.cli("start")
    assert done.returncode == 0, done.stderr
    assert "already running" in done.stdout.lower()
    assert rig.server_pid() == pid
    assert {p.pid for p in _ours(rig.folder)} == processes, "a second start left a process"
    facts = rig.start_json()
    assert facts["state"] == "already_running"
    rig.assert_token_not_on_disk_or_command_lines()


def test_an_ai_auto_started_server_is_reported_and_not_replaced(rig: Rig) -> None:
    adapter = subprocess.run(
        [_PYTHON, "-m", "orchestrator.api.mcp", "--settings", str(rig.settings)],
        input=b'{"jsonrpc":"2.0","id":1,"method":"ping"}\n', cwd=REPO_ROOT, env=rig.env(),
        capture_output=True, timeout=_RUN_LIMIT,
    )
    assert adapter.returncode == 0, adapter.stderr.decode("utf-8", errors="replace")
    pid = rig.server_pid()
    done = rig.cli("start")
    assert done.returncode == 0, done.stderr
    out = done.stdout.lower()
    assert "already running" in out
    assert "idle" in out and "session" in out, out
    assert "replace" in out and "stop" in out and " start" in out, out
    assert rig.server_pid() == pid, "start replaced the auto-started server"


def test_two_starts_at_once_leave_one_server_and_both_succeed(rig: Rig) -> None:
    pair = [
        subprocess.Popen(
            rig.argv("start", "--json"), cwd=REPO_ROOT, env=rig.env(), stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        for _ in range(2)
    ]
    try:
        results = [p.communicate(timeout=_RUN_LIMIT) for p in pair]
    finally:
        for process in pair:
            if process.poll() is None:
                process.kill()
    for process, (out, err) in zip(pair, results, strict=True):
        text = (out + err).decode("utf-8", errors="replace")
        rig.assert_no_token(text, "CLI output")
        assert process.returncode == 0, text
    states = sorted(json.loads(out)["state"] for out, _err in results)
    assert states in (["already_running", "started"], ["already_running", "already_running"],), states
    pid = rig.server_pid()
    server = psutil.Process(pid)
    allowed = {pid, server.ppid()}  # the venv launcher of the one server
    psutil.wait_procs([p for p in _ours(rig.folder) if p.pid not in allowed], timeout=15)
    extra = [p for p in _ours(rig.folder) if p.pid not in allowed]
    assert not extra, f"extra processes: {[p.cmdline()[1:6] for p in extra]}"
    rig.assert_token_not_on_disk_or_command_lines()


# --- 4. failed starts -----------------------------------------------------------------------


def _failed(rig: Rig, *args: str, **where) -> str:
    with CommandLineRecorder(rig):
        done = rig.cli("start", *args, **where)
    assert done.returncode != 0, done.stdout
    return done.stdout + done.stderr


@pytest.mark.parametrize("as_json", [False, True], ids=["text", "json"])
def test_a_server_that_crashes_at_startup_is_reported_with_the_log(rig: Rig, as_json: bool) -> None:
    with socket.socket() as blocker:  # bound, not listening: nothing answers, the bind fails
        blocker.bind(("127.0.0.1", rig.port))
        text = _failed(rig, *(["--json"] if as_json else []))
        rig.assert_nothing_running()
    assert "bind" in text.lower(), f"the end of the log is missing: {text}"
    assert rig.log.name in text, "the log is not named"
    rig.assert_token_not_on_disk_or_command_lines()


def test_a_missing_project_root_fails_with_the_reason(rig: Rig) -> None:
    missing = rig.folder / "does-not-exist"
    text = _failed(rig, root=str(missing))
    assert "does-not-exist" in text, text
    rig.assert_nothing_running()
    rig.assert_token_not_on_disk_or_command_lines()


def test_a_token_pasted_into_the_settings_is_redacted(rig: Rig) -> None:
    rig.write_settings(root=str(rig.folder / rig.token))
    # The owner accepts that a token used as project_root reaches the command line, so the
    # command lines are not checked here. Rig.cli asserts that no output holds the token.
    done = rig.cli("start")
    assert done.returncode != 0, done.stdout
    rig.assert_nothing_running()
    if rig.log.exists():
        rig.assert_no_token(rig.log.read_text(encoding="utf-8", errors="replace"), "the log")


def test_a_foreign_service_on_the_port_fails_the_start_and_is_left_alone(rig: Rig) -> None:
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"{}")

        def log_message(self, *args):
            pass

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", rig.port), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        text = _failed(rig)
        assert "not Shotwright" in text or "not a" in text.lower(), text
        assert not _ours(rig.folder), "a process was left behind"
        assert listener_pids(rig.port) == {os.getpid()}
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_a_running_server_with_another_token_fails_the_start_without_leaking(rig: Rig) -> None:
    rig.start_json()
    pid = rig.server_pid()
    processes = {p.pid for p in _ours(rig.folder)}
    owner_token = rig.token
    rig.token = secrets.token_urlsafe(32)
    text = _failed(rig)
    assert "SHOTWRIGHT_TOKEN" in text, text
    exposed = owner_token in text
    assert not exposed, "the running server's token was printed"
    assert rig.server_pid() == pid
    assert {p.pid for p in _ours(rig.folder)} == processes


# --- 5. trapped in a job --------------------------------------------------------------------


def test_start_inside_a_job_that_denies_breakaway_says_the_server_may_not_survive(
    rig: Rig, jobs,
) -> None:
    (job,) = jobs(_KILL_ON_CLOSE)
    text = start_inside(rig, job)
    assert "jobs_outlive_ai_session=false" in text, text
    assert "Lifetime warning" in text, f"no warning that the server may not survive: {text}"
    pid = rig.server_pid()

    facts = rig.start_json()
    assert facts["state"] == "already_running" and rig.server_pid() == pid
    assert facts["jobs_outlive_ai_session"] is False
    warning = facts["lifetime_warning"]
    assert warning and warning in text
    assert "shotwright start" in warning, f"the warning does not give the fix: {warning}"

    job.close()  # the premise: that job really does take the server with it
    psutil.wait_procs(_ours(rig.folder), timeout=10)
    assert not listener_pids(rig.port), "the server outlived a job it was reported bound to"
    rig.assert_token_not_on_disk_or_command_lines()
