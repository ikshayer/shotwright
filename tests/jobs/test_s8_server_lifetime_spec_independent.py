"""S8 item 4: the auto-started server outlives its client wherever Windows allows it.

Written from the S8 spec only. A throwaway "client" process runs the adapter's real launch
path against a tiny fake server, then is destroyed by a parent-PID tree kill or by closing
a kill-on-close Job Object. Only processes started here are stopped. Token values are
compared as booleans so that a failure cannot print them.
"""

from __future__ import annotations

import ctypes
import json
import os
import secrets
import socket
import subprocess
import sys
import sysconfig
import threading
import time
import urllib.request
from ctypes import wintypes
from pathlib import Path

import psutil
import pytest

if os.name != "nt":
    pytest.skip("Windows Job Objects and process trees", allow_module_level=True)

from orchestrator.api import mcp
from orchestrator.jobs import process_lifetime
from tests.api.test_setup_status_and_mcp_autostart import _write_fake_server_script

REPO_ROOT = Path(__file__).resolve().parents[2]
_WAIT = 30.0
_KILL_ON_CLOSE = 0x2000
_BREAKAWAY_OK = 0x800
_BREAKAWAY_FROM_JOB = 0x01000000


class _Job:
    """A test-owned Job Object, independent of the product's job helpers."""

    def __init__(self, flags: int) -> None:
        self.kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        self.kernel.CreateJobObjectW.restype = wintypes.HANDLE
        self.kernel.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        self.kernel.SetInformationJobObject.argtypes = [
            wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD,
        ]
        self.kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        self.kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        self.handle = self.kernel.CreateJobObjectW(None, None)
        assert self.handle, ctypes.get_last_error()
        info = process_lifetime._JobExtendedLimitInformation()
        info.BasicLimitInformation.LimitFlags = flags
        assert self.kernel.SetInformationJobObject(
            self.handle, 9, ctypes.byref(info), ctypes.sizeof(info),
        ), ctypes.get_last_error()

    def assign(self, process: subprocess.Popen) -> None:
        assert self.kernel.AssignProcessToJobObject(self.handle, int(process._handle)), (
            ctypes.get_last_error()
        )

    def close(self) -> None:
        if self.handle:
            self.kernel.CloseHandle(self.handle)
            self.handle = None


def _free_port() -> int:
    while True:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        if port != 8765:
            return port


def _ours(marker: Path) -> list[psutil.Process]:
    """Processes whose command line mentions this test's private folder."""
    found = []
    for process in psutil.process_iter():
        try:
            if str(marker) in " ".join(process.cmdline()):
                found.append(process)
        except (psutil.NoSuchProcess, psutil.AccessDenied, OSError):
            continue
    return found


def _kill(processes: list[psutil.Process]) -> None:
    for process in processes:
        try:
            process.kill()
        except psutil.NoSuchProcess:
            pass
    psutil.wait_procs(processes, timeout=10)


@pytest.fixture(autouse=True)
def _cleanup(tmp_path: Path):
    yield
    _kill(_ours(tmp_path))


def _health(port: int) -> dict | None:
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(f"http://127.0.0.1:{port}/health", timeout=2) as response:
            return json.loads(response.read())
    except OSError:
        return None


def _lifetime_server(path: Path, token: str) -> Path:
    """The existing fake server, reporting lifetime the way the real /health does."""
    _write_fake_server_script(path, expected_token=token)
    code = path.read_text(encoding="utf-8")
    old = '{"service": "shotwright", "status": "ok", "instance_id": INSTANCE_ID, "jobs_outlive_ai_session": True}'
    assert old in code
    code = code.replace(old, (
        '{"service": "shotwright", "status": "ok", "instance_id": INSTANCE_ID, "pid": os.getpid(), '
        "**job_session_lifetime_status()}"
    ))
    header = (
        f"import sys\nsys.path.insert(0, {str(REPO_ROOT)!r})\n"
        "from orchestrator.jobs.process_lifetime import job_session_lifetime_status\n"
    )
    path.write_text(header + code, encoding="utf-8")
    return path


_CLIENT = """
import json, logging, subprocess, sys, traceback
from pathlib import Path

config = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
if sys.stdin.buffer.read(1) != b"g":
    raise SystemExit(9)
logging.basicConfig(filename=config["client_log"], level=logging.DEBUG)

_real = subprocess.Popen.__init__
def _record(self, args, *a, **kw):
    with open(config["argv_log"], "a", encoding="utf-8") as handle:
        handle.write(json.dumps([str(x) for x in args]) + "\\n")
    _real(self, args, *a, **kw)
subprocess.Popen.__init__ = _record

result = {"ok": False, "error": None}
try:
    import os
    from orchestrator.api import mcp
    mcp._launch_server_command = lambda _p: [
        config["python"], config["server"], str(config["port"]), "--idle-shutdown"]
    mcp._ensure_server_running(
        "http://127.0.0.1:%d" % config["port"], os.environ[mcp.TOKEN_ENV],
        settings_path=Path(config["settings"]), startup_timeout=20.0)
    result["ok"] = True
except BaseException:
    result["error"] = traceback.format_exc()[-1500:]
Path(config["result"] + ".tmp").write_text(json.dumps(result), encoding="utf-8")
Path(config["result"] + ".tmp").replace(config["result"])
sys.stdin.buffer.read()
"""


class _Session:
    """A client process inside the given jobs (outermost first) that auto-starts a server."""

    def __init__(self, tmp_path: Path, jobs: list[_Job]) -> None:
        self.tmp = tmp_path
        self.token = secrets.token_urlsafe(32)
        self.port = _free_port()
        settings = tmp_path / "cfg" / "settings.toml"
        settings.parent.mkdir()
        settings.write_text(f'[server]\nhost = "127.0.0.1"\nport = {self.port}\n', encoding="utf-8")
        server = _lifetime_server(tmp_path / "fake_server.py", self.token)
        client = tmp_path / "client.py"
        client.write_text(_CLIENT, encoding="utf-8")
        self.files = {name: tmp_path / name for name in ("client.log", "argv.log", "result.json")}
        self.serve_log = settings.parent / "shotwright-serve.log"
        config = tmp_path / "config.json"
        config.write_text(json.dumps({
            "python": sys.executable, "server": str(server), "port": self.port,
            "settings": str(settings), "client_log": str(self.files["client.log"]),
            "argv_log": str(self.files["argv.log"]), "result": str(self.files["result.json"]),
        }), encoding="utf-8")
        env = {k: v for k, v in os.environ.items()
               if k not in {"HF_TOKEN", "SHOTWRIGHT_SETTINGS"}}
        env[mcp.TOKEN_ENV] = self.token
        env["APPDATA"] = str(tmp_path / "appdata")
        env["PYTHONPATH"] = os.pathsep.join([str(REPO_ROOT), sysconfig.get_path("purelib")])
        # The base interpreter, so no venv launcher adds a Job Object of its own.
        self.client = subprocess.Popen(
            [sys._base_executable, str(client), str(config)], cwd=REPO_ROOT, env=env,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        for job in jobs:
            job.assign(self.client)
        self.client.stdin.write(b"g")
        self.client.stdin.flush()

    def start(self) -> dict:
        """Wait for the launch path to return and give back the server's /health."""
        deadline = time.monotonic() + _WAIT
        while not self.files["result.json"].exists():
            assert self.client.poll() is None, "the client died during auto-start"
            assert time.monotonic() < deadline, "auto-start never returned"
            threading.Event().wait(0.05)
        result = json.loads(self.files["result.json"].read_text(encoding="utf-8"))
        assert result["ok"], result["error"].replace(self.token, "<token>")
        health = _health(self.port)
        assert health and health["status"] == "ok"
        return health

    def tree(self) -> list[psutil.Process]:
        root = psutil.Process(self.client.pid)
        return [*root.children(recursive=True), root]

    def server_still_answers(self, health: dict) -> bool:
        # A short settle so that an asynchronous job kill has had time to land.
        threading.Event().wait(1.0)
        after = _health(self.port)
        return bool(after) and after["pid"] == health["pid"]

    def assert_token_not_exposed(self) -> None:
        for process in [*_ours(self.tmp)]:
            try:
                assert not any(self.token in part for part in process.cmdline()), "token on argv"
            except psutil.NoSuchProcess:
                pass
        for path in (*self.files.values(), self.serve_log):
            if path.exists():
                exposed = self.token in path.read_text(encoding="utf-8", errors="replace")
                assert not exposed, f"token written to {path.name}"

    def close(self) -> None:
        if self.client.poll() is None:
            _kill(self.tree())
        out, err = self.client.communicate(timeout=10)
        assert self.token.encode() not in out + err, "token in client output"


@pytest.fixture
def jobs():
    made: list[_Job] = []

    def make(*flags: int) -> list[_Job]:
        made.extend(_Job(value) for value in flags)
        return made[-len(flags):]

    yield make
    for job in reversed(made):
        job.close()


def _environment_traps_breakaway() -> bool:
    """True when the test runner itself sits in a job that a child cannot break out of."""
    try:
        process = subprocess.Popen(
            [sys._base_executable, "-c", "import sys; sys.stdin.read()"], stdin=subprocess.PIPE,
            creationflags=_BREAKAWAY_FROM_JOB | subprocess.CREATE_NO_WINDOW,
        )
    except PermissionError:
        return True
    try:
        return process_lifetime.process_in_any_job(int(process._handle))
    finally:
        process.kill()
        process.wait(timeout=10)


def test_server_survives_a_recursive_kill_by_parent_pid(tmp_path: Path) -> None:
    session = _Session(tmp_path, [])
    try:
        health = session.start()
        session.assert_token_not_exposed()
        tree = session.tree()
        assert health["pid"] not in {p.pid for p in tree}, "server is still the client's descendant"
        _kill(tree)
        assert session.server_still_answers(health), "server died with the client's process tree"
    finally:
        session.close()
        session.assert_token_not_exposed()


@pytest.mark.parametrize("depth", [1, 2], ids=["one-job", "nested-jobs"])
def test_server_survives_closing_kill_on_close_jobs_that_allow_breakaway(
    tmp_path: Path, jobs, depth: int,
) -> None:
    owned = jobs(*[_KILL_ON_CLOSE | _BREAKAWAY_OK] * depth)
    session = _Session(tmp_path, owned)
    try:
        health = session.start()
        for job in reversed(owned):
            job.close()
        session.client.wait(timeout=10)  # proves the job really killed the client
        assert session.server_still_answers(health), "server died with the client's job"
        session.assert_token_not_exposed()
    finally:
        session.close()


def test_health_reports_true_when_nothing_holds_the_server(tmp_path: Path, jobs) -> None:
    if _environment_traps_breakaway():
        pytest.skip("this test runner is inside a job no child can leave; 'true' is unreachable")
    session = _Session(tmp_path, jobs(_KILL_ON_CLOSE | _BREAKAWAY_OK))
    try:
        assert session.start()["jobs_outlive_ai_session"] is True
    finally:
        session.close()


@pytest.mark.parametrize(
    "flags",
    [
        (_KILL_ON_CLOSE,),
        (_KILL_ON_CLOSE, _KILL_ON_CLOSE | _BREAKAWAY_OK),
        (_KILL_ON_CLOSE, _KILL_ON_CLOSE),
    ],
    ids=["breakaway-denied", "outer-job-traps-inner-allows", "both-deny"],
)
def test_a_server_that_cannot_outlive_the_client_says_so(tmp_path: Path, jobs, flags) -> None:
    owned = jobs(*flags)
    session = _Session(tmp_path, owned)
    try:
        health = session.start()
        assert health["jobs_outlive_ai_session"] is False
        assert health.get("lifetime_warning"), "the AI must be told plainly"
        owned[0].close()
        session.client.wait(timeout=10)
        # The premise of the 'false': the outermost job really does take the server with it.
        threading.Event().wait(1.0)
        assert _health(session.port) is None, "server outlived a job it was reported bound to"
        session.assert_token_not_exposed()
    finally:
        session.close()


# --- failed starts leave nothing behind ----------------------------------------------------

_GRANDCHILD = (
    "import subprocess, sys, time\n"
    "from pathlib import Path\n"
    "marker = sys.argv[1]\n"
    "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(90)', marker])\n"
    "Path(marker).write_text('spawned')\n"
    "{ending}\n"
)


def _failed_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, code: str, timeout: float,
) -> tuple[float, str]:
    script = tmp_path / "failing_server.py"
    script.write_text(code, encoding="utf-8")
    marker = tmp_path / "spawned.marker"
    monkeypatch.setattr(mcp, "_launch_server_command",
                        lambda _p: [sys.executable, str(script), str(marker)])
    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))
    monkeypatch.delenv("HF_TOKEN", raising=False)
    settings = tmp_path / "settings.toml"
    port = _free_port()
    settings.write_text(f'[server]\nhost = "127.0.0.1"\nport = {port}\n', encoding="utf-8")
    token = secrets.token_urlsafe(32)
    started = time.monotonic()
    with pytest.raises(mcp._AutoStartError) as caught:
        mcp._ensure_server_running(f"http://127.0.0.1:{port}", token,
                                   settings_path=settings, startup_timeout=timeout)
    elapsed = time.monotonic() - started
    assert token not in str(caught.value)
    log = tmp_path / "shotwright-serve.log"
    assert token not in log.read_text(encoding="utf-8", errors="replace")
    return elapsed, str(caught.value)


def _assert_nothing_left(tmp_path: Path) -> None:
    psutil.wait_procs(_ours(tmp_path), timeout=10)
    left = _ours(tmp_path)
    assert not left, f"processes left after a failed start: {[p.cmdline()[-2:] for p in left]}"


@pytest.mark.parametrize("ending", ["sys.exit(3)", "time.sleep(90)"], ids=["crash", "hang"])
def test_a_failed_start_leaves_no_process_behind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ending: str,
) -> None:
    _failed_start(tmp_path, monkeypatch, _GRANDCHILD.format(ending=ending), timeout=6.0)
    assert (tmp_path / "spawned.marker").exists(), "the fake server never ran"
    _assert_nothing_left(tmp_path)


def test_a_server_that_crashes_at_startup_is_reported_without_waiting_out_the_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    elapsed, _message = _failed_start(tmp_path, monkeypatch, "raise SystemExit(3)\n", timeout=20.0)
    _assert_nothing_left(tmp_path)
    assert elapsed < 12.0, f"a crashed server was only reported after {elapsed:.1f} s of a 20 s limit"
