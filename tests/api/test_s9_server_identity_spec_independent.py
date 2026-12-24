"""S9 part 2: never using the wrong server, written from the spec only.

Real Shotwright servers, real CLI and MCP adapter processes, scratch settings and project
roots, a made-up token and free loopback ports. Only the older server is a small fake. Only
processes started here are stopped.
"""

from __future__ import annotations

import _winapi
import http.server
import json
import os
import queue
import secrets
import subprocess
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

if os.name != "nt":
    pytest.skip("Windows paths and junctions", allow_module_level=True)

from orchestrator.api.routes import OPERATIONS
from tests.api.test_s9_start_command_spec_independent import (
    _PYTHON,
    _RUN_LIMIT,
    REPO_ROOT,
    Rig,
    _health,
    _kill,
    _ours,
    listener_pids,
    same_path_text,
)

_PING = b'{"jsonrpc":"2.0","id":1,"method":"ping"}\n'


@pytest.fixture(autouse=True)
def _stop_everything(tmp_path: Path):
    yield
    _kill(_ours(tmp_path))


def _adapter(rig: Rig, *args: str, settings: str | None = None) -> subprocess.CompletedProcess:
    done = subprocess.run(
        [_PYTHON, "-m", "orchestrator.api.mcp", "--settings", settings or str(rig.settings), *args],
        input=_PING, cwd=REPO_ROOT, env=rig.env(), capture_output=True, timeout=_RUN_LIMIT,
    )
    rig.assert_no_token(
        (done.stdout + done.stderr).decode("utf-8", errors="replace"), "adapter output",
    )
    return done


def _together(*calls):
    """Run client processes that only read the server's state at the same time."""
    with ThreadPoolExecutor(len(calls)) as pool:
        return [future.result() for future in [pool.submit(call) for call in calls]]


def _assert_names_both(text: str, client: tuple[Path, Path], server: tuple[Path, Path]) -> None:
    for path in (*client, *server):
        assert same_path_text(path, text), f"{path} is not named in: {text}"
    assert "shotwright stop" in text, f"no remedy: {text}"
    assert "port" in text.lower(), f"the different-port remedy is missing: {text}"


def _pair(tmp_path: Path, kind: str) -> tuple[Rig, Rig]:
    """A server owner and a client on the same address whose files differ in ``kind``."""
    server = Rig(tmp_path / "server")
    return server, _client_of(server, tmp_path / "client", kind)


def _client_of(server: Rig, folder: Path, kind: str) -> Rig:
    client = Rig(
        folder, port=server.port, token=server.token,
        root=server.root if kind == "settings" else None,
    )
    if kind == "root":
        client.settings = server.settings
        client.appdata = server.appdata
        client.log = server.log
    return client


_FAKE_TOOLS = [
    {
        "name": name, "description": name, "input_schema": {"type": "object", "properties": props},
        "http": {"method": method, "path": "/projects", "path_params": [], "query_params": [],
                 "body": body},
    }
    for name, method, body, props in (
        ("list_projects", "GET", None, {}),
        ("create_project", "POST", "json", {"payload": {"type": "object"}}),
    )
]


class FakeServer:
    """A stand-in server on a rig's port, for exact timing and for a pre-S9 server.

    ``identity=False`` is a server from before S9: no ``/server-info``, and it ignores the
    expected-files headers, so it would accept any change.
    """

    def __init__(self, rig: Rig, *, identity: bool = True) -> None:
        self.rig = rig
        self.identity = identity
        self.delay = 0.0
        self.drop_changes = False
        self.requests: list[tuple[str, str]] = []
        self._closing = threading.Event()
        fake = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def _answer(self) -> None:
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                path = self.path.split("?")[0]
                fake.requests.append((self.command, path))
                if fake.drop_changes and (self.command, path) == ("POST", "/projects"):
                    self.close_connection = True  # received, then the connection breaks
                    return
                fake._closing.wait(fake.delay)
                status, body = fake._reply(self.command, path)
                data = json.dumps(body).encode()
                try:
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                except OSError:
                    pass  # the client gave up waiting
                if (self.command, path) == ("POST", "/shutdown"):
                    threading.Thread(target=fake.close, daemon=True).start()

            do_GET = do_POST = _answer

            def log_message(self, *args) -> None:
                pass

        class Httpd(http.server.ThreadingHTTPServer):
            allow_reuse_address = False  # on Windows it would let a second server bind too

        self.httpd = Httpd(("127.0.0.1", rig.port), Handler)
        self._thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self._thread.start()

    def _reply(self, method: str, path: str) -> tuple[int, object]:
        if (method, path) == ("GET", "/health"):
            return 200, {"service": "shotwright", "status": "ok"}
        if (method, path) == ("POST", "/health"):
            return 405, {"error": "http_error"}
        if path == "/server-info" and self.identity:
            return 200, {
                "service": "shotwright", "settings_file": str(self.rig.settings.resolve()),
                "project_root": str(self.rig.root.resolve()), "settings_changed": False,
                "idle_shutdown_enabled": False,
            }
        if path == "/tool-manifest":
            return 200, {"tools": _FAKE_TOOLS}
        if path == "/projects":
            return 200, {"projects": []} if method == "GET" else {"created": True}
        if (method, path) == ("POST", "/shutdown"):
            return 200, {"shutting_down": True, "unfinished_jobs": [], "unconfirmed_job_ids": []}
        return 404, {"error": "http_error"}

    def count(self, method: str, path: str) -> int:
        return self.requests.count((method, path))

    def close(self) -> None:
        if not self._closing.is_set():
            self._closing.set()
            self.httpd.shutdown()
            self.httpd.server_close()


@pytest.fixture(scope="module")
def shared(tmp_path_factory: pytest.TempPathFactory):
    """One running server for the cases that only try, and fail, to disturb it."""
    folder = tmp_path_factory.mktemp("s9shared")
    rig = Rig(folder / ("s9mark" + secrets.token_hex(6)))
    try:
        rig.start_json()
        yield rig
    finally:
        _kill(_ours(folder))


class Session:
    """A long-running MCP adapter spoken to over stdio."""

    def __init__(self, rig: Rig, *args: str) -> None:
        self.rig = rig
        self.stderr_path = rig.folder / "adapter.stderr"
        self.stderr = self.stderr_path.open("wb")
        self.process = subprocess.Popen(
            [_PYTHON, "-m", "orchestrator.api.mcp", "--settings", str(rig.settings), *args],
            cwd=REPO_ROOT, env=rig.env(), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=self.stderr,
        )
        self.replies: queue.Queue = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()
        self.next_id = 0

    def _read(self) -> None:
        for line in self.process.stdout:
            self.replies.put(line)

    def ask(self, method: str, params: dict | None = None) -> dict:
        self.next_id += 1
        message = {"jsonrpc": "2.0", "id": self.next_id, "method": method, "params": params or {}}
        self.process.stdin.write(json.dumps(message).encode() + b"\n")
        self.process.stdin.flush()
        line = self.replies.get(timeout=_RUN_LIMIT).decode("utf-8")
        self.rig.assert_no_token(line, "an MCP reply")
        return json.loads(line)

    def warnings(self) -> str:
        return self.stderr_path.read_text(encoding="utf-8", errors="replace")

    def close(self) -> None:
        if self.process.poll() is None:
            self.process.stdin.close()
            try:
                self.process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=10)
        self.stderr.close()
        self.rig.assert_no_token(self.warnings(), "adapter stderr")


def _failure_text(reply: dict) -> str:
    if "error" in reply:
        return reply["error"]["message"]
    assert reply["result"].get("isError"), f"the call succeeded: {reply}"
    return "\n".join(c.get("text", "") for c in reply["result"]["content"])


def _project_arguments(session: Session, project_id: str) -> dict:
    """Arguments for pipeline_create_project, read while the right server is connected."""
    tools = session.ask("tools/list")
    schema = {t["name"]: t for t in tools["result"]["tools"]}["pipeline_create_project"]
    project = {"project_id": project_id, "title": "identity test"}
    return {"payload": project} if "payload" in schema["inputSchema"]["properties"] else project


# --- 6. different files ---------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["root", "settings"])
def test_a_server_with_different_files_is_not_used_or_stopped(
    shared: Rig, tmp_path: Path, kind: str,
) -> None:
    server = shared
    client = _client_of(server, tmp_path / "client", kind)
    pid = server.server_pid()
    where = {"root": str(client.root)} if kind == "root" else {}
    extra = ("--project-root", str(client.root)) if kind == "root" else ()
    mine = (client.settings, client.root)
    theirs = (server.settings, server.root)

    *adapters, started = _together(
        lambda: _adapter(client, *extra),
        lambda: _adapter(client, "--no-auto-start", *extra),
        lambda: client.cli("start", **where),
    )
    for args, done in zip(((), ("--no-auto-start",)), adapters, strict=True):
        err = done.stderr.decode("utf-8", errors="replace")
        assert done.returncode != 0, f"the adapter {args} used the wrong server: {done.stdout}"
        assert not done.stdout.strip(), done.stdout
        _assert_names_both(err, mine, theirs)
    done = started
    assert done.returncode != 0, f"start accepted the wrong server: {done.stdout}"
    _assert_names_both(done.stdout + done.stderr, mine, theirs)
    assert server.server_pid() == pid
    assert _health(server.port)


def test_two_starts_with_different_files_the_loser_refuses_the_winner(tmp_path: Path) -> None:
    first, second = _pair(tmp_path, "settings")
    rigs = (first, second)
    processes = [
        subprocess.Popen(
            rig.argv("start", "--json"), cwd=REPO_ROOT, env=rig.env(), stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        for rig in rigs
    ]
    try:
        outputs = [p.communicate(timeout=_RUN_LIMIT) for p in processes]
    finally:
        for process in processes:
            if process.poll() is None:
                process.kill()
    codes = [p.returncode for p in processes]
    assert sorted(c == 0 for c in codes) == [False, True], (codes, outputs)
    win, lose = (0, 1) if codes[0] == 0 else (1, 0)
    text = (outputs[lose][0] + outputs[lose][1]).decode("utf-8", errors="replace")
    first.assert_no_token(text, "the loser's output")
    assert rigs[lose].log.exists(), "the loser never launched, so no start race was lost"
    _assert_names_both(
        text, (rigs[lose].settings, rigs[lose].root), (rigs[win].settings, rigs[win].root),
    )
    info = _get(rigs[win], "/server-info", token=True)[1]
    assert same_path_text(rigs[win].settings, info), "the winning server was disturbed"


def test_two_adapters_with_different_files_the_loser_refuses_the_winner(tmp_path: Path) -> None:
    first, second = _pair(tmp_path, "settings")
    rigs = (first, second)
    results: dict[int, subprocess.CompletedProcess] = {}
    threads = [
        threading.Thread(target=lambda i=i: results.__setitem__(i, _adapter(rigs[i])), daemon=True)
        for i in range(2)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(_RUN_LIMIT + 10)
    codes = [results[0].returncode, results[1].returncode]
    assert sorted(c == 0 for c in codes) == [False, True], (codes, [r.stderr for r in results.values()])
    win, lose = (0, 1) if codes[0] == 0 else (1, 0)
    assert rigs[lose].log.exists(), "the loser never launched, so no start race was lost"
    _assert_names_both(
        results[lose].stderr.decode("utf-8", errors="replace"),
        (rigs[lose].settings, rigs[lose].root), (rigs[win].settings, rigs[win].root),
    )
    assert len(listener_pids(first.port)) == 1


@pytest.mark.parametrize("args", [(), ("--no-auto-start",)], ids=["owned", "external"])
def test_on_reconnect_a_server_with_other_files_is_refused(tmp_path: Path, args: tuple) -> None:
    mine, other = _pair(tmp_path, "settings")
    other.root = other.folder / "other-root"
    other.root.mkdir()
    other.write_settings()
    if args:
        mine.start_json()
    session = Session(mine, *args)
    try:
        health = session.ask("tools/call", {"name": "pipeline_health", "arguments": {}})
        assert not health.get("result", {}).get("isError"), health
        arguments = _project_arguments(session, "intruder")
        assert mine.cli("stop").returncode == 0
        other.start_json()
        pid = other.server_pid()

        calls = (("pipeline_health", {}), ("pipeline_create_project", arguments))
        for name, given in calls:
            text = _failure_text(session.ask("tools/call", {"name": name, "arguments": given}))
            _assert_names_both(text, (mine.settings, mine.root), (other.settings, other.root))
        listed = session.ask("tools/list")
        assert "error" in listed, f"tools were listed from the wrong server: {str(listed)[:300]}"
        _assert_names_both(
            listed["error"]["message"], (mine.settings, mine.root), (other.settings, other.root),
        )
        assert not (other.root / "intruder").exists(), "the wrong project root was written"
        assert other.server_pid() == pid, "the other server was stopped"
    finally:
        session.close()


# --- 7. the same files written differently --------------------------------------------------


def test_the_same_files_written_differently_still_match(tmp_path: Path) -> None:
    rig = Rig(tmp_path / "MixedCase")
    link = tmp_path / "linked"
    _winapi.CreateJunction(str(rig.folder), str(link))
    try:
        rig.start_json(root=str(rig.root))
        pid = rig.server_pid()

        def through_link(path: Path) -> str:
            return str(link / path.relative_to(rig.folder))

        def dotted(path: Path) -> str:
            return os.path.join(str(path.parent), "nowhere", "..", path.name)

        variants = {
            "upper case": (str(rig.settings).upper(), str(rig.root).upper()),
            "forward slashes": (rig.settings.as_posix(), rig.root.as_posix()),
            "dot-dot": (dotted(rig.settings), dotted(rig.root)),
            "trailing slash": (str(rig.settings), str(rig.root) + os.sep),
            "junction": (through_link(rig.settings), through_link(rig.root)),
        }
        failures = []
        runs = _together(*(
            lambda s=settings, r=root: rig.cli("start", "--json", settings=s, root=r)
            for settings, root in variants.values()
        ))
        for name, done in zip(variants, runs, strict=True):
            if done.returncode != 0 or json.loads(done.stdout)["state"] != "already_running":
                failures.append(f"{name}: {done.returncode} {done.stdout} {done.stderr}")
            elif json.loads(done.stdout)["settings_changed"]:
                failures.append(f"{name}: reported as changed settings")
        assert not failures, "\n".join(failures)

        settings, root = variants["junction"]
        done = _adapter(rig, "--project-root", root.upper(), settings=settings.upper())
        assert done.returncode == 0, done.stderr.decode("utf-8", errors="replace")
        assert rig.server_pid() == pid
    finally:
        os.rmdir(link)


# A server and clients with no settings file at all. The built-in port is 8765, so the built-in
# defaults are given a free port here, and launching is made impossible in the client.
_NO_FILE = '''
import os, sys, json
from pathlib import Path
role, port, root = sys.argv[1], int(sys.argv[2]), sys.argv[3]
from orchestrator.platform.settings import ResolvedSettings, Settings
settings = Settings.model_validate({
    "project_root": root, "server": {"host": "127.0.0.1", "port": port},
    "setup": {"skipped_stages": ["blender", "ffmpeg", "comfyui"]},
})
if role == "serve":
    from orchestrator.api.app import serve
    serve(settings, os.environ["SHOTWRIGHT_TOKEN"], settings_path=None)
    raise SystemExit(0)
from orchestrator.api import cli, mcp
def never(*a, **k):
    raise SystemExit(77)
mcp._launch_server_command = never
if role == "cli":
    raise SystemExit(cli.main(["start", "--json"], settings=settings))
mcp.resolve_settings = lambda *a, **k: ResolvedSettings(settings=settings, path=None, source="builtin_default")
raise SystemExit(mcp.main(["--no-auto-start"] if role == "adapter-no-start" else []))
'''


def _no_file(rig: Rig, script: Path, role: str, root: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [_PYTHON, str(script), role, str(rig.port), str(root)], input=_PING, cwd=REPO_ROOT,
        env=rig.env(), capture_output=True, timeout=_RUN_LIMIT,
    )


def _no_file_roles(rig: Rig, script: Path) -> list:
    roles = ("cli", "adapter", "adapter-no-start")
    runs = _together(*(lambda role=role: _no_file(rig, script, role, rig.root) for role in roles))
    return list(zip(roles, runs, strict=True))


def test_no_settings_file_matches_only_no_settings_file(tmp_path: Path) -> None:
    rig = Rig(tmp_path)
    rig.settings.unlink()
    script = tmp_path / "no_file.py"
    script.write_text(_NO_FILE, encoding="utf-8")
    log = (tmp_path / "server.out").open("wb")
    server = subprocess.Popen(
        [_PYTHON, str(script), "serve", str(rig.port), str(rig.root)], cwd=REPO_ROOT,
        env=rig.env(), stdin=subprocess.DEVNULL, stdout=log, stderr=log,
    )
    try:
        for _ in range(200):
            if _health(rig.port):
                break
            assert server.poll() is None, (tmp_path / "server.out").read_text()
            threading.Event().wait(0.1)
        for role, done in _no_file_roles(rig, script):
            assert done.returncode == 0, (role, done.returncode, done.stdout, done.stderr)

        # A client that does have a settings file must not use this server.
        rig.write_settings()
        done = _adapter(rig, "--no-auto-start")
        assert done.returncode != 0, "a client with a settings file used a server without one"
        err = done.stderr.decode("utf-8", errors="replace")
        assert same_path_text(rig.settings, err) and "no settings file" in err.lower(), err
        assert server.poll() is None
    finally:
        server.kill()
        server.wait(timeout=10)
        log.close()


def test_a_client_without_a_settings_file_refuses_a_server_with_one(
    shared: Rig, tmp_path: Path,
) -> None:
    rig = shared
    pid = rig.server_pid()
    script = tmp_path / "no_file.py"
    script.write_text(_NO_FILE, encoding="utf-8")
    for role, done in _no_file_roles(rig, script):
        text = (done.stdout + done.stderr).decode("utf-8", errors="replace")
        assert done.returncode not in (0, 77), (role, done.returncode, text)
        assert "no settings file" in text.lower(), (role, text)
    assert rig.server_pid() == pid


# --- 8. settings edited after the start -----------------------------------------------------


def test_settings_edited_after_the_start_are_still_used_with_a_restart_warning(
    tmp_path: Path,
) -> None:
    rig = Rig(tmp_path)
    rig.start_json()
    pid = rig.server_pid()
    session = Session(rig)
    try:
        before = session.ask("tools/call", {"name": "pipeline_health", "arguments": {}})
        assert not before["result"].get("isError"), before
        assert "restart" not in session.warnings().lower()
        rig.write_settings(idle=1234)
        after = session.ask("tools/call", {"name": "pipeline_health", "arguments": {}})
        assert not after["result"].get("isError"), after
        seen = session.warnings() + json.dumps(after)
        assert "older" in seen.lower() and "shotwright stop" in seen, f"no warning: {seen}"
    finally:
        session.close()

    modes = ((), ("--no-auto-start",))
    *adapters, started = _together(
        lambda: _adapter(rig), lambda: _adapter(rig, "--no-auto-start"), lambda: rig.cli("start"),
    )
    for args, done in zip(modes, adapters, strict=True):
        assert done.returncode == 0, done.stderr
        err = done.stderr.decode("utf-8", errors="replace")
        assert "older" in err.lower() and "shotwright stop" in err, f"no warning {args}: {err}"

    done = started
    assert done.returncode == 0, done.stderr
    assert "older" in done.stdout.lower() and "stop" in done.stdout, done.stdout
    facts = rig.start_json()
    assert facts["settings_changed"] is True and facts["settings_warning"]
    assert rig.server_pid() == pid


# --- 9. a server too old to say what it uses ------------------------------------------------

def test_an_older_server_is_not_used_and_stop_still_stops_it(tmp_path: Path) -> None:
    rig = Rig(tmp_path)
    old = FakeServer(rig, identity=False)
    try:
        adapter, no_start, started = _together(
            lambda: _adapter(rig), lambda: _adapter(rig, "--no-auto-start"),
            lambda: rig.cli("start"),
        )
        results = {"adapter": adapter, "no-auto-start": no_start}
        texts = {k: v.stderr.decode("utf-8", errors="replace") for k, v in results.items()}
        results["start"], texts["start"] = started, started.stdout + started.stderr
        for name, done in results.items():
            assert done.returncode != 0, f"{name} used an older server"
            assert "older version" in texts[name], (name, texts[name])
            assert "shotwright stop" in texts[name], (name, texts[name])
        assert not old.count("POST", "/shutdown"), "the older server was stopped"
        assert not old.count("POST", "/projects")
        assert _health(rig.port)

        stopped = rig.cli("stop")
        assert stopped.returncode == 0, stopped.stderr
        assert rig.url in stopped.stdout, stopped.stdout
        assert "older version" in stopped.stdout, stopped.stdout
        old._thread.join(30)
        assert not old._thread.is_alive()
        # The fake server closes its socket just after its thread ends.
        deadline = time.monotonic() + 10
        while listener_pids(rig.port) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert not listener_pids(rig.port)
    finally:
        old.close()


# --- 10. nothing is revealed without the token ----------------------------------------------


def _get(rig: Rig, path: str, *, token: bool | str = False, method: str = "GET",
         headers: dict | None = None) -> tuple[int, str]:
    request = urllib.request.Request(rig.url + path, method=method, headers=dict(headers or {}))
    if token:
        request.add_header("X-Loopback-Token", rig.token if token is True else token)
    if method == "POST":
        request.add_header("Content-Type", "application/json")
        # No body: a refusal that leaves body bytes unread can abort the connection on Windows.
        request.data = b""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(request, timeout=30) as response:
            return response.status, str(response.headers) + response.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as error:
        with error:
            return error.code, str(error.headers) + error.read().decode("utf-8", "replace")


def test_without_the_token_nothing_reveals_the_settings_path_or_project_root(
    shared: Rig,
) -> None:
    rig = shared
    marker = rig.folder.name
    created = rig.cli("create_project", "--data", '{"project_id": "demo", "title": "demo"}')
    assert created.returncode == 0, created.stderr
    assert marker in _get(rig, "/server-info", token=True)[1], "the premise: the marker is in the paths"

    paths = [
        "/health", "/health?detailed=true", "/server-info", "/tool-manifest", "/openapi.json",
        "/docs", "/redoc", "/nowhere", "/shutdown", "/projects/demo/nowhere",
    ]
    identity = {
        "none": {},
        "wrong": {
            "X-Shotwright-Expected-Settings-File": "C%3A%5Cx.toml",
            "X-Shotwright-Expected-Project-Root": "C%3A%5Cx",
        },
        "half": {"X-Shotwright-Expected-Project-Root": "C%3A%5Cx"},
        "bad-host": {"Host": "example.invalid"},
        "bad-origin": {"Origin": "http://example.invalid"},
    }
    requests = [(m, p, h) for p in paths for m in ("GET", "POST") for h in identity.values()
                if not (m == "POST" and p == "/shutdown" and not h)]
    requests.append(("POST", "/shutdown", {}))
    for operation in OPERATIONS:
        path = operation.path
        for name in ("project_id",):
            path = path.replace("{%s}" % name, "demo")
        while "{" in path:
            path = path[:path.index("{")] + "x" + path[path.index("}") + 1:]
        requests.append((operation.method, path, {}))

    leaks = []
    for method, path, headers in requests:
        for token in (False, "not-the-token"):
            status, text = _get(rig, path, token=token, method=method, headers=headers)
            if marker.lower() in text.lower():
                leaks.append(f"{method} {path} -> {status}")
    assert not sorted(set(leaks)), sorted(set(leaks))
    assert _health(rig.port), "the server did not survive the probing"


# --- 11. stop is the remedy -----------------------------------------------------------------


@pytest.mark.parametrize(
    "kind, as_json", [("root", False), ("settings", True)], ids=["root-text", "settings-json"],
)
def test_stop_stops_a_mismatched_server_and_says_which(
    tmp_path: Path, kind: str, as_json: bool,
) -> None:
    server, client = _pair(tmp_path, kind)
    server.start_json()
    where = {"root": str(client.root)} if kind == "root" else {}
    done = client.cli("stop", *(["--json"] if as_json else []), **where)
    assert done.returncode == 0, done.stderr
    assert same_path_text(server.settings, done.stdout), done.stdout
    assert same_path_text(server.root, done.stdout), done.stdout
    assert server.url in done.stdout
    server.assert_nothing_running()
