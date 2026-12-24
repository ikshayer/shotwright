"""S9 fix pass 1: reconnecting, slow servers, changed settings and printed commands.

Written from the spec. Real servers wherever the behaviour depends on them; a small fake where
the timing has to be exact. Scratch settings and roots, a made-up token and free loopback
ports. Only processes started here are stopped.
"""

from __future__ import annotations

import base64
import os
import re
import subprocess
import sysconfig
import threading
import time
from pathlib import Path

import pytest

if os.name != "nt":
    pytest.skip("PowerShell, cmd and Windows paths", allow_module_level=True)

from orchestrator.api.mcp import LoopbackTransport, McpServer, _Target
from tests.api.test_s9_server_identity_spec_independent import (
    FakeServer,
    Session,
    _assert_names_both,
    _pair,
)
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

_SLOW = 2.6  # longer than the 2 s limit in the defect
_CREATED = re.compile(r'"POST /projects HTTP/1\.1" 2\d\d')


@pytest.fixture(autouse=True)
def _stop_everything(tmp_path: Path):
    yield
    _kill(_ours(tmp_path))


def _call(session: Session, name: str, arguments: dict | None = None) -> tuple[bool, str]:
    """(failed, all the text the AI receives)."""
    reply = session.ask("tools/call", {"name": name, "arguments": arguments or {}})
    return _outcome(reply)


def _outcome(reply: dict) -> tuple[bool, str]:
    if "error" in reply:
        return True, reply["error"]["message"]
    result = reply["result"]
    return bool(result.get("isError")), "\n".join(c.get("text", "") for c in result["content"])


def _change(session: Session, project_id: str) -> dict:
    """The arguments of pipeline_create_project, shaped by the tool's own schema."""
    tools = session.ask("tools/list")["result"]["tools"]
    schema = {t["name"]: t for t in tools}["pipeline_create_project"]["inputSchema"]
    project = {"project_id": project_id, "title": "reconnect test"}
    return {"payload": project} if "payload" in schema["properties"] else project


def _creations(*rigs: Rig) -> int:
    """Successful project creations in the servers' access logs."""
    return sum(
        len(_CREATED.findall(rig.log.read_text(encoding="utf-8", errors="replace")))
        for rig in rigs if rig.log.exists()
    )


def _wait_until(condition, limit: float, what: str) -> None:
    deadline = time.monotonic() + limit
    while not condition():
        assert time.monotonic() < deadline, f"timed out waiting for {what}"
        threading.Event().wait(0.1)


# --- 1. the auto-started server went away ---------------------------------------------------


@pytest.mark.parametrize("first", ["change", "read"])
def test_after_an_idle_shutdown_the_next_call_succeeds(tmp_path: Path, first: str) -> None:
    rig = Rig(tmp_path, idle=3)
    session = Session(rig)
    try:
        change = _change(session, "after_idle")
        _wait_until(lambda: not listener_pids(rig.port), 45, "the idle shutdown")

        calls = [("pipeline_create_project", change), ("pipeline_list_projects", {})]
        if first == "read":
            calls.reverse()
        texts = {}
        for name, arguments in calls:
            failed, texts[name] = _call(session, name, arguments)
            assert not failed, f"{name}: {texts[name]}"
            assert "outcome unknown" not in texts[name].lower(), texts[name]
        assert (rig.root / "after_idle").is_dir()
        assert _creations(rig) == 1, "the change did not happen exactly once"
    finally:
        session.close()


# --- 2. sent, then the connection broke -----------------------------------------------------


def _assert_unknown(failed: bool, text: str) -> None:
    assert failed and "outcome unknown" in text.lower(), text
    assert "pipeline_list_projects" in text, f"no way to check is named: {text}"


def test_a_change_sent_before_the_connection_broke_is_unknown_and_not_repeated(
    tmp_path: Path,
) -> None:
    rig = Rig(tmp_path)
    fake = FakeServer(rig)
    session = Session(rig, "--no-auto-start")
    try:
        change = _change(session, "sent_once")
        fake.drop_changes = True
        _assert_unknown(*_call(session, "pipeline_create_project", change))
        assert fake.count("POST", "/projects") == 1, "the change was sent again"
    finally:
        session.close()
        fake.close()


def _target(rig: Rig) -> _Target:
    return _Target(rig.url, rig.settings.resolve(), rig.root.resolve())


def _in_process(rig: Rig, **options) -> McpServer:
    transport = LoopbackTransport(
        rig.url, rig.token, timeout=30, target=_target(rig),
        load_target=lambda: _target(rig), **options.pop("transport", {}),
    )
    return McpServer(transport, **options)


def _ask(server: McpServer, name: str, arguments: dict) -> tuple[bool, str]:
    return _outcome(server.handle({
        "jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": {"name": name, "arguments": arguments},
    }))


def test_an_owned_server_restart_does_not_repeat_a_change_that_was_sent(tmp_path: Path) -> None:
    rig = Rig(tmp_path)
    fake = FakeServer(rig)
    restarts = []
    server = _in_process(rig, restart_server=lambda: restarts.append(1) or True)
    try:
        assert not _ask(server, "pipeline_list_projects", {})[0]
        fake.drop_changes = True
        _assert_unknown(*_ask(server, "pipeline_create_project", {"payload": {}}))
        assert restarts == [1], "the premise: the owned server is restarted"
        assert fake.count("POST", "/projects") == 1, "the change was sent again"
    finally:
        fake.close()


# --- 3. a slow server is not a stopped one --------------------------------------------------


def _assert_not_taken_for_stopped(text: str) -> None:
    low = text.lower()
    for phrase in ("restart", "cannot reach", "may not be running", "outcome unknown", "stop"):
        assert phrase not in low, f"a slow server is described with {phrase!r}: {text}"


def test_a_server_that_becomes_slow_during_a_session_still_answers(tmp_path: Path) -> None:
    rig = Rig(tmp_path)
    fake = FakeServer(rig)
    session = Session(rig, "--no-auto-start")
    try:
        change = _change(session, "slow")
        fake.delay = _SLOW
        for name, arguments in (
            ("pipeline_create_project", change), ("pipeline_list_projects", {}),
        ):
            failed, text = _call(session, name, arguments)
            assert not failed, f"{name}: {text}"
            _assert_not_taken_for_stopped(text)
        assert fake.count("POST", "/projects") == 1
    finally:
        session.close()
        fake.close()


@pytest.mark.parametrize("when", ["first-use", "after-a-broken-connection"])
def test_the_identity_check_waits_for_a_slow_server(tmp_path: Path, when: str) -> None:
    rig = Rig(tmp_path)
    fake = FakeServer(rig)
    restarts = []
    server = _in_process(rig, restart_server=lambda: restarts.append(1) or True)
    try:
        if when == "after-a-broken-connection":
            fake.drop_changes = True
            _assert_unknown(*_ask(server, "pipeline_create_project", {"payload": {}}))
            fake.drop_changes = False
            restarts.clear()
        before = fake.count("POST", "/projects")
        fake.delay = _SLOW
        for name, arguments in (
            ("pipeline_create_project", {"payload": {}}), ("pipeline_list_projects", {}),
        ):
            failed, text = _ask(server, name, arguments)
            assert not failed, f"{name}: {text}"
            _assert_not_taken_for_stopped(text)
        assert not restarts, "a slow server was restarted"
        assert fake.count("POST", "/projects") == before + 1
    finally:
        fake.close()


@pytest.mark.parametrize(
    "args", [(), ("--no-auto-start",)], ids=["auto-start", "no-auto-start"],
)
def test_a_server_that_is_slow_when_the_adapter_starts_is_used_as_it_is(
    tmp_path: Path, args: tuple,
) -> None:
    rig = Rig(tmp_path)
    fake = FakeServer(rig)
    fake.delay = _SLOW
    session = Session(rig, *args)
    try:
        session.next_id += 1
        session.process.stdin.write(
            b'{"jsonrpc":"2.0","id":1,"method":"tools/call",'
            b'"params":{"name":"pipeline_list_projects","arguments":{}}}\n'
        )
        session.process.stdin.flush()
        _wait_until(
            lambda: not session.replies.empty() or session.process.poll() is not None,
            _RUN_LIMIT, "a reply or the adapter's exit",
        )
        if session.process.poll() is not None:
            session.process.wait(10)
            pytest.fail(f"the adapter gave up on a slow server: {session.warnings()}")
        reply = session.replies.get(timeout=5).decode("utf-8")
        rig.assert_no_token(reply, "an MCP reply")
        assert '"isError": true' not in reply and '"error"' not in reply, reply
        _assert_not_taken_for_stopped(session.warnings())
        assert not rig.log.exists(), "a second server was launched beside the slow one"
    finally:
        session.close()
        fake.close()


# --- 4. a different server takes over the port ----------------------------------------------


@pytest.mark.parametrize("args", [(), ("--no-auto-start",)], ids=["owned", "external"])
def test_a_server_that_takes_over_the_port_gets_no_change(tmp_path: Path, args: tuple) -> None:
    mine, other = _pair(tmp_path, "settings")
    other.root = other.folder / "other-root"
    other.root.mkdir()
    other.write_settings()
    if args:
        mine.start_json()
    session = Session(mine, *args)
    try:
        change = _change(session, "intruder")
        assert mine.cli("stop").returncode == 0
        other.start_json()
        pid = other.server_pid()

        for attempt in range(2):
            failed, text = _call(session, "pipeline_create_project", change)
            assert failed, f"attempt {attempt}: {text}"
            assert "outcome unknown" not in text.lower(), text
            _assert_names_both(text, (mine.settings, mine.root), (other.settings, other.root))
        assert not (other.root / "intruder").exists() and not (mine.root / "intruder").exists()
        assert _creations(other) == 0
        assert other.server_pid() == pid, "the other server was stopped"
    finally:
        session.close()


# --- 5. the project root changed during the session -----------------------------------------


class Moved:
    """A session that used root A, after the settings moved to B and the server restarted."""

    def __init__(self, tmp_path: Path, restart: str) -> None:
        self.rig = Rig(tmp_path)
        self.a = self.rig.root
        self.b = self.rig.folder / "projects-b"
        self.b.mkdir()
        self.session = Session(self.rig)
        try:
            self.change = _change(self.session, "moved")
            failed, text = _call(self.session, "pipeline_list_projects")
            assert not failed, text
            assert self.rig.cli("stop").returncode == 0
            self.rig.write_settings(root=str(self.b))
            if restart == "stop-start":
                self.rig.start_json()
        except BaseException:
            self.session.close()
            raise

    def read_says_b(self) -> None:
        failed, text = _call(self.session, "pipeline_list_projects")
        assert not failed, text
        assert same_path_text(self.b, text), f"the result does not name the new root: {text}"

    def change_runs_in_b(self) -> None:
        failed, text = _call(self.session, "pipeline_create_project", self.change)
        assert not failed, text
        assert "outcome unknown" not in text.lower(), text
        assert (self.b / "moved").is_dir() and not (self.a / "moved").exists()
        assert _creations(self.rig) == 1


# "stop-start": the user restarts the server. "stop-only": the adapter restarts its own.
_RESTARTS = pytest.mark.parametrize("restart", ["stop-start", "stop-only"])


@_RESTARTS
def test_after_the_root_changed_a_read_says_so_and_a_change_then_runs(
    tmp_path: Path, restart: str,
) -> None:
    moved = Moved(tmp_path, restart)
    try:
        moved.read_says_b()
        moved.change_runs_in_b()
    finally:
        moved.session.close()


@_RESTARTS
def test_after_the_root_changed_the_first_change_is_not_sent(
    tmp_path: Path, restart: str,
) -> None:
    moved = Moved(tmp_path, restart)
    try:
        failed, text = _call(moved.session, "pipeline_create_project", moved.change)
        assert not (moved.a / "moved").exists() and not (moved.b / "moved").exists(), (
            f"the first change after the root moved was sent: {text}"
        )
        assert failed, text
        low = text.lower()
        assert "nothing was sent" in low, text
        assert "again" in low, f"not told to call again: {text}"
        assert same_path_text(moved.a, text) and same_path_text(moved.b, text), text
        assert "outcome unknown" not in low, text
        assert _creations(moved.rig) == 0
        moved.change_runs_in_b()
    finally:
        moved.session.close()


# --- 6. the settings-changed warning --------------------------------------------------------


def _warned(text: str) -> bool:
    return "older loaded settings" in text.lower() or (
        "settings" in text.lower() and "changed" in text.lower()
    )


def test_the_settings_changed_warning_is_in_one_result_per_server(tmp_path: Path) -> None:
    rig = Rig(tmp_path)
    rig.start_json()
    session = Session(rig)

    def health() -> str:
        failed, text = _call(session, "pipeline_health")
        assert not failed, text
        return text

    try:
        assert not _warned(health())
        for generation, idle in enumerate((1234, 2345)):
            if generation:
                assert rig.cli("stop").returncode == 0
                rig.start_json()
                assert not _warned(health()), "a freshly started server was warned about"
            rig.write_settings(idle=idle)
            seen = [_warned(health()) for _ in range(3)]
            assert seen == [True, False, False], (generation, seen)
    finally:
        session.close()


# --- 7. the printed commands ----------------------------------------------------------------

# Beside python.exe in a virtual environment, in Scripts\ otherwise (as on the CI runner).
_SCRIPTS = Path(sysconfig.get_path("scripts"))


def _paste(rig: Rig, shell: str, line: str) -> subprocess.CompletedProcess:
    """Run a printed line as if pasted at a prompt, with ``shotwright`` on PATH."""
    env = rig.env(PATH=str(_SCRIPTS) + os.pathsep + os.environ["PATH"])
    if shell == "cmd":
        argv, typed = ["cmd.exe", "/d", "/q"], line + "\r\n"
    else:
        encoded = base64.b64encode((line + "; exit $LASTEXITCODE").encode("utf-16-le"))
        argv = ["powershell.exe", "-NoProfile", "-NonInteractive", "-EncodedCommand",
                encoded.decode()]
        typed = ""
    done = subprocess.run(
        # From this checkout: the launched server's environment has no PYTHONPATH, so from any
        # other folder it would import whichever Shotwright is installed.
        argv, input=typed, cwd=REPO_ROOT, env=env, capture_output=True, text=True,
        errors="replace", timeout=_RUN_LIMIT,
    )
    rig.assert_no_token(done.stdout + done.stderr, f"{shell} output")
    return done


def _commands(text: str) -> tuple[str, str]:
    lines = [line.strip() for line in text.splitlines() if line.strip().startswith("shotwright ")]
    stops = [line for line in lines if re.search(r" stop( |$)", line)]
    starts = [line for line in lines if line.endswith(" start")]
    assert len(stops) == 1 and len(starts) == 1, f"no single stop and start command: {text}"
    return stops[0], starts[0]


def _assert_the_entry_point_runs_this_checkout(rig: Rig) -> None:
    done = subprocess.run(
        [str(_SCRIPTS / "shotwright.exe"), "--help"], cwd=rig.folder,
        env=rig.env(PYTHONVERBOSE="1"), capture_output=True, text=True, errors="replace",
        timeout=_RUN_LIMIT,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    cli = str(REPO_ROOT / "orchestrator" / "api")
    assert cli.lower() in done.stderr.replace("\\\\", "\\").lower(), "shotwright.exe runs other code"


def _served_settings(rig: Rig) -> str:
    done = rig.cli("start", "--json")
    assert done.returncode == 0, done.stderr
    return done.stdout


@pytest.mark.parametrize("shell", ["powershell", "cmd"])
def test_the_commands_in_a_mismatch_message_act_on_that_server(
    tmp_path: Path, shell: str,
) -> None:
    server, client = _pair(tmp_path / "with space", "settings")
    _assert_the_entry_point_runs_this_checkout(client)
    server.start_json()
    done = subprocess.run(
        [_PYTHON, "-m", "orchestrator.api.mcp", "--settings", str(client.settings)],
        input="", cwd=REPO_ROOT, env=client.env(), capture_output=True, text=True,
        encoding="utf-8", timeout=_RUN_LIMIT,
    )
    assert done.returncode != 0, done.stdout
    stop, start = _commands(done.stderr)
    assert f"--port {server.port}" in stop, stop

    stopped = _paste(client, shell, stop)
    assert not listener_pids(server.port), (stop, stopped.stdout, stopped.stderr)
    assert same_path_text(server.settings, stopped.stdout), stopped.stdout
    started = _paste(client, shell, start)
    assert _health(client.port), (start, started.stdout, started.stderr)
    facts = _served_settings(client)
    assert same_path_text(client.settings, facts) and '"already_running"' in facts, facts


@pytest.mark.parametrize("shell", ["powershell", "cmd"])
def test_the_commands_in_a_settings_warning_reach_the_old_port(
    tmp_path: Path, shell: str,
) -> None:
    rig = Rig(tmp_path / "with space")
    elsewhere = Rig(tmp_path / "elsewhere")  # only for its free port
    _assert_the_entry_point_runs_this_checkout(rig)
    rig.start_json()
    old_port = rig.port
    session = Session(rig)
    try:
        assert not _call(session, "pipeline_health")[0]
        rig.port = elsewhere.port
        rig.write_settings()
        rig.port = old_port
        failed, text = _call(session, "pipeline_health")
        assert not failed, text
    finally:
        session.close()
    stop, start = _commands(text)
    assert f"--port {old_port}" in stop, stop

    stopped = _paste(rig, shell, stop)
    assert not listener_pids(old_port), (stop, stopped.stdout, stopped.stderr)
    started = _paste(rig, shell, start)
    assert _health(elsewhere.port), (start, started.stdout, started.stderr)
