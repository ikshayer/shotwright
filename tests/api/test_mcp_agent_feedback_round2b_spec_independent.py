"""Independent spec tests for fix pass 2 of the second fresh-agent MCP test.

Written from ``mcp-test2-fixes-r2.md`` only (items 1-4, 6-10, 12). Nothing here starts a real
server, Blender, GPU worker or setup: servers are local fakes on a free loopback port, the
renderer is a fake process, the Vulkan probe returns synthetic dictionaries.
"""

from __future__ import annotations

import hashlib
import http.server
import json
import logging
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import psutil
import pytest
from click.testing import CliRunner
from fastapi import FastAPI
from fastapi.testclient import TestClient

from orchestrator.adapters.blender.scene import RenderRequest, build_scene_plan
from orchestrator.api import cli as cli_module
from orchestrator.api import mcp
from orchestrator.api.app import create_app
from orchestrator.domain.entities import CameraProfile, Episode, Job, Location, Project, Shot
from orchestrator.jobs.journal import append_job
from orchestrator.platform import doctor as doctor_module
from orchestrator.platform import setup as platform_setup
from orchestrator.platform.containment import ProjectRoot
from orchestrator.platform.errors import JobError, JobErrorKind
from orchestrator.platform.loopback_token import TOKEN_ENV
from orchestrator.platform.settings import Settings
from orchestrator.platform.setup import STAGE_REGISTRY
from orchestrator.service.compose import compose_render_request
from orchestrator.service.dependencies import create_project
from orchestrator.store.json_store import ProjectStore
from tests.adapters.blender.test_motion_plan_contract import _camera_keyframes, _request
from tests.adapters.blender.test_progress_and_scene_separation_contract import (
    _SlowRenderPopen,
    _SlowRenderProcess,
)
from tests.adapters.blender.test_supervision_contract import request as render_request
from tests.adapters.blender.test_supervision_contract import setup as render_setup
from tests.location_support import create_built_location

from .conftest import TOKEN, TOKEN_HEADER

_AUTH = {TOKEN_HEADER: TOKEN}


def _all_ready(_settings: Settings) -> dict[str, Any]:
    return {
        "stages": [
            {"stage": spec.stage_id, "status": "ready", "reason": "test"}
            for spec in STAGE_REGISTRY
        ]
    }


@pytest.fixture
def app(settings: Settings) -> FastAPI:
    return create_app(settings=settings, token=TOKEN, setup_status_provider=_all_ready)


def _new_store(settings: Settings, project_id: str = "p1") -> ProjectStore:
    root = ProjectRoot(settings.project_root)
    root.make_dir(project_id)
    store = ProjectStore(ProjectRoot(root.resolve(project_id)))
    create_project(
        store, Project(project_id=project_id, title="Round2b", output_profile="dvr-2005"),
    )
    return store


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


# --- 7. Shot.camera_motion is effective -------------------------------------------------


def _plan_json(plan: dict[str, Any]) -> str:
    return json.dumps(plan, sort_keys=True, default=str)


def test_non_cctv_locked_has_no_handheld_drift_and_handheld_keeps_it() -> None:
    base = _request(camera_mode="non_cctv")
    locked = build_scene_plan(base.model_copy(update={"camera_motion": "locked"}))
    handheld = build_scene_plan(base.model_copy(update={"camera_motion": "handheld"}))
    assert _camera_keyframes(locked) == []
    assert len(_camera_keyframes(handheld)) >= 2


def test_non_cctv_with_motion_unset_keeps_the_previous_handheld_plan() -> None:
    base = _request(camera_mode="non_cctv")
    unset = build_scene_plan(base)
    handheld = build_scene_plan(base.model_copy(update={"camera_motion": "handheld"}))
    assert _camera_keyframes(unset)
    assert _camera_keyframes(unset) == _camera_keyframes(handheld)


def test_a_request_without_the_field_gives_the_same_plan_as_motion_none() -> None:
    for mode in ("cctv", "non_cctv"):
        base = _request(camera_mode=mode)
        payload = base.model_dump(mode="python")
        payload.pop("camera_motion", None)
        absent = RenderRequest.model_validate(payload)
        explicit_none = base.model_copy(update={"camera_motion": None})
        assert _plan_json(build_scene_plan(absent)) == _plan_json(build_scene_plan(explicit_none))
        assert "camera_motion" not in build_scene_plan(absent), "unset must not change the plan"


def test_changing_camera_motion_changes_the_render_plan() -> None:
    base = _request(camera_mode="non_cctv")
    locked = _plan_json(build_scene_plan(base.model_copy(update={"camera_motion": "locked"})))
    handheld = _plan_json(build_scene_plan(base.model_copy(update={"camera_motion": "handheld"})))
    unset = _plan_json(build_scene_plan(base))
    assert locked != handheld
    assert locked != unset
    assert hashlib.sha256(locked.encode()).digest() != hashlib.sha256(handheld.encode()).digest()


def test_cctv_with_handheld_is_rejected_with_a_clear_error() -> None:
    request = _request(camera_mode="cctv").model_copy(update={"camera_motion": "handheld"})
    with pytest.raises((ValueError, JobError)) as caught:
        build_scene_plan(request)
    message = str(caught.value).lower()
    assert "handheld" in message and "cctv" in message


def test_cctv_with_locked_is_accepted_and_static() -> None:
    request = _request(camera_mode="cctv").model_copy(update={"camera_motion": "locked"})
    assert _camera_keyframes(build_scene_plan(request)) == []


def _motion_store(tmp_path: Path, profile: str, motion: str | None) -> tuple[ProjectStore, Shot]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    store = ProjectStore(ProjectRoot(tmp_path))
    create_project(store, Project(project_id="mo", title="Motion", output_profile=profile))
    cam = store.load(CameraProfile, profile)
    placed = cam.model_copy(update={"camera_position": (0.0, -4.0, 1.5)})
    store.revise(placed.model_copy(update=placed.next_version()), expected_version=cam.version)
    store.save(
        Episode(episode_id="ep", project_id="mo", number=1, duration_target_sec=10),
        expected_version=0,
    )
    create_built_location(store)
    shot = Shot(shot_id="sh", episode_id="ep", location_id="loc-test", duration_sec=2.0,
                camera_profile=profile, camera_motion=motion)
    store.create(shot)
    return store, shot


def _compose(store: ProjectStore, shot: Shot) -> RenderRequest:
    return compose_render_request(
        store, shot_id=shot.shot_id, episode_id=shot.episode_id, run_id="r1", mode="master")


def test_a_cctv_shot_asking_for_handheld_fails_to_compose_with_a_clear_message(
    tmp_path: Path,
) -> None:
    store, shot = _motion_store(tmp_path, "dvr-2005", "handheld")
    with pytest.raises((ValueError, JobError)) as caught:
        _compose(store, shot)
    message = str(caught.value).lower()
    assert "handheld" in message and "cctv" in message


def test_a_shots_camera_motion_reaches_the_plan_through_compose(tmp_path: Path) -> None:
    plans: dict[str | None, str] = {}
    keyframes: dict[str | None, int] = {}
    for motion in ("locked", "handheld", None):
        store, shot = _motion_store(tmp_path / f"m-{motion}", "consumer-2002", motion)
        plan = build_scene_plan(_compose(store, shot))
        plans[motion] = _plan_json(plan)
        keyframes[motion] = len(_camera_keyframes(plan))
    assert keyframes["locked"] == 0
    assert keyframes["handheld"] > 0
    assert keyframes[None] == keyframes["handheld"]
    assert plans["locked"] != plans["handheld"]


# --- 4. waits never starve control requests ---------------------------------------------


def test_many_concurrent_waits_fail_fast_beyond_the_limit_and_never_block_control_requests(
    client: TestClient, settings: Settings,
) -> None:
    store = _new_store(settings)
    append_job(store._root, Job(job_id="slow", type="location_build", state="running"))
    waiters = 48
    wait_seconds = 6
    outcomes: list[tuple[float, int, Any]] = []
    lock = threading.Lock()

    def waiter() -> None:
        started = time.monotonic()
        response = client.get(
            "/projects/p1/jobs/slow/wait", params={"timeout_sec": wait_seconds}, headers=_AUTH)
        try:
            timed_out = response.json().get("timed_out")
        except ValueError:
            timed_out = None
        with lock:
            outcomes.append((time.monotonic() - started, response.status_code, timed_out))

    threads = [threading.Thread(target=waiter, daemon=True) for _ in range(waiters)]
    for thread in threads:
        thread.start()
    time.sleep(1.0)

    control: dict[str, tuple[float, int]] = {}
    started = time.monotonic()
    listing = client.get("/projects/p1/jobs", headers=_AUTH)
    control["report_jobs"] = (time.monotonic() - started, listing.status_code)
    started = time.monotonic()
    cancel = client.post("/projects/p1/jobs/slow/cancel", json={}, headers=_AUTH)
    control["cancel_job"] = (time.monotonic() - started, cancel.status_code)
    for thread in threads:
        thread.join(timeout=60)

    for name, (elapsed, status) in control.items():
        assert elapsed < 3.0, f"{name} was blocked behind waits for {elapsed:.1f}s"
        assert status < 500, (name, status)
    assert len(outcomes) == waiters
    assert all(status != 500 for _e, status, _t in outcomes)
    fast = [item for item in outcomes if item[0] < wait_seconds - 2.0]
    assert fast, "waits beyond the limit must fail fast or return timed_out immediately"
    for _elapsed, status, timed_out in fast:
        assert status in {200, 429, 503}
        if status == 200:
            assert timed_out is True


# --- 3. /health identity and `shotwright stop` ------------------------------------------


def test_health_carries_the_identity_that_shotwright_stop_checks(client: TestClient) -> None:
    body = client.get("/health", headers=_AUTH).json()
    assert body.get("service") == "shotwright"
    assert body.get("status") == "ok"


class _FakeServer:
    def __init__(self, health: dict[str, Any], close_after: float = 0.0) -> None:
        self.health = health
        self.closing = threading.Event()
        self.shutdown_tokens: list[str | None] = []
        self.port = _free_port()
        owner = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def _send(self, payload: dict[str, Any]) -> None:
                data = json.dumps(payload).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self) -> None:  # noqa: N802
                self._send(owner.health)

            def do_POST(self) -> None:  # noqa: N802
                if self.path == "/shutdown":
                    owner.shutdown_tokens.append(self.headers.get("X-Loopback-Token"))
                    self._send({"shutting_down": True, "unfinished_jobs": [],
                                "unconfirmed_job_ids": []})
                    # Like the real server: the reply goes out before the port closes.
                    threading.Timer(close_after, owner.close).start()
                else:
                    self.send_response(404)
                    self.end_headers()

            def log_message(self, *_args: Any) -> None:
                return

        self._httpd = http.server.ThreadingHTTPServer(("127.0.0.1", self.port), Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    def __enter__(self) -> _FakeServer:
        self._thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def close(self) -> None:
        self.closing.set()  # Before the port closes, so whoever sees it closed sees this too.
        self._httpd.shutdown()
        self._httpd.server_close()


def _run_stop(port: int, monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setenv(TOKEN_ENV, TOKEN)
    settings = Settings(server={"host": "127.0.0.1", "port": port})
    return CliRunner().invoke(cli_module.app, ["stop"], obj={"settings": settings})


def test_stop_sends_the_authenticated_shutdown_to_a_genuine_server(
    client: TestClient, monkeypatch: pytest.MonkeyPatch,
) -> None:
    genuine_health = client.get("/health", headers=_AUTH).json()
    with _FakeServer(genuine_health) as server:
        result = _run_stop(server.port, monkeypatch)
        assert result.exit_code == 0, result.output
        assert server.shutdown_tokens == [TOKEN]
        assert "Stopped" in result.output


def test_stop_returns_only_after_the_server_has_closed(
    client: TestClient, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Until the port closes, the old server would still carry out a change."""
    with _FakeServer(client.get("/health", headers=_AUTH).json(), close_after=1.0) as server:
        result = _run_stop(server.port, monkeypatch)
        assert result.exit_code == 0, result.output
        assert server.closing.is_set(), "stop returned while the server still answered"
        assert "Stopped" in result.output


def test_stop_does_not_claim_success_for_a_server_that_never_closes(
    client: TestClient, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cli_module, "_STOP_CLOSE_LIMIT_SECONDS", 0.3)
    with _FakeServer(client.get("/health", headers=_AUTH).json(), close_after=8.0) as server:
        result = _run_stop(server.port, monkeypatch)
        assert "still closing" in result.output and "Stopped" not in result.output, result.output


@pytest.mark.parametrize("health", [{"status": "ok"}, {"service": "other", "status": "ok"}, {}])
def test_stop_refuses_a_server_that_does_not_identify_as_shotwright(
    health: dict[str, Any], monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _FakeServer(health) as server:
        result = _run_stop(server.port, monkeypatch)
        assert result.exit_code != 0
        assert server.shutdown_tokens == [], "never send a shutdown to a foreign service"


# --- 9. default job reports expose no absolute paths ------------------------------------


def test_default_job_reports_hide_absolute_paths_and_traceback_flag_keeps_them(
    client: TestClient, settings: Settings,
) -> None:
    store = _new_store(settings)
    project_dir = str(Path(store._root.path))
    inside = f"{project_dir}{os.sep}generations{os.sep}run1{os.sep}out.png"
    outside = "C:\\srv-secret-dir\\tools\\blender.exe" if os.name == "nt" else "/srv-secret-dir/tools/blender"
    message = f"could not write {inside} using {outside}"
    append_job(store._root, Job(
        job_id="bad", type="blender_render", state="failed", error_kind="worker_unreachable",
        error_message=message, error_cause={"type": "OSError", "message": message},
    ))

    def hidden(text: str) -> None:
        assert "srv-secret-dir" not in text
        assert str(settings.project_root) not in text
        assert json.dumps(str(settings.project_root))[1:-1] not in text
        assert "out.png" in text
        assert "blender" in text

    hidden(client.get("/projects/p1/jobs", headers=_AUTH).text)
    hidden(client.get("/projects/p1/jobs/bad/wait", headers=_AUTH).text)

    for url in ("/projects/p1/jobs", "/projects/p1/jobs/bad/wait"):
        full = client.get(url, params={"include_traceback": "true"}, headers=_AUTH)
        assert "srv-secret-dir" in full.text
        assert "out.png" in full.text


# --- 10. /shutdown still stops the server when the runner raises -------------------------


class _RaisingRunner:
    def __init__(self) -> None:
        self.shutdown_calls = 0

    def shutdown(self) -> list[str]:
        self.shutdown_calls += 1
        if self.shutdown_calls == 1:
            raise RuntimeError("runner exploded")
        return []

    def unfinished_job_snapshots(self) -> list[dict[str, Any]]:
        return []


def test_shutdown_stops_the_server_and_reports_the_error_when_the_runner_raises(
    settings: Settings,
) -> None:
    runner = _RaisingRunner()
    app = create_app(settings=settings, token=TOKEN, job_runner=runner,  # type: ignore[arg-type]
                     setup_status_provider=_all_ready)
    signalled: list[bool] = []
    app.state.shutdown_signal = lambda: signalled.append(True)
    with TestClient(app, base_url="http://127.0.0.1:8765", raise_server_exceptions=False) as client:
        response = client.post("/shutdown", headers=_AUTH)
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["shutting_down"] is True
        assert "runner exploded" in json.dumps(body)
    assert signalled == [True], "the server must still be told to stop"


# --- 6. a partial location={...} revision keeps the head's other fields -----------------

_SCRIPT = "import bpy\nbpy.ops.mesh.primitive_cube_add(size=2)\n# keep me\n"


def test_a_partial_location_revision_never_resets_omitted_fields(
    client: TestClient, settings: Settings,
) -> None:
    store = _new_store(settings)
    created = client.post(
        "/projects/p1/locations/hall", headers=_AUTH,
        json={"location": {"location_id": "hall", "build_script": _SCRIPT,
                           "camera_rigs": ["rig-a"]}})
    assert created.status_code == 200, created.text

    response = client.post("/projects/p1/locations/hall/revise", headers=_AUTH, json={
        "expected_version": 1,
        "location": {"location_id": "hall", "camera_rigs": ["rig-b"]},
    })

    if response.status_code == 200:
        revised = store.load(Location, "hall")
        assert revised.camera_rigs == ["rig-b"]
        assert revised.build_script == _SCRIPT, "an omitted field must keep the head's value"
        assert (revised.version, revised.supersedes) == (2, 1)
    else:
        # The alternative the spec allows: reject a partial body clearly, never reset.
        assert response.status_code == 422, response.text
        assert "changes" in response.text
        assert store.load(Location, "hall").build_script == _SCRIPT


# --- 2. the watchdog sees only completed frames -----------------------------------------


class _PausedRenderProcess(_SlowRenderProcess):
    """Writes nothing for the first polls, then one frame per poll; records ground truth."""

    idle_polls = 25

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.idle = 0
        self.written = 0
        self.pairs: list[tuple[float, int]] = []

    def poll(self) -> int | None:
        self.pairs.append((self.progress_probe(), self.written))
        if self.returncode is None and self.idle < self.idle_polls:
            self.idle += 1
            return None
        result = super().poll()
        self.written = min(self.poll_count, self.frame_count)
        return result


class _PausedRenderPopen(_SlowRenderPopen):
    def __call__(self, argv: list[str], **kwargs: Any) -> _PausedRenderProcess:
        plan = json.loads(Path(argv[-1]).read_text(encoding="utf-8"))
        self.plan = plan
        assert self.root is not None
        self.child = _PausedRenderProcess(
            root=self.root, plan=plan, progress_probe=self.progress_probe)
        self.calls.append((argv, kwargs))
        return self.child


def test_master_progress_reflects_only_completed_frames(tmp_path: Path) -> None:
    fake = _PausedRenderPopen()
    root, _settings, adapter, queue, job = render_setup(tmp_path, floor=0.0, popen=fake)
    fake.root = root
    fake.progress_probe = lambda: job.progress

    result = adapter.render(render_request(duration_sec=1.01), job, queue=queue)

    assert result.generation_run.status == "completed"
    assert fake.plan is not None
    # 1.01 s at the default 24 fps profile rate: frames 1..25.
    frame_count = fake.plan["frame_count"]
    assert fake.plan["frame_end"] == frame_count == 25
    assert isinstance(fake.child, _PausedRenderProcess)
    pairs = fake.child.pairs
    idle_phase = pairs[: _PausedRenderProcess.idle_polls]
    assert all(progress == 0.0 for progress, _written in idle_phase), (
        f"progress moved with no frame completed (elapsed-time ramp): {idle_phase!r}"
    )
    for progress, written in pairs:
        assert progress <= written / frame_count + 1e-9, (progress, written)
    assert any(progress > 0.0 for progress, _written in pairs), (
        f"progress never advanced although frames were written: {pairs!r}"
    )


# --- 1. Shotwright's own Job Object allows breakaway ------------------------------------


@pytest.mark.skipif(os.name != "nt", reason="Windows Job Objects are platform-specific")
def test_a_child_launched_with_breakaway_outlives_the_kill_on_close_parent(
    tmp_path: Path,
) -> None:
    probe = subprocess.run(
        [sys.executable, "-c",
         "import subprocess,sys;"
         "p=subprocess.Popen([sys.executable,'-c','pass'],"
         "creationflags=subprocess.CREATE_BREAKAWAY_FROM_JOB);p.wait()"],
        capture_output=True, check=False)
    if probe.returncode != 0:
        pytest.skip("the test host's own Job Object forbids breakaway")

    repo = Path(__file__).resolve().parents[2]
    script = tmp_path / "parent.py"
    script.write_text(
        "import subprocess, sys, time\n"
        "import orchestrator\n"
        "from orchestrator.jobs.process_lifetime import process_in_kill_on_close_job\n"
        "if not process_in_kill_on_close_job():\n"
        "    raise SystemExit('no job object')\n"
        "free = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'],\n"
        "    creationflags=subprocess.CREATE_BREAKAWAY_FROM_JOB)\n"
        "held = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'])\n"
        "print(free.pid, held.pid, flush=True)\n"
        "time.sleep(120)\n",
        encoding="utf-8",
    )
    parent = subprocess.Popen(
        [sys.executable, str(script)], cwd=repo, stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    pids: list[int] = []
    try:
        assert parent.stdout is not None
        line = parent.stdout.readline()
        assert line, f"parent failed: {parent.stderr.read() if parent.stderr else ''}"
        free_pid, held_pid = (int(part) for part in line.split())
        pids = [free_pid, held_pid]
        parent.kill()
        parent.wait(timeout=5)
        deadline = time.monotonic() + 5
        while psutil.pid_exists(held_pid) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert not psutil.pid_exists(held_pid), "an ordinary child must still die with its parent"
        assert psutil.pid_exists(free_pid), "a breakaway child must survive the kill-on-close job"
    finally:
        if parent.poll() is None:
            parent.kill()
            parent.wait(timeout=5)
        for pid in pids:
            if psutil.pid_exists(pid):
                try:
                    psutil.Process(pid).kill()
                except psutil.NoSuchProcess:
                    pass
        for stream in (parent.stdout, parent.stderr):
            if stream is not None:
                stream.close()


@pytest.mark.skipif(os.name != "nt", reason="breakaway is a Windows Job Object feature")
def test_the_adapter_warns_when_the_host_refuses_breakaway(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture, capsys: pytest.CaptureFixture[str],
) -> None:
    class _Child:
        stdout = None
        stderr = None

        def poll(self) -> int | None:
            return None

        def wait(self, timeout: float | None = None) -> int:
            return 0

        def kill(self) -> None:
            return None

    flags_seen: list[int] = []

    def fake_popen(*_args: Any, **kwargs: Any) -> _Child:
        flags = int(kwargs.get("creationflags", 0))
        flags_seen.append(flags)
        if flags & 0x01000000:
            raise PermissionError(5, "breakaway denied by the host job")
        return _Child()

    states = iter([mcp._ProbeState("absent")])

    def fake_probe(
        _url: str, _token: str, *, timeout: float = 2.0, **_identity: Any,
    ) -> mcp._ProbeState:
        return next(states, mcp._ProbeState("ready", instance_id="fixed-nonce"))

    monkeypatch.setattr(mcp, "_probe_server_state", fake_probe)
    monkeypatch.setattr(mcp.secrets, "token_hex", lambda _n: "fixed-nonce")
    monkeypatch.setattr(mcp.subprocess, "Popen", fake_popen)

    with caplog.at_level(logging.WARNING):
        process = mcp._ensure_server_running(
            "http://127.0.0.1:1", TOKEN, settings_path=None, log_dir=tmp_path)

    assert process is not None
    assert len(flags_seen) == 2
    assert flags_seen[0] & 0x01000000, "first attempt must ask for breakaway"
    assert not flags_seen[1] & 0x01000000, "the fallback must not"
    captured = capsys.readouterr()
    text = (caplog.text + captured.err + captured.out).lower()
    assert "breakaway" in text or "outlive" in text, "the refusal must be visible, not silent"


# --- 8, 12. Vulkan probe honesty and hex adapter ids -----------------------------------


def _vulkan_settings(tmp_path: Path) -> Settings:
    settings = Settings()
    settings.binaries.blender_exe = tmp_path / "blender.exe"
    settings.binaries.blender_vulkan_device = "10de/2c05/1"
    return settings


@pytest.mark.parametrize("status", ["blocked", "skipped"])
def test_a_failed_probe_with_a_configured_selector_is_never_ok(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status: str,
) -> None:
    exe = tmp_path / "blender.exe"
    exe.write_bytes(b"x")
    monkeypatch.setattr(doctor_module, "resolve_executable", lambda _value: exe)
    monkeypatch.setattr(doctor_module, "probe_blender_vulkan_adapters", lambda _p: {
        "status": status, "adapters": [], "selected_device_id": None,
        "selected_name": None, "selected_tier": None, "message": "probe timed out"})

    check = doctor_module.check_blender_render_device(_vulkan_settings(tmp_path))

    assert check["status"] != "ok"
    assert check["status"] == "warning"
    assert "unverified" in check["message"].lower()


def test_setup_validation_does_not_accept_a_blocked_probe_as_verified(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    exe = tmp_path / "blender.exe"
    exe.write_bytes(b"x")
    monkeypatch.setattr(doctor_module, "check_blender_binary", lambda path, run_probe=True: {
        "status": "ok", "path": str(exe), "message": "Blender 5.2"})
    monkeypatch.setattr(doctor_module, "resolve_executable", lambda _value: exe)
    monkeypatch.setattr(doctor_module, "probe_blender_vulkan_adapters", lambda _p: {
        "status": "blocked", "adapters": [], "selected_device_id": None,
        "selected_name": None, "selected_tier": None, "message": "probe timed out"})
    context = platform_setup.SetupContext(settings=_vulkan_settings(tmp_path), run_probes=True)

    result = platform_setup._validate_blender(
        context, {"blender_exe": str(exe), "blender_vulkan_device": "10de/2c05/1"})

    assert result.ok is False or "unverified" in result.message.lower()


@pytest.mark.parametrize("device_id", ["10de/2c05/1a", "1002/150e/F", "10de/2c05/abcdef", "8086/a7a0/c"])
def test_hex_adapter_ids_parse(device_id: str) -> None:
    text = f"Available Vulkan devices:\n  0  {device_id}  Some GPU Name\n"
    adapters = doctor_module.parse_blender_vulkan_adapters(text)
    assert len(adapters) == 1
    assert adapters[0]["device_id"] == device_id
    assert adapters[0]["name"] == "Some GPU Name"
