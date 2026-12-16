"""Spec-derived API tests for agy as a review backend (written from the brief, not the code).

The agy process is a fake seam injected into the adapter; media is synthetic ffmpeg output;
no Qwen runtime is ever started (Qwen submissions are intercepted before they reach a queue).
"""
from __future__ import annotations

import contextlib
import hashlib
import importlib
import json
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

import orchestrator.adapters.agy.job as agy_job_module
from orchestrator.adapters.agy.runner import CommandOutcome
from orchestrator.api import manifest as manifest_module  # noqa: F401  (import check)
from orchestrator.api import mcp
from orchestrator.api.app import create_app
from orchestrator.api.routes import AudioReviewRequest
from orchestrator.domain.entities import (
    Asset, Episode, Project, Shot, ShotOutput, ShotOutputKind,
)
from orchestrator.jobs.gpu_slot import GpuExecutionSlot
from orchestrator.jobs.lease import MemoryReading
from orchestrator.platform.containment import ProjectRoot
from orchestrator.platform.settings import Settings
from orchestrator.platform.setup import STAGE_REGISTRY, get_setup_status
from orchestrator.service.audio_review import (
    persist_minimal_audio_review, resolve_audio_review_snapshot, with_brief_actor,
)
from orchestrator.service.runner import JobRunner
from orchestrator.store.json_store import ProjectStore

from .conftest import LOOPBACK_BASE, TOKEN, TOKEN_HEADER

app_module = importlib.import_module("orchestrator.api.app")

FFMPEG = shutil.which("ffmpeg")
pytestmark = pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")

PID, EP = "p1", "ep1"
AUTH = {TOKEN_HEADER: TOKEN}
REVIEWS_URL = f"/projects/{PID}/audio-reviews"
JOBS_URL = f"/projects/{PID}/jobs"
BRIEF = "A quiet lift; a faint hum is intended."
TERMINAL = {"completed", "failed", "cancelled"}
QUOTA_STDERR = (
    'AGY_ERROR: {"short_error":"RESOURCE_EXHAUSTED ... Resets in 39m58s.",'
    '"status":"RESOURCE_EXHAUSTED","error_code":429,"retryable":true}\n'
)
_REAL_SUBMIT = JobRunner.submit


def _ffmpeg(out: Path, *args: str) -> bytes:
    subprocess.run([FFMPEG, "-v", "error", "-y", *args, str(out)], check=True,
                   capture_output=True, timeout=300)
    return out.read_bytes()


@pytest.fixture(scope="module")
def media(tmp_path_factory: pytest.TempPathFactory) -> dict[str, bytes]:
    d = tmp_path_factory.mktemp("agy-api-media")
    return {
        "wav": _ffmpeg(d / "a.wav", "-f", "lavfi", "-i",
                       "sine=frequency=440:sample_rate=8000:duration=30", "-c:a", "pcm_s16le"),
        "mp4": _ffmpeg(d / "v.mp4", "-f", "lavfi", "-i", "testsrc=size=160x120:rate=5:duration=6",
                       "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=8000:duration=6",
                       "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                       "-c:a", "aac", "-shortest"),
        # 1900 s of 8-bit mono silence: longer than the 30 minute agy cap
        "long": _ffmpeg(d / "long.wav", "-f", "lavfi", "-i",
                        "anullsrc=r=8000:cl=mono", "-t", "1900", "-c:a", "pcm_u8"),
    }


class _Nvml:
    def device_memory(self) -> MemoryReading:
        return MemoryReading(used_mb=1200, total_mb=11940, free_mb=10740)

    def process_usage(self) -> list[Any]:
        return []


class _Host:
    def free_ram_gb(self) -> float:
        return 20.0

    def free_disk_gb(self, _path: Path) -> float:
        return 100.0


class FakeAgy:
    def __init__(self) -> None:
        self.stdout = ""
        self.stderr = ""
        self.exit_code = 0
        self.calls: list[dict[str, Any]] = []

    def run(self, command: Any, *, cwd: Path, stdin_text: str, timeout_sec: int,
            cancel: Any = None) -> CommandOutcome:
        self.calls.append({"command": list(command), "cwd": Path(cwd),
                           "files": sorted(p.name for p in Path(cwd).iterdir())})
        return CommandOutcome(exit_code=self.exit_code, stdout=self.stdout,
                              stderr=self.stderr, duration_seconds=0.5)


def _audio_json() -> str:
    return json.dumps({
        "sound_events": [{"start_s": 1.0, "end_s": 2.0, "description": "a low hum",
                          "relative_loudness": "quiet"},
                         {"start_s": 20.0, "end_s": 22.0, "description": "panicked human screaming",
                          "relative_loudness": "loud"}],
        "artificial_sounds": [{"time_s": 1.5, "description": "hum", "why": "too steady"}],
        "overall_summary": "A hum.",
    })


def _joint_json() -> str:
    body = json.loads(_audio_json())
    body.update({"picture": [{"start_s": 0.0, "end_s": 1.0, "description": "pattern"}],
                 "on_screen_text": [{"time_s": 0.5, "text": "3"}],
                 "sound_picture_links": ["hum matches lamp"]})
    return json.dumps(body)


class Env:
    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, media: dict[str, bytes],
                 *, statuses: dict[str, str], consent: bool = True,
                 intercept_submit: bool = False) -> None:
        self.statuses = dict(statuses)
        base = tmp_path / "projects"
        base.mkdir(parents=True)
        self.repo = tmp_path / "repo"
        self.repo.mkdir()
        (tmp_path / "slot").mkdir()
        slot_root = ProjectRoot(tmp_path / "slot")
        self.settings = Settings(project_root=base, agy_review={
            "executable": sys.executable, "upload_consent": consent, "timeout_sec": 120})
        self.settings.binaries.comfyui_root = tmp_path / "no-comfyui"
        self.fake = FakeAgy()
        self.submitted: list[Any] = []
        env = self

        monkeypatch.setattr(app_module, "GpuExecutionSlot", lambda _r: GpuExecutionSlot(slot_root))
        monkeypatch.setattr(app_module, "PynvmlProbe", _Nvml)
        monkeypatch.setattr(app_module, "SystemHostResources", _Host)
        original_init = agy_job_module.AgyAudioReviewAdapter.__init__

        def init(self_: Any, root: ProjectRoot, settings: Settings, backend: Any = None,
                 repository_root: ProjectRoot | None = None) -> None:
            original_init(self_, root, settings, backend=env.fake,
                          repository_root=ProjectRoot(env.repo))

        monkeypatch.setattr(agy_job_module.AgyAudioReviewAdapter, "__init__", init)

        def spying_submit(self_: JobRunner, project_id: str, request: Any) -> Any:
            env.submitted.append(request)
            if intercept_submit or request.kind.value != "agy_audio_review":
                # never reach a queue: no GPU runtime, no Qwen, no agy
                return SimpleNamespace(job_id=f"stub-{len(env.submitted)}", state="queued")
            return _REAL_SUBMIT(self_, project_id, request)

        monkeypatch.setattr(JobRunner, "submit", spying_submit)

        base_root = ProjectRoot(base)
        base_root.make_dir(PID)
        self.root = ProjectRoot(base_root.resolve(PID))
        self.store = ProjectStore(self.root)
        self.store.save(Project(project_id=PID, title="t", output_profile="dvr-2005"), expected_version=0)
        self.store.save(Episode(episode_id=EP, project_id=PID, number=1, duration_target_sec=30),
                        expected_version=0)
        self.store.create(Shot(shot_id="s1", episode_id=EP, duration_sec=6, camera_profile="dvr-2005"))
        self._asset("aud1", media["wav"], "assets/audio/aud1.wav")
        self._asset("long1", media["long"], "assets/audio/long1.wav")
        data = media["mp4"]
        self.store._root.write_bytes("renders/out1.mp4", data)
        self.store.append_shot_output(ShotOutput(
            output_id="out1", episode_id=EP, shot_id="s1", record_version=1,
            kind=ShotOutputKind.MASTER, relative_path="renders/out1.mp4",
            content_sha256=hashlib.sha256(data).hexdigest(),
            engine_id="BLENDER_EEVEE", engine_build="fixture"), expected_version=0)

        self.app = create_app(self.settings, TOKEN, setup_status_provider=self._provider)
        self.client = TestClient(self.app, base_url=LOOPBACK_BASE, raise_server_exceptions=False)
        self.client.__enter__()
        self.runner: JobRunner = self.app.state.context.job_runner
        self.status_calls = 0

    def _asset(self, asset_id: str, data: bytes, rel: str) -> None:
        self.store._root.write_bytes(rel, data)
        self.store.save(Asset(asset_id=asset_id, type="audio", generated=True, license="CC0-1.0",
                              file_path=rel, checksum=hashlib.sha256(data).hexdigest()),
                        expected_version=0)

    def _provider(self, _settings: Settings) -> dict[str, Any]:
        self.status_calls += 1
        return {"stages": [
            {"stage": s.stage_id, "status": self.statuses.get(s.stage_id, "skipped"),
             "reason": f"{s.stage_id} is {self.statuses.get(s.stage_id, 'skipped')}",
             "next_step": f"fix {s.stage_id}"}
            for s in STAGE_REGISTRY]}

    def close(self) -> None:
        def close_runner() -> None:
            with contextlib.suppress(Exception):
                self.runner.close()
        t = threading.Thread(target=close_runner, daemon=True)
        t.start()
        t.join(10)
        self.client.__exit__(None, None, None)

    def post(self, body: dict[str, Any]) -> Any:
        return self.client.post(REVIEWS_URL, json=body, headers=AUTH)

    def get(self, url: str, **params: Any) -> Any:
        return self.client.get(url, headers=AUTH, params=params or None)

    def wait(self, job_id: str, timeout: float = 120.0) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        last = None
        while time.monotonic() < deadline:
            jobs = self.get(JOBS_URL).json()
            last = next((j for j in jobs if j["job_id"] == job_id), None)
            if last is not None and last["state"] in TERMINAL:
                return last
            time.sleep(0.1)
        pytest.fail(f"job {job_id} did not finish: {last}")

    def run(self, body: dict[str, Any]) -> tuple[dict[str, Any], str]:
        response = self.post(body)
        assert response.status_code == 202, response.text
        job = self.wait(response.json()["job_id"])
        return job, job["run_id"]


READY_BOTH = {"ffmpeg": "ready", "agy_review": "ready", "qwen_review": "ready"}


@pytest.fixture
def make_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
             media: dict[str, bytes]) -> Iterator[Callable[..., Env]]:
    made: list[Env] = []

    def build(statuses: dict[str, str] | None = None, **kw: Any) -> Env:
        e = Env(tmp_path / f"e{len(made)}", monkeypatch, media,
                statuses=READY_BOTH if statuses is None else statuses, **kw)
        made.append(e)
        return e

    yield build
    for e in reversed(made):
        e.close()


def asset_body(**over: Any) -> dict[str, Any]:
    return {"target": {"kind": "asset", "asset_id": "aud1"}, "brief": BRIEF, **over}


def output_body(**over: Any) -> dict[str, Any]:
    return {"target": {"kind": "output", "episode_id": EP, "output_id": "out1"},
            "brief": BRIEF, **over}


# ---------------------------------------------------------------------------
# 6. backend selection
# ---------------------------------------------------------------------------


def test_auto_picks_agy_when_agy_is_ready(make_env: Callable[..., Env]) -> None:
    env = make_env(intercept_submit=True)
    assert env.post(asset_body()).status_code == 202
    request = env.submitted[-1]
    assert request.kind.value == "agy_audio_review"
    assert request.payload["snapshot"]["backend"] == "agy"
    # the agy job needs no GPU
    assert request.required_vram_gb == 0


def test_auto_picks_qwen_when_only_qwen_is_ready(make_env: Callable[..., Env]) -> None:
    env = make_env({"ffmpeg": "ready", "agy_review": "missing", "qwen_review": "ready"},
                   intercept_submit=True)
    assert env.post(asset_body()).status_code == 202
    request = env.submitted[-1]
    assert request.kind.value == "qwen_audio_review"
    assert request.payload["snapshot"]["backend"] == "qwen"


def test_auto_fails_when_neither_backend_is_ready(make_env: Callable[..., Env]) -> None:
    env = make_env({"ffmpeg": "ready", "agy_review": "missing", "qwen_review": "skipped"},
                   intercept_submit=True)
    response = env.post(asset_body())
    assert response.status_code >= 400 and response.status_code != 422
    assert env.submitted == []
    text = response.text
    assert "agy_review" in text and "qwen_review" in text


@pytest.mark.parametrize("backend,unready", [("agy", "agy_review"), ("qwen", "qwen_review")])
def test_explicit_backend_with_unready_stage_is_refused_even_if_other_is_ready(
        make_env: Callable[..., Env], backend: str, unready: str) -> None:
    statuses = dict(READY_BOTH)
    statuses[unready] = "misconfigured"
    env = make_env(statuses, intercept_submit=True)
    response = env.post(asset_body(backend=backend))
    assert response.status_code >= 400 and response.status_code != 422
    assert env.submitted == []  # no silent switch to the other backend
    assert unready in response.text


def test_explicit_ready_backends_are_honoured(make_env: Callable[..., Env]) -> None:
    env = make_env(intercept_submit=True)
    assert env.post(asset_body(backend="qwen")).status_code == 202
    assert env.submitted[-1].payload["snapshot"]["backend"] == "qwen"
    assert env.post(asset_body(backend="agy")).status_code == 202
    assert env.submitted[-1].payload["snapshot"]["backend"] == "agy"


def test_unknown_backend_value_is_a_validation_error(make_env: Callable[..., Env]) -> None:
    env = make_env(intercept_submit=True)
    assert env.post(asset_body(backend="gemini")).status_code == 422


def test_readiness_is_rechecked_when_the_call_is_made(make_env: Callable[..., Env]) -> None:
    env = make_env(intercept_submit=True)
    assert env.post(asset_body()).status_code == 202
    assert env.submitted[-1].payload["snapshot"]["backend"] == "agy"
    env.statuses["agy_review"] = "missing"  # becomes unready after app start
    assert env.post(asset_body()).status_code == 202
    assert env.submitted[-1].payload["snapshot"]["backend"] == "qwen"
    env.statuses["qwen_review"] = "missing"
    assert env.post(asset_body()).status_code >= 400
    env.statuses["agy_review"] = "ready"  # and back again
    assert env.post(asset_body()).status_code == 202
    assert env.submitted[-1].payload["snapshot"]["backend"] == "agy"


def test_ffmpeg_not_ready_refuses_regardless_of_backend(make_env: Callable[..., Env]) -> None:
    env = make_env({**READY_BOTH, "ffmpeg": "missing"}, intercept_submit=True)
    assert env.post(asset_body()).status_code >= 400
    assert env.submitted == []


def test_record_states_backend_and_reason_for_auto(make_env: Callable[..., Env]) -> None:
    env = make_env()
    env.fake.stdout = _audio_json()
    job, review_id = env.run(asset_body())
    assert job["state"] == "completed"
    record = env.get(f"{REVIEWS_URL}/{review_id}").json()
    assert record["backend"] == "agy"
    # spec ambiguous: the reason's field name is unspecified; `backend_selection_reason` is natural.
    assert isinstance(record["backend_selection_reason"], str)
    assert record["backend_selection_reason"].strip()


def test_record_states_the_qwen_reason_when_auto_falls_back(make_env: Callable[..., Env]) -> None:
    env = make_env({"ffmpeg": "ready", "agy_review": "missing", "qwen_review": "ready"})
    response = env.post(asset_body())
    assert response.status_code == 202
    snapshot = env.submitted[-1].payload["snapshot"]
    assert snapshot["backend"] == "qwen"
    assert isinstance(snapshot["backend_selection_reason"], str)
    assert snapshot["backend_selection_reason"].strip()


# ---------------------------------------------------------------------------
# full agy run through the real queue
# ---------------------------------------------------------------------------


def test_agy_run_audio_mode_end_to_end(make_env: Callable[..., Env]) -> None:
    env = make_env()
    env.fake.stdout = _audio_json()
    job, review_id = env.run(asset_body(mode="audio"))
    assert job["state"] == "completed"
    assert len(env.fake.calls) == 1
    names = env.fake.calls[0]["files"]
    assert [n for n in names if n.endswith(".wav")] == ["audio.wav"]
    assert not [n for n in names if n.endswith(".png")]
    record = env.get(f"{REVIEWS_URL}/{review_id}").json()
    assert record["status"] == "completed"
    # clip times were mapped to target time (start_sec = 0 here, so unchanged)
    assert record["sound_events"][0]["start_s"] == 1.0
    # staging dir is deleted after the run
    assert env.fake.calls[0]["cwd"].parent.name == "qwen_review_inputs"
    assert not env.fake.calls[0]["cwd"].exists()  # the staging dir was deleted after the run


def test_agy_joint_run_stages_frames_and_translates_with_start(
        make_env: Callable[..., Env]) -> None:
    env = make_env()
    env.fake.stdout = _joint_json()
    job, review_id = env.run(output_body(mode="joint", start_sec=1.0, duration_sec=4.0))
    assert job["state"] == "completed"
    names = env.fake.calls[0]["files"]
    assert len([n for n in names if n.endswith(".png")]) == 4
    record = env.get(f"{REVIEWS_URL}/{review_id}").json()
    assert record["sound_events"][0]["start_s"] == 2.0  # 1.0 clip + 1.0 start
    assert record["on_screen_text"][0]["time_s"] == 1.5


def test_agy_quota_failure_is_typed_retryable_and_never_reruns_on_qwen(
        make_env: Callable[..., Env]) -> None:
    env = make_env()
    env.fake.exit_code, env.fake.stderr = 3, QUOTA_STDERR
    job, review_id = env.run(asset_body())
    assert job["state"] == "failed"
    blob = json.dumps(job)
    assert "39m58s" in blob  # reset text carried to the job
    assert "quota" in blob.lower() or "rate" in blob.lower() or "RESOURCE_EXHAUSTED" in blob
    assert len(env.fake.calls) == 1
    assert [r.kind.value for r in env.submitted] == ["agy_audio_review"]  # no qwen submission
    record = env.get(f"{REVIEWS_URL}/{review_id}").json()
    assert record["backend"] == "agy" and record["status"] == "failed"
    errors = record["errors"]
    assert errors and "39m58s" in json.dumps(errors)
    assert any(e.get("code") == "review_backend_quota_exhausted" for e in errors)
    assert any(e.get("retryable") is True for e in errors)


def test_unparsed_agy_output_completes_the_job_with_status_unparsed(
        make_env: Callable[..., Env]) -> None:
    env = make_env()
    env.fake.stdout = "no json here, sorry"
    job, review_id = env.run(asset_body())
    assert job["state"] == "completed"
    record = env.get(f"{REVIEWS_URL}/{review_id}").json()
    assert record["status"] == "unparsed"
    assert "no json here, sorry" in json.dumps(record)


# ---------------------------------------------------------------------------
# 9. trust labels on the readback
# ---------------------------------------------------------------------------


def test_agy_record_readback_has_trust_labels_and_policy(make_env: Callable[..., Env]) -> None:
    env = make_env()
    env.fake.stdout = _joint_json()
    _, review_id = env.run(output_body(mode="joint"))
    record = env.get(f"{REVIEWS_URL}/{review_id}").json()
    rel = record["reliability"]  # spec ambiguous: top-level mapping keyed by result field
    assert rel["sound_events"] == {"timing": "high", "identity": "verify"}
    assert rel["artificial_sounds"] == "high"
    for field in ("picture", "on_screen_text", "sound_picture_links"):
        assert rel[field] == "verify"
    assert isinstance(record["policy"], str) and record["policy"].strip()
    assert record["advisory"] is True if "advisory" in record else True


# ---------------------------------------------------------------------------
# 10. expected events at the API
# ---------------------------------------------------------------------------


def test_expected_events_comparison_flows_to_the_record(make_env: Callable[..., Env]) -> None:
    env = make_env()
    env.fake.stdout = _audio_json()  # hum at 1-2 s, "screaming" at 20-22 s
    expected = [{"label": "lift hum", "start_sec": 1.0, "end_sec": 2.0},
                {"label": "bell", "start_sec": 10.0}]
    _, review_id = env.run(asset_body(expected_events=expected))
    record = env.get(f"{REVIEWS_URL}/{review_id}").json()
    comparison = record["comparison"]
    assert [m["expected_label"] for m in comparison["matched"]] == ["lift hum"]
    groups = comparison["expected_not_heard"]
    # spec ambiguous: group key names; label_stem / count / times_sec read from the natural names
    assert [g.get("label_stem", g.get("stem")) for g in groups] == ["bell"]
    assert groups[0]["count"] == 1
    assert [e["description"] for e in comparison["heard_not_expected"]] == [
        "panicked human screaming"]
    assert [e["description"] for e in comparison["possible_invented_voice"]] == [
        "panicked human screaming"]


def test_comparison_is_null_with_reason_when_no_expected_events(
        make_env: Callable[..., Env]) -> None:
    env = make_env()
    env.fake.stdout = _audio_json()
    _, review_id = env.run(asset_body())
    record = env.get(f"{REVIEWS_URL}/{review_id}").json()
    assert record["comparison"] is None
    # spec ambiguous: reason key name unspecified; `comparison_reason` is the natural reading.
    assert isinstance(record["comparison_reason"], str) and record["comparison_reason"].strip()


def _event(i: int) -> dict[str, Any]:
    return {"label": f"e{i}", "start_sec": float(i)}


def test_expected_events_cap_is_2000_items() -> None:
    ok = AudioReviewRequest.model_validate({
        "target": {"kind": "asset", "asset_id": "a"}, "brief": "b",
        "expected_events": [_event(i) for i in range(2000)]})
    assert len(ok.expected_events or []) == 2000
    with pytest.raises(ValidationError):
        AudioReviewRequest.model_validate({
            "target": {"kind": "asset", "asset_id": "a"}, "brief": "b",
            "expected_events": [_event(i) for i in range(2001)]})


def test_expected_events_over_cap_is_rejected_at_the_endpoint(
        make_env: Callable[..., Env]) -> None:
    env = make_env(intercept_submit=True)
    assert env.post(asset_body(expected_events=[_event(i) for i in range(2001)])).status_code == 422
    assert env.submitted == []
    assert env.post(asset_body(expected_events=[_event(i) for i in range(2000)])).status_code == 202


@pytest.mark.parametrize("bad", [
    {"label": "", "start_sec": 1.0},
    {"label": "x" * 201, "start_sec": 1.0},
    {"start_sec": 1.0},
    {"label": "x"},
])
def test_expected_event_item_validation(make_env: Callable[..., Env], bad: dict[str, Any]) -> None:
    env = make_env(intercept_submit=True)
    assert env.post(asset_body(expected_events=[bad])).status_code == 422


def test_expected_event_label_bounds_accept_1_and_200_chars(
        make_env: Callable[..., Env]) -> None:
    env = make_env(intercept_submit=True)
    items = [{"label": "x", "start_sec": 0.0}, {"label": "y" * 200, "start_sec": 1.0, "end_sec": 2.0}]
    assert env.post(asset_body(expected_events=items)).status_code == 202


# ---------------------------------------------------------------------------
# 11. length cap
# ---------------------------------------------------------------------------


def test_interval_over_30_minutes_is_refused_for_agy(make_env: Callable[..., Env]) -> None:
    env = make_env({"ffmpeg": "ready", "agy_review": "ready", "qwen_review": "skipped"},
                   intercept_submit=True)
    target = {"kind": "asset", "asset_id": "long1"}
    response = env.post({"target": target, "brief": BRIEF})  # whole 1900 s
    assert response.status_code in {400, 413, 422}, response.text
    assert response.json().get("error") or response.json()
    assert env.submitted == []
    response = env.post({"target": target, "brief": BRIEF, "duration_sec": 1801.0})
    assert response.status_code in {400, 413, 422}
    assert env.submitted == []


def test_interval_of_exactly_30_minutes_is_accepted_for_agy(make_env: Callable[..., Env]) -> None:
    env = make_env(intercept_submit=True)
    response = env.post({"target": {"kind": "asset", "asset_id": "long1"}, "brief": BRIEF,
                         "duration_sec": 1800.0})
    assert response.status_code == 202, response.text
    assert env.submitted[-1].kind.value == "agy_audio_review"


# ---------------------------------------------------------------------------
# 7. gating: manifest and MCP tools/list agree
# ---------------------------------------------------------------------------


def _provider(statuses: dict[str, str]) -> Callable[[Settings], dict[str, Any]]:
    def provide(_s: Settings) -> dict[str, Any]:
        return {"stages": [
            {"stage": s.stage_id, "status": statuses.get(s.stage_id, "ready"),
             "reason": f"{s.stage_id} test status: {statuses.get(s.stage_id, 'ready')}"}
            for s in STAGE_REGISTRY]}
    return provide


class _Transport:
    def __init__(self, client: TestClient) -> None:
        self.client = client

    def request(self, method: str, path: str, *, query: Any = None,
                json_body: Any = None) -> mcp.HttpResponse:
        r = self.client.request(method, path, params=query, json=json_body, headers=AUTH)
        return mcp.HttpResponse(r.status_code, r.headers.get("content-type", ""), r.content)


@pytest.mark.parametrize("statuses,published", [
    ({"ffmpeg": "ready", "agy_review": "ready", "qwen_review": "skipped"}, True),
    ({"ffmpeg": "ready", "agy_review": "skipped", "qwen_review": "ready"}, True),
    ({"ffmpeg": "ready", "agy_review": "ready", "qwen_review": "ready"}, True),
    ({"ffmpeg": "ready", "agy_review": "skipped", "qwen_review": "skipped"}, False),
    ({"ffmpeg": "ready", "agy_review": "misconfigured", "qwen_review": "missing"}, False),
    ({"ffmpeg": "missing", "agy_review": "ready", "qwen_review": "ready"}, False),
])
def test_review_audio_is_published_iff_ffmpeg_and_either_backend_ready(
        settings: Settings, statuses: dict[str, str], published: bool) -> None:
    app = create_app(settings=settings, token=TOKEN, setup_status_provider=_provider(statuses))
    with TestClient(app, base_url=LOOPBACK_BASE) as client:
        manifest = client.get("/tool-manifest", headers=AUTH).json()
        in_manifest = "review_audio" in {t["name"] for t in manifest["tools"]}
        listed = mcp.McpServer(_Transport(client)).handle(
            {"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        in_mcp = "pipeline_review_audio" in {t["name"] for t in listed["result"]["tools"]}
        assert in_manifest is published
        assert in_mcp is published  # manifest and MCP agree
        if not published:
            assert "review_audio" in manifest["hidden_tools"]
        else:
            assert "review_audio" not in manifest.get("hidden_tools", {})
        # read-back tools stay as they were (not gated by this change's any-of rule)
        assert in_manifest == in_mcp


# ---------------------------------------------------------------------------
# 8. consent
# ---------------------------------------------------------------------------


def _agy_row(settings: Settings) -> dict[str, Any]:
    # python --help exits 0, so the stub executable counts as a "found" agy; nothing is uploaded
    status = get_setup_status(settings)
    return next(r for r in status["stages"] if r["stage"] == "agy_review")


def test_agy_found_without_consent_is_not_ready(settings: Settings) -> None:
    configured = settings.model_copy(update={"agy_review": settings.agy_review.model_copy(
        update={"executable": sys.executable, "upload_consent": False})})
    assert configured.agy_review.upload_consent is False
    row = _agy_row(configured)
    assert row["status"] != "ready"
    assert "consent" in json.dumps(row).lower()


def test_agy_found_with_consent_is_ready(settings: Settings) -> None:
    configured = settings.model_copy(update={"agy_review": settings.agy_review.model_copy(
        update={"executable": sys.executable, "upload_consent": True})})
    assert _agy_row(configured)["status"] == "ready"


def test_consent_defaults_to_false() -> None:
    assert Settings().agy_review.upload_consent is False


def test_missing_executable_is_not_ready_even_with_consent(settings: Settings) -> None:
    configured = settings.model_copy(update={"agy_review": settings.agy_review.model_copy(
        update={"executable": "definitely-not-an-agy-binary-xyz", "upload_consent": True})})
    assert _agy_row(configured)["status"] in {"missing", "misconfigured"}


# ---------------------------------------------------------------------------
# 12. readback of both backends
# ---------------------------------------------------------------------------


def test_agy_and_qwen_records_both_read_back(make_env: Callable[..., Env]) -> None:
    env = make_env()
    env.fake.stdout = _audio_json()
    _, agy_id = env.run(asset_body())

    # A Qwen-shaped record, persisted through the service without starting any Qwen runtime.
    snapshot = resolve_audio_review_snapshot(
        env.store, target={"kind": "asset", "asset_id": "aud1"}, brief=BRIEF, mode="audio",
        start_sec=0.0, duration_sec=None, max_interval_seconds=300.0, ffmpeg_exe="ffmpeg")
    snapshot = with_brief_actor(snapshot, "agent")
    assert "backend" not in snapshot  # a pre-agy (Qwen) snapshot
    qwen_id = "qwenrecord0001"
    persist_minimal_audio_review(env.store, audio_review_id=qwen_id, job_id="job-q",
                                 snapshot=snapshot, status="failed", errors=[])

    agy = env.get(f"{REVIEWS_URL}/{agy_id}")
    qwen = env.get(f"{REVIEWS_URL}/{qwen_id}")
    assert agy.status_code == 200 and qwen.status_code == 200, (agy.text, qwen.text)
    assert agy.json()["backend"] == "agy"
    assert qwen.json()["backend"] == "qwen"

    listing = env.get(REVIEWS_URL)
    assert listing.status_code == 200
    body = listing.json()
    rows = body if isinstance(body, list) else next(
        v for v in body.values() if isinstance(v, list))
    by_id = {r.get("audio_review_id"): r for r in rows}
    assert {agy_id, qwen_id} <= set(by_id)
    assert by_id[agy_id]["backend"] == "agy"
    assert by_id[qwen_id]["backend"] == "qwen"


def test_listing_filters_still_work_with_agy_records(make_env: Callable[..., Env]) -> None:
    env = make_env()
    env.fake.stdout = _audio_json()
    _, agy_id = env.run(asset_body())
    response = env.get(REVIEWS_URL, target_kind="asset", target_id="aud1")
    assert response.status_code == 200
    assert agy_id in json.dumps(response.json())
    other = env.get(REVIEWS_URL, target_kind="asset", target_id="nope")
    assert other.status_code == 200 and agy_id not in json.dumps(other.json())
