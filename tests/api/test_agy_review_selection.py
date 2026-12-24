"""Call-time audio-review backend selection, without dispatching a reviewer job."""

from __future__ import annotations

import hashlib
import io
import shutil
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from orchestrator.api.app import create_app
from orchestrator.domain.entities import Asset, Project
from orchestrator.platform.containment import ProjectRoot
from orchestrator.platform.setup import STAGE_REGISTRY
from orchestrator.platform.settings import Settings
from orchestrator.service.runner import AdapterKind, JobRunner
from orchestrator.store.json_store import ProjectStore

from .conftest import LOOPBACK_BASE, TOKEN, TOKEN_HEADER

FFMPEG = shutil.which("ffmpeg")
FFPROBE = shutil.which("ffprobe")
pytestmark = pytest.mark.skipif(FFMPEG is None or FFPROBE is None, reason="ffmpeg/ffprobe unavailable")


def _wav() -> bytes:
    output = io.BytesIO()
    with wave.open(output, "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(16000)
        stream.writeframes(b"\x00\x00" * 16000)
    return output.getvalue()


def _provider(ready: dict[str, str], calls: list[bool]):
    def provide(_settings: Settings) -> dict[str, Any]:
        calls.append(True)
        return {"stages": [
            {"stage": stage.stage_id,
             "status": ready.get(stage.stage_id, "skipped"),
             "reason": f"{stage.stage_id} fixture status"}
            for stage in STAGE_REGISTRY
        ]}
    return provide


def _post_review(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    readiness: dict[str, str],
    *,
    backend: str = "auto",
) -> tuple[Any, list[tuple[str, Any]], list[bool]]:
    projects = tmp_path / "projects"
    projects.mkdir()
    binaries = Settings().binaries.model_copy(update={"ffmpeg_exe": Path(FFMPEG or "ffmpeg")})
    settings = Settings(project_root=projects, binaries=binaries)
    project_path = projects / "p1"
    project_path.mkdir()
    root = ProjectRoot(project_path)
    root.make_dir("assets/audio")
    data = _wav()
    root.write_bytes("assets/audio/take.wav", data)
    store = ProjectStore(root)
    store.save(Project(project_id="p1", title="Review selection", output_profile="dvr-2005"), expected_version=0)
    store.save(Asset(
        asset_id="take", type="audio", generated=True, license="CC0-1.0",
        file_path="assets/audio/take.wav", checksum=hashlib.sha256(data).hexdigest(),
    ), expected_version=0)

    submitted: list[tuple[str, Any]] = []
    def fake_submit(self: JobRunner, project_id: str, request: Any) -> Any:
        submitted.append((project_id, request))
        return SimpleNamespace(job_id="job-fixture", state="queued")

    monkeypatch.setattr(JobRunner, "submit", fake_submit)
    calls: list[bool] = []
    app = create_app(
        settings, TOKEN, setup_status_provider=_provider(readiness, calls),
    )
    with TestClient(app, base_url=LOOPBACK_BASE, raise_server_exceptions=False) as client:
        response = client.post(
            "/projects/p1/audio-reviews",
            headers={TOKEN_HEADER: TOKEN},
            json={
                "target": {"kind": "asset", "asset_id": "take"},
                "brief": "A quiet mechanical bed with intentional hiss.",
                "backend": backend,
                "expected_events": [{"label": "motor whine", "start_sec": 0.25}],
            },
        )
    return response, submitted, calls


def test_auto_uses_agy_first_and_preserves_caller_events(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    response, submitted, calls = _post_review(
        tmp_path, monkeypatch, {"ffmpeg": "ready", "agy_review": "ready", "qwen_review": "ready"},
    )
    assert response.status_code == 202, response.text
    assert len(submitted) == 1 and calls
    request = submitted[0][1]
    assert request.kind is AdapterKind.AGY_AUDIO_REVIEW
    snapshot = request.payload["snapshot"]
    assert snapshot["backend"] == "agy"
    assert snapshot["requested_backend"] == "auto"
    assert "agy_review" in snapshot["backend_selection_reason"].lower()
    assert snapshot["expected_events"][0]["label"] == "motor whine"
    assert snapshot["expected_events"][0]["start_sec"] == 0.25
    assert snapshot["expected_events"][0].get("end_sec") is None


def test_auto_uses_qwen_when_agy_stage_is_not_ready(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    response, submitted, calls = _post_review(
        tmp_path, monkeypatch, {"ffmpeg": "ready", "agy_review": "skipped", "qwen_review": "ready"},
    )
    assert response.status_code == 202, response.text
    assert len(submitted) == 1 and calls
    request = submitted[0][1]
    assert request.kind is AdapterKind.AUDIO_REVIEW
    snapshot = request.payload["snapshot"]
    assert snapshot["backend"] == "qwen"
    assert snapshot["requested_backend"] == "auto"
    assert "qwen_review" in snapshot["backend_selection_reason"].lower()


@pytest.mark.parametrize("backend,readiness", [
    ("agy", {"ffmpeg": "ready", "agy_review": "skipped", "qwen_review": "ready"}),
    ("qwen", {"ffmpeg": "ready", "agy_review": "ready", "qwen_review": "skipped"}),
    ("auto", {"ffmpeg": "ready", "agy_review": "skipped", "qwen_review": "skipped"}),
    ("agy", {"ffmpeg": "missing", "agy_review": "ready", "qwen_review": "ready"}),
])
def test_unready_explicit_backend_or_missing_requirement_is_refused_before_submit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str, readiness: dict[str, str],
) -> None:
    response, submitted, calls = _post_review(
        tmp_path, monkeypatch, readiness, backend=backend,
    )
    assert response.status_code not in {200, 202}, response.text
    if readiness.get("ffmpeg") == "ready":
        assert response.status_code == 503
        assert "audio_review_backend_not_ready" in response.text.lower()
    assert submitted == []
    assert calls
    assert isinstance(response.json(), dict)
    assert any(key in response.json() for key in ("kind", "detail", "error"))