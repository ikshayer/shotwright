"""Agy adapter lifecycle tests with synthetic media and an injected process backend."""

from __future__ import annotations

import hashlib
import io
import json
import shutil
import subprocess
import sys
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Sequence

import pytest

from orchestrator.adapters.agy.job import AgyAudioReviewAdapter
from orchestrator.adapters.agy.runner import CommandOutcome
from orchestrator.domain.entities import Asset, Episode, Project, Shot, ShotOutput, ShotOutputKind
from orchestrator.platform.containment import ProjectRoot
from orchestrator.platform.settings import Settings
from orchestrator.service import runner as runner_module
from orchestrator.service.runner import AdapterKind, AdapterRequest
from orchestrator.store.json_store import ProjectStore

FFMPEG = shutil.which("ffmpeg")
FFPROBE = shutil.which("ffprobe")
pytestmark = pytest.mark.skipif(FFMPEG is None or FFPROBE is None, reason="ffmpeg/ffprobe unavailable")


def _wav(seconds: int = 20) -> bytes:
    stream = io.BytesIO()
    with wave.open(stream, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(16000)
        wav_file.writeframes(b"\x00\x00" * 16000 * seconds)
    return stream.getvalue()

def _wave_params(path: Path) -> tuple[int, int, int]:
    with wave.open(str(path), "rb") as wav_file:
        return wav_file.getnchannels(), wav_file.getsampwidth(), wav_file.getframerate()


def _png_dimensions(path: Path) -> tuple[int, int]:
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    return int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")

class FakeProcessBackend:
    def __init__(self, *, exit_code: int | None, stdout: str = "", stderr: str = "", timed_out: bool = False,
                 cancelled: bool = False) -> None:
        self.exit_code = exit_code
        self.stdout = stdout
        self.stderr = stderr
        self.timed_out = timed_out
        self.cancelled = cancelled
        self.calls: list[dict[str, Any]] = []

    def run(self, command: Sequence[str], *, cwd: Path, stdin_text: str, timeout_sec: int,
            cancel=None) -> CommandOutcome:
        stage = Path(cwd)
        files = list(stage.iterdir())
        prompt_path = stage / "prompt.md"
        audio_paths = [path for path in files if path.suffix.lower() == ".wav"]
        frame_paths = [path for path in files if path.suffix.lower() == ".png"]
        log_index = list(command).index("--log-file") + 1
        log_path = Path(command[log_index])
        log_path.write_text("fake agy log", encoding="utf-8")
        self.calls.append({
            "command": list(command), "cwd": stage, "stdin_text": stdin_text,
            "timeout_sec": timeout_sec, "cancel": cancel,
            "files": [path.name for path in files], "prompt": prompt_path.read_text(encoding="utf-8"),
            "audio_paths": audio_paths, "frame_paths": frame_paths,
            "audio_sha256": hashlib.sha256(audio_paths[0].read_bytes()).hexdigest() if audio_paths else None,
            "audio_params": _wave_params(audio_paths[0]) if audio_paths else None,
            "frame_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in frame_paths},
            "frame_dimensions": {path.name: _png_dimensions(path) for path in frame_paths},
            "log_path": log_path,
        })
        return CommandOutcome(
            exit_code=self.exit_code, stdout=self.stdout, stderr=self.stderr,
            duration_seconds=7.25, timed_out=self.timed_out, cancelled=self.cancelled,
        )


def _fixture(tmp_path: Path, *, backend: FakeProcessBackend, mode: str = "audio") -> tuple[Any, Any, Any, Any, Path]:
    project_path = tmp_path / "p1"
    project_path.mkdir(parents=True)
    project_root = ProjectRoot(project_path)
    project_root.make_dir("assets/audio")
    data = _wav()
    project_root.write_bytes("assets/audio/source.wav", data)
    store = ProjectStore(project_root)
    store.save(Project(project_id="p1", title="Agy contract", output_profile="dvr-2005"), expected_version=0)
    store.save(Asset(
        asset_id="asset1", type="audio", generated=True, license="CC0-1.0",
        file_path="assets/audio/source.wav", checksum=hashlib.sha256(data).hexdigest(),
    ), expected_version=0)

    brief = "Creator brief: preserve the low motor bed; the hiss is intentional."
    snapshot = {
        "backend": "agy", "requested_backend": "agy",
        "backend_selection_reason": "explicitly selected backend=agy.",
        "target": {
            "kind": "asset", "asset_id": "asset1", "sha256": hashlib.sha256(data).hexdigest(),
            "demuxer": "wav",
        },
        "source_path": "assets/audio/source.wav", "brief": brief,
        "brief_sha256": hashlib.sha256(brief.encode("utf-8")).hexdigest(),
        "brief_actor": "agent", "mode": mode, "start_sec": 10.0, "duration_sec": 2.0,
        "media_duration_seconds": 20.0,
        "expected_events": [{"label": "motor whine", "start_sec": 10.25}],
    }
    review_id = "agy-review-fixture"
    request = AdapterRequest(
        kind=AdapterKind.AGY_AUDIO_REVIEW,
        payload={"audio_review_id": review_id, "snapshot": snapshot},
        record_id=review_id,
        record_version=0,
    )
    job = SimpleNamespace(
        job_id="job-fixture", run_id=review_id, shot_id=None,
        resource_metrics={}, progress=0.0,
    )
    repo_path = tmp_path / "repository"
    repo_path.mkdir(parents=True)
    repository_root = ProjectRoot(repo_path)
    settings = Settings(
        project_root=tmp_path,
        agy_review={
            "executable": sys.executable, "model": "gemini-4-hydrogen-high",
            "timeout_sec": 123, "upload_consent": True,
        },
    )
    adapter = AgyAudioReviewAdapter(
        project_root, settings, backend=backend, repository_root=repository_root,
    )
    queue = SimpleNamespace(store=store)
    return adapter, request, job, queue, project_path


def test_agy_review_is_cpu_classified_and_excluded_from_gpu_leases() -> None:
    assert AdapterKind.AGY_AUDIO_REVIEW in runner_module._CPU_KINDS
    assert AdapterKind.AGY_AUDIO_REVIEW not in runner_module._GPU_KINDS

def test_success_stages_one_wav_runs_with_contract_flags_and_persists_provenance(tmp_path: Path) -> None:
    stdout = json.dumps({
        "sound_events": [{
            "start_s": 0.25, "end_s": 0.5, "description": "low motor whine",
            "relative_loudness": "quiet",
        }],
        "artificial_sounds": [{"time_s": 0.4, "description": "none", "why": "no artificial sound"}],
        "overall_summary": "A quiet mechanical bed with intentional hiss.",
    })
    backend = FakeProcessBackend(exit_code=0, stdout=stdout)
    adapter, request, job, queue, project_path = _fixture(tmp_path, backend=backend)

    adapter.invoke(request, job, queue=queue)

    assert len(backend.calls) == 1
    call = backend.calls[0]
    command = call["command"]
    assert isinstance(command, list)
    assert command[:1] == [sys.executable]
    assert "--model" in command and command[command.index("--model") + 1] == "gemini-4-hydrogen-high"
    for flag in ("--sandbox", "--disable-slash-commands", "--log-file"):
        assert flag in command
    assert Path(command[command.index("--log-file") + 1]) == call["log_path"]
    assert not call["cwd"].exists()
    assert call["timeout_sec"] == 123
    assert call["stdin_text"] == call["prompt"]
    assert "Creator brief: preserve the low motor bed; the hiss is intentional." in call["prompt"]
    assert len(call["audio_paths"]) == 1 and call["frame_paths"] == []
    assert set(call["files"]) <= {"prompt.md", call["audio_paths"][0].name, "agy.log"}
    assert call["audio_sha256"]
    assert "expected_events" not in call["prompt"]

    record_path = project_path / "audio_reviews" / "agy-review-fixture.json"
    assert record_path.is_file()
    record = json.loads(record_path.read_text(encoding="utf-8"))
    assert record["backend"] == "agy"
    assert record["requested_backend"] == "agy"
    assert record["backend_selection_reason"] == "explicitly selected backend=agy."
    assert record["sound_events"][0]["start_s"] == pytest.approx(10.25)
    assert record["comparison"]["matched"][0]["expected_label"] == "motor whine"
    assert "measurement" in record["comparison_guidance"].lower()
    assert record["policy"]
    assert record["reliability"]["sound_events"] == {"timing": "high", "identity": "verify"}
    assert record["reliability"]["artificial_sounds"] == "high"
    assert record["status"] == "completed"
    assert record["advisory"] is True
    provenance = record["agy_provenance"]
    assert provenance["executable_path"] == str(Path(sys.executable).resolve())
    assert provenance["model"] == "gemini-4-hydrogen-high"
    assert provenance["prompt_template_version"]
    assert provenance["prompt_template_sha256"]
    assert provenance["exit_code"] == 0 and provenance["duration_seconds"] == pytest.approx(7.25)
    assert provenance["staged_audio_sha256"] == call["audio_sha256"]
    assert provenance["prompt_sha256"] == hashlib.sha256(call["prompt"].encode("utf-8")).hexdigest()
    assert provenance["raw_stdout"] == stdout
    assert not call["cwd"].exists(), "temporary staging directory must be removed after completion"


def test_quota_failure_is_retryable_typed_and_cleans_staging(tmp_path: Path) -> None:
    reset_text = "Resets in 39m58s"
    backend = FakeProcessBackend(
        exit_code=3,
        stderr='AGY_ERROR: {"status":"RESOURCE_EXHAUSTED","retryable":true} ' + reset_text,
    )
    adapter, request, job, queue, project_path = _fixture(tmp_path, backend=backend)

    with pytest.raises(Exception) as caught:
        adapter.invoke(request, job, queue=queue)

    error = caught.value
    kind = getattr(error, "kind", None)
    kind_name = getattr(kind, "value", str(kind)).lower()
    message = str(error).lower()
    assert "provider_rate_limit" in kind_name or "rate_limit" in kind_name
    assert getattr(error, "retryable", True) is True
    assert "review_backend_quota_exhausted" in message
    assert reset_text.lower() in message
    assert not backend.calls[0]["cwd"].exists()
    report_path = project_path / "audio_reviews" / "agy-review-fixture.json"
    assert report_path.is_file()
    record = json.loads(report_path.read_text(encoding="utf-8"))
    assert record["agy_provenance"]["raw_stderr"]
    assert "review_backend_quota_exhausted" in json.dumps(record).lower()


def test_timeout_and_cancel_are_terminal_paths_that_remove_staging(tmp_path: Path) -> None:
    timed_out_backend = FakeProcessBackend(exit_code=None, timed_out=True)
    adapter, request, job, queue, _project_path = _fixture(tmp_path / "timeout", backend=timed_out_backend)
    with pytest.raises(Exception):
        adapter.invoke(request, job, queue=queue)
    assert len(timed_out_backend.calls) == 1
    assert not timed_out_backend.calls[0]["cwd"].exists()

    cancelled_backend = FakeProcessBackend(exit_code=None, cancelled=True)
    adapter, request, job, queue, _project_path = _fixture(tmp_path / "cancel", backend=cancelled_backend)
    cancel = lambda: False
    with pytest.raises(Exception):
        adapter.invoke(request, job, queue=queue, cancel=cancel)
    assert len(cancelled_backend.calls) == 1
    assert cancelled_backend.calls[0]["cancel"] is cancel
    assert not cancelled_backend.calls[0]["cwd"].exists()

def test_joint_stages_one_frame_per_second_at_capped_native_width(tmp_path: Path) -> None:
    assert FFMPEG is not None
    synthetic = tmp_path / "synthetic.mp4"
    subprocess.run([
        FFMPEG, "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", "testsrc=size=800x450:rate=2:duration=2",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=96000:duration=2",
        "-shortest", "-c:v", "mpeg4", "-q:v", "5", "-c:a", "aac",
        "-movflags", "+faststart", str(synthetic),
    ], check=True, capture_output=True, timeout=30)
    data = synthetic.read_bytes()
    demuxer = subprocess.run([
        FFPROBE, "-v", "error", "-show_entries", "format=format_name",
        "-of", "default=noprint_wrappers=1:nokey=1", str(synthetic),
    ], check=True, capture_output=True, text=True, timeout=30).stdout.strip()
    source_audio_rate = subprocess.run([
        FFPROBE, "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=sample_rate",
        "-of", "default=noprint_wrappers=1:nokey=1", str(synthetic),
    ], check=True, capture_output=True, text=True, timeout=30).stdout.strip()
    assert source_audio_rate == "96000"

    project_path = tmp_path / "p1"
    project_path.mkdir(parents=True)
    project_root = ProjectRoot(project_path)
    project_root.make_dir("renders")
    project_root.write_bytes("renders/video1.mp4", data)
    store = ProjectStore(project_root)
    store.save(Project(project_id="p1", title="Agy joint contract", output_profile="dvr-2005"), expected_version=0)
    store.save(Episode(episode_id="ep1", project_id="p1", number=1, duration_target_sec=30), expected_version=0)
    store.create(Shot(shot_id="s1", episode_id="ep1", duration_sec=4, camera_profile="dvr-2005"))
    checksum = hashlib.sha256(data).hexdigest()
    store.append_shot_output(ShotOutput(
        output_id="video1", episode_id="ep1", shot_id="s1", record_version=1,
        kind=ShotOutputKind.GENERATED, relative_path="renders/video1.mp4",
        content_sha256=checksum, engine_id="fixture", engine_build="fixture",
    ), expected_version=0)

    brief = "Read the corridor picture and its sound together."
    review_id = "agy-joint-fixture"
    snapshot = {
        "backend": "agy", "requested_backend": "agy",
        "backend_selection_reason": "explicitly selected backend=agy.",
        "target": {"kind": "output", "episode_id": "ep1", "output_id": "video1", "sha256": checksum, "demuxer": demuxer},
        "source_path": "renders/video1.mp4", "brief": brief,
        "brief_sha256": hashlib.sha256(brief.encode("utf-8")).hexdigest(),
        "brief_actor": "agent", "mode": "joint", "start_sec": 0.0, "duration_sec": 2.0,
        "media_duration_seconds": 2.0, "expected_events": None,
    }
    request = AdapterRequest(
        kind=AdapterKind.AGY_AUDIO_REVIEW,
        payload={"audio_review_id": review_id, "snapshot": snapshot},
        record_id=review_id, record_version=0,
    )
    job = SimpleNamespace(
        job_id="job-joint-fixture", run_id=review_id, shot_id=None,
        resource_metrics={}, progress=0.0,
    )
    repo_path = tmp_path / "repository"
    repo_path.mkdir(parents=True)
    fake = FakeProcessBackend(exit_code=0, stdout=json.dumps({
        "sound_events": [{
            "start_s": 0.5, "end_s": 0.75, "description": "a soft hum",
            "relative_loudness": "quiet",
        }],
        "picture": [{"start_s": 0.0, "end_s": 2.0, "description": "An empty corridor."}],
        "on_screen_text": [{"time_s": 0.5, "text": "LEVEL 3"}],
        "sound_picture_links": ["The hum continues through the empty corridor."],
        "artificial_sounds": [], "overall_summary": "A quiet corridor with a low hum.",
    }))
    adapter = AgyAudioReviewAdapter(
        project_root,
        Settings(project_root=tmp_path, agy_review={
            "executable": sys.executable, "model": "gemini-4-hydrogen-high",
            "timeout_sec": 123, "upload_consent": True,
        }),
        backend=fake, repository_root=ProjectRoot(repo_path),
    )

    adapter.invoke(request, job, queue=SimpleNamespace(store=store))

    call = fake.calls[0]
    assert len(call["audio_paths"]) == 1
    assert call["audio_params"] == (1, 2, 48000)
    assert len(call["frame_paths"]) == 2
    assert call["frame_dimensions"] == {
        "frame_t0000.5s.png": (640, 360), "frame_t0001.5s.png": (640, 360),
    }
    record = json.loads((project_path / "audio_reviews" / f"{review_id}.json").read_text(encoding="utf-8"))
    assert [frame["time_s"] for frame in record["agy_provenance"]["frames"]] == [0.5, 1.5]
    assert {frame["filename"]: frame["sha256"] for frame in record["agy_provenance"]["frames"]} == call["frame_sha256"]
    assert record["picture"][0]["description"] == "An empty corridor."
    assert record["on_screen_text"][0]["text"] == "LEVEL 3"
    assert record["reliability"]["picture"] == "verify"
    assert record["reliability"]["on_screen_text"] == "verify"
    assert "numbers" in record["on_screen_text_note"].lower()
    assert "first" in record["on_screen_text_note"].lower()
    assert record["comparison"] is None
    assert record["comparison_reason"] == "No expected events were supplied."
    assert not call["cwd"].exists()


def test_unparseable_stdout_completes_with_bounded_raw_output_and_cleanup(tmp_path: Path) -> None:
    raw_stdout = "No JSON result was returned." + ("x" * (3 * 1024 * 1024))
    backend = FakeProcessBackend(exit_code=0, stdout=raw_stdout)
    adapter, request, job, queue, project_path = _fixture(tmp_path, backend=backend)

    adapter.invoke(request, job, queue=queue)

    record = json.loads((project_path / "audio_reviews" / "agy-review-fixture.json").read_text(encoding="utf-8"))
    assert record["status"] == "unparsed"
    assert "sound_events" not in record
    bounded_stdout = record["agy_provenance"]["raw_stdout"]
    assert bounded_stdout.startswith("...[TRUNCATED]...")
    assert len(bounded_stdout) <= 2 * 1024 * 1024
    assert len(bounded_stdout) < len(raw_stdout)
    assert not backend.calls[0]["cwd"].exists()
