"""CLI wait semantics for the TTS generation operations."""

from __future__ import annotations

import hashlib
import io
import json
import wave
from pathlib import Path
from typing import Any

import pytest

from orchestrator.domain.entities import Asset, Episode, Project, Shot
from orchestrator.platform.containment import ProjectRoot
from orchestrator.platform.settings import Settings
from tests.api.test_parity import _cli, _runner_and_command
from tests.service.conftest import Environment


INDEX_RESERVATIONS = {
    "required_vram_gb": 1.0,
    "required_ram_gb": 1.0,
    "required_disk_gb": 1.0,
}


@pytest.mark.parametrize(
    "command,body",
    [
        (
            "generate-indextts2-speech",
            {"expected_version": 1, "text": "A voice from the room.", "speaker_asset_id": "speaker",
             "emotion": {"mode": "none"}},
        ),
    ],
)
def test_tts_cli_rejects_no_wait_before_dispatch(command: str, body: dict[str, Any]) -> None:
    runner, cli = _runner_and_command(_cli())

    result = runner.invoke(cli, [
        command,
        "--project-id", "missing",
        "--episode-id", "missing",
        "--shot-id", "missing",
        "--no-wait",
        "--data", json.dumps(body),
    ])

    assert result.exit_code != 0
    assert "wait" in result.output.lower()
    assert "not found" not in result.output.lower()


def _wav_bytes(*, sample_rate: int = 24000, frames: int = 48) -> bytes:
    stream = io.BytesIO()
    with wave.open(stream, "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(sample_rate)
        output.writeframes(b"\x00\x00" * frames)
    return stream.getvalue()


def _write_wav(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_wav_bytes())


def _resolve_project_path(project_path: Path, raw_path: str) -> Path:
    candidate = Path(raw_path)
    return candidate if candidate.is_absolute() else project_path / candidate


@pytest.fixture
def successful_indextts2_cli(tmp_path: Path, monkeypatch):
    """The single CLI fake-Popen seam used to exercise a real wait and Asset registration."""
    from orchestrator.adapters.tts import core as tts_core
    from orchestrator.adapters.tts import indextts2 as indextts2_mod
    from orchestrator.adapters.tts.indextts2 import IndexTTS2Adapter
    from orchestrator.api import cli as cli_module

    runtime_root = tmp_path / "index-runtime"
    index_repo = runtime_root / tts_core.INDEXTTS2_REPOSITORY
    python_path = runtime_root / tts_core.INDEXTTS2_PYTHON
    checkpoints = runtime_root / tts_core.INDEXTTS2_CHECKPOINTS
    python_path.parent.mkdir(parents=True)
    python_path.write_bytes(b"fake IndexTTS-2 interpreter")

    config_bytes = b"test: indextts2\n"
    weight_bytes = b"small fake IndexTTS-2 weights"
    checkpoints.mkdir(parents=True)
    (checkpoints / "config.yaml").write_bytes(config_bytes)
    (checkpoints / "fixture.bin").write_bytes(weight_bytes)
    (index_repo / ".git").mkdir(parents=True, exist_ok=True)
    (index_repo / ".git" / "HEAD").write_text(f"{tts_core.INDEXTTS2_COMMIT}\n", encoding="utf-8")

    fixture_pins = (
        tts_core.IndexTTS2WeightPin(
            path="config.yaml",
            size=len(config_bytes),
            sha256=hashlib.sha256(config_bytes).hexdigest(),
            source="test fixture",
        ),
        tts_core.IndexTTS2WeightPin(
            path="fixture.bin",
            size=len(weight_bytes),
            sha256=hashlib.sha256(weight_bytes).hexdigest(),
            source="test fixture",
        ),
    )
    monkeypatch.setattr(tts_core, "INDEXTTS2_WEIGHT_PINS", fixture_pins)
    monkeypatch.setattr(indextts2_mod, "INDEXTTS2_WEIGHT_PINS", fixture_pins)
    monkeypatch.setattr(
        indextts2_mod,
        "INDEXTTS2_CONFIG_SHA256",
        hashlib.sha256(config_bytes).hexdigest(),
    )
    monkeypatch.setattr(indextts2_mod, "INDEXTTS2_AUXILIARY_FILES", ())

    parent = tmp_path / "projects"
    project_path = parent / "p1"
    env = Environment(project_path)
    env.settings.indextts2.enabled = True
    for key, value in INDEX_RESERVATIONS.items():
        setattr(env.settings.indextts2, key, value)
    env.store.save(Project(project_id="p1", title="TTS CLI wait", output_profile="dvr-2005"), expected_version=0)
    env.store.save(Episode(
        episode_id="ep1", project_id="p1", number=1, duration_target_sec=30,
    ), expected_version=0)
    env.store.create(Shot(shot_id="s1", episode_id="ep1", duration_sec=10, camera_profile="dvr-2005"))

    speaker_path = "assets/audio/speaker/source.wav"
    speaker_bytes = _wav_bytes()
    env.root.write_bytes(speaker_path, speaker_bytes)
    env.store.save(Asset.model_validate({
        "asset_id": "speaker",
        "type": "voice",
        "generated": False,
        "license": "creator supplied reference",
        "file_path": speaker_path,
        "checksum": hashlib.sha256(speaker_bytes).hexdigest(),
        "voice_consent": "synthetic",
    }), expected_version=0)

    class FakePopen:
        def __init__(self, argv, **kwargs):
            self.argv = list(argv)
            self.kwargs = kwargs
            self.returncode = None
            self.stderr = io.BytesIO(b"CLI fake IndexTTS-2 stderr\n")
            self.stdout = io.BytesIO()

        def communicate(self, input=None, timeout=None):
            request_path = Path(self.argv[-1])
            if not request_path.is_absolute():
                cwd = Path(self.kwargs.get("cwd", project_path))
                request_path = cwd / request_path
            request_payload = json.loads(request_path.read_text(encoding="utf-8"))
            output_path = _resolve_project_path(project_path, request_payload["output_path"])
            result_path = _resolve_project_path(project_path, request_payload["result_path"])
            _write_wav(output_path)
            result_path.parent.mkdir(parents=True, exist_ok=True)
            result_path.write_text(json.dumps({
                "load_seconds": 45.0,
                "generation_seconds": 2.5,
                "max_memory_allocated_bytes": 123456,
                "max_memory_reserved_bytes": 234567,
            }), encoding="utf-8")
            self.returncode = 0
            return b"", b"CLI fake IndexTTS-2 stderr\n"

        def wait(self, timeout=None):
            self.returncode = 0
            return 0

        def poll(self):
            return self.returncode

        def kill(self):
            self.returncode = -9

        def terminate(self):
            self.kill()

    backend = IndexTTS2Adapter(
        env.root, env.settings, popen=FakePopen, repository=ProjectRoot(runtime_root),
    )
    env.adapter.invoke = lambda request, job, *, queue: backend.invoke(request, job, queue=queue)

    original_context = cli_module.OperationContext

    def context(*args, **kwargs):
        kwargs["job_runner"] = env.runner
        return original_context(*args, **kwargs)

    monkeypatch.setattr(cli_module, "OperationContext", context)
    settings = Settings.model_validate({
        "project_root": parent,
        "indextts2": {"enabled": True, **INDEX_RESERVATIONS},
    })
    yield env, settings
    env.runner.close()


def test_tts_cli_wait_result_includes_run_and_asset_ids(successful_indextts2_cli) -> None:
    env, settings = successful_indextts2_cli
    runner, cli = _runner_and_command(_cli())
    result = runner.invoke(cli, [
        "generate-indextts2-speech",
        "--project-id", "p1",
        "--episode-id", "ep1",
        "--shot-id", "s1",
        "--data", json.dumps({
            "expected_version": 1,
            "text": "A processed voice for an intercom.",
            "speaker_asset_id": "speaker",
            "emotion": {"mode": "none"},
        }),
        "--json",
    ], obj={"settings": settings})

    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    values = list(_mappings(payload))
    run_ids = [value["run_id"] for value in values if isinstance(value.get("run_id"), str)]
    asset_ids = [value["asset_id"] for value in values if isinstance(value.get("asset_id"), str)]
    assert run_ids and asset_ids, payload
    assert run_ids[0] in result.output
    assert asset_ids[0] == f"tts-{run_ids[0]}"
    registered = env.store.load(Asset, asset_ids[0])
    assert registered.asset_id == asset_ids[0]


def _mappings(value: Any):
    if isinstance(value, dict):
        yield value
        for child in value.values():
            yield from _mappings(child)
    elif isinstance(value, list):
        for child in value:
            yield from _mappings(child)
