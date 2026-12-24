"""Stable Audio service contract: composition, persistence, receipts, licence fields, outcomes.

Written from AUDIO_SOURCES_CONTRACT.md (Amendment 1 wins). The job path is real: the real
JobRunner, queue and GPU lease, the real StableAudioAdapter, and a fake ComfyUI process and
transport (see tests/adapters/comfyui/test_stable_audio_contract.py for the shared harness).
"""

from __future__ import annotations

import hashlib
import importlib
import json
import uuid
from pathlib import Path
from typing import Any

import pytest

from orchestrator.domain.entities import Asset, GenerationRun, Shot
from orchestrator.platform.containment import ProjectRoot
from orchestrator.platform.errors import JobErrorKind
from orchestrator.store.json_store import ProjectStore, RecordNotFound, VersionConflict
from tests.adapters.comfyui.test_stable_audio_contract import (
    ASSET_LICENSE,
    MODEL_LICENSE,
    PROVIDER,
    RECEIPT_FILES,
    TOOL,
    audio_harness,  # noqa: F401  (fixture)
    wav_info,
)


def _service():
    return importlib.import_module("orchestrator.service.stable_audio")


def _compose(store: ProjectStore, **overrides: Any):
    service = _service()
    body = {"expected_version": 1, "prompt": "A dull heavy impact", "seconds": 2.0, "seed": 421, **overrides}
    return service.compose_stable_audio_request(
        store, shot_id="s1", episode_id="ep1", body=service.StableAudioBody(**body), run_id="run1")


def _completed(h: Any, **body: Any) -> tuple[dict[str, Any], Any, Any]:
    payload, job = h.submit(**body)
    assert job.state == "completed", (job.state, job.error_kind, job.error_message)
    return payload, job, h.captured["results"][0].value


def _assert_no_asset(store: ProjectStore, run_id: str) -> None:
    with pytest.raises(RecordNotFound):
        store.load(Asset, f"stable-audio-{run_id}")


# ---------------------------------------------------------------------------------------
# Composition
# ---------------------------------------------------------------------------------------


def test_compose_binds_the_request_to_the_shot_version(audio_harness) -> None:
    h = audio_harness()
    request = _compose(h.env.store, negative_prompt="music", steps=10, cfg=2.0)
    assert (request.run_id, request.shot_id, request.episode_id, request.shot_version) == ("run1", "s1", "ep1", 1)
    assert (request.prompt, request.negative_prompt, request.seed) == ("A dull heavy impact", "music", 421)
    assert (request.seconds, request.steps, request.cfg, request.sampler) == (2.0, 10, 2.0, "lcm")


def test_compose_refuses_a_stale_shot_token_and_writes_nothing(audio_harness) -> None:
    h = audio_harness()
    before = sorted(p.relative_to(h.project_path).as_posix() for p in h.project_path.rglob("*") if p.is_file())
    with pytest.raises(VersionConflict):
        _compose(h.env.store, expected_version=99)
    after = sorted(p.relative_to(h.project_path).as_posix() for p in h.project_path.rglob("*") if p.is_file())
    assert after == before


def test_compose_refuses_an_unknown_shot(audio_harness) -> None:
    h = audio_harness()
    service = _service()
    body = service.StableAudioBody(expected_version=1, prompt="x", seconds=2.0, seed=1)
    with pytest.raises(RecordNotFound):
        service.compose_stable_audio_request(h.env.store, shot_id="nope", episode_id="ep1", body=body, run_id="r")


# ---------------------------------------------------------------------------------------
# Success: receipt, Asset, reopening
# ---------------------------------------------------------------------------------------


def test_success_registers_asset_with_the_section_5_licence_fields(audio_harness) -> None:
    h = audio_harness(flac_seconds=2.0)
    shot_before = h.env.store.load(Shot, "s1", episode_id="ep1").model_dump(mode="json")
    outputs_before = h.env.store.list_shot_outputs("s1", episode_id="ep1")
    payload, job, result = _completed(h)
    run_id, asset_id = payload["run_id"], f"stable-audio-{payload['run_id']}"
    assert job.run_id == run_id and payload["asset_id"] == asset_id

    asset = h.env.store.load(Asset, asset_id)
    assert asset.type == "audio"
    assert asset.generated is True
    assert asset.provider == PROVIDER == "stable-audio-3-medium"
    assert asset.license == ASSET_LICENSE == "Stability-AI-Community-License-output"
    assert asset.model_or_voice_license == MODEL_LICENSE
    assert asset.reuse_scope == "project"
    wav = h.env.root.resolve(asset.file_path)
    assert asset.file_path.lower().endswith(".wav") and not Path(asset.file_path).is_absolute()
    assert asset.checksum == hashlib.sha256(wav.read_bytes()).hexdigest() == result.wav_sha256
    info = wav_info(wav)
    assert info["tag"] in {1, 0xFFFE}  # FFmpeg writes 24-bit PCM as WAVE_FORMAT_EXTENSIBLE
    assert (info["bits"], info["rate"], info["channels"]) == (24, 44100, 2)

    # A sidecar take: the Shot and its outputs are untouched.
    assert h.env.store.load(Shot, "s1", episode_id="ep1").model_dump(mode="json") == shot_before
    assert h.env.store.list_shot_outputs("s1", episode_id="ep1") == outputs_before


def test_asset_and_receipt_survive_reopening_the_store(audio_harness) -> None:
    h = audio_harness(flac_seconds=2.0)
    payload, _job, _result = _completed(h)
    reopened = ProjectStore(ProjectRoot(h.project_path))
    asset = reopened.load(Asset, payload["asset_id"])
    run = reopened.load(GenerationRun, payload["run_id"])
    assert asset.license == ASSET_LICENSE and asset.generated is True
    assert hashlib.sha256(reopened._root.resolve(asset.file_path).read_bytes()).hexdigest() == asset.checksum
    assert run.status == "completed" and run.tool == TOOL


def test_persisted_generation_run_is_the_adapters_receipt(audio_harness) -> None:
    h = audio_harness(flac_seconds=2.0)
    payload, _job, result = _completed(h, seed=99, prompt="metal scrape", negative_prompt="voices")
    saved = h.env.store.load(GenerationRun, payload["run_id"])
    adapter_run = result.generation_run
    assert saved.run_id == payload["run_id"] and saved.status == "completed"
    assert (saved.tool, saved.tool_version) == (TOOL, adapter_run.tool_version)
    assert saved.seed == 99
    assert saved.invocation == adapter_run.invocation
    assert json.loads(saved.invocation)  # the graph, as JSON
    assert saved.settings == adapter_run.settings
    assert saved.output_paths == adapter_run.output_paths
    assert saved.output_hashes == adapter_run.output_hashes
    assert set(saved.output_paths) == set(saved.output_hashes)
    for name in RECEIPT_FILES:
        assert f"{result.run_dir}/attempt-0001/{name}" in saved.output_paths
    assert result.wav_path in saved.output_paths
    assert {"gpu_peak_used_mb", "gpu_baseline_mb", "wall_seconds", "generation_seconds"} <= set(saved.resource_metrics)
    for path, digest in saved.output_hashes.items():
        assert hashlib.sha256(h.env.root.resolve(path).read_bytes()).hexdigest() == digest


def test_the_run_and_the_asset_are_saved_together_or_not_at_all(audio_harness, monkeypatch) -> None:
    """The contract saves both in one store.command(); a failed Asset save must not leave a completed run."""
    h = audio_harness(flac_seconds=2.0)
    original = ProjectStore.save

    def failing_save(self, entity, *args, **kwargs):
        if isinstance(entity, Asset) and entity.asset_id.startswith("stable-audio-"):
            raise OSError("simulated Asset write failure")
        return original(self, entity, *args, **kwargs)

    monkeypatch.setattr(ProjectStore, "save", failing_save)
    payload, job = h.submit()
    assert job.state == "failed"
    _assert_no_asset(h.env.store, payload["run_id"])
    try:
        run = h.env.store.load(GenerationRun, payload["run_id"])
    except RecordNotFound:
        return
    assert run.status != "completed", "a completed receipt exists for a take that was never registered"


# ---------------------------------------------------------------------------------------
# Failure and cancel outcomes: one terminal receipt, no Asset
# ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["invalid_flac", "two_outputs", "no_outputs", "wrong_type"])
def test_failed_generation_records_one_failed_run_and_no_asset(audio_harness, mode: str) -> None:
    h = audio_harness(mode=mode, flac_seconds=2.0)
    payload, job = h.submit()
    assert job.state == "failed" and job.error_kind == JobErrorKind.CORRUPT_ARTIFACT.value
    _assert_no_asset(h.env.store, payload["run_id"])
    run = h.env.store.load(GenerationRun, payload["run_id"])
    assert run.status == "failed" and run.tool == TOOL
    assert not any(h.project_path.rglob("*.wav"))


def test_generation_is_never_retried(audio_harness) -> None:
    """A1.5: no automatic retries for GPU generation, even for a CUDA out-of-memory report."""
    h = audio_harness(mode="cuda_error")
    payload, job = h.submit()
    assert job.state == "failed"
    assert h.transport.prompt_count == 1, "the prompt was submitted again"
    assert len(h.popen.calls) == 1, "ComfyUI was launched again"
    assert h.env.store.load(GenerationRun, payload["run_id"]).status == "failed"
    _assert_no_asset(h.env.store, payload["run_id"])


def test_cancel_has_exactly_one_outcome(audio_harness) -> None:
    h = audio_harness(mode="hold")
    response = h.post()
    assert response.status_code == 202, response.text
    payload = response.json()
    assert h.transport.submitted.wait(10)
    h.env.runner.cancel("p1", payload["job_id"])
    job = h.env.runner.wait("p1", payload["job_id"])
    assert job.state == "cancelled"
    run = h.env.store.load(GenerationRun, payload["run_id"])
    assert run.status == "cancelled"
    _assert_no_asset(h.env.store, payload["run_id"])
    assert not any(h.project_path.rglob("*.wav"))
    assert len(h.captured["errors"]) == 1, "the adapter must report exactly one outcome for one cancel"


def test_terminal_persistence_is_idempotent_and_keeps_the_first_outcome(audio_harness) -> None:
    """ASSUMPTION: persist_stable_audio_terminal(store, job, request, *, status) mirrors persist_tts_terminal."""
    h = audio_harness(mode="invalid_flac")
    payload, job = h.submit()
    assert job.state == "failed"
    request = h.captured["request"].payload["request"]
    service = _service()
    again = service.persist_stable_audio_terminal(h.env.store, job, request, status="failed")
    assert again.run_id == payload["run_id"] and again.status == "failed"
    assert h.env.store.load(GenerationRun, payload["run_id"]).status == "failed"
    with pytest.raises(ValueError):
        service.persist_stable_audio_terminal(h.env.store, job, request, status="completed")


def test_final_wav_over_max_audio_bytes_is_never_registered(audio_harness) -> None:
    """A1.8: the service enforces upload.max_audio_bytes on the final WAV itself.

    One second passes the 1 s pre-check (about 265 KB); the fake model overshoots and returns
    4 s (about 1.06 MB), which register_asset would otherwise accept by substituting the size.
    """
    h = audio_harness(flac_seconds=4.0, max_audio_bytes=400_000)
    payload, job = h.submit(seconds=1.0)
    assert job.state == "failed", (job.state, job.error_kind)
    _assert_no_asset(h.env.store, payload["run_id"])
    assert not any(p.stat().st_size > 400_000 for p in h.project_path.rglob("*.wav")
                   if "assets" in p.relative_to(h.project_path).parts)


def test_existing_asset_id_is_refused_before_launch(audio_harness, monkeypatch) -> None:
    """A1.8: a colliding Asset id is rejected before any launch.

    The id is stable-audio-<run_id> and run ids are random, so uuid4 is made predictable and the
    first fifty ids it can yield are pre-registered.
    """
    h = audio_harness(flac_seconds=2.0)
    ids = [uuid.UUID(int=i + 1) for i in range(50)]
    for value in ids:
        relative = f"assets/audio/stable-audio-{value.hex}/take.wav"
        data = b"RIFF" + (36).to_bytes(4, "little") + b"WAVEfmt " + (16).to_bytes(4, "little") \
            + (1).to_bytes(2, "little") + (1).to_bytes(2, "little") + (8000).to_bytes(4, "little") \
            + (16000).to_bytes(4, "little") + (2).to_bytes(2, "little") + (16).to_bytes(2, "little") \
            + b"data" + (0).to_bytes(4, "little")
        h.env.root.write_bytes(relative, data)
        h.env.store.save(Asset(asset_id=f"stable-audio-{value.hex}", type="audio", generated=True,
                               file_path=relative, checksum=hashlib.sha256(data).hexdigest(),
                               license="x", reuse_scope="project"), expected_version=0)
    sequence = iter(ids)
    monkeypatch.setattr(uuid, "uuid4", lambda: next(sequence))
    response = h.post()
    assert response.status_code in {409, 422}, (response.status_code, response.text)
    assert not h.launched() and not h.prompts()


# ---------------------------------------------------------------------------------------
# Credits: a deliberate publication blocker
# ---------------------------------------------------------------------------------------


def test_credits_list_generated_stable_audio_as_a_publication_blocker(tmp_path: Path) -> None:
    """Section 5: clearing generated audio for publication is a creator decision, not code."""
    from orchestrator.domain.entities import CameraProfile, Episode, Project
    from orchestrator.service.credits import collect_episode_credits
    from tests.service.test_episode_credits import _make_built_scene, _register

    (tmp_path / "credits").mkdir()
    store = ProjectStore(ProjectRoot(tmp_path / "credits"))
    store.save(Project(project_id="p1", title="credit fixture", output_profile="dvr-2005"), expected_version=0)
    store.save(Episode(episode_id="ep1", project_id="p1", number=1, duration_target_sec=10,
                       shot_ids=["shot1"]), expected_version=0)
    store.create(CameraProfile(camera_id="cam1", profile_name="Credit test camera", camera_mode="cctv"))
    _register(store, "used-by", license_name="CC-BY-4.0", provider="sketchfab",
              attribution="Creator Name, Model Title; licensed CC BY 4.0")
    _register(store, "used-cc0", license_name="CC0-1.0", provider="polyhaven", attribution="Poly Haven")
    audio = b"RIFF" + (36).to_bytes(4, "little") + b"WAVEfmt " + (16).to_bytes(4, "little") \
        + (1).to_bytes(2, "little") + (2).to_bytes(2, "little") + (44100).to_bytes(4, "little") \
        + (264600).to_bytes(4, "little") + (6).to_bytes(2, "little") + (24).to_bytes(2, "little") \
        + b"data" + (0).to_bytes(4, "little")
    relative = "assets/audio/stable-audio-abc/take.wav"
    store._root.write_bytes(relative, audio)
    store.save(Asset(asset_id="stable-audio-abc", type="audio", generated=True, provider=PROVIDER,
                     license=ASSET_LICENSE, model_or_voice_license=MODEL_LICENSE, file_path=relative,
                     checksum=hashlib.sha256(audio).hexdigest(), reuse_scope="project"), expected_version=0)
    store.create(Shot(shot_id="shot1", episode_id="ep1", camera_profile="cam1", duration_sec=4,
                      degrade_seed=1, asset_ids=["used-by", "used-cc0"], audio_refs=["stable-audio-abc"]))
    _make_built_scene(store)

    credits = collect_episode_credits(store, episode_id="ep1")
    blockers = credits["publication_blockers"]
    assert any("stable-audio-abc" in blocker and ASSET_LICENSE in blocker for blocker in blockers), blockers
