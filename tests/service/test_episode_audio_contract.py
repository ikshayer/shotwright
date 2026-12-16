"""Independent episode-audio regressions for the Step 5 contract.

The tests use persisted project manifests and the normal assembly service. Real
FFmpeg tests measure delivered bytes independently of the encoder's own checks.
"""

from __future__ import annotations

import array
import hashlib
import io
import json
import math
import re
import shutil
import subprocess
import uuid
import wave
from pathlib import Path
from typing import Any

import pytest

from orchestrator.adapters.blender.scene import RenderRequest, build_scene_plan
from orchestrator.adapters.timeline.runner import TimelineAssembler
from orchestrator.domain.entities import (
    Asset,
    CameraProfile,
    Episode,
    PostProfile,
    PostProfileEncode,
    Project,
    Shot,
    ShotOutput,
    ShotOutputKind,
    Timeline,
    TimelineEntry,
)
from orchestrator.jobs.process import CpuProcessSupervisor
from orchestrator.platform.containment import ProjectRoot
from orchestrator.platform.errors import JobError
from orchestrator.platform.settings import Settings
from orchestrator.service.compose import derive_postprofile_spec_for_shot, postprofile_spec_sha256
from orchestrator.service.timeline import assemble_episode, compose_timeline, validate_cut_input_manifest
from orchestrator.store.json_store import ProjectStore
from tests.service.test_timeline_assembly_contract import _approve_fixture_shot, _fixture
from tests.location_support import primitive_scene, structure_binding

FFMPEG = shutil.which("ffmpeg")
FFPROBE = shutil.which("ffprobe")
needs_ffmpeg = pytest.mark.skipif(
    FFMPEG is None or FFPROBE is None,
    reason="real ffmpeg and ffprobe are required for delivered audio measurements",
)
EPISODE = "audio-episode"


@pytest.fixture
def tmp_path() -> Path:
    relative = f"_work/episode-audio-tests/{uuid.uuid4().hex}"
    return ProjectRoot(Path.cwd()).make_dir(relative)


def _wav(*, seconds: float = 3.0, frequency: float = 440.0) -> bytes:
    samples = array.array("h")
    for index in range(round(22050 * seconds)):
        sample = round(3000 * math.sin(2 * math.pi * frequency * index / 22050))
        samples.extend((sample, sample))
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as output:
        output.setnchannels(2)
        output.setsampwidth(2)
        output.setframerate(22050)
        output.writeframes(samples.tobytes())
    return buffer.getvalue()


def _register(
    store: ProjectStore,
    root: ProjectRoot,
    asset_id: str,
    *,
    path: str | None = None,
    payload: bytes | None = None,
    **changes: Any,
) -> str:
    relative = path or f"assets/audio/{asset_id}.wav"
    data = payload if payload is not None else _wav()
    root.write_bytes(relative, data)
    values = {
        "asset_id": asset_id,
        "type": "audio",
        "generated": True,
        "license": "CC0-1.0",
        "reuse_scope": "project",
        "file_path": relative,
        "checksum": hashlib.sha256(data).hexdigest(),
    }
    store.save(Asset(**(values | changes)), expected_version=0)
    return relative


class _MustNotEncode:
    def run(self, **kwargs: Any) -> Any:
        raise AssertionError("invalid audio reached the encoder")


def _assemble_rejected(fixture: dict[str, Any], tracks: list[str]) -> None:
    store = fixture["store"]
    timeline = compose_timeline(store, episode_id="episode-1", audio_tracks=tracks)
    assemble_episode(
        store, _MustNotEncode(), episode_id="episode-1", timeline=timeline,
        output_id="refused-audio",
    )


def test_composition_preserves_explicit_audio_order_and_legacy_default(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path)
    first = _register(fixture["store"], fixture["root"], "ambience")
    second = _register(fixture["store"], fixture["root"], "narration")
    ordered = compose_timeline(
        fixture["store"], episode_id="episode-1", audio_tracks=[second, first],
    )
    assert ordered.audio_tracks == [second, first], (
        f"composition lost the declared stem ordering: {ordered.audio_tracks!r}"
    )
    assert compose_timeline(fixture["store"], episode_id="episode-1").audio_tracks == [], (
        "omitting audio_tracks changed the historical video-only timeline"
    )


@pytest.mark.parametrize("case", [
    "unregistered", "reference", "unlicensed", "restricted", "non_audio", "changed",
    "ambiguous", "missing",
])
def test_invalid_audio_refuses_before_encode(tmp_path: Path, case: str) -> None:
    fixture = _fixture(tmp_path)
    store, root = fixture["store"], fixture["root"]
    changes = {
        "reference": {"type": "reference"},
        "unlicensed": {"license": "unknown"},
        "restricted": {"reuse_scope": "internal evaluation only"},
        "non_audio": {"type": "texture"},
    }.get(case, {})
    relative = _register(store, root, "bad-stem", **changes)
    if case == "unregistered":
        relative = "assets/audio/unregistered.wav"
        root.write_bytes(relative, _wav())
    elif case == "changed":
        root.write_bytes(relative, _wav(frequency=880))
    elif case == "ambiguous":
        asset = store.load(Asset, "bad-stem")
        store.save(asset.model_copy(update={"asset_id": "duplicate"}), expected_version=0)
    elif case == "missing":
        # An explicitly named absent source must fail even if another registered stem exists.
        relative = "assets/audio/missing.wav"
    with pytest.raises(JobError) as caught:
        _assemble_rejected(fixture, [relative])
    assert any(word in str(caught.value).lower() for word in ("audio", "stem", "asset")), (
        f"audio refusal did not identify the offending input: {caught.value}"
    )


def _run(argv: list[str]) -> subprocess.CompletedProcess[bytes]:
    completed = subprocess.run(argv, capture_output=True, check=False, timeout=90)
    assert completed.returncode == 0, (
        f"{argv[0]} failed: {completed.stderr.decode('utf-8', 'replace')[-2000:]}"
    )
    return completed


def _real_project(directory: Path) -> tuple[ProjectStore, ProjectRoot, Settings]:
    assert FFMPEG is not None
    root = ProjectRoot(directory)
    store = ProjectStore(root)
    store.save(Project(project_id="audio-project", title="Episode audio", output_profile="delivery"),
               expected_version=0)
    store.save(Episode(
        episode_id=EPISODE, project_id="audio-project", number=1,
        duration_target_sec=6, shot_ids=["s1"],
    ), expected_version=0)
    profile = PostProfile(
        name="delivery", semver="1.0.0",
        encode=PostProfileEncode(preset="ultrafast", crf=24,
                                 pix_fmt="yuv420p", threads=1),
    )
    store.save(profile, expected_version=0)
    camera = CameraProfile(
        camera_id="camera", profile_name="Audio fixture camera", fps=12,
        storage_resolution=(64, 48), display_aspect_ratio="4:3", camera_mode="cctv",
    )
    store.create(camera)
    shot = Shot(
        shot_id="s1", episode_id=EPISODE, camera_profile="camera",
        post_profile="delivery", duration_sec=6,
    )
    store.create(shot)
    shot = _approve_fixture_shot(store, shot)
    request = RenderRequest(
        shot_id="s1", shot_version=1, run_id="scene-audio", degrade_seed=shot.degrade_seed,
        duration_sec=6, camera_profile=camera, scene=primitive_scene(),
        location_structure=structure_binding(),
    )
    scene_path = "scenes/s1/v0001/audio-fixture/scene.json"
    scene = json.dumps({"schema_version": 1, "plan": build_scene_plan(request)},
                       sort_keys=True).encode()
    root.write_bytes(scene_path, scene)
    store.append_shot_output(ShotOutput(
        output_id="scene-s1", episode_id=EPISODE, shot_id="s1", record_version=1,
        kind=ShotOutputKind.SCENE, relative_path=scene_path,
        content_sha256=hashlib.sha256(scene).hexdigest(),
    ), expected_version=0)
    clip = _run([
        FFMPEG, "-hide_banner", "-v", "error", "-f", "lavfi", "-i",
        "color=c=black:s=64x48:r=12:d=6", "-an", "-c:v", "libx264",
        "-preset", "ultrafast", "-threads", "1", "-pix_fmt", "yuv420p",
        "-movflags", "frag_keyframe+empty_moov", "-f", "mp4", "pipe:1",
    ]).stdout
    relative = "post/s1/v0001/degraded.mp4"
    root.write_bytes(relative, clip)
    spec = derive_postprofile_spec_for_shot(store, shot)[2]
    store.append_shot_output(ShotOutput(
        output_id="delivered-s1", episode_id=EPISODE, shot_id="s1", record_version=1,
        kind=ShotOutputKind.DEGRADED, relative_path=relative,
        content_sha256=hashlib.sha256(clip).hexdigest(), profile_semver="1.0.0",
        filter_graph_hash="a" * 64, pinned_binaries={"ffmpeg": "8.1.1"},
        postprofile_spec_sha256=postprofile_spec_sha256(spec),
        frame_count=72, output_fps=12,
    ), expected_version=1)
    settings = Settings(project_root=directory)
    return store, root, settings


def _encode(store: ProjectStore, root: ProjectRoot, settings: Settings, tracks: list[str],
            *, output_id: str = "audio-cut") -> Any:
    timeline = compose_timeline(store, episode_id=EPISODE, audio_tracks=tracks)
    # The final pause exercises picture duration beyond the last source clip.
    timeline = timeline.model_copy(update={
        "entries": [*timeline.entries, TimelineEntry(type="pause", start_sec=6, duration_sec=1)],
    })
    encoder = TimelineAssembler(
        root, settings, CpuProcessSupervisor(), ffprobe_exe=Path(FFPROBE or "ffprobe"),
    )
    return assemble_episode(
        store, encoder, episode_id=EPISODE, timeline=timeline,
        output_id=output_id, budget_seconds=90,
    )


@needs_ffmpeg
def test_real_mix_retains_both_stems_and_meets_delivery_targets(tmp_path: Path) -> None:
    assert FFMPEG is not None and FFPROBE is not None
    store, root, settings = _real_project(tmp_path)
    tracks = [
        _register(store, root, "ambience", payload=_wav(seconds=10, frequency=220)),
        _register(store, root, "effect", payload=_wav(seconds=2, frequency=1000)),
    ]
    receipt = _encode(store, root, settings, tracks)
    output = root.resolve(receipt.relative_path)
    probe = json.loads(_run([
        FFPROBE, "-v", "error", "-show_streams", "-show_format", "-of", "json", str(output),
    ]).stdout)
    audio = next(stream for stream in probe["streams"] if stream["codec_type"] == "audio")
    video = next(stream for stream in probe["streams"] if stream["codec_type"] == "video")
    assert int(audio["sample_rate"]) == 48000 and audio["channels"] == 1, (
        f"delivered audio is not mono at 48 kHz: {audio}"
    )
    assert abs(float(audio["duration"]) - float(video["duration"])) <= 0.04, (
        f"A/V duration mismatch exceeds 40 ms: audio={audio}, video={video}"
    )
    assert abs(float(video["duration"]) - 7.0) <= 1 / 12, (
        f"audio changed the seven-second picture timeline: {video}"
    )
    measured = _run([
        FFMPEG, "-hide_banner", "-i", str(output), "-vn", "-af",
        "loudnorm=I=-18:TP=-1:LRA=11:print_format=json", "-f", "null", "-",
    ]).stderr.decode("utf-8", "replace")
    blocks = re.findall(r"\{[^{}]*\}", measured, flags=re.DOTALL)
    assert blocks, f"independent loudness measurement returned no JSON: {measured}"
    loudness = json.loads(blocks[-1])
    assert abs(float(loudness["input_i"]) + 18) <= 0.5, loudness
    assert float(loudness["input_tp"]) <= -1.0, loudness
    pcm = _run([
        FFMPEG, "-hide_banner", "-v", "error", "-i", str(output), "-t", "1",
        "-vn", "-ac", "1", "-ar", "48000", "-f", "s16le", "pipe:1",
    ]).stdout
    samples = array.array("h")
    samples.frombytes(pcm)
    energy = {
        frequency: abs(sum(sample * complex(
            math.cos(2 * math.pi * frequency * index / 48000),
            math.sin(2 * math.pi * frequency * index / 48000),
        ) for index, sample in enumerate(samples))) / len(samples)
        for frequency in (220, 1000)
    }
    assert min(energy.values()) > 100, f"a declared stem disappeared from the mix: {energy}"
    assert hashlib.sha256(output.read_bytes()).hexdigest() == receipt.content_sha256


@needs_ffmpeg
def test_cut_binding_rejects_stem_tampering_after_encode(tmp_path: Path) -> None:
    store, root, settings = _real_project(tmp_path)
    relative = _register(store, root, "ambience", payload=_wav(seconds=7, frequency=330))
    receipt = _encode(store, root, settings, [relative])
    timeline = store.load(Timeline, EPISODE)
    validate_cut_input_manifest(store, receipt, timeline)
    root.write_bytes(relative, _wav(seconds=7, frequency=660))
    with pytest.raises(JobError):
        validate_cut_input_manifest(store, receipt, timeline)


@needs_ffmpeg
def test_video_only_cut_remains_valid_with_existing_manifest_contract(tmp_path: Path) -> None:
    assert FFPROBE is not None
    store, root, settings = _real_project(tmp_path)
    receipt = _encode(store, root, settings, [], output_id="silent-cut")
    timeline = store.load(Timeline, EPISODE)
    validate_cut_input_manifest(store, receipt, timeline)
    probe = json.loads(_run([
        FFPROBE, "-v", "error", "-show_streams", "-of", "json",
        str(root.resolve(receipt.relative_path)),
    ]).stdout)
    assert all(stream["codec_type"] != "audio" for stream in probe["streams"]), (
        f"an omitted audio_tracks list unexpectedly added an audio stream: {probe}"
    )
