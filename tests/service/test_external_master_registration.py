"""Independent external master contract tests; no renderer or GPU is invoked."""
from __future__ import annotations

import hashlib
import os
import shutil
import subprocess

import pytest
from pydantic import ValidationError

from orchestrator.domain.entities import Episode, Project, Shot, ShotOutputKind
from orchestrator.platform.containment import ContainmentError, ProjectRoot
from orchestrator.platform.errors import JobError
from orchestrator.store.json_store import ProjectStore, RecordNotFound, VersionConflict


def digest(data):
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def source(tmp_path):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or not shutil.which("ffprobe"):
        pytest.skip("real ffmpeg and ffprobe required")
    root = ProjectRoot(tmp_path)
    store = ProjectStore(root)
    store.save(Project(project_id="p1", title="External master contract", output_profile="dvr-2005"), expected_version=0)
    store.save(Episode(episode_id="ep1", project_id="p1", number=1, duration_target_sec=30), expected_version=0)
    shot = Shot(shot_id="s1", episode_id="ep1", camera_profile="cam1", duration_sec=1)
    store.create(shot)
    # Separate the current Shot mutation token from both content and output tokens.
    store.update(shot.model_copy(update={"approval_notes": "lifecycle edit"}), expected_version=1)
    video = subprocess.run([ffmpeg, "-v", "error", "-f", "lavfi", "-i",
        "color=c=black:s=64x48:r=24", "-t", "1", "-c:v", "mpeg4",
        "-f", "matroska", "pipe:1"], capture_output=True, check=True).stdout
    root.write_bytes("incoming/master.mkv", video)
    root.write_bytes("incoming/source.blend", b"BLENDER-v305fixture")
    return root, store, ffmpeg


def fields(source, **changes):
    root, _, _ = source
    result = dict(expected_version=0, shot_version=1, video_path="incoming/master.mkv",
        video_sha256=digest(root.read_bytes("incoming/master.mkv")),
        source_scene_path="incoming/source.blend",
        source_scene_sha256=digest(root.read_bytes("incoming/source.blend")),
        blender_version="5.2.0", rights_basis="Creator owns the scene and footage")
    result.update(changes)
    return result


def register(source, **changes):
    from orchestrator.service.master_import import MasterImportBody, register_external_master
    _, store, ffmpeg = source
    return register_external_master(store, episode_id="ep1", shot_id="s1",
        body=MasterImportBody(**fields(source, **changes)), ffmpeg_exe=ffmpeg)


def test_frozen_master_receipt_preserves_shot_and_composes_h3(source):
    from orchestrator.service.minimax_h3 import H3GenerateBody, compose_h3_request
    root, store, _ = source
    before, shot_token = store.load_with_version(Shot, "s1", episode_id="ep1")
    original_video = root.read_bytes("incoming/master.mkv")
    original_scene = root.read_bytes("incoming/source.blend")
    receipt, token = register(source)
    assert token == 1
    assert receipt.kind == ShotOutputKind.MASTER
    assert receipt.record_version == 1
    assert receipt.engine_id == "blender-external"
    assert receipt.engine_build == "5.2.0"
    assert receipt.relative_path == f"generated/imported-masters/{receipt.output_id}/master.mkv"
    assert receipt.content_sha256 == digest(original_video)
    metadata = receipt.external_master
    if hasattr(metadata, "model_dump"):
        metadata = metadata.model_dump()
    assert metadata["source_scene_path"] == f"generated/imported-masters/{receipt.output_id}/source.blend"
    assert metadata["source_scene_sha256"] == digest(original_scene)
    assert metadata["rights_basis"] == fields(source)["rights_basis"]
    assert (metadata["width"], metadata["height"]) == (64, 48)
    numerator, denominator = map(int, metadata["frame_rate"].split("/"))
    assert numerator / denominator == 24
    assert metadata["duration_sec"] == pytest.approx(1, abs=.1)
    assert metadata.get("frame_count") is None or metadata["frame_count"] == 24
    assert store.load_with_version(Shot, "s1", episode_id="ep1") == (before, shot_token)
    root.write_bytes("incoming/master.mkv", b"later source edit")
    root.write_bytes("incoming/source.blend", b"later scene edit")
    assert root.read_bytes(receipt.relative_path) == original_video
    assert root.read_bytes(metadata["source_scene_path"]) == original_scene
    request = compose_h3_request(store, episode_id="ep1", shot_id="s1", run_id="import-binding",
        body=H3GenerateBody(expected_version=shot_token, shot_version=1,
            video_path=receipt.relative_path, prompt="Quiet corridor"))
    assert request.source_output_id == receipt.output_id
    assert request.source_sha256 == receipt.content_sha256


def test_output_ledger_is_fenced_and_imports_have_unique_paths(source):
    first, token = register(source)
    retained_before = retained_files(source[0])
    with pytest.raises(VersionConflict):
        register(source)
    assert retained_files(source[0]) == retained_before
    second, next_token = register(source, expected_version=token)
    assert next_token == token + 1
    assert second.output_id != first.output_id
    assert second.relative_path != first.relative_path


@pytest.mark.parametrize("changes", [
    {"video_sha256": "0" * 64},
    {"source_scene_sha256": "0" * 64},
    {"video_path": "../outside.mkv"},
    {"video_path": "C:/outside.mkv"},
    {"video_path": "ReFeReNcEs/master.mkv"},
    {"source_scene_path": "REFERENCES/source.blend"},
])
def test_invalid_binding_is_rejected(source, changes):
    root, _, _ = source
    root.write_bytes("ReFeReNcEs/master.mkv", root.read_bytes("incoming/master.mkv"))
    root.write_bytes("REFERENCES/source.blend", root.read_bytes("incoming/source.blend"))
    retained_before = retained_files(root)
    with pytest.raises((ValueError, ContainmentError, JobError, FileNotFoundError)):
        register(source, **changes)
    assert retained_files(root) == retained_before


def test_invalid_video_is_rejected_even_with_matching_hash(source):
    root, _, _ = source
    root.write_bytes("incoming/master.mkv", b"not a media container")
    retained_before = retained_files(root)
    with pytest.raises((ValueError, JobError)):
        register(source)
    assert retained_files(root) == retained_before


@pytest.mark.parametrize("changes", [
    {"expected_version": -1}, {"expected_version": "0"},
    {"shot_version": 0}, {"shot_version": True}, {"unexpected": "field"},
])
def test_request_is_strict(source, changes):
    from orchestrator.service.master_import import MasterImportBody
    with pytest.raises(ValidationError):
        MasterImportBody(**fields(source, **changes))


def retained_files(root):
    directory = root.resolve("generated/imported-masters")
    return {p.relative_to(root.path).as_posix(): p.read_bytes()
            for p in directory.rglob("*") if p.is_file()}


def test_missing_historical_shot_raises_record_not_found_without_retaining_files(source):
    root, _, _ = source
    retained_before = retained_files(root)
    with pytest.raises(RecordNotFound):
        register(source, shot_version=99)
    assert retained_files(root) == retained_before


@pytest.mark.parametrize("field,filename", [
    ("video_path", "master.mkv"), ("source_scene_path", "source.blend"),
])
def test_symlink_alias_into_references_is_rejected_without_retaining_files(source, field, filename):
    root, _, _ = source
    root.write_bytes(f"references/{filename}", root.read_bytes(f"incoming/{filename}"))
    alias = root.resolve("innocent-alias")
    try:
        alias.symlink_to(root.resolve("references"), target_is_directory=True)
    except (OSError, NotImplementedError) as exc:
        if os.name != "nt":
            pytest.skip(f"directory symlinks unavailable: {exc}")
        # Both absolute paths were resolved by ProjectRoot; this only creates an
        # internal directory alias and never moves or deletes source content.
        linked = subprocess.run(["cmd", "/c", "mklink", "/J", str(alias),
            str(root.resolve("references"))], capture_output=True)
        if linked.returncode:
            pytest.skip(f"directory symlink and junction unavailable: {exc}")
    try:
        retained_before = retained_files(root)
        with pytest.raises((ValueError, ContainmentError, JobError)):
            register(source, **{field: f"innocent-alias/{filename}"})
        assert retained_files(root) == retained_before
    finally:
        # rmdir removes only the alias, never traversing the reference directory.
        alias.rmdir() if os.name == "nt" else alias.unlink()


def test_committed_append_followed_by_error_preserves_receipt_and_retained_files(source, monkeypatch):
    root, store, _ = source
    original_video = root.read_bytes("incoming/master.mkv")
    original_scene = root.read_bytes("incoming/source.blend")
    real_append = store.append_shot_output
    committed = []

    def commit_then_raise(receipt, *, expected_version):
        result = real_append(receipt, expected_version=expected_version)
        committed.append(receipt)
        raise OSError("simulated failure after durable output append")

    monkeypatch.setattr(store, "append_shot_output", commit_then_raise)
    with pytest.raises(OSError, match="after durable output append"):
        register(source)
    assert len(committed) == 1
    receipt = committed[0]
    assert root.read_bytes(receipt.relative_path) == original_video
    metadata = receipt.external_master
    if hasattr(metadata, "model_dump"):
        metadata = metadata.model_dump()
    assert root.read_bytes(metadata["source_scene_path"]) == original_scene
    # Use the public source composer to establish that the durable receipt remains
    # discoverable and hash-valid after the caller observes the post-commit error.
    from orchestrator.service.minimax_h3 import H3GenerateBody, compose_h3_request
    _, token = store.load_with_version(Shot, "s1", episode_id="ep1")
    request = compose_h3_request(store, episode_id="ep1", shot_id="s1", run_id="post-commit",
        body=H3GenerateBody(expected_version=token, shot_version=1,
            video_path=receipt.relative_path, prompt="Quiet corridor"))
    assert request.source_output_id == receipt.output_id
    assert request.source_sha256 == digest(original_video)
