"""Audit batch 2 finding J1 (store temp files in strict ledgers), from the brief only."""

from __future__ import annotations

import hashlib
import uuid
from pathlib import Path

import pytest

from orchestrator.domain.entities import Episode, Project, Shot, ShotOutput, ShotOutputKind
from orchestrator.platform.containment import ProjectRoot
from orchestrator.platform.errors import JobError
from orchestrator.store.json_store import ProjectStore


@pytest.fixture
def project(tmp_path: Path):
    root = ProjectRoot(tmp_path)
    store = ProjectStore(root)
    store.save(Project(project_id="project-1", title="T", output_profile="dvr-2005"), expected_version=0)
    store.save(Episode(episode_id="episode-1", project_id="project-1", number=1,
                       duration_target_sec=10), expected_version=0)
    store.create(Shot(shot_id="shot-1", episode_id="episode-1", duration_sec=2, camera_profile="dvr-2005"))
    return root, store


def _append(root: ProjectRoot, store: ProjectStore, output_id: str, expected: int) -> None:
    payload = output_id.encode()
    relative = f"runs/{output_id}.mp4"
    root.write_bytes(relative, payload)
    store.append_shot_output(
        ShotOutput(
            output_id=output_id, episode_id="episode-1", shot_id="shot-1", record_version=1,
            kind=ShotOutputKind.MASTER, relative_path=relative,
            content_sha256=hashlib.sha256(payload).hexdigest(),
            engine_id="BLENDER_EEVEE", engine_build="b",
        ),
        expected_version=expected,
    )


LEDGER = "episodes/episode-1/shots/shot-1/outputs"


def _leftover(root: ProjectRoot, name: str) -> Path:
    path = root.path / LEDGER / name
    path.write_text("{ torn", encoding="utf-8")
    return path


def test_j1_listing_tolerates_and_removes_the_stores_own_temp_file(project) -> None:
    root, store = project
    _append(root, store, "a", 0)
    tmp = _leftover(root, f"o00000002-b.json.{uuid.uuid4().hex}.tmp")

    outputs = store.list_shot_outputs("shot-1", episode_id="episode-1")

    assert [o.output_id for o in outputs] == ["a"]
    assert not tmp.exists()


def test_j1_append_still_works_after_a_killed_write(project) -> None:
    root, store = project
    _append(root, store, "a", 0)
    _leftover(root, f"o00000002-b.json.{uuid.uuid4().hex}.tmp")
    _append(root, store, "b", 1)
    assert [o.output_id for o in store.list_shot_outputs("shot-1", episode_id="episode-1")] == ["a", "b"]


@pytest.mark.parametrize("name", [
    "notes.txt",
    "o00000002-b.json.tmp",                       # no hex token
    "o00000002-b.json.XYZ.tmp",                   # non-hex token
    f"o00000002-b.json.{'a' * 31}.tmp",           # wrong token length
    f"stray.json.{'a' * 32}.tmp",                 # not a ledger-record temp name
])
def test_j1_other_stray_files_are_still_rejected_and_kept(project, name: str) -> None:
    root, store = project
    _append(root, store, "a", 0)
    stray = _leftover(root, name)
    with pytest.raises(JobError):
        store.list_shot_outputs("shot-1", episode_id="episode-1")
    assert stray.exists()


def test_j1_cleanup_removes_store_temp_files_but_not_other_files(project) -> None:
    root, store = project
    _append(root, store, "a", 0)
    tmp = root.path / "episodes" / "episode-1" / f"episode.json.{uuid.uuid4().hex}.tmp"
    keep = root.path / "episodes" / "episode-1" / "episode.json.tmp"
    tmp.write_text("x", encoding="utf-8")
    keep.write_text("x", encoding="utf-8")

    store.cleanup_stale_temp_files()

    assert not tmp.exists()
    assert keep.exists(), "only the exact store temp naming pattern may be removed"
    assert (root.path / "episodes" / "episode-1" / "episode.json").exists()
