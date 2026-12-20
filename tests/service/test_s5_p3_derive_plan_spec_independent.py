"""S5 patch 3 item 4: derive_script_scene_plan defaults new Shots to version 0, but still
demands the current version of Shots that already exist.

Written from the patch spec only.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from orchestrator.domain.entities import (
    Beat, BeatSceneDirection, CameraProfile, Episode, Location, Project, Script, Shot,
)
from orchestrator.platform.containment import ProjectRoot
from orchestrator.platform.errors import JobError
from orchestrator.service.script_authoring import derive_script_scene_plan
from orchestrator.store.json_store import ProjectStore, VersionConflict
from tests.location_support import make_location


def _store(tmp_path: Path) -> ProjectStore:
    path = tmp_path / "project"
    path.mkdir()
    store = ProjectStore(ProjectRoot(path))
    store.save(Project(project_id="p1", title="derive", output_profile="dvr-2005"), expected_version=0)
    store.save(Episode(episode_id="ep1", project_id="p1", number=1, duration_target_sec=8),
               expected_version=0)
    store.create(CameraProfile(camera_id="cam1", profile_name="Fixture CCTV", camera_mode="cctv"))
    direction = BeatSceneDirection(
        location_id="room1", camera_profile="cam1", framing="wide", event_sec=2,
    )
    beats = [
        Beat(beat_id=f"b{n}", target_sec=4, subtlety=2, scene_direction=direction,
             narration_text="The night clerk notices a shape.")
        for n in (1, 2)
    ]
    store.create(Script(
        script_id="script1", episode_id="ep1", logline="A quiet room", beats=beats,
        beat_to_shot={"b1": "shot1", "b2": "shot2"}, scenes=[make_location(location_id="room1")],
    ))
    return store


def _derive(store: ProjectStore, shot_versions: dict[str, int], *, location_versions=None):
    return derive_script_scene_plan(
        store, episode_id="ep1", script_id="script1", expected_version=1,
        expected_episode_version=store.load_with_version(Episode, "ep1")[1],
        expected_shot_versions=shot_versions,
        expected_location_versions={"room1": 0} if location_versions is None else location_versions,
    )


def _snapshot(store: ProjectStore) -> dict[str, bytes]:
    return {
        path.relative_to(store._root.path).as_posix(): path.read_bytes()
        for path in store._root.path.rglob("*") if path.is_file()
    }


def test_new_shot_ids_may_be_omitted_from_expected_shot_versions(tmp_path) -> None:
    store = _store(tmp_path)
    result = _derive(store, {})
    assert result["conflicts"] == []
    assert store.load(Shot, "shot1", episode_id="ep1").version == 1
    assert store.load(Shot, "shot2", episode_id="ep1").version == 1


def test_explicit_zero_for_new_shots_still_works(tmp_path) -> None:
    store = _store(tmp_path)
    _derive(store, {"shot1": 0, "shot2": 0})
    assert store.load(Shot, "shot1", episode_id="ep1").version == 1


def test_a_partial_map_covers_only_the_new_shots_that_it_omits(tmp_path) -> None:
    store = _store(tmp_path)
    _derive(store, {"shot1": 0})
    assert store.load(Shot, "shot2", episode_id="ep1")


def test_an_existing_shot_still_requires_its_version(tmp_path) -> None:
    store = _store(tmp_path)
    _derive(store, {})
    before = _snapshot(store)
    location_version = store.load_with_version(Location, "room1")[1]

    with pytest.raises((JobError, VersionConflict)):
        _derive(store, {}, location_versions={"room1": location_version})
    assert _snapshot(store) == before


def test_a_stale_version_for_an_existing_shot_is_refused_without_writing(tmp_path) -> None:
    store = _store(tmp_path)
    _derive(store, {})
    location_version = store.load_with_version(Location, "room1")[1]
    shot1_version = store.load_with_version(Shot, "shot1", episode_id="ep1")[1]
    before = _snapshot(store)

    with pytest.raises((JobError, VersionConflict)):
        _derive(
            store, {"shot1": shot1_version + 5, "shot2": store.load_with_version(Shot, "shot2", episode_id="ep1")[1]},
            location_versions={"room1": location_version},
        )
    with pytest.raises((JobError, VersionConflict)):
        _derive(store, {"shot1": 0}, location_versions={"room1": location_version})
    assert _snapshot(store) == before


def test_a_shot_id_outside_the_mapped_set_is_still_refused(tmp_path) -> None:
    store = _store(tmp_path)
    before = _snapshot(store)
    with pytest.raises(JobError):
        _derive(store, {"unmapped": 0})
    assert _snapshot(store) == before
