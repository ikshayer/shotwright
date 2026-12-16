from __future__ import annotations

from datetime import UTC, datetime

from pathlib import Path

import pytest

from orchestrator.domain.base import FramingStatus, ShotStatus
from orchestrator.domain.entities import (
    Beat, BeatSceneDirection, CameraProfile, Episode, Location, Project, Review, Script, Shot,
)
from orchestrator.platform.containment import ProjectRoot
from orchestrator.platform.errors import JobError, JobErrorKind
from orchestrator.service.approval import approve_shot
from orchestrator.service.dependencies import create_location, revise_location
from orchestrator.service.script_authoring import derive_script_scene_plan
from orchestrator.store.json_store import ProjectStore


def _store(path: Path) -> ProjectStore:
    path.mkdir(parents=True, exist_ok=True)
    store = ProjectStore(ProjectRoot(path))
    store.save(Project(project_id="project-1", title="Location contract fixture", output_profile="dvr-2005"), expected_version=0)
    for episode_id, number in (("episode-1", 1), ("episode-2", 2)):
        store.save(Episode(
            episode_id=episode_id, project_id="project-1", number=number, duration_target_sec=20,
        ), expected_version=0)
    store.create(CameraProfile(camera_id="camera-1", profile_name="Contract camera", camera_mode="cctv"))
    return store


def _blueprint(location_id: str) -> Location:
    return Location(
        location_id=location_id,
        build_script="# origin: doorway threshold at floor level\nimport bpy\n",
        structure_asset_ids=[],
    )


def _script(*, script_id: str, location_id: str, scene_entry, episode_id: str = "episode-1") -> Script:
    beat = Beat(
        beat_id="beat-1",
        target_sec=5,
        subtlety=2,
        scene_direction=BeatSceneDirection(
            location_id=location_id,
            camera_profile="camera-1",
            framing="wide",
        ),
    )
    return Script(
        script_id=script_id,
        episode_id=episode_id,
        logline="A figure waits beyond the doorway.",
        beats=[beat],
        beat_to_shot={"beat-1": "shot-1"},
        scenes=[scene_entry],
    )


def _derive(store: ProjectStore, script: Script, *, location_versions: dict[str, int]):
    return derive_script_scene_plan(
        store,
        episode_id=script.episode_id,
        script_id=script.script_id,
        expected_version=1,
        expected_episode_version=store.load_with_version(Episode, script.episode_id)[1],
        expected_shot_versions={"shot-1": 0},
        expected_location_versions=location_versions,
    )


def test_derivation_creates_blueprint_owned_by_its_script(tmp_path: Path) -> None:
    store = _store(tmp_path / "project")
    script = _script(script_id="script-owner", location_id="yard", scene_entry=_blueprint("yard"))
    store.create(script)

    result = _derive(store, script, location_versions={"yard": 0})
    location, token = store.load_with_version(Location, "yard")

    assert (location.owner_script_id, token) == ("script-owner", 1), (
        "derived blueprint did not create a version-1 Script-owned Location; "
        f"observed owner={location.owner_script_id!r}, token={token}"
    )
    assert result["changed"], (
        "deriving a new owned blueprint reported no change; "
        f"observed result {result!r}"
    )


def test_blueprint_cannot_claim_a_standalone_location_id(tmp_path: Path) -> None:
    store = _store(tmp_path / "project")
    standalone = create_location(store, _blueprint("existing-place"))
    script = _script(
        script_id="script-new",
        location_id="existing-place",
        scene_entry=_blueprint("existing-place"),
    )
    store.create(script)
    before = store.load_with_version(Location, "existing-place")[1]

    with pytest.raises(JobError) as caught:
        _derive(store, script, location_versions={"existing-place": before})

    assert caught.value.kind is JobErrorKind.INVALID_MANIFEST, (
        "blueprint collision did not use the closed invalid-manifest job error; "
        f"observed {caught.value!r}"
    )
    message = str(caught.value).casefold()
    assert "reuse" in message and ("new" in message or "different" in message), (
        "ownership refusal did not tell the caller to reuse explicitly or choose a new ID; "
        f"observed {caught.value!s}"
    )
    assert store.load_with_version(Location, standalone.location_id)[1] == before, (
        "refused blueprint collision changed the standalone Location token"
    )
    with pytest.raises(Exception):
        store.load(Shot, "shot-1", episode_id="episode-1")


def test_explicit_reuse_references_a_standalone_location_without_revising_it(
    tmp_path: Path,
) -> None:
    store = _store(tmp_path / "project")
    standalone = create_location(store, _blueprint("standalone-place"))
    script = _script(
        script_id="script-reuser",
        location_id="standalone-place",
        scene_entry={"reuse_location_id": "standalone-place"},
    )
    store.create(script)
    token_before = store.load_with_version(Location, standalone.location_id)[1]

    _derive(store, script, location_versions={})
    shot = store.load(Shot, "shot-1", episode_id="episode-1")

    assert shot.location_id == standalone.location_id, (
        "derived Shot did not bind the explicit reused Location; "
        f"observed location_id {shot.location_id!r}"
    )
    assert store.load_with_version(Location, standalone.location_id)[1] == token_before, (
        "deriving a reuse entry revised the Location; "
        f"observed token {store.load_with_version(Location, standalone.location_id)[1]}"
    )


def _approved_shot(store: ProjectStore, *, episode_id: str, shot_id: str, review_id: str) -> Shot:
    shot = Shot(
        shot_id=shot_id,
        episode_id=episode_id,
        location_id="shared-place",
        camera_profile="camera-1",
        duration_sec=4,
    )
    store.create(shot)
    for status in (ShotStatus.PLANNED, ShotStatus.BLOCKING, ShotStatus.BUILDING, ShotStatus.REVIEW):
        patch = {"status": status}
        if status is ShotStatus.BUILDING:
            patch["framing_status"] = FramingStatus.APPROVED
        shot = shot.model_copy(update=patch)
        store.update(
            shot,
            expected_version=store.load_with_version(Shot, shot_id, episode_id=episode_id)[1],
        )
    shot = store.load(Shot, shot_id, episode_id=episode_id)
    store.save(Review(
        review_id=review_id,
        target_id=shot_id,
        target_version=shot.version,
        target_kind="shot",
        episode_id=episode_id,
        actor="creator",
        created_at=datetime.now(UTC),
        approval_state=ShotStatus.APPROVED,
    ), expected_version=0)
    return approve_shot(
        store,
        shot_id,
        episode_id=episode_id,
        review_id=review_id,
        expected_version=store.load_with_version(Shot, shot_id, episode_id=episode_id)[1],
    )


def test_revising_a_reused_location_invalidates_dependent_shots_in_every_episode(
    tmp_path: Path,
) -> None:
    store = _store(tmp_path / "project")
    create_location(store, _blueprint("shared-place"))
    _approved_shot(store, episode_id="episode-1", shot_id="shot-ep1", review_id="review-ep1")
    _approved_shot(store, episode_id="episode-2", shot_id="shot-ep2", review_id="review-ep2")
    current, token = store.load_with_version(Location, "shared-place")
    revised = current.model_copy(update={
        **current.next_version(),
        "build_script": current.build_script + "# revised structure\n",
    })

    invalidated = revise_location(store, revised, expected_version=token)

    assert set(invalidated) == {"shot-ep1", "shot-ep2"}, (
        "Location revision did not invalidate all dependent Episodes; "
        f"observed {invalidated!r}"
    )
    assert store.load(Shot, "shot-ep1", episode_id="episode-1").status is ShotStatus.STALE
    assert store.load(Shot, "shot-ep2", episode_id="episode-2").status is ShotStatus.STALE



