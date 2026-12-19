"""Legacy CameraProfile cascade validation and recovery contracts."""

from __future__ import annotations

import json
from typing import Any
from uuid import uuid4

from orchestrator.domain.base import FramingStatus, ShotStatus
from orchestrator.domain.entities import (
    CAMERA_PROFILE_SCHEMA_VERSION,
    CameraProfile,
    Episode,
    Shot,
)
from orchestrator.platform.containment import ProjectRoot
from orchestrator.service.compose import resolve_camera_profile_for_shot
from orchestrator.service.dependencies import resume_invalidations, validated_cascades
from orchestrator.store.json_store import ProjectStore


def _v4_payload(profile: CameraProfile) -> dict[str, Any]:
    payload = profile.model_dump(mode="json")
    payload["schema_version"] = 4
    payload.pop("render_semantics_version")
    return payload


def _record_legacy_post_cascade(tmp_path) -> tuple[
    ProjectRoot,
    ProjectStore,
    CameraProfile,
    CameraProfile,
    str,
]:
    root = ProjectRoot(tmp_path)
    store = ProjectStore(root)
    store.save(
        Episode(episode_id="ep1", project_id="p1", number=1, duration_target_sec=30),
        expected_version=0,
    )
    before = CameraProfile(
        camera_id="cam-v4",
        profile_name="Legacy camera",
        camera_mode="cctv",
        render_semantics_version=1,
    )
    store.create(before)

    shot = Shot(
        shot_id="shot-1",
        episode_id="ep1",
        duration_sec=2,
        camera_profile=before.camera_id,
    )
    store.create(shot)
    for status in (
        ShotStatus.PLANNED,
        ShotStatus.BLOCKING,
        ShotStatus.BUILDING,
        ShotStatus.REVIEW,
    ):
        changes: dict[str, Any] = {"status": status}
        if status is ShotStatus.BUILDING:
            changes["framing_status"] = FramingStatus.APPROVED
        shot = shot.model_copy(update=changes)
        _head, token = store.load_with_version(Shot, shot.shot_id, episode_id=shot.episode_id)
        store.update(shot, expected_version=token)

    after = before.model_copy(update={
        **before.next_version(),
        "fps": 16.0,
        "profile_name": "Renamed legacy camera",
    })
    cascade_id = uuid4().hex
    store.record_cascade({
        "cascade_id": cascade_id,
        "entity_type": "CameraProfile",
        "before": _v4_payload(before),
        "after": _v4_payload(after),
        "expected_version": 1,
        "episode_ids": ["ep1"],
        "affected": [{
            "episode_id": "ep1",
            "shot_id": "shot-1",
            "version": 1,
            "scope": "post",
        }],
    })
    return root, store, before, after, cascade_id


def test_v4_post_scope_rename_normalizes_only_the_validated_cascade(tmp_path) -> None:
    root, store, before, after, cascade_id = _record_legacy_post_cascade(tmp_path)
    journal_path = root.resolve(f"_journal/cascades/{cascade_id}.json")
    journal_bytes = journal_path.read_bytes()

    normalized, = validated_cascades(store)

    assert normalized["before"]["schema_version"] == CAMERA_PROFILE_SCHEMA_VERSION
    assert normalized["before"]["render_semantics_version"] == 1
    assert normalized["after"]["schema_version"] == CAMERA_PROFILE_SCHEMA_VERSION
    assert normalized["after"]["render_semantics_version"] == 1
    assert normalized["after"]["fps"] == 16.0
    assert normalized["after"]["profile_name"] == "Renamed legacy camera"
    assert before.profile_name != after.profile_name

    raw_plan, = store.cascades()
    assert raw_plan["before"]["schema_version"] == 4
    assert "render_semantics_version" not in raw_plan["before"]
    assert raw_plan["after"]["schema_version"] == 4
    assert "render_semantics_version" not in raw_plan["after"]
    assert journal_path.read_bytes() == journal_bytes
    assert json.loads(journal_bytes)["after"]["profile_name"] == "Renamed legacy camera"


def test_pending_v4_post_scope_cascade_resumes_from_normalized_payloads(tmp_path) -> None:
    root, store, _before, after, cascade_id = _record_legacy_post_cascade(tmp_path)
    journal_path = root.resolve(f"_journal/cascades/{cascade_id}.json")
    journal_bytes = journal_path.read_bytes()

    completed, = resume_invalidations(store)

    assert completed == cascade_id
    current = store.load(CameraProfile, after.camera_id)
    assert current.schema_version == CAMERA_PROFILE_SCHEMA_VERSION
    assert current.render_semantics_version == 1
    assert current.fps == 16.0
    assert current.profile_name == "Renamed legacy camera"
    assert store.load(Shot, "shot-1", episode_id="ep1").status is ShotStatus.POST_STALE
    assert store.cascades(pending_only=True) == ()
    assert journal_path.read_bytes() == journal_bytes
    raw_plan, = store.cascades()
    assert raw_plan["after"]["schema_version"] == 4
    assert "render_semantics_version" not in raw_plan["after"]


def test_pinned_v1_profile_uses_current_post_format_and_pinned_lens(tmp_path) -> None:
    store = ProjectStore(ProjectRoot(tmp_path))
    before = CameraProfile(
        camera_id="cam-v1",
        profile_name="Legacy camera",
        camera_mode="cctv",
        render_semantics_version=1,
        storage_resolution=(640, 480),
        display_aspect_ratio="4:3",
        fps=12.0,
        field_of_view_mm=12.0,
    )
    store.create(before)
    after = before.model_copy(update={
        **before.next_version(),
        "storage_resolution": (800, 450),
        "display_aspect_ratio": "16:9",
        "fps": 16.0,
        "field_of_view_mm": 24.0,
    })
    store.revise(after, expected_version=1)
    shot = Shot(
        shot_id="shot-1",
        episode_id="ep1",
        duration_sec=2,
        camera_profile=before.camera_id,
        camera_profile_version=before.version,
    )

    resolved = resolve_camera_profile_for_shot(store, shot)

    assert resolved.render_semantics_version == 1
    assert resolved.storage_resolution == after.storage_resolution
    assert resolved.display_aspect_ratio == after.display_aspect_ratio
    assert resolved.fps == after.fps
    assert resolved.field_of_view_mm == before.field_of_view_mm
