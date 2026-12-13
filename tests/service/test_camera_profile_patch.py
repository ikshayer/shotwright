"""Unit and service tests for CameraProfile patch merging, base creation, and partial revision."""

from __future__ import annotations

import hashlib
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from orchestrator.domain.base import FramingStatus, ShotStatus
from orchestrator.domain.entities import (
    AnalogArtifacts,
    AnalogVhs,
    ArtifactScheduleEntry,
    CAMERA_PROFILE_LEGACY_ANALOG_SCHEMA_VERSION,
    CAMERA_PROFILE_SCHEMA_VERSION,
    CameraNoiseModel,
    CameraOverlayModel,
    CameraProfile,
    CameraWhiteBalance,
    Episode,
    PostProfile,
    PostProfileEncode,
    PostStage,
    Project,
    Review,
    Shot,
    ShotOutput,
    ShotOutputKind,
)
from orchestrator.platform.containment import ProjectRoot
from orchestrator.service.approval import approve_shot
from orchestrator.service.compose import derive_postprofile_spec_for_shot, postprofile_spec_sha256
from orchestrator.service.dependencies import (
    CameraProfileRequestError,
    create_camera_profile_from_base,
    create_project,
    merge_camera_profile_patch,
    revise_camera_profile_fields,
)
from orchestrator.store.json_store import ProjectStore, RecordNotFound, VersionConflict


def _make_seeded_store(tmp_path: Path) -> tuple[ProjectRoot, ProjectStore]:
    project_dir = tmp_path / "proj"
    project_dir.mkdir(parents=True, exist_ok=True)
    root = ProjectRoot(project_dir)
    store = ProjectStore(root)
    create_project(store, Project(project_id="proj", title="Patch Test"))
    return root, store


def _setup_approved_shot_with_degraded(
    root: ProjectRoot,
    store: ProjectStore,
    *,
    camera_id: str = "cam-patch",
    initial_overrides: dict[str, Any] | None = None,
) -> Shot:
    store.save(
        Episode(episode_id="ep1", project_id="proj", number=1, duration_target_sec=10.0),
        expected_version=0,
    )
    store.save(
        PostProfile(
            name="clean-post",
            semver="1.0.0",
            pinned_binaries={"ffmpeg": "ffmpeg version 8.1.1"},
            stages=[PostStage(name="scale", filter="scale", params={"w": 640, "h": 480})],
            output_fps=12,
            storage_resolution=(640, 480),
            sample_aspect_ratio="1/1",
            overlay=None,
            encode=PostProfileEncode(
                codec="libx264", preset="medium", crf=28, pix_fmt="yuv420p", threads=1
            ),
            provenance="test fixture",
        ),
        expected_version=0,
    )
    create_camera_profile_from_base(
        store,
        camera_id,
        profile_name="Patch Camera",
        based_on="dvr-2005",
        overrides={} if initial_overrides is None else initial_overrides,
    )
    shot = Shot(
        shot_id="s1",
        episode_id="ep1",
        duration_sec=2.0,
        camera_profile=camera_id,
        post_profile="clean-post",
    )
    store.create(shot)
    for target_status in (
        ShotStatus.PLANNED,
        ShotStatus.BLOCKING,
        ShotStatus.BUILDING,
        ShotStatus.REVIEW,
    ):
        loaded, token = store.load_with_version(Shot, "s1", episode_id="ep1")
        extra: dict[str, Any] = {"status": target_status}
        if target_status is ShotStatus.BUILDING:
            extra["framing_status"] = FramingStatus.APPROVED
        store.update(loaded.model_copy(update=extra), expected_version=token)

    _resolved, _base, derived = derive_postprofile_spec_for_shot(store, shot)
    spec_sha = postprofile_spec_sha256(derived)
    degraded_bytes = b"fake-degraded-video"
    rel_path = "episodes/ep1/shots/s1/degraded.mkv"
    root.make_dir("episodes/ep1/shots/s1")
    root.write_bytes(rel_path, degraded_bytes)
    store.append_shot_output(
        ShotOutput(
            output_id="deg-1",
            episode_id="ep1",
            shot_id="s1",
            record_version=1,
            kind=ShotOutputKind.DEGRADED,
            relative_path=rel_path,
            content_sha256=hashlib.sha256(degraded_bytes).hexdigest(),
            profile_semver="1.0.0",
            filter_graph_hash="a" * 64,
            postprofile_spec_sha256=spec_sha,
            pinned_binaries={"ffmpeg": "ffmpeg version 8.1.1"},
        ),
        expected_version=0,
    )
    review = Review(
        review_id="rev-1",
        target_kind="shot",
        target_id="s1",
        target_version=1,
        episode_id="ep1",
        actor="creator",
        created_at=datetime(2026, 12, 1, tzinfo=timezone.utc),
        approval_state=ShotStatus.APPROVED,
    )
    store.save(review, expected_version=0)
    _, token = store.load_with_version(Shot, "s1", episode_id="ep1")
    return approve_shot(store, "s1", episode_id="ep1", review_id="rev-1", expected_version=token)


# --- Unit tests for merge_camera_profile_patch ---


def test_merge_recursive_objects_replaces_arrays_and_nulls() -> None:
    base = CameraProfile(
        camera_id="base-cam",
        profile_name="Base",
        camera_position=(1.0, 2.0, 3.0),
        bitrate_kbps=1200,
        overlay_model=CameraOverlayModel(camera_id_text="CAM 01", fontsize=16, x=8, y=8),
        frame_drop_schedule=[ArtifactScheduleEntry(type="drop", start_frame=10, count=2)],
    )
    merged = merge_camera_profile_patch(
        base,
        {
            "overlay_model": {"fontsize": 14, "camera_id_text": None},
            "analog_artifacts": {"vhs": {"tape_speed": "SP", "edge_wave": {"intensity": 2.5}}},
            "frame_drop_schedule": [{"type": "freeze", "start_frame": 5, "count": 1}],
            "camera_position": None,
            "bitrate_kbps": None,
            "storage_resolution": [320, 240],
        },
        allow_profile_name=True,
        fixed_fields=base.next_version(),
    )
    assert merged.version == 2
    assert merged.supersedes == 1
    assert merged.overlay_model.fontsize == 14
    assert merged.overlay_model.x == 8
    assert merged.overlay_model.camera_id_text is None
    assert merged.analog_artifacts.vhs is not None
    assert merged.analog_artifacts.vhs.tape_speed == "SP"
    assert merged.analog_artifacts.vhs.edge_wave.intensity == 2.5
    assert merged.frame_drop_schedule == [
        ArtifactScheduleEntry(type="freeze", start_frame=5, count=1)
    ]
    assert merged.camera_position is None
    assert merged.bitrate_kbps is None
    assert merged.storage_resolution == (320, 240)

    # Nested object merge preserves sibling sub-keys and null removes nested group.
    merged2 = merge_camera_profile_patch(
        merged,
        {
            "analog_artifacts": {
                "vhs": {"chroma_loss": 12.0},
                "signal": {"luma_smear": 0.25},
            }
        },
        allow_profile_name=True,
        fixed_fields=merged.next_version(),
    )
    assert merged2.analog_artifacts.vhs is not None
    assert merged2.analog_artifacts.vhs.tape_speed == "SP"
    assert merged2.analog_artifacts.vhs.chroma_loss == 12.0
    assert merged2.analog_artifacts.signal is not None
    assert merged2.analog_artifacts.signal.luma_smear == 0.25

    cleared = merge_camera_profile_patch(
        merged2,
        {"analog_artifacts": {"vhs": None}},
        allow_profile_name=True,
        fixed_fields=merged2.next_version(),
    )
    assert cleared.analog_artifacts.vhs is None
    assert cleared.analog_artifacts.signal is not None


@pytest.mark.parametrize("key", ["camera_id", "version", "supersedes", "schema_version"])
def test_merge_refuses_server_managed_keys(key: str) -> None:
    base = CameraProfile(camera_id="base-cam", profile_name="Base")
    with pytest.raises(CameraProfileRequestError, match=key):
        merge_camera_profile_patch(
            base,
            {key: "bad" if key == "camera_id" else 2},
            allow_profile_name=True,
        )


def test_merge_profile_name_refused_for_create_and_allowed_for_revise() -> None:
    base = CameraProfile(camera_id="base-cam", profile_name="Base")
    with pytest.raises(CameraProfileRequestError, match="profile_name"):
        merge_camera_profile_patch(
            base,
            {"profile_name": "Disallowed"},
            allow_profile_name=False,
        )

    renamed = merge_camera_profile_patch(
        base,
        {"profile_name": "Renamed"},
        allow_profile_name=True,
        fixed_fields=base.next_version(),
    )
    assert renamed.profile_name == "Renamed"


def test_merge_rejects_unknown_top_level_and_nested_keys_with_field_path() -> None:
    base = CameraProfile(camera_id="base-cam", profile_name="Base")
    with pytest.raises(ValidationError) as top_exc:
        merge_camera_profile_patch(base, {"mystery_field": 1}, allow_profile_name=True)
    assert "mystery_field" in str(top_exc.value)

    with pytest.raises(ValidationError) as nested_exc:
        merge_camera_profile_patch(
            base,
            {"analog_artifacts": {"vhs": {"mystery_vhs": 1}}},
            allow_profile_name=True,
        )
    assert "analog_artifacts.vhs.mystery_vhs" in str(nested_exc.value)


# --- Service tests ---


def test_create_camera_profile_from_base_missing_base_raises_not_found(tmp_path: Path) -> None:
    _, store = _make_seeded_store(tmp_path)
    with pytest.raises(RecordNotFound):
        create_camera_profile_from_base(
            store,
            "new-cam",
            profile_name="New",
            based_on="does-not-exist",
            overrides={},
        )


def test_revise_camera_profile_fields_post_only_marks_post_stale_and_rebuild_marks_stale(
    tmp_path: Path,
) -> None:
    root, store = _make_seeded_store(tmp_path)
    _setup_approved_shot_with_degraded(root, store, camera_id="cam-patch")

    post_res = revise_camera_profile_fields(
        store,
        "cam-patch",
        changes={"sharpening": 1.5},
        expected_version=1,
    )
    assert list(post_res) == ["s1"]
    assert post_res.camera_profile is not None
    assert post_res.camera_profile.version == 2
    assert post_res.camera_profile.supersedes == 1
    assert store.load(Shot, "s1", episode_id="ep1").status is ShotStatus.POST_STALE

    rebuild_res = revise_camera_profile_fields(
        store,
        "cam-patch",
        changes={"field_of_view_mm": 24.0},
        expected_version=2,
    )
    assert list(rebuild_res) == ["s1"]
    assert rebuild_res.camera_profile is not None
    assert rebuild_res.camera_profile.version == 3
    assert store.load(Shot, "s1", episode_id="ep1").status is ShotStatus.STALE


def test_revise_camera_profile_fields_stale_version_writes_nothing(tmp_path: Path) -> None:
    _, store = _make_seeded_store(tmp_path)
    create_camera_profile_from_base(store, "cam-stale", profile_name="Initial", based_on="dvr-2005")
    revise_camera_profile_fields(
        store, "cam-stale", changes={"sharpening": 0.5}, expected_version=1
    )

    with pytest.raises(VersionConflict) as exc_info:
        revise_camera_profile_fields(
            store, "cam-stale", changes={"sharpening": 2.0}, expected_version=1
        )
    assert exc_info.value.expected == 1
    assert exc_info.value.actual == 2
    assert store.versions(CameraProfile, "cam-stale") == [1, 2]
    assert store.load(CameraProfile, "cam-stale").sharpening == 0.5


def test_revise_camera_profile_fields_rejects_empty_changes(tmp_path: Path) -> None:
    _, store = _make_seeded_store(tmp_path)
    create_camera_profile_from_base(store, "cam-empty", profile_name="Initial", based_on="dvr-2005")
    with pytest.raises(CameraProfileRequestError, match="empty"):
        revise_camera_profile_fields(store, "cam-empty", changes={}, expected_version=1)


def test_revise_camera_profile_fields_concurrency_single_winner(tmp_path: Path) -> None:
    root, store = _make_seeded_store(tmp_path)
    create_camera_profile_from_base(store, "cam-race", profile_name="Race", based_on="dvr-2005")

    barrier = threading.Barrier(2)
    results: list[str] = []
    errors: list[Exception] = []

    def worker(fov: float) -> None:
        thread_store = ProjectStore(ProjectRoot(root.path))
        barrier.wait(timeout=5)
        try:
            res = revise_camera_profile_fields(
                thread_store,
                "cam-race",
                changes={"field_of_view_mm": fov},
                expected_version=1,
            )
            results.append(f"ok:{res.camera_profile.field_of_view_mm}")  # type: ignore[union-attr]
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    t1 = threading.Thread(target=worker, args=(18.0,))
    t2 = threading.Thread(target=worker, args=(24.0,))
    t1.start()
    t2.start()
    t1.join(timeout=10)
    t2.join(timeout=10)

    assert len(results) == 1
    assert len(errors) == 1
    assert isinstance(errors[0], VersionConflict)
    assert store.versions(CameraProfile, "cam-race") == [1, 2]


def test_revise_camera_profile_fields_merges_onto_head_when_token_exceeds_content_version(
    tmp_path: Path,
) -> None:
    _, store = _make_seeded_store(tmp_path)
    profile = CameraProfile(camera_id="cam-token-ahead", profile_name="Token Ahead")
    store.create(profile)
    # Unchanged update advances the mutation token to 2 while content version stays 1.
    store.update(profile, expected_version=1)
    head, token = store.load_with_version(CameraProfile, "cam-token-ahead")
    assert head.version == 1
    assert token == 2

    res = revise_camera_profile_fields(
        store,
        "cam-token-ahead",
        changes={"sharpening": 1.25},
        expected_version=token,
    )
    assert res.camera_profile.version == 2
    assert res.camera_profile.supersedes == 1
    assert res.camera_profile.sharpening == 1.25
    reloaded, new_token = store.load_with_version(CameraProfile, "cam-token-ahead")
    assert reloaded.version == 2
    assert reloaded.supersedes == 1
    assert new_token == 3


def test_empty_object_resets_nested_settings_to_neutral_on_create_and_revise(
    tmp_path: Path,
) -> None:
    _, store = _make_seeded_store(tmp_path)
    create_camera_profile_from_base(
        store,
        "cam-active",
        profile_name="Active Effects",
        based_on="dvr-2005",
        overrides={
            "grade_white_balance": {"temperature_k": 4500, "brightness": 0.15},
            "overlay_model": {"camera_id_text": "CAM 09", "fontsize": 14},
            "noise_model": {"luma": 15, "chroma": 8},
            "analog_artifacts": {
                "vhs": {"tape_speed": "SP", "chroma_loss": 12.0},
                "signal": {"luma_smear": 0.3},
            },
        },
    )

    # Create from active base with {} resets each nested setting to its neutral default.
    created_reset = create_camera_profile_from_base(
        store,
        "cam-reset-create",
        profile_name="Reset On Create",
        based_on="cam-active",
        overrides={
            "grade_white_balance": {},
            "overlay_model": {},
            "noise_model": {},
            "analog_artifacts": {},
        },
    ).profile
    assert created_reset.grade_white_balance == CameraWhiteBalance()
    assert created_reset.overlay_model == CameraOverlayModel()
    assert created_reset.noise_model == CameraNoiseModel()
    assert created_reset.analog_artifacts == AnalogArtifacts()

    # Non-empty nested object still merges recursively while sibling {} replaces only its own sub-group with its defaults (AnalogVhs(), which is active).
    rev_merged = revise_camera_profile_fields(
        store,
        "cam-active",
        changes={
            "grade_white_balance": {"saturation": 1.5},
            "analog_artifacts": {"vhs": {}},
        },
        expected_version=1,
    ).camera_profile
    assert rev_merged.grade_white_balance.temperature_k == 4500
    assert rev_merged.grade_white_balance.brightness == 0.15
    assert rev_merged.grade_white_balance.saturation == 1.5
    assert rev_merged.analog_artifacts.vhs == AnalogVhs()
    assert rev_merged.analog_artifacts.vhs.tape_speed == "LP"
    assert rev_merged.analog_artifacts.vhs.edge_wave.intensity == 0.5
    assert rev_merged.analog_artifacts.signal is not None
    assert rev_merged.analog_artifacts.signal.luma_smear == 0.3

    # Setting an analog_artifacts group to null switches only that group off.
    rev_vhs_off = revise_camera_profile_fields(
        store,
        "cam-active",
        changes={"analog_artifacts": {"vhs": None}},
        expected_version=2,
    ).camera_profile
    assert rev_vhs_off.analog_artifacts.vhs is None
    assert rev_vhs_off.analog_artifacts.signal is not None
    assert rev_vhs_off.analog_artifacts.signal.luma_smear == 0.3

    # Revise with {} replaces the four top-level effect fields with their neutral/off defaults.
    rev_reset = revise_camera_profile_fields(
        store,
        "cam-active",
        changes={
            "grade_white_balance": {},
            "overlay_model": {},
            "noise_model": {},
            "analog_artifacts": {},
        },
        expected_version=3,
    ).camera_profile
    assert rev_reset.grade_white_balance == CameraWhiteBalance()
    assert rev_reset.overlay_model == CameraOverlayModel()
    assert rev_reset.noise_model == CameraNoiseModel()
    assert rev_reset.analog_artifacts == AnalogArtifacts()
    assert rev_reset.analog_artifacts.active is False


def test_revise_analog_artifacts_vhs_null_switches_group_and_stage_off(tmp_path: Path) -> None:
    _, store = _make_seeded_store(tmp_path)
    created = create_camera_profile_from_base(
        store,
        "cam-vhs-only",
        profile_name="VHS Only",
        based_on="dvr-2005",
        overrides={"analog_artifacts": {"vhs": {"tape_speed": "SP"}}},
    ).profile
    assert created.analog_artifacts.vhs is not None
    assert created.analog_artifacts.active is True

    switched_off = revise_camera_profile_fields(
        store,
        "cam-vhs-only",
        changes={"analog_artifacts": {"vhs": None}},
        expected_version=1,
    ).camera_profile
    assert switched_off.analog_artifacts.vhs is None
    assert switched_off.analog_artifacts.active is False


def test_empty_object_resets_legacy_flat_analog_artifacts_and_triggers_post_stale(
    tmp_path: Path,
) -> None:
    root, store = _make_seeded_store(tmp_path)
    _setup_approved_shot_with_degraded(
        root,
        store,
        camera_id="cam-patch",
        initial_overrides={"grade_white_balance": {"temperature_k": 4200}},
    )

    reset_res = revise_camera_profile_fields(
        store,
        "cam-patch",
        changes={"grade_white_balance": {}},
        expected_version=1,
    )
    assert list(reset_res) == ["s1"]
    assert reset_res.camera_profile.grade_white_balance == CameraWhiteBalance()
    assert store.load(Shot, "s1", episode_id="ep1").status is ShotStatus.POST_STALE

    # Legacy schema-3 flat analog_artifacts can also be cleared to neutral via {}.
    legacy = CameraProfile.model_validate(
        {
            "schema_version": CAMERA_PROFILE_LEGACY_ANALOG_SCHEMA_VERSION,
            "camera_id": "cam-legacy-flat",
            "profile_name": "Legacy Flat",
            "analog_artifacts": {"vhs_noise": 0.4},
        },
        context={"legacy_camera_profile_schema": CAMERA_PROFILE_LEGACY_ANALOG_SCHEMA_VERSION},
    )
    store.create(legacy)
    cleared = revise_camera_profile_fields(
        store,
        "cam-legacy-flat",
        changes={"analog_artifacts": {}},
        expected_version=1,
    ).camera_profile
    assert cleared.schema_version == CAMERA_PROFILE_SCHEMA_VERSION
    assert cleared.analog_artifacts == AnalogArtifacts()
    assert cleared.analog_artifacts.legacy_flat_values is None


def _approve_episode_cut(store: ProjectStore) -> None:
    store.save(
        Review(
            review_id="cut-rev-1",
            target_kind="episode_cut",
            target_id="ep1",
            target_version=1,
            episode_id="ep1",
            actor="creator",
            created_at=datetime(2026, 12, 1, tzinfo=timezone.utc),
            approval_state=ShotStatus.APPROVED,
        ),
        expected_version=0,
    )
    ep, token = store.load_with_version(Episode, "ep1")
    store.save(
        ep.model_copy(update={
            "approved_cut_version": 1,
            "approved_cut_output_id": "cut-1",
            "approval_review_id": "cut-rev-1",
        }),
        expected_version=token,
    )


def test_revise_camera_profile_rename_only_preserves_shots_and_cut_approval(
    tmp_path: Path,
) -> None:
    root, store = _make_seeded_store(tmp_path)
    _setup_approved_shot_with_degraded(root, store, camera_id="cam-patch")
    _approve_episode_cut(store)

    renamed = revise_camera_profile_fields(
        store,
        "cam-patch",
        changes={"profile_name": "Hallway Camera"},
        expected_version=1,
    )
    assert list(renamed) == []
    assert renamed.camera_profile.version == 2
    assert renamed.camera_profile.supersedes == 1
    assert renamed.camera_profile.profile_name == "Hallway Camera"
    assert store.load(Shot, "s1", episode_id="ep1").status is ShotStatus.APPROVED
    episode = store.load(Episode, "ep1")
    assert episode.approved_cut_version == 1
    assert episode.approved_cut_output_id == "cut-1"
    assert episode.approval_review_id == "cut-rev-1"


def test_revise_camera_profile_rename_plus_post_only_is_post_only_invalidation(
    tmp_path: Path,
) -> None:
    root, store = _make_seeded_store(tmp_path)
    _setup_approved_shot_with_degraded(root, store, camera_id="cam-patch")
    _approve_episode_cut(store)

    post_res = revise_camera_profile_fields(
        store,
        "cam-patch",
        changes={"profile_name": "Sharp Camera", "sharpening": 1.5},
        expected_version=1,
    )
    assert list(post_res) == ["s1"]
    assert post_res.camera_profile.version == 2
    assert post_res.camera_profile.profile_name == "Sharp Camera"
    assert store.load(Shot, "s1", episode_id="ep1").status is ShotStatus.POST_STALE
    assert store.load(Episode, "ep1").approved_cut_output_id is None


def test_revise_camera_profile_rename_plus_rebuild_is_rebuild_invalidation(
    tmp_path: Path,
) -> None:
    root, store = _make_seeded_store(tmp_path)
    _setup_approved_shot_with_degraded(root, store, camera_id="cam-patch")
    _approve_episode_cut(store)

    rebuild_res = revise_camera_profile_fields(
        store,
        "cam-patch",
        changes={"profile_name": "Wide Camera", "field_of_view_mm": 24.0},
        expected_version=1,
    )
    assert list(rebuild_res) == ["s1"]
    assert rebuild_res.camera_profile.version == 2
    assert rebuild_res.camera_profile.profile_name == "Wide Camera"
    assert store.load(Shot, "s1", episode_id="ep1").status is ShotStatus.STALE
    assert store.load(Episode, "ep1").approved_cut_output_id is None
