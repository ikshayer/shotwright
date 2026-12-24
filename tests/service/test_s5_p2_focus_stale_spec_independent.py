"""S5 patch 2: changing a focus distance invalidates the rendered shots that used it."""

from __future__ import annotations

from pathlib import Path

import pytest

from orchestrator.domain.base import ShotStatus
from orchestrator.domain.entities import CameraProfile, Shot
from orchestrator.domain.invalidation import (
    diff_camera_profile,
    shots_invalidated_by_profile,
)
from orchestrator.service.dependencies import revise_camera_profile_fields
from tests.service.test_camera_profile_patch import (
    _make_seeded_store,
    _setup_approved_shot_with_degraded,
)


def _profile(**kw) -> CameraProfile:
    return CameraProfile(camera_id="CAM-1", profile_name="x", camera_mode="cctv", **kw)


def test_focus_distance_change_is_rebuild_triggering():
    diff = diff_camera_profile(_profile(depth_of_field=2.8), _profile(depth_of_field=2.8, focus_distance_m=0.9))
    assert diff.rebuild == ("focus_distance_m",)
    assert diff.requires_rebuild
    assert not diff.post_only


def test_focus_distance_change_marks_dependent_shot_stale(tmp_path: Path) -> None:
    root, store = _make_seeded_store(tmp_path)
    _setup_approved_shot_with_degraded(root, store, camera_id="cam-focus")
    result = revise_camera_profile_fields(
        store, "cam-focus", changes={"depth_of_field": 2.8, "focus_distance_m": 0.9}, expected_version=1,
    )
    assert list(result) == ["s1"]
    assert result.camera_profile.focus_distance_m == pytest.approx(0.9)
    assert store.load(Shot, "s1", episode_id="ep1").status is ShotStatus.STALE


def test_clearing_focus_distance_marks_stale_again(tmp_path: Path) -> None:
    root, store = _make_seeded_store(tmp_path)
    _setup_approved_shot_with_degraded(
        root, store, camera_id="cam-focus", initial_overrides={"focus_distance_m": 1.0},
    )
    result = revise_camera_profile_fields(
        store, "cam-focus", changes={"focus_distance_m": None}, expected_version=1,
    )
    assert list(result) == ["s1"]
    assert store.load(Shot, "s1", episode_id="ep1").status is ShotStatus.STALE


def test_invalid_focus_distance_patch_is_refused_and_writes_nothing(tmp_path: Path) -> None:
    root, store = _make_seeded_store(tmp_path)
    _setup_approved_shot_with_degraded(root, store, camera_id="cam-focus")
    for bad in (0, -1.0):
        with pytest.raises(Exception):
            revise_camera_profile_fields(
                store, "cam-focus", changes={"focus_distance_m": bad}, expected_version=1,
            )
    assert store.load(CameraProfile, "cam-focus").version == 1
    assert store.load(Shot, "s1", episode_id="ep1").status is not ShotStatus.STALE


def test_unchanged_focus_distance_invalidates_nothing():
    diff = diff_camera_profile(_profile(focus_distance_m=0.9), _profile(focus_distance_m=0.9))
    assert diff.changed == ()
    shot = Shot(shot_id="a", episode_id="e", duration_sec=1, camera_profile="CAM-1",
                status=ShotStatus.REVIEW)
    assert shots_invalidated_by_profile(diff, [shot]).shot_ids == ()
