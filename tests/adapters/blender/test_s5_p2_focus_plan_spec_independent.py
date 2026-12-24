"""S5 patch 2: focus distance and aperture in the scene plan and the worker camera mapping.

Spec: shot focus_distance_m beats profile focus_distance_m beats the distance from camera to
camera_target; the f-stop is ``depth_of_field``; DOF off leaves the plan shape untouched.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from orchestrator.adapters.blender import worker
from orchestrator.adapters.blender.scene import RenderRequest, build_scene_plan
from orchestrator.domain.entities import CameraProfile, Shot
from tests.adapters.blender.test_motion_plan_contract import (
    _canonical_plan_bytes,
    _legacy_static_request,
)
from tests.location_support import STATIC_PLAN_SHA256
from tests.service.test_compose import _compose_render, _store_with_shot

POS = (-0.3, 1.72, 1.02)
TARGET = (-0.45, 2.17, 0.9)


def _plan(tmp_path: Path, *, fstop, profile_distance=None, shot_distance=None,
          pos=POS, target=TARGET):
    store, shot, token = _store_with_shot(tmp_path, create_camera_profile=False)
    store.create(CameraProfile(
        camera_id=shot.camera_profile, profile_name="Dial", camera_mode="cctv",
        field_of_view_mm=50, camera_position=pos, camera_target=target,
        depth_of_field=fstop, focus_distance_m=profile_distance,
    ))
    if shot_distance is not None:
        shot = shot.model_copy(update={**shot.next_version(), "focus_distance_m": shot_distance})
        store.revise(shot, expected_version=token)
    return build_scene_plan(_compose_render(store, shot))


def test_default_focus_is_distance_from_camera_to_target(tmp_path):
    plan = _plan(tmp_path, fstop=2.8)
    assert plan["camera"]["depth_of_field"] == pytest.approx(2.8)
    assert plan["camera"]["focus_distance_m"] == pytest.approx(math.dist(POS, TARGET))


def test_profile_focus_distance_is_used(tmp_path):
    plan = _plan(tmp_path, fstop=4.0, profile_distance=1.5)
    assert plan["camera"]["focus_distance_m"] == pytest.approx(1.5)
    assert plan["camera"]["depth_of_field"] == pytest.approx(4.0)


def test_shot_override_beats_profile(tmp_path):
    plan = _plan(tmp_path, fstop=4.0, profile_distance=1.5, shot_distance=0.7)
    assert plan["camera"]["focus_distance_m"] == pytest.approx(0.7)


def test_shot_override_beats_default_target_distance(tmp_path):
    plan = _plan(tmp_path, fstop=2.0, shot_distance=3.0)
    assert plan["camera"]["focus_distance_m"] == pytest.approx(3.0)


def test_fstop_is_not_used_as_a_distance(tmp_path):
    # The root cause: the f-stop (2.8) was written into focus_distance.
    plan = _plan(tmp_path, fstop=2.8)
    assert plan["camera"]["focus_distance_m"] != pytest.approx(2.8)


def test_dof_off_leaves_no_focus_fields(tmp_path):
    plan = _plan(tmp_path, fstop=None)
    assert plan["camera"]["depth_of_field"] is None
    assert "focus_distance_m" not in plan["camera"]
    assert "focus_distance_m" not in plan["scene"]


def test_pinned_static_plan_hash_still_holds():
    request = _legacy_static_request()
    plan = build_scene_plan(request)
    assert "focus_distance_m" not in plan["camera"]
    observed = hashlib.sha256(_canonical_plan_bytes(plan)).hexdigest()
    assert observed == STATIC_PLAN_SHA256


@pytest.mark.parametrize("model", [CameraProfile, Shot])
@pytest.mark.parametrize("distance", [0, 0.0, -0.5, math.inf, -math.inf, math.nan])
def test_invalid_focus_distance_is_refused_on_entities(model, distance):
    base = (
        {"camera_id": "cam", "profile_name": "cam", "camera_mode": "cctv"}
        if model is CameraProfile else
        {"shot_id": "s", "episode_id": "ep", "duration_sec": 1, "camera_profile": "cam"}
    )
    with pytest.raises(ValidationError):
        model.model_validate({**base, "focus_distance_m": distance})


@pytest.mark.parametrize("distance", [0, -1.0, math.inf, math.nan])
def test_invalid_focus_distance_is_refused_on_render_request(distance):
    request = _legacy_static_request()
    with pytest.raises(ValidationError):
        RenderRequest.model_validate({**request.model_dump(), "focus_distance_m": distance})


def test_render_request_focus_distance_overrides_camera_default():
    request = _legacy_static_request().model_copy(update={"focus_distance_m": 2.25})
    plan = build_scene_plan(request)
    assert plan["camera"]["focus_distance_m"] == pytest.approx(2.25)


def test_plan_differs_when_only_shot_focus_changes(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    first = _plan(tmp_path / "a", fstop=2.8, shot_distance=0.6)
    second = _plan(tmp_path / "b", fstop=2.8, shot_distance=1.4)
    assert first["camera"]["focus_distance_m"] != second["camera"]["focus_distance_m"]


# ---- worker mapping, in-process (no Blender needed) -------------------------------------

def _camera_data():
    return SimpleNamespace(dof=SimpleNamespace(
        use_dof=False, focus_object="unset-sentinel", focus_distance=10.0, aperture_fstop=5.6,
    ))


def test_worker_maps_fstop_to_aperture_and_distance_to_focus_distance():
    data = _camera_data()
    worker._apply_camera_dof(
        data, {"depth_of_field": 2.8, "focus_distance_m": 0.9}, 0.4893, {},
    )
    assert data.dof.use_dof is True
    assert data.dof.aperture_fstop == pytest.approx(2.8)
    assert data.dof.focus_distance == pytest.approx(0.9)
    assert data.dof.focus_object is None


def test_worker_falls_back_to_target_distance_when_plan_has_no_focus():
    data = _camera_data()
    worker._apply_camera_dof(data, {"depth_of_field": 2.8}, 0.4893, {})
    assert data.dof.focus_distance == pytest.approx(0.4893)
    assert data.dof.aperture_fstop == pytest.approx(2.8)


def test_worker_does_not_hardcode_aperture_or_misuse_fstop_as_distance():
    data = _camera_data()
    worker._apply_camera_dof(data, {"depth_of_field": 8.0, "focus_distance_m": 1.2}, 3.0, {})
    assert data.dof.aperture_fstop == pytest.approx(8.0)
    assert data.dof.focus_distance == pytest.approx(1.2)


def test_worker_disables_dof_when_off():
    data = _camera_data()
    data.dof.use_dof = True
    worker._apply_camera_dof(data, {"depth_of_field": None}, 2.0, {})
    assert data.dof.use_dof is False
