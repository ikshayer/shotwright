"""Probe the actual Blender camera built from persisted Shot and CameraProfile inputs."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from pathlib import Path

import pytest
from pydantic import ValidationError

from orchestrator.adapters.blender import worker
from orchestrator.adapters.blender.scene import build_scene_plan
from orchestrator.domain.entities import CameraProfile, Shot
from tests.service.test_compose import _compose_render, _store_with_shot


@pytest.mark.parametrize("model", [CameraProfile, Shot])
@pytest.mark.parametrize("distance", [0, -1.0, math.inf, math.nan])
def test_focus_distance_is_positive_and_finite(model, distance):
    base = (
        {"camera_id": "cam", "profile_name": "cam", "camera_mode": "cctv"}
        if model is CameraProfile else
        {"shot_id": "insert", "episode_id": "ep", "duration_sec": 1, "camera_profile": "cam"}
    )
    assert model.model_validate(base).focus_distance_m is None
    with pytest.raises(ValidationError):
        model.model_validate({**base, "focus_distance_m": distance})


def test_camera_worker_honours_target_profile_and_shot_focus_distances(tmp_path):
    blender = shutil.which("blender")
    if not blender:
        installed = Path(r"D:\Blender\blender.exe")
        if not installed.is_file():
            pytest.skip("Blender executable unavailable for CPU camera probe")
        blender = str(installed)

    # Dead Air's cam_dial v2, for which a 4 m focus plane missed the dial.
    pos, target = (-0.26, 1.42, 1.0), (-0.47, 2.18, 0.91)
    cases = [
        (4.0, None, None, math.dist(pos, target)),
        (4.0, 1.2, None, 1.2),
        (4.0, 1.2, 0.5, 0.5),
        (None, 1.2, 0.5, None),
    ]
    inputs = []
    for i, (fstop, profile_distance, shot_distance, _expected) in enumerate(cases):
        path = tmp_path / str(i)
        path.mkdir()
        store, shot, token = _store_with_shot(path, create_camera_profile=False)
        store.create(CameraProfile(
            camera_id=shot.camera_profile, profile_name="Dial", camera_mode="cctv",
            field_of_view_mm=50, camera_position=pos, camera_target=target, depth_of_field=fstop,
            focus_distance_m=profile_distance,
        ))
        if shot_distance is not None:
            shot = shot.model_copy(update={**shot.next_version(), "focus_distance_m": shot_distance})
            store.revise(shot, expected_version=token)
        plan = build_scene_plan(_compose_render(store, shot))
        inputs.append([plan["scene"], plan["camera"]])

    script = f"""
import bpy, json, runpy
from mathutils import Vector
create = runpy.run_path({str(Path(worker.__file__).resolve())!r})["_create_camera"]
scene = bpy.context.scene
result = []
for scene_data, settings in json.loads({json.dumps(inputs)!r}):
    create(bpy, Vector, scene, scene_data, settings)
    dof = scene.camera.data.dof
    result.append([dof.use_dof, dof.aperture_fstop, dof.focus_distance, scene.camera.data.lens])
print("S5_CAMERA_RESULT=" + json.dumps(result))
"""
    result = subprocess.run(
        [blender, "-b", "--factory-startup", "--python-exit-code", "1",
         "--python-expr", "import sys; exec(sys.stdin.read())"],
        input=script, text=True, capture_output=True, timeout=90, check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    marker = "S5_CAMERA_RESULT="
    observed = json.loads(next(line[len(marker):] for line in result.stdout.splitlines()
                               if line.startswith(marker)))
    for (enabled, aperture, distance, lens), (fstop, _, _, expected) in zip(observed, cases, strict=True):
        assert lens == pytest.approx(50)
        assert enabled is (fstop is not None)
        if enabled:
            assert aperture == pytest.approx(fstop)
            assert distance == pytest.approx(expected)
