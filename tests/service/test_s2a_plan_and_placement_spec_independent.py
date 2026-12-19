"""S2a items 2, 3 (plan level) and 4 (semantics) and 5 (stale/environment bugs).

Written from the S2a brief only. Composition and planning are pure functions over the
store and typed requests; no Blender or GPU is started.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from orchestrator.adapters.blender.runner import BlenderAdapter
from orchestrator.adapters.blender.scene import (
    MaterialSpec,
    ObjectSpec,
    SceneSpec,
    build_scene_plan,
)
from orchestrator.domain.base import ShotStatus
from orchestrator.domain.entities import (
    Asset,
    AssetPlacement,
    CameraProfile,
    EnvironmentBinding,
    Episode,
    Job,
    Location,
    Project,
    Shot,
    ShotOutput,
    ShotOutputKind,
)
from orchestrator.domain.state import TransitionContext, check_transition
from orchestrator.platform.containment import ProjectRoot
from orchestrator.platform.settings import parse_settings
from orchestrator.service.compose import compose_render_request, compose_scene_for_location
from orchestrator.service.dependencies import revise_camera_profile
from orchestrator.store.json_store import ProjectStore
from tests.location_support import (
    DEFAULT_BOUNDS,
    FakeSceneWorkerPopen,
    create_built_location,
    make_location,
    render_request,
    seed_structure_build,
)

CAMERA_POSITION = (0.0, -4.0, 1.5)


def _profile(camera_id: str = "cam-a", **overrides: Any) -> CameraProfile:
    values: dict[str, Any] = {
        "camera_id": camera_id,
        "profile_name": f"Profile {camera_id}",
        "camera_mode": "cctv",
        "camera_position": CAMERA_POSITION,
    }
    values.update(overrides)
    return CameraProfile(**values)


def _advance(store: ProjectStore, shot: Shot, target: ShotStatus) -> Shot:
    path = {
        ShotStatus.DRAFT: ShotStatus.PLANNED,
        ShotStatus.PLANNED: ShotStatus.BLOCKING,
        ShotStatus.BLOCKING: ShotStatus.BUILDING,
        ShotStatus.BUILDING: ShotStatus.REVIEW,
    }
    while shot.status is not target:
        nxt = path[shot.status]
        check_transition(shot.status, nxt, TransitionContext(framing_status=shot.framing_status))
        _head, token = store.load_with_version(Shot, shot.shot_id, episode_id=shot.episode_id)
        store.update(shot.model_copy(update={"status": nxt}), expected_version=token)
        shot = store.load(Shot, shot.shot_id, episode_id=shot.episode_id)
    return shot


def _store(root: Path, *cameras: CameraProfile) -> ProjectStore:
    store = ProjectStore(ProjectRoot(root))
    store.save(Project(project_id="p1", title="S2a", output_profile="dvr-2005"), expected_version=0)
    store.save(
        Episode(episode_id="ep1", project_id="p1", number=1, duration_target_sec=30),
        expected_version=0,
    )
    for camera in cameras:
        store.create(camera)
    return store


def _shot(store: ProjectStore, shot_id: str, camera_id: str, **overrides: Any) -> Shot:
    shot = Shot(
        shot_id=shot_id, episode_id="ep1", location_id="loc-test", duration_sec=2.0,
        camera_profile=camera_id, **overrides,
    )
    store.create(shot)
    return shot


def _compose(store: ProjectStore, shot_id: str, mode: str, **options: Any):
    return compose_render_request(
        store, shot_id=shot_id, episode_id="ep1", run_id="run-aaaa", mode=mode,
        render_options=options or None,
    )


# --- 2. masters follow the camera profile ------------------------------------------------


@pytest.mark.parametrize(
    ("resolution", "aspect", "fps"),
    [
        ((1920, 1080), "16:9", 24),
        ((1080, 1920), "9:16", 30),
        ((1920, 804), "239:100", 24),
        ((1280, 720), "16:9", 25),
        ((320, 240), "4:3", 12),
        ((2048, 2048), "1:1", 48),
    ],
)
def test_master_plan_follows_the_camera_profile_resolution_aspect_and_fps(
    tmp_path: Path, resolution: tuple[int, int], aspect: str, fps: int,
) -> None:
    store = _store(tmp_path, _profile(
        storage_resolution=resolution, display_aspect_ratio=aspect, fps=fps,
    ))
    create_built_location(store)
    _shot(store, "s1", "cam-a")

    plan = build_scene_plan(_compose(store, "s1", "master"))

    assert (plan["width"], plan["height"]) == resolution
    assert plan["display_aspect_ratio"] == aspect
    assert plan["fps"] == pytest.approx(fps)
    if (resolution, fps) != ((1024, 768), 60):
        assert (plan["width"], plan["height"]) != (1024, 768) or resolution == (1024, 768)
        assert plan["fps"] != 60 or fps == 60


def test_master_below_1280x960_in_4_3_is_not_forced_up(tmp_path: Path) -> None:
    store = _store(tmp_path, _profile(
        storage_resolution=(640, 480), display_aspect_ratio="4:3", fps=12,
    ))
    create_built_location(store)
    _shot(store, "s1", "cam-a")

    plan = build_scene_plan(_compose(store, "s1", "master"))

    assert (plan["width"], plan["height"]) == (640, 480)
    assert plan["fps"] == pytest.approx(12)


def test_master_request_options_override_the_profile(tmp_path: Path) -> None:
    store = _store(tmp_path, _profile(
        storage_resolution=(1920, 1080), display_aspect_ratio="16:9", fps=24,
    ))
    create_built_location(store)
    _shot(store, "s1", "cam-a")

    plan = build_scene_plan(_compose(store, "s1", "master", width=1280, height=720, fps=30))

    assert (plan["width"], plan["height"]) == (1280, 720)
    assert plan["fps"] == pytest.approx(30)


def test_preview_engine_and_samples_are_not_silently_rewritten(tmp_path: Path) -> None:
    store = _store(tmp_path, _profile())
    create_built_location(store)
    _shot(store, "s1", "cam-a")

    plan = build_scene_plan(_compose(store, "s1", "preview", engine="eevee", samples=8))

    assert plan["engine"] == "eevee"
    assert plan["samples"] == 8


def test_master_engine_and_samples_follow_the_request(tmp_path: Path) -> None:
    store = _store(tmp_path, _profile())
    create_built_location(store)
    _shot(store, "s1", "cam-a")

    plan = build_scene_plan(_compose(store, "s1", "master", engine="cycles", samples=64))

    assert plan["engine"] == "cycles"
    assert plan["samples"] == 64


def test_preview_default_remains_a_quick_flat_workbench_framing_view(tmp_path: Path) -> None:
    store = _store(tmp_path, _profile())
    create_built_location(store)
    _shot(store, "s1", "cam-a")

    plan = build_scene_plan(_compose(store, "s1", "preview"))

    assert plan["engine"] == "workbench"
    assert plan["mode"] == "preview"


# --- 1. still plan -------------------------------------------------------------------------


def test_still_plan_defaults_to_clean_cycles_with_denoise(tmp_path: Path) -> None:
    store = _store(tmp_path, _profile())
    create_built_location(store)
    _shot(store, "s1", "cam-a")

    plan = build_scene_plan(_compose(store, "s1", "still"))

    assert plan["mode"] == "still"
    assert plan["engine"] == "cycles"
    assert 256 <= plan["samples"] <= 1024
    settings = plan["render_settings"]
    assert settings["denoise"] is True
    assert settings["adaptive_sampling"] is True


def test_still_plan_accepts_every_requested_control(tmp_path: Path) -> None:
    store = _store(tmp_path, _profile())
    create_built_location(store)
    _shot(store, "s1", "cam-a")

    plan = build_scene_plan(_compose(
        store, "s1", "still", engine="eevee", samples=96, width=2390, height=1000,
        display_aspect_ratio="239:100", view_transform="Filmic", exposure=0.5,
        denoise=False, frame=2,
    ))

    assert plan["engine"] == "eevee"
    assert plan["samples"] == 96
    assert (plan["width"], plan["height"]) == (2390, 1000)
    assert plan["display_aspect_ratio"] == "239:100"
    assert plan["render_frames"] == [2]
    settings = plan["render_settings"]
    assert settings["view_transform"] == "Filmic"
    assert settings["exposure"] == pytest.approx(0.5)
    assert settings["denoise"] is False


def test_still_plan_supports_portrait_and_cycles_controls(tmp_path: Path) -> None:
    store = _store(tmp_path, _profile())
    create_built_location(store)
    _shot(store, "s1", "cam-a")

    plan = build_scene_plan(_compose(
        store, "s1", "still", engine="cycles", width=1080, height=1920,
        display_aspect_ratio="9:16", samples=512, adaptive_threshold=0.005, max_bounces=6,
    ))

    assert (plan["width"], plan["height"]) == (1080, 1920)
    assert plan["samples"] == 512
    assert plan["render_settings"]["adaptive_threshold"] == pytest.approx(0.005)
    assert plan["render_settings"]["max_bounces"] == 6


def test_still_without_color_overrides_leaves_the_scene_look_alone(tmp_path: Path) -> None:
    store = _store(tmp_path, _profile())
    create_built_location(store)
    _shot(store, "s1", "cam-a")

    settings = build_scene_plan(_compose(store, "s1", "still"))["render_settings"]

    assert settings["view_transform"] is None
    assert settings["exposure"] is None
    assert settings["gamma"] is None


@pytest.mark.parametrize("bad", [{"width": 0, "height": 100}, {"width": 100, "height": -1}])
def test_still_rejects_non_positive_dimensions(tmp_path: Path, bad: dict[str, int]) -> None:
    store = _store(tmp_path, _profile())
    create_built_location(store)
    _shot(store, "s1", "cam-a")

    with pytest.raises((ValidationError, ValueError)):
        _compose(store, "s1", "still", **bad)


def test_still_rejects_an_over_limit_pixel_count(tmp_path: Path) -> None:
    store = _store(tmp_path, _profile())
    create_built_location(store)
    _shot(store, "s1", "cam-a")

    with pytest.raises((ValidationError, ValueError)):
        _compose(store, "s1", "still", width=20_000, height=20_000)


# --- 3. physical checks are warnings, true impossibilities still refuse ---------------------


def test_camera_position_equal_to_target_is_still_refused_on_the_profile() -> None:
    with pytest.raises(ValidationError):
        _profile(camera_target=CAMERA_POSITION)


def test_camera_position_equal_to_scene_target_is_still_refused_by_the_plan() -> None:
    scene = SceneSpec(
        materials=(), objects=(), lights=(),
        camera_location=None, camera_target=CAMERA_POSITION,
    )
    with pytest.raises(ValueError):
        build_scene_plan(render_request(
            scene=scene, camera_profile=_profile(), mode="master",
        ))


def test_scene_with_camera_location_equal_to_target_is_still_refused() -> None:
    with pytest.raises(ValidationError):
        SceneSpec(
            materials=(), objects=(), lights=(),
            camera_location=CAMERA_POSITION, camera_target=CAMERA_POSITION,
        )


def test_camera_inside_a_solid_does_not_stop_the_plan() -> None:
    scene = SceneSpec(
        materials=(MaterialSpec(name="Wood", color=(0.4, 0.3, 0.2, 1.0)),),
        objects=(ObjectSpec(
            name="Wardrobe", kind="box", location=CAMERA_POSITION,
            dimensions=(3.0, 3.0, 3.0), material="Wood",
        ),),
        lights=(),
        camera_location=None,
        camera_target=(0.0, 0.0, 1.0),
    )

    plan = build_scene_plan(render_request(
        scene=scene, camera_profile=_profile(), mode="master",
    ))

    assert plan["scene"]["objects"][0]["name"] == "Wardrobe"


def test_camera_looking_at_nothing_does_not_stop_the_plan() -> None:
    scene = SceneSpec(
        materials=(), objects=(), lights=(), camera_location=None, camera_target=(0.0, 50.0, 1.0),
    )

    plan = build_scene_plan(render_request(
        scene=scene, camera_profile=_profile(), mode="still",
    ))

    assert plan["mode"] == "still"


# --- 4. placement semantics ----------------------------------------------------------------


def _placement(**overrides: Any) -> AssetPlacement:
    values: dict[str, Any] = {
        "asset_id": "chair", "position": (1.0, 2.0, 0.5), "dimensions": (0.5, 0.5, 1.0),
    }
    values.update(overrides)
    return AssetPlacement(**values)


def test_anchor_defaults_to_bbox_center_which_keeps_the_old_meaning() -> None:
    assert _placement().anchor == "bbox_center"


@pytest.mark.parametrize("anchor", ["bbox_center", "base_center", "origin"])
def test_each_anchor_option_is_accepted(anchor: str) -> None:
    assert _placement(anchor=anchor).anchor == anchor


def test_unknown_anchor_is_rejected() -> None:
    with pytest.raises(ValidationError):
        _placement(anchor="top_left")


def test_legacy_projects_without_an_anchor_still_load() -> None:
    legacy = {
        "asset_id": "chair", "position": [1, 2, 0.5], "dimensions": [0.5, 0.5, 1.0],
        "rotation": [0, 0, 1.5],
    }
    placement = AssetPlacement.model_validate(legacy)
    assert placement.anchor == "bbox_center"
    assert placement.rotation == (0.0, 0.0, 1.5)


def test_rotation_degrees_is_accepted_without_the_legacy_field() -> None:
    placement = _placement(rotation_degrees=(0.0, 0.0, 90.0))
    assert placement.rotation_degrees == (0.0, 0.0, 90.0)


def test_setting_both_rotation_forms_is_an_error() -> None:
    with pytest.raises(ValidationError):
        _placement(rotation=(0.0, 0.0, 1.0), rotation_degrees=(0.0, 0.0, 90.0))


def test_composed_scene_converts_rotation_degrees_to_radians() -> None:
    location = make_location(placements=[
        _placement(rotation_degrees=(0.0, 0.0, 90.0)),
    ])
    scene = compose_scene_for_location(location, bounds=DEFAULT_BOUNDS)

    assert scene.objects[0].rotation == pytest.approx((0.0, 0.0, math.pi / 2))


def test_composed_scene_keeps_legacy_rotation_as_radians() -> None:
    location = make_location(placements=[_placement(rotation=(0.0, 0.0, 1.5))])
    scene = compose_scene_for_location(location, bounds=DEFAULT_BOUNDS)

    assert scene.objects[0].rotation == pytest.approx((0.0, 0.0, 1.5))


@pytest.mark.parametrize("anchor", ["bbox_center", "base_center", "origin"])
def test_composed_scene_carries_the_anchor(anchor: str) -> None:
    location = make_location(placements=[_placement(anchor=anchor)])
    scene = compose_scene_for_location(location, bounds=DEFAULT_BOUNDS)

    assert scene.objects[0].anchor == anchor


def test_default_composed_anchor_is_the_legacy_bbox_center() -> None:
    location = make_location(placements=[_placement()])
    scene = compose_scene_for_location(location, bounds=DEFAULT_BOUNDS)

    assert scene.objects[0].anchor == "bbox_center"


def test_worker_plan_carries_each_object_anchor(tmp_path: Path) -> None:
    from tests.location_support import primitive_scene

    base = primitive_scene()
    objects = (
        ObjectSpec(name="Base", kind="box", location=(0.0, 0.0, 0.0),
                   dimensions=(1.0, 1.0, 1.0), anchor="base_center", material="Plaster"),
        ObjectSpec(name="Orig", kind="box", location=(1.0, 0.0, 0.0),
                   dimensions=(1.0, 1.0, 1.0), anchor="origin", material="Plaster"),
    )
    scene = base.model_copy(update={"objects": objects})

    plan = build_scene_plan(render_request(scene=scene, mode="master"))

    by_name = {item["name"]: item for item in plan["scene"]["objects"]}
    assert by_name["Base"]["anchor"] == "base_center"
    assert by_name["Orig"]["anchor"] == "origin"


# --- 5. bugs --------------------------------------------------------------------------------


def test_location_environment_survives_the_scene_round_trip_into_a_preview(
    tmp_path: Path,
) -> None:
    """Regression: setting Location.environment made render_preview fail 422."""
    store = _store(tmp_path, _profile())
    root = store._root
    radiance = b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 1 +X 1\n" + bytes((128, 96, 64, 129))
    root.write_bytes("assets/sky.hdr", radiance)
    store.save(Asset(
        asset_id="sky", type="hdri", generated=False, file_path="assets/sky.hdr",
        checksum=hashlib.sha256(radiance).hexdigest(), provider="polyhaven",
        license="CC0-1.0", attribution="Poly Haven", source_url="https://polyhaven.com/a/sky",
    ), expected_version=0)
    location = make_location(environment=EnvironmentBinding(asset_id="sky", strength=0.5))
    store.create(location)
    seed_structure_build(store, store.load(Location, location.location_id))
    shot = _shot(store, "s1", "cam-a")

    build_request = _compose(store, "s1", "master")
    exe = root.write_bytes("fake-blender.exe", b"not an executable")
    settings = parse_settings({
        "project_root": str(root.path), "binaries": {"blender_exe": str(exe)},
    })
    adapter = BlenderAdapter(root, settings, popen=FakeSceneWorkerPopen())
    result = adapter.assemble_scene(build_request, Job(
        job_id="job-scene", type="scene", shot_id=shot.shot_id, run_id=build_request.run_id,
    ))
    store.append_shot_output(
        ShotOutput(
            output_id="scene-1", episode_id="ep1", shot_id="s1", record_version=shot.version,
            kind=ShotOutputKind.SCENE, relative_path=result.scene_path,
            content_sha256=hashlib.sha256(root.resolve(result.scene_path).read_bytes()).hexdigest(),
        ),
        expected_version=0,
    )

    for mode in ("preview", "still", "master"):
        consumed = compose_render_request(
            store, shot_id="s1", episode_id="ep1", run_id=f"run-{mode}", mode=mode,
            require_built_scene=True,
        )
        assert consumed.scene.environment is not None
        assert consumed.scene.environment.asset_id == "sky"


def _review_shot(store: ProjectStore, shot_id: str, camera_id: str) -> Shot:
    shot = _shot(store, shot_id, camera_id)
    return _advance(store, shot, ShotStatus.REVIEW)


@pytest.mark.parametrize(
    "change",
    [
        {"fps": 30},
        {"storage_resolution": (1280, 720), "display_aspect_ratio": "16:9"},
    ],
)
def test_revising_a_camera_profile_marks_its_shots_stale_and_not_unrelated_ones(
    tmp_path: Path, change: dict[str, Any],
) -> None:
    store = _store(tmp_path, _profile("cam-a"), _profile("cam-b"))
    create_built_location(store)
    _review_shot(store, "uses-a", "cam-a")
    _review_shot(store, "uses-b", "cam-b")
    before, token = store.load_with_version(CameraProfile, "cam-a")
    revised = before.model_copy(update={**before.next_version(), **change})

    revise_camera_profile(store, revised, expected_version=token)

    assert store.load(Shot, "uses-a", episode_id="ep1").status in {
        ShotStatus.STALE, ShotStatus.POST_STALE,
    }
    assert store.load(Shot, "uses-b", episode_id="ep1").status is ShotStatus.REVIEW


def test_revising_a_camera_profile_does_not_touch_shots_not_yet_rendered(
    tmp_path: Path,
) -> None:
    store = _store(tmp_path, _profile("cam-a"))
    create_built_location(store)
    _shot(store, "draft", "cam-a")
    before, token = store.load_with_version(CameraProfile, "cam-a")

    revise_camera_profile(
        store, before.model_copy(update={**before.next_version(), "fps": 30}),
        expected_version=token,
    )

    assert store.load(Shot, "draft", episode_id="ep1").status is ShotStatus.DRAFT
