"""S2b item 1 at the planning and invalidation seams.

Written from the S2b brief only. A placement's weathering reaches the worker plan, a scene that
does not use it keeps the pinned plan bytes, and revising it stales exactly the dependent
shots. No Blender is started.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from orchestrator.adapters.blender.scene import build_scene_plan
from orchestrator.domain.base import FramingStatus, ShotStatus
from orchestrator.domain.entities import AssetPlacement, Location, Shot
from orchestrator.service.compose import compose_render_request
from orchestrator.service.dependencies import revise_location
from orchestrator.store.json_store import ProjectStore
from tests.location_support import STATIC_PLAN_SHA256, make_location, render_request
from tests.service.test_asset_contract import (
    _asset,
    _project_store,
    _register_asset,
    _tiny_glb,
)

_PROP_ID = "weathered-prop"
_ROOM_ID = "shared-living-room"


def _canonical(plan: dict[str, object]) -> bytes:
    return json.dumps(
        plan, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False,
    ).encode("utf-8")


def _placement(**overrides: Any) -> AssetPlacement:
    values: dict[str, Any] = {
        "asset_id": _PROP_ID, "position": (4.0, 4.0, 0.0), "dimensions": (0.4, 0.7, 1.8),
    }
    values.update(overrides)
    return AssetPlacement(**values)


def _project(tmp_path: Path, placements: list[AssetPlacement]) -> ProjectStore:
    root, store = _project_store(tmp_path / "project")
    root.write_bytes("incoming/prop.glb", _tiny_glb((0.5, 1.0, 2.0)))
    _register_asset(root, _asset(asset_id=_PROP_ID), root.resolve("incoming/prop.glb"))
    return _install_location(store, placements)


def _install_location(store: ProjectStore, placements: list[AssetPlacement]) -> ProjectStore:
    from tests.location_support import seed_structure_build

    location = make_location(_ROOM_ID, placements=placements)
    store.create(location)
    seed_structure_build(store, store.load(Location, _ROOM_ID))
    shot = store.load(Shot, "shot-1", episode_id="ep1")
    store.revise(
        shot.model_copy(update={**shot.next_version(), "location_id": _ROOM_ID}),
        expected_version=shot.version,
    )
    return store


def _plan(store: ProjectStore) -> dict[str, Any]:
    request = compose_render_request(
        store, shot_id="shot-1", episode_id="ep1", run_id="run-s2b", mode="master",
    )
    return build_scene_plan(request)


def _asset_objects(plan: dict[str, Any]) -> list[dict[str, Any]]:
    return [item for item in plan["scene"]["objects"] if item.get("asset_id") == _PROP_ID]


# --- scenes that do not use weathering are byte-for-byte what they were -------------------


def test_scene_without_weathering_keeps_the_pinned_worker_plan() -> None:
    plan = build_scene_plan(render_request())

    observed = hashlib.sha256(_canonical(plan)).hexdigest()
    assert observed == STATIC_PLAN_SHA256, (
        f"adding weathering changed a plan that does not use it: {observed}"
    )


def test_a_plain_placement_adds_no_weathering_key_to_the_worker_plan(tmp_path: Path) -> None:
    store = _project(tmp_path, [_placement()])

    objects = _asset_objects(_plan(store))

    assert objects, "the placed asset did not reach the worker plan"
    assert all("weathering" not in item or item["weathering"] is None for item in objects)


def test_a_plain_placement_keeps_its_plan_bytes_across_builds(tmp_path: Path) -> None:
    store = _project(tmp_path, [_placement()])

    assert _canonical(_plan(store)) == _canonical(_plan(store))


# --- weathering reaches the worker ----------------------------------------------------------


def test_weathering_reaches_the_worker_plan_for_that_object(tmp_path: Path) -> None:
    store = _project(tmp_path, [_placement(weathering={"dust": 0.6, "grime": 0.3, "seed": 11})])

    (item,) = _asset_objects(_plan(store))

    assert item["weathering"]["dust"] == pytest.approx(0.6)
    assert item["weathering"]["grime"] == pytest.approx(0.3)
    assert item["weathering"]["seed"] == 11


def test_plan_with_weathering_differs_from_the_same_scene_without_it(tmp_path: Path) -> None:
    plain = _canonical(_plan(_project(tmp_path / "a", [_placement()])))
    aged = _canonical(_plan(_project(tmp_path / "b", [_placement(weathering={"dust": 0.5})])))

    assert plain != aged


def test_weathering_plans_are_repeatable_and_seed_sensitive(tmp_path: Path) -> None:
    store = _project(tmp_path / "x", [_placement(weathering={"dust": 0.5, "seed": 1})])
    other = _project(tmp_path / "y", [_placement(weathering={"dust": 0.5, "seed": 2})])

    assert _canonical(_plan(store)) == _canonical(_plan(store))
    assert _canonical(_plan(store)) != _canonical(_plan(other))


def test_two_placements_of_one_asset_each_keep_their_own_weathering(tmp_path: Path) -> None:
    store = _project(tmp_path, [
        _placement(position=(1.0, 1.0, 0.0), weathering={"dust": 0.2, "seed": 1}),
        _placement(position=(3.0, 1.0, 0.0), weathering={"dust": 0.9, "seed": 2}),
        _placement(position=(5.0, 1.0, 0.0)),
    ])

    objects = sorted(_asset_objects(_plan(store)), key=lambda item: item["location"][0])

    assert len(objects) == 3
    assert objects[0]["weathering"]["dust"] == pytest.approx(0.2)
    assert objects[0]["weathering"]["seed"] == 1
    assert objects[1]["weathering"]["dust"] == pytest.approx(0.9)
    assert objects[1]["weathering"]["seed"] == 2
    assert objects[2].get("weathering") is None


# --- invalidation -----------------------------------------------------------------------------


def _approved_shot(store: ProjectStore, shot_id: str, location_id: str, review_id: str) -> None:
    from datetime import UTC, datetime

    from orchestrator.domain.entities import Review
    from orchestrator.service.approval import approve_shot

    shot = Shot(
        shot_id=shot_id, episode_id="ep1", location_id=location_id,
        dependencies=[location_id], duration_sec=4.0, camera_profile="dvr-2005",
    )
    store.create(shot)
    for status in (
        ShotStatus.PLANNED, ShotStatus.BLOCKING, ShotStatus.BUILDING, ShotStatus.REVIEW,
    ):
        changes: dict[str, object] = {"status": status}
        if status is ShotStatus.BUILDING:
            changes["framing_status"] = FramingStatus.APPROVED
        shot = shot.model_copy(update=changes)
        store.update(
            shot,
            expected_version=store.load_with_version(Shot, shot_id, episode_id="ep1")[1],
        )
    store.save(Review(
        review_id=review_id, target_id=shot_id, target_version=shot.version,
        target_kind="shot", episode_id="ep1", actor="creator",
        created_at=datetime.now(UTC), approval_state=ShotStatus.APPROVED,
    ), expected_version=0)
    approve_shot(
        store, shot_id, episode_id="ep1", review_id=review_id,
        expected_version=store.load_with_version(Shot, shot_id, episode_id="ep1")[1],
    )


def test_revising_weathering_stales_dependent_approved_shots_and_not_unrelated_ones(
    tmp_path: Path,
) -> None:
    root, store = _project_store(tmp_path / "invalidate")
    root.write_bytes("incoming/prop.glb", _tiny_glb((0.5, 1.0, 2.0)))
    _register_asset(root, _asset(asset_id=_PROP_ID), root.resolve("incoming/prop.glb"))
    store.create(make_location(_ROOM_ID, placements=[_placement(weathering={"dust": 0.2})]))
    _approved_shot(store, "approved-dependent", _ROOM_ID, "review-dependent")
    _approved_shot(store, "approved-unrelated", "different-room", "review-unrelated")
    current, token = store.load_with_version(Location, _ROOM_ID)
    revised = current.model_copy(update={
        **current.next_version(),
        "placements": [_placement(weathering={"dust": 0.2, "grime": 0.8})],
    })

    stale = revise_location(store, revised, expected_version=token)

    assert stale == ("approved-dependent",)
    assert store.load(Shot, "approved-dependent", episode_id="ep1").status is ShotStatus.STALE
    assert store.load(Shot, "approved-unrelated", episode_id="ep1").status is ShotStatus.APPROVED


def test_adding_weathering_to_a_plain_placement_also_stales_dependents(tmp_path: Path) -> None:
    root, store = _project_store(tmp_path / "add")
    root.write_bytes("incoming/prop.glb", _tiny_glb((0.5, 1.0, 2.0)))
    _register_asset(root, _asset(asset_id=_PROP_ID), root.resolve("incoming/prop.glb"))
    store.create(make_location(_ROOM_ID, placements=[_placement()]))
    _approved_shot(store, "approved-dependent", _ROOM_ID, "review-dependent")
    current, token = store.load_with_version(Location, _ROOM_ID)
    revised = current.model_copy(update={
        **current.next_version(),
        "placements": [_placement(weathering={"dust": 0.5})],
    })

    stale = revise_location(store, revised, expected_version=token)

    assert stale == ("approved-dependent",)
