"""S6 item 3: per-placement ``shading_overrides`` (metallic, roughness) at the model, plan,
fingerprint and invalidation seams.

Written from the S6 brief only. An absent override changes nothing (the pinned plan hash holds);
a present one is validated to 0..1, reaches the worker plan, joins the scene fingerprint
and stales dependent shots when revised. No Blender is started.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from orchestrator.adapters.blender.scene import build_scene_plan
from orchestrator.domain.entities import AssetPlacement, Location
from orchestrator.service.compose import _asset_binding_identity, compose_render_request
from orchestrator.service.dependencies import revise_location
from tests.location_support import STATIC_PLAN_SHA256, make_location, render_request
from tests.service.test_s2b_weathering_plan_and_invalidation_spec_independent import (
    _PROP_ID,
    _ROOM_ID,
    _approved_shot,
    _asset_objects,
    _canonical,
    _plan,
    _project,
)
from tests.service.test_asset_contract import _asset, _project_store, _register_asset, _tiny_glb


def _placement(**overrides: Any) -> AssetPlacement:
    values: dict[str, Any] = {
        "asset_id": _PROP_ID, "position": (4.0, 4.0, 0.0), "dimensions": (0.4, 0.7, 1.8),
    }
    values.update(overrides)
    return AssetPlacement(**values)


# --- validation ------------------------------------------------------------------------------


def test_overrides_are_absent_by_default_and_omitted_from_dumps() -> None:
    placement = _placement()

    assert placement.shading_overrides is None
    assert "shading_overrides" not in placement.model_dump(mode="json")


@pytest.mark.parametrize("block", [
    {"metallic": 0.0}, {"roughness": 1.0}, {"metallic": 0, "roughness": 0.5}, {"metallic": 1},
])
def test_valid_overrides_are_accepted_and_kept(block: dict[str, float]) -> None:
    placement = _placement(shading_overrides=block)

    assert placement.shading_overrides is not None
    for name, value in block.items():
        assert getattr(placement.shading_overrides, name) == pytest.approx(value)


@pytest.mark.parametrize("block", [
    {"metallic": 1.01}, {"metallic": -0.01}, {"roughness": 2}, {"roughness": -1},
    {"metallic": float("nan")}, {"roughness": float("inf")}, {"metallic": "high"},
    {"metallic": True}, {"gloss": 0.5},
])
def test_invalid_overrides_are_rejected(block: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        _placement(shading_overrides=block)


# --- the pinned plan stays pinned when overrides are unused ---------------------------------


def test_scene_without_overrides_keeps_the_pinned_worker_plan() -> None:
    plan = build_scene_plan(render_request())

    assert hashlib.sha256(_canonical(plan)).hexdigest() == STATIC_PLAN_SHA256


def test_a_placement_without_overrides_adds_no_override_key_to_the_plan(tmp_path: Path) -> None:
    store = _project(tmp_path, [_placement()])

    objects = _asset_objects(_plan(store))

    assert objects
    assert "shading_overrides" not in repr(objects)


def test_weathering_alone_does_not_gain_an_override_key(tmp_path: Path) -> None:
    store = _project(tmp_path, [_placement(weathering={"dust": 0.3, "seed": 1})])

    assert "shading_overrides" not in repr(_asset_objects(_plan(store)))


# --- plan, fingerprint and invalidation -----------------------------------------------------


def test_overrides_reach_the_worker_plan_for_that_object(tmp_path: Path) -> None:
    store = _project(tmp_path, [_placement(shading_overrides={"metallic": 0.0, "roughness": 0.6})])

    (item,) = _asset_objects(_plan(store))

    found = repr(item)
    assert "shading_overrides" in found
    overrides = (item.get("weathering") or item.get("shading_overrides") or {})
    overrides = overrides.get("shading_overrides", overrides)
    assert overrides["metallic"] == 0.0
    assert overrides["roughness"] == pytest.approx(0.6)


def test_override_values_change_the_plan_bytes(tmp_path: Path) -> None:
    plain = _canonical(_plan(_project(tmp_path / "a", [_placement()])))
    zero = _canonical(_plan(_project(tmp_path / "b", [_placement(shading_overrides={"metallic": 0.0})])))
    half = _canonical(_plan(_project(tmp_path / "c", [_placement(shading_overrides={"metallic": 0.5})])))

    assert len({plain, zero, half}) == 3


def _identities(store: Any) -> set[object]:
    request = compose_render_request(
        store, shot_id="shot-1", episode_id="ep1", run_id="run-s6", mode="master",
    )
    return {_asset_binding_identity(binding) for binding in request.asset_bindings.values()}


def test_overrides_join_the_scene_fingerprint(tmp_path: Path) -> None:
    plain = _identities(_project(tmp_path / "a", [_placement()]))
    zero = _identities(_project(tmp_path / "b", [_placement(shading_overrides={"metallic": 0.0})]))
    half = _identities(_project(tmp_path / "c", [_placement(shading_overrides={"metallic": 0.5})]))
    rough = _identities(_project(tmp_path / "d", [_placement(shading_overrides={"roughness": 0.5})]))

    assert plain != zero and zero != half and half != rough


def test_an_unweathered_placement_without_overrides_keeps_its_two_item_identity(
    tmp_path: Path,
) -> None:
    identities = _identities(_project(tmp_path, [_placement()]))

    assert identities and all(len(identity) == 2 for identity in identities)


def test_two_placements_keep_their_own_overrides(tmp_path: Path) -> None:
    store = _project(tmp_path, [
        _placement(position=(1.0, 1.0, 0.0), shading_overrides={"metallic": 0.0}),
        _placement(position=(3.0, 1.0, 0.0)),
    ])

    objects = sorted(_asset_objects(_plan(store)), key=lambda item: item["location"][0])

    assert "shading_overrides" in repr(objects[0])
    assert "shading_overrides" not in repr(objects[1])


def _revise_and_stale(tmp_path: Path, before: AssetPlacement, after: AssetPlacement) -> tuple[str, ...]:
    root, store = _project_store(tmp_path)
    root.write_bytes("incoming/prop.glb", _tiny_glb((0.5, 1.0, 2.0)))
    _register_asset(root, _asset(asset_id=_PROP_ID), root.resolve("incoming/prop.glb"))
    store.create(make_location(_ROOM_ID, placements=[before]))
    _approved_shot(store, "approved-dependent", _ROOM_ID, "review-dependent")
    current, token = store.load_with_version(Location, _ROOM_ID)
    revised = current.model_copy(update={**current.next_version(), "placements": [after]})
    return revise_location(store, revised, expected_version=token)


def test_adding_an_override_stales_dependent_shots(tmp_path: Path) -> None:
    stale = _revise_and_stale(
        tmp_path, _placement(), _placement(shading_overrides={"metallic": 0.0}),
    )

    assert stale == ("approved-dependent",)


def test_changing_an_override_value_stales_dependent_shots(tmp_path: Path) -> None:
    stale = _revise_and_stale(
        tmp_path,
        _placement(shading_overrides={"metallic": 0.0}),
        _placement(shading_overrides={"metallic": 0.3}),
    )

    assert stale == ("approved-dependent",)


# --- weathering amounts still react (S6 left the machinery alone) ---------------------------


def test_changing_a_weathering_amount_still_changes_plan_and_identity(tmp_path: Path) -> None:
    a = _project(tmp_path / "a", [_placement(weathering={"dust": 0.3})])
    b = _project(tmp_path / "b", [_placement(weathering={"dust": 0.4})])

    assert _canonical(_plan(a)) != _canonical(_plan(b))
    assert _identities(a) != _identities(b)


def test_weathering_parameter_api_is_unchanged() -> None:
    from orchestrator.domain.entities import Weathering

    fields = set(Weathering.model_fields) - {"shading_overrides"}

    assert fields == {"dust", "grime", "wear", "rust", "stains", "tint", "saturation", "seed"}
    block = {"dust": 0.3, "grime": 0.4, "wear": 0.2, "rust": 0.1, "stains": 0.2,
             "tint": (0.9, 1.0, 1.1), "saturation": 0.9, "seed": 3}
    assert _placement(weathering=block).weathering is not None
