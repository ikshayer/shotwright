"""S3 item 8: build_scene placement warnings for implausible scale. Warnings only, never refusals.

Written from the S3 brief only. The worker's placement report is driven with the same
axis-aligned-box fakes as the S2a worker tests; Blender itself is never started.
"""

from __future__ import annotations

import json
import sys
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from tests.adapters.blender.test_s2a_worker_checks_spec_independent import (
    FLOOR,
    Vec,
    _worker,
    entry,
)

REGION_PROPERTY = "shotwright_interior_regions_json"


def _scene_with(regions: list[dict[str, Any]] | None) -> SimpleNamespace:
    store: dict[str, Any] = {}
    if regions is not None:
        store[REGION_PROPERTY] = json.dumps(
            {"schema_version": 1, "regions": regions}, sort_keys=True, separators=(",", ":"),
        )
    return SimpleNamespace(get=lambda key, default=None: store.get(key, default))


def _room(**overrides: Any) -> dict[str, Any]:
    region = {
        "id": "room", "xy_min_m": [0.0, 0.0], "xy_max_m": [4.0, 4.0],
        "floor_z_m": 0.0, "ceiling_z_m": 2.4,
    }
    region.update(overrides)
    return region


def _report(
    entries: list[dict[str, Any]], name: str, *, scale: list[float] | None = None,
    scene: Any = None,
) -> dict[str, Any]:
    bounds: dict[str, Any] = {
        "object_name": name, "asset_id": f"asset-{name}", "anchor": "base_center",
        "fit_mode": "exact",
    }
    if scale is not None:
        bounds["fit_scale_factors"] = scale
    metadata: dict[str, Any] = {"asset_bounds": [bounds]}
    kwargs: dict[str, Any] = {} if scene is None else {"scene": scene}
    _worker()._placement_report(entries, 1, metadata, Vec, max_distance=100.0, **kwargs)
    return metadata


def _prop(name: str, lo: tuple[float, float, float], hi: tuple[float, float, float]):
    return [entry("Floor", *FLOOR, structure=True), entry(name, lo, hi)]


def _text(metadata: dict[str, Any]) -> str:
    return " | ".join(str(message) for message in metadata.get("warnings", [])).casefold()


# --- non-uniform scale -----------------------------------------------------------------------


def test_a_non_uniform_fit_over_1_25_warns_naming_the_axes_and_the_ratio() -> None:
    metadata = _report(_prop("Table", (1.0, 1.0, 0.002), (2.0, 2.0, 0.8)), "Table",
                       scale=[1.5, 1.0, 1.0])

    text = _text(metadata)
    assert "uniform" in text
    assert "1.5" in text
    assert " x " in f" {text} " or "x and y" in text or "x/y" in text or "x,y" in text
    assert metadata["warning_details"], "structured warning details must exist"
    detail = json.dumps(metadata["warning_details"]).casefold()
    assert "1.5" in detail


def test_the_warning_names_the_two_axes_that_differ() -> None:
    metadata = _report(_prop("Shelf", (1.0, 1.0, 0.002), (2.0, 2.0, 1.8)), "Shelf",
                       scale=[1.0, 1.0, 1.6])

    text = _text(metadata)
    assert "z" in text and "1.6" in text


@pytest.mark.parametrize("scale", [[1.0, 1.0, 1.0], [0.4, 0.4, 0.4], [1.2, 1.0, 1.0], [1.25, 1.0, 1.0]])
def test_a_ratio_of_at_most_1_25_does_not_warn(scale: list[float]) -> None:
    metadata = _report(_prop("Chair", (1.0, 1.0, 0.002), (1.5, 1.5, 0.9)), "Chair", scale=scale)

    assert "uniform" not in _text(metadata)


def test_a_uniform_shrink_to_fit_does_not_warn_however_large_the_change() -> None:
    metadata = _report(_prop("Dresser", (1.0, 1.0, 0.002), (1.5, 1.5, 1.0)), "Dresser",
                       scale=[0.39, 0.39, 0.39])

    assert "uniform" not in _text(metadata)


def test_a_non_uniform_scale_never_refuses_and_still_reports_the_placement() -> None:
    metadata = _report(_prop("Table", (1.0, 1.0, 0.002), (2.0, 2.0, 0.8)), "Table",
                       scale=[2.0, 1.0, 1.0])

    assert metadata["placement_report"][0]["object_name"] == "Table"
    assert "placement_report_failed" not in json.dumps(metadata.get("warning_details", []))


def test_a_missing_scale_record_is_not_an_error() -> None:
    metadata = _report(_prop("Table", (1.0, 1.0, 0.002), (2.0, 2.0, 0.8)), "Table", scale=None)

    assert metadata["placement_report"][0]["object_name"] == "Table"
    assert "uniform" not in _text(metadata)


def test_the_recorded_asset_bounds_carry_the_fit_scale_that_triggers_the_warning() -> None:
    """The worker's own record of an asset exposes the per-axis scale the warning reads."""
    worker = _worker()
    obj = SimpleNamespace(scale=(1.5, 1.0, 1.0), get=lambda _key, default=None: default)
    mesh = SimpleNamespace(
        type="MESH", matrix_world=SimpleNamespace(__matmul__=None),
        bound_box=[(0, 0, 0), (1, 1, 1)],
    )

    class _World:
        def __matmul__(self, corner: Any) -> Vec:
            return Vec(corner)

    mesh.matrix_world = _World()
    metadata: dict[str, Any] = {"asset_bounds": []}
    spec = {"name": "Table", "asset_id": "table", "fit_mode": "exact"}

    worker._record_asset_bounds(metadata, obj, [mesh], spec, Vec)
    recorded = metadata["asset_bounds"][0]
    flat = json.dumps(recorded)

    assert any(
        isinstance(value, list) and sorted(value) == [1.0, 1.0, 1.5]
        for value in recorded.values()
    ), f"no per-axis scale in the asset record: {flat}"


# --- room height and footprint ------------------------------------------------------------------


def _declare_helper_result(*calls: tuple[Any, ...]) -> SimpleNamespace:
    """Run the sandbox helper source (as the Location script sees it) against a fake scene."""
    from orchestrator.adapters.blender.location_builder import LocationBuildAdapter

    store: dict[str, Any] = {}

    class _Scene:
        def get(self, key: str, default: Any = None) -> Any:
            return store.get(key, default)

        def __setitem__(self, key: str, value: Any) -> None:
            store[key] = value

    scene = _Scene()
    fake_bpy = ModuleType("bpy")
    fake_bpy.context = SimpleNamespace(scene=scene)  # type: ignore[attr-defined]
    namespace: dict[str, Any] = {}
    previous = sys.modules.get("bpy")
    sys.modules["bpy"] = fake_bpy
    try:
        exec(LocationBuildAdapter._asset_helper_source({}), namespace)  # noqa: S102 - trusted source.
        for call in calls:
            namespace["declare_interior_region"](*call)
    finally:
        if previous is None:
            sys.modules.pop("bpy", None)
        else:
            sys.modules["bpy"] = previous
    return scene


def test_an_asset_taller_than_the_declared_ceiling_warns_with_both_heights() -> None:
    metadata = _report(
        _prop("Dresser", (1.0, 1.0, 0.002), (1.6, 1.5, 2.57)), "Dresser",
        scene=_scene_with([_room()]),
    )

    text = _text(metadata)
    assert "2.57" in text and "2.4" in text
    assert "ceiling" in text or "clearance" in text or "height" in text


def test_an_asset_that_fits_under_the_ceiling_gets_no_room_warning() -> None:
    metadata = _report(
        _prop("Wardrobe", (1.0, 1.0, 0.002), (1.6, 1.5, 2.0)), "Wardrobe",
        scene=_scene_with([_room()]),
    )

    assert not metadata.get("warnings")


def test_an_asset_wider_than_the_declared_room_warns_about_the_footprint() -> None:
    metadata = _report(
        _prop("Table", (-0.5, 1.0, 0.002), (4.6, 1.8, 0.8)), "Table",
        scene=_scene_with([_room()]),
    )

    text = _text(metadata)
    assert "footprint" in text
    assert "x" in text


def test_room_warnings_never_refuse_and_still_report_the_placement() -> None:
    metadata = _report(
        _prop("Dresser", (1.0, 1.0, 0.002), (1.6, 1.5, 2.57)), "Dresser",
        scene=_scene_with([_room()]),
    )

    assert metadata["placement_report"][0]["object_name"] == "Dresser"
    assert "placement_report_failed" not in json.dumps(metadata.get("warning_details", []))


def test_nothing_declared_means_no_room_warnings_whatever_the_size() -> None:
    huge = _prop("Dresser", (1.0, 1.0, 0.002), (9.0, 9.0, 12.0))

    undeclared = _report(huge, "Dresser", scene=_scene_with(None))
    no_scene = _report(huge, "Dresser")

    for metadata in (undeclared, no_scene):
        text = _text(metadata)
        assert "ceiling" not in text
        assert "clearance" not in text
        assert "footprint" not in text


def test_a_region_declared_through_the_location_script_helper_is_read_by_the_worker() -> None:
    scene = _declare_helper_result(("living", [0.0, 0.0], [4.0, 4.0], 0.0, 2.4))

    metadata = _report(
        _prop("Dresser", (1.0, 1.0, 0.002), (1.6, 1.5, 2.57)), "Dresser", scene=scene,
    )

    assert "2.57" in _text(metadata)


@pytest.mark.parametrize("bad", [
    ("r", [0.0, 0.0], [4.0, 4.0], 2.4, 0.0),       # ceiling below floor
    ("r", [4.0, 0.0], [0.0, 4.0], 0.0, 2.4),       # inverted footprint
    ("r", [0.0, 0.0], [4.0, 4.0], float("nan"), 2.4),
])
def test_the_helper_rejects_an_impossible_room(bad: tuple[Any, ...]) -> None:
    with pytest.raises(ValueError):
        _declare_helper_result(bad)
