"""S2b item 1: ``AssetPlacement.weathering`` as a domain field.

Written from the S2b brief only: an optional block on a placement with dust, grime, wear, rust
and stains in 0..1, an optional RGB ``tint``, a ``saturation`` multiply and an integer ``seed``.
No Blender is started.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from orchestrator.domain.entities import AssetPlacement, Location
from orchestrator.platform.containment import ProjectRoot
from orchestrator.store.json_store import ProjectStore
from tests.location_support import make_location

AMOUNTS = ("dust", "grime", "wear", "rust", "stains")


def _placement(**overrides: Any) -> AssetPlacement:
    values: dict[str, Any] = {
        "asset_id": "chair", "position": (1.0, 2.0, 0.5), "dimensions": (0.5, 0.5, 1.0),
    }
    values.update(overrides)
    return AssetPlacement(**values)


def test_weathering_is_absent_by_default() -> None:
    assert _placement().weathering is None


def test_a_placement_without_weathering_dumps_without_inventing_one() -> None:
    dumped = _placement().model_dump(mode="json")

    assert dumped.get("weathering") is None


def test_full_weathering_block_is_accepted_and_kept() -> None:
    block = {
        "dust": 0.65, "grime": 0.4, "wear": 0.5, "rust": 0.35, "stains": 0.2,
        "tint": [0.9, 0.95, 1.0], "saturation": 0.85, "seed": 42,
    }

    placement = _placement(weathering=block)

    assert placement.weathering is not None
    for name in AMOUNTS:
        assert getattr(placement.weathering, name) == pytest.approx(block[name])
    assert tuple(placement.weathering.tint) == pytest.approx((0.9, 0.95, 1.0))
    assert placement.weathering.saturation == pytest.approx(0.85)
    assert placement.weathering.seed == 42


def test_a_partial_block_is_accepted() -> None:
    placement = _placement(weathering={"dust": 0.3})

    assert placement.weathering is not None
    assert placement.weathering.dust == pytest.approx(0.3)


@pytest.mark.parametrize("name", AMOUNTS)
@pytest.mark.parametrize("value", [0, 0.0, 1, 1.0, 0.5])
def test_amounts_inside_zero_to_one_are_accepted(name: str, value: float) -> None:
    placement = _placement(weathering={name: value})

    assert getattr(placement.weathering, name) == pytest.approx(value)


@pytest.mark.parametrize("name", AMOUNTS)
@pytest.mark.parametrize(
    "value", [-0.01, 1.01, 2, -1, math.nan, math.inf, -math.inf, "0.5", None, True],
)
def test_amounts_outside_zero_to_one_or_not_finite_numbers_are_rejected(
    name: str, value: object,
) -> None:
    with pytest.raises(ValidationError) as caught:
        _placement(weathering={name: value})

    assert name in str(caught.value), (
        f"the error for an invalid {name}={value!r} did not name the field: {caught.value}"
    )


@pytest.mark.parametrize("value", [0.0, 1.0, 2.0])
def test_saturation_accepts_a_finite_multiplier(value: float) -> None:
    assert _placement(weathering={"saturation": value}).weathering.saturation == pytest.approx(value)


@pytest.mark.parametrize("value", [-0.5, math.nan, math.inf, "high", True])
def test_saturation_rejects_negative_or_non_finite_values(value: object) -> None:
    with pytest.raises(ValidationError) as caught:
        _placement(weathering={"saturation": value})

    assert "saturation" in str(caught.value)


@pytest.mark.parametrize("tint", [(1.0, 1.0, 1.0), (0.0, 0.5, 2.0), [0.8, 0.9, 1.0]])
def test_tint_accepts_three_channels(tint: Any) -> None:
    placement = _placement(weathering={"tint": tint})

    assert tuple(placement.weathering.tint) == pytest.approx(tuple(tint))


@pytest.mark.parametrize(
    "tint",
    [(1.0, 1.0), (1.0, 1.0, 1.0, 1.0), (-0.1, 1.0, 1.0), (1.0, 2.5, 1.0),
     (math.nan, 1.0, 1.0), ("a", "b", "c"), "red", 1.0],
)
def test_tint_rejects_wrong_length_range_or_type(tint: object) -> None:
    with pytest.raises(ValidationError) as caught:
        _placement(weathering={"tint": tint})

    assert "tint" in str(caught.value)


@pytest.mark.parametrize("seed", [0, 1, -3, 2**31 - 1])
def test_integer_seeds_are_accepted(seed: int) -> None:
    assert _placement(weathering={"seed": seed}).weathering.seed == seed


@pytest.mark.parametrize("seed", [1.5, "7", None, True])
def test_non_integer_seeds_are_rejected(seed: object) -> None:
    with pytest.raises(ValidationError) as caught:
        _placement(weathering={"seed": seed})

    assert "seed" in str(caught.value)


def test_unknown_weathering_knob_is_rejected_not_silently_dropped() -> None:
    with pytest.raises(ValidationError) as caught:
        _placement(weathering={"mould": 0.5})

    assert "mould" in str(caught.value)


def test_weathering_must_be_an_object() -> None:
    with pytest.raises(ValidationError):
        _placement(weathering=0.5)


def test_placement_field_text_explains_the_knobs_and_that_downloads_look_new() -> None:
    description = AssetPlacement.model_fields["weathering"].description or ""

    for word in ("dust", "grime", "wear", "rust", "stains", "tint", "saturation", "seed"):
        assert word in description, f"AssetPlacement.weathering field text omits {word!r}"
    assert "new" in description.lower()


def test_weathering_round_trips_through_json_and_validation() -> None:
    original = _placement(weathering={
        "dust": 0.5, "grime": 0.25, "rust": 0.1, "tint": (0.9, 0.9, 1.0), "seed": 9,
    })

    payload = json.loads(json.dumps(original.model_dump(mode="json")))
    reloaded = AssetPlacement.model_validate(payload)

    assert reloaded == original
    assert reloaded.weathering.seed == 9


def _store(tmp_path: Path) -> ProjectStore:
    tmp_path.mkdir(parents=True, exist_ok=True)
    return ProjectStore(ProjectRoot(tmp_path))


def test_weathering_survives_the_project_store(tmp_path: Path) -> None:
    store = _store(tmp_path / "persist")
    location = make_location(placements=[
        _placement(weathering={"dust": 0.7, "grime": 0.2, "seed": 5}),
        _placement(asset_id="table"),
    ])
    store.create(location)

    reopened = ProjectStore(ProjectRoot(tmp_path / "persist")).load(Location, location.location_id)

    first, second = reopened.placements
    assert first.weathering is not None
    assert first.weathering.dust == pytest.approx(0.7)
    assert first.weathering.grime == pytest.approx(0.2)
    assert first.weathering.seed == 5
    assert second.weathering is None


def test_stored_locations_without_the_field_still_load(tmp_path: Path) -> None:
    store = _store(tmp_path / "legacy")
    store.create(make_location(placements=[_placement()]))
    record = next((tmp_path / "legacy").rglob("loc-test*.json"), None) or next(
        path for path in (tmp_path / "legacy").rglob("*.json")
        if "placements" in path.read_text(encoding="utf-8")
    )
    data = json.loads(record.read_text(encoding="utf-8"))
    for placement in data["placements"]:
        placement.pop("weathering", None)
    record.write_text(json.dumps(data), encoding="utf-8")

    loaded = ProjectStore(ProjectRoot(tmp_path / "legacy")).load(Location, "loc-test")

    assert loaded.placements[0].weathering is None


def test_legacy_placement_payload_without_the_field_validates() -> None:
    legacy = {"asset_id": "chair", "position": [1, 2, 0.5], "dimensions": [0.5, 0.5, 1.0]}

    assert AssetPlacement.model_validate(legacy).weathering is None


def test_location_level_default_weathering_is_not_part_of_this_round() -> None:
    """The brief calls ``default_weathering`` optional; it was not implemented.

    Skipped rather than failed: nothing in the spec requires it.
    """
    if "default_weathering" not in Location.model_fields:
        pytest.skip("Location.default_weathering (optional in the S2b brief) is not implemented")
    location = make_location(default_weathering={"dust": 0.2})
    assert location.default_weathering.dust == pytest.approx(0.2)
