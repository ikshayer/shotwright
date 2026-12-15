"""Independent spec tests for the script-built Location schema."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from orchestrator.domain.entities import (
    Location, LocationReuseReference, Script,
)

_SCRIPT = "# origin: floor datum\nimport bpy\n"


def _location(**changes) -> Location:
    return Location.model_validate({"location_id": "place", "build_script": _SCRIPT, **changes})


def test_build_script_is_required() -> None:
    with pytest.raises(ValidationError) as caught:
        Location.model_validate({"location_id": "place"})
    assert "build_script" in str(caught.value)


@pytest.mark.parametrize("blank", ["", "   ", "\n\t\n"])
def test_blank_build_script_is_rejected(blank: str) -> None:
    with pytest.raises(ValidationError):
        _location(build_script=blank)


def test_build_script_cap_is_exactly_256_kib_of_utf8() -> None:
    limit = 256 * 1024
    assert len(_location(build_script="a" * limit).build_script.encode()) == limit
    with pytest.raises(ValidationError):
        _location(build_script="a" * (limit + 1))


@pytest.mark.parametrize("bad", ["../escape", "a/b", "a b", "", "x" * 65, "ünï"])
def test_unsafe_structure_asset_ids_are_rejected(bad: str) -> None:
    with pytest.raises(ValidationError):
        _location(structure_asset_ids=[bad])


def test_duplicate_structure_asset_ids_are_rejected() -> None:
    with pytest.raises(ValidationError) as caught:
        _location(structure_asset_ids=["wall", "wall"])
    assert "unique" in str(caught.value)


def test_safe_unique_structure_asset_ids_are_accepted() -> None:
    assert _location(structure_asset_ids=["wall-1", "Floor_2"]).structure_asset_ids == [
        "wall-1", "Floor_2",
    ]


@pytest.mark.parametrize("field", ["base_shell", "scene_look"])
def test_removed_fields_raise_the_readable_legacy_error(field: str) -> None:
    with pytest.raises(ValidationError) as caught:
        Location.model_validate(
            {"location_id": "old", "build_script": _SCRIPT, field: "american_living_room"}
        )
    message = str(caught.value)
    assert field in message
    assert "build_script" in message
    assert "create a new Location ID" in message
    assert "not migrated" in message


@pytest.mark.parametrize("pair", [{"owner_script_id": "s"}, {"owner_episode_id": "e"}])
def test_ownership_fields_must_be_given_together(pair: dict) -> None:
    with pytest.raises(ValidationError):
        _location(**pair)
    owned = _location(owner_script_id="s", owner_episode_id="e")
    assert (owned.owner_script_id, owned.owner_episode_id) == ("s", "e")


def test_reuse_reference_is_frozen_and_rejects_extra_keys() -> None:
    ref = LocationReuseReference(reuse_location_id="shared")
    with pytest.raises(ValidationError):
        ref.reuse_location_id = "other"
    with pytest.raises(ValidationError):
        LocationReuseReference(reuse_location_id="shared", build_script=_SCRIPT)


def test_script_scenes_accept_blueprints_and_references_but_not_unknown_shapes() -> None:
    script = Script(
        script_id="s", episode_id="e", logline="l", beats=[], beat_to_shot={},
        scenes=[_location(), LocationReuseReference(reuse_location_id="shared")],
    )
    assert isinstance(script.scenes[0], Location)
    assert isinstance(script.scenes[1], LocationReuseReference)
    with pytest.raises(ValidationError):
        Script(
            script_id="s", episode_id="e", logline="l", beats=[], beat_to_shot={},
            scenes=[{"neither": "shape"}],
        )
