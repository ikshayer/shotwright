from __future__ import annotations

from pydantic import ValidationError
import pytest

from orchestrator.domain.entities import Location, Script, Shot


def _location(location_id: str = "forest-road", **changes) -> Location:
    values = {
        "location_id": location_id,
        "build_script": "# origin: road centerline at ground level\nimport bpy\n",
        "structure_asset_ids": [],
    }
    values.update(changes)
    return Location.model_validate(values)


def test_location_is_script_built_and_has_no_builtin_scene_fields() -> None:
    fields = set(Location.model_fields)

    assert {"build_script", "structure_asset_ids", "owner_script_id",
            "placements", "material_overrides", "environment"} <= fields, (
        "Location omitted script-built structure or retained-location fields; "
        f"observed fields {sorted(fields)!r}"
    )
    removed = {"base_shell", "scene_look", "blend_path", "geometry_provenance", "asset_ids"}
    assert not (removed & fields), (
        "Location still exposes removed built-in or duplicate source fields; "
        f"observed {sorted(removed & fields)!r}"
    )
    assert "scene_look" not in Shot.model_fields, (
        "Shot still carries the removed scene look fallback; "
        f"observed Shot fields {sorted(Shot.model_fields)!r}"
    )
    location = _location()
    assert location.owner_script_id is None, (
        "standalone Location default unexpectedly has an owner; "
        f"observed {location.owner_script_id!r}"
    )


def test_location_build_script_limit_counts_utf8_bytes() -> None:
    within = "# " + "é" * ((256 * 1024 - 2) // 2)
    while len(within.encode("utf-8")) > 256 * 1024:
        within = within[:-1]
    accepted = _location(build_script=within)
    assert len(accepted.build_script.encode("utf-8")) <= 256 * 1024, (
        "accepted build script exceeded 256 KiB UTF-8 cap; "
        f"observed {len(accepted.build_script.encode('utf-8'))} bytes"
    )

    too_large = within + "é"
    with pytest.raises(ValidationError) as caught:
        _location(build_script=too_large)
    assert "build_script" in str(caught.value), (
        "oversize script validation did not name build_script; "
        f"observed {caught.value!s}"
    )


def test_script_scenes_accept_blueprint_and_explicit_reuse_reference() -> None:
    blueprint = _location("owned-yard")
    script = Script(
        script_id="script-1",
        episode_id="ep-1",
        logline="A light crosses an empty yard.",
        scenes=[blueprint, {"reuse_location_id": "standalone-place"}],
    )

    dumped = script.model_dump(mode="json")
    assert len(dumped["scenes"]) == 2, (
        "Script lost a blueprint or explicit reuse scene; "
        f"observed {dumped['scenes']!r}"
    )
    assert dumped["scenes"][0]["location_id"] == "owned-yard", (
        "blueprint did not retain its Location identity; "
        f"observed {dumped['scenes'][0]!r}"
    )
    assert dumped["scenes"][1] == {"reuse_location_id": "standalone-place"}, (
        "reuse entry was not explicit in serialized Script.scenes; "
        f"observed {dumped['scenes'][1]!r}"
    )
    reopened = Script.model_validate(dumped)
    assert reopened.model_dump(mode="json") == dumped, (
        "Script scene union did not round-trip through JSON; "
        f"observed {reopened.model_dump(mode='json')!r}"
    )



def test_location_generation_run_receipt_binds_input_and_output_hashes() -> None:
    from orchestrator.domain.entities import GenerationRun

    receipt = GenerationRun(
        run_id="run-location-1",
        tool="blender-location-build",
        tool_version="5.2.0",
        invocation="inline Blender build script",
        target_kind="location",
        target_id="yard",
        target_version=3,
        input_hashes={"script": "a" * 64, "asset:brick": "b" * 64},
        input_paths=["locations/yard/v0003/build_script.py"],
        output_paths=[
            "locations/yard/v0003/builds/run-location-1/structure.blend",
            "locations/yard/v0003/builds/run-location-1/report.json",
        ],
        output_hashes={
            "locations/yard/v0003/builds/run-location-1/structure.blend": "c" * 64,
            "locations/yard/v0003/builds/run-location-1/report.json": "d" * 64,
        },
        status="completed",
    )

    assert (receipt.target_kind, receipt.target_id, receipt.target_version) == (
        "location", "yard", 3,
    ), (
        "GenerationRun was not bound to the built Location content version; "
        f"observed {(receipt.target_kind, receipt.target_id, receipt.target_version)!r}"
    )
    assert set(receipt.input_hashes) == {"script", "asset:brick"}, (
        "GenerationRun omitted script or declared asset input identity; "
        f"observed {receipt.input_hashes!r}"
    )
    assert set(receipt.output_hashes) == set(receipt.output_paths), (
        "successful Location build receipt did not hash all declared outputs; "
        f"observed paths={receipt.output_paths!r}, hashes={receipt.output_hashes!r}"
    )


def test_location_generation_run_rejects_malformed_input_digest() -> None:
    from orchestrator.domain.entities import GenerationRun

    with pytest.raises(ValidationError) as caught:
        GenerationRun(
            run_id="bad-location-run",
            tool="blender-location-build",
            tool_version="5.2.0",
            invocation="script",
            target_kind="location",
            target_id="yard",
            target_version=1,
            input_hashes={"script": "not-a-sha256"},
        )
    assert "input_hashes" in str(caught.value), (
        "invalid source digest was not rejected as an input receipt error; "
        f"observed {caught.value!s}"
    )




def test_every_location_geometry_or_asset_source_is_rebuild_triggering() -> None:
    from orchestrator.domain.base import Invalidation
    from orchestrator.domain.invalidation import field_invalidation

    fields = ("build_script", "structure_asset_ids", "placements",
              "material_overrides", "environment")
    observed = {name: field_invalidation(Location, name) for name in fields}

    assert all(value is Invalidation.REBUILD for value in observed.values()), (
        "a Location build input was not tagged rebuild-triggering; "
        f"observed {observed!r}"
    )



