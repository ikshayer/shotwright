"""S4 spec-independent tests: a built scene with MatFuse surface_detail must stay renderable.

Written from the round brief only. The scene receipt persisted by build_scene must hold
project-relative map paths, and the render-time freshness check must accept it while still
refusing real changes (other material, regenerated maps, other strength, legacy absolute paths).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from orchestrator.domain.entities import AssetPlacement, Location, Shot, ShotOutput, ShotOutputKind
from orchestrator.platform.errors import JobError
from orchestrator.service.compose import compose_render_request
from orchestrator.store.json_store import ProjectStore
from tests.location_support import (
    assemble_scene_with_fake_worker,
    make_location,
    seed_structure_build,
)
from tests.service.test_surface_maps import (
    _material_asset,
    _model_asset,
    _placement,
    _project,
)

_ROOM = "s4-room"


def _bind(store: ProjectStore, placements: list[Any]) -> None:
    store.create(make_location(_ROOM, placements=placements))
    seed_structure_build(store, store.load(Location, _ROOM))
    shot = store.load(Shot, "shot-1", episode_id="ep1")
    store.revise(
        shot.model_copy(update={**shot.next_version(), "location_id": _ROOM}),
        expected_version=shot.version,
    )


def _compose(store: ProjectStore, *, built: bool) -> Any:
    return compose_render_request(
        store, shot_id="shot-1", episode_id="ep1", run_id="s4-run", mode="master",
        require_built_scene=built,
    )


def _build(root: Any, store: ProjectStore) -> str:
    """Run the real build path with a fake worker; register the scene output; return its path."""
    assembled = assemble_scene_with_fake_worker(root, _compose(store, built=False))
    return _register_scene(root, store, assembled.scene_path)


def _register_scene(root: Any, store: ProjectStore, scene_rel: str) -> str:
    output = ShotOutput(
        output_id=f"s4-scene-{hashlib.sha256(scene_rel.encode()).hexdigest()[:8]}",
        episode_id="ep1", shot_id="shot-1", record_version=2, kind=ShotOutputKind.SCENE,
        relative_path=scene_rel, content_sha256=hashlib.sha256(root.read_bytes(scene_rel)).hexdigest(),
    )
    store.append_shot_output(output, expected_version=0)
    return scene_rel


def _surface_objects(receipt: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        item for item in receipt["plan"]["scene"]["objects"]
        if isinstance(item.get("surface_detail"), dict)
    ]


def _project_with_surface_detail(tmp_path: Path) -> tuple[Any, ProjectStore, str]:
    root, store = _project(tmp_path / "proj")
    _material_asset(root, store, "mat-aged-enamel")
    _model_asset(root, store)
    _bind(store, [_placement("mat-aged-enamel", strength=0.35)])
    return root, store, "mat-aged-enamel"


def _is_absolute(value: str) -> bool:
    return value.startswith("/") or (len(value) > 1 and value[1] == ":") or value.startswith("\\")


def test_persisted_receipt_holds_project_relative_map_paths(tmp_path: Path) -> None:
    root, store, _ = _project_with_surface_detail(tmp_path)
    scene_rel = _build(root, store)
    receipt = json.loads(root.read_text(scene_rel))
    objects = _surface_objects(receipt)
    assert objects, "built receipt lost the placement's surface_detail"
    for item in objects:
        detail = item["surface_detail"]
        for key in ("normal_path", "roughness_path"):
            assert not _is_absolute(detail[key]), f"{key} is absolute in the receipt: {detail[key]!r}"
            assert detail[key].startswith("props/surface-maps/mat-aged-enamel/")
    assert str(root.path).replace("\\", "/") not in json.dumps(receipt).replace("\\\\", "/")


def test_render_freshness_check_accepts_a_freshly_built_surface_detail_scene(tmp_path: Path) -> None:
    root, store, _ = _project_with_surface_detail(tmp_path)
    _build(root, store)
    reopened = ProjectStore(type(root)(root.path))
    request = _compose(reopened, built=True)
    assert any(binding.surface_detail is not None for binding in request.asset_bindings.values())


def test_rebuilding_twice_is_still_accepted(tmp_path: Path) -> None:
    root, store, _ = _project_with_surface_detail(tmp_path)
    _build(root, store)
    _compose(store, built=True)
    _compose(store, built=True)  # nothing changed in between: must not start refusing


def test_two_placements_with_different_materials_are_accepted(tmp_path: Path) -> None:
    root, store = _project(tmp_path / "multi")
    _material_asset(root, store, "mat-oak")
    _material_asset(root, store, "mat-steel")
    _model_asset(root, store)
    second = _placement("mat-steel", strength=0.6).model_copy(update={"position": (2.0, 2.0, 0.0)})
    _bind(store, [_placement("mat-oak", strength=0.4), second])
    scene_rel = _build(root, store)
    receipt = json.loads(root.read_text(scene_rel))
    assert len(_surface_objects(receipt)) == 2
    _compose(store, built=True)


def test_regenerated_maps_are_refused_by_the_freshness_check(tmp_path: Path) -> None:
    root, store, material_id = _project_with_surface_detail(tmp_path)
    _build(root, store)
    # Regenerate: new run directory, new map bytes, new manifest, registry updated in place.
    from orchestrator.domain.entities import Asset
    from tests.service.test_surface_maps import _MAP_ROLES, _png

    new_run = f"{material_id}-run-regenerated"
    rows: dict[str, dict[str, str]] = {}
    for index, role in enumerate(_MAP_ROLES):
        relative = f"props/surface-maps/{material_id}/{new_run}/{role}.png"
        data = _png((200 - index * 10, 10 + index, 50))
        root.write_bytes(relative, data)
        rows[role] = {"path": relative, "sha256": hashlib.sha256(data).hexdigest()}
    manifest = {
        "schema_version": 1, "maps": rows, "size": 256,
        "prompt": "chipped enamel with fine oxidation", "seed": 70707, "run_id": new_run,
    }
    manifest_bytes = (json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode()
    root.write_bytes(f"assets/materials/{material_id}/material.json", manifest_bytes)
    asset, token = store.load_with_version(Asset, material_id)
    store.save(
        asset.model_copy(update={"checksum": hashlib.sha256(manifest_bytes).hexdigest()}),
        expected_version=token,
    )
    with pytest.raises(JobError) as caught:
        _compose(store, built=True)
    assert "rebuild" in str(caught.value).lower()


def _tamper_receipt(root: Any, store: ProjectStore, edit: Any) -> str:
    """Build, then rewrite the receipt (as a stale/older receipt would be) and re-bind the output."""
    assembled = assemble_scene_with_fake_worker(root, _compose(store, built=False))
    receipt = json.loads(root.read_text(assembled.scene_path))
    for item in _surface_objects(receipt):
        edit(item["surface_detail"])
    root.write_text(assembled.scene_path, json.dumps(receipt, sort_keys=True, indent=2))
    return _register_scene(root, store, assembled.scene_path)


@pytest.mark.parametrize("field,value", [
    ("material_asset_id", "mat-some-other-material"),
    ("normal_sha256", "e" * 64),
    ("roughness_sha256", "d" * 64),
    ("strength", 0.9),
])
def test_receipt_that_differs_in_a_real_field_is_refused(tmp_path: Path, field: str, value: Any) -> None:
    root, store, _ = _project_with_surface_detail(tmp_path)
    _tamper_receipt(root, store, lambda detail: detail.__setitem__(field, value))
    with pytest.raises(JobError) as caught:
        _compose(store, built=True)
    assert "rebuild" in str(caught.value).lower()


def test_legacy_receipt_with_absolute_paths_gives_a_clear_rebuild_refusal(tmp_path: Path) -> None:
    root, store, _ = _project_with_surface_detail(tmp_path)

    def absolutise(detail: dict[str, Any]) -> None:
        for key in ("normal_path", "roughness_path"):
            detail[key] = (str(root.path) + "/" + detail[key]).replace("\\", "/")

    _tamper_receipt(root, store, absolutise)
    with pytest.raises(JobError) as caught:
        _compose(store, built=True)
    assert "rebuild" in str(caught.value).lower()


def test_scene_without_surface_detail_is_unaffected(tmp_path: Path) -> None:
    root, store = _project(tmp_path / "plain")
    _model_asset(root, store)
    plain = AssetPlacement.model_validate({
        "asset_id": "prop-enamel-pot", "position": (1.0, 2.0, 0.0), "dimensions": (0.4, 0.3, 0.25),
    })
    _bind(store, [plain])
    scene_rel = _build(root, store)
    assert not _surface_objects(json.loads(root.read_text(scene_rel)))
    _compose(store, built=True)


def test_weathering_only_scene_is_unaffected(tmp_path: Path) -> None:
    root, store = _project(tmp_path / "weather")
    _model_asset(root, store)
    aged = AssetPlacement.model_validate({
        "asset_id": "prop-enamel-pot", "position": (1.0, 2.0, 0.0), "dimensions": (0.4, 0.3, 0.25),
        "weathering": {"dust": 0.5, "grime": 0.2, "seed": 3},
    })
    _bind(store, [aged])
    scene_rel = _build(root, store)
    receipt = json.loads(root.read_text(scene_rel))
    assert any(item.get("weathering") for item in receipt["plan"]["scene"]["objects"])
    _compose(store, built=True)


def test_pinned_static_plan_hash_still_holds() -> None:
    from orchestrator.adapters.blender.scene import build_scene_plan
    from tests.adapters.blender.test_motion_plan_contract import (
        _canonical_plan_bytes,
        _legacy_static_request,
    )
    from tests.location_support import STATIC_PLAN_SHA256

    observed = hashlib.sha256(_canonical_plan_bytes(build_scene_plan(_legacy_static_request()))).hexdigest()
    assert observed == STATIC_PLAN_SHA256
