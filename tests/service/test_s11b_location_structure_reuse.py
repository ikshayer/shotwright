"""Round S11b structure reuse checks using hash-verified fixture receipts only."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from orchestrator.adapters.blender.runner import BlenderAdapter
from orchestrator.adapters.blender.scene import build_scene_plan
from orchestrator.domain.base import Invalidation, ShotStatus
from orchestrator.domain.entities import (
    Asset,
    EnvironmentBinding,
    GenerationRun,
    Job,
    Location,
    Shot,
    ShotOutput,
    ShotOutputKind,
)
from orchestrator.domain.invalidation import field_invalidation
from orchestrator.platform.containment import ProjectRoot
from orchestrator.platform.errors import JobError
from orchestrator.platform.settings import parse_settings
from orchestrator.service.compose import (
    compose_render_request,
    load_current_location_build,
    location_build_input_hashes,
)
from orchestrator.service.dependencies import (
    revise_location_fields,
    stale_scenes_for_location_structure,
    validated_cascades,
)
from orchestrator.store.json_store import ProjectStore
from tests.api.test_mcp_agent_feedback_round2_spec_independent import _save_model_asset
from tests.adapters.comfyui.test_trellis_contract import _PNG_1X1
from tests.location_support import FakeSceneWorkerPopen
from tests.service.test_asset_contract import _project_store, _tiny_glb
from tests.service.test_compose import _store_with_shot


def _request(store: ProjectStore, run_id: str = "s11b-scene"):
    return compose_render_request(
        store,
        shot_id="shot-1",
        episode_id="ep1",
        run_id=run_id,
        mode="still",
    )


def _scene_object(request, asset_id: str) -> dict[str, object]:
    plan = build_scene_plan(request)
    scene = plan.get("scene")
    assert isinstance(scene, dict), plan
    objects = scene.get("objects")
    assert isinstance(objects, list), scene
    found = [item for item in objects if isinstance(item, dict) and item.get("asset_id") == asset_id]
    assert len(found) == 1, objects
    return found[0]


def _seed_location_run(
    store: ProjectStore,
    run_id: str,
    *,
    blend_bytes: bytes,
) -> GenerationRun:
    location = store.load(Location, "loc-test")
    prefix = f"generations/{run_id}"
    blend_path = f"{prefix}/structure.blend"
    report_path = f"{prefix}/report.json"
    if not blend_bytes.startswith(b"BLENDER"):
        blend_bytes = b"BLENDER-v250" + blend_bytes
    store._root.write_bytes(blend_path, blend_bytes)
    store._root.write_text(report_path, json.dumps({
        "success": True,
        "materials": [{"name": "Default"}],
        "overall_bounds": {"min": [-1.0, -1.0, 0.0], "max": [1.0, 1.0, 2.0]},
    }))
    output_hashes = {
        path: hashlib.sha256(store._root.read_bytes(path)).hexdigest()
        for path in (blend_path, report_path)
    }
    completion_order = 1 + max(
        (run.completion_order or 0 for run in store.list_generation_runs()
         if run.target_kind == "location" and run.target_id == location.location_id),
        default=0,
    )
    run = GenerationRun(
        run_id=run_id,
        tool="blender_location_build",
        tool_version="test",
        invocation=f"location={location.location_id}@{location.version}",
        settings={"report_path": report_path},
        output_paths=[blend_path, report_path],
        output_hashes=output_hashes,
        status="completed",
        target_kind="location",
        target_id=location.location_id,
        target_version=location.version,
        input_hashes=location_build_input_hashes(store, location),
        completion_order=completion_order,
    )
    store.save(run, expected_version=0)
    return run


def _store_with_structure_scene_and_completed_cascade(
    project_dir: Path,
    *,
    asset_id: str = "s11b-structure-asset",
) -> tuple[ProjectStore, GenerationRun, object, str]:
    project_dir.mkdir(parents=True, exist_ok=True)
    store, shot, _shot_token = _store_with_shot(project_dir)
    shot = _move_shot_to_review(store, shot)
    _save_geometry(store, asset_id)
    location, token = store.load_with_version(Location, "loc-test")
    revise_location_fields(
        store,
        "loc-test",
        expected_version=token,
        changes={"structure_asset_ids": [asset_id]},
    )
    location = store.load(Location, "loc-test")
    first = _seed_location_run(
        store, "s11b-structure-build-first", blend_bytes=b"first structure bytes",
    )
    scene = compose_render_request(
        store,
        shot_id="shot-1",
        episode_id="ep1",
        run_id="s11b-structure-scene-before-replacement",
        mode="still",
    )
    assert scene.location_structure is not None
    assert scene.location_structure.build_run_id == first.run_id
    _persist_fake_scene(store, scene)
    rendered = compose_render_request(
        store,
        shot_id="shot-1",
        episode_id="ep1",
        run_id="s11b-structure-render-before-replacement",
        mode="still",
        require_built_scene=True,
    )
    assert rendered.location_structure is not None
    assert rendered.location_structure.build_run_id == first.run_id

    second = _seed_location_run(
        store, "s11b-structure-build-second", blend_bytes=b"second structure bytes",
    )
    second_blend = next(
        path for path in second.output_paths if path.endswith("/structure.blend")
    )
    _location, location_token = store.load_with_version(Location, location.location_id)
    cascade_id = hashlib.sha256(b"s11b completed structure cascade").hexdigest()[:32]
    store.record_cascade({
        "cascade_id": cascade_id,
        "entity_type": "LocationStructure",
        "before": {
            "location_id": location.location_id,
            "location_version": location.version,
            "prior_structure_sha256s": [scene.location_structure.sha256],
        },
        "after": {
            "location_id": location.location_id,
            "location_version": location.version,
            "build_run_id": second.run_id,
            "blend_path": second_blend,
            "structure_sha256": second.output_hashes[second_blend],
        },
        "expected_version": location_token,
        "episode_ids": [shot.episode_id],
        "affected": [{
            "episode_id": shot.episode_id,
            "shot_id": shot.shot_id,
            "version": shot.version,
            "scope": "location_structure",
        }],
    })
    assert any(plan["cascade_id"] == cascade_id for plan in validated_cascades(store))
    store.complete_cascade(cascade_id)
    assert not store.cascades(pending_only=True)
    return store, first, scene, cascade_id


def _replace_structure_asset(store: ProjectStore, asset_id: str) -> None:
    asset, token = store.load_with_version(Asset, asset_id)
    replacement = _tiny_glb((0.8, 0.7, 0.6))
    assert asset.file_path is not None
    store._root.write_bytes(asset.file_path, replacement)
    store.save(
        asset.model_copy(update={"checksum": hashlib.sha256(replacement).hexdigest()}),
        expected_version=token,
    )


def test_placement_only_revisions_reuse_the_same_verified_structure_bytes(
    tmp_path: Path,
) -> None:
    _root, store = _project_store(tmp_path / "placement-only")
    _save_model_asset(store, "s11b-prop", nominal_dimensions=(0.5, 0.5, 0.5))
    original = store.load(GenerationRun, "build-loc-test-v1")
    structure_path = next(path for path in original.output_paths if path.endswith("/structure.blend"))
    structure_hash = original.output_hashes[structure_path]

    current, token = store.load_with_version(Location, "loc-test")
    revise_location_fields(
        store,
        "loc-test",
        expected_version=token,
        changes={"placements": [{
            "asset_id": "s11b-prop",
            "position": [1.0, 2.0, 0.0],
            "dimensions": [0.4, 0.5, 0.6],
        }]},
    )
    after_placement, token = store.load_with_version(Location, "loc-test")
    request = _request(store, "s11b-placement-first")

    assert after_placement.version == current.version + 1
    assert request.location_structure is not None
    assert request.location_structure.build_run_id == original.run_id
    assert request.location_structure.location_version == after_placement.version
    assert request.location_structure.sha256 == structure_hash
    placed = _scene_object(request, "s11b-prop")
    assert placed["location"] == [1.0, 2.0, 0.0]
    assert placed["dimensions"] == [0.4, 0.5, 0.6]

    revise_location_fields(
        store,
        "loc-test",
        expected_version=token,
        changes={"placements": [{
            "asset_id": "s11b-prop",
            "position": [1.0, 2.0, 0.0],
            "dimensions": [0.8, 0.6, 0.4],
        }]},
    )
    newest = store.load(Location, "loc-test")
    second = _request(store, "s11b-placement-second")

    assert second.location_structure is not None
    assert second.location_structure.build_run_id == original.run_id
    assert second.location_structure.sha256 == structure_hash
    assert second.location_structure.location_version == newest.version
    placed_again = _scene_object(second, "s11b-prop")
    assert placed_again["dimensions"] == [0.8, 0.6, 0.4]


@pytest.mark.parametrize("changed_input", ["script", "bound_asset"])
def test_structure_input_changes_still_refuse_reuse_and_name_the_change(
    tmp_path: Path, changed_input: str,
) -> None:
    _root, store = _project_store(tmp_path / changed_input)
    if changed_input == "bound_asset":
        _save_model_asset(store, "new-structure-input")

    current, token = store.load_with_version(Location, "loc-test")
    if changed_input == "script":
        changes = {"build_script": current.build_script + "# changed structure\n"}
        expected_detail = "build_script"
    else:
        changes = {"structure_asset_ids": ["new-structure-input"]}
        expected_detail = "new-structure-input"
    revise_location_fields(
        store, "loc-test", changes=changes, expected_version=token,
    )

    with pytest.raises(JobError) as caught:
        _request(store, f"s11b-{changed_input}-must-build")

    assert expected_detail in caught.value.message
    assert "build_location" in caught.value.message


def test_ordered_receipts_win_over_unordered_receipts_across_location_versions(
    tmp_path: Path,
) -> None:
    _root, store = _project_store(tmp_path / "ordered-wins")
    _save_model_asset(store, "s11b-order-prop")
    original, generation_token = store.load_with_version(GenerationRun, "build-loc-test-v1")
    store.save(original.model_copy(update={"completion_order": None}), expected_version=generation_token)
    location, location_token = store.load_with_version(Location, "loc-test")
    revise_location_fields(
        store, "loc-test", expected_version=location_token,
        changes={"placements": [{
            "asset_id": "s11b-order-prop", "position": [0.0, 0.0, 0.0],
            "dimensions": [0.5, 0.5, 0.5],
        }]},
    )
    middle = original.model_copy(update={
        "run_id": "build-loc-test-v2a", "target_version": location.version + 1,
        "completion_order": 12,
    })
    newest = original.model_copy(update={
        "run_id": "build-loc-test-v2b", "target_version": location.version + 1,
        "completion_order": 15,
    })
    store.save(middle, expected_version=0)
    store.save(newest, expected_version=0)

    current = store.load(Location, "loc-test")
    selected = load_current_location_build(store, current)

    assert selected.run_id == newest.run_id


def test_single_unordered_receipt_remains_eligible(tmp_path: Path) -> None:
    _root, store = _project_store(tmp_path / "single-unordered")
    original, token = store.load_with_version(GenerationRun, "build-loc-test-v1")
    store.save(original.model_copy(update={"completion_order": None}), expected_version=token)

    selected = load_current_location_build(store, store.load(Location, "loc-test"))

    assert selected.run_id == original.run_id


def test_several_unordered_receipts_request_a_rebuild_and_new_order_clears_it(
    tmp_path: Path,
) -> None:
    _root, store = _project_store(tmp_path / "unordered-rebuild")
    _save_model_asset(store, "s11b-unordered-prop")
    original, generation_token = store.load_with_version(GenerationRun, "build-loc-test-v1")
    store.save(original.model_copy(update={"completion_order": None}), expected_version=generation_token)
    location, location_token = store.load_with_version(Location, "loc-test")
    revise_location_fields(
        store, "loc-test", expected_version=location_token,
        changes={"placements": [{
            "asset_id": "s11b-unordered-prop", "position": [0.0, 0.0, 0.0],
            "dimensions": [0.5, 0.5, 0.5],
        }]},
    )
    legacy = original.model_copy(update={
        "run_id": "build-loc-test-v2-legacy", "target_version": location.version + 1,
        "completion_order": None,
    })
    store.save(legacy, expected_version=0)
    current = store.load(Location, "loc-test")

    with pytest.raises(JobError, match="run build_location again"):
        load_current_location_build(store, current)

    rebuilt = original.model_copy(update={
        "run_id": "build-loc-test-v2-ordered", "target_version": current.version,
        "completion_order": 7,
    })
    store.save(rebuilt, expected_version=0)

    assert load_current_location_build(store, current).run_id == rebuilt.run_id


def test_script_assets_materials_environment_and_placements_remain_rebuild_triggering() -> None:
    for field_name in (
        "build_script", "structure_asset_ids", "material_overrides", "environment", "placements",
    ):
        assert field_invalidation(Location, field_name) is Invalidation.REBUILD, field_name


def test_identical_rebuild_keeps_scene_from_matching_older_build_current_for_still_and_master(
    tmp_path: Path,
) -> None:
    project_dir = tmp_path / "identical-rebuild"
    project_dir.mkdir()
    store, shot, _token = _store_with_shot(project_dir)
    _save_geometry(store, "fixture-prop")
    original = store.load(GenerationRun, "build-loc-test-v1")
    location, location_token = store.load_with_version(Location, "loc-test")
    revise_location_fields(
        store, "loc-test", expected_version=location_token,
        changes={"placements": [{
            "asset_id": "fixture-prop", "position": [0.0, 0.0, 0.0],
            "dimensions": [0.5, 0.5, 0.5],
        }]},
    )
    current_location = store.load(Location, "loc-test")
    shot = _move_shot_to_review(store, shot)

    scene_request = compose_render_request(
        store, shot_id=shot.shot_id, episode_id=shot.episode_id,
        run_id="s11b-scene-from-r1", mode="still",
    )
    assert scene_request.location_structure is not None
    assert scene_request.location_structure.build_run_id == original.run_id
    assert scene_request.location_structure.location_version == current_location.version
    _persist_fake_scene(store, scene_request)

    late_scene_request = compose_render_request(
        store, shot_id=shot.shot_id, episode_id=shot.episode_id,
        run_id="s11b-late-scene-from-r1", mode="still",
    )
    report_path = next(path for path in original.output_paths if path.endswith("/report.json"))
    repeated = original.model_copy(update={
        "run_id": "build-loc-test-v2-identical",
        "target_version": current_location.version,
        "settings": {**original.settings, "report_path": report_path},
        "completion_order": (original.completion_order or 0) + 1,
    })
    store.save(repeated, expected_version=0)
    _persist_fake_scene(store, late_scene_request)
    latest_scene_output = store.list_shot_outputs(
        shot.shot_id, episode_id=shot.episode_id, record_version=shot.version,
        kind=ShotOutputKind.SCENE,
    )[-1]
    scene_receipt = json.loads(
        store._root.read_text(latest_scene_output.relative_path, encoding="utf-8"),
    )
    assert scene_receipt["location_current_at_completion"] is True

    for mode in ("still", "master"):
        rendered = compose_render_request(
            store, shot_id=shot.shot_id, episode_id=shot.episode_id,
            run_id=f"s11b-render-{mode}", mode=mode, require_built_scene=True,
        )
        assert rendered.location_structure is not None
        assert rendered.location_structure.build_run_id == original.run_id
        assert rendered.location_structure.location_version == current_location.version

    structure_path = next(path for path in repeated.output_paths if path.endswith("/structure.blend"))
    assert stale_scenes_for_location_structure(
        store,
        location_id="loc-test",
        location_version=current_location.version,
        build_run_id=repeated.run_id,
        structure_blend_path=structure_path,
        structure_sha256=repeated.output_hashes[structure_path],
    ) == ()
    assert store.load(Shot, shot.shot_id, episode_id=shot.episode_id).status is ShotStatus.REVIEW

    _location, location_token = store.load_with_version(Location, "loc-test")
    revise_location_fields(
        store, "loc-test", expected_version=location_token,
        changes={"placements": [{
            "asset_id": "fixture-prop", "position": [1.0, 0.0, 0.0],
            "dimensions": [0.5, 0.5, 0.5],
        }]},
    )
    with pytest.raises(JobError):
        compose_render_request(
            store, shot_id=shot.shot_id, episode_id=shot.episode_id,
            run_id="s11b-old-location-version", mode="still", require_built_scene=True,
        )


def test_location_structure_cascade_accepts_matching_inputs_from_an_older_run_version(
    tmp_path: Path,
) -> None:
    project_dir = tmp_path / "older-cascade-run"
    project_dir.mkdir()
    store, shot, _token = _store_with_shot(project_dir)
    _save_geometry(store, "fixture-prop")
    _location, location_token = store.load_with_version(Location, "loc-test")
    revise_location_fields(
        store, "loc-test", expected_version=location_token,
        changes={"placements": [{
            "asset_id": "fixture-prop", "position": [0.0, 0.0, 0.0],
            "dimensions": [0.5, 0.5, 0.5],
        }]},
    )
    shot = _move_shot_to_review(store, shot)
    current_location = store.load(Location, "loc-test")
    request = compose_render_request(
        store, shot_id=shot.shot_id, episode_id=shot.episode_id,
        run_id="s11b-scene-before-new-structure", mode="still",
    )
    _persist_fake_scene(store, request)

    alternate_path = "generations/s11b-alternate-old-run/structure.blend"
    alternate_bytes = b"alternate structure receipt for cascade"
    alternate_hash = hashlib.sha256(alternate_bytes).hexdigest()
    store._root.write_bytes(alternate_path, alternate_bytes)
    older_run = store.load(GenerationRun, "build-loc-test-v1").model_copy(update={
        "run_id": "build-loc-test-v1-alternate",
        "output_paths": [alternate_path],
        "output_hashes": {alternate_path: alternate_hash},
    })
    store.save(older_run, expected_version=0)

    staled = stale_scenes_for_location_structure(
        store,
        location_id="loc-test",
        location_version=current_location.version,
        build_run_id=older_run.run_id,
        structure_blend_path=alternate_path,
        structure_sha256=alternate_hash,
    )

    assert staled == (shot.shot_id,)
    assert store.load(Shot, shot.shot_id, episode_id=shot.episode_id).status is ShotStatus.STALE


def test_export_keeps_historical_scene_builds_bound_to_their_location_version(
    tmp_path: Path,
) -> None:
    from orchestrator.adapters.export.snapshot import _Snapshot

    _root, store = _project_store(tmp_path / "historical-export")
    original = store.load(GenerationRun, "build-loc-test-v1")
    structure_path = next(path for path in original.output_paths if path.endswith("/structure.blend"))
    structure_hash = original.output_hashes[structure_path]
    location, token = store.load_with_version(Location, "loc-test")
    revise_location_fields(
        store, "loc-test", expected_version=token,
        changes={"build_script": location.build_script + "# later version\n"},
    )

    snapshot = _Snapshot(store)
    snapshot.location_structure_files({
        "location_id": "loc-test",
        "location_version": 1,
        "build_run_id": original.run_id,
        "blend_path": structure_path,
        "sha256": structure_hash,
    }, "scenes/shot-1/v0002/old-scene/scene.json")

    assert structure_path in snapshot.files


def test_replaced_structure_asset_keeps_historical_export_revision_and_later_build_usable(
    tmp_path: Path,
) -> None:
    from orchestrator.adapters.export.snapshot import _Snapshot

    store, first, scene, cascade_id = _store_with_structure_scene_and_completed_cascade(
        tmp_path / "replaced-structure-asset",
    )
    assert scene.location_structure is not None
    _replace_structure_asset(store, "s11b-structure-asset")

    snapshot = _Snapshot(store)
    snapshot.location_structure_files(
        scene.location_structure.model_dump(mode="json"),
        "scenes/shot-1/v0002/old-scene/scene.json",
    )
    blend_path = next(path for path in first.output_paths if path.endswith("/structure.blend"))
    report_path = next(path for path in first.output_paths if path.endswith("/report.json"))
    assert blend_path in snapshot.files
    assert report_path in snapshot.files

    plans = validated_cascades(store)
    assert any(plan["cascade_id"] == cascade_id for plan in plans)
    assert store.cascades(pending_only=True) == ()

    location, token = store.load_with_version(Location, "loc-test")
    revised = revise_location_fields(
        store,
        "loc-test",
        expected_version=token,
        changes={"camera_rigs": ["s11b-unrelated-rig"]},
    )
    assert revised.location.version == location.version + 1

    later = _seed_location_run(
        store, "s11b-structure-build-after-replacement", blend_bytes=b"later structure bytes",
    )
    assert load_current_location_build(store, store.load(Location, "loc-test")).run_id == later.run_id
    assert any(plan["cascade_id"] == cascade_id for plan in validated_cascades(store))


def test_completed_structure_cascade_validation_does_not_read_a_missing_current_asset(
    tmp_path: Path,
) -> None:
    store, _first, _scene, cascade_id = _store_with_structure_scene_and_completed_cascade(
        tmp_path / "missing-structure-asset",
        asset_id="s11b-missing-structure-asset",
    )
    current, token = store.load_with_version(Location, "loc-test")
    # Leave the retained cascade's historical Location bound to the asset, while the
    # current Location no longer needs the missing file for an unrelated edit.
    revise_location_fields(
        store,
        "loc-test",
        expected_version=token,
        changes={"structure_asset_ids": []},
    )
    historical_location = store.load(Location, "loc-test", version=current.version)
    asset = store.load(Asset, "s11b-missing-structure-asset")
    assert asset.file_path is not None
    store._root.resolve(asset.file_path).unlink()

    plans = validated_cascades(store)

    assert any(plan["cascade_id"] == cascade_id for plan in plans)
    assert store.cascades(pending_only=True) == ()
    latest, token = store.load_with_version(Location, "loc-test")
    revised = revise_location_fields(
        store,
        "loc-test",
        expected_version=token,
        changes={"camera_rigs": ["s11b-after-missing-file"]},
    )
    assert revised.location.version == latest.version + 1
    with pytest.raises(JobError):
        load_current_location_build(store, historical_location)


def test_export_of_scene_using_reused_build_uses_recorded_inputs_after_asset_replacement(
    tmp_path: Path,
) -> None:
    from orchestrator.adapters.export.snapshot import _Snapshot

    project_dir = tmp_path / "reused-build-export"
    project_dir.mkdir()
    store, _shot, _shot_token = _store_with_shot(project_dir)
    asset_id = "s11b-reused-structure-asset"
    _save_geometry(store, asset_id)
    location, token = store.load_with_version(Location, "loc-test")
    revise_location_fields(
        store,
        "loc-test",
        expected_version=token,
        changes={"structure_asset_ids": [asset_id]},
    )
    historical_build = _seed_location_run(
        store, "s11b-reused-structure-build", blend_bytes=b"reused structure bytes",
    )
    location, token = store.load_with_version(Location, "loc-test")
    revise_location_fields(
        store,
        "loc-test",
        expected_version=token,
        changes={"placements": [{
            "asset_id": asset_id,
            "position": [0.0, 0.0, 0.0],
            "dimensions": [0.5, 0.5, 0.5],
        }]},
    )
    newer_location = store.load(Location, "loc-test")
    scene = compose_render_request(
        store,
        shot_id="shot-1",
        episode_id="ep1",
        run_id="s11b-scene-using-reused-build",
        mode="still",
    )
    assert scene.location_structure is not None
    assert scene.location_structure.build_run_id == historical_build.run_id
    assert scene.location_structure.location_version == newer_location.version
    _persist_fake_scene(store, scene)
    rendered = compose_render_request(
        store,
        shot_id="shot-1",
        episode_id="ep1",
        run_id="s11b-render-using-reused-build",
        mode="still",
        require_built_scene=True,
    )
    assert rendered.location_structure is not None
    assert rendered.location_structure.build_run_id == historical_build.run_id

    _replace_structure_asset(store, asset_id)

    cascade_location, cascade_token = store.load_with_version(Location, "loc-test")
    shot = store.load(Shot, "shot-1", episode_id="ep1")
    reused_cascade_id = hashlib.sha256(
        b"s11b reused build cascade for newer Location version",
    ).hexdigest()[:32]
    store.record_cascade({
        "cascade_id": reused_cascade_id,
        "entity_type": "LocationStructure",
        "before": {
            "location_id": cascade_location.location_id,
            "location_version": cascade_location.version,
            "prior_structure_sha256s": [hashlib.sha256(b"prior structure").hexdigest()],
        },
        "after": {
            "location_id": cascade_location.location_id,
            "location_version": cascade_location.version,
            "build_run_id": historical_build.run_id,
            "blend_path": next(
                path for path in historical_build.output_paths if path.endswith("/structure.blend")
            ),
            "structure_sha256": historical_build.output_hashes[next(
                path for path in historical_build.output_paths if path.endswith("/structure.blend")
            )],
        },
        "expected_version": cascade_token,
        "episode_ids": [shot.episode_id],
        "affected": [{
            "episode_id": shot.episode_id,
            "shot_id": shot.shot_id,
            "version": shot.version,
            "scope": "location_structure",
        }],
    })
    store.complete_cascade(reused_cascade_id)
    plans = validated_cascades(store)
    assert any(plan["cascade_id"] == reused_cascade_id for plan in plans)

    snapshot = _Snapshot(store)
    snapshot.location_structure_files(
        scene.location_structure.model_dump(mode="json"),
        "scenes/shot-1/v0002/reused-build-scene/scene.json",
    )

    blend_path = next(
        path for path in historical_build.output_paths if path.endswith("/structure.blend")
    )
    assert blend_path in snapshot.files


@pytest.mark.parametrize("changed_input", ["script", "asset_ids"])
def test_export_refuses_different_version_run_with_mismatched_recorded_location_inputs(
    tmp_path: Path,
    changed_input: str,
) -> None:
    from orchestrator.adapters.export.snapshot import _Snapshot

    project_dir = tmp_path / f"historical-mismatch-{changed_input}"
    project_dir.mkdir()
    store, _shot, _shot_token = _store_with_shot(project_dir)
    original = store.load(GenerationRun, "build-loc-test-v1")
    original_blend = next(
        path for path in original.output_paths if path.endswith("/structure.blend")
    )
    location, token = store.load_with_version(Location, "loc-test")
    if changed_input == "script":
        changes = {"build_script": location.build_script + "# different historical script\n"}
    else:
        _save_geometry(store, "s11b-different-structure-asset")
        changes = {"structure_asset_ids": ["s11b-different-structure-asset"]}
    revise_location_fields(
        store,
        "loc-test",
        expected_version=token,
        changes=changes,
    )
    historical = store.load(Location, "loc-test")

    with pytest.raises(JobError):
        _Snapshot(store).location_structure_files({
            "location_id": historical.location_id,
            "location_version": historical.version,
            "build_run_id": original.run_id,
            "blend_path": original_blend,
            "sha256": original.output_hashes[original_blend],
        }, "scenes/shot-1/v0002/mismatched-scene/scene.json")


@pytest.mark.parametrize("changed_input", ["script", "location_version"])
def test_scene_from_another_script_or_location_version_is_still_refused(
    tmp_path: Path, changed_input: str,
) -> None:
    project_dir = tmp_path / changed_input
    project_dir.mkdir()
    store, shot, _shot_token = _store_with_shot(project_dir)
    if changed_input == "location_version":
        _save_geometry(store, "fixture-prop")
    original_scene = _request(store, f"s11b-old-{changed_input}")
    _persist_fake_scene(store, original_scene)
    _location, token = store.load_with_version(Location, "loc-test")
    changes = (
        {"build_script": _location.build_script + "# changed script input\n"}
        if changed_input == "script"
        else {"placements": [{
            "asset_id": "fixture-prop", "position": [0.5, 0.0, 0.0],
            "dimensions": [0.5, 0.5, 0.5],
        }]}
    )
    revise_location_fields(store, "loc-test", changes=changes, expected_version=token)

    with pytest.raises(JobError):
        compose_render_request(
            store, shot_id=shot.shot_id, episode_id=shot.episode_id,
            run_id=f"s11b-reject-{changed_input}", mode="still", require_built_scene=True,
        )


def _save_texture(store: ProjectStore, asset_id: str) -> None:
    relative = f"assets/textures/{asset_id}/base.png"
    content = _PNG_1X1
    store._root.write_bytes(relative, content)
    store.save(Asset(
        asset_id=asset_id,
        type="texture",
        generated=True,
        license="CC0",
        file_path=relative,
        checksum=hashlib.sha256(content).hexdigest(),
    ), expected_version=0)


def _save_geometry(store: ProjectStore, asset_id: str) -> None:
    relative = f"incoming/{asset_id}.glb"
    content = _tiny_glb((0.5, 0.5, 0.5))
    store._root.write_bytes(relative, content)
    store.save(Asset(
        asset_id=asset_id,
        type="model",
        generated=False,
        source_url=f"https://assets.example.invalid/{asset_id}.glb",
        provider="fixture-provider",
        license="CC0",
        file_path=relative,
        checksum=hashlib.sha256(content).hexdigest(),
    ), expected_version=0)


def _save_hdri(store: ProjectStore, asset_id: str) -> None:
    relative = f"assets/environments/{asset_id}.hdr"
    content = (
        b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 1 +X 1\n"
        + bytes((128, 96, 64, 129))
    )
    store._root.write_bytes(relative, content)
    store.save(Asset(
        asset_id=asset_id,
        type="hdri",
        generated=False,
        file_path=relative,
        checksum=hashlib.sha256(content).hexdigest(),
        provider="fixture-provider",
        license="CC0-1.0",
        source_url=f"https://assets.example.invalid/{asset_id}.hdr",
    ), expected_version=0)


def _persist_fake_scene(store: ProjectStore, request) -> None:
    shot = store.load(Shot, request.shot_id, episode_id="ep1", version=request.shot_version)
    root = ProjectRoot(store._root.path)
    executable = root.write_bytes("fake-blender.exe", b"not an executable")
    settings = parse_settings({
        "project_root": str(root.path),
        "binaries": {"blender_exe": str(executable)},
    })
    adapter = BlenderAdapter(root, settings, popen=FakeSceneWorkerPopen())
    result = adapter.assemble_scene(
        request,
        Job(
            job_id=f"job-{request.run_id}",
            type="scene",
            shot_id=request.shot_id,
            run_id=request.run_id,
        ),
    )
    content = root.read_bytes(result.scene_path)
    store.append_shot_output(ShotOutput(
        output_id=f"output-{request.run_id}",
        episode_id="ep1",
        shot_id=request.shot_id,
        record_version=request.shot_version,
        kind=ShotOutputKind.SCENE,
        relative_path=result.scene_path,
        content_sha256=hashlib.sha256(content).hexdigest(),
    ), expected_version=len(store.list_shot_outputs(
        request.shot_id, episode_id=shot.episode_id,
    )))


def _move_shot_to_review(store: ProjectStore, shot: Shot) -> Shot:
    current, token = store.load_with_version(Shot, shot.shot_id, episode_id=shot.episode_id)
    for status in (
        ShotStatus.PLANNED, ShotStatus.BLOCKING, ShotStatus.BUILDING, ShotStatus.REVIEW,
    ):
        store.update(current.model_copy(update={"status": status}), expected_version=token)
        current, token = store.load_with_version(Shot, shot.shot_id, episode_id=shot.episode_id)
    return current


@pytest.mark.parametrize("changed_field", ["material", "environment", "dimensions"])
def test_material_environment_and_dimensions_edit_refuses_old_scene_and_fresh_plan_uses_current_value(
    tmp_path: Path, changed_field: str,
) -> None:
    project_dir = tmp_path / changed_field
    project_dir.mkdir()
    store, _shot, _shot_token = _store_with_shot(project_dir)
    if changed_field == "material":
        _save_texture(store, "wall-before")
        _save_texture(store, "wall-after")
        initial = {"material_overrides": {
            "Plaster": {"maps": {"base_color": "wall-before"}},
        }}
        changed = {"material_overrides": {
            "Plaster": {"maps": {"base_color": "wall-after"}},
        }}
    elif changed_field == "environment":
        _save_hdri(store, "sky-before")
        _save_hdri(store, "sky-after")
        initial = {"environment": EnvironmentBinding(asset_id="sky-before", strength=0.5)}
        changed = {"environment": EnvironmentBinding(asset_id="sky-after", strength=0.7)}
    else:
        _save_geometry(store, "dimension-prop")
        initial = {"placements": [{
            "asset_id": "dimension-prop", "position": [1.0, 0.0, 0.0],
            "dimensions": [0.4, 0.5, 0.6],
        }]}
        changed = {"placements": [{
            "asset_id": "dimension-prop", "position": [1.0, 0.0, 0.0],
            "dimensions": [0.8, 0.6, 0.4],
        }]}

    _location, token = store.load_with_version(Location, "loc-test")
    revise_location_fields(
        store, "loc-test", changes=initial, expected_version=token,
    )
    before_edit = _request(store, f"s11b-{changed_field}-old-scene")
    _persist_fake_scene(store, before_edit)

    _location, token = store.load_with_version(Location, "loc-test")
    revise_location_fields(
        store, "loc-test", changes=changed, expected_version=token,
    )

    with pytest.raises(JobError):
        compose_render_request(
            store,
            shot_id="shot-1",
            episode_id="ep1",
            run_id=f"s11b-{changed_field}-render-old-scene",
            mode="still",
            require_built_scene=True,
        )

    fresh = _request(store, f"s11b-{changed_field}-fresh-scene")
    assert fresh.location_structure is not None
    assert before_edit.location_structure is not None
    assert fresh.location_structure.build_run_id == before_edit.location_structure.build_run_id
    assert fresh.location_structure.sha256 == before_edit.location_structure.sha256
    assert fresh.location_structure.location_version == store.load(Location, "loc-test").version
    if changed_field == "material":
        assert fresh.location_material_overrides["Plaster"].maps["base_color"] == "wall-after"
    elif changed_field == "environment":
        assert fresh.scene.environment is not None
        assert fresh.scene.environment.asset_id == "sky-after"
    else:
        placed = _scene_object(fresh, "dimension-prop")
        assert placed["dimensions"] == [0.8, 0.6, 0.4]

