"""MatFuse output, placement validation, transport, fingerprint, and credit tests.

These tests use the real ProjectStore. No model or renderer is launched.
"""

from __future__ import annotations

import hashlib
import importlib
import io
import json
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from orchestrator.adapters.blender.runner import BlenderAdapter
from orchestrator.adapters.blender.scene import build_scene_plan, placement_binding_key
from orchestrator.adapters.matfuse.runner import MatFuseRequest, MatFuseResult
from orchestrator.domain import entities
from orchestrator.domain.entities import (
    Asset,
    GenerationRun,
    Job,
    Location,
    Shot,
    ShotOutput,
    ShotOutputKind,
)
from orchestrator.platform.containment import ProjectRoot
from orchestrator.platform.errors import JobError
from orchestrator.platform.settings import parse_settings
from orchestrator.service.compose import compose_render_request
from orchestrator.service.dependencies import create_location, revise_location
from orchestrator.service.runner import AdapterKind, AdapterRequest
from orchestrator.store.json_store import ProjectStore, RecordNotFound
from tests.service.test_asset_contract import _project_store, _tiny_glb


_MAP_ROLES = ("diffuse", "normal", "roughness", "specular")
_MODEL_LICENSE = (
    "TRELLIS.2 GGUF and supporting files (Aero-Ex, MIT); "
    "DINOv3 (Meta DINOv3 License, custom; upstream "
    "facebook/dinov3-vitl16-pretrain-lvd1689m is gated despite the MIT-tagged mirror); "
    "BRIA RMBG-2.0 (CC BY-NC 4.0; commercial use requires an agreement with BRIA)"
)
_MATFUSE_LICENSE = "MatFuse (gvecchio, MIT); CLIP ViT-B/16 (licence not stated by the source)"

def _png(color: tuple[int, int, int]) -> bytes:
    stream = io.BytesIO()
    Image.new("RGB", (256, 256), color).save(stream, format="PNG")
    return stream.getvalue()


def _stage_matfuse_result(
    root: ProjectRoot, request: MatFuseRequest,
) -> MatFuseResult:
    run_dir = f"props/surface-maps/{request.material_id}/{request.run_id}"
    maps: dict[str, str] = {}
    hashes: dict[str, str] = {}
    for index, role in enumerate(_MAP_ROLES):
        relative = f"{run_dir}/{role}.png"
        data = _png((index * 30, 40, 90))
        root.write_bytes(relative, data)
        maps[role] = relative
        hashes[role] = hashlib.sha256(data).hexdigest()

    request_path = f"{run_dir}/request.json"
    result_path = f"{run_dir}/result.json"
    pin_path = f"{run_dir}/pin-manifest.json"
    log_path = f"{run_dir}/logs/worker.log"
    request_payload = {
        "prompt": request.prompt,
        "seed": request.seed,
        "steps": 50,
        "guidance": 4.0,
        "size": 256,
        "out_dir": run_dir,
        "model_dir": "C:/fixture/matfuse",
        "clip_dir": "C:/fixture/clip",
    }
    root.write_text(request_path, json.dumps(request_payload, sort_keys=True))
    raw_result = {
        "maps": maps,
        "timings": {"load_seconds": 0.1, "generation_seconds": 0.2},
        "vram_peak_mib": 4000,
    }
    root.write_text(result_path, json.dumps(raw_result, sort_keys=True))
    root.write_text(pin_path, "{}\n")
    root.write_text(log_path, "fixture MatFuse worker log\n")
    return MatFuseResult(
        material_id=request.material_id,
        run_id=request.run_id,
        prompt=request.prompt,
        seed=request.seed,
        map_paths=maps,
        map_hashes=hashes,
        result_path=result_path,
        request_path=request_path,
        log_path=log_path,
        timings={"load_seconds": 0.1, "generation_seconds": 0.2},
        vram_peak_mib=4000,
    )


def _material_asset(
    root: ProjectRoot,
    store: ProjectStore,
    material_id: str = "mat-aged-enamel",
    *,
    asset_type: str = "material",
    corrupt_role: str | None = None,
) -> Asset:
    run_id = f"{material_id}-run"
    asset_directory = f"assets/materials/{material_id}"
    map_directory = f"props/surface-maps/{material_id}/{run_id}"
    map_rows: dict[str, dict[str, str]] = {}
    for index, role in enumerate(_MAP_ROLES):
        relative = f"{map_directory}/{role}.png"
        data = _png((index * 40, 80, 120))
        root.write_bytes(relative, data)
        map_rows[role] = {
            "path": relative,
            "sha256": hashlib.sha256(data).hexdigest(),
        }
    if corrupt_role is not None:
        map_rows[corrupt_role]["sha256"] = "0" * 64
    manifest = {
        "schema_version": 1,
        "maps": map_rows,
        "size": 256,
        "prompt": "chipped enamel with fine oxidation",
        "seed": 70707,
        "run_id": run_id,
    }
    manifest_path = f"{asset_directory}/material.json"
    manifest_bytes = (json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode()
    root.write_bytes(manifest_path, manifest_bytes)
    asset = Asset(
        asset_id=material_id,
        type=asset_type,
        generated=True,
        provider="matfuse",
        license="unverified-generated-output",
        model_or_voice_license=_MATFUSE_LICENSE,
        reuse_scope="project",
        file_path=manifest_path,
        checksum=hashlib.sha256(manifest_bytes).hexdigest(),
    )
    store.save(asset, expected_version=0)
    return asset


def _surface_detail(material_id: str = "mat-aged-enamel", *, strength: float = 0.35) -> Any:
    detail_type = getattr(entities, "SurfaceDetail", None)
    assert detail_type is not None, "A1.7 SurfaceDetail was not added to domain.entities"
    return detail_type(material_asset_id=material_id, normal_strength=strength)


def _placement(material_id: str = "mat-aged-enamel", *, strength: float = 0.35) -> Any:
    placement_type = getattr(entities, "AssetPlacement", None)
    assert placement_type is not None
    fields = placement_type.model_fields
    assert "surface_detail" in fields, (
        "AssetPlacement.surface_detail is missing; Amendment 1 replaces the original two-map-id form"
    )
    return placement_type.model_validate({
        "asset_id": "prop-enamel-pot",
        "position": (1.0, 2.0, 0.0),
        "dimensions": (0.4, 0.3, 0.25),
        "surface_detail": _surface_detail(material_id, strength=strength),
    })


def _model_asset(root: ProjectRoot, store: ProjectStore, *, front_yaw_deg: int = 90) -> Asset:
    model_frame_type = getattr(entities, "ModelFrame", None)
    assert model_frame_type is not None, "Amendment 1 ModelFrame is missing"
    frame = model_frame_type(
        front_yaw_deg=front_yaw_deg,
        nominal_dimensions_m=(0.4, 0.3, 0.25),
        turntable_run_id="turntable-1",
        sheet_sha256="a" * 64,
        source_run_id="mesh-run-1",
        source_reference_asset_id="prop-ref-1",
    )
    relative = "assets/models/prop-enamel-pot/mesh.glb"
    content = _tiny_glb((0.5, 1.0, 2.0))
    root.write_bytes(relative, content)
    asset = Asset(
        asset_id="prop-enamel-pot",
        type="model",
        generated=True,
        provider="comfyui-trellis2",
        license="unverified-generated-output",
        model_or_voice_license=_MODEL_LICENSE,
        reuse_scope="project",
        file_path=relative,
        checksum=hashlib.sha256(content).hexdigest(),
        model_frame=frame,
    )
    store.save(asset, expected_version=0)
    return asset


def _project(path: Path) -> tuple[ProjectRoot, ProjectStore]:
    root, store = _project_store(path)
    return root, store


def _location(*, material_id: str, location_id: str = "prop-room") -> Location:
    return Location(
        location_id=location_id,
        scene_look="bright",
        placements=[_placement(material_id)],
    )


@pytest.mark.parametrize("mismatch", ["run_id", "prompt", "seed", "map_path"])
def test_surface_map_recovery_requires_matching_manifest_run_prompt_seed_and_map_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mismatch: str,
) -> None:
    root, store = _project(tmp_path / mismatch)
    material_id = "recovery-material"
    asset = _material_asset(root, store, material_id)
    request = MatFuseRequest(
        material_id=material_id,
        run_id="requested-run",
        prompt="requested prompt",
        seed=17,
    )
    run_dir = f"props/surface-maps/{material_id}/{request.run_id}"
    map_paths = {
        role: f"{run_dir}/{role}.png"
        for role in _MAP_ROLES
    }
    manifest_values: dict[str, Any] = {
        "schema_version": 1,
        "maps": {
            role: {"path": map_paths[role], "sha256": "a" * 64}
            for role in _MAP_ROLES
        },
        "size": 256,
        "prompt": request.prompt,
        "seed": request.seed,
        "run_id": request.run_id,
    }
    if mismatch == "run_id":
        manifest_values["run_id"] = "prior-run"
    elif mismatch == "prompt":
        manifest_values["prompt"] = "different prompt"
    elif mismatch == "seed":
        manifest_values["seed"] = request.seed + 1
    elif mismatch == "map_path":
        manifest_values["maps"] = {
            role: {"path": f"assets/materials/{material_id}/{role}.png", "sha256": "a" * 64}
            for role in _MAP_ROLES
        }
    else:
        raise AssertionError(f"unknown mismatch case: {mismatch}")
    manifest = importlib.import_module("orchestrator.service.props").MaterialManifest.model_validate(
        manifest_values
    )
    service = importlib.import_module("orchestrator.service.props")
    monkeypatch.setattr(service, "load_verified_material_manifest", lambda _store, _material_id: manifest)
    job = Job(
        job_id=f"job-{mismatch}", type="surface_maps", target_id=material_id,
        run_id=request.run_id, attempts=1,
    )

    recovered = service._recover_completed_asset_run(
        store, job, AdapterKind.SURFACE_MAPS, request, asset,
    )

    assert recovered is None


def test_surface_maps_recovery_never_relabels_a_prior_run_for_shared_material(
    tmp_path: Path,
) -> None:
    root, store = _project(tmp_path / "shared-material-recovery")
    service = importlib.import_module("orchestrator.service.props")
    material_id = "shared-material"
    first_request = MatFuseRequest(
        material_id=material_id,
        run_id="first-run",
        prompt="first surface prompt",
        seed=11,
    )
    first_result = _stage_matfuse_result(root, first_request)
    first_job = Job(
        job_id="job-first-run", type="surface_maps", target_id=material_id,
        run_id=first_request.run_id, attempts=1,
    )
    service.persist_surface_maps_success(store, first_job, first_request, first_result)

    second_request = MatFuseRequest(
        material_id=material_id,
        run_id="second-run",
        prompt="second surface prompt",
        seed=22,
    )
    second_job = Job(
        job_id="job-second-run", type="surface_maps", target_id=material_id,
        run_id=second_request.run_id, attempts=1,
    )
    second_adapter_request = AdapterRequest(
        kind=AdapterKind.SURFACE_MAPS,
        payload={"request": second_request, "expected_version": 0},
        record_id=material_id,
        record_version=0,
        required_vram_gb=3.0,
        required_ram_gb=4.0,
        required_disk_gb=0.1,
        binding="project",
    )

    terminal = service.persist_prop_terminal(
        store,
        second_job,
        second_adapter_request,
        RuntimeError("second run did not complete"),
        status="failed",
    )

    assert terminal is not None and terminal.run_id == second_request.run_id
    assert terminal.status == "failed"
    assert store.load(GenerationRun, first_request.run_id).status == "completed"
    assert store.load(GenerationRun, second_request.run_id).status == "failed"


def test_location_creation_rejects_missing_wrong_type_and_bad_manifest(tmp_path: Path) -> None:
    cases = ("missing", "wrong-type", "bad-manifest")
    for case in cases:
        root, store = _project(tmp_path / case)
        material_id = f"material-{case}"
        if case == "wrong-type":
            _material_asset(root, store, material_id, asset_type="texture")
        elif case == "bad-manifest":
            _material_asset(root, store, material_id, corrupt_role="normal")

        with pytest.raises((JobError, ValueError), match="material|manifest|asset|normal"):
            create_location(store, _location(material_id=material_id, location_id=f"room-{case}"))

        with pytest.raises(RecordNotFound):
            store.load(Location, f"room-{case}")


def test_location_revision_revalidates_surface_detail_before_appending(tmp_path: Path) -> None:
    root, store = _project(tmp_path / "revision")
    _material_asset(root, store)
    original = create_location(store, _location(material_id="mat-aged-enamel"))
    before, token = store.load_with_version(Location, original.location_id)
    invalid_placement = _placement("material-that-does-not-exist")
    revised = before.model_copy(update={
        **before.next_version(),
        "placements": [invalid_placement],
    })
    revised = Location.model_validate(revised.model_dump(mode="python"))

    with pytest.raises((JobError, ValueError), match="material|manifest|asset"):
        revise_location(store, revised, expected_version=token)

    reopened = ProjectStore(ProjectRoot(root.path)).load(Location, original.location_id)
    assert reopened.version == 1
    assert reopened.placements[0].surface_detail.material_asset_id == "mat-aged-enamel"


def test_composition_transports_frame_and_material_maps_into_binding_and_scene_identity(
    tmp_path: Path,
) -> None:
    root, store = _project(tmp_path / "transport")
    _material_asset(root, store)
    model = _model_asset(root, store, front_yaw_deg=90)
    location = create_location(store, _location(material_id="mat-aged-enamel"))
    shot = store.load(Shot, "shot-1", episode_id="ep1")
    store.revise(
        shot.model_copy(update={**shot.next_version(), "location_id": location.location_id}),
        expected_version=shot.version,
    )

    request = compose_render_request(
        store, shot_id="shot-1", episode_id="ep1", run_id="frame-map-transport", mode="master",
    )
    binding_key = placement_binding_key(model.asset_id, "LocationPlacement001")
    binding = request.asset_bindings[binding_key]
    assert binding.front_yaw_deg == 90
    detail = binding.surface_detail
    detail_values = detail.model_dump(mode="json") if hasattr(detail, "model_dump") else detail
    assert detail_values["normal_path"].endswith("/normal.png")
    assert detail_values["roughness_path"].endswith("/roughness.png")
    assert detail_values["normal_sha256"] == hashlib.sha256(
        root.resolve(detail_values["normal_path"]).read_bytes()
    ).hexdigest()
    assert detail_values["roughness_sha256"] == hashlib.sha256(
        root.resolve(detail_values["roughness_path"]).read_bytes()
    ).hexdigest()
    assert detail_values["strength"] == pytest.approx(0.35)

    plan = build_scene_plan(request)
    plan_text = json.dumps(plan, sort_keys=True)
    assert "front_yaw_deg" in plan_text and "normal_sha256" in plan_text
    assert detail_values["normal_path"] in plan_text

    shared = request.shared_location
    if shared is None:
        from orchestrator.adapters.blender.scene import SharedLocation

        shared = SharedLocation(
            episode_id="ep1",
            location_id=location.location_id,
            location_version=location.version,
            camera_id=request.camera_profile.camera_id,
            object_names=tuple(item.name for item in request.scene.objects),
            light_names=tuple(item.name for item in request.scene.lights),
            material_names=tuple(item.name for item in request.scene.materials),
        )
        request = request.model_copy(update={"shared_location": shared})
    from orchestrator.adapters.blender.shared_base import SharedBase

    first_plan = build_scene_plan(request)
    first = SharedBase.prepare(
        root, request, first_plan, worker_sha256="b" * 64, blender_sha256="c" * 64,
        attempt="renders/shot-1/v0002/frame-map-transport/attempt-0001",
    )
    for index, changes in enumerate((
        {"front_yaw_deg": 180},
        {"surface_detail": {**detail_values, "normal_sha256": "e" * 64, "strength": 0.6}},
    ), start=2):
        altered_binding = type(binding).model_validate(
            binding.model_dump(mode="python") | changes
        )
        altered_request = request.model_copy(update={
            "asset_bindings": {**request.asset_bindings, binding_key: altered_binding},
        })
        altered_plan = build_scene_plan(altered_request)
        altered = SharedBase.prepare(
            root, altered_request, altered_plan, worker_sha256="b" * 64,
            blender_sha256="c" * 64,
            attempt=f"renders/shot-1/v0002/frame-map-transport/attempt-{index:04d}",
        )
        assert first.key != altered.key, (
            f"{next(iter(changes))} was omitted from the shared-scene identity"
        )


def test_material_asset_and_model_asset_are_publication_blockers_in_placed_scene(
    tmp_path: Path,
) -> None:
    root, store = _project(tmp_path / "credits")
    material = _material_asset(root, store)
    model = _model_asset(root, store, front_yaw_deg=270)
    location = create_location(store, _location(material_id=material.asset_id))
    shot = store.load(Shot, "shot-1", episode_id="ep1")
    shot = shot.model_copy(update={**shot.next_version(), "location_id": location.location_id})
    store.revise(shot, expected_version=shot.version - 1)
    shot = store.load(Shot, "shot-1", episode_id="ep1")
    request = compose_render_request(
        store, shot_id=shot.shot_id, episode_id=shot.episode_id,
        run_id="credits-with-material", mode="master",
    )
    assembled = BlenderAdapter(root, parse_settings({"project_root": str(root.path)})).assemble_scene(
        request,
        Job(job_id="scene-job", type="build_scene", shot_id=shot.shot_id,
            episode_id=shot.episode_id, run_id=request.run_id),
    )
    scene_bytes = root.read_bytes(assembled.scene_path)
    store.append_shot_output(
        ShotOutput(
            output_id="credits-scene",
            episode_id=shot.episode_id,
            shot_id=shot.shot_id,
            record_version=shot.version,
            kind=ShotOutputKind.SCENE,
            relative_path=assembled.scene_path,
            content_sha256=hashlib.sha256(scene_bytes).hexdigest(),
        ),
        expected_version=0,
    )

    credits = importlib.import_module("orchestrator.service.credits")
    report = credits.collect_credits_for_shots(store, [shot])

    entries = {row["asset_id"]: row for row in report["entries"]}
    assert set(entries) == {model.asset_id, material.asset_id}
    blocker_text = "\n".join(report["publication_blockers"])
    assert model.asset_id in blocker_text and material.asset_id in blocker_text
    assert any("unverified-generated-output" in blocker for blocker in report["publication_blockers"])


def test_credits_match_each_surface_detail_to_one_of_multiple_asset_placements(
    tmp_path: Path,
) -> None:
    root, store = _project(tmp_path / "multiple-placement-credits")
    first_material = _material_asset(root, store, "mat-first")
    second_material = _material_asset(root, store, "mat-second")
    model = _model_asset(root, store)
    placements = [
        _placement(first_material.asset_id, strength=0.2).model_copy(
            update={"position": (0.0, 0.0, 0.0)}
        ),
        _placement(second_material.asset_id, strength=0.8).model_copy(
            update={"position": (1.0, 0.0, 0.0)}
        ),
    ]
    location = create_location(
        store,
        _location(material_id=first_material.asset_id).model_copy(update={"placements": placements}),
    )
    shot = store.load(Shot, "shot-1", episode_id="ep1")
    store.revise(
        shot.model_copy(update={**shot.next_version(), "location_id": location.location_id}),
        expected_version=shot.version,
    )
    shot = store.load(Shot, "shot-1", episode_id="ep1")
    adapter = BlenderAdapter(root, parse_settings({"project_root": str(root.path)}))

    def append_scene_output(run_id: str, output_id: str, *, corrupt_detail: bool = False) -> None:
        request = compose_render_request(
            store, shot_id=shot.shot_id, episode_id=shot.episode_id,
            run_id=run_id, mode="master",
        )
        assembled = adapter.assemble_scene(
            request,
            Job(job_id=f"job-{run_id}", type="build_scene", shot_id=shot.shot_id,
                episode_id=shot.episode_id, run_id=request.run_id),
        )
        if corrupt_detail:
            artifact = json.loads(root.read_text(assembled.scene_path, encoding="utf-8"))
            scene_objects = artifact["plan"]["scene"]["objects"]
            placement_object = next(
                obj for obj in scene_objects if obj.get("asset_id") == model.asset_id
            )
            placement_object["surface_detail"]["normal_sha256"] = "0" * 64
            root.write_text(
                assembled.scene_path,
                json.dumps(artifact, sort_keys=True, indent=2, allow_nan=False),
            )
        scene_bytes = root.read_bytes(assembled.scene_path)
        output_count = len(store.list_shot_outputs(
            shot.shot_id, episode_id=shot.episode_id, record_version=shot.version,
            kind=ShotOutputKind.SCENE,
        ))
        store.append_shot_output(
            ShotOutput(
                output_id=output_id,
                episode_id=shot.episode_id,
                shot_id=shot.shot_id,
                record_version=shot.version,
                kind=ShotOutputKind.SCENE,
                relative_path=assembled.scene_path,
                content_sha256=hashlib.sha256(scene_bytes).hexdigest(),
            ),
            expected_version=output_count,
        )

    append_scene_output("credits-multiple-materials", "credits-multiple-good")
    report = importlib.import_module("orchestrator.service.credits").collect_credits_for_shots(
        store, [shot],
    )
    assert {row["asset_id"] for row in report["entries"]} == {
        model.asset_id, first_material.asset_id, second_material.asset_id,
    }

    append_scene_output(
        "credits-unbound-material", "credits-multiple-bad", corrupt_detail=True,
    )
    with pytest.raises(JobError, match="does not match material Asset"):
        importlib.import_module("orchestrator.service.credits").collect_credits_for_shots(
            store, [shot],
        )


def test_credits_for_a_retained_scene_survive_a_later_location_material_revision(
    tmp_path: Path,
) -> None:
    root, store = _project(tmp_path / "retained-scene-credits")
    original_material = _material_asset(root, store, "mat-original")
    replacement_material = _material_asset(root, store, "mat-replacement")
    model = _model_asset(root, store)
    location = create_location(store, _location(material_id=original_material.asset_id))
    shot = store.load(Shot, "shot-1", episode_id="ep1")
    store.revise(
        shot.model_copy(update={**shot.next_version(), "location_id": location.location_id}),
        expected_version=shot.version,
    )
    shot = store.load(Shot, "shot-1", episode_id="ep1")
    adapter = BlenderAdapter(root, parse_settings({"project_root": str(root.path)}))
    request = compose_render_request(
        store, shot_id=shot.shot_id, episode_id=shot.episode_id, run_id="retained", mode="master",
    )
    assembled = adapter.assemble_scene(
        request,
        Job(job_id="job-retained", type="build_scene", shot_id=shot.shot_id,
            episode_id=shot.episode_id, run_id=request.run_id),
    )
    scene_bytes = root.read_bytes(assembled.scene_path)
    store.append_shot_output(
        ShotOutput(
            output_id="retained-scene", episode_id=shot.episode_id, shot_id=shot.shot_id,
            record_version=shot.version, kind=ShotOutputKind.SCENE,
            relative_path=assembled.scene_path,
            content_sha256=hashlib.sha256(scene_bytes).hexdigest(),
        ),
        expected_version=0,
    )

    before, token = store.load_with_version(Location, location.location_id)
    revised = Location.model_validate(before.model_copy(update={
        **before.next_version(),
        "placements": [_placement(replacement_material.asset_id, strength=0.9)],
    }).model_dump(mode="python"))
    revise_location(store, revised, expected_version=token)

    report = importlib.import_module("orchestrator.service.credits").collect_credits_for_shots(
        store, [shot],
    )
    credited = {row["asset_id"] for row in report["entries"]}
    assert original_material.asset_id in credited
    assert replacement_material.asset_id not in credited
    assert model.asset_id in credited


def test_amendment_one_material_asset_record_round_trips_with_manifest_hash(tmp_path: Path) -> None:
    root, store = _project(tmp_path / "material-roundtrip")
    asset = _material_asset(root, store)

    reopened = ProjectStore(ProjectRoot(root.path)).load(Asset, asset.asset_id)
    manifest = json.loads(root.read_text(reopened.file_path, encoding="utf-8"))

    assert reopened.type == "material" and reopened.generated is True
    assert reopened.provider == "matfuse" and reopened.reuse_scope == "project"
    assert reopened.checksum == hashlib.sha256(root.read_bytes(reopened.file_path)).hexdigest()
    assert set(manifest["maps"]) == set(_MAP_ROLES)
    assert manifest["size"] == 256
    for row in manifest["maps"].values():
        data = root.read_bytes(row["path"])
        with Image.open(io.BytesIO(data)) as image:
            image.load()
            assert image.size == (256, 256) and image.mode == "RGB"
        assert hashlib.sha256(data).hexdigest() == row["sha256"]


def test_matfuse_success_persists_one_material_asset_and_completed_receipt_atomically(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Persist one material Asset and its receipt through the typed adapter seam."""
    root, store = _project(tmp_path / "atomic-persist")
    service = importlib.import_module("orchestrator.service.props")
    request = MatFuseRequest(
        material_id="atomic-material",
        run_id="atomic-material-run",
        prompt="aged ceramic with hairline crazing",
        seed=70707,
    )
    result = _stage_matfuse_result(root, request)
    job = Job(job_id="atomic-job", type="surface_maps", target_id=request.material_id,
              run_id=request.run_id)
    original_command = store.command
    command_count = 0

    @contextmanager
    def counted_command():
        nonlocal command_count
        command_count += 1
        with original_command():
            yield

    # The service must use one command for Asset plus completed GenerationRun.
    # The exact context-manager implementation is intentionally tested through the real store.
    monkeypatch.setattr(store, "command", counted_command)
    persist = getattr(service, "persist_surface_maps_success")
    asset = persist(store, job, request, result)

    reopened = ProjectStore(ProjectRoot(root.path))
    persisted_asset = reopened.load(Asset, "atomic-material")
    persisted_run = reopened.load(GenerationRun, request.run_id)
    assert asset.type == persisted_asset.type == "material"
    assert persisted_asset.file_path == "assets/materials/atomic-material/material.json"
    assert persisted_asset.checksum == hashlib.sha256(
        reopened._root.read_bytes(persisted_asset.file_path)
    ).hexdigest()
    assert persisted_run.status == "completed"
    manifest = json.loads(reopened._root.read_text(persisted_asset.file_path, encoding="utf-8"))
    expected_run_dir = f"props/surface-maps/{request.material_id}/{request.run_id}/"
    assert all(
        map_row["path"].startswith(expected_run_dir)
        for map_row in manifest["maps"].values()
    )
    assert not any(
        reopened._root.resolve(f"assets/materials/{request.material_id}/{role}.png").exists()
        for role in _MAP_ROLES
    ), "material maps remain in their run directory without asset-directory duplicates"
    assert command_count == 1
    registry_files = sorted(root.resolve("assets/registry").glob("*.json"))
    assert [path.stem for path in registry_files] == ["atomic-material"], (
        "A1.7 requires one material Asset; legacy per-map texture Assets must not be registered"
    )


def test_failed_surface_maps_leave_files_they_did_not_write_in_the_asset_folder(
    tmp_path: Path,
) -> None:
    root, store = _project(tmp_path)
    service = importlib.import_module("orchestrator.service.props")
    material_id = "shared-folder"
    request = MatFuseRequest(
        material_id=material_id, run_id="failing-run", prompt="aged painted metal", seed=5,
    )
    job = Job(job_id="job-failing-run", type="surface_maps", target_id=material_id,
              run_id=request.run_id, attempts=1)
    adapter_request = AdapterRequest(
        kind=AdapterKind.SURFACE_MAPS,
        payload={"request": request, "expected_version": 0},
        record_id=material_id,
        record_version=0,
        required_vram_gb=3.0,
        required_ram_gb=4.0,
        required_disk_gb=0.1,
        binding="project",
    )
    folder = f"assets/materials/{material_id}"
    root.make_dir(folder)
    root.write_text(f"{folder}/notes.txt", "creator's own file\n")
    foreign_manifest = json.dumps({"schema_version": 1, "run_id": "some-other-run"}) + "\n"
    root.write_text(f"{folder}/material.json", foreign_manifest)

    terminal = service.persist_prop_terminal(
        store, job, adapter_request, RuntimeError("worker failed"), status="failed",
    )

    assert terminal is not None and terminal.status == "failed"
    assert root.read_text(f"{folder}/notes.txt", encoding="utf-8") == "creator's own file\n"
    assert root.read_text(f"{folder}/material.json", encoding="utf-8") == foreign_manifest


@pytest.mark.parametrize("failure_point", ["before_asset", "between_asset_and_receipt"])
def test_matfuse_persistence_failure_recovery_survives_reopening(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure_point: str,
) -> None:
    """Recovery uses the prop terminal saver after a partial atomic publication."""
    root, store = _project(tmp_path / failure_point)
    service = importlib.import_module("orchestrator.service.props")
    material_id = f"recovery-{failure_point}"
    run_id = f"{material_id}-run"
    request = MatFuseRequest(
        material_id=material_id, run_id=run_id, prompt="aged painted metal", seed=70707,
    )
    result = _stage_matfuse_result(root, request)
    job = Job(job_id=f"job-{run_id}", type="surface_maps", target_id=material_id,
              run_id=run_id, attempts=1)
    adapter_request = AdapterRequest(
        kind=AdapterKind.SURFACE_MAPS,
        payload={"request": request, "expected_version": 0},
        record_id=material_id,
        record_version=0,
        required_vram_gb=3.0,
        required_ram_gb=4.0,
        required_disk_gb=0.1,
        binding="project",
    )
    persist = getattr(service, "persist_surface_maps_success")
    terminal = getattr(service, "persist_prop_terminal")
    original_save = ProjectStore.save

    def fail_at_boundary(self, entity, *args: Any, **kwargs: Any):
        if failure_point == "before_asset" and isinstance(entity, Asset) and entity.asset_id == material_id:
            raise OSError("injected failure before material Asset save")
        if (failure_point == "between_asset_and_receipt"
                and isinstance(entity, GenerationRun) and entity.run_id == run_id
                and entity.status == "completed"):
            raise OSError("injected failure after material Asset save")
        return original_save(self, entity, *args, **kwargs)

    with monkeypatch.context() as patcher:
        patcher.setattr(ProjectStore, "save", fail_at_boundary)
        with pytest.raises(Exception, match="injected failure"):
            persist(store, job, request, result)

    terminal(store, job, adapter_request, OSError("injected persistence failure"), status="failed")
    reopened = ProjectStore(ProjectRoot(root.path))
    if failure_point == "before_asset":
        with pytest.raises(RecordNotFound):
            reopened.load(Asset, material_id)
        assert reopened.load(GenerationRun, run_id).status == "failed"
        assert all(not root.resolve(path).exists() for path in result.map_paths.values()), (
            "failed material generation retained staged maps without an Asset"
        )
        assert not root.resolve(f"assets/materials/{material_id}/material.json").exists(), (
            "failed material generation retained its staged manifest without an Asset"
        )
    else:
        saved_asset = reopened.load(Asset, material_id)
        assert saved_asset.type == "material"
        assert root.resolve(saved_asset.file_path).is_file()
