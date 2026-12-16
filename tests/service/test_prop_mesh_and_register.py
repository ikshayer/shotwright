"""TRELLIS input, mesh receipt, registration, recovery and schema contract tests."""

from __future__ import annotations

import hashlib
import importlib
import json
import struct
import zlib
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from orchestrator.domain.entities import (
    Asset, Episode, GenerationRun, Job, Location, Project, Shot, ShotOutput, ShotOutputKind,
)
from orchestrator.jobs.journal import append_job, read_job
from orchestrator.platform.containment import ProjectRoot
from tests.location_support import make_location
from orchestrator.store.json_store import ProjectStore, RecordNotFound
from tests.adapters.comfyui.test_trellis_contract import _synthetic_glb

PROVIDER = "comfyui-z-image"
MESH_TOOL = "comfyui-trellis2"


def _props():
    return importlib.import_module("orchestrator.service.props")


def _store(tmp_path: Path) -> tuple[ProjectRoot, ProjectStore]:
    path = tmp_path / "project"
    path.mkdir(parents=True, exist_ok=True)
    root = ProjectRoot(path)
    store = ProjectStore(root)
    store.save(Project(project_id="p1", title="Prop mesh tests", output_profile="dvr-2005"), expected_version=0)
    return root, store


def _png(width: int = 2, height: int = 2, *, color_type: int = 2) -> bytes:
    channels = {0: 1, 2: 3, 4: 2, 6: 4}[color_type]
    rows = b"".join(b"\0" + b"\x80" * (channels * width) for _ in range(height))
    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xffffffff)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, color_type, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(rows))
        + chunk(b"IEND", b"")
    )


def _save_reference(root: ProjectRoot, store: ProjectStore, *, asset_id: str = "ref-1",
                    provider: str = PROVIDER, generated: bool = True,
                    image: bytes | None = None, run_status: str = "completed",
                    run_hash_override: str | None = None) -> Asset:
    image = _png() if image is None else image
    relative = f"props/references/{asset_id}/run-ref/reference.png"
    root.write_bytes(relative, image)
    digest = hashlib.sha256(image).hexdigest()
    asset = Asset(
        asset_id=asset_id, type="reference", generated=generated, provider=provider,
        license="Apache-2.0", model_or_voice_license="fixture components; unverified",
        file_path=relative, checksum=digest, reuse_scope="project",
    )
    store.save(asset, expected_version=0)
    receipt_digest = run_hash_override or digest
    store.save(GenerationRun(
        run_id="run-ref", tool="comfyui", tool_version="fixture", invocation="{}",
        output_paths=[relative], output_hashes={relative: receipt_digest}, status=run_status,
    ), expected_version=0)
    return asset


def _save_mesh_and_turntable(root: ProjectRoot, store: ProjectStore, *,
                             mesh_run_id: str = "mesh-run-1", turntable_run_id: str = "turntable-1",
                             mesh: bytes | None = None, sidecar_mesh_hash: str | None = None,
                             sidecar_sheet_hash: str | None = None,
                             sheet: bytes | None = None) -> tuple[str, str, str]:
    mesh = _synthetic_glb(faces=25_000) if mesh is None else mesh
    sheet = _png(1024, 1024) if sheet is None else sheet
    mesh_path = f"props/meshes/{mesh_run_id}/mesh.glb"
    root.write_bytes(mesh_path, mesh)
    mesh_hash = hashlib.sha256(mesh).hexdigest()
    reference = store.load(Asset, "ref-1")
    metadata_path = f"props/meshes/{mesh_run_id}/metadata.json"
    metadata = {
        "status": "completed",
        "run_id": mesh_run_id,
        "reference_asset_id": "ref-1",
        "reference_sha256": reference.checksum,
        "detail": "standard",
        "seed": 70707,
    }
    metadata_bytes = json.dumps(metadata, sort_keys=True).encode("utf-8")
    root.write_bytes(metadata_path, metadata_bytes)
    metadata_hash = hashlib.sha256(metadata_bytes).hexdigest()
    store.save(GenerationRun(
        run_id=mesh_run_id, tool=MESH_TOOL, tool_version="fixture ComfyUI", invocation="{}",
        seed=70707, settings={
            "reference_asset_id": "ref-1", "detail": "standard", "target_face_num": 25_000,
        },
        output_paths=[mesh_path, metadata_path],
        output_hashes={mesh_path: mesh_hash, metadata_path: metadata_hash}, status="completed",
    ), expected_version=0)

    sheet_path = f"props/meshes/{mesh_run_id}/turntables/{turntable_run_id}/turntable.png"
    sidecar_path = f"props/meshes/{mesh_run_id}/turntables/{turntable_run_id}/turntable.json"
    root.write_bytes(sheet_path, sheet)
    sheet_hash = hashlib.sha256(sheet).hexdigest()
    from orchestrator.adapters.blender.turntable import turntable_camera_settings

    sidecar = {
        "mesh_run_id": mesh_run_id,
        "mesh_sha256": sidecar_mesh_hash or mesh_hash,
        "sheet_sha256": sidecar_sheet_hash or sheet_hash,
        "yaw_order": [0, 90, 180, 270],
        "camera": turntable_camera_settings(),
        "engine": "BLENDER_EEVEE",
        "resolution": [1024, 1024],
    }
    root.write_text(sidecar_path, json.dumps(sidecar, sort_keys=True))
    sidecar_hash = hashlib.sha256(root.read_bytes(sidecar_path)).hexdigest()
    store.save(GenerationRun(
        run_id=turntable_run_id, tool="blender", tool_version="fixture",
        invocation="{}", input_paths=[mesh_path], output_paths=[sheet_path, sidecar_path],
        output_hashes={sheet_path: sheet_hash, sidecar_path: sidecar_hash}, status="completed",
    ), expected_version=0)
    return mesh_path, sheet_path, sidecar_path


def _register(root: ProjectRoot, store: ProjectStore, *, asset_id: str = "prop-1",
              mesh_run_id: str = "mesh-run-1", turntable_run_id: str = "turntable-1",
              front_yaw_deg: int = 90):
    body = _props().RegisterPropBody(
        asset_id=asset_id, front_yaw_deg=front_yaw_deg,
        nominal_dimensions_m=(0.42, 0.31, 0.18),
        turntable_run_id=turntable_run_id, expected_version=0,
    )
    return _props().register_prop(store, mesh_run_id=mesh_run_id, body=body)


@pytest.mark.parametrize(
    "changes",
    [
        {"reference_asset_id": "ref-1", "detail": "ultra"},
        {"reference_asset_id": "ref-1", "seed": -1},
        {"reference_asset_id": "ref-1", "seed": 2**31},
        {"reference_asset_id": "ref-1", "seed": True},
        {"reference_asset_id": "ref-1", "seed": "70707"},
        {"reference_asset_id": "ref-1", "label": "x" * 81},
        {"reference_asset_id": "ref-1", "extra": "forbidden"},
    ],
)
def test_prop_mesh_body_is_strict_about_detail_seed_and_label(changes: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        _props().PropMeshBody.model_validate(changes)


def test_prop_mesh_defaults_and_seed_endpoints() -> None:
    body_type = _props().PropMeshBody
    assert body_type(reference_asset_id="ref-1").detail == "standard"
    assert body_type(reference_asset_id="ref-1").seed == 70707
    for seed in (0, 2**31 - 1):
        assert body_type(reference_asset_id="ref-1", seed=seed).seed == seed


def test_mesh_composition_requires_an_immutable_generated_reference_receipt_and_rehash(tmp_path: Path) -> None:
    root, store = _store(tmp_path)
    asset = _save_reference(root, store)
    body = _props().PropMeshBody(reference_asset_id=asset.asset_id)
    request = _props().compose_prop_mesh_request(store, body=body, run_id="mesh-run-1")
    assert request.reference_asset_id == "ref-1"
    assert request.reference_sha256 == asset.checksum
    assert request.seed == 70707

    root.write_bytes(asset.file_path, _png() + b"changed after reference generation")
    with pytest.raises(Exception, match="(?i)(hash|checksum|changed)"):
        _props().compose_prop_mesh_request(store, body=body, run_id="mesh-run-2")


def test_mesh_composition_refuses_a_missing_reference_asset(tmp_path: Path) -> None:
    _root, store = _store(tmp_path)
    body = _props().PropMeshBody(reference_asset_id="missing-reference")
    with pytest.raises(Exception) as caught:
        _props().compose_prop_mesh_request(store, body=body, run_id="mesh-run-missing")
    assert not isinstance(caught.value, (ImportError, TypeError, AttributeError, AssertionError))


@pytest.mark.parametrize("color_type", [2, 6])
def test_mesh_reference_accepts_rgb_and_rgba_stills(tmp_path: Path, color_type: int) -> None:
    root, store = _store(tmp_path)
    asset = _save_reference(root, store, image=_png(2, 2, color_type=color_type))
    body = _props().PropMeshBody(reference_asset_id=asset.asset_id)
    request = _props().compose_prop_mesh_request(store, body=body, run_id=f"mesh-{color_type}")
    assert request.reference_asset_id == asset.asset_id


@pytest.mark.parametrize(
    "fault",
    [
        {"provider": "upload"},
        {"generated": False},
        {"run_status": "failed"},
        {"run_hash_override": "0" * 64},
        {"image": b"not an image"},
        {"image": _png(2, 2, color_type=0)},
        {"image": _png(4097, 1)},
    ],
)
def test_mesh_refuses_non_prop_reference_or_bad_reference_receipt(tmp_path: Path, fault: dict[str, Any]) -> None:
    root, store = _store(tmp_path)
    _save_reference(root, store, **fault)
    body = _props().PropMeshBody(reference_asset_id="ref-1")
    with pytest.raises(Exception) as caught:
        _props().compose_prop_mesh_request(store, body=body, run_id="mesh-run-1")
    assert not isinstance(caught.value, (ImportError, TypeError, AttributeError, AssertionError))


@pytest.mark.parametrize("yaw", [0, 90, 180, 270])
def test_registration_is_bound_to_turntable_run_and_model_frame_survives_reopen(
    tmp_path: Path, yaw: int,
) -> None:
    root, store = _store(tmp_path)
    _save_reference(root, store)
    mesh_path, sheet_path, _sidecar_path = _save_mesh_and_turntable(root, store)

    asset = _register(root, store, asset_id=f"prop-yaw-{yaw}", front_yaw_deg=yaw)
    reopened = ProjectStore(ProjectRoot(root.path))
    loaded = reopened.load(Asset, f"prop-yaw-{yaw}")
    frame = loaded.model_frame
    assert (loaded.type, loaded.generated, loaded.provider, loaded.license) == (
        "model", True, "comfyui-trellis2", "unverified-generated-output",
    )
    assert loaded.reuse_scope == "project"
    assert loaded.checksum == hashlib.sha256(root.read_bytes(mesh_path)).hexdigest()
    assert Path(loaded.file_path).as_posix() == f"assets/models/prop-yaw-{yaw}/mesh.glb"
    assert frame.front_yaw_deg == yaw
    assert frame.nominal_dimensions_m == (0.42, 0.31, 0.18)
    assert frame.turntable_run_id == "turntable-1"
    assert frame.sheet_sha256 == hashlib.sha256(root.read_bytes(sheet_path)).hexdigest()
    assert frame.source_run_id == "mesh-run-1"
    assert frame.source_reference_asset_id == "ref-1"
    assert "DINOv3" in (loaded.model_or_voice_license or "")
    assert "BRIA" in (loaded.model_or_voice_license or "")
    assert reopened.load(GenerationRun, "mesh-run-1").status == "completed"
    assert asset.model_frame == loaded.model_frame


def test_one_mesh_run_can_be_registered_as_two_props(tmp_path: Path) -> None:
    root, store = _store(tmp_path)
    _save_reference(root, store)
    _save_mesh_and_turntable(root, store)
    first = _register(root, store, asset_id="prop-left")
    second = _register(root, store, asset_id="prop-right", front_yaw_deg=270)
    assert first.asset_id != second.asset_id
    assert first.checksum == second.checksum
    assert first.model_frame.turntable_run_id == second.model_frame.turntable_run_id == "turntable-1"


@pytest.mark.parametrize(
    "fault",
    ["unknown_mesh_run", "unknown_turntable_run", "changed_mesh", "stale_sidecar_mesh",
     "stale_sidecar_sheet", "existing_asset_id"],
)
def test_registration_refuses_unknown_stale_or_colliding_records(tmp_path: Path, fault: str) -> None:
    root, store = _store(tmp_path)
    _save_reference(root, store)
    mesh_path, _sheet_path, _sidecar = _save_mesh_and_turntable(
        root, store, sidecar_mesh_hash="f" * 64 if fault == "stale_sidecar_mesh" else None,
        sidecar_sheet_hash="f" * 64 if fault == "stale_sidecar_sheet" else None,
    )
    asset_id = "already-used" if fault == "existing_asset_id" else "new-prop"
    if fault == "existing_asset_id":
        store.save(Asset(
            asset_id=asset_id, type="model", generated=False, license="CC0",
        ), expected_version=0)
    if fault == "changed_mesh":
        root.write_bytes(mesh_path, b"mesh changed after run receipt")

    body = _props().RegisterPropBody(
        asset_id=asset_id, front_yaw_deg=0, nominal_dimensions_m=(0.4, 0.3, 0.2),
        turntable_run_id="no-such-turntable" if fault == "unknown_turntable_run" else "turntable-1",
        expected_version=0,
    )
    mesh_run_id = "no-such-mesh" if fault == "unknown_mesh_run" else "mesh-run-1"
    with pytest.raises(Exception) as caught:
        _props().register_prop(store, mesh_run_id=mesh_run_id, body=body)
    assert not isinstance(caught.value, (ImportError, TypeError, AttributeError, AssertionError))
    with pytest.raises(RecordNotFound):
        store.load(Asset, "new-prop")


@pytest.mark.parametrize("mutation", ["missing_turntable", "bad_dimensions", "bad_yaw", "bad_version"])
def test_register_prop_body_rejects_unbound_or_invalid_values(mutation: str) -> None:
    values: dict[str, Any] = {
        "asset_id": "prop-1", "front_yaw_deg": 0,
        "nominal_dimensions_m": (0.4, 0.3, 0.2),
        "turntable_run_id": "turntable-1", "expected_version": 0,
    }
    if mutation == "missing_turntable":
        del values["turntable_run_id"]
    elif mutation == "bad_dimensions":
        values["nominal_dimensions_m"] = (0.4, 0, 0.2)
    elif mutation == "bad_yaw":
        values["front_yaw_deg"] = 45
    else:
        values["expected_version"] = 1
    with pytest.raises(ValidationError):
        _props().RegisterPropBody.model_validate(values)


def test_registration_rejects_a_glb_that_changed_structure_even_if_receipts_are_rehashed(tmp_path: Path) -> None:
    # A1.4: registration runs the common GLB validator before copying/importing the model.
    root, store = _store(tmp_path)
    _save_reference(root, store)
    malformed = bytearray(_synthetic_glb(faces=25_000))
    malformed[:4] = b"BAD!"
    malformed_bytes = bytes(malformed)
    _save_mesh_and_turntable(root, store, mesh=malformed_bytes)
    _props()
    with pytest.raises(Exception) as caught:
        _register(root, store)
    assert not isinstance(caught.value, (ImportError, TypeError, AttributeError, AssertionError))


def test_legacy_asset_location_and_job_load_without_amendment_fields_and_new_records_round_trip(tmp_path: Path) -> None:
    """A1.16: no schema bump; missing optional fields default to None."""
    root, store = _store(tmp_path)
    asset_data = {
        "schema_version": 2, "asset_id": "legacy-asset", "type": "reference", "generated": False,
        "license": "CC0", "file_path": None, "checksum": None, "reuse_scope": "project",
        "_store_version": 1,
    }
    root.write_text("assets/registry/legacy-asset.json", json.dumps(asset_data))
    location_data = {
        "schema_version": 2, "location_id": "legacy-location", "version": 1, "supersedes": None,
        "build_script": "import bpy\n",
        "placements": [{"asset_id": "legacy-model", "position": [0, 0, 0], "dimensions": [1, 1, 1]}],
        "structure_asset_ids": [], "material_overrides": {}, "environment": None, "camera_rigs": [],
        "_mutation_token": 1, "_predecessor_token": 0,
    }
    root.write_text("locations/legacy-location/v0001.json", json.dumps(location_data))
    legacy_job = Job(job_id="legacy-job", type="render", state="queued").model_dump(mode="json")
    legacy_job.pop("target_id", None)
    root.write_text("state/jobs/legacy-job.jsonl", json.dumps(legacy_job) + "\n")

    legacy_asset = store.load(Asset, "legacy-asset")
    legacy_location = store.load(Location, "legacy-location")
    assert legacy_asset.model_frame is None and legacy_asset.schema_version == 2
    assert legacy_location.placements[0].surface_detail is None and legacy_location.schema_version == 2
    old_job = Job.model_validate(read_job(root, "legacy-job"))
    assert old_job.target_id is None
    assert old_job.schema_version == 2

    from orchestrator.domain.entities import ModelFrame

    model_frame = ModelFrame(
        front_yaw_deg=90, nominal_dimensions_m=(0.4, 0.3, 0.2),
        turntable_run_id="turntable-1", sheet_sha256="a" * 64,
        source_run_id="mesh-run-1", source_reference_asset_id="ref-1",
    )
    new_asset = Asset(
        asset_id="round-trip", type="model", generated=True, provider=MESH_TOOL,
        license="unverified-generated-output", file_path="assets/models/round-trip/mesh.glb",
        checksum="b" * 64, reuse_scope="project", model_frame=model_frame,
    )
    store.save(new_asset, expected_version=0)
    store.create(make_location(
        location_id="new-location", placements=[{
            "asset_id": "round-trip", "position": (0.0, 0.0, 0.0),
            "dimensions": (0.4, 0.3, 0.2), "surface_detail": None,
        }],
    ))
    root.make_dir("state/jobs")
    new_job = Job(job_id="new-job", type="prop_mesh", target_id="mesh-run-1")
    append_job(root, new_job)

    reopened = ProjectStore(ProjectRoot(root.path))
    new_asset_reopened = reopened.load(Asset, "round-trip")
    new_location_reopened = reopened.load(Location, "new-location")
    new_job_reopened = Job.model_validate(read_job(root, "new-job"))
    assert new_asset_reopened.model_frame == model_frame
    assert new_location_reopened.placements[0].surface_detail is None
    assert new_job_reopened.target_id == "mesh-run-1"
    assert (new_asset_reopened.schema_version, new_location_reopened.schema_version,
            new_job_reopened.schema_version) == (2, 2, 2)
    assert "model_frame" not in asset_data
    assert "surface_detail" not in location_data["placements"][0]


def test_credits_report_mesh_and_reference_output_as_publication_blockers(tmp_path: Path) -> None:
    root, store = _store(tmp_path)
    _save_reference(root, store)
    _save_mesh_and_turntable(root, store)
    prop = _register(root, store)
    shot = Shot(shot_id="s1", episode_id="ep1", duration_sec=2.0, asset_ids=["ref-1"], camera_profile="dvr-2005")
    store.save(Episode(episode_id="ep1", project_id="p1", number=1, duration_target_sec=2.0),
               expected_version=0)
    store.create(shot)
    plan = {
        "schema_version": 1, "shot_id": "s1", "shot_version": 1,
        "scene": {
            "objects": [{
                "asset_id": prop.asset_id, "asset_checksum": prop.checksum,
                "asset_file_path": prop.file_path,
            }],
            "materials": [], "environment": None,
        },
    }
    scene_bytes = json.dumps({"plan": plan}, sort_keys=True).encode("utf-8")
    scene_path = "scenes/s1/scene.json"
    root.write_bytes(scene_path, scene_bytes)
    store.append_shot_output(ShotOutput(
        output_id="scene-1", episode_id="ep1", shot_id="s1", record_version=1,
        kind=ShotOutputKind.SCENE, relative_path=scene_path,
        content_sha256=hashlib.sha256(scene_bytes).hexdigest(),
    ), expected_version=0)

    from orchestrator.service.credits import collect_credits_for_shots

    credits = collect_credits_for_shots(store, [shot])
    ids = {entry["asset_id"] for entry in credits["entries"]}
    assert ids == {"prop-1", "ref-1"}
    assert len(credits["publication_blockers"]) == 2
    assert all("unverified" in blocker.lower() for blocker in credits["publication_blockers"])


def test_model_frame_reference_ancestry_is_not_traversed_by_credits(tmp_path: Path) -> None:
    """A1.8: a source reference is provenance only and is not included through ModelFrame."""
    root, store = _store(tmp_path)
    _save_reference(root, store)
    _save_mesh_and_turntable(root, store)
    prop = _register(root, store)
    shot = Shot(shot_id="s1", episode_id="ep1", duration_sec=2.0, camera_profile="dvr-2005")
    store.save(Episode(episode_id="ep1", project_id="p1", number=1, duration_target_sec=2.0),
               expected_version=0)
    store.create(shot)
    plan = {
        "schema_version": 1, "shot_id": "s1", "shot_version": 1,
        "scene": {"objects": [{
            "asset_id": prop.asset_id, "asset_checksum": prop.checksum,
            "asset_file_path": prop.file_path,
        }], "materials": [], "environment": None},
    }
    scene_bytes = json.dumps({"plan": plan}, sort_keys=True).encode("utf-8")
    scene_path = "scenes/s1/scene.json"
    root.write_bytes(scene_path, scene_bytes)
    store.append_shot_output(ShotOutput(
        output_id="scene-1", episode_id="ep1", shot_id="s1", record_version=1,
        kind=ShotOutputKind.SCENE, relative_path=scene_path,
        content_sha256=hashlib.sha256(scene_bytes).hexdigest(),
    ), expected_version=0)
    from orchestrator.service.credits import collect_credits_for_shots

    credits = collect_credits_for_shots(store, [shot])
    assert {entry["asset_id"] for entry in credits["entries"]} == {"prop-1"}
    assert prop.model_frame.source_reference_asset_id == "ref-1"
