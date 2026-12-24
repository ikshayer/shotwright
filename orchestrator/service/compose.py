"""Compose adapter requests from project-local domain records.

Location structure comes from the current hash-verified Blender build receipt. Props,
materials, environment, and shot direction are composed as separate bindings. Previously
built shot artifacts load from their persisted plans when ``require_built_scene`` is set.

These functions accept an already-generated run id and only read through ProjectStore.
They do not acquire the service command lock, mutate records, write files, or derive
adapter-stage seeds.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal

from orchestrator.adapters.blender.scene import (
    AssetBinding,
    LocationStructureBinding,
    ObjectSpec,
    RenderRequest,
    SceneSpec,
    SurfaceDetailBinding,
    placement_binding_key,
    validate_camera_placement,
    structure_is_current,
)
from orchestrator.adapters.postprofile.profile import (
    EncodeSpec,
    OverlaySpec,
    PostProfileSpec,
    ProfileValidationError,
)
from orchestrator.adapters.postprofile.overlay_fit import (
    OverlayFitError,
    has_in_recording_overlays,
    validate_in_recording_overlays,
)
from orchestrator.adapters.postprofile.runner import DegradeRequest
from orchestrator.domain.base import Invalidation, ShotStatus
from orchestrator.domain.entities import (
    Asset,
    AssetPlacement,
    CameraProfile,
    Episode,
    GenerationRun,
    Location,
    PostProfile,
    Project,
    Shot,
    ShotOutput,
    ShotOutputKind,
    PlacementMaterialBinding,
    Weathering,
)
from orchestrator.domain.invalidation import field_invalidation
from orchestrator.domain.state import TransitionContext, check_transition
from orchestrator.platform.errors import JobError, JobErrorKind
from orchestrator.platform.containment import ContainmentError
from orchestrator.store.json_store import ProjectStore, RecordNotFound


LOCATION_STRUCTURE_CHANGED_MESSAGE = "rebuild the scene: the Location structure changed"


def compose_render_request(
    store: ProjectStore,
    *,
    shot_id: str,
    episode_id: str,
    run_id: str,
    mode: Literal["master", "preview", "still"],
    require_built_scene: bool = False,
    render_options: Mapping[str, Any] | None = None,
) -> RenderRequest:
    """Build the typed Blender request from the current Shot and referenced profile."""
    shot, _mutation_token = store.load_with_version(Shot, shot_id, episode_id=episode_id)
    if shot.location_id is None:
        raise JobError(
            JobErrorKind.INVALID_MANIFEST,
            f"Shot {shot.shot_id!r} has no Location; create a script-built Location and "
            "run build_location before building the scene",
            shot_id=shot.shot_id,
        )
    location = _load_location_for_shot(store, shot)
    structure_run = load_current_location_build(store, location)
    structure_report = _location_build_report(store, structure_run)
    _validate_location_material_overrides(location, structure_report, structure_run)
    bounds = _overall_bounds(structure_report, location_id=location.location_id)
    camera_profile = camera_profile_for_render(store, shot)
    if shot.camera_motion == "handheld" and camera_profile.camera_mode == "cctv":
        raise JobError(
            JobErrorKind.INVALID_MANIFEST,
            f"Shot {shot.shot_id!r} requests camera_motion='handheld', but CameraProfile "
            f"{camera_profile.camera_id!r} is a fixed-mount cctv profile; choose "
            "camera_motion='locked' or a non_cctv CameraProfile.",
            shot_id=shot.shot_id,
        )
    location_scene = compose_scene_for_location(
        location,
        bounds=bounds,
        camera_target=camera_profile.camera_target,
    )
    if camera_profile.camera_position is None and location_scene.camera_location is None:
        raise JobError(
            JobErrorKind.INVALID_MANIFEST,
            f"Shot {shot.shot_id!r} uses CameraProfile {camera_profile.camera_id!r}, "
            "which has no camera_position; no default camera position is assumed. Set "
            "camera_position to [x, y, z] metres in the Location's coordinates with "
            "create_camera_profile or revise_camera_profile "
            "before build_scene.",
            shot_id=shot.shot_id,
        )
    scene_blend_path = None
    scene_blend_sha256 = None
    scene_receipt_path = None
    scene_receipt_sha256 = None
    if require_built_scene:
        loaded_scene = _load_scene_spec(store, shot)
        # Retain compatibility with callers and test doubles written before the
        # persisted scene artifact began carrying asset bindings.
        scene, anomaly_precomposed = loaded_scene[:2]
        saved_asset_bindings = loaded_scene[2] if len(loaded_scene) > 2 else {}
        structure_run = _scene_build_run(store, shot, structure_run)
        (
            scene_blend_path,
            scene_blend_sha256,
            scene_receipt_path,
            scene_receipt_sha256,
        ) = _load_scene_blend_binding(
            store, shot, expected_structure=LocationStructureBinding(
                blend_path=_structure_blend_path(structure_run),
                sha256=_structure_blend_sha256(structure_run),
                location_id=location.location_id,
                location_version=location.version,
                build_run_id=structure_run.run_id,
            ),
        )
        if not _matches_location_scene(scene, location_scene):
            raise JobError(
                JobErrorKind.INVALID_MANIFEST,
                f"built scene for Shot {shot.shot_id!r} no longer matches Location "
                f"{location.location_id!r} version {location.version}; rebuild the scene",
                shot_id=shot.shot_id,
            )
    else:
        scene = location_scene
        anomaly_precomposed = False
        saved_asset_bindings = {}
    asset_bindings = _asset_bindings_for_scene(
        store,
        scene,
        figure_asset_id=getattr(shot.anomaly, "figure_asset_id", None),
        location=location,
    )
    if require_built_scene:
        current_asset_bindings = {
            asset_id: _asset_binding_identity(binding)
            for asset_id, binding in asset_bindings.items()
        }
        if current_asset_bindings != saved_asset_bindings:
            raise JobError(
                JobErrorKind.INVALID_MANIFEST,
                f"built scene for Shot {shot.shot_id!r} has asset identities, facing, or surface maps "
                "that no longer match the project registry; rebuild the scene. "
                + _asset_binding_mismatch_detail(saved_asset_bindings, current_asset_bindings),
                shot_id=shot.shot_id,
            )
    structure_binding = LocationStructureBinding(
        blend_path=_structure_blend_path(structure_run),
        sha256=_structure_blend_sha256(structure_run),
        location_id=location.location_id,
        location_version=location.version,
        build_run_id=structure_run.run_id,
    )
    allowed_render_options = {
        "width", "height", "fps", "display_aspect_ratio", "engine", "samples",
        "frame", "adaptive_sampling", "adaptive_threshold", "max_bounces", "denoise",
        "denoiser", "eevee_raytracing", "eevee_denoise", "view_transform", "look",
        "exposure", "gamma",
    }
    supplied_render_options = dict(render_options or {})
    unknown_render_options = set(supplied_render_options) - allowed_render_options
    if unknown_render_options:
        raise ValueError(f"unsupported render option(s): {sorted(unknown_render_options)}")
    request = RenderRequest(
        shot_id=shot.shot_id,
        shot_version=shot.version,
        run_id=run_id,
        degrade_seed=shot.degrade_seed,
        motion_seed=shot.motion_seed,
        motion_model_semver=shot.motion_model_semver,
        camera_motion=shot.camera_motion,
        focus_distance_m=shot.focus_distance_m,
        duration_sec=shot.duration_sec,
        master_resolution=(
            camera_profile.storage_resolution
            if camera_profile.render_semantics_version >= 2 else None
        ),
        camera_profile=camera_profile,
        scene=scene,
        location_structure=structure_binding,
        location_material_overrides=location.material_overrides,
        asset_bindings=asset_bindings,
        scene_blend_path=scene_blend_path,
        scene_blend_sha256=scene_blend_sha256,
        scene_receipt_path=scene_receipt_path,
        scene_receipt_sha256=scene_receipt_sha256,
        event_sec=shot.event_sec,
        anomaly=shot.anomaly,
        anomaly_precomposed=anomaly_precomposed,
        mode=mode,
        **supplied_render_options,
    )
    # build_scene uses master timing to author animation, with no EXR output.
    validate_camera_placement(request, assembly_only=not require_built_scene)
    return request


def _matches_location_scene(scene: SceneSpec, location_scene: SceneSpec) -> bool:
    """A persisted shot may add figure geometry and animation to its Location scene."""
    scene_fields = {"objects", "lights", "materials", "camera_keyframes", "camera_location"}
    if scene.model_dump(exclude=scene_fields) != location_scene.model_dump(exclude=scene_fields):
        return False
    for collection, animated_fields in (
        ("objects", {"keyframes", "visibility_keyframes"}),
        ("lights", {"energy_keyframes"}),
        ("materials", set()),
    ):
        actual = {item.name: item.model_dump(exclude=animated_fields)
                  for item in getattr(scene, collection)}
        for expected in getattr(location_scene, collection):
            if actual.get(expected.name) != expected.model_dump(exclude=animated_fields):
                return False
    return True


def compose_scene_for_location(
    location: Location,
    *,
    bounds: tuple[tuple[float, float, float], tuple[float, float, float]],
    camera_target: tuple[float, float, float] | None = None,
) -> SceneSpec:
    """Compose placed props and camera target from profile override or built bounds."""
    objects: list[ObjectSpec] = []
    names: set[str] = set()
    for index, placement in enumerate(location.placements, start=1):
        name = f"LocationPlacement{index:03d}"
        suffix = 2
        while name in names:
            name = f"LocationPlacement{index:03d}_{suffix:02d}"
            suffix += 1
        names.add(name)
        objects.append(ObjectSpec(
            name=name,
            # ObjectSpec's closed primitive vocabulary is still required by the worker
            # envelope; the worker imports the asset instead whenever asset_id is set.
            kind="box",
            asset_id=placement.asset_id,
            location=placement.position,
            dimensions=placement.dimensions,
            rotation=(
                tuple(math.radians(value) for value in placement.rotation_degrees)
                if placement.rotation_degrees is not None
                else placement.rotation
            ),
            anchor=placement.anchor,
            fit_mode=placement.fit_mode,
        ))
    low, high = bounds
    center = tuple((low[index] + high[index]) / 2 for index in range(3))
    return SceneSpec(
        materials=(),
        objects=tuple(objects),
        lights=(),
        camera_location=None,
        camera_target=camera_target if camera_target is not None else center,
        environment=location.environment,
    )


def _load_location_for_shot(store: ProjectStore, shot: Shot) -> Location:
    assert shot.location_id is not None
    try:
        return store.load(Location, shot.location_id)
    except RecordNotFound as exc:
        raise JobError(
            JobErrorKind.INVALID_MANIFEST,
            f"Shot {shot.shot_id!r} references missing Location {shot.location_id!r}",
            cause=exc,
        ) from exc


def location_build_input_hashes(store: ProjectStore, location: Location) -> dict[str, str]:
    """Return the current, verified hash identity expected by a Location build receipt."""
    hashes = {"script": hashlib.sha256(location.build_script.encode("utf-8")).hexdigest()}
    for asset_id in location.structure_asset_ids:
        asset = store.load(Asset, asset_id)
        usage = {
            "model": "geometry", "geometry": "geometry", "mesh": "geometry",
            "texture": "texture", "hdri": "environment",
        }.get(asset.type)
        if usage is None:
            raise JobError(
                JobErrorKind.INVALID_MANIFEST,
                f"Location structure Asset {asset_id!r} has unsupported type {asset.type!r}",
            )
        verified = store.verify_asset(asset_id, usage=usage)
        if verified.checksum is None:
            raise JobError(
                JobErrorKind.INVALID_MANIFEST,
                f"Location structure Asset {asset_id!r} has no registered checksum",
            )
        hashes[f"asset:{asset_id}"] = verified.checksum
    return hashes


def location_build_matches_historical_location(run: GenerationRun, location: Location) -> bool:
    """Check a retained build against a Location snapshot without reading current assets."""
    if run.target_version == location.version:
        return True

    input_hashes = run.input_hashes
    if not isinstance(input_hashes, dict):
        return False
    expected_script_hash = hashlib.sha256(location.build_script.encode("utf-8")).hexdigest()
    recorded_asset_keys = {
        key for key in input_hashes if isinstance(key, str) and key.startswith("asset:")
    }
    expected_asset_keys = {f"asset:{asset_id}" for asset_id in location.structure_asset_ids}
    return (
        input_hashes.get("script") == expected_script_hash
        and recorded_asset_keys == expected_asset_keys
    )


def load_current_location_build(store: ProjectStore, location: Location) -> GenerationRun:
    """Resolve a verified build whose script and bound structure assets match the Location."""
    expected_inputs = location_build_input_hashes(store, location)
    completed = [
        run for run in store.list_generation_runs()
        if run.target_kind == "location"
        and run.target_id == location.location_id
        and run.status == "completed"
    ]
    candidates = [run for run in completed if run.input_hashes == expected_inputs]
    if not candidates:
        changed_inputs: list[str] = []
        if completed:
            latest_version = max(run.target_version for run in completed)
            latest_version_runs = [run for run in completed if run.target_version == latest_version]
            latest = max(
                latest_version_runs,
                key=lambda run: run.completion_order if run.completion_order is not None else -1,
            )
            previous_inputs = latest.input_hashes
            for name in sorted(set(previous_inputs) | set(expected_inputs)):
                if previous_inputs.get(name) == expected_inputs.get(name):
                    continue
                if name == "script":
                    changed_inputs.append("build_script")
                elif name.startswith("asset:"):
                    changed_inputs.append(f"bound structure asset {name.removeprefix('asset:')!r}")
                else:
                    changed_inputs.append(name)
        detail = (
            f"; changed build input(s): {', '.join(changed_inputs)}"
            if changed_inputs else ""
        )
        raise JobError(
            JobErrorKind.INVALID_MANIFEST,
            f"Location {location.location_id!r} version {location.version} has no successful "
            f"structure build for its current script and assets{detail}; run build_location first",
        )
    ordered = [run for run in candidates if run.completion_order is not None]
    if ordered:
        latest_order = max(run.completion_order for run in ordered)
        latest = [run for run in ordered if run.completion_order == latest_order]
        if len(latest) != 1:
            raise JobError(
                JobErrorKind.CORRUPT_ARTIFACT,
                f"Location {location.location_id!r} has multiple successful builds at completion order {latest_order}",
            )
        run = latest[0]
    elif len(candidates) == 1:
        # A single pre-ordering receipt is unambiguous. If only legacy receipts
        # remain, a new ordered build resolves their relative completion order.
        run = candidates[0]
    else:
        raise JobError(
            JobErrorKind.CORRUPT_ARTIFACT,
            f"Location {location.location_id!r} has multiple successful builds and no persisted completion order; run build_location again",
        )
    blend_path = _structure_blend_path(run)
    _verified_generation_output(store, run, blend_path)
    return run


def _structure_blend_path(run: GenerationRun) -> str:
    paths = [path for path in run.output_paths if path.replace("\\", "/").rsplit("/", 1)[-1] == "structure.blend"]
    if len(paths) != 1:
        raise JobError(
            JobErrorKind.CORRUPT_ARTIFACT,
            f"Location build GenerationRun {run.run_id!r} must receipt exactly one structure.blend",
        )
    return paths[0]


def _structure_blend_sha256(run: GenerationRun) -> str:
    path = _structure_blend_path(run)
    digest = run.output_hashes.get(path)
    if digest is None:
        raise JobError(
            JobErrorKind.CORRUPT_ARTIFACT,
            f"Location build GenerationRun {run.run_id!r} has no structure.blend output hash",
        )
    return digest


def _verified_generation_output(store: ProjectStore, run: GenerationRun, path: str) -> bytes:
    expected = run.output_hashes.get(path)
    if path not in run.output_paths or expected is None:
        raise JobError(
            JobErrorKind.CORRUPT_ARTIFACT,
            f"Location build GenerationRun {run.run_id!r} has no hash receipt for {path!r}",
        )
    try:
        data = store._root.read_bytes(path)
    except (OSError, ValueError) as exc:
        raise JobError(
            JobErrorKind.CORRUPT_ARTIFACT,
            f"Location build output {path!r} cannot be read through ProjectRoot",
            cause=exc,
        ) from exc
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected:
        raise JobError(
            JobErrorKind.CORRUPT_ARTIFACT,
            f"Location build output {path!r} does not match its SHA-256 receipt",
        )
    return data


def _location_build_report(store: ProjectStore, run: GenerationRun) -> dict[str, Any]:
    settings = run.settings
    path = settings.get("report_path")
    legacy_build_path = settings.get("original_report_path")
    if "original_report_path" in settings:
        if isinstance(legacy_build_path, str):
            # Earlier cleanup receipts repointed report_path at their diagnostics report.
            # original_report_path is the explicit role marker for those receipts.
            path = legacy_build_path
        else:
            path = None
    elif "report_path" not in settings:
        path = f"generations/{run.run_id}/report.json"
    if not isinstance(path, str) or path not in run.output_paths:
        raise JobError(
            JobErrorKind.CORRUPT_ARTIFACT,
            f"Location build GenerationRun {run.run_id!r} does not receipt its declared build report",
        )
    try:
        report = json.loads(_verified_generation_output(store, run, path).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise JobError(
            JobErrorKind.CORRUPT_ARTIFACT,
            f"Location build report {path!r} is not valid UTF-8 JSON",
            cause=exc,
        ) from exc
    if not isinstance(report, dict) or report.get("success") is not True:
        raise JobError(
            JobErrorKind.CORRUPT_ARTIFACT,
            f"Location build GenerationRun {run.run_id!r} is completed but its report is not successful",
        )
    return report


def _validate_location_material_overrides(
    location: Location,
    report: dict[str, Any],
    run: GenerationRun,
) -> None:
    materials = report.get("materials")
    if not isinstance(materials, list) or any(
        not isinstance(material, dict) or not isinstance(material.get("name"), str)
        for material in materials
    ):
        raise JobError(
            JobErrorKind.CORRUPT_ARTIFACT,
            f"Location {location.location_id!r} build report for version "
            f"{location.version} has a malformed materials list",
        )
    available = {material["name"] for material in materials}
    unknown = sorted(set(location.material_overrides) - available)
    if unknown:
        raise JobError(
            JobErrorKind.INVALID_MANIFEST,
            f"Location {location.location_id!r} version {location.version} build "
            f"{run.run_id!r} has no structure material named {unknown[0]!r}; "
            "update material_overrides or rebuild the Location structure",
        )


def _overall_bounds(
    report: dict[str, Any], *, location_id: str,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    bounds = report.get("overall_bounds")
    if not isinstance(bounds, dict):
        raise JobError(JobErrorKind.CORRUPT_ARTIFACT, f"Location {location_id!r} build report has no overall_bounds")
    low, high = bounds.get("min"), bounds.get("max")
    if not isinstance(low, list) or not isinstance(high, list) or len(low) != 3 or len(high) != 3:
        raise JobError(JobErrorKind.CORRUPT_ARTIFACT, f"Location {location_id!r} build report has malformed overall_bounds")
    try:
        low_vec = tuple(float(value) for value in low)
        high_vec = tuple(float(value) for value in high)
    except (TypeError, ValueError) as exc:
        raise JobError(JobErrorKind.CORRUPT_ARTIFACT, f"Location {location_id!r} build report bounds are not numeric", cause=exc) from exc
    if any(not math.isfinite(value) for value in (*low_vec, *high_vec)) or any(
        low_vec[index] > high_vec[index] for index in range(3)
    ):
        raise JobError(JobErrorKind.CORRUPT_ARTIFACT, f"Location {location_id!r} build report bounds are invalid")
    return low_vec, high_vec  # type: ignore[return-value]


def camera_profile_for_render(store: ProjectStore, shot: Shot) -> CameraProfile:
    """Resolve the latest post-only profile values and accepted framing values."""
    return resolve_camera_profile_for_shot(store, shot)


def resolve_camera_profile_for_shot(
    store: ProjectStore,
    shot: Shot,
    *,
    profile_override: CameraProfile | None = None,
) -> CameraProfile:
    """Resolve the selected profile, retaining pinned rebuild-triggering values."""
    selected_id = shot.camera_profile
    if profile_override is not None:
        if profile_override.camera_id != selected_id:
            raise ValueError(
                f"CameraProfile override {profile_override.camera_id!r} does not match "
                f"Shot {shot.shot_id!r} selected profile {selected_id!r}"
            )
        current = profile_override
    else:
        try:
            current = store.load(CameraProfile, selected_id)
        except RecordNotFound as exc:
            raise RecordNotFound(
                f"Shot {shot.shot_id!r} references missing CameraProfile {selected_id!r}"
            ) from exc
    if shot.camera_profile_version is None:
        return current
    try:
        frozen = store.load(CameraProfile, selected_id, version=shot.camera_profile_version)
    except RecordNotFound as exc:
        raise JobError(
            JobErrorKind.INVALID_MANIFEST,
            f"Shot {shot.shot_id!r} pins missing CameraProfile "
            f"{selected_id!r} version {shot.camera_profile_version}",
            shot_id=shot.shot_id,
            cause=exc,
        ) from exc
    rebuild_fields = {
        name for name in CameraProfile.model_fields
        if field_invalidation(frozen, name) is Invalidation.REBUILD
    }
    values = {name: getattr(frozen, name) for name in rebuild_fields}
    resolved = current.model_copy(update=values)
    return CameraProfile.model_validate(resolved.model_dump(mode="python"))


def derive_postprofile_spec_for_shot(
    store: ProjectStore,
    shot: Shot,
    *,
    profile_override: CameraProfile | None = None,
) -> tuple[CameraProfile, PostProfileSpec, PostProfileSpec]:
    """Return the resolved camera, base profile, and derived post spec without FFmpeg."""
    from orchestrator.service.runner import postprofile_spec_from_camera

    camera = resolve_camera_profile_for_shot(
        store, shot, profile_override=profile_override,
    )
    profile = compose_post_profile_spec(store, camera, shot=shot)
    return camera, profile, postprofile_spec_from_camera(camera, profile)


def postprofile_spec_sha256(spec: PostProfileSpec) -> str:
    """Hash the same canonical derived-spec JSON stored by the DEGRADE adapter."""
    canonical = json.dumps(
        spec.model_dump(mode="json"), ensure_ascii=False, allow_nan=False,
        sort_keys=True, separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def degraded_matches_latest_master(
    store: ProjectStore, shot: Shot, degraded: ShotOutput,
) -> tuple[bool, ShotOutput | None]:
    """Check whether `degraded` came from the latest MASTER of `shot.version`."""
    outputs = store.list_shot_outputs(
        shot.shot_id, episode_id=shot.episode_id, record_version=shot.version,
    )
    masters = [row for row in outputs if row.kind is ShotOutputKind.MASTER]
    if not masters:
        return (degraded.source_master_output_id is None, None)
    latest_master = masters[-1]
    if degraded.source_master_output_id is not None:
        return (degraded.source_master_output_id == latest_master.output_id, latest_master)
    # Ledger order cannot prove which MASTER an unbound legacy DEGRADED output came from.
    return (False, latest_master)


def revoke_episode_cut_gate(store: ProjectStore, episode_id: str) -> bool:
    """Clear any Episode cut-approval gate; return True when a gate was cleared."""
    episode, token = store.load_with_version(Episode, episode_id)
    if (
        episode.approved_cut_version is None
        and episode.approved_cut_output_id is None
        and episode.approval_review_id is None
    ):
        return False
    store.save(
        episode.model_copy(update={
            "approved_cut_version": None,
            "approved_cut_output_id": None,
            "approval_review_id": None,
        }),
        expected_version=token,
    )
    return True


def invalidate_current_shot_for_new_master(
    store: ProjectStore,
    *,
    episode_id: str,
    shot_id: str,
    record_version: int,
) -> Shot | None:
    """Move a current REVIEW/APPROVED Shot to POST_STALE and clear any stale cut gate."""
    shot, token = store.load_with_version(Shot, shot_id, episode_id=episode_id)
    if shot.version != record_version:
        return None
    if shot.status not in {ShotStatus.REVIEW, ShotStatus.APPROVED, ShotStatus.POST_STALE}:
        return None
    if shot.status is ShotStatus.POST_STALE:
        revoked = revoke_episode_cut_gate(store, episode_id)
        return shot if revoked else None
    check_transition(shot.status, ShotStatus.POST_STALE, TransitionContext())
    updated = shot.model_copy(update={
        "status": ShotStatus.POST_STALE,
        "approval_review_id": None,
    })
    store.validate_entity_payload(updated)
    # Revoke the cut gate before updating the Shot so a mid-operation failure never
    # leaves an approved cut pointing at a POST_STALE Shot, and retries remain safe.
    revoke_episode_cut_gate(store, episode_id)
    store.update(updated, expected_version=token)
    return store.load(Shot, shot_id, episode_id=episode_id)


def current_degraded_output(store: ProjectStore, shot: Shot) -> ShotOutput:
    """Return the latest output only when the Shot and its post spec are current."""
    from orchestrator.domain.base import ShotStatus

    if shot.status not in {ShotStatus.REVIEW, ShotStatus.APPROVED}:
        raise JobError(
            JobErrorKind.INVALID_MANIFEST,
            f"Shot {shot.shot_id!r} is {shot.status.value}; its degraded output is not "
            "eligible for cut approval or export",
            shot_id=shot.shot_id,
        )
    outputs = store.list_shot_outputs(
        shot.shot_id, episode_id=shot.episode_id,
        record_version=shot.version, kind=ShotOutputKind.DEGRADED,
    )
    if not outputs:
        raise JobError(
            JobErrorKind.INVALID_MANIFEST,
            f"Shot {shot.shot_id!r}@{shot.version} has no DEGRADED output for cut approval or export",
            shot_id=shot.shot_id,
        )
    latest = outputs[-1]
    matches_master, latest_master = degraded_matches_latest_master(store, shot, latest)
    if not matches_master:
        master_detail = (
            f"latest MASTER output {latest_master.output_id!r}"
            if latest_master is not None else "any current MASTER output"
        )
        raise JobError(
            JobErrorKind.INVALID_MANIFEST,
            f"Shot {shot.shot_id!r}@{shot.version} latest DEGRADED output {latest.output_id!r} "
            f"is not derived from {master_detail}; run degrade_media again before cut approval or export",
            shot_id=shot.shot_id,
        )
    _camera, _profile, current_spec = derive_postprofile_spec_for_shot(store, shot)
    current_hash = postprofile_spec_sha256(current_spec)
    if latest.postprofile_spec_sha256 != current_hash:
        raise JobError(
            JobErrorKind.INVALID_MANIFEST,
            f"Shot {shot.shot_id!r}@{shot.version} latest DEGRADED output uses postprofile "
            f"spec {latest.postprofile_spec_sha256!r}; current spec is {current_hash}; "
            "run degrade_media again before cut approval or export",
            shot_id=shot.shot_id,
        )
    return latest


def _load_scene_spec(
    store: ProjectStore, shot: Shot
) -> tuple[SceneSpec, bool, dict[str, tuple[object, ...]]]:
    output = selected_scene_output(store, shot)
    if output is None:
        raise JobError(
            JobErrorKind.INVALID_MANIFEST,
            f"Shot {shot.shot_id!r} version {shot.version} has no scene output; run build_scene first",
        )
    try:
        artifact = json.loads(store._root.read_text(output.relative_path, encoding="utf-8"))
        if not isinstance(artifact, dict):
            raise TypeError("scene artifact root must be an object")
        plan = artifact.get("plan")
        if (not isinstance(plan, dict) or plan.get("shot_id") != shot.shot_id
                or plan.get("shot_version") != shot.version):
            raise ValueError("scene plan identity does not match the bound Shot content version")
        # plan["scene"] IS the SceneSpec (build_scene_plan dumps it there). The artifact
        # deliberately carries no sibling "scene_spec" key: two copies of the same spec in
        # one file is two sources of truth, and nothing would keep them agreeing.
        #
        # Strip the camera animation before validating. The plan is a worker payload, so
        # its scene block legitimately carries the handheld keyframes `build_scene_plan`
        # derived from the camera profile -- but those are DERIVED, not part of the
        # scene's identity, and feeding them back in as input is rejected outright by the
        # gate that stops a caller supplying camera motion. Measured 2026-11-06: every
        # handheld shot failed its render with "caller-supplied camera keyframes are
        # unsupported", because build_scene persisted motion that render then read back.
        # Dropping it here also means a changed `motion_seed` actually takes effect on a
        # re-render instead of being pinned by the stored scene.
        scene_payload = plan.get("scene")
        saved_asset_bindings: dict[str, tuple[object, ...]] = {}
        if isinstance(scene_payload, dict):
            object_payloads = scene_payload.get("objects", [])
            if not isinstance(object_payloads, list):
                raise TypeError("scene plan objects must be a list")
            def remember_binding(
                asset_id, checksum, file_path, front_yaw_deg=None, surface_detail=None,
                weathering=None, binding_key=None,
            ):
                if not isinstance(asset_id, str) or not isinstance(checksum, str) or not isinstance(file_path, str):
                    raise TypeError("scene plan asset reference is missing its checksum or file path")
                identity = _asset_binding_identity_values(
                    checksum, file_path, front_yaw_deg, surface_detail, weathering,
                )
                binding_key = binding_key or asset_id
                if binding_key in saved_asset_bindings and saved_asset_bindings[binding_key] != identity:
                    raise ValueError(f"scene plan has inconsistent bindings for Asset {asset_id!r}")
                saved_asset_bindings[binding_key] = identity

            for item in object_payloads:
                if isinstance(item, dict) and item.get("asset_id") is not None:
                    remember_binding(
                        item["asset_id"], item.get("asset_checksum"),
                        item.get("asset_file_path"), item.get("front_yaw_deg"),
                        item.get("surface_detail"), item.get("weathering"),
                        placement_binding_key(item["asset_id"], item.get("name", ""))
                        if item.get("surface_detail") is not None or item.get("weathering") is not None
                        else item["asset_id"],
                    )
            material_payloads = scene_payload.get("materials", [])
            if not isinstance(material_payloads, list):
                raise TypeError("scene plan materials must be a list")
            for material in material_payloads:
                if not isinstance(material, dict):
                    raise TypeError("scene plan material must be an object")
                textures = material.get("textures")
                if textures is None:
                    continue
                if not isinstance(textures, dict):
                    raise TypeError("scene plan material textures must be an object")
                maps = textures.get("maps")
                bindings = textures.get("bindings")
                if not isinstance(maps, dict) or not isinstance(bindings, dict) or set(maps) != set(bindings):
                    raise ValueError(f"material {material.get('name')!r} has missing or conflicting map bindings")
                for role, asset_id in maps.items():
                    binding = bindings.get(role)
                    if not isinstance(binding, dict) or binding.get("asset_id") != asset_id:
                        raise ValueError(f"material {material.get('name')!r} map {role!r} binding disagrees with maps")
                    remember_binding(asset_id, binding.get("asset_checksum"), binding.get("asset_file_path"))
                textures.pop("bindings")
                textures.pop("asset_path", None)
            override_payloads = plan.get("location_material_overrides", {})
            if not isinstance(override_payloads, dict):
                raise TypeError("scene plan location_material_overrides must be an object")
            for material_name, override in override_payloads.items():
                if not isinstance(override, dict):
                    raise TypeError(f"Location material override {material_name!r} must be an object")
                maps = override.get("maps")
                bindings = override.get("bindings")
                if not isinstance(maps, dict) or not isinstance(bindings, dict) or set(maps) != set(bindings):
                    raise ValueError(f"Location material override {material_name!r} has missing or conflicting map bindings")
                for role, asset_id in maps.items():
                    binding = bindings.get(role)
                    if not isinstance(binding, dict) or binding.get("asset_id") != asset_id:
                        raise ValueError(f"Location material override {material_name!r} map {role!r} binding disagrees with maps")
                    remember_binding(asset_id, binding.get("asset_checksum"), binding.get("asset_file_path"))
                override.pop("bindings")
                override.pop("asset_path", None)
            environment_payload = scene_payload.get("environment")
            if environment_payload is not None:
                if not isinstance(environment_payload, dict):
                    raise TypeError("scene plan environment must be an object")
                binding = environment_payload.pop("binding", None)
                if not isinstance(binding, dict) or binding.get("asset_id") != environment_payload.get("asset_id"):
                    raise ValueError("scene plan environment has a missing or conflicting asset binding")
                required_binding_keys = {"asset_id", "asset_checksum", "asset_file_path"}
                if frozenset(binding) not in {
                    frozenset(required_binding_keys),
                    frozenset(required_binding_keys | {"asset_path"}),
                }:
                    raise ValueError("scene plan environment binding has unexpected derived fields")
                if "asset_path" in binding and (
                    not isinstance(binding["asset_path"], str) or not binding["asset_path"].strip()
                ):
                    raise ValueError("scene plan environment binding has an invalid derived asset path")
                if "asset_path" in environment_payload:
                    raise ValueError("persisted scene environment may not contain an authorized runtime path")
                remember_binding(binding.get("asset_id"), binding.get("asset_checksum"), binding.get("asset_file_path"))
            scene_payload = {
                key: value for key, value in scene_payload.items()
                if key not in {"camera_keyframes", "figure_framing_checks"}
            }
            scene_payload["objects"] = [
                {
                    key: value for key, value in item.items()
                    if key not in {
                        "asset_checksum", "asset_file_path", "asset_path",
                        "front_yaw_deg", "surface_detail", "weathering",
                    }
                }
                if isinstance(item, dict) else item
                for item in object_payloads
            ]
        scene = SceneSpec.model_validate(scene_payload)
        stored_anomaly = plan.get("anomaly")
        if shot.anomaly is None:
            if stored_anomaly is not None:
                raise ValueError("scene plan carries an anomaly absent from the current Shot")
            return scene, False, saved_asset_bindings
        expected_anomaly = shot.anomaly.model_dump(mode="json")
        if stored_anomaly != expected_anomaly or plan.get("event_sec") != shot.event_sec:
            raise ValueError("scene plan anomaly or event_sec does not match the current Shot")
        return scene, True, saved_asset_bindings
    except (OSError, TypeError, ValueError) as exc:
        raise JobError(
            JobErrorKind.INVALID_MANIFEST,
            f"scene output {output.relative_path!r} is not a valid persisted plan: {exc}",
            shot_id=shot.shot_id,
            cause=exc,
        ) from exc


def selected_scene_output(store: ProjectStore, shot: Shot) -> ShotOutput | None:
    """Return the latest append-ordered SCENE receipt for the current Shot version."""
    outputs = store.list_shot_outputs(
        shot.shot_id,
        episode_id=shot.episode_id,
        record_version=shot.version,
        kind=ShotOutputKind.SCENE,
    )
    return outputs[-1] if outputs else None


def _scene_build_run(store: ProjectStore, shot: Shot, current: GenerationRun) -> GenerationRun:
    """The build whose files a render of this Shot's scene pins.

    A current scene keeps the run it was built from, even after an identical rebuild. Any
    other scene gets ``current``, which the binding check then rejects.
    """
    output = selected_scene_output(store, shot)
    if output is None:
        return current
    try:
        artifact = json.loads(store._root.read_text(output.relative_path, encoding="utf-8"))
        bound = artifact.get("location_structure") or artifact["plan"]["location_structure"]
        current_location = store.load(Location, current.target_id)
        if not structure_is_current(
            bound, location_id=current_location.location_id,
            location_version=current_location.version,
            sha256=_structure_blend_sha256(current),
        ):
            return current
        built = store.load(GenerationRun, bound["build_run_id"])
    except (OSError, AttributeError, KeyError, TypeError, ValueError, RecordNotFound):
        return current  # the binding check reports what is wrong with the receipt
    if (
        built.target_kind != "location" or built.target_id != current.target_id
        or built.status != "completed" or built.input_hashes != current.input_hashes
        or _structure_blend_sha256(built) != _structure_blend_sha256(current)
    ):
        return current
    _verified_generation_output(store, built, _structure_blend_path(built))
    return built


def _load_scene_blend_binding(
    store: ProjectStore,
    shot: Shot,
    *,
    expected_structure: LocationStructureBinding,
) -> tuple[str, str, str, str]:
    output = selected_scene_output(store, shot)
    if output is None:
        raise JobError(
            JobErrorKind.INVALID_MANIFEST,
            f"Shot {shot.shot_id!r} version {shot.version} has no built scene; run build_scene first",
        )
    try:
        receipt_bytes = store._root.read_bytes(output.relative_path)
        receipt_sha256 = hashlib.sha256(receipt_bytes).hexdigest()
        if output.content_sha256 != receipt_sha256:
            raise JobError(
                JobErrorKind.CORRUPT_ARTIFACT,
                f"scene receipt file {output.relative_path!r} does not match its recorded SHA-256",
                shot_id=shot.shot_id,
            )
        artifact = json.loads(receipt_bytes.decode("utf-8"))
        if not isinstance(artifact, dict):
            raise TypeError("scene artifact root must be an object")
        plan = artifact.get("plan")
        structure = artifact.get("location_structure")
        if structure is None and isinstance(plan, dict):
            structure = plan.get("location_structure")
        if not isinstance(structure, dict):
            raise ValueError("scene receipt has no Location structure binding")
        identity = {
            "location_id": structure.get("location_id"),
            "location_version": structure.get("location_version"),
            "build_run_id": structure.get("build_run_id"),
            "sha256": structure.get("sha256"),
        }
        expected = {
            "location_id": expected_structure.location_id,
            "location_version": expected_structure.location_version,
            "build_run_id": expected_structure.build_run_id,
            "sha256": expected_structure.sha256,
        }
        if identity != expected:
            raise JobError(
                JobErrorKind.INVALID_MANIFEST,
                LOCATION_STRUCTURE_CHANGED_MESSAGE,
                shot_id=shot.shot_id,
            )
        blend_path = artifact.get("blend_path")
        blend_sha256 = artifact.get("blend_sha256")
        if not isinstance(blend_path, str) or not isinstance(blend_sha256, str):
            raise TypeError("scene receipt is missing its shot .blend path or SHA-256")
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise JobError(
            JobErrorKind.INVALID_MANIFEST,
            LOCATION_STRUCTURE_CHANGED_MESSAGE,
            shot_id=shot.shot_id,
            cause=exc,
        ) from exc
    try:
        blend_bytes = store._root.read_bytes(blend_path)
    except (OSError, ValueError) as exc:
        raise JobError(
            JobErrorKind.CORRUPT_ARTIFACT,
            f"shot scene .blend {blend_path!r} cannot be read through ProjectRoot",
            shot_id=shot.shot_id,
            cause=exc,
        ) from exc
    if hashlib.sha256(blend_bytes).hexdigest() != blend_sha256:
        raise JobError(
            JobErrorKind.CORRUPT_ARTIFACT,
            f"shot scene .blend {blend_path!r} does not match its SHA-256 receipt",
            shot_id=shot.shot_id,
        )
    return blend_path, blend_sha256, output.relative_path, receipt_sha256


def _asset_bindings_for_scene(
    store: ProjectStore,
    scene: SceneSpec,
    *,
    figure_asset_id: str | None = None,
    location: Location | None = None,
) -> dict[str, AssetBinding]:
    """Resolve referenced IDs to verified, immutable project asset identities."""
    bindings: dict[str, AssetBinding] = {}
    asset_ids = {item.asset_id for item in scene.objects if item.asset_id is not None}
    map_ids = {
        asset_id
        for material in scene.materials
        if material.textures is not None
        for asset_id in material.textures.maps.values()
    }
    if location is not None:
        map_ids.update(
            asset_id
            for textures in location.material_overrides.values()
            for asset_id in textures.maps.values()
        )
    geometry_ids = {item.asset_id for item in scene.objects if item.asset_id is not None}
    if figure_asset_id is not None:
        geometry_ids.add(figure_asset_id)
    if geometry_ids & map_ids:
        raise JobError(
            JobErrorKind.INVALID_MANIFEST,
            "PBR map assets cannot also be used as geometry assets: "
            + ", ".join(sorted(geometry_ids & map_ids)),
        )
    if figure_asset_id is not None:
        asset_ids.add(figure_asset_id)
    asset_ids.update(map_ids)
    environment_id = scene.environment.asset_id if scene.environment is not None else None
    if environment_id is not None:
        if environment_id in asset_ids:
            raise JobError(JobErrorKind.INVALID_MANIFEST, "environment asset id overlaps geometry or material maps")
        asset_ids.add(environment_id)
    placements_by_object: dict[str, Any] = {}
    if location is not None:
        placement_objects = [
            item for item in scene.objects
            if item.asset_id is not None and item.name.startswith("LocationPlacement")
        ]
        if len(placement_objects) != len(location.placements):
            raise JobError(
                JobErrorKind.INVALID_MANIFEST,
                f"scene object placements do not match Location {location.location_id!r}",
            )
        for item, placement in zip(placement_objects, location.placements):
            if item.asset_id != placement.asset_id:
                raise JobError(
                    JobErrorKind.INVALID_MANIFEST,
                    f"scene placement {item.name!r} does not match Location asset "
                    f"{placement.asset_id!r}",
                )
            placements_by_object[item.name] = placement

    for asset_id in sorted(asset_ids):
        assert asset_id is not None
        try:
            usage = "environment" if asset_id == environment_id else "texture" if asset_id in map_ids else "geometry"
            asset: Asset = store.verify_asset(asset_id, usage=usage)
        except RecordNotFound as exc:
            raise JobError(
                JobErrorKind.INVALID_MANIFEST,
                f"scene references missing Asset {asset_id!r}",
                cause=exc,
            ) from exc
        if asset.file_path is None or asset.checksum is None:
            raise JobError(
                JobErrorKind.INVALID_MANIFEST,
                f"Asset {asset_id!r} has no registered file path or checksum",
            )
        if asset_id == environment_id and (asset.type != "hdri" or not asset.file_path.lower().endswith((".hdr", ".exr"))):
            raise JobError(JobErrorKind.INVALID_MANIFEST, f"environment Asset {asset_id!r} must be an HDRI .hdr or .exr")
        if asset_id in map_ids:
            extension = asset.file_path.rsplit(".", 1)[-1].lower() if "." in asset.file_path else ""
            if asset.type != "texture" or extension not in {"png", "jpg", "jpeg", "webp"}:
                raise JobError(
                    JobErrorKind.INVALID_MANIFEST,
                    f"PBR map Asset {asset_id!r} must have type='texture' and a .png/.jpg/.jpeg/.webp file",
                )
        front_yaw_deg = (
            asset.model_frame.front_yaw_deg if asset.model_frame is not None else None
        ) if asset_id in geometry_ids else None
        base_binding = AssetBinding(
            asset_id=asset.asset_id,
            file_path=asset.file_path,
            checksum=asset.checksum,
            front_yaw_deg=front_yaw_deg,
        )
        asset_placements = [
            (object_name, placement)
            for object_name, placement in placements_by_object.items()
            if placement.asset_id == asset_id
        ]
        needs_base = (
            asset_id == figure_asset_id
            or not asset_placements
            or any(
                placement.surface_detail is None and _placement_material_binding(placement) is None
                for _, placement in asset_placements
            )
        )
        if needs_base:
            bindings[asset_id] = base_binding
        for object_name, placement in asset_placements:
            material_binding = _placement_material_binding(placement)
            if placement.surface_detail is None and material_binding is None:
                continue
            surface_detail = None
            if placement.surface_detail is not None:
                from orchestrator.service.props import load_verified_material_manifest

                manifest = load_verified_material_manifest(
                    store, placement.surface_detail.material_asset_id,
                )
                normal = manifest.maps["normal"]
                roughness = manifest.maps["roughness"]
                surface_detail = SurfaceDetailBinding(
                    normal_path=normal.path,
                    normal_sha256=normal.sha256,
                    roughness_path=roughness.path,
                    roughness_sha256=roughness.sha256,
                    strength=placement.surface_detail.normal_strength,
                    material_asset_id=placement.surface_detail.material_asset_id,
                )
            bindings[placement_binding_key(asset_id, object_name)] = base_binding.model_copy(
                update={"surface_detail": surface_detail, "weathering": material_binding}
            )
    return bindings


def _placement_material_binding(placement: AssetPlacement) -> Weathering | None:
    """The worker's per-placement material settings: weathering plus shading overrides.

    Overrides travel inside the weathering binding so they share its plan payload,
    fingerprint and invalidation.
    """
    if placement.shading_overrides is None:
        return placement.weathering
    base = placement.weathering or Weathering()
    return PlacementMaterialBinding(
        **base.model_dump(), shading_overrides=placement.shading_overrides,
    )


def _asset_binding_identity(binding: AssetBinding) -> tuple[object, ...]:
    surface_detail = (
        binding.surface_detail.model_dump(mode="json")
        if binding.surface_detail is not None else None
    )
    weathering = (
        binding.weathering.model_dump(mode="json")
        if binding.weathering is not None else None
    )
    return _asset_binding_identity_values(
        binding.checksum, binding.file_path, binding.front_yaw_deg, surface_detail, weathering,
    )


_IDENTITY_FIELDS = ("checksum", "file_path", "front_yaw_deg", "surface_detail", "weathering")
_MISMATCH_LIMIT = 3


def _asset_binding_mismatch_detail(
    saved: Mapping[str, tuple[object, ...]], current: Mapping[str, tuple[object, ...]],
) -> str:
    """Name each differing binding's key, field, and saved/current values (briefly)."""
    def clip(value: object) -> str:
        text = str(value)
        return text if len(text) <= 160 else text[:157] + "..."

    found: list[str] = []
    for key in sorted(set(saved) | set(current)):
        before, after = saved.get(key), current.get(key)
        if before == after:
            continue
        if before is None or after is None:
            found.append(f"{key}: present only in the {'registry' if before is None else 'built scene'}")
            continue
        for index, name in enumerate(_IDENTITY_FIELDS):
            old = before[index] if index < len(before) else None
            new = after[index] if index < len(after) else None
            if old != new:
                found.append(f"{key}: {name} saved={clip(old)} current={clip(new)}")
    shown = "; ".join(found[:_MISMATCH_LIMIT])
    extra = len(found) - _MISMATCH_LIMIT
    return f"Mismatch: {shown}" + (f"; +{extra} more" if extra > 0 else "")


def _asset_binding_identity_values(
    checksum: str, file_path: str, front_yaw_deg: object = None,
    surface_detail: object = None, weathering: object = None,
) -> tuple[object, ...]:
    # Keep the historical two-item identity for scenes without generated props so old
    # scene receipts compare byte-for-byte. New facing/map data joins the fingerprint.
    if front_yaw_deg is None and surface_detail is None and weathering is None:
        return checksum, file_path
    detail_json = (
        json.dumps(surface_detail, sort_keys=True, separators=(",", ":"), allow_nan=False)
        if surface_detail is not None else None
    )
    identity = (checksum, file_path, front_yaw_deg, detail_json)
    if weathering is None:
        return identity
    weathering_json = json.dumps(
        weathering, sort_keys=True, separators=(",", ":"), allow_nan=False,
    )
    return (*identity, weathering_json)


def validate_authored_postprofile(identity: PostProfile) -> None:
    """Keep the internal NTSC stage marker out of project-authored profiles."""
    if any(stage.filter == "camera_analog_artifacts" for stage in identity.stages):
        raise ValueError(
            f"PostProfile {identity.name!r} contains the internal camera_analog_artifacts "
            "stage. Enable NTSC through CameraProfile.analog_artifacts."
        )


def camera_postprofile_fields(camera: CameraProfile) -> dict[str, Any]:
    """Derive PostProfileSpec format, cadence, and schedule fields from a CameraProfile.

    Render-driving resolution/aspect/fps values also define downstream PostProfile
    output format and cadence, so they are always carried through. Other mapped fields
    remain gated by their post-only domain tags.
    """
    values: dict[str, Any] = {}
    tagged = {
        name for name in CameraProfile.model_fields
        if field_invalidation(CameraProfile, name) is Invalidation.POST_ONLY
    }
    output_rate = Fraction(str(camera.fps))
    if output_rate <= 0 or output_rate.denominator != 1:
        raise ProfileValidationError(
            f"CameraProfile.fps {camera.fps} is not an integer output rate supported by PostProfile"
        )
    values["output_fps"] = output_rate.numerator
    values["storage_resolution"] = camera.storage_resolution
    try:
        display = Fraction(camera.display_aspect_ratio.replace(":", "/"))
    except (ValueError, ZeroDivisionError) as exc:
        raise ProfileValidationError(
            f"invalid display aspect ratio: {camera.display_aspect_ratio!r}"
        ) from exc
    if display <= 0:
        raise ProfileValidationError(
            f"invalid display aspect ratio: {camera.display_aspect_ratio!r}"
        )
    width, height = camera.storage_resolution
    sample_aspect = display / Fraction(width, height)
    values["sample_aspect_ratio"] = (
        f"{sample_aspect.numerator}/{sample_aspect.denominator}"
    )
    if "frame_drop_schedule" in tagged:
        unsupported_events = sorted({
            event.type for event in camera.frame_drop_schedule
            if event.type not in {"drop", "freeze"}
        })
        if unsupported_events:
            raise ProfileValidationError(
                f"CameraProfile {camera.camera_id!r} uses unsupported artifact schedule type(s): "
                + ", ".join(unsupported_events)
            )
        values["artifact_schedule"] = tuple(camera.frame_drop_schedule)
    return values


def compose_post_profile_spec(
    store: ProjectStore, camera: CameraProfile, *, shot: Shot | None = None,
) -> PostProfileSpec:
    """Build the adapter value from a Shot override or ``Project.output_profile`` and a CameraProfile."""
    project = store.load(Project)
    profile_name = (
        shot.post_profile
        if shot is not None and shot.post_profile is not None
        else project.output_profile
    )
    if profile_name is None:
        raise RecordNotFound(
            "No output profile is configured for this project or Shot; "
            "create a PostProfile and set Project.output_profile or Shot.post_profile before degradation"
        )
    try:
        identity = store.load(PostProfile, profile_name)
    except RecordNotFound as exc:
        if shot is not None and shot.post_profile is not None:
            raise RecordNotFound(
                f"Shot {shot.shot_id!r} references missing PostProfile "
                f"{shot.post_profile!r}"
            ) from exc
        raise RecordNotFound(
            f"Project output_profile {project.output_profile!r} has no project-local PostProfile record"
        ) from exc

    validate_authored_postprofile(identity)
    if identity.encode is None:
        raise ValueError(
            f"PostProfile {identity.name!r} cannot be composed; missing persisted fields: encode"
        )
    if identity.overlay is not None and identity.overlay.placement not in (
        "in_recording", "on_playback"
    ):
        raise ValueError(
            f"PostProfile {identity.name!r} uses unsupported overlay placement "
            f"{identity.overlay.placement!r}"
        )

    camera = CameraProfile.model_validate(camera.model_dump(mode="python"))
    camera_fields = camera_postprofile_fields(camera)
    encode_payload = identity.encode.model_dump(mode="python", exclude={"schema_version"})
    encode_payload["codec"] = camera.codec

    return PostProfileSpec(
        identity=identity,
        output_fps=camera_fields["output_fps"],
        storage_resolution=camera_fields["storage_resolution"],
        sample_aspect_ratio=camera_fields["sample_aspect_ratio"],
        artifact_schedule=camera_fields["artifact_schedule"],
        overlay=(OverlaySpec.model_validate(
            # The entity's schema_version (top level and on the nested indicator) is
            # storage metadata; the FFmpeg spec carries its own.
            identity.overlay.model_dump(
                mode="python",
                exclude={"schema_version": True, "font_relative": True,
                         "indicator": {"schema_version"}},
            )
        )
                 if identity.overlay is not None else None),
        encode=EncodeSpec.model_validate(encode_payload),
    )


def compose_degrade_request(
    store: ProjectStore,
    *,
    shot_id: str,
    episode_id: str,
    run_id: str,
    camera_profile_override: CameraProfile | None = None,
    ffmpeg_exe: Path | str = "ffmpeg",
) -> DegradeRequest:
    """Build degradation from the current Shot, its master receipt, and project profile.

    This is a read-only composition step. The caller supplies the run id; the font
    comes from the selected PostProfile and seed derivation remains inside the adapter.
    """
    shot, _mutation_token = store.load_with_version(Shot, shot_id, episode_id=episode_id)
    masters = store.list_shot_outputs(
        shot.shot_id,
        episode_id=shot.episode_id,
        record_version=shot.version,
        kind=ShotOutputKind.MASTER,
    )
    if not masters:
        raise JobError(
            JobErrorKind.INVALID_MANIFEST,
            f"Shot {shot.shot_id!r} version {shot.version} has no master output; run render_master first",
            shot_id=shot.shot_id,
        )
    camera_profile, profile, derived = derive_postprofile_spec_for_shot(
        store, shot, profile_override=camera_profile_override,
    )
    overlay = profile.identity.overlay
    if overlay is not None and not overlay.font_relative:
        raise ProfileValidationError(
            f"PostProfile {profile.identity.name!r} cannot be composed; missing persisted field: "
            "overlay.font_relative. No profile migration is registered, and create_project "
            "already installs the default font at \"assets/fonts/overlay.ttf\". "
            "Create a new PostProfile via create_post_profile with overlay.font_relative set to "
            "\"assets/fonts/overlay.ttf\" (or run install_default_overlay_font if missing), or set "
            "overlay.font_relative in post_profiles/"
            f"{profile.identity.name}.json to a licensed project-local font."
        )
    if has_in_recording_overlays(derived):
        font_relative = overlay.font_relative if overlay is not None else None
        if font_relative:
            try:
                font_path = store._root.resolve(font_relative)
            except ContainmentError as exc:
                raise JobError(
                    JobErrorKind.INVALID_MANIFEST,
                    f"overlay fit is undecidable because font path {font_relative!r} is invalid: {exc}",
                    shot_id=shot.shot_id,
                    cause=exc,
                ) from exc
            if font_path.is_file():
                try:
                    validate_in_recording_overlays(
                        derived,
                        font_path,
                        font_filter_path=font_relative,
                        working_directory=store._root.path,
                        ffmpeg_exe=ffmpeg_exe,
                        duration_sec=shot.duration_sec,
                    )
                except OverlayFitError as exc:
                    raise JobError(
                        JobErrorKind.INVALID_MANIFEST,
                        str(exc),
                        shot_id=shot.shot_id,
                        cause=exc,
                    ) from exc
                except (OSError, ValueError) as exc:
                    raise JobError(
                        JobErrorKind.INVALID_MANIFEST,
                        f"overlay fit is undecidable because project font {font_relative!r} "
                        f"could not be measured: {exc}",
                        shot_id=shot.shot_id,
                        cause=exc,
                    ) from exc
    return DegradeRequest(
        shot_id=shot.shot_id,
        shot_version=shot.version,
        run_id=run_id,
        degrade_seed=shot.degrade_seed,
        master_relative=masters[-1].relative_path,
        master_output_id=masters[-1].output_id,
        font_relative=overlay.font_relative if overlay is not None else None,
        camera_profile=camera_profile,
        profile=profile,
    )
