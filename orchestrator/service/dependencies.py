"""Serialized, journaled dependency revisions and roll-forward recovery."""

from __future__ import annotations

import copy
import hashlib
from importlib.resources import files
import json
import re
import types
import uuid
from collections.abc import Callable, Iterable, Mapping, Set as AbstractSet
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal, TypeVar, Union, get_args, get_origin

from pydantic import BaseModel
from pydantic.fields import FieldInfo

from orchestrator.domain.base import ShotStatus, VersionedEntity
from orchestrator.domain.entities import (
    ArtifactScheduleEntry,
    Asset,
    CAMERA_PROFILE_SCHEMA_VERSION,
    CameraProfile,
    Episode,
    GenerationRun,
    Location,
    PostProfile,
    PostProfileEncode,
    PostProfileOverlay,
    PostProfileOverlayIndicator,
    PostStage,
    Project,
    Script,
    Shot,
    ShotOutputKind,
)
from orchestrator.domain.invalidation import diff_camera_profile, revision_impact
from orchestrator.domain.state import TransitionContext, check_revision, check_transition
from orchestrator.platform.errors import JobError, JobErrorKind
from orchestrator.platform.containment import ContainmentError
from orchestrator.platform.ffmpeg_identity import normalize_ffmpeg_identity
from orchestrator.store.json_store import (
    ProjectStore,
    RecordNotFound,
    VersionConflict,
    migrate_camera_profile_payload,
)

DEFAULT_OVERLAY_FONT_PATH = (
    Path(__file__).resolve().parents[1] / "assets" / "fonts" / "DejaVuSansMono.ttf"
)
DEFAULT_OVERLAY_FONT_LICENSE_PATH = (
    Path(__file__).resolve().parents[1] / "assets" / "fonts" / "LICENSE"
)
DEFAULT_OVERLAY_FONT_SHA256 = "b4a6c3e4faab8773f4ff761d56451646409f29abedd68f05d38c2df667d3c582"
DEFAULT_OVERLAY_FONT_RELATIVE = "assets/fonts/overlay.ttf"
DEFAULT_OVERLAY_FONT_PROJECT_LICENSE = "assets/fonts/LICENSE-DejaVu.txt"

_ENTITY_TYPES = {"Script": Script, "Location": Location, "CameraProfile": CameraProfile, "Shot": Shot}


E = TypeVar("E", bound=BaseModel)


class PatchRequestError(ValueError):
    """Invalid entity creation override or partial revision patch."""


class CameraProfileRequestError(PatchRequestError):
    """Invalid CameraProfile creation override or partial revision patch."""


class DefaultOverlayFontConflict(ValueError):
    """An existing overlay font or licence file does not match the pinned bundled copy."""

    def __init__(self, relative: str, *, existing_sha256: str, expected_sha256: str) -> None:
        self.relative = relative
        self.existing_sha256 = existing_sha256
        self.expected_sha256 = expected_sha256
        super().__init__(
            f"refusing to overwrite {relative}; existing SHA-256 {existing_sha256} differs from "
            f"pinned SHA-256 {expected_sha256}"
        )


_CAMERA_PROFILE_SERVER_MANAGED_KEYS = frozenset({
    "camera_id",
    "version",
    "supersedes",
    "schema_version",
    "render_semantics_version",
})
SCRIPT_SERVER_MANAGED_KEYS = frozenset({
    "script_id",
    "episode_id",
    "version",
    "supersedes",
    "schema_version",
    "approval_review_id",
})
SHOT_SERVER_MANAGED_KEYS = frozenset({
    "shot_id",
    "episode_id",
    "version",
    "supersedes",
    "schema_version",
    "status",
    "approval_review_id",
})
LOCATION_SERVER_MANAGED_KEYS = frozenset({
    "location_id",
    "version",
    "supersedes",
    "schema_version",
    "owner_script_id",
    "owner_episode_id",
})


def _unwrap_annotated(annotation: Any) -> tuple[Any, str | None]:
    """Unwrap ``Annotated`` wrappers, returning ``(inner_type, discriminator)``."""
    discriminator: str | None = None
    current = annotation
    while get_origin(current) is Annotated:
        args = get_args(current)
        current = args[0]
        for meta in args[1:]:
            disc = getattr(meta, "discriminator", None)
            if isinstance(disc, str) and discriminator is None:
                discriminator = disc
    return current, discriminator


def _discriminated_union_spec(
    field_info: FieldInfo,
) -> tuple[str, dict[Any, type[BaseModel]]] | None:
    """Return ``(discriminator, value_to_model)`` when ``field_info`` is a discriminated union."""
    discriminator = field_info.discriminator if isinstance(field_info.discriminator, str) else None
    inner, ann_disc = _unwrap_annotated(field_info.annotation)
    if discriminator is None:
        discriminator = ann_disc

    if get_origin(inner) in (Union, types.UnionType):
        non_none = [arg for arg in get_args(inner) if arg is not type(None)]
        if len(non_none) == 1:
            inner, sub_disc = _unwrap_annotated(non_none[0])
            if discriminator is None:
                discriminator = sub_disc

    if get_origin(inner) not in (Union, types.UnionType) or discriminator is None:
        return None

    variants: dict[Any, type[BaseModel]] = {}
    for branch in get_args(inner):
        if branch is type(None):
            continue
        branch_cls, _ = _unwrap_annotated(branch)
        if not (isinstance(branch_cls, type) and issubclass(branch_cls, BaseModel)):
            return None
        disc_field = branch_cls.model_fields.get(discriminator)
        if disc_field is None:
            return None
        disc_type, _ = _unwrap_annotated(disc_field.annotation)
        if get_origin(disc_type) is Literal:
            for literal_val in get_args(disc_type):
                variants[literal_val] = branch_cls
    return (discriminator, variants) if variants else None


def _single_model_type(field_info: FieldInfo) -> type[BaseModel] | None:
    """Return the ``BaseModel`` class when ``field_info`` is typed as a single (possibly optional) model."""
    inner, _ = _unwrap_annotated(field_info.annotation)
    if get_origin(inner) in (Union, types.UnionType):
        non_none = [arg for arg in get_args(inner) if arg is not type(None)]
        if len(non_none) != 1:
            return None
        inner, _ = _unwrap_annotated(non_none[0])
    if isinstance(inner, type) and issubclass(inner, BaseModel):
        return inner
    return None


def _deep_merge_for_model(
    model_cls: type[BaseModel],
    base: dict[str, Any],
    patch: dict[str, Any],
) -> dict[str, Any]:
    """Merge ``patch`` onto ``base`` following ``model_cls`` field annotations.

    Non-empty objects merge recursively into model-typed fields (and matching-
    discriminator union fields); ``{}``, mappings (``dict[...]``), lists, scalars,
    ``null``, and union objects switching discriminator replace whole.
    """
    merged = dict(base)
    for key, value in patch.items():
        existing = merged.get(key)
        field_info = model_cls.model_fields.get(key)
        if (
            field_info is None
            or not isinstance(existing, dict)
            or not isinstance(value, dict)
            or not value
        ):
            merged[key] = copy.deepcopy(value)
            continue

        union_spec = _discriminated_union_spec(field_info)
        if union_spec is not None:
            discriminator, variants = union_spec
            head_disc = existing.get(discriminator)
            # Switching to a different discriminator value replaces the union value whole.
            if discriminator in value and value[discriminator] != head_disc:
                merged[key] = copy.deepcopy(value)
                continue
            target_model = variants.get(head_disc)
            if target_model is None:
                merged[key] = copy.deepcopy(value)
                continue
            merged[key] = _deep_merge_for_model(target_model, existing, value)
            continue

        nested_model = _single_model_type(field_info)
        if nested_model is not None:
            merged[key] = _deep_merge_for_model(nested_model, existing, value)
            continue

        # Mappings (dict[...]), lists, scalars, etc. replace whole.
        merged[key] = copy.deepcopy(value)
    return merged


def merge_entity_patch(
    base: E,
    patch: Mapping[str, Any],
    *,
    refused_keys: AbstractSet[str] = (),
    fixed_fields: Mapping[str, Any] | None = None,
    error_cls: type[ValueError] = PatchRequestError,
    entity_label: str | None = None,
) -> E:
    """Merge a partial JSON patch onto a base entity and validate the result.

    Non-empty objects merge recursively into model-typed fields (and matching-
    discriminator union fields); ``{}``, mappings, lists, scalars, ``null``, and
    union objects switching discriminator replace whole.
    """
    if not isinstance(patch, Mapping):
        raise error_cls("patch must be a JSON object")
    refused = set(refused_keys)
    forbidden_keys = sorted(str(key) for key in patch if key in refused)
    if forbidden_keys:
        names = ", ".join(forbidden_keys)
        label = entity_label or type(base).__name__
        raise error_cls(
            f"server-managed {label} field(s) cannot be set in patch: {names}"
        )
    merged = _deep_merge_for_model(type(base), base.model_dump(mode="json"), dict(patch))
    if fixed_fields:
        merged.update(fixed_fields)
    return type(base).model_validate(merged)


def merge_camera_profile_patch(
    base: CameraProfile,
    patch: Mapping[str, Any],
    *,
    allow_profile_name: bool,
    fixed_fields: Mapping[str, Any] | None = None,
) -> CameraProfile:
    """Merge a partial field patch onto a base CameraProfile and validate the result.

    Non-empty objects merge recursively into model-typed fields; ``{}``, mappings,
    lists, scalars, and ``null`` replace whole (``{}`` takes model defaults — off
    for the four top-level effect fields, on with defaults for an ``analog_artifacts``
    group — while ``null`` switches an ``analog_artifacts`` group off).
    """
    refused = set(_CAMERA_PROFILE_SERVER_MANAGED_KEYS)
    if not allow_profile_name:
        refused.add("profile_name")
    return merge_entity_patch(
        base,
        patch,
        refused_keys=refused,
        fixed_fields=fixed_fields,
        error_cls=CameraProfileRequestError,
        entity_label="CameraProfile",
    )


class ShotProposalWriteFailure(RuntimeError):
    """A multi-Shot append failed after reporting the durable partial result."""

    def __init__(self, written: list[str], not_written: list[str], cause: BaseException) -> None:
        self.written = tuple(written)
        self.not_written = tuple(not_written)
        self.cause = cause
        super().__init__(
            f"Shot proposal failed after writing {list(self.written)}; "
            f"not written: {list(self.not_written)}; cause: {cause}"
        )


@dataclass(frozen=True)
class CameraProfileCreationResult:
    """The persisted profile plus an explicit overlay-fit assessment for the caller."""

    profile: CameraProfile
    overlay_fit: dict[str, Any]


class CameraProfileRevisionResult(tuple):
    """The invalidated Shot ids (a plain tuple, as before) plus the overlay-fit assessment."""

    overlay_fit: dict[str, Any]
    camera_profile: CameraProfile

    def __new__(
        cls,
        shot_ids: Iterable[str],
        overlay_fit: dict[str, Any],
        camera_profile: CameraProfile,
    ):
        result = super().__new__(cls, tuple(shot_ids))
        result.overlay_fit = overlay_fit
        result.camera_profile = camera_profile
        return result


class ScriptRevisionResult(tuple):
    """The invalidated Shot ids (a plain tuple, as before) plus the revised Script."""

    script: Script

    def __new__(
        cls,
        shot_ids: Iterable[str],
        script: Script,
    ):
        result = super().__new__(cls, tuple(shot_ids))
        result.script = script
        return result


class LocationRevisionResult(tuple):
    """The invalidated Shot ids (a plain tuple) plus the revised Location."""

    location: Location

    def __new__(
        cls,
        shot_ids: Iterable[str],
        location: Location,
    ):
        result = super().__new__(cls, tuple(shot_ids))
        result.location = location
        return result


def validated_cascades(store: ProjectStore) -> tuple[dict[str, Any], ...]:
    """Validate every journal payload before history is used as evidence."""
    plans = store.cascades()
    for plan in plans:
        entity_type = plan["entity_type"]
        if entity_type == "LocationStructure":
            try:
                _validate_location_structure_cascade(store, plan)
            except Exception as exc:
                cause = exc.__cause__ if isinstance(exc, JobError) and exc.__cause__ is not None else exc
                raise JobError(
                    JobErrorKind.INVALID_MANIFEST,
                    f"cascade {plan['cascade_id']} has invalid Location structure payload; cause: {cause}",
                    cause=cause,
                ) from exc
            continue
        if entity_type == "MasterInvalidation":
            try:
                _validate_master_invalidation_cascade(store, plan)
            except Exception as exc:
                cause = exc.__cause__ if isinstance(exc, JobError) and exc.__cause__ is not None else exc
                raise JobError(
                    JobErrorKind.INVALID_MANIFEST,
                    f"cascade {plan['cascade_id']} has invalid master invalidation payload; cause: {cause}",
                    cause=cause,
                ) from exc
            continue
        cls = _ENTITY_TYPES.get(entity_type)
        if cls is None:
            raise JobError(
                JobErrorKind.INVALID_MANIFEST,
                f"cascade {plan['cascade_id']} has unknown entity type {entity_type!r}",
            )
        try:
            raw_before_payload = plan["before"]
            raw_after_payload = plan["after"]
            before_payload = raw_before_payload
            after_payload = raw_after_payload
            if entity_type == "CameraProfile":
                before_payload = migrate_camera_profile_payload(before_payload)
                after_payload = migrate_camera_profile_payload(after_payload)
            before = store.validate_entity_payload(cls.model_validate(before_payload))
            after = store.validate_entity_payload(cls.model_validate(after_payload))
            # Normalize only the in-memory plan. Older journals can omit fields that
            # were added with defaults (including nested AssetPlacement.weathering);
            # comparisons must use the same current-schema payload as retained history.
            # `store.cascades()` returns freshly decoded dicts, so the durable journal
            # remains byte-for-byte untouched.
            plan["before"] = before.model_dump(mode="json")
            plan["after"] = after.model_dump(mode="json")
            check_revision(before, after)
            record_id = _record_id(before)
            episode_id = getattr(before, "episode_id", None)
            stored_before, stored_token = store.load_with_version(
                cls, record_id, episode_id=episode_id, version=before.version,
            )
            if (not _same(stored_before, before.model_dump(mode="json"))
                    or stored_token != plan["expected_version"]):
                raise ValueError("planned before payload or mutation token does not match retained history")
            # Exercise domain impact validation as well as successor validation;
            # this keeps journal payloads subject to the same accepted entity set.
            revision_impact(before, after, ())
            diff = diff_camera_profile(before, after) if isinstance(before, CameraProfile) else None
            legacy_post_fields = {"storage_resolution", "display_aspect_ratio", "fps"}
            raw_profile_changes: set[str] = set()
            raw_v4_profile_revision = False
            if entity_type == "CameraProfile":
                raw_v4_profile_revision = (
                    isinstance(raw_before_payload, dict)
                    and isinstance(raw_after_payload, dict)
                    and raw_before_payload.get("schema_version") == 4
                    and raw_after_payload.get("schema_version") == 4
                )
                if raw_v4_profile_revision:
                    excluded = {"schema_version", "version", "supersedes", "profile_name"}
                    raw_profile_changes = {
                        name
                        for name in raw_before_payload.keys() | raw_after_payload.keys()
                        if name not in excluded
                        and raw_before_payload.get(name) != raw_after_payload.get(name)
                    }
                    if diff is not None:
                        legacy_post_fields.update(diff.post_only)
            legacy_post_scope_valid = (
                raw_v4_profile_revision
                and bool(raw_profile_changes)
                and raw_profile_changes <= legacy_post_fields
            )
            for row in plan.get("affected", ()):
                scope = row.get("scope", "rebuild")
                if scope not in {"post", "rebuild"}:
                    raise ValueError(f"unknown cascade scope {scope!r}")
                if scope == "post" and not (
                    diff is not None
                    and (
                        (diff.post_only and not diff.requires_rebuild)
                        or legacy_post_scope_valid
                    )
                ):
                    raise ValueError("post scope requires a post-only CameraProfile revision")
                if scope == "location_structure":
                    raise ValueError("location_structure scope requires a LocationStructure cascade")
        except Exception as exc:
            cause = exc.__cause__ if isinstance(exc, JobError) and exc.__cause__ is not None else exc
            raise JobError(
                JobErrorKind.INVALID_MANIFEST,
                f"cascade {plan['cascade_id']} has invalid entity payload; cause: {cause}",
                cause=cause,
            ) from exc
    return plans


def _validate_master_invalidation_cascade(
    store: ProjectStore,
    plan: dict[str, Any],
) -> None:
    """Validate a master-triggered Shot/cut invalidation cascade."""
    before = plan["before"]
    episode_id = before["episode_id"]
    shot_id = before["shot_id"]
    shot_version = before["shot_version"]
    store.load(Episode, episode_id)
    store.load(Shot, shot_id, episode_id=episode_id, version=shot_version)


def _validate_location_structure_cascade(
    store: ProjectStore,
    plan: dict[str, Any],
) -> None:
    """Validate a build-triggered cascade without inventing a Location revision."""
    before, after = plan.get("before"), plan.get("after")
    if (
        not isinstance(before, dict)
        or set(before) != {"location_id", "location_version", "prior_structure_sha256s"}
        or not isinstance(after, dict)
        or set(after) != {
            "location_id", "location_version", "build_run_id", "blend_path", "structure_sha256",
        }
    ):
        raise ValueError("LocationStructure before/after payloads have invalid fields")
    location_id = before.get("location_id")
    location_version = before.get("location_version")
    if (
        not isinstance(location_id, str) or not location_id
        or type(location_version) is not int or location_version < 1
        or after.get("location_id") != location_id
        or after.get("location_version") != location_version
    ):
        raise ValueError("LocationStructure identity or content version changed")
    prior_hashes = before.get("prior_structure_sha256s")
    new_hash = after.get("structure_sha256")
    run_id = after.get("build_run_id")
    blend_path = after.get("blend_path")
    if (
        not isinstance(prior_hashes, list) or not prior_hashes
        or prior_hashes != sorted(set(prior_hashes))
        or any(not isinstance(item, str) or not re.fullmatch(r"[0-9a-f]{64}", item) for item in prior_hashes)
        or not isinstance(new_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", new_hash)
        or not isinstance(run_id, str) or not run_id
        or not isinstance(blend_path, str) or not blend_path
    ):
        raise ValueError("LocationStructure build or hash identity is invalid")
    if not plan.get("affected") or any(
        row.get("scope") != "location_structure" for row in plan["affected"]
    ):
        raise ValueError("LocationStructure cascade requires affected rows with location_structure scope")

    historical_location, historical_token = store.load_with_version(
        Location, location_id, version=location_version,
    )
    if (
        historical_location.location_id != location_id
        or historical_location.version != location_version
        or historical_token != plan.get("expected_version")
    ):
        raise ValueError("LocationStructure cascade no longer matches its Location version token")

    try:
        store._root.resolve(blend_path)
    except Exception as exc:
        raise ValueError(f"LocationStructure blend path is not contained: {exc}") from exc

    try:
        run = store.load(GenerationRun, run_id)
    except RecordNotFound:
        # The journal is intentionally durable before the run receipt is saved. Recovery
        # may roll it forward after a crash in that window; without the GenerationRun the
        # planned structure still cannot be accepted by build_scene or package export.
        return
    if (
        run.target_kind != "location" or run.target_id != location_id
        or run.target_version != location_version or run.status != "completed"
        or blend_path not in run.output_paths or run.output_hashes.get(blend_path) != new_hash
    ):
        raise ValueError("LocationStructure cascade does not match its successful build run")


def _record_id(entity: VersionedEntity) -> str:
    """Select the storage key from the entity's concrete layout."""
    if type(entity) is Script:
        return entity.script_id
    if type(entity) is Location:
        return entity.location_id
    if type(entity) is CameraProfile:
        return entity.camera_id
    if type(entity) is Shot:
        return entity.shot_id
    raise JobError(JobErrorKind.INVALID_MANIFEST,
                   f"unsupported revision entity type {type(entity).__name__}")


def _pending_error(store: ProjectStore) -> None:
    plans = validated_cascades(store)
    pending_ids = {plan["cascade_id"] for plan in store.cascades(pending_only=True)}
    pending = tuple(plan for plan in plans if plan["cascade_id"] in pending_ids)
    if pending:
        ids = [plan["cascade_id"] for plan in pending]
        raise JobError(
            JobErrorKind.INVALID_MANIFEST,
            f"pending cascade plan(s) {ids}; call resume_invalidations(store) before another approval or revision",
        )


def _shots(store: ProjectStore, episode_ids: Iterable[str]) -> list[Shot]:
    result: list[Shot] = []
    for episode_id in sorted(set(episode_ids)):
        result.extend(store.load(Shot, shot_id, episode_id=episode_id)
                      for shot_id in store.ids(Shot, episode_id=episode_id))
    return result


def _resolve_cut_first_camera(
    store: ProjectStore,
    episode_id: str,
    *,
    episode_override: Episode | None = None,
    script_override: Script | None = None,
    shot_overrides: Mapping[str, Shot] | None = None,
    camera_override: CameraProfile | None = None,
) -> tuple[str | None, CameraProfile | None]:
    """Resolve the first shot id and CameraProfile of an episode's default cut."""
    from orchestrator.service.compose import resolve_camera_profile_for_shot
    from orchestrator.service.timeline import first_cut_shot_id

    try:
        first_shot_id = first_cut_shot_id(
            store,
            episode_id,
            episode_override=episode_override,
            script_override=script_override,
        )
    except (JobError, RecordNotFound, ValueError):
        return None, None
    if first_shot_id is None:
        return None, None
    try:
        if shot_overrides is not None and first_shot_id in shot_overrides:
            first_shot = shot_overrides[first_shot_id]
        else:
            first_shot = store.load(Shot, first_shot_id, episode_id=episode_id)
    except RecordNotFound:
        return first_shot_id, None
    override = (
        camera_override
        if camera_override is not None and first_shot.camera_profile == camera_override.camera_id
        else None
    )
    try:
        first_camera = resolve_camera_profile_for_shot(
            store, first_shot, profile_override=override,
        )
    except (RecordNotFound, JobError):
        return first_shot_id, None
    return first_shot_id, first_camera


def _episode_cut_resolution(
    store: ProjectStore,
    episode_id: str,
    *,
    camera: CameraProfile,
) -> tuple[int, int] | None:
    """Resolve an episode's cut resolution from the first shot of its default edit."""
    _, first_camera = _resolve_cut_first_camera(
        store, episode_id, camera_override=camera,
    )
    return first_camera.storage_resolution if first_camera is not None else None


def _check_shot_overlay_fit(
    store: ProjectStore,
    shot: Shot,
    *,
    camera_override: CameraProfile | None = None,
    active_overlay_model: bool | None = None,
    cut_resolution: tuple[int, int] | None = None,
    cut_resolution_getter: Callable[[], tuple[int, int] | None] | None = None,
    check_recording: bool = True,
    check_playback: bool = True,
    ffmpeg_exe: Path | str = "ffmpeg",
) -> tuple[bool, list[str]]:
    """Validate recording and/or playback overlays for a single Shot."""
    from orchestrator.adapters.postprofile.overlay_fit import (
        OverlayFitError,
        has_in_recording_overlays,
        has_on_playback_overlays,
        validate_in_recording_overlays,
        validate_on_playback_overlays,
    )
    from orchestrator.service.compose import derive_postprofile_spec_for_shot

    uses_override = (
        camera_override is not None and shot.camera_profile == camera_override.camera_id
    )
    override = camera_override if uses_override else None
    try:
        resolved, base, derived = derive_postprofile_spec_for_shot(
            store, shot, profile_override=override,
        )
    except RecordNotFound as exc:
        return False, [
            f"Shot {shot.shot_id!r}: overlay fit undecidable because its "
            f"{'PostProfile' if uses_override else 'CameraProfile or PostProfile'} "
            f"cannot be resolved ({exc})"
        ]
    if active_overlay_model is not None:
        shot_has_active_overlay = active_overlay_model
    elif check_playback and not check_recording:
        shot_has_active_overlay = resolved.overlay_model.placement == "on_playback"
    else:
        shot_has_active_overlay = any(
            getattr(resolved.overlay_model, name) is not None
            for name in (
                "camera_id_text", "clock_epoch", "clock_format", "fontsize", "x", "y", "placement",
            )
        )
    if base.identity.overlay is None:
        if shot_has_active_overlay:
            return False, [
                f"Shot {shot.shot_id!r}: overlay fit undecidable because its PostProfile "
                "has no clock overlay"
            ]
        return False, []
    recording_overlay = check_recording and has_in_recording_overlays(derived)
    playback_overlay = check_playback and has_on_playback_overlays(derived)
    if not recording_overlay and not playback_overlay:
        if shot_has_active_overlay:
            return False, [
                f"Shot {shot.shot_id!r}: overlay fit undecidable because the derived "
                "PostProfile has no matching clock overlay stage"
            ]
        return False, []
    font_relative = base.identity.overlay.font_relative
    if not font_relative:
        return False, [
            f"Shot {shot.shot_id!r}: overlay fit undecidable because PostProfile "
            f"{base.identity.name!r} has no overlay.font_relative path. create_project already "
            f"installs the default font at {DEFAULT_OVERLAY_FONT_RELATIVE!r} (or run "
            "install_default_overlay_font), and an authored PostProfile must set "
            f"overlay.font_relative (e.g. {DEFAULT_OVERLAY_FONT_RELATIVE!r}) at create_post_profile time."
        ]
    try:
        font_path = store._root.resolve(font_relative)
    except ContainmentError as exc:
        raise JobError(
            JobErrorKind.INVALID_MANIFEST,
            f"PostProfile font path {font_relative!r} is invalid: {exc}",
            cause=exc,
        ) from exc
    try:
        font_exists = font_path.is_file()
    except OSError as exc:
        return False, [
            f"Shot {shot.shot_id!r}: overlay fit undecidable because project font "
            f"{font_relative!r} could not be inspected ({exc})"
        ]
    if not font_exists:
        return False, [
            f"Shot {shot.shot_id!r}: overlay fit undecidable because project font "
            f"{font_relative!r} is missing"
        ]
    try:
        if recording_overlay:
            validate_in_recording_overlays(
                derived,
                font_path,
                font_filter_path=font_relative,
                working_directory=store._root.path,
                ffmpeg_exe=ffmpeg_exe,
                duration_sec=shot.duration_sec,
            )
        if playback_overlay:
            resolved_cut_resolution = (
                cut_resolution_getter() if cut_resolution_getter is not None else cut_resolution
            )
            if resolved_cut_resolution is None:
                return False, [
                    f"Shot {shot.shot_id!r}: on_playback overlay fit undecidable because "
                    "the episode's cut resolution cannot be resolved"
                ]
            validate_on_playback_overlays(
                derived,
                font_path,
                target_resolution=resolved_cut_resolution,
                font_filter_path=font_relative,
                working_directory=store._root.path,
                ffmpeg_exe=ffmpeg_exe,
                duration_sec=shot.duration_sec,
            )
    except OverlayFitError as exc:
        raise JobError(
            JobErrorKind.INVALID_MANIFEST,
            f"Shot {shot.shot_id!r} ({shot.episode_id}): {exc}",
            shot_id=shot.shot_id,
            cause=exc,
        ) from exc
    except (OSError, ValueError) as exc:
        return False, [
            f"Shot {shot.shot_id!r}: overlay fit undecidable because the project font "
            f"{font_relative!r} could not be measured ({exc})"
        ]
    return True, []


def check_episode_cut_playback_overlays(
    store: ProjectStore,
    episode_id: str,
    *,
    episode_override: Episode | None = None,
    script_override: Script | None = None,
    shot_overrides: Mapping[str, Shot] | None = None,
    camera_override: CameraProfile | None = None,
    shot_ids: Iterable[str] | None = None,
    ffmpeg_exe: Path | str = "ffmpeg",
) -> tuple[list[str], list[str]]:
    """Check on_playback overlays in an episode's cut against its cut resolution."""
    if episode_override is not None:
        episode = episode_override
    else:
        try:
            episode = store.load(Episode, episode_id)
        except RecordNotFound:
            return [], []
    _first_shot_id, first_camera = _resolve_cut_first_camera(
        store,
        episode_id,
        episode_override=episode_override,
        script_override=script_override,
        shot_overrides=shot_overrides,
        camera_override=camera_override,
    )
    cut_resolution = first_camera.storage_resolution if first_camera is not None else None
    target_ids = set(shot_ids) if shot_ids is not None else None
    checked: list[str] = []
    notes: list[str] = []
    for shot_id in dict.fromkeys(episode.shot_ids):
        if target_ids is not None and shot_id not in target_ids:
            continue
        if shot_overrides is not None and shot_id in shot_overrides:
            shot = shot_overrides[shot_id]
        else:
            try:
                shot = store.load(Shot, shot_id, episode_id=episode_id)
            except RecordNotFound:
                continue
        shot_checked, shot_notes = _check_shot_overlay_fit(
            store,
            shot,
            camera_override=camera_override,
            cut_resolution=cut_resolution,
            check_recording=False,
            check_playback=True,
            ffmpeg_exe=ffmpeg_exe,
        )
        if shot_checked:
            checked.append(shot.shot_id)
        for note in shot_notes:
            if note not in notes:
                notes.append(note)
    return checked, notes


def _cut_format_state(
    store: ProjectStore,
    episode_id: str,
    *,
    episode_override: Episode | None = None,
    script_override: Script | None = None,
    shot_overrides: Mapping[str, Shot] | None = None,
) -> tuple[str | None, str | None, tuple[int, int] | None]:
    """Return (first_shot_id, first_camera_id, cut_resolution) for an episode's cut."""
    first_shot_id, first_camera = _resolve_cut_first_camera(
        store,
        episode_id,
        episode_override=episode_override,
        script_override=script_override,
        shot_overrides=shot_overrides,
    )
    if first_shot_id is None:
        return None, None, None
    if first_camera is not None:
        return first_shot_id, first_camera.camera_id, first_camera.storage_resolution
    try:
        if shot_overrides is not None and first_shot_id in shot_overrides:
            first_shot = shot_overrides[first_shot_id]
        else:
            first_shot = store.load(Shot, first_shot_id, episode_id=episode_id)
    except RecordNotFound:
        return first_shot_id, None, None
    return first_shot_id, first_shot.camera_profile, None


def _preflight_cut_format_change(
    store: ProjectStore,
    episode_id: str,
    *,
    episode_override: Episode | None = None,
    script_override: Script | None = None,
    shot_overrides: Mapping[str, Shot] | None = None,
    ffmpeg_exe: Path | str = "ffmpeg",
) -> None:
    """Refuse a mutation that breaks an on_playback overlay against the cut resolution."""
    _before_shot_id, _before_camera_id, before_resolution = _cut_format_state(
        store, episode_id,
    )
    after_shot_id, _after_camera_id, after_resolution = _cut_format_state(
        store,
        episode_id,
        episode_override=episode_override,
        script_override=script_override,
        shot_overrides=shot_overrides,
    )
    if after_shot_id is None or after_resolution is None:
        return
    if before_resolution != after_resolution:
        check_episode_cut_playback_overlays(
            store,
            episode_id,
            episode_override=episode_override,
            script_override=script_override,
            shot_overrides=shot_overrides,
            ffmpeg_exe=ffmpeg_exe,
        )
        return
    if episode_override is not None:
        after_episode = episode_override
        try:
            before_shot_ids = set(store.load(Episode, episode_id).shot_ids)
        except RecordNotFound:
            before_shot_ids = set()
    else:
        try:
            after_episode = store.load(Episode, episode_id)
        except RecordNotFound:
            return
        before_shot_ids = set(after_episode.shot_ids)

    changed_camera_shot_ids: list[str] = []
    for shot_id in dict.fromkeys(after_episode.shot_ids):
        if shot_id not in before_shot_ids:
            changed_camera_shot_ids.append(shot_id)
            continue
        if shot_overrides is None or shot_id not in shot_overrides:
            continue
        after_shot = shot_overrides[shot_id]
        try:
            before_shot = store.load(Shot, shot_id, episode_id=episode_id)
        except RecordNotFound:
            changed_camera_shot_ids.append(shot_id)
            continue
        if before_shot.camera_profile != after_shot.camera_profile:
            changed_camera_shot_ids.append(shot_id)

    if not changed_camera_shot_ids:
        return
    check_episode_cut_playback_overlays(
        store,
        episode_id,
        episode_override=episode_override,
        script_override=script_override,
        shot_overrides=shot_overrides,
        shot_ids=changed_camera_shot_ids,
        ffmpeg_exe=ffmpeg_exe,
    )


def _camera_profile_overlay_fit(
    store: ProjectStore, camera: CameraProfile, *, ffmpeg_exe: Path | str,
) -> dict[str, Any]:
    """Check recording overlays at storage size and playback clocks at cut size."""
    from orchestrator.adapters.postprofile.overlay_fit import (
        OverlayFitError,
        has_on_playback_overlays,
        validate_on_playback_overlays,
    )
    from orchestrator.service.compose import compose_post_profile_spec
    from orchestrator.service.runner import postprofile_spec_from_camera

    notes: list[str] = []
    checked: list[str] = []
    active_overlay_model = any(
        getattr(camera.overlay_model, name) is not None
        for name in (
            "camera_id_text", "clock_epoch", "clock_format", "fontsize", "x", "y", "placement",
        )
    )
    active_playback_overlay = camera.overlay_model.placement == "on_playback"
    episode_cut_resolutions: dict[str, tuple[int, int] | None] = {}
    matching_shots = 0

    def append_note(note: str) -> None:
        if note not in notes:
            notes.append(note)

    for episode_id in store.episode_directories():
        first_shot_id, _first_camera = _resolve_cut_first_camera(
            store, episode_id, camera_override=camera,
        )
        is_first_shot_camera = False
        cut_shot_ids: set[str] = set()
        if first_shot_id is not None:
            try:
                first_shot = store.load(Shot, first_shot_id, episode_id=episode_id)
                episode = store.load(Episode, episode_id)
            except RecordNotFound:
                pass
            else:
                is_first_shot_camera = first_shot.camera_profile == camera.camera_id
                cut_shot_ids = set(episode.shot_ids)

        if is_first_shot_camera:
            ep_checked, ep_notes = check_episode_cut_playback_overlays(
                store, episode_id, camera_override=camera, ffmpeg_exe=ffmpeg_exe,
            )
            checked.extend(ep_checked)
            for note in ep_notes:
                append_note(note)

        def get_cut_resolution(ep_id: str = episode_id) -> tuple[int, int] | None:
            if ep_id not in episode_cut_resolutions:
                episode_cut_resolutions[ep_id] = _episode_cut_resolution(
                    store, ep_id, camera=camera,
                )
            return episode_cut_resolutions[ep_id]

        for shot_id in store.ids(Shot, episode_id=episode_id):
            shot = store.load(Shot, shot_id, episode_id=episode_id)
            if shot.camera_profile != camera.camera_id:
                continue
            matching_shots += 1
            in_checked_cut = is_first_shot_camera and shot_id in cut_shot_ids
            if in_checked_cut:
                shot_active = (
                    active_overlay_model
                    and camera.overlay_model.placement != "on_playback"
                )
                shot_checked, shot_notes = _check_shot_overlay_fit(
                    store,
                    shot,
                    camera_override=camera,
                    active_overlay_model=shot_active,
                    check_recording=True,
                    check_playback=False,
                    ffmpeg_exe=ffmpeg_exe,
                )
            else:
                shot_checked, shot_notes = _check_shot_overlay_fit(
                    store,
                    shot,
                    camera_override=camera,
                    active_overlay_model=active_overlay_model,
                    cut_resolution_getter=get_cut_resolution,
                    check_recording=True,
                    check_playback=True,
                    ffmpeg_exe=ffmpeg_exe,
                )
            if shot_checked:
                checked.append(shot.shot_id)
            for note in shot_notes:
                append_note(note)
    if active_playback_overlay and matching_shots == 0:
        try:
            default_profile = compose_post_profile_spec(store, camera)
            cut_resolution = default_profile.storage_resolution
        except (RecordNotFound, ValueError):
            default_profile = None
            cut_resolution = None
        if default_profile is None:
            notes.append(
                f"CameraProfile {camera.camera_id!r}: on_playback overlay fit undecidable because "
                "the project's output_profile PostProfile and cut resolution cannot be resolved"
            )
        else:
            try:
                derived = postprofile_spec_from_camera(camera, default_profile)
            except (RecordNotFound, ValueError) as exc:
                notes.append(
                    f"CameraProfile {camera.camera_id!r}: on_playback overlay fit undecidable "
                    f"because the project default PostProfile cannot derive its clock ({exc})"
                )
            else:
                font_relative = (
                    derived.identity.overlay.font_relative
                    if derived.identity.overlay is not None else None
                )
                if not has_on_playback_overlays(derived):
                    notes.append(
                        f"CameraProfile {camera.camera_id!r}: on_playback overlay fit undecidable "
                        "because the project default PostProfile has no matching clock stage"
                    )
                elif not font_relative:
                    notes.append(
                        f"CameraProfile {camera.camera_id!r}: on_playback overlay fit undecidable "
                        f"because the project default PostProfile {default_profile.name!r} has no "
                        f"overlay.font_relative path (create_project installs the default font at "
                        f"{DEFAULT_OVERLAY_FONT_RELATIVE!r}; set overlay.font_relative on a PostProfile)"
                    )
                else:
                    try:
                        font_path = store._root.resolve(font_relative)
                    except ContainmentError as exc:
                        raise JobError(
                            JobErrorKind.INVALID_MANIFEST,
                            f"PostProfile font path {font_relative!r} is invalid: {exc}",
                            cause=exc,
                        ) from exc
                    try:
                        if not font_path.is_file():
                            notes.append(
                                f"CameraProfile {camera.camera_id!r}: on_playback overlay fit "
                                f"undecidable because project font {font_relative!r} is missing"
                            )
                        elif cut_resolution is None:
                            notes.append(
                                f"CameraProfile {camera.camera_id!r}: on_playback overlay fit "
                                "undecidable because the project's cut resolution cannot be resolved"
                            )
                        else:
                            validate_on_playback_overlays(
                                derived,
                                font_path,
                                target_resolution=cut_resolution,
                                font_filter_path=font_relative,
                                working_directory=store._root.path,
                                ffmpeg_exe=ffmpeg_exe,
                            )
                    except OverlayFitError as exc:
                        raise JobError(JobErrorKind.INVALID_MANIFEST, str(exc), cause=exc) from exc
                    except (OSError, ValueError) as exc:
                        notes.append(
                            f"CameraProfile {camera.camera_id!r}: on_playback overlay fit "
                            f"undecidable because project font {font_relative!r} could not be "
                            f"measured ({exc})"
                        )
    return {
        "status": "undecidable" if notes else "checked",
        "checked_shot_ids": sorted(set(checked)),
        "notes": notes,
    }


def _plan(store: ProjectStore, before: VersionedEntity, after: VersionedEntity,
          expected_version: int, shots: Iterable[Shot], episode_ids: Iterable[str]) -> dict[str, Any]:
    candidates = revision_impact(before, after, shots)
    affected: list[dict[str, Any]] = []
    if isinstance(before, CameraProfile):
        diff = diff_camera_profile(before, after)
        if diff.requires_rebuild:
            affected.extend({
                "episode_id": shot.episode_id,
                "shot_id": shot.shot_id,
                "version": shot.version,
            } for shot in candidates)
        elif diff.post_only:
            from orchestrator.service.compose import resolve_camera_profile_for_shot

            # Resolve each Shot's selected profile through the same code used by DEGRADE
            # before the post-only comparison; camera_id is descriptive and may disagree.
            selected_candidates = []
            for shot in candidates:
                try:
                    selected = resolve_camera_profile_for_shot(store, shot)
                except RecordNotFound:
                    if shot.camera_profile == before.camera_id:
                        raise
                    continue
                if selected.camera_id == before.camera_id:
                    selected_candidates.append(shot)
            for shot in selected_candidates:
                degraded = store.list_shot_outputs(
                    shot.shot_id,
                    episode_id=shot.episode_id,
                    record_version=shot.version,
                    kind=ShotOutputKind.DEGRADED,
                )
                if not degraded:
                    continue
                current_hash = _derived_postprofile_sha256(store, shot, after)
                receipt_hash = degraded[-1].postprofile_spec_sha256
                if receipt_hash is not None and receipt_hash == current_hash:
                    continue
                affected.append({
                    "episode_id": shot.episode_id,
                    "shot_id": shot.shot_id,
                    "version": shot.version,
                    "scope": "post",
                })
    else:
        affected.extend({
            "episode_id": shot.episode_id,
            "shot_id": shot.shot_id,
            "version": shot.version,
        } for shot in candidates)
    affected.sort(key=lambda row: (row["episode_id"], row["shot_id"], row["version"]))
    ids = sorted({row["episode_id"] for row in affected})
    if isinstance(after, Shot):
        ids = sorted(set(ids) | {after.episode_id})
    # Validate every gate record before the durable plan or any mutation.
    for episode_id in ids:
        store.load(Episode, episode_id)
    return {
        "cascade_id": uuid.uuid4().hex,
        "entity_type": type(before).__name__,
        "before": before.model_dump(mode="json"),
        "after": after.model_dump(mode="json"),
        "expected_version": expected_version,
        "episode_ids": ids,
        "affected": affected,
    }


def _derived_postprofile_sha256(
    store: ProjectStore, shot: Shot, camera: CameraProfile,
) -> str:
    """Hash the exact camera-derived PostProfileSpec recorded by a DEGRADE run."""
    from orchestrator.service.compose import (
        derive_postprofile_spec_for_shot,
        postprofile_spec_sha256,
    )

    _resolved, _base, derived = derive_postprofile_spec_for_shot(
        store, shot, profile_override=camera,
    )
    return postprofile_spec_sha256(derived)


def _same(entity: VersionedEntity, payload: dict[str, Any]) -> bool:
    return entity.model_dump(mode="json") == payload


def _revoke_gates(store: ProjectStore, plan: dict[str, Any], revoked: list[str]) -> None:
    for episode_id in plan["episode_ids"]:
        episode, token = store.load_with_version(Episode, episode_id)
        if (episode.approved_cut_version is None
                and episode.approved_cut_output_id is None
                and episode.approval_review_id is None):
            continue
        store.save(episode.model_copy(update={
            "approved_cut_version": None,
            "approved_cut_output_id": None,
            "approval_review_id": None,
        }), expected_version=token)
        revoked.append(episode_id)


def _commit_upstream(store: ProjectStore, plan: dict[str, Any]) -> bool:
    cls = _ENTITY_TYPES[plan["entity_type"]]
    after = cls.model_validate(plan["after"])
    before = cls.model_validate(plan["before"])
    record_id = _record_id(after)
    episode_id = getattr(after, "episode_id", None)
    current, token = store.load_with_version(cls, record_id, episode_id=episode_id)
    if _same(current, plan["after"]):
        return False
    if current.version != before.version or not _same(current, plan["before"]):
        raise RuntimeError(f"upstream {record_id} diverged from both planned before and after payloads")
    # A changed lifecycle token on the same content is safe only when it is still the planned CAS token.
    if token != plan["expected_version"]:
        raise VersionConflict(f"cascade/{plan['cascade_id']}/{record_id}", plan["expected_version"], token, current)
    store.revise(after, expected_version=token)
    return True


def _stale_affected(store: ProjectStore, plan: dict[str, Any], changed: list[str]) -> None:
    if plan["entity_type"] == "Shot":
        return  # the planned successor is itself the fresh draft for this Shot
    for row in plan["affected"]:
        current, token = store.load_with_version(Shot, row["shot_id"], episode_id=row["episode_id"])
        if current.version != row["version"]:
            raise RuntimeError(
                f"affected Shot {row['episode_id']}/{row['shot_id']} diverged from planned version {row['version']}"
            )
        scope = row.get("scope", "rebuild")
        if scope == "post":
            if current.status is ShotStatus.POST_STALE:
                continue
            if current.status not in {ShotStatus.REVIEW, ShotStatus.APPROVED}:
                raise RuntimeError(
                    f"post-affected Shot {current.episode_id}/{current.shot_id} "
                    f"left its planned review state for {current.status.value}"
                )
            check_transition(current.status, ShotStatus.POST_STALE, TransitionContext())
            store.update(current.model_copy(update={
                "status": ShotStatus.POST_STALE,
                "approval_review_id": None,
            }), expected_version=token)
            changed.append(current.shot_id)
            continue
        if current.status is ShotStatus.STALE:
            continue
        if current.status in {ShotStatus.REVIEW, ShotStatus.APPROVED, ShotStatus.POST_STALE}:
            check_transition(current.status, ShotStatus.STALE, TransitionContext())
            store.update(current.model_copy(update={"status": ShotStatus.STALE}), expected_version=token)
            changed.append(current.shot_id)
        # Unrendered states retain their lifecycle state; the journal fences them.


def stale_scenes_for_location_structure(
    store: ProjectStore,
    *,
    location_id: str,
    location_version: int,
    build_run_id: str,
    structure_blend_path: str,
    structure_sha256: str,
) -> tuple[str, ...]:
    """Prepare and execute a recoverable LocationStructure cascade.

    Call inside a ProjectStore command after the successful GenerationRun is stored.
    Production calls should instead use prepare/execute around the GenerationRun write to
    keep the plan durable before the new build becomes visible.
    """
    cascade_id = prepare_location_structure_invalidation(
        store,
        location_id=location_id,
        location_version=location_version,
        build_run_id=build_run_id,
        structure_blend_path=structure_blend_path,
        structure_sha256=structure_sha256,
    )
    if cascade_id is None:
        return ()
    return execute_location_structure_invalidation(store, cascade_id)


def prepare_location_structure_invalidation(
    store: ProjectStore,
    *,
    location_id: str,
    location_version: int,
    build_run_id: str,
    structure_blend_path: str,
    structure_sha256: str,
) -> str | None:
    """Persist a LocationStructure cascade before its successful GenerationRun.

    Call inside the enclosing ProjectStore command. A process crash after this journal
    write leaves approvals fenced and lets normal cascade recovery finish invalidation.
    """
    if not re.fullmatch(r"[0-9a-f]{64}", structure_sha256):
        raise JobError(JobErrorKind.CORRUPT_ARTIFACT, "new Location structure has no valid SHA-256")
    if not build_run_id or type(location_version) is not int or location_version < 1:
        raise JobError(JobErrorKind.INVALID_MANIFEST, "Location structure build identity is invalid")

    location, location_token = store.load_with_version(Location, location_id)
    if location.version != location_version:
        raise JobError(
            JobErrorKind.INVALID_MANIFEST,
            f"Location {location_id!r} changed before structure invalidation was journaled",
        )
    try:
        canonical_blend = store._root.resolve(structure_blend_path)
        if canonical_blend != store._root.path.joinpath(*structure_blend_path.split("/")):
            raise ValueError("path is not canonical")
        with canonical_blend.open("rb") as stream:
            actual_hash = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual_hash != structure_sha256:
            raise ValueError("structure blend content does not match its supplied SHA-256")
    except Exception as exc:
        raise JobError(
            JobErrorKind.CORRUPT_ARTIFACT,
            f"new Location structure path {structure_blend_path!r} is not contained",
            cause=exc,
        ) from exc

    affected: list[dict[str, Any]] = []
    episode_ids: set[str] = set()
    prior_hashes: set[str] = set()
    root = store._root
    from orchestrator.service.compose import selected_scene_output

    for episode_id in store.episode_ids():
        for shot_id in store.ids(Shot, episode_id=episode_id):
            shot = store.load(Shot, shot_id, episode_id=episode_id)
            if shot.location_id != location_id:
                continue
            output = selected_scene_output(store, shot)
            if output is None:
                continue
            try:
                artifact = json.loads(root.read_text(output.relative_path, encoding="utf-8"))
            except (OSError, UnicodeError, json.JSONDecodeError) as exc:
                raise JobError(
                    JobErrorKind.CORRUPT_ARTIFACT,
                    f"cannot verify selected scene output {output.relative_path!r} while applying a new Location structure",
                    cause=exc,
                ) from exc
            binding = artifact.get("location_structure") if isinstance(artifact, dict) else None
            if not isinstance(binding, dict) and isinstance(artifact, dict):
                plan = artifact.get("plan")
                binding = plan.get("location_structure") if isinstance(plan, dict) else None
            bound_hash = binding.get("sha256") if isinstance(binding, dict) else None
            bound_location = binding.get("location_id") if isinstance(binding, dict) else None
            bound_version = binding.get("location_version") if isinstance(binding, dict) else None
            if not isinstance(bound_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", bound_hash):
                raise JobError(
                    JobErrorKind.CORRUPT_ARTIFACT,
                    f"selected scene output {output.relative_path!r} has no valid Location structure hash",
                )
            if (
                bound_location != location_id
                or type(bound_version) is not int
                or bound_version != location_version
                or bound_hash != structure_sha256
            ):
                affected.append({
                    "episode_id": episode_id,
                    "shot_id": shot_id,
                    "version": shot.version,
                    "scope": "location_structure",
                })
                episode_ids.add(episode_id)
                prior_hashes.add(bound_hash)
    if not affected:
        return None

    plan = {
        "cascade_id": uuid.uuid4().hex,
        "entity_type": "LocationStructure",
        "before": {
            "location_id": location_id,
            "location_version": location_version,
            "prior_structure_sha256s": sorted(prior_hashes),
        },
        "after": {
            "location_id": location_id,
            "location_version": location_version,
            "build_run_id": build_run_id,
            "blend_path": structure_blend_path,
            "structure_sha256": structure_sha256,
        },
        "expected_version": location_token,
        "episode_ids": sorted(episode_ids),
        "affected": sorted(affected, key=lambda row: (row["episode_id"], row["shot_id"], row["version"])),
    }
    try:
        store.record_cascade(plan)
    except Exception as exc:
        cause = exc.__cause__ or exc
        raise JobError(
            JobErrorKind.CORRUPT_ARTIFACT,
            f"Location structure cascade {plan['cascade_id']} could not be journaled before build receipt: {cause}",
            cause=cause,
        ) from exc
    return plan["cascade_id"]


def execute_location_structure_invalidation(
    store: ProjectStore,
    cascade_id: str,
) -> tuple[str, ...]:
    """Roll a prepared LocationStructure cascade forward under the same command lock."""
    plans = validated_cascades(store)
    plan = next((item for item in plans if item["cascade_id"] == cascade_id), None)
    if plan is None or plan["entity_type"] != "LocationStructure":
        raise JobError(JobErrorKind.INVALID_MANIFEST, f"unknown Location structure cascade {cascade_id!r}")
    if cascade_id not in {item["cascade_id"] for item in store.cascades(pending_only=True)}:
        return ()
    return _roll_forward(store, plan)


def _roll_forward(store: ProjectStore, plan: dict[str, Any]) -> tuple[str, ...]:
    phase = "gate revocation"
    revoked: list[str] = []
    upstream_committed = False
    affected_ids: list[str] = []
    try:
        _revoke_gates(store, plan, revoked)
        phase = "upstream commit"
        upstream_committed = (
            False if plan["entity_type"] in {"LocationStructure", "MasterInvalidation"}
            else _commit_upstream(store, plan)
        )
        phase = "Shot staleness"
        _stale_affected(store, plan, affected_ids)
        phase = "completion marker"
        store.complete_cascade(plan["cascade_id"])
        return tuple(affected_ids)
    except VersionConflict as exc:
        progress = (
            f"phase={phase}, gates revoked={list(revoked)}, "
            f"upstream newly committed={upstream_committed}, shots newly marked={list(affected_ids)}"
        )
        conflict_message = (
            f"cascade {plan['cascade_id']} remains pending ({progress}); "
            f"resolve conflict and resume_invalidations(store); cause: {exc}"
        )
        exc.args = (conflict_message,)
        raise
    except Exception as exc:
        progress = (
            f"phase={phase}, gates revoked={list(revoked)}, "
            f"upstream newly committed={upstream_committed}, shots newly marked={list(affected_ids)}"
        )
        raise JobError(
            JobErrorKind.INTERNAL,
            f"cascade {plan['cascade_id']} remains pending ({progress}); "
            f"retry resume_invalidations(store); cause: {exc}", cause=exc,
        ) from exc


def resume_invalidations(store: ProjectStore) -> tuple[str, ...]:
    """Roll all pending cascade plans forward under the shared service command lock."""
    with store.command():
        validated_by_id = {
            plan["cascade_id"]: plan for plan in validated_cascades(store)
        }
        pending_ids = tuple(
            plan["cascade_id"] for plan in store.cascades(pending_only=True)
        )
        plans = tuple(validated_by_id[cascade_id] for cascade_id in pending_ids)
        for plan in plans:
            for episode_id in plan["episode_ids"]:
                try:
                    store.load(Episode, episode_id)
                except Exception as exc:
                    raise JobError(JobErrorKind.INVALID_MANIFEST,
                                   f"cascade {plan['cascade_id']} references invalid Episode {episode_id}; cause: {exc}",
                                   cause=exc) from exc
            _roll_forward(store, plan)
        return tuple(plan["cascade_id"] for plan in plans)


def _revise(store: ProjectStore, revised: VersionedEntity, expected_version: int,
            episode_ids: Iterable[str] = ()) -> tuple[str, ...]:
    _pending_error(store)
    before, token = store.validate_revision(revised, expected_version=expected_version)
    shots = _shots(store, set(episode_ids) | ({revised.episode_id} if isinstance(revised, Script) else set()))
    ids = [revised.episode_id] if isinstance(revised, Shot) else []
    plan = _plan(store, before, revised, token, shots, set(episode_ids) | set(ids))
    try:
        store.record_cascade(plan)
    except Exception as exc:
        cause = exc.__cause__ or exc
        mapped = JobError.from_exception(cause)
        mapped.message = (
            f"cascade {plan['cascade_id']} plan persistence failed; if the plan exists, "
            f"call resume_invalidations(store); cause: {cause}"
        )
        mapped.args = (mapped.message,)
        mapped.__cause__ = cause
        raise mapped from exc
    return _roll_forward(store, plan)


def _revise_script_locked(
    store: ProjectStore,
    revised: Script,
    *,
    expected_version: int,
    ffmpeg_exe: Path | str = "ffmpeg",
) -> ScriptRevisionResult:
    _pending_error(store)
    store.validate_revision(revised, expected_version=expected_version)
    revised = store.validate_entity_payload(revised)
    _preflight_cut_format_change(
        store,
        revised.episode_id,
        script_override=revised,
        ffmpeg_exe=ffmpeg_exe,
    )
    invalidated = _revise(store, revised, expected_version)
    return ScriptRevisionResult(invalidated, revised)


def revise_script(
    store: ProjectStore,
    revised: Script,
    *,
    expected_version: int,
    ffmpeg_exe: Path | str = "ffmpeg",
) -> tuple[str, ...]:
    with store.command():
        return tuple(
            _revise_script_locked(
                store,
                revised,
                expected_version=expected_version,
                ffmpeg_exe=ffmpeg_exe,
            )
        )


def revise_script_fields(
    store: ProjectStore,
    episode_id: str,
    script_id: str,
    *,
    changes: Mapping[str, Any],
    expected_version: int,
    ffmpeg_exe: Path | str = "ffmpeg",
) -> ScriptRevisionResult:
    """Merge partial field changes onto the named head Script after CAS on expected_version."""
    if not isinstance(changes, Mapping):
        raise PatchRequestError("changes must be a JSON object")
    if not changes:
        raise PatchRequestError("changes must not be empty")
    with store.command():
        _pending_error(store)
        store.load(Episode, episode_id)
        head, token = store.load_with_version(Script, script_id, episode_id=episode_id)
        if token != expected_version:
            raise VersionConflict(
                f"episodes/{episode_id}/scripts/{script_id}",
                expected_version,
                token,
                head,
            )
        revised = merge_entity_patch(
            head,
            changes,
            refused_keys=SCRIPT_SERVER_MANAGED_KEYS,
            fixed_fields={**head.next_version(), "approval_review_id": None},
            entity_label="Script",
        )
        return _revise_script_locked(
            store,
            revised,
            expected_version=expected_version,
            ffmpeg_exe=ffmpeg_exe,
        )


def revise_location(store: ProjectStore, revised: Location, *, expected_version: int) -> tuple[str, ...]:
    with store.command():
        _pending_error(store)
        current = store.load(Location, revised.location_id)
        if (
            current.owner_script_id != revised.owner_script_id
            or current.owner_episode_id != revised.owner_episode_id
        ):
            raise JobError(
                JobErrorKind.INVALID_MANIFEST,
                "Location Script and Episode ownership is immutable; create a new Location or reuse the "
                "existing Location explicitly from another Script",
            )
        store.validate_revision(revised, expected_version=expected_version)
        revised = store.validate_entity_payload(revised)
        _validate_location_assets(store, revised)
        return _revise(store, revised, expected_version, store.episode_directories())


def revise_location_fields(
    store: ProjectStore,
    location_id: str,
    *,
    changes: Mapping[str, Any],
    expected_version: int,
) -> LocationRevisionResult:
    """Merge partial field changes onto the head Location after CAS on expected_version."""
    if not isinstance(changes, Mapping):
        raise PatchRequestError("changes must be a JSON object")
    if not changes:
        raise PatchRequestError("changes must not be empty")
    with store.command():
        _pending_error(store)
        head, token = store.load_with_version(Location, location_id)
        if token != expected_version:
            raise VersionConflict(
                f"locations/{location_id}",
                expected_version,
                token,
                head,
            )
        revised = merge_entity_patch(
            head,
            changes,
            refused_keys=LOCATION_SERVER_MANAGED_KEYS,
            fixed_fields=head.next_version(),
            entity_label="Location",
        )
        store.validate_revision(revised, expected_version=expected_version)
        revised = store.validate_entity_payload(revised)
        _validate_location_assets(store, revised)
        invalidated = _revise(store, revised, expected_version, store.episode_directories())
        return LocationRevisionResult(invalidated, revised)


def _validate_location_assets(store: ProjectStore, location: Location) -> None:
    """Verify every registered file bound to this Location, including structure inputs."""
    from orchestrator.service.props import validate_surface_detail

    for asset_id in location.structure_asset_ids:
        asset = store.load(Asset, asset_id)
        if asset.type in {"model", "geometry", "mesh"}:
            store.verify_asset(asset_id, usage="geometry")
        elif asset.type == "texture":
            store.verify_asset(asset_id, usage="texture")
        elif asset.type == "hdri":
            store.verify_asset(asset_id, usage="environment")
        else:
            raise JobError(
                JobErrorKind.INVALID_MANIFEST,
                f"Location structure Asset {asset_id!r} has unsupported type {asset.type!r}; "
                "structure scripts may read only registered models, textures, and HDRIs",
            )

    for placement in location.placements:
        asset = store.verify_asset(placement.asset_id, usage="geometry")
        if asset.type not in {"model", "geometry", "mesh"}:
            raise JobError(
                JobErrorKind.INVALID_MANIFEST,
                f"Location geometry binding {placement.asset_id!r} has wrong type {asset.type!r}",
            )
        if placement.surface_detail is not None:
            validate_surface_detail(store, placement.surface_detail)

    for textures in location.material_overrides.values():
        for asset_id in textures.maps.values():
            asset = store.verify_asset(asset_id, usage="texture")
            if asset.type != "texture":
                raise JobError(
                    JobErrorKind.INVALID_MANIFEST,
                    f"Location map binding {asset_id!r} has wrong type {asset.type!r}",
                )

    if location.environment is not None:
        asset = store.verify_asset(location.environment.asset_id, usage="environment")
        if asset.type != "hdri":
            raise JobError(
                JobErrorKind.INVALID_MANIFEST,
                f"Location environment {asset.asset_id!r} has wrong type {asset.type!r}",
            )

def _revise_camera_profile_locked(
    store: ProjectStore,
    revised: CameraProfile,
    *,
    expected_version: int,
    ffmpeg_exe: Path | str = "ffmpeg",
) -> CameraProfileRevisionResult:
    _pending_error(store)
    store.validate_revision(revised, expected_version=expected_version)
    head = store.load(CameraProfile, revised.camera_id)
    # Keep the semantics marker server-managed. Legacy profiles retain their fixed
    # master defaults for label-only and post-only edits; the first real rebuild edit
    # upgrades them and the normal dependency cascade stales the shots using that profile.
    revised = revised.model_copy(update={
        "render_semantics_version": head.render_semantics_version,
    })
    if (
        head.render_semantics_version == 1
        and diff_camera_profile(head, revised).requires_rebuild
    ):
        revised = revised.model_copy(update={"render_semantics_version": 2})
    # validate_revision checks a model_copy payload, but returns only the head and
    # token. Revalidate into a typed instance before reading nested overlay fields.
    revised = store.validate_entity_payload(revised)
    overlay_fit = _camera_profile_overlay_fit(store, revised, ffmpeg_exe=ffmpeg_exe)
    invalidated = _revise(store, revised, expected_version, store.episode_directories())
    return CameraProfileRevisionResult(invalidated, overlay_fit, revised)


def revise_camera_profile(
    store: ProjectStore, revised: CameraProfile, *, expected_version: int,
    ffmpeg_exe: Path | str = "ffmpeg",
) -> CameraProfileRevisionResult:
    with store.command():
        return _revise_camera_profile_locked(
            store, revised, expected_version=expected_version, ffmpeg_exe=ffmpeg_exe,
        )


def revise_camera_profile_fields(
    store: ProjectStore,
    camera_id: str,
    *,
    changes: Mapping[str, Any],
    expected_version: int,
    ffmpeg_exe: Path | str = "ffmpeg",
) -> CameraProfileRevisionResult:
    """Merge partial field changes onto the head CameraProfile after CAS on expected_version."""
    if not isinstance(changes, Mapping):
        raise CameraProfileRequestError("changes must be a JSON object")
    if not changes:
        raise CameraProfileRequestError("changes must not be empty")
    with store.command():
        _pending_error(store)
        head, token = store.load_with_version(CameraProfile, camera_id)
        if token != expected_version:
            raise VersionConflict(
                f"camera_profiles/{camera_id}", expected_version, token, head,
            )
        revised = merge_camera_profile_patch(
            head,
            changes,
            allow_profile_name=True,
            fixed_fields=head.next_version(),
        )
        return _revise_camera_profile_locked(
            store, revised, expected_version=expected_version, ffmpeg_exe=ffmpeg_exe,
        )


def _revise_shot_locked(
    store: ProjectStore,
    revised: Shot,
    *,
    expected_version: int,
    ffmpeg_exe: Path | str = "ffmpeg",
    preflight_cut_format: bool = True,
) -> Shot:
    _pending_error(store)
    store.validate_revision(revised, expected_version=expected_version)
    revised = store.validate_entity_payload(revised)
    if preflight_cut_format:
        _preflight_cut_format_change(
            store,
            revised.episode_id,
            shot_overrides={revised.shot_id: revised},
            ffmpeg_exe=ffmpeg_exe,
        )
    _revise(store, revised, expected_version, [revised.episode_id])
    return revised


def _revise_shot_impl(
    store: ProjectStore,
    revised: Shot,
    *,
    expected_version: int,
    ffmpeg_exe: Path | str = "ffmpeg",
    preflight_cut_format: bool = True,
) -> Shot:
    with store.command():
        return _revise_shot_locked(
            store,
            revised,
            expected_version=expected_version,
            ffmpeg_exe=ffmpeg_exe,
            preflight_cut_format=preflight_cut_format,
        )


def revise_shot(
    store: ProjectStore,
    revised: Shot,
    *,
    expected_version: int,
    ffmpeg_exe: Path | str = "ffmpeg",
) -> Shot:
    return _revise_shot_impl(
        store,
        revised,
        expected_version=expected_version,
        ffmpeg_exe=ffmpeg_exe,
        preflight_cut_format=True,
    )


def revise_shot_fields(
    store: ProjectStore,
    episode_id: str,
    shot_id: str,
    *,
    changes: Mapping[str, Any],
    expected_version: int,
    ffmpeg_exe: Path | str = "ffmpeg",
) -> Shot:
    """Merge partial field changes onto the head Shot after CAS on expected_version."""
    if not isinstance(changes, Mapping):
        raise PatchRequestError("changes must be a JSON object")
    if not changes:
        raise PatchRequestError("changes must not be empty")
    with store.command():
        _pending_error(store)
        head, token = store.load_with_version(Shot, shot_id, episode_id=episode_id)
        if token != expected_version:
            raise VersionConflict(
                f"episodes/{episode_id}/shots/{shot_id}",
                expected_version,
                token,
                head,
            )
        revised = merge_entity_patch(
            head,
            changes,
            refused_keys=SHOT_SERVER_MANAGED_KEYS,
            fixed_fields={
                **head.next_version(),
                "status": ShotStatus.DRAFT,
                "approval_review_id": None,
            },
            entity_label="Shot",
        )
        return _revise_shot_locked(
            store,
            revised,
            expected_version=expected_version,
            ffmpeg_exe=ffmpeg_exe,
            preflight_cut_format=True,
        )


def _measured_dvr_2005_defaults() -> tuple[CameraProfile, PostProfile]:
    """Materialize the packaged measured DVR profile without rebuilding its values."""
    measured_data = files("orchestrator.service").joinpath("data")
    profile_bytes = measured_data.joinpath("post_profile.json").read_bytes()
    results_bytes = measured_data.joinpath("results_dvr-2005.json").read_bytes()
    measured = json.loads(profile_bytes)
    results = json.loads(results_bytes)
    if measured.get("profile_id") != "dvr-2005":
        raise ValueError(f"measured dvr-2005 profile id mismatch: {measured.get('profile_id')!r}")

    schedule = [ArtifactScheduleEntry.model_validate(item)
                for item in measured["artifact_schedule"]]
    stages: list[PostStage] = []
    overlay: PostProfileOverlay | None = None
    for source in measured["stages"]:
        params = dict(source.get("params", {}))
        if "from_schedule" in source:
            params["from_schedule"] = source["from_schedule"]
        is_overlay = source["filter"] == "drawtext"
        if is_overlay:
            overlay = PostProfileOverlay.model_validate({
                **params,
                "placement": "in_recording",
                "font_relative": "assets/fonts/overlay.ttf",
            })
        stages.append(PostStage(
            name=source["name"],
            filter=source["filter"],
            params=params,
            seed_source="shot_degrade_seed" if source.get("seeded") is True else None,
            composite_stage="in_recording" if is_overlay else None,
        ))

    encode = PostProfileEncode.model_validate({
        key: value for key, value in measured["encode"].items() if key != "codec"
    })
    profile_digest = hashlib.sha256(profile_bytes).hexdigest()
    results_digest = hashlib.sha256(results_bytes).hexdigest()
    provenance = (
        "Measured 2026-11-03 in spikes/01_postprofile_determinism: "
        f"post_profile.json sha256={profile_digest}; "
        f"results_dvr-2005.json sha256={results_digest}. The project-local dvr-2005 "
        "CameraProfile mirrors the measured post-only codec, dimensions, display ratio, "
        "frame rate and schedule. Its rebuild-triggering camera optics, placement and "
        "lighting are not measured by spike 01 and retain CameraProfile's declared "
        "domain defaults."
    )
    post_profile = PostProfile(
        name=measured["profile_id"],
        semver=measured["profile_version"],
        stages=stages,
        pinned_binaries={"ffmpeg": normalize_ffmpeg_identity(results["ffmpeg_full_identity"])},
        filter_graph_hash=results["filter_graph_hash"],
        overlay=overlay,
        encode=encode,
        provenance=provenance,
    )
    camera_profile = CameraProfile(
        camera_id=measured["profile_id"],
        profile_name=measured["profile_id"],
        camera_mode="cctv",
        field_of_view_mm=12.0,
        codec=measured["encode"]["codec"],
        storage_resolution=tuple(measured["storage_resolution"]),
        display_aspect_ratio=measured["display_aspect_ratio"],
        fps=measured["output_fps"],
        frame_drop_schedule=schedule,
    )
    return camera_profile, post_profile


def _unmeasured_low_light_bw_defaults(*, ffmpeg_identity: str) -> tuple[CameraProfile, PostProfile]:
    """Build the §4.2 Low-light B&W pair with every unmeasured choice called out."""
    profile_id = "low-light-bw"
    camera_id = "CAM 03"
    clock_epoch = 1131984000
    output_fps = 10
    storage_resolution = (352, 288)
    sample_aspect_ratio = "12/11"

    overlay = PostProfileOverlay(
        camera_id=camera_id,
        clock_epoch=clock_epoch,
        fontsize=16,
        font_relative="assets/fonts/overlay.ttf",
        x=8,
        y="h-24",
        placement="in_recording",
        indicator=PostProfileOverlayIndicator(
            kind="battery_rec",
            fontsize=12,
            x=8,
            y=8,
            placement="in_recording",
        ),
    )
    stages = [
        PostStage(name="resample", filter="scale",
                  params={"w": storage_resolution[0], "h": storage_resolution[1], "flags": "bicubic"}),
        PostStage(name="decimate", filter="fps", params={"fps": output_fps}),
        PostStage(name="restructure", filter="select", params={"from_schedule": "drop+freeze"}),
        PostStage(name="clock_timebase", filter="setpts", params={"from_schedule": "clock"}),
        PostStage(
            name="overlay_clock",
            filter="drawtext",
            params={
                "element": "clock",
                "camera_id": camera_id,
                "clock_epoch": clock_epoch,
                "fontsize": overlay.fontsize,
                "x": overlay.x,
                "y": overlay.y,
            },
            composite_stage="in_recording",
        ),
        PostStage(
            name="overlay_battery_rec",
            filter="drawtext",
            params={"element": "battery_rec"},
            composite_stage="in_recording",
        ),
        PostStage(name="output_timebase", filter="setpts",
                  params={"timebase": "1/output_fps", "pts": "N"}),
        PostStage(name="shadow_noise", filter="noise", params={"alls": 24, "allf": "t+u"},
                  seed_source="shot_degrade_seed"),
        PostStage(name="set_sar", filter="setsar", params={"sar": sample_aspect_ratio}),
    ]
    encode = PostProfileEncode(
        preset="medium", crf=30, pix_fmt="yuv420p", threads=1,
    )
    post_profile = PostProfile(
        name=profile_id,
        semver="0.1.0",
        stages=stages,
        pinned_binaries={"ffmpeg": ffmpeg_identity},
        overlay=overlay,
        encode=encode,
        provenance=(
            "Built from PRD §4.2: 352x288 storage, 4:3 display, 8-12 fps, monochrome night, "
            "strong shadow noise, and clipped infrared-like highlights only if justified. "
            "UNMEASURED PLACEHOLDER values: noise alls=24; scale flags=bicubic and noise "
            "allf=t+u (inherited from the measured DVR chain but unmeasured for this profile); "
            "profile semver=0.1.0; encode preset=medium, crf=30, pix_fmt=yuv420p, threads=1; "
            "overlay camera_id=CAM 03, clock_epoch=1131984000, clock fontsize=16 at (8,h-24), "
            "and battery/REC fontsize=12 at (8,8), with display text 'REC [||||]'. The paired "
            "CameraProfile carries storage_resolution=(352,288), display_aspect_ratio='4:3' "
            "(SAR 12/11), fps=10.0, codec='libx264', and empty frame_drop_schedule. "
            "The overlay font path is the existing project-local assets/fonts/overlay.ttf "
            "convention. Drawtext styling fontcolor=white, box=1, boxcolor=black@0.4 is "
            "inherited and unmeasured for this profile. The font file must be supplied "
            "project-locally. Rebuild-triggering optics and practical lighting inherit "
            "CameraProfile domain defaults and are UNMEASURED PLACEHOLDERS: "
            "field_of_view_mm=12 (CCTV starter lens), barrel_distortion=0, exposure_ev=0, "
            "practical_light_color_k=3200, practical_light_intensity=1.0; the CameraProfile "
            "zero/empty post-only defaults are also UNMEASURED PLACEHOLDERS and do not "
            "override the PostProfile stage chain. No highlight clipping is enabled by default. "
            "The FFmpeg executable identity is the machine measurement recorded by spike 01; "
            "no profile-specific visual or encoding result has been measured."
        ),
    )
    camera_profile = CameraProfile(
        camera_id=profile_id,
        profile_name=profile_id,
        camera_mode="cctv",
        field_of_view_mm=12.0,
        monochrome_night=True,
        codec="libx264",
        storage_resolution=storage_resolution,
        display_aspect_ratio="4:3",
        fps=float(output_fps),
    )
    return camera_profile, post_profile


def _unmeasured_consumer_2002_defaults(*, ffmpeg_identity: str) -> tuple[CameraProfile, PostProfile]:
    """Build the §4.2 Consumer-2002 pair with every unmeasured choice identified."""
    profile_id = "consumer-2002"
    output_fps = 30
    storage_resolution = (640, 480)
    noise_strength = 24

    stages = [
        PostStage(name="resample", filter="scale",
                  params={"w": storage_resolution[0], "h": storage_resolution[1], "flags": "bicubic"}),
        PostStage(name="decimate", filter="fps", params={"fps": output_fps}),
        PostStage(name="restructure", filter="select", params={"from_schedule": "drop+freeze"}),
        PostStage(name="clock_timebase", filter="setpts", params={"from_schedule": "clock"}),
        PostStage(name="output_timebase", filter="setpts",
                  params={"timebase": "1/output_fps", "pts": "N"}),
        PostStage(name="sensor_noise", filter="noise",
                  params={"alls": noise_strength, "allf": "t+u"},
                  seed_source="shot_degrade_seed"),
    ]
    encode = PostProfileEncode(
        preset="medium", crf=30, pix_fmt="yuv420p", threads=1,
    )
    post_profile = PostProfile(
        name=profile_id,
        semver="0.1.0",
        stages=stages,
        pinned_binaries={"ffmpeg": ffmpeg_identity},
        overlay=None,
        encode=encode,
        provenance=(
            "Built from PRD §4.2: Handheld consumer camcorder, 640x480 storage, "
            "4:3 display, 15-30 fps, autofocus hunting, rolling movement, and sensor noise; "
            "this profile is rebuild-triggering. The spec supplies the resolution, display "
            "ratio, frame-rate range, intended handheld mode, and no default timestamp. "
            "UNMEASURED PLACEHOLDER values: sensor_noise alls=24 and allf=t+u; scale "
            "flags=bicubic; semver=0.1.0; encode preset=medium, crf=30, pix_fmt=yuv420p, "
            "threads=1. The paired CameraProfile carries storage_resolution=(640,480), "
            "display_aspect_ratio='4:3' (square-pixel SAR 1/1), fps=30.0 (integer selected "
            "from the specified range), codec='libx264', and empty frame_drop_schedule. "
            "The profile has no burned-in overlay: overlay=None and no drawtext stage. "
            "analog_artifacts remains empty/off. "
            "The FFmpeg identity is the machine pin measured by spike 01, not a "
            "Consumer-2002 behavior measurement. CameraProfile's rebuild-triggering "
            "optics and lighting retain unmeasured domain defaults: field_of_view_mm=35, "
            "barrel_distortion=0, exposure_ev=0, practical_light_color_k=3200, "
            "practical_light_intensity=1.0, camera_position=None, depth_of_field=None, "
            "and monochrome_night=False. Its post-only bitrate_kbps=None, "
            "noise_model={}, chroma_smearing=0, block_artifacts=0, sharpening=0, "
            "grade_white_balance={}, overlay_model={}, and decimation_pattern=None are "
            "inherited/empty defaults and are also UNMEASURED PLACEHOLDERS. "
            "camera_mode='non_cctv' enables deterministic, profile-derived camera sway; "
            "camera_mount='handheld' remains descriptive and does not drive motion. "
            "Motion bounds: maximum positional drift=0.025 m, yaw=±0.35 degrees, "
            "pitch=±0.25 degrees, keyframe interval=2.0-4.0 seconds. "
            "These deliberately small bounds represent a standing operator and have not "
            "been measured against reference footage. "
            "No profile-specific image, motion, noise, or encoding result has been measured."
        ),
    )
    camera_profile = CameraProfile(
        camera_id=profile_id,
        profile_name=profile_id,
        camera_mode="non_cctv",
        camera_mount="handheld",
        codec="libx264",
        storage_resolution=storage_resolution,
        display_aspect_ratio="4:3",
        fps=float(output_fps),
    )
    return camera_profile, post_profile


def _default_overlay_font_payload() -> tuple[bytes, bytes]:
    font_bytes = DEFAULT_OVERLAY_FONT_PATH.read_bytes()
    digest = hashlib.sha256(font_bytes).hexdigest()
    if digest != DEFAULT_OVERLAY_FONT_SHA256:
        raise ValueError(
            "bundled DejaVu Sans Mono failed its pinned SHA-256 check: "
            f"expected {DEFAULT_OVERLAY_FONT_SHA256}, got {digest}"
        )
    return font_bytes, DEFAULT_OVERLAY_FONT_LICENSE_PATH.read_bytes()


def _write_default_overlay_font(store: ProjectStore, font_bytes: bytes, license_bytes: bytes) -> dict[str, Any]:
    root = store._root
    files = (
        (DEFAULT_OVERLAY_FONT_RELATIVE, font_bytes),
        (DEFAULT_OVERLAY_FONT_PROJECT_LICENSE, license_bytes),
    )
    missing_files: list[tuple[str, bytes]] = []
    for relative, data in files:
        path = root.resolve(relative)
        expected_sha256 = hashlib.sha256(data).hexdigest()
        if path.exists():
            existing_bytes = root.read_bytes(relative)
            existing_sha256 = hashlib.sha256(existing_bytes).hexdigest()
            if existing_sha256 != expected_sha256 or existing_bytes != data:
                raise DefaultOverlayFontConflict(
                    relative,
                    existing_sha256=existing_sha256,
                    expected_sha256=expected_sha256,
                )
        else:
            missing_files.append((relative, data))

    if not missing_files:
        return {
            "font_relative": DEFAULT_OVERLAY_FONT_RELATIVE,
            "font_sha256": DEFAULT_OVERLAY_FONT_SHA256,
            "license_relative": DEFAULT_OVERLAY_FONT_PROJECT_LICENSE,
            "already_installed": True,
            "message": (
                f"Default overlay font is already installed at {DEFAULT_OVERLAY_FONT_RELATIVE} "
                "(matches pinned SHA-256). Set PostProfile.overlay.font_relative to this path."
            ),
        }

    root.make_dir("assets/fonts")
    for relative, data in missing_files:
        expected_sha256 = hashlib.sha256(data).hexdigest()

        def write_exclusive(target: Path, payload: bytes = data) -> None:
            with target.open("xb") as stream:
                stream.write(payload)

        try:
            root.write_with(relative, write_exclusive)
        except FileExistsError as exc:
            existing_bytes = root.read_bytes(relative)
            existing_sha256 = hashlib.sha256(existing_bytes).hexdigest()
            if existing_sha256 != expected_sha256 or existing_bytes != data:
                raise DefaultOverlayFontConflict(
                    relative,
                    existing_sha256=existing_sha256,
                    expected_sha256=expected_sha256,
                ) from exc

    installed_font = root.read_bytes(DEFAULT_OVERLAY_FONT_RELATIVE)
    installed_license = root.read_bytes(DEFAULT_OVERLAY_FONT_PROJECT_LICENSE)
    digest = hashlib.sha256(installed_font).hexdigest()
    if digest != DEFAULT_OVERLAY_FONT_SHA256:
        raise ValueError(
            f"installed overlay font failed its pinned SHA-256 check: expected "
            f"{DEFAULT_OVERLAY_FONT_SHA256}, got {digest}"
        )
    if installed_license != license_bytes:
        raise ValueError("installed DejaVu Sans Mono licence does not match the bundled licence")
    return {
        "font_relative": DEFAULT_OVERLAY_FONT_RELATIVE,
        "font_sha256": digest,
        "license_relative": DEFAULT_OVERLAY_FONT_PROJECT_LICENSE,
        "already_installed": False,
        "message": (
            f"Installed default overlay font at {DEFAULT_OVERLAY_FONT_RELATIVE}. "
            "Set PostProfile.overlay.font_relative to this path."
        ),
    }


def install_default_overlay_font(store: ProjectStore) -> dict[str, Any]:
    """Install the pinned default font into an existing project (idempotent when identical)."""
    font_bytes, license_bytes = _default_overlay_font_payload()
    with store.command():
        store.load(Project)
        return _write_default_overlay_font(store, font_bytes, license_bytes)


def create_project(store: ProjectStore, project: Project) -> Project:
    """Create a project with the three starter camera/post profiles (consumer-2002, dvr-2005, low-light-bw)."""
    font_bytes, license_bytes = _default_overlay_font_payload()
    camera_profile, post_profile = _measured_dvr_2005_defaults()
    low_light_camera, low_light_post = _unmeasured_low_light_bw_defaults(
        ffmpeg_identity=post_profile.pinned_binaries["ffmpeg"],
    )
    consumer_camera, consumer_post = _unmeasured_consumer_2002_defaults(
        ffmpeg_identity=post_profile.pinned_binaries["ffmpeg"],
    )
    with store.command():
        project = store.validate_entity_payload(project)
        store.save(project, expected_version=0)
        store.create(camera_profile)
        store.save(post_profile, expected_version=0)
        store.create(low_light_camera)
        store.save(low_light_post, expected_version=0)
        store.create(consumer_camera)
        store.save(consumer_post, expected_version=0)
        _write_default_overlay_font(store, font_bytes, license_bytes)
        return project


def _create_camera_profile_locked(
    store: ProjectStore,
    profile: CameraProfile,
    *,
    ffmpeg_exe: Path | str = "ffmpeg",
) -> CameraProfileCreationResult:
    profile = store.validate_entity_payload(profile)
    store.load(Project)
    overlay_fit = _camera_profile_overlay_fit(store, profile, ffmpeg_exe=ffmpeg_exe)
    store.create(profile)
    return CameraProfileCreationResult(profile, overlay_fit)


def create_camera_profile(
    store: ProjectStore, profile: CameraProfile, *, ffmpeg_exe: Path | str = "ffmpeg",
) -> CameraProfileCreationResult:
    """Persist a CameraProfile after checking any currently decidable overlay fits."""
    with store.command():
        return _create_camera_profile_locked(store, profile, ffmpeg_exe=ffmpeg_exe)


def create_camera_profile_from_base(
    store: ProjectStore,
    camera_id: str,
    *,
    profile_name: str,
    based_on: str | None = None,
    overrides: Mapping[str, Any] | None = None,
    ffmpeg_exe: Path | str = "ffmpeg",
) -> CameraProfileCreationResult:
    """Create a version-1 CameraProfile from based_on (or the model defaults) plus overrides."""
    if not isinstance(profile_name, str) or not profile_name.strip():
        raise CameraProfileRequestError("profile_name must be a non-empty string")
    patch: Mapping[str, Any] = {} if overrides is None else overrides
    with store.command():
        store.load(Project)
        if based_on is None:
            if not isinstance(patch, Mapping):
                raise CameraProfileRequestError("patch must be a JSON object")
            if patch.get("camera_mode") is None:
                raise CameraProfileRequestError(
                    "overrides.camera_mode is required when based_on is omitted: choose 'cctv' "
                    "or 'non_cctv'"
                )
            base = CameraProfile(
                camera_id=camera_id, profile_name=profile_name, camera_mode=patch["camera_mode"],
            )
        else:
            base = store.load(CameraProfile, based_on)
        profile = merge_camera_profile_patch(
            base,
            patch,
            allow_profile_name=False,
            fixed_fields={
                "schema_version": CAMERA_PROFILE_SCHEMA_VERSION,
                "camera_id": camera_id,
                "profile_name": profile_name,
                "version": 1,
                "supersedes": None,
                "render_semantics_version": 2,
            },
        )
        return _create_camera_profile_locked(store, profile, ffmpeg_exe=ffmpeg_exe)


def create_location(
    store: ProjectStore,
    location: Location,
    *,
    owned_by_script: tuple[str, str] | None = None,
) -> Location:
    """Create one standalone or Script-owned Location at content version 1."""
    with store.command():
        location = store.validate_entity_payload(location)
        store.load(Project)
        if owned_by_script is None:
            if location.owner_script_id is not None or location.owner_episode_id is not None:
                raise JobError(
                    JobErrorKind.INVALID_MANIFEST,
                    "Location ownership is server-managed; standalone Locations must have no Script or Episode owner",
                )
        else:
            script_id, episode_id = owned_by_script
            script = store.load(Script, script_id, episode_id=episode_id)
            if (
                location.owner_script_id != script.script_id
                or location.owner_episode_id != script.episode_id
            ):
                raise JobError(
                    JobErrorKind.INVALID_MANIFEST,
                    "Script-owned Location owner_script_id and owner_episode_id must match the deriving Script and Episode",
                )
        _validate_location_assets(store, location)
        store.create(location)
        return location

def create_post_profile(store: ProjectStore, profile: PostProfile) -> PostProfile:
    """Persist a new agent-authored PostProfile without overwriting an existing one."""
    from orchestrator.service.compose import validate_authored_postprofile

    with store.command():
        profile = store.validate_entity_payload(profile)
        validate_authored_postprofile(profile)
        store.load(Project)
        store.save(profile, expected_version=0)
        return profile


def create_episode(
    store: ProjectStore,
    episode: Episode,
    *,
    ffmpeg_exe: Path | str = "ffmpeg",
) -> Episode:
    """Persist a new Episode under the service command boundary."""
    with store.command():
        episode = store.validate_entity_payload(episode)
        store.load(Project, episode.project_id)
        try:
            current, actual = store.load_with_version(Episode, episode.episode_id)
        except RecordNotFound:
            pass
        else:
            raise VersionConflict(
                f"episodes/{episode.episode_id}/episode.json", 0, actual, current,
            )
        if episode.shot_ids:
            _preflight_cut_format_change(
                store,
                episode.episode_id,
                episode_override=episode,
                ffmpeg_exe=ffmpeg_exe,
            )
        store.save(episode, expected_version=0)
        return episode


def draft_script(
    store: ProjectStore,
    script: Script,
    *,
    ffmpeg_exe: Path | str = "ffmpeg",
) -> Script:
    """Persist an agent-authored Script at version 1 without invalidating anything."""
    with store.command():
        script = store.validate_entity_payload(script)
        store.load(Episode, script.episode_id)
        if script.version != 1 or script.supersedes is not None:
            raise JobError(
                JobErrorKind.INVALID_MANIFEST,
                "a new record must be version 1 with no `supersedes`",
            )
        if script.approval_review_id is not None:
            raise JobError(
                JobErrorKind.INVALID_MANIFEST,
                "`approval_review_id` may not be set on creation; approval is set only by the approval service",
            )
        if store.versions(Script, script.script_id, episode_id=script.episode_id):
            current, token = store.load_with_version(
                Script, script.script_id, episode_id=script.episode_id,
            )
            raise VersionConflict(
                f"episodes/{script.episode_id}/scripts/{script.script_id}", 0, token, current,
            )
        _preflight_cut_format_change(
            store,
            script.episode_id,
            script_override=script,
            ffmpeg_exe=ffmpeg_exe,
        )
        store.create(script)
        return script


def _require_unique_shot_ids(
    items: Iterable[Shot | tuple[str, str]],
    *,
    context: str = "batch",
) -> None:
    """Refuse a multi-shot batch that names the same (episode_id, shot_id) more than once."""
    seen: set[tuple[str, str]] = set()
    for item in items:
        key = (item.episode_id, item.shot_id) if isinstance(item, Shot) else item
        if key in seen:
            episode_id, shot_id = key
            raise JobError(
                JobErrorKind.INVALID_MANIFEST,
                f"{context} contains duplicate Shot {shot_id!r} for episode {episode_id!r}",
                shot_id=shot_id,
            )
        seen.add(key)


def _propose_shots_impl(
    store: ProjectStore,
    shots: list[Shot],
    *,
    ffmpeg_exe: Path | str = "ffmpeg",
    preflight_cut_format: bool = True,
) -> tuple[Shot, ...]:
    """Append a set of new draft Shots; report any writes if a set fails partway."""
    with store.command():
        validated = tuple(store.validate_entity_payload(shot) for shot in shots)
        _require_unique_shot_ids(validated, context="propose_shots")
        for shot in validated:
            if shot.version != 1 or shot.supersedes is not None:
                raise JobError(
                    JobErrorKind.INVALID_MANIFEST,
                    "a new record must be version 1 with no `supersedes`",
                    shot_id=shot.shot_id,
                )
            if shot.approval_review_id is not None:
                raise JobError(
                    JobErrorKind.INVALID_MANIFEST,
                    "`approval_review_id` may not be set on creation; approval is set only by the approval service",
                    shot_id=shot.shot_id,
                )
            if shot.status is not ShotStatus.DRAFT:
                raise JobError(
                    JobErrorKind.INVALID_MANIFEST,
                    "a new Shot must be draft",
                    shot_id=shot.shot_id,
                )
        episode_ids = {shot.episode_id for shot in validated}
        episodes: dict[str, tuple[Episode, int]] = {}
        for episode_id in sorted(episode_ids):
            episodes[episode_id] = store.load_with_version(Episode, episode_id)
        # Resolve all ordinary create conflicts before the first append. A pre-existing
        # Shot therefore keeps the normal VersionConflict/409 mapping and cannot leave
        # earlier proposals from the same request written just before the conflict.
        for shot in validated:
            if store.versions(Shot, shot.shot_id, episode_id=shot.episode_id):
                current, token = store.load_with_version(
                    Shot, shot.shot_id, episode_id=shot.episode_id,
                )
                raise VersionConflict(
                    f"episodes/{shot.episode_id}/shots/{shot.shot_id}", 0, token, current,
                )

        if preflight_cut_format:
            by_episode: dict[str, list[Shot]] = {}
            for shot in validated:
                by_episode.setdefault(shot.episode_id, []).append(shot)
            for episode_id, episode_shots in sorted(by_episode.items()):
                episode, _token = episodes[episode_id]
                simulated_shot_ids = list(episode.shot_ids)
                known_ids = set(simulated_shot_ids)
                for shot in episode_shots:
                    if shot.shot_id not in known_ids:
                        simulated_shot_ids.append(shot.shot_id)
                        known_ids.add(shot.shot_id)
                episode_override = episode.model_copy(update={"shot_ids": simulated_shot_ids})
                shot_overrides = {shot.shot_id: shot for shot in episode_shots}
                _preflight_cut_format_change(
                    store,
                    episode_id,
                    episode_override=episode_override,
                    shot_overrides=shot_overrides,
                    ffmpeg_exe=ffmpeg_exe,
                )

        def append_to_episode_manifest(proposed: Iterable[Shot]) -> None:
            additions: dict[str, list[str]] = {}
            for shot in proposed:
                additions.setdefault(shot.episode_id, []).append(shot.shot_id)
            for episode_id, shot_ids_to_add in additions.items():
                episode, token = episodes[episode_id]
                shot_ids = list(episode.shot_ids)
                known_ids = set(shot_ids)
                for shot_id in shot_ids_to_add:
                    if shot_id not in known_ids:
                        shot_ids.append(shot_id)
                        known_ids.add(shot_id)
                if shot_ids != episode.shot_ids:
                    updated = episode.model_copy(update={
                        "shot_ids": shot_ids,
                        "approved_cut_version": None,
                        "approved_cut_output_id": None,
                        "approval_review_id": None,
                    })
                    store.save(updated, expected_version=token)

        written: list[Shot] = []
        for index, shot in enumerate(validated):
            try:
                store.create(shot)
            except Exception as exc:
                pending = [f"{item.episode_id}/{item.shot_id}" for item in validated[index:]]
                completed = [f"{item.episode_id}/{item.shot_id}" for item in written]
                append_to_episode_manifest(written)
                raise ShotProposalWriteFailure(completed, pending, exc) from exc
            written.append(shot)

        append_to_episode_manifest(written)
        return tuple(written)


def propose_shots(
    store: ProjectStore,
    shots: list[Shot],
    *,
    ffmpeg_exe: Path | str = "ffmpeg",
) -> tuple[Shot, ...]:
    """Append a set of new draft Shots; report any writes if a set fails partway."""
    return _propose_shots_impl(
        store,
        shots,
        ffmpeg_exe=ffmpeg_exe,
        preflight_cut_format=True,
    )
