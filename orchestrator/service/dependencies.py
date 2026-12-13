"""Serialized, journaled dependency revisions and roll-forward recovery."""

from __future__ import annotations

import copy
import hashlib
import json
import uuid
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from orchestrator.domain.base import LEGACY_SCHEMA_VERSION, ShotStatus, VersionedEntity
from orchestrator.domain.entities import (
    ArtifactScheduleEntry,
    CAMERA_PROFILE_LEGACY_ANALOG_SCHEMA_VERSION,
    CAMERA_PROFILE_SCHEMA_VERSION,
    CameraProfile,
    Episode,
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
from orchestrator.store.json_store import ProjectStore, RecordNotFound, VersionConflict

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
_LEGACY_CAMERA_CASCADE_SCHEMAS = (LEGACY_SCHEMA_VERSION, CAMERA_PROFILE_LEGACY_ANALOG_SCHEMA_VERSION)


def _cascade_entity_payload(cls: type[VersionedEntity], payload: dict[str, Any]) -> VersionedEntity:
    """Validate a journal entity using its written schema."""
    context = None
    if cls is CameraProfile and payload.get("schema_version") in _LEGACY_CAMERA_CASCADE_SCHEMAS:
        context = {
            "legacy_camera_profile_schema": CAMERA_PROFILE_LEGACY_ANALOG_SCHEMA_VERSION,
        }
    return cls.model_validate(payload, context=context)


class CameraProfileRequestError(ValueError):
    """Invalid CameraProfile creation override or partial revision patch."""


_CAMERA_PROFILE_SERVER_MANAGED_KEYS = frozenset({
    "camera_id",
    "version",
    "supersedes",
    "schema_version",
})


def _deep_merge_json_objects(base: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    """Merge non-empty JSON objects recursively; empty objects, arrays, scalars, and null replace."""
    merged = dict(base)
    for key, value in patch.items():
        existing = merged.get(key)
        if isinstance(existing, dict) and isinstance(value, dict) and value:
            merged[key] = _deep_merge_json_objects(existing, value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def merge_camera_profile_patch(
    base: CameraProfile,
    patch: Mapping[str, Any],
    *,
    allow_profile_name: bool,
    fixed_fields: Mapping[str, Any] | None = None,
) -> CameraProfile:
    """Merge a partial field patch onto a base CameraProfile and validate the result.

    Non-empty nested JSON objects merge recursively onto the base record; an empty
    JSON object (``{}``) replaces the field with ``{}``, so it takes that model's
    defaults (off for the four top-level effect fields, on with defaults for an
    ``analog_artifacts`` group); arrays, scalars, and ``null`` replace the base
    value (``null`` switches an ``analog_artifacts`` group off).
    """
    if not isinstance(patch, Mapping):
        raise CameraProfileRequestError("patch must be a JSON object")
    refused = set(_CAMERA_PROFILE_SERVER_MANAGED_KEYS)
    if not allow_profile_name:
        refused.add("profile_name")
    forbidden_keys = sorted(str(key) for key in patch if key in refused)
    if forbidden_keys:
        names = ", ".join(forbidden_keys)
        raise CameraProfileRequestError(
            f"server-managed CameraProfile field(s) cannot be set in patch: {names}"
        )
    merged = _deep_merge_json_objects(base.model_dump(mode="json"), dict(patch))
    if fixed_fields:
        merged.update(fixed_fields)
    return CameraProfile.model_validate(merged)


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


def validated_cascades(store: ProjectStore) -> tuple[dict[str, Any], ...]:
    """Validate every journal payload before history is used as evidence."""
    plans = store.cascades()
    for plan in plans:
        entity_type = plan["entity_type"]
        cls = _ENTITY_TYPES.get(entity_type)
        if cls is None:
            raise JobError(
                JobErrorKind.INVALID_MANIFEST,
                f"cascade {plan['cascade_id']} has unknown entity type {entity_type!r}",
            )
        try:
            before = store.validate_entity_payload(_cascade_entity_payload(cls, plan["before"]))
            after = store.validate_entity_payload(_cascade_entity_payload(cls, plan["after"]))
            check_revision(before, after)
            record_id = _record_id(before)
            episode_id = getattr(before, "episode_id", None)
            stored_before, stored_token = store.load_with_version(
                cls, record_id, episode_id=episode_id, version=before.version,
            )
            if (not _same(stored_before, plan["before"])
                    or stored_token != plan["expected_version"]):
                raise ValueError("planned before payload or mutation token does not match retained history")
            # Exercise domain impact validation as well as successor validation;
            # this keeps journal payloads subject to the same accepted entity set.
            revision_impact(before, after, ())
            diff = diff_camera_profile(before, after) if isinstance(before, CameraProfile) else None
            for row in plan.get("affected", ()):
                scope = row.get("scope", "rebuild")
                if scope not in {"post", "rebuild"}:
                    raise ValueError(f"unknown cascade scope {scope!r}")
                if scope == "post" and not (
                    diff is not None and diff.post_only and not diff.requires_rebuild
                ):
                    raise ValueError("post scope requires a post-only CameraProfile revision")
        except Exception as exc:
            cause = exc.__cause__ if isinstance(exc, JobError) and exc.__cause__ is not None else exc
            raise JobError(
                JobErrorKind.INVALID_MANIFEST,
                f"cascade {plan['cascade_id']} has invalid entity payload; cause: {cause}",
                cause=cause,
            ) from exc
    return plans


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


def _camera_profile_overlay_fit(
    store: ProjectStore, camera: CameraProfile, *, ffmpeg_exe: Path | str,
) -> dict[str, Any]:
    """Check recording overlays at storage size and playback clocks at cut size."""
    from orchestrator.adapters.postprofile.overlay_fit import (
        OverlayFitError,
        has_on_playback_overlays,
        has_in_recording_overlays,
        validate_in_recording_overlays,
        validate_on_playback_overlays,
    )
    from orchestrator.service.compose import (
        compose_post_profile_spec,
        derive_postprofile_spec_for_shot,
    )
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
    try:
        default_profile = compose_post_profile_spec(store)
        cut_resolution = default_profile.storage_resolution
    except (RecordNotFound, ValueError):
        default_profile = None
        cut_resolution = None
    matching_shots = 0
    for episode_id in store.episode_directories():
        for shot_id in store.ids(Shot, episode_id=episode_id):
            shot = store.load(Shot, shot_id, episode_id=episode_id)
            if shot.camera_profile != camera.camera_id:
                continue
            matching_shots += 1
            try:
                _resolved, base, derived = derive_postprofile_spec_for_shot(
                    store, shot, profile_override=camera,
                )
            except RecordNotFound as exc:
                notes.append(
                    f"Shot {shot.shot_id!r}: overlay fit undecidable because its PostProfile "
                    f"cannot be resolved ({exc})"
                )
                continue
            if base.identity.overlay is None:
                if active_overlay_model:
                    notes.append(
                        f"Shot {shot.shot_id!r}: overlay fit undecidable because its PostProfile "
                        "has no clock overlay"
                    )
                continue
            recording_overlay = has_in_recording_overlays(derived)
            playback_overlay = has_on_playback_overlays(derived)
            if not recording_overlay and not playback_overlay:
                if active_overlay_model:
                    notes.append(
                        f"Shot {shot.shot_id!r}: overlay fit undecidable because the derived "
                        "PostProfile has no matching clock overlay stage"
                    )
                continue
            font_relative = base.identity.overlay.font_relative
            if not font_relative:
                notes.append(
                    f"Shot {shot.shot_id!r}: overlay fit undecidable because the PostProfile "
                    "has no project font path"
                )
                continue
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
                notes.append(
                    f"Shot {shot.shot_id!r}: overlay fit undecidable because project font "
                    f"{font_relative!r} could not be inspected ({exc})"
                )
                continue
            if not font_exists:
                notes.append(
                    f"Shot {shot.shot_id!r}: overlay fit undecidable because project font "
                    f"{font_relative!r} is missing"
                )
                continue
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
                    if cut_resolution is None:
                        notes.append(
                            f"Shot {shot.shot_id!r}: on_playback overlay fit undecidable because "
                            "the project's cut resolution cannot be resolved"
                        )
                        continue
                    validate_on_playback_overlays(
                        derived,
                        font_path,
                        target_resolution=cut_resolution,
                        font_filter_path=font_relative,
                        working_directory=store._root.path,
                        ffmpeg_exe=ffmpeg_exe,
                        duration_sec=shot.duration_sec,
                    )
            except OverlayFitError as exc:
                raise JobError(JobErrorKind.INVALID_MANIFEST, str(exc), cause=exc) from exc
            except (OSError, ValueError) as exc:
                notes.append(
                    f"Shot {shot.shot_id!r}: overlay fit undecidable because the project font "
                    f"{font_relative!r} could not be measured ({exc})"
                )
                continue
            checked.append(shot.shot_id)
    if active_playback_overlay and matching_shots == 0:
        if default_profile is None:
            notes.append(
                f"CameraProfile {camera.camera_id!r}: on_playback overlay fit undecidable because "
                "the project's default PostProfile and cut resolution cannot be resolved"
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
                        "because the project default PostProfile has no font path"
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

            # revision_impact intentionally returns a broad candidate set. Resolve each
            # Shot's selected profile through the same code used by DEGRADE before the
            # post-only comparison; camera_id is descriptive and may disagree with it.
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
    # Compare the full stored value in the journal's schema without changing its bytes.
    schema_version = payload.get("schema_version")
    stored = (entity.schema_v1_payload() if schema_version == LEGACY_SCHEMA_VERSION
              else entity.model_dump(mode="json"))
    if isinstance(entity, CameraProfile) and schema_version in _LEGACY_CAMERA_CASCADE_SCHEMAS:
        if entity.analog_artifacts.active:
            return False  # Active typed settings first appeared in schema 4.
        # The serializer preserves flat values, and neutral settings serialize as {}.
        stored["schema_version"] = schema_version
    return stored == payload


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
    after = _cascade_entity_payload(cls, plan["after"])
    before = _cascade_entity_payload(cls, plan["before"])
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
        if current.status in {ShotStatus.APPROVED, ShotStatus.POST_STALE}:
            check_transition(current.status, ShotStatus.STALE, TransitionContext())
            store.update(current.model_copy(update={"status": ShotStatus.STALE}), expected_version=token)
            changed.append(current.shot_id)
        # Review and draft records retain their lifecycle state; the journal fences them.


def _roll_forward(store: ProjectStore, plan: dict[str, Any]) -> tuple[str, ...]:
    phase = "gate revocation"
    revoked: list[str] = []
    upstream_committed = False
    affected_ids: list[str] = []
    try:
        _revoke_gates(store, plan, revoked)
        phase = "upstream commit"
        upstream_committed = _commit_upstream(store, plan)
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
        validated_cascades(store)
        plans = store.cascades(pending_only=True)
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


def revise_script(store: ProjectStore, revised: Script, *, expected_version: int) -> tuple[str, ...]:
    with store.command():
        return _revise(store, revised, expected_version)


def revise_location(store: ProjectStore, revised: Location, *, expected_version: int) -> tuple[str, ...]:
    from orchestrator.service.props import validate_surface_detail

    with store.command():
        _pending_error(store)
        store.validate_revision(revised, expected_version=expected_version)
        revised = store.validate_entity_payload(revised)
        for placement in revised.placements:
            if placement.surface_detail is not None:
                validate_surface_detail(store, placement.surface_detail)
        return _revise(store, revised, expected_version, store.episode_directories())


def _revise_camera_profile_locked(
    store: ProjectStore,
    revised: CameraProfile,
    *,
    expected_version: int,
    ffmpeg_exe: Path | str = "ffmpeg",
) -> CameraProfileRevisionResult:
    _pending_error(store)
    store.validate_revision(revised, expected_version=expected_version)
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


def revise_shot(store: ProjectStore, revised: Shot, *, expected_version: int) -> Shot:
    with store.command():
        _revise(store, revised, expected_version, [revised.episode_id])
        return revised


def _measured_dvr_2005_defaults() -> tuple[CameraProfile, PostProfile]:
    """Materialize the spike's measured DVR profile without rebuilding its values."""
    repository = Path(__file__).resolve().parents[2]
    profile_path = repository / "spikes" / "01_postprofile_determinism" / "post_profile.json"
    results_path = repository / "spikes" / "01_postprofile_determinism" / "results_dvr-2005.json"
    profile_bytes = profile_path.read_bytes()
    results_bytes = results_path.read_bytes()
    measured = json.loads(profile_bytes)
    results = json.loads(results_bytes)
    if measured.get("profile_id") != "dvr-2005":
        raise ValueError(f"measured default profile id is not dvr-2005: {measured.get('profile_id')!r}")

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

    encode = PostProfileEncode.model_validate(measured["encode"])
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
        output_fps=measured["output_fps"],
        storage_resolution=tuple(measured["storage_resolution"]),
        sample_aspect_ratio=measured["sample_aspect_ratio"],
        artifact_schedule=schedule,
        overlay=overlay,
        encode=encode,
        provenance=provenance,
    )
    camera_profile = CameraProfile(
        camera_id=measured["profile_id"],
        profile_name=measured["profile_id"],
        camera_mode="cctv",
        codec=encode.codec,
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
        codec="libx264", preset="medium", crf=30, pix_fmt="yuv420p", threads=1,
    )
    post_profile = PostProfile(
        name=profile_id,
        semver="0.1.0",
        stages=stages,
        pinned_binaries={"ffmpeg": ffmpeg_identity},
        output_fps=output_fps,
        storage_resolution=storage_resolution,
        sample_aspect_ratio=sample_aspect_ratio,
        artifact_schedule=[],
        overlay=overlay,
        encode=encode,
        provenance=(
            "Built from PRD §4.2: 352x288 storage, 4:3 display, 8-12 fps, monochrome night, "
            "strong shadow noise, and clipped infrared-like highlights only if justified. "
            "UNMEASURED PLACEHOLDER values for this profile: fps=10; noise alls=24; "
            "scale flags=bicubic and noise allf=t+u (inherited from the measured DVR chain "
            "but unmeasured for this profile); "
            "profile semver=0.1.0; encode codec=libx264, preset=medium, crf=30, "
            "pix_fmt=yuv420p, threads=1; overlay camera_id=CAM 03, clock_epoch=1131984000, "
            "clock fontsize=16 at (8,h-24), and battery/REC fontsize=12 at (8,8), with "
            "display text 'REC [||||]'. The overlay font path is the existing project-local "
            "assets/fonts/overlay.ttf convention. Drawtext styling fontcolor=white, box=1, "
            "boxcolor=black@0.4 is inherited and unmeasured for this profile. The font file "
            "must be supplied project-locally. Rebuild-triggering optics and practical "
            "lighting inherit CameraProfile domain defaults and are UNMEASURED PLACEHOLDERS: "
            "field_of_view_mm=12, barrel_distortion=0, exposure_ev=0, "
            "practical_light_color_k=3200, practical_light_intensity=1.0; the unused "
            "CameraProfile bitrate_kbps=800 and its zero/empty post-only defaults are also "
            "UNMEASURED PLACEHOLDERS and do not override the PostProfile chain. "
            "No highlight clipping is enabled by default. The FFmpeg executable identity "
            "is the machine measurement recorded by spike 01; no profile-specific visual "
            "or encoding result has been measured."
        ),
    )
    camera_profile = CameraProfile(
        camera_id=profile_id,
        profile_name=profile_id,
        camera_mode="cctv",
        monochrome_night=True,
        codec=encode.codec,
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
    sample_aspect_ratio = "1/1"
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
        codec="libx264", preset="medium", crf=30, pix_fmt="yuv420p", threads=1,
    )
    post_profile = PostProfile(
        name=profile_id,
        semver="0.1.0",
        stages=stages,
        pinned_binaries={"ffmpeg": ffmpeg_identity},
        output_fps=output_fps,
        storage_resolution=storage_resolution,
        sample_aspect_ratio=sample_aspect_ratio,
        artifact_schedule=[],
        overlay=None,
        encode=encode,
        provenance=(
            "Built from PRD §4.2: Non-CCTV poor handheld camera, 640x480 storage, "
            "4:3 display, 15-30 fps, autofocus hunting, rolling movement, and sensor noise; "
            "this profile is rebuild-triggering. The spec supplies the resolution, display "
            "ratio, frame-rate range, intended handheld mode, and no default timestamp. "
            "UNMEASURED PLACEHOLDER values: output_fps=30 (integer selected from the "
            "specified range); sensor_noise alls=24 and allf=t+u; scale flags=bicubic; "
            "semver=0.1.0; encode codec=libx264, preset=medium, crf=30, "
            "pix_fmt=yuv420p, threads=1. Storage sample aspect ratio 1/1 follows the "
            "spec's square-pixel 640x480 rule. The profile has no burned-in overlay: "
            "overlay=None and no drawtext stage. analog_artifacts remains empty/off. "
            "The FFmpeg identity is the machine pin measured by spike 01, not a "
            "Consumer-2002 behavior measurement. CameraProfile's rebuild-triggering "
            "optics and lighting retain unmeasured domain defaults: field_of_view_mm=12, "
            "barrel_distortion=0, exposure_ev=0, practical_light_color_k=3200, "
            "practical_light_intensity=1.0, camera_position=None, depth_of_field=None, "
            "and monochrome_night=False. Its post-only bitrate_kbps=800, "
            "noise_model={}, chroma_smearing=0, block_artifacts=0, sharpening=0, "
            "grade_white_balance={}, overlay_model={}, decimation_pattern=None, and "
            "frame_drop_schedule=[] are inherited/empty defaults and are also "
            "UNMEASURED PLACEHOLDERS. camera_mode='non_cctv' enables deterministic, "
            "profile-derived camera sway; camera_mount='handheld' remains descriptive and "
            "does not drive motion. Motion bounds: maximum positional drift=0.025 m, "
            "yaw=±0.35 degrees, pitch=±0.25 degrees, keyframe interval=2.0-4.0 seconds. "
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
        codec=encode.codec,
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


def _write_default_overlay_font(store: ProjectStore, font_bytes: bytes, license_bytes: bytes) -> dict[str, str]:
    root = store._root
    files = (
        (DEFAULT_OVERLAY_FONT_RELATIVE, font_bytes),
        (DEFAULT_OVERLAY_FONT_PROJECT_LICENSE, license_bytes),
    )
    for relative, _data in files:
        path = root.resolve(relative)
        if path.exists():
            existing = hashlib.sha256(root.read_bytes(relative)).hexdigest()
            raise ValueError(
                f"refusing to overwrite {relative}; existing SHA-256 is {existing}"
            )

    root.make_dir("assets/fonts")
    for relative, data in files:
        def write_exclusive(target: Path, payload: bytes = data) -> None:
            with target.open("xb") as stream:
                stream.write(payload)

        try:
            root.write_with(relative, write_exclusive)
        except FileExistsError as exc:
            existing = hashlib.sha256(root.read_bytes(relative)).hexdigest()
            raise ValueError(
                f"refusing to overwrite {relative}; existing SHA-256 is {existing}"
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
    }


def install_default_overlay_font(store: ProjectStore) -> dict[str, str]:
    """Install the pinned default font into an existing project without replacing files."""
    font_bytes, license_bytes = _default_overlay_font_payload()
    with store.command():
        store.load(Project)
        return _write_default_overlay_font(store, font_bytes, license_bytes)


def create_project(store: ProjectStore, project: Project) -> Project:
    """Create a project with the measured DVR and unmeasured Low-light/Consumer pairs."""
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
    based_on: str = "dvr-2005",
    overrides: Mapping[str, Any] | None = None,
    ffmpeg_exe: Path | str = "ffmpeg",
) -> CameraProfileCreationResult:
    """Create a version-1 CameraProfile by cloning based_on and merging overrides."""
    if not isinstance(profile_name, str) or not profile_name.strip():
        raise CameraProfileRequestError("profile_name must be a non-empty string")
    patch: Mapping[str, Any] = {} if overrides is None else overrides
    with store.command():
        store.load(Project)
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
            },
        )
        return _create_camera_profile_locked(store, profile, ffmpeg_exe=ffmpeg_exe)


def create_location(store: ProjectStore, location: Location) -> Location:
    """Create a project-local Location record with placements at content version 1."""
    from orchestrator.service.props import validate_surface_detail

    with store.command():
        location = store.validate_entity_payload(location)
        store.load(Project)
        for placement in location.placements:
            if placement.surface_detail is not None:
                validate_surface_detail(store, placement.surface_detail)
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


def create_episode(store: ProjectStore, episode: Episode) -> Episode:
    """Persist a new Episode under the service command boundary."""
    with store.command():
        episode = store.validate_entity_payload(episode)
        store.load(Project, episode.project_id)
        store.save(episode, expected_version=0)
        return episode


def draft_script(store: ProjectStore, script: Script) -> Script:
    """Persist an agent-authored Script at version 1 without invalidating anything."""
    with store.command():
        script = store.validate_entity_payload(script)
        store.load(Episode, script.episode_id)
        store.create(script)
        return script


def propose_shots(store: ProjectStore, shots: list[Shot]) -> tuple[Shot, ...]:
    """Append a set of new draft Shots; report any writes if a set fails partway."""
    with store.command():
        validated = tuple(store.validate_entity_payload(shot) for shot in shots)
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
