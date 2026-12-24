"""The shared, typed operation registry for HTTP, CLI, and agent tools."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
import math
from typing import Annotated, Any, BinaryIO, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictFloat,
    StrictInt,
    field_validator,
    model_validator,
)

from orchestrator.adapters.assets.models import (
    AssetAcquireRequest,
    AssetCategoryRequest,
    AssetPreviewRequest,
    AssetSearchRequest,
)
from orchestrator.adapters.freesound.models import (
    FreesoundAcquireRequest,
    FreesoundSearchRequest,
)
from orchestrator.domain.base import Invalidation
from orchestrator.domain.entities import (
    BLENDER_RENDER_MAX_FPS,
    BLENDER_RENDER_DIMENSION_MAX,
    BLENDER_RENDER_DIMENSION_MIN,
    BLENDER_RENDER_PIXEL_LIMIT,
    BLENDER_PREVIEW_PIXEL_LIMIT,
    BLENDER_STILL_PIXEL_LIMIT,
    CameraProfile,
    Episode,
    Location,
    PostProfile,
    Project,
    Reference,
    ReviewTargetKind,
    Shot,
    ShotOutputKind,
    StyleBible,
    VoiceConsent,
    normalize_display_aspect_ratio,
)
from orchestrator.domain.invalidation import field_invalidation
from orchestrator.platform.setup import STAGE_REGISTRY
from orchestrator.adapters.perfedit import PauseDetection
from orchestrator.service.audiopost import AudioPostApplyBody, AudioPostProfileCreation
from orchestrator.service.dependencies import (
    SCRIPT_SERVER_MANAGED_KEYS,
    SHOT_SERVER_MANAGED_KEYS,
)
from orchestrator.service.episode_sound import EpisodeSoundRequest
from orchestrator.service.minimax_h3 import H3CancelBody, H3GenerateBody, H3PromoteBody
from orchestrator.service.master_import import MasterImportBody
from orchestrator.service.perfedit import PerformanceEditBody
from orchestrator.service.props import (
    CreateTextureFromReferenceBody,
    PropMeshBody,
    PropReferenceBody,
    PropTurntableBody,
    RegisterPropBody,
    SurfaceMapsBody,
)
from orchestrator.service.tts import IndexTts2SpeechBody
from orchestrator.service.stable_audio import StableAudioBody


class EpisodeCreation(BaseModel):
    episode: Episode


class LocationCreationFields(Location):
    """Location fields accepted by create_location, with script reuse support."""

    build_script: str | None = None

    @field_validator("build_script")
    @classmethod
    def valid_build_script(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not value.strip():
            raise ValueError("build_script must not be blank")
        if len(value.encode("utf-8")) > 256 * 1024:
            raise ValueError("build_script must be at most 256 KiB encoded as UTF-8")
        return value


class LocationCreation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    location: LocationCreationFields
    script_patch: list[LocationScriptReplacement] | None = Field(
        None,
        min_length=1,
        max_length=64,
        description=(
            "Exact-text replacements applied in order to the copied source build_script. "
            "Each old_text must occur exactly once; a missing or ambiguous match refuses the whole patch."
        ),
    )
    script_source_location_id: str | None = Field(
        None,
        pattern=r"^[A-Za-z0-9_-]{1,64}$",
        description="Copy build_script, structure_asset_ids, and material_overrides from this project Location.",
    )
    script_source_version: StrictInt | None = Field(
        None,
        ge=1,
        description="Source Location content version; omitted uses its current version.",
    )

    @model_validator(mode="after")
    def validate_script_source(self) -> LocationCreation:
        if self.script_source_version is not None and self.script_source_location_id is None:
            raise ValueError("script_source_version requires script_source_location_id")
        if self.script_patch is not None and self.script_source_location_id is None:
            raise ValueError("script_patch requires script_source_location_id")
        if (
            self.script_source_location_id is not None
            and "build_script" in self.location.model_fields_set
        ):
            raise ValueError("omit location.build_script when script_source_location_id is set")
        if self.script_source_location_id is None and self.location.build_script is None:
            raise ValueError("location.build_script is required unless script_source_location_id is set")
        return self


_NTSC_PIPE_PIN_GUIDANCE = (
    " Active tape effects require an explicit `sha256:<64 lowercase hex>` executable pin in "
    "`CameraProfile.analog_artifacts.ntsc_pipe_sha256` or `PostProfile.pinned_binaries['ntsc-pipe']`. "
    "Get the digest from tools/build_ntsc_pipe.ps1. If both pins are set, they must match."
)

_PLAYBACK_OVERLAY_GUIDANCE = (
    " PostProfile clock_format works for both in_recording and on_playback placement. "
    "DejaVu Sans Mono is the default overlay font; install it in an existing project with "
    "install_default_overlay_font. on_playback clocks are drawn per Shot segment after "
    "conform at cut resolution, and the assembled cut is what gets reviewed."
)

_CAMERA_PROFILE_FIELDS_RESOURCE_URI = "shotwright://references/camera-profile-fields"
_CAMERA_PROFILE_SERVER_MANAGED_FIELDS = frozenset({
    "camera_id",
    "version",
    "supersedes",
    "schema_version",
    "render_semantics_version",
})


def _camera_profile_field_summary(*, include_profile_name: bool) -> str:
    rebuild: list[str] = []
    post_only: list[str] = []
    other: list[str] = []
    for name in CameraProfile.model_fields:
        if name in _CAMERA_PROFILE_SERVER_MANAGED_FIELDS:
            continue
        if name == "profile_name":
            if include_profile_name:
                other.append(name)
            continue
        tag = field_invalidation(CameraProfile, name)
        if tag is Invalidation.REBUILD:
            rebuild.append(name)
        elif tag is Invalidation.POST_ONLY:
            post_only.append(name)
        else:
            other.append(name)
    parts = [
        f"rebuild-triggering (re-render): {', '.join(rebuild)}",
        f"post-only (reprocess): {', '.join(post_only)}",
    ]
    if other:
        parts.append(f"rename (no invalidation): {', '.join(other)}")
    return "Settable fields — " + "; ".join(parts) + "."


_PATCH_MERGE_RULE = (
    "Non-empty objects merge recursively into model-typed fields "
    "(and matching-discriminator union fields); `{}`, mappings, lists, scalars, `null`, "
    "and union objects switching discriminator replace whole"
)


class LocationScriptReplacement(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    old_text: str = Field(min_length=1, description="Exact script text that must occur once in the current head.")
    new_text: str = Field(description="Replacement text; an empty string deletes the matched text.")

    @field_validator("old_text", "new_text")
    @classmethod
    def script_replacement_has_no_nul(cls, value: str) -> str:
        if "\x00" in value:
            raise ValueError("script replacement text must not contain NUL")
        return value


class LocationPlacementEdit(BaseModel):
    model_config = ConfigDict(extra="forbid")

    index: StrictInt = Field(
        ge=0,
        description="Zero-based index in the current head Location placements list.",
    )
    set: dict[str, Any] = Field(
        min_length=1,
        description="Non-empty partial fields to merge into this placement; omitted fields are retained.",
    )


class LocationRevision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    changes: dict[str, Any] | None = Field(
        None,
        min_length=1,
        description=(
            f"Non-empty partial Location fields merged onto the head Location ({_PATCH_MERGE_RULE}); "
            "version and supersedes are derived automatically from expected_version."
        ),
    )
    location: dict[str, Any] | None = Field(
        None,
        description=(
            "Full or partial Location fields are merged onto the head; version and supersedes "
            "may be omitted and are derived from expected_version. If supplied, they must match "
            "the current head or its next version. Prefer `changes` for partial edits."
        ),
    )
    script_patch: list[LocationScriptReplacement] | None = Field(
        None,
        min_length=1,
        max_length=64,
        description=(
            "Exact-text replacements applied in order to the current head build_script. "
            "Each old_text must occur exactly once; a missing or ambiguous match refuses the whole patch."
        ),
    )
    placement_edits: list[LocationPlacementEdit] | None = Field(
        None,
        min_length=1,
        description=(
            "Edit placements by their zero-based index in the current head. Each `set` object merges into one "
            "placement, so an asset-only swap retains its previous dimensions and all omitted fields."
        ),
    )
    placement_additions: list[dict[str, Any]] | None = Field(
        None,
        min_length=1,
        description=(
            "Append fully specified placements. If dimensions are omitted, the registered asset's nominal "
            "generated dimensions or measured downloaded-model dimensions are used when available."
        ),
    )
    placement_removals: list[StrictInt] | None = Field(
        None,
        min_length=1,
        description="Remove placements by zero-based indices in the current head list.",
    )
    expected_version: int = Field(ge=1, description="Current Location mutation token.")
    script_source_location_id: str | None = Field(
        None,
        pattern=r"^[A-Za-z0-9_-]{1,64}$",
        description="Copy build_script, structure_asset_ids, and material_overrides from this project Location.",
    )
    script_source_version: StrictInt | None = Field(
        None,
        ge=1,
        description="Source Location content version; omitted uses its current version.",
    )

    @field_validator("placement_removals")
    @classmethod
    def _nonnegative_removal_indices(cls, value: list[int] | None) -> list[int] | None:
        if value is not None and any(index < 0 for index in value):
            raise ValueError("placement_removals indices must be nonnegative")
        return value

    @model_validator(mode="after")
    def _require_one_revision_form(self) -> LocationRevision:
        has_script_source = self.script_source_location_id is not None
        if self.script_source_version is not None and not has_script_source:
            raise ValueError("script_source_version requires script_source_location_id")
        if has_script_source:
            if self.changes is not None and "build_script" in self.changes:
                raise ValueError("changes.build_script cannot be combined with script_source_location_id; use script_patch")
            if self.location is not None and "build_script" in self.location:
                raise ValueError("location.build_script cannot be combined with script_source_location_id; use script_patch")
        has_placement_ops = any(value is not None for value in (
            self.placement_edits, self.placement_additions, self.placement_removals,
        ))
        if self.location is not None or self.script_patch is not None:
            if self.changes is not None or has_placement_ops or (self.location is not None and self.script_patch is not None):
                raise ValueError(
                    "send either `location`, `script_patch`, or `changes` with optional placement operations"
                )
        elif self.changes is None and not has_placement_ops and not has_script_source:
            raise ValueError(
                "send non-empty `changes`, `location`, `script_patch`, or at least one placement operation"
            )
        if has_placement_ops and self.changes is not None and "placements" in self.changes:
            raise ValueError("placement operations cannot be combined with changes.placements full-list replacement")
        return self

_CAMERA_PATCH_MERGE_RULE = (
    f"{_PATCH_MERGE_RULE} (`{{}}` takes model defaults — off for the four top-level "
    "effect fields, on with defaults for an `analog_artifacts` group — while `null` "
    "switches an `analog_artifacts` group off)."
)

_CREATE_CAMERA_PROFILE_SUMMARY = (
    "Create CameraProfile version 1. Omit `based_on` for 1920x1080, 16:9, 24 fps "
    "(set `overrides.camera_mode`). With `based_on`, omitted fields inherit its head. "
    "Analog bases: consumer-2002 (640x480/30 fps), dvr-2005 (640x480/12), low-light-bw "
    "(352x288/10). Missing base 404; existing id 409. "
    + _CAMERA_PATCH_MERGE_RULE
    + " Server-managed keys and `profile_name` are refused in `overrides`. "
    + "`field_of_view_mm` is focal length in mm (default 35). "
    + _camera_profile_field_summary(include_profile_name=False)
    + " `focus_distance_m` defaults to the `camera_target` distance. `clock_format` works for `in_recording`/`on_playback`. Returns profile and `overlay_fit`. See "
    + _CAMERA_PROFILE_FIELDS_RESOURCE_URI
    + "."
)

_REVISE_CAMERA_PROFILE_SUMMARY = (
    "Revise a CameraProfile by merging non-empty `changes` onto the head "
    "(`expected_version` CAS token; 409 on conflict). "
    + _CAMERA_PATCH_MERGE_RULE
    + " Server-managed keys are refused (`profile_name` is allowed). "
    + _camera_profile_field_summary(include_profile_name=True)
    + " Post-only edits mark review/approved Shots `post_stale` when derived spec "
    "changes; rebuild edits mark approved Shots `stale`; both "
    "revoke affected cut approvals. "
    "`focus_distance_m` defaults to the `camera_target` distance. `clock_format` works for "
    "`in_recording` and `on_playback`. Returns profile, `invalidated`, `overlay_fit`. Read "
    + _CAMERA_PROFILE_FIELDS_RESOURCE_URI
    + "."
)


class CameraProfileCreation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    profile_name: str = Field(
        min_length=1,
        description="Human-readable name for the new CameraProfile.",
    )
    based_on: str | None = Field(
        default=None,
        min_length=1,
        description=(
            "Optional existing project CameraProfile camera_id whose head version is cloned as the base. "
            "Omit it to start from the CameraProfile defaults (1920x1080, 16:9, 24 fps); "
            "`overrides.camera_mode` is then required."
        ),
    )
    overrides: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Partial CameraProfile fields merged onto the base profile ({} takes that model's "
            "defaults: off for top-level effect fields, on with defaults for analog_artifacts "
            "groups; null switches a group off); see "
            f"{_CAMERA_PROFILE_FIELDS_RESOURCE_URI}."
        ),
    )

    @field_validator("profile_name")
    @classmethod
    def _nonblank_profile_name(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("profile_name must not be empty")
        return value


class PostProfileCreation(BaseModel):
    post_profile: PostProfile


_SCRIPT_FIELDS_RESOURCE_URI = "shotwright://references/script-fields"
_SHOT_FIELDS_RESOURCE_URI = "shotwright://references/shot-fields"
_SCRIPT_SERVER_MANAGED_FIELDS = SCRIPT_SERVER_MANAGED_KEYS
_SCRIPT_CREATION_EXCLUDED_FIELDS = frozenset({
    "version",
    "supersedes",
    "schema_version",
    "approval_review_id",
})
_SHOT_SERVER_MANAGED_FIELDS = SHOT_SERVER_MANAGED_KEYS
_SHOT_CREATION_EXCLUDED_FIELDS = frozenset({
    "version",
    "supersedes",
    "schema_version",
    "status",
    "approval_review_id",
})


def _creation_field_summary(
    model: type[BaseModel],
    excluded_fields: frozenset[str],
) -> str:
    required = [
        name for name, info in model.model_fields.items()
        if name not in excluded_fields and info.is_required()
    ]
    optional = [
        name for name, info in model.model_fields.items()
        if name not in excluded_fields and not info.is_required()
    ]
    return (
        f"Fields — required: {', '.join(required)}; "
        f"optional: {', '.join(optional)}."
    )


def _revision_field_summary(
    model: type[BaseModel],
    server_managed_fields: frozenset[str],
) -> str:
    settable = [
        name for name in model.model_fields
        if name not in server_managed_fields
    ]
    return f"Settable fields: {', '.join(settable)}."


_DRAFT_SCRIPT_SUMMARY = (
    "Draft a Script for an existing Episode. Its blueprints can describe any interior or "
    "exterior; `build_script` makes the structure and asset tools supply props. Each "
    "blueprint belongs to this Script; use an explicit reuse reference for a shared "
    "Location. Run build_location before build_scene. Read "
    "shotwright://references/script-fields and "
    "shotwright://references/location-scripts for the field rules."
)

_REVISE_SCRIPT_SUMMARY = (
    "Revise a Script with `changes` and its current `expected_version`. Scenes remain "
    "Script-owned blueprints for any interior or exterior, with structure from `build_script` "
    "and props from asset tools. Use explicit reuse references for shared Locations; "
    "derivation never revises them. Run build_location before build_scene. Read "
    "shotwright://references/script-fields and "
    "shotwright://references/location-scripts for details."
)

_PROPOSE_SHOTS_SUMMARY = (
    "Append new draft Shots (version 1) to an existing Episode and its `shot_ids` list; "
    "generates nothing. Prefer derive_script_scene_plan when the shots come from a script. "
    "Send non-empty `shots` where each Shot's `episode_id` matches the path (`400` on "
    "mismatch; `404` if Episode missing; `409` if any `shot_id` exists without writing). "
    "Adding Shots to `episode.shot_ids` revokes the Episode's cut approval and checks "
    "cut-wide `on_playback` overlay fit. "
    + _creation_field_summary(Shot, _SHOT_CREATION_EXCLUDED_FIELDS)
    + " Server-managed `version=1`, `supersedes=null`, `status='draft'`, "
    "`approval_review_id=null` are enforced. Before build_scene, set the selected camera "
    "profile's `camera_position` to `[x, y, z]` metres in the Location's coordinates, using "
    "create_camera_profile or revise_camera_profile. A Shot's optional `focus_distance_m` "
    "(metres) overrides the CameraProfile's focus distance; null inherits the profile. Read "
    + _SHOT_FIELDS_RESOURCE_URI
    + " for field semantics, AnomalySpec variants, and validation rules."
)

_REVISE_SHOT_SUMMARY = (
    "Revise a Shot by merging non-empty `changes` onto the head (`expected_version` CAS "
    "token; `409` on conflict, `404` if missing), resetting `status` to `draft` and "
    "clearing `approval_review_id`. "
    + _PATCH_MERGE_RULE
    + ". Server-managed keys (`shot_id`, `episode_id`, `version`, `supersedes`, "
    "`schema_version`, `status`, `approval_review_id`) are refused. "
    + _revision_field_summary(Shot, _SHOT_SERVER_MANAGED_FIELDS)
    + " Changing `camera_profile` when `camera_profile_version` is set requires passing "
    "`\"camera_profile_version\": null` (`422` otherwise). Revising a Shot revokes the "
    "Episode's cut approval and checks cut-wide `on_playback` overlay fit when cut format "
    "or camera changes. A Shot's optional `focus_distance_m` (metres) overrides the "
    "CameraProfile's focus distance; null inherits the profile. Read "
    + _SHOT_FIELDS_RESOURCE_URI
    + " for field semantics, AnomalySpec variants, and validation rules."
)


class LocationPreviewView(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    name: str | None = Field(default=None, max_length=64)
    position: tuple[float, float, float]
    target: tuple[float, float, float]
    lens_mm: float = Field(gt=0, le=300)

    @field_validator("name")
    @classmethod
    def valid_preview_name(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("preview view name must be nonblank")
        return value

    @model_validator(mode="after")
    def non_degenerate_view(self) -> LocationPreviewView:
        if sum((a - b) ** 2 for a, b in zip(self.position, self.target)) <= 1e-18:
            raise ValueError("preview position and target must not coincide")
        return self


class LocationBuildBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    expected_version: int = Field(ge=1)
    preview_views: list[LocationPreviewView] = Field(default_factory=list, max_length=6)


class ScriptDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    script: dict[str, Any] = Field(
        description=(
            "Version-1 Script object (`script_id`, `episode_id` matching path, `logline`, "
            "and optional `beats`/`beat_to_shot`/`scenes`); see "
            f"{_SCRIPT_FIELDS_RESOURCE_URI}."
        ),
    )


class ScriptRevision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    changes: dict[str, Any] = Field(
        min_length=1,
        description=(
            f"Non-empty partial Script fields merged onto the head Script ({_PATCH_MERGE_RULE}); "
            f"see {_SCRIPT_FIELDS_RESOURCE_URI}."
        ),
    )
    expected_version: int = Field(ge=1, description="Current Script mutation token.")


class ShotProposal(BaseModel):
    model_config = ConfigDict(extra="forbid")

    shots: list[dict[str, Any]] = Field(
        min_length=1,
        description=(
            "Non-empty list of version-1 Shot objects (`shot_id`, `episode_id` matching path, "
            "`camera_profile`, `duration_sec` > 0, and optional shot fields); see "
            f"{_SHOT_FIELDS_RESOURCE_URI}."
        ),
    )


class ShotRevision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    changes: dict[str, Any] = Field(
        min_length=1,
        description=(
            f"Non-empty partial Shot fields merged onto the head Shot ({_PATCH_MERGE_RULE}); "
            f"see {_SHOT_FIELDS_RESOURCE_URI}."
        ),
    )
    expected_version: int = Field(ge=1, description="Current Shot mutation token.")


class ReviewRecording(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target_kind: ReviewTargetKind
    target_id: str
    target_version: int = Field(ge=1)
    episode_id: str | None = None
    approval_state: Literal["approved", "rejected"]
    comment: str = ""


class ReviewListQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target_kind: ReviewTargetKind | None = None
    target_id: str | None = None
    episode_id: str | None = None


class ApprovalRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    expected_version: int = Field(ge=1)
    review_id: str | None = None
    comment: str = ""


class CutApprovalRequest(ApprovalRequest):
    cut_output_id: str = Field(pattern=r"^[A-Za-z0-9_-]+$")


class EmptyRequest(BaseModel):
    """Request body with no fields."""

    model_config = ConfigDict(extra="forbid")


class ResourceReservations(BaseModel):
    """Optional host and GPU resource reservations (GB) for job admission."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    required_vram_gb: StrictInt | StrictFloat = Field(
        default=0.0,
        ge=0,
        description="Optional GPU VRAM reservation in GB (finite, >= 0).",
    )
    required_ram_gb: StrictInt | StrictFloat = Field(
        default=0.0,
        ge=0,
        description="Optional host RAM reservation in GB (finite, >= 0).",
    )
    required_disk_gb: StrictInt | StrictFloat = Field(
        default=0.0,
        ge=0,
        description="Optional free disk reservation in GB (finite, >= 0).",
    )


class ShotResourceRequest(BaseModel):
    """Optional resource-reservation payload for Shot scene/render jobs."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    resources: ResourceReservations = Field(
        default_factory=ResourceReservations,
        description=(
            "Optional nested resource reservations (`required_vram_gb`, `required_ram_gb`, "
            "`required_disk_gb`). Top-level reservation fields take precedence."
        ),
    )
    required_vram_gb: StrictInt | StrictFloat = Field(
        default=0.0,
        ge=0,
        description="Optional GPU VRAM reservation in GB (finite, >= 0).",
    )
    required_ram_gb: StrictInt | StrictFloat = Field(
        default=0.0,
        ge=0,
        description="Optional host RAM reservation in GB (finite, >= 0).",
    )
    required_disk_gb: StrictInt | StrictFloat = Field(
        default=0.0,
        ge=0,
        description="Optional free disk reservation in GB (finite, >= 0).",
    )


class RenderOptionsRequest(ShotResourceRequest):
    """Shared dimensions and render controls for preview and master jobs."""

    width: StrictInt | None = Field(
        None, ge=BLENDER_RENDER_DIMENSION_MIN, le=BLENDER_RENDER_DIMENSION_MAX,
        description="Optional render width in pixels (Blender 5.2 range 4..65,536).",
    )
    height: StrictInt | None = Field(
        None, ge=BLENDER_RENDER_DIMENSION_MIN, le=BLENDER_RENDER_DIMENSION_MAX,
        description="Optional render height in pixels (Blender 5.2 range 4..65,536).",
    )
    fps: StrictInt | StrictFloat | None = Field(
        None, gt=0, le=BLENDER_RENDER_MAX_FPS, allow_inf_nan=False,
        description="Optional frame rate in frames per second (maximum 240).",
    )
    display_aspect_ratio: str | None = Field(
        None,
        description=(
            "Optional display aspect ratio as a positive N:D value, such as '16:9' or '2.39:1'; "
            "decimal ratios normalize to reduced integer terms."
        ),
    )
    engine: Literal["workbench", "eevee", "cycles"] | None = None
    samples: StrictInt | None = Field(None, ge=1, le=8192)

    @field_validator("display_aspect_ratio")
    @classmethod
    def normalized_aspect_ratio(cls, value: str | None) -> str | None:
        return None if value is None else normalize_display_aspect_ratio(value)

    @model_validator(mode="after")
    def paired_dimensions_and_pixel_limit(self) -> RenderOptionsRequest:
        if (self.width is None) != (self.height is None):
            raise ValueError("width and height must be supplied together")
        if self.width is not None and (
            self.width < BLENDER_RENDER_DIMENSION_MIN
            or self.height < BLENDER_RENDER_DIMENSION_MIN
            or self.width > BLENDER_RENDER_DIMENSION_MAX
            or self.height > BLENDER_RENDER_DIMENSION_MAX
        ):
            raise ValueError(
                "render width and height must each be between 4 and 65,536 pixels "
                "(Blender 5.2 limits)"
            )
        if self.width is not None and self.width * self.height > BLENDER_RENDER_PIXEL_LIMIT:
            raise ValueError("render resolution must not exceed 100 million pixels total")
        return self


class RenderPreviewRequest(RenderOptionsRequest):
    """Quick framing preview controls; omitted engine keeps the flat-grey Workbench default."""

    @model_validator(mode="after")
    def preview_pixel_limit(self) -> RenderPreviewRequest:
        if self.width is not None and self.width * self.height > BLENDER_PREVIEW_PIXEL_LIMIT:
            raise ValueError(
                "preview resolution must not exceed 50 million pixels total so wait_for_job can return its image"
            )
        return self

    @model_validator(mode="after")
    def samples_need_a_sampled_engine(self) -> RenderPreviewRequest:
        if self.samples is not None and self.engine in {None, "workbench"}:
            raise ValueError("samples require engine='eevee' or engine='cycles'; Workbench has no path samples")
        return self


class RenderMasterRequest(RenderOptionsRequest):
    """Full shot master controls; resolution, display aspect and fps default from the CameraProfile."""

    @model_validator(mode="after")
    def master_engine_is_renderable(self) -> RenderMasterRequest:
        if self.engine == "workbench":
            raise ValueError("render_master supports Cycles or EEVEE, not Workbench")
        return self


class RenderStillRequest(RenderOptionsRequest):
    """Photographic still controls, with a tighter pixel cap for a single high-quality image."""

    width: StrictInt | None = Field(
        None, ge=BLENDER_RENDER_DIMENSION_MIN, le=BLENDER_RENDER_DIMENSION_MAX,
        description=(
            "Still image width in pixels (Blender 5.2 range 4..65,536); default long edge "
            "1024 px at the profile display aspect (legacy v1 profiles: 1024×768)."
        ),
    )
    height: StrictInt | None = Field(
        None, ge=BLENDER_RENDER_DIMENSION_MIN, le=BLENDER_RENDER_DIMENSION_MAX,
        description=(
            "Still image height in pixels (Blender 5.2 range 4..65,536); default long edge "
            "1024 px at the profile display aspect (legacy v1 profiles: 1024×768)."
        ),
    )
    engine: Literal["eevee", "cycles"] | None = None
    frame: StrictInt = Field(1, ge=1, description="One-based frame number in the shot.")
    adaptive_sampling: bool = True
    adaptive_threshold: StrictInt | StrictFloat = Field(0.01, gt=0, le=1, allow_inf_nan=False)
    max_bounces: StrictInt = Field(12, ge=0, le=1024)
    denoise: bool = True
    denoiser: Literal["OPENIMAGEDENOISE", "OPTIX", "AUTO"] = "OPENIMAGEDENOISE"
    eevee_raytracing: bool = True
    eevee_denoise: bool = True
    view_transform: Literal["AgX", "Filmic", "Standard"] | None = None
    look: str | None = Field(None, min_length=1, max_length=128)
    exposure: StrictInt | StrictFloat | None = Field(None, ge=-10, le=10, allow_inf_nan=False)
    gamma: StrictInt | StrictFloat | None = Field(None, gt=0, le=5, allow_inf_nan=False)

    @model_validator(mode="after")
    def still_pixel_limit(self) -> RenderStillRequest:
        if self.width is not None and self.width * self.height > BLENDER_STILL_PIXEL_LIMIT:
            raise ValueError("still resolution must not exceed 50 million pixels total")
        return self


class DegradeMediaBinding(BaseModel):
    """Optional nested Shot binding payload verified on `degrade_media`."""

    model_config = ConfigDict(extra="forbid")

    shot_id: str | None = Field(
        default=None,
        min_length=1,
        description="Optional Shot identifier binding check; must match the URL `shot_id`.",
    )
    shot_version: StrictInt | None = Field(
        default=None,
        ge=1,
        description=(
            "Optional Shot content version binding check; must match `record_version` and "
            "the current Shot version."
        ),
    )


class DegradeMediaRequest(ShotResourceRequest):
    """Optional resource reservations and Shot version/binding fields for `degrade_media`."""

    record_version: StrictInt | None = Field(
        default=None,
        ge=1,
        description=(
            "Optional Shot content version to bind; defaults to `shot_version` or the "
            "current Shot version and must match the current Shot version."
        ),
    )
    shot_version: StrictInt | None = Field(
        default=None,
        ge=1,
        description=(
            "Optional top-level Shot content version binding when `request` is omitted; "
            "must match `record_version` and the current Shot version."
        ),
    )
    request: DegradeMediaBinding | None = Field(
        default=None,
        description=(
            "Optional nested Shot binding object (`shot_id`, `shot_version`) checked against "
            "the URL Shot and version."
        ),
    )


class CutAssemblyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    credit_card_duration_sec: float = Field(5.0, gt=0, allow_inf_nan=False)
    required_disk_gb: float = Field(0.0, ge=0, allow_inf_nan=False)
    audio_tracks: list[str] | None = Field(None, max_length=32)


class DoctorQuery(BaseModel):
    deep: bool = False
    include_pins: bool = Field(
        False,
        description="Include full per-file pin details instead of summarized counts.",
    )


class HealthQuery(BaseModel):
    detailed: bool = False
    include_pins: bool = Field(
        False,
        description="Include full per-file pin details when detailed=true instead of summarized counts.",
    )


class LocationBuildReportQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")

    detail: Literal["summary", "objects"] = Field(
        "summary",
        description=(
            "Return 'summary' (status, warnings, per-view preview statistics, image references, "
            "counts and bounds; default) or 'objects' for the paginated per-object list."
        ),
    )
    include_logs: bool = Field(
        False,
        description="Include the combined build log once; stdout/stderr excerpts are omitted from the default summary.",
    )
    objects_offset: int = Field(
        0,
        ge=0,
        description="Zero-based index of the first object entry when detail='objects'.",
    )
    objects_limit: int = Field(
        50,
        ge=1,
        le=200,
        description="Maximum number of object entries to return per page when detail='objects' (1-200).",
    )


class LocationReadQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")

    include_script: bool = Field(
        False,
        description=(
            "Include the current build_script source. The default returns current placements, structure assets, "
            "version, and the script path and SHA-256 without echoing the script text."
        ),
    )


class CameraProfileReadQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")

    camera_id: str | None = Field(
        None,
        description=(
            "CameraProfile id to read in full; omit it to list compact project profile summaries."
        ),
    )


class JobListQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job_id: str | None = None
    state: Literal["queued", "running", "completed", "failed", "cancelled"] | None = None
    job_type: list[str] | None = Field(
        None,
        description=(
            "Filter to one or more exact job types. Repeat this query parameter for several types."
        ),
    )
    limit: int = Field(
        20,
        ge=1,
        le=100,
        description="Maximum number of newest matching jobs to return (1-100; default 20).",
    )
    offset: int = Field(
        0,
        ge=0,
        description="Zero-based offset into the newest-first matching jobs page.",
    )
    detail: bool = Field(
        False,
        description="Include full job result details such as per-frame geometry checks instead of compact summaries.",
    )
    include_traceback: bool = Field(
        False,
        description="Include full Python tracebacks in returned job records when available.",
    )


class WaitForJobQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")

    timeout_sec: float = Field(
        60.0,
        ge=0.0,
        le=300.0,
        allow_inf_nan=False,
        description="Seconds to wait for the job to reach a terminal state (default 60, max 300).",
    )
    detail: bool = Field(
        False,
        description="Include full job result details such as per-frame geometry checks instead of compact summaries.",
    )
    include_traceback: bool = Field(
        False,
        description="Include full Python tracebacks in returned job records when available.",
    )


class GenerateMediaRequestBody(BaseModel):
    """Input for a still-image job, including shot binding and optional resource limits."""

    model_config = ConfigDict(extra="allow")

    shot_id: str
    episode_id: str | None = None
    request: dict[str, Any] | None = Field(
        None,
        description=(
            "For a composed request, include a nonblank prompt and optionally run_id, "
            "width, and height. Or include a full request with models; shot_id must be "
            "sent at the top level."
        ),
    )
    prompt: str | None = None
    models: list[dict[str, Any]] | None = None
    profile: str | None = None
    record_version: StrictInt | None = None
    resources: dict[str, Any] | None = None
    required_vram_gb: StrictInt | StrictFloat | None = Field(None, ge=0)
    required_ram_gb: StrictInt | StrictFloat | None = Field(None, ge=0)
    required_disk_gb: StrictInt | StrictFloat | None = Field(None, ge=0)


class ReferenceCreation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    reference: Reference
    expected_version: Literal[0] = 0


class ReferenceUpload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    reference_json: str = Field(max_length=32768)
    expected_version: int = Field(0, ge=0, le=0)


class ReferenceRevision(BaseModel):
    model_config = ConfigDict(extra="forbid")
    reference: Reference
    expected_version: int = Field(ge=1)


class ReferenceRemoval(BaseModel):
    model_config = ConfigDict(extra="forbid")
    expected_version: int = Field(ge=1)


class ReferenceListQuery(BaseModel):
    owner_scope: str | None = None


class HistoryQuery(BaseModel):
    version: int | None = Field(None, ge=1)


class ReferenceSampling(BaseModel):
    model_config = ConfigDict(extra="forbid")
    reference_id: str
    max_frames: int = Field(6, ge=1, le=6)


class StyleBibleWrite(BaseModel):
    model_config = ConfigDict(extra="forbid")
    style_bible: StyleBible
    expected_version: int = Field(ge=0)


class StyleBibleApproval(BaseModel):
    model_config = ConfigDict(extra="forbid")
    review_id: str = Field(min_length=1)
    expected_version: int = Field(ge=1)


class CameraProfileRevision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    changes: dict[str, Any] = Field(
        min_length=1,
        description=(
            "Non-empty partial CameraProfile fields merged onto the head profile ({} takes that "
            "model's defaults: off for top-level effect fields, on with defaults for "
            "analog_artifacts groups; null switches a group off); see "
            f"{_CAMERA_PROFILE_FIELDS_RESOURCE_URI}."
        ),
    )
    expected_version: int = Field(ge=1, description="Current CameraProfile mutation token.")


class ShotOutputsQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")

    record_version: int | None = Field(None, ge=1)
    kind: ShotOutputKind | None = None
    latest: bool = Field(
        False,
        description="Return only the newest output matching the other filters.",
    )


class InspectOutputQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")

    at_sec: float = Field(0.0, ge=0, allow_inf_nan=False)


class ContactSheetQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")

    frames: int = Field(9, ge=2, le=16)
    times: str | None = None
    mode: Literal["frames", "difference"] = "frames"


class OutputMetricsQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")

    samples: int = Field(12, ge=1, le=60)


class AudioReviewOutputTarget(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["output"]
    episode_id: str = Field(min_length=1)
    output_id: str = Field(min_length=1)


class AudioReviewAssetTarget(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["asset"]
    asset_id: str = Field(min_length=1)


AudioReviewTarget = Annotated[
    AudioReviewOutputTarget | AudioReviewAssetTarget,
    Field(discriminator="kind"),
]


class AudioReviewExpectedEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str = Field(min_length=1, max_length=200)
    start_sec: float = Field(ge=0, allow_inf_nan=False, strict=True)
    end_sec: float | None = Field(None, ge=0, allow_inf_nan=False, strict=True)

    @field_validator("label")
    @classmethod
    def _valid_expected_event_label(cls, value: str) -> str:
        if "\x00" in value or not value.strip():
            raise ValueError("expected event label must contain 1 through 200 non-whitespace characters and no NUL")
        return value

    @field_validator("start_sec", "end_sec", mode="before")
    @classmethod
    def _strict_expected_event_times(cls, value: object) -> object:
        if value is None:
            return value
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError("expected event times must be finite numbers")
        return value

    @model_validator(mode="after")
    def _ordered_expected_event_interval(self) -> AudioReviewExpectedEvent:
        if self.end_sec is not None and self.end_sec < self.start_sec:
            raise ValueError("expected event end_sec must be greater than or equal to start_sec")
        return self


class AudioReviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target: AudioReviewTarget
    brief: str
    mode: Literal["audio", "joint"] = "audio"
    backend: Literal["auto", "agy", "qwen"] = "auto"
    expected_events: list[AudioReviewExpectedEvent] | None = Field(None, max_length=2000)
    start_sec: float = Field(0.0, ge=0, allow_inf_nan=False, strict=True)
    duration_sec: float | None = Field(None, gt=0, allow_inf_nan=False, strict=True)

    @field_validator("brief")
    @classmethod
    def _valid_intent_brief(cls, value: str) -> str:
        if "\x00" in value or not 1 <= len(value.strip()) <= 4000:
            raise ValueError("brief must contain 1 through 4000 non-whitespace characters and no NUL")
        return value

    @field_validator("start_sec", "duration_sec", mode="before")
    @classmethod
    def _strict_interval_numbers(cls, value: object) -> object:
        if value is None:
            return value
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError("audio review interval values must be finite numbers")
        return value


class AudioReviewListQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target_kind: Literal["output", "asset"] | None = None
    target_id: str | None = None

    @model_validator(mode="after")
    def _target_id_requires_kind(self) -> AudioReviewListQuery:
        if self.target_id is not None and self.target_kind is None:
            raise ValueError("target_id requires target_kind")
        return self


class ProjectExportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    episode_id: str = Field(min_length=1)
    cut_output_id: str = Field(min_length=1, pattern=r"^[A-Za-z0-9_-]+$")
    expected_version: int = Field(strict=True, gt=0)


class ScriptDerivationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    expected_version: int = Field(ge=1)
    expected_episode_version: int = Field(ge=1)
    expected_shot_versions: dict[str, int] = Field(default_factory=dict)
    expected_location_versions: dict[str, int]

    @field_validator("expected_shot_versions", "expected_location_versions")
    @classmethod
    def nonnegative_versions(cls, value: dict[str, int]) -> dict[str, int]:
        if any(type(version) is not int or version < 0 for version in value.values()):
            raise ValueError("expected versions must be nonnegative integers")
        return value


class AssetBrowserRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    provider: Literal["polyhaven", "sketchfab"] = "polyhaven"
    q: str | None = Field(None, max_length=200)
    asset_type: Literal["model", "texture", "hdri"] = "model"
    limit: int = Field(10, ge=1, le=50)
    page: int = Field(1, ge=1, le=3)
    categories: list[str] = Field(default_factory=list, max_length=10)
    downloadable_only: bool = False

    @field_validator("categories")
    @classmethod
    def safe_categories(cls, value: list[str]) -> list[str]:
        if len(set(value)) != len(value):
            raise ValueError("categories must be unique")
        if any(not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", item) for item in value):
            raise ValueError("categories must be safe slugs")
        return value


class AssetRegistration(BaseModel):
    """Provenance fields submitted alongside one permitted local asset file."""

    model_config = ConfigDict(extra="forbid")

    asset_id: str | None = None
    type: str | None = None
    generated: bool = False
    source_url: str | None = None
    provider: str | None = None
    license: str | None = None
    model_or_voice_license: str | None = None
    attribution: str | None = None
    attribution_surface_required: bool = False
    reuse_scope: str = "project"
    expected_version: int = Field(default=0, ge=0)
    voice_consent: VoiceConsent | None = None
    voice_consent_basis: str | None = None


#: Leading bytes carried for magic-byte detection; enough for every signature
#: platform.containment recognises.
MAGIC_HEADER_BYTES = 64


@dataclass(frozen=True)
class UploadedFile:
    """What upload validation needs about one uploaded file.

    The bytes are not buffered in this record. Registration receives either the CLI's
    source path or the multipart parser's seekable spool and copies it in bounded chunks
    through ProjectRoot.
    """

    filename: str
    #: The leading bytes, enough for magic-byte detection.
    head: bytes
    #: The real size as the multipart parser measured it, not the number of bytes read.
    size_bytes: int
    #: CLI source path, or the already-spooled multipart file stream.
    source_path: Path | None = None
    stream: BinaryIO | None = field(default=None, repr=False, compare=False)


_SETUP_STAGE_IDS = frozenset(stage.stage_id for stage in STAGE_REGISTRY)


@dataclass(frozen=True)
class Operation:
    name: str
    method: str
    path: str
    summary: str
    mutating: bool
    adapter: str
    request_model: type[BaseModel] | None
    invoke: Callable[[Any, dict[str, Any]], Any]
    #: Declares a multipart surface carrying uploaded files instead of a JSON body.
    upload: bool = False
    #: Restricts approvals to creator-authored CLI calls unless explicitly configured.
    creator_only: bool = False
    #: The successful JSON response includes one or more base64-encoded images.
    returns_images: bool = False
    #: Setup stages an agent-facing tool cannot usefully operate without (all are required).
    requires_stages: tuple[str, ...] = ()
    #: One alternative group: at least one named setup stage must be ready.
    requires_any_stages: tuple[str, ...] = ()
    #: Dump validated payloads with `exclude_unset=True` so omitted optional fields do not shadow fallbacks.
    exclude_unset: bool = False

    def __post_init__(self) -> None:
        unknown = sorted((set(self.requires_stages) | set(self.requires_any_stages)) - _SETUP_STAGE_IDS)
        if unknown:
            raise ValueError(
                f"operation {self.name!r} requires unknown setup stage(s): "
                f"{', '.join(unknown)}"
            )


def _call(name: str) -> Callable[[Any, dict[str, Any]], Any]:
    def invoke(context: Any, payload: dict[str, Any]) -> Any:
        return context.invoke(name, payload)

    return invoke


def path_parameters(path: str) -> list[str]:
    """The ``{name}`` segments of a route path, in order."""
    return [part[1:-1] for part in path.split("/") if part.startswith("{") and part.endswith("}")]


# This is the sole operation list. OpenAPI, CLI commands, and tool definitions
# are generated from these entries.
OPERATIONS = (
    Operation("health", "GET", "/health", "Check API liveness and whether queued jobs are verified to outlive the AI session. If jobs_outlive_ai_session is false, lifetime_warning says whether a Windows kill-on-close Job Object will stop the server or its lifetime could not be determined. Set detailed=true for environment readiness checks.", False, "api", HealthQuery, _call("health")),
    Operation("doctor", "GET", "/doctor", "Check local pipeline binaries, ComfyUI availability and machine resources. Set deep=true for additional diagnostics.", False, "platform.doctor", DoctorQuery, _call("doctor")),
    Operation("setup_status", "GET", "/setup-status", "Inspect per-stage readiness, settings paths, and next steps without side effects, starting workers, or writing files; agy readiness runs only agy --help. Includes a cheap cached top-level GPU visibility and memory-admission check; a blocked GPU makes overall status incomplete. Sketchfab downloads are optional: search and preview work without a token, while model acquisition needs a configured token.", False, "platform.setup", None, _call("setup_status")),
    Operation("create_project", "POST", "/projects", "Create a project. payload is a bare Project, not wrapped: project_id (also its directory name) and title are required; output_profile is optional and omitted means clean, undegraded output (no look is selected implicitly). story_brief, style_defaults, and default_duration_sec (default 180) are optional. Seeds three starter camera and post profile pairs (consumer-2002: handheld consumer camcorder; dvr-2005: colour DVR security camera; low-light-bw: night monochrome security camera) and installs the pinned DejaVu Sans Mono font and licence. Before build_scene, set a camera profile's camera_position to [x, y, z] metres in the Location's coordinates with create_camera_profile or revise_camera_profile. Answers 409 if the project already exists." + _PLAYBACK_OVERLAY_GUIDANCE, True, "service.dependencies.create_project / store", Project, _call("create_project")),
    Operation("create_camera_profile", "POST", "/projects/{project_id}/camera-profiles/{camera_id}", _CREATE_CAMERA_PROFILE_SUMMARY, True, "service.dependencies.create_camera_profile_from_base", CameraProfileCreation, _call("create_camera_profile")),
    Operation("create_post_profile", "POST", "/projects/{project_id}/post-profiles/{profile_name}", "Create a PostProfile: a versioned video degradation chain (FFmpeg stages, pinned binaries, overlay, encode quality: preset, crf, pix_fmt, threads). Frame rate, resolution, aspect ratio, artifact schedule, and codec live on CameraProfile. payload {post_profile: PostProfile}: name must match profile_name and semver must be MAJOR.MINOR.PATCH. Profiles are never overwritten; an existing name answers 409. For a consumer-2002 camcorder clock overlay, include scale (640x480), fps (30), select (drop+freeze), setpts (clock), drawtext (element='clock', camera_id, clock_epoch, fontsize, x, y, composite_stage='in_recording'|'on_playback'), setpts (output), noise, matching overlay (font_relative='assets/fonts/overlay.ttf'), encode (preset='medium', crf=30, pix_fmt='yuv420p', threads=1), and pinned_binaries.ffmpeg copied from post_profiles/consumer-2002.json; see shotwright://references/camera-profile-fields for the full worked JSON example." + _NTSC_PIPE_PIN_GUIDANCE + _PLAYBACK_OVERLAY_GUIDANCE, True, "service.dependencies.create_post_profile", PostProfileCreation, _call("create_post_profile")),
    Operation("create_audio_post_profile", "POST", "/projects/{project_id}/audio-post-profiles/{profile_name}", "Create an audio post profile: a versioned, seeded voice degradation chain, pinned to the installed FFmpeg", True, "service.audiopost", AudioPostProfileCreation, _call("create_audio_post_profile"), requires_stages=("ffmpeg",)),
    Operation("create_episode", "POST", "/projects/{project_id}/episodes", "Create an episode in an existing project. payload {episode: Episode}: episode_id, project_id (must match the path), number (1 or more) and duration_target_sec (the authoritative runtime). Shots are added later by propose_shots or derive_script_scene_plan. An existing episode_id answers 409.", True, "service.dependencies.create_episode", EpisodeCreation, _call("create_episode")),
    Operation("create_location", "POST", "/projects/{project_id}/locations/{location_id}", "Create a standalone Location, indoors or outdoors. Its structure comes from build_script; source or generate props separately and place them with placements. Set `script_source_location_id` and optionally `script_source_version` to copy another project Location's script, structure assets and material bindings at submission; omit `location.build_script` when copying. Optionally apply `script_patch` to that copied script; each old_text must match once. Fields supplied in `location` override copied fields. The reply adds `script_source: {location_id, version}`; missing bound assets are named. Use a Script blueprint for Script-owned Locations. Read shotwright://references/location-scripts.", True, "service.dependencies.create_location", LocationCreation, _call("create_location"), exclude_unset=True),
    Operation("revise_location", "POST", "/projects/{project_id}/locations/{location_id}/revise", "Revise a Location with `changes`, `location`, `script_patch`, a script source, or placement operations. Set `script_source_location_id` and optionally `script_source_version` to copy another project Location's script, structure assets and material bindings; the copy is fixed at submission, and `script_patch` applies after it. On revise, `structure_asset_ids` keeps target-only assets after the source's list without duplicates unless `structure_asset_ids` is sent explicitly. Explicit fields in `changes` or `location` override copied fields; placement operations apply to the current head placements. The reply adds `script_source: {location_id, version}` when used, with `kept_structure_asset_ids` and `dropped_material_overrides` when non-empty. In `changes` and `location`, non-empty model objects recursively merge; lists, mappings, scalars, and null replace. `placements` is always a whole-list replacement in these forms. Use `placement_edits: [{index, set: {...}}]` for partial per-placement merges, `placement_additions` to append placements, and `placement_removals: [index, ...]` to remove them; indices refer to the current head list. An asset swap uses the new asset's registered nominal dimensions when it has them, else keeps the old ones; other omitted fields stay. Added placements can omit dimensions when the registered asset has nominal or measured dimensions. Placement operations can combine with `changes` for other fields, but not with `changes.placements`, `location`, or `script_patch`. Each script_patch old_text must occur exactly once in its selected script; full script replacement remains available through changes/location. Send expected_version; version and supersedes are derived. The `location` reply is compact: id, version, expected_version, changed_fields, build_script_fingerprint, placement_count, and changed_placements with indexes. Use get_location for all placements, the full SHA-256 and source path; pass include_script=true for source text and light definitions. Revisions invalidate dependent Shots in every Episode. Read shotwright://references/location-scripts.", True, "service.dependencies.revise_location", LocationRevision, _call("revise_location"), exclude_unset=True),
    Operation("get_location", "GET", "/projects/{project_id}/locations/{location_id}", "Read the current Location, placements, assets, material and environment bindings, and build_script hash/path. Pass include_script=true for source text. Includes expected_version for revise_location.", False, "store", LocationReadQuery, _call("get_location")),
    Operation("list_projects", "GET", "/projects", "List every project as its full Project record (read-only). Start here to find a project_id.", False, "store", None, _call("list_projects")),
    Operation("load_project", "GET", "/projects/{project_id}", "Load one project's Project record (read-only); answers 404 if it does not exist.", False, "store", None, _call("load_project")),
    Operation("get_episode", "GET", "/projects/{project_id}/episodes/{episode_id}", "Read the Episode and compact Script/Shot heads; Shots follow story order and show their newest visual output id. Heads include expected_version mutation tokens. For derive_script_scene_plan, map the Episode token to expected_episode_version and each Shot token into expected_shot_versions.", False, "store", None, _call("get_episode")),
    Operation("get_script", "GET", "/projects/{project_id}/episodes/{episode_id}/scripts/{script_id}", "Read the full current Script and its expected_version token for revise_script or derive_script_scene_plan.", False, "store", None, _call("get_script")),
    Operation("get_shot", "GET", "/projects/{project_id}/episodes/{episode_id}/shots/{shot_id}", "Read the full Shot and resolved CameraProfile/Location heads with ids, content versions and expected_version tokens. Use each token for its matching revise call or derivation map.", False, "store", None, _call("get_shot")),
    Operation("get_camera_profile", "GET", "/projects/{project_id}/camera-profiles", "With camera_id, read the full current CameraProfile. Omit camera_id for compact project profile summaries. Each profile includes expected_version for revise_camera_profile.", False, "store", CameraProfileReadQuery, _call("get_camera_profile")),
    Operation("install_default_overlay_font", "POST", "/projects/{project_id}/assets/fonts/install-default", "Install the pinned DejaVu Sans Mono font and licence into an existing project at assets/fonts/overlay.ttf and assets/fonts/LICENSE-DejaVu.txt (already installed by create_project). Payload is optional. Succeeds idempotently if the pinned files already match; answers 409 naming the file and hashes if an existing file differs. Set PostProfile.overlay.font_relative to 'assets/fonts/overlay.ttf' when creating a PostProfile.", True, "service.dependencies.install_default_overlay_font", EmptyRequest, _call("install_default_overlay_font")),
    Operation("draft_script", "POST", "/projects/{project_id}/episodes/{episode_id}/scripts/draft", _DRAFT_SCRIPT_SUMMARY, True, "service.dependencies.draft_script", ScriptDraft, _call("draft_script")),
    Operation("revise_script", "POST", "/projects/{project_id}/episodes/{episode_id}/scripts/{script_id}/revise", _REVISE_SCRIPT_SUMMARY, True, "service.dependencies.revise_script_fields", ScriptRevision, _call("revise_script")),
    Operation("derive_script_scene_plan", "POST", "/projects/{project_id}/episodes/{episode_id}/scripts/{script_id}/derive", "Turn Script beats into Shots and create or revise only this Script's Location blueprints. Each can be any interior or exterior: build_script creates its structure and asset tools supply props. Use explicit reuse references for shared Locations; derivation never revises them. Pass mutation tokens from read tools: Script.expected_version as expected_version, Episode.expected_version as expected_episode_version, and Shot/Location tokens in their expected_* maps. New Shot ids may be omitted (they default to 0). Read shotwright://references/location-scripts.", True, "service.script_authoring.derive_script_scene_plan", ScriptDerivationRequest, _call("derive_script_scene_plan")),
    Operation("list_episode_credits", "GET", "/projects/{project_id}/episodes/{episode_id}/credits", "List the licence credits for every asset in an episode's built scenes and current Timeline audio tracks. The result has a top-level publication_blockers list, including generated assets pending creator clearance or an unsuitable reuse scope. Read-only, but it fails unless every shot in the episode already has a build_scene output.", False, "service.credits.collect_episode_credits", None, _call("list_episode_credits")),
    Operation("propose_shots", "POST", "/projects/{project_id}/episodes/{episode_id}/shots/propose", _PROPOSE_SHOTS_SUMMARY, True, "service.dependencies.propose_shots", ShotProposal, _call("propose_shots")),
    Operation("revise_shot", "POST", "/projects/{project_id}/episodes/{episode_id}/shots/{shot_id}/revise", _REVISE_SHOT_SUMMARY, True, "service.dependencies.revise_shot_fields", ShotRevision, _call("revise_shot")),
    Operation("search_assets", "GET", "/projects/{project_id}/assets/search", "Search Poly Haven (CC0 models, textures and HDRIs) or Sketchfab (CC0 or CC-BY-4.0 models); writes nothing. Params: q (required), provider (polyhaven or sketchfab), asset_type (model, texture or hdri), limit (1-50), page (1-3), categories (slugs from list_asset_categories), and downloadable_only (default false; when true, return only results downloadable with the current provider configuration). Each result has downloadable, an optional download_note, source_asset_id, licence, attribution and thumbnail_url; Poly Haven texture results also list exact available_maps accepted by acquire_asset. Pass source_asset_id to asset_preview or acquire_asset. Sketchfab search and previews are public; without a token, Sketchfab results have downloadable=false with a short reason.", False, "service.sourcing.search_assets", AssetSearchRequest, _call("search_assets")),
    Operation("list_asset_categories", "GET", "/projects/{project_id}/assets/categories", "List the category slugs a provider offers for an asset_type (Sketchfab offers models only), for filtering search_assets. Read-only.", False, "service.sourcing.list_asset_categories", AssetCategoryRequest, _call("list_asset_categories")),
    Operation("asset_preview", "GET", "/projects/{project_id}/assets/preview", "Fetch one search result's thumbnail as an image (JPEG, PNG or WebP, at most 2 MiB and 2048 px) so you can look at it before acquiring. Params: provider and source_asset_id (for Sketchfab, the 32-hex model uid). Read-only.", False, "service.sourcing.preview_asset", AssetPreviewRequest, _call("asset_preview")),
    Operation("acquire_asset", "POST", "/projects/{project_id}/assets/acquire", "Download one provider asset and register a project Asset with its licence and attribution. Send provider, source_asset_id from search_assets, expected_version=0, matching asset_type, and optional asset_id. Poly Haven texture results list the exact provider map names accepted as `map` or in `maps` (examples include `Diffuse`, `nor_gl`, and `Rough`; common aliases such as Roughness or Normal are accepted); use `all_maps: true` to acquire every available texture map at the chosen resolution in one call. Map sets return `{assets:[...], asset_id_mappings:[...]}`, one Asset per map. The mappings connect the requested `asset_id` to each final ID. Texture-map IDs may be suffixed; use the returned Asset `asset_id` values for later placement. Texture formats are jpg/png. Poly Haven HDRIs use only map `hdri` and format hdr or exr. Invalid map names return the valid names for that asset. Poly Haven models are repacked as GLB; when readable, the Asset includes measured native bounds in Location metres. `front_axis` is semantic only when reliable source metadata supplies it; measured bounds alone leave the semantic front unknown. The glTF +Z to Location -Y forward mapping is an import coordinate convention, not the model's front; inspect the provider source or preview before choosing a facing. If bounds are unavailable, call measure_asset. Paths follow type: `assets/models/<id>/`, `assets/textures/<id>/`, or `assets/hdris/<id>/`. Sketchfab acquisition needs a token: configure `[credentials].sketchfab` with the name of an environment variable that holds it (for example `SKETCHFAB_TOKEN`), or set `asset_providers.sketchfab_token_file` to a private text file containing the token. Never put the token itself in `settings.toml`. Sketchfab refuses licences other than CC0-1.0 or CC-BY-4.0.", True, "service.sourcing.acquire_asset", AssetAcquireRequest, _call("acquire_asset")),
    Operation("asset_browser", "GET", "/projects/{project_id}/assets/browser", "Render an HTML page for a person: provider search results with thumbnails and licences, plus the project's registered assets and credits. Takes the search_assets params, including downloadable_only (default false), but q is optional; without it the page shows only the saved assets. Use search_assets for structured results.", False, "service.sourcing.search_assets", AssetBrowserRequest, _call("asset_browser")),
    Operation("search_freesound", "GET", "/projects/{project_id}/assets/freesound/search", "Search Freesound for audio effects and ambience. Returns only supported CC0 and CC-BY metadata and a safe preview URL; the search writes nothing. Configure [freesound].api_terms_basis for the applicable API terms.", False, "service.freesound.search_freesound", FreesoundSearchRequest, _call("search_freesound"), requires_stages=("freesound",)),
    Operation("acquire_freesound_sound", "POST", "/projects/{project_id}/assets/freesound/acquire", "Fetch fresh Freesound metadata, refuse unsupported licences or channel counts, download and normalize the original to a contained WAV, then register its licence, attribution and source hashes. Send sound_id and expected_version=0; asset_id defaults to freesound-{sound_id}.", True, "service.freesound.acquire_freesound_sound", FreesoundAcquireRequest, _call("acquire_freesound_sound"), requires_stages=("freesound", "ffmpeg")),
    Operation("create_asset", "POST", "/projects/{project_id}/assets", "Register one permitted uploaded project asset; include the provenance and voice consent required for its type.", True, "service.assets.register_asset", AssetRegistration, _call("create_asset"), upload=True),
    Operation("build_location", "POST", "/projects/{project_id}/locations/{location_id}/build", "Queue the accepted Location version's build_script inside the Windows AppContainer sandbox (single-attempt, runs until done or cancelled). Send expected_version and up to six preview_views. A later Location revision does not change this build; it remains a receipt for the accepted version and its report says whether that version was still current at completion. If GPU admission or measurement is unavailable, build_location runs its structure preview on CPU and returns a warning; scene builds, renders, and generation still require GPU admission. Location previews show the script-built structure and lights only; they do not include placed props. build_scene reuses a verified structure build when the current script and bound structure assets match; it always builds the Shot scene from current placements and other bindings. Wait with wait_for_job (re-call while progressing) or stop with cancel_job, then inspect the hash-verified report with get_location_build_report. Read shotwright://references/location-scripts.", True, "script-built Location adapter", LocationBuildBody, _call("build_location"), requires_stages=("blender", "location_sandbox")),
    Operation("get_location_build_report", "GET", "/projects/{project_id}/locations/{location_id}/builds/{run_id}", "Read the compact hash-verified Location build summary first: status, warnings, per-view luma statistics, image references, overall/content bounds, and optional declared interior regions with their canonical SHA-256. The structure_blend_sha256 binds the report to the exact built .blend. A queued or running build returns not_finished with its job_id and state; a failed build names its job. Previews show the script-built structure and lights only, not placed props; use build_scene with placements and then render_preview/render_master to inspect the dressed set. Logs are omitted by default; pass include_logs=true to return one combined log. Pass detail='objects' (with objects_offset/objects_limit) to paginate the per-object list.", False, "service.runner", LocationBuildReportQuery, _call("get_location_build_report"), returns_images=True),
    Operation("build_scene", "POST", "/projects/{project_id}/episodes/{episode_id}/shots/{shot_id}/scene", "Build the Shot scene on the script-built interior or exterior Location version that is current when this job is accepted. Add asset-tool props through placements, then materials, environment, anomaly/figure, and camera. Set camera_position to [x, y, z] metres in the Location's coordinates with create_camera_profile or revise_camera_profile. Its default wait_for_job/report_jobs result has compact warning counts for support gaps, intersections, fit scaling over 1.25:1, and declared interior-region clearance or footprint warnings. Use detail=true on wait_for_job or report_jobs for the full per-placement and per-frame geometry report. Declare optional axis-aligned regions with declare_interior_region in the Location build_script; these checks only warn. Duration grows with placed prop count and frames (builds with placed props can take minutes). Payload is optional; resource fields are required_vram_gb, required_ram_gb, required_disk_gb, or resources. Run build_location first unless a verified prior structure has matching script and bound structure assets. Each build_scene includes current placements, materials, environment, anomaly/figure, and camera; a Location edit still needs a new Shot scene. Later Shot or Location revisions do not change a queued request; its result names the rendered Shot and Location versions and remains bound to their retained files and checksums. Read shotwright://references/location-scripts.", True, "scene builder adapter", ShotResourceRequest, _call("build_scene"), requires_stages=("blender",), exclude_unset=True),
    Operation("render_preview", "POST", "/projects/{project_id}/episodes/{episode_id}/shots/{shot_id}/preview", "Render a quick framing preview from the built scene. Payload is optional. By default this is a flat-grey Workbench view for composition, not a photographic look; use render_still for realistic lighting and materials. Explicit engine/samples are honored: Workbench is flat-grey and has no path samples; choose EEVEE or Cycles to set samples. The default long edge is 640 px at the master's display aspect. Optional width/height (each 4..65,536 px, up to 50 million pixels total so the completed wait_for_job response can return a viewable image), display_aspect_ratio, and fps override the quick preview defaults. At acceptance, requires a build_scene output for the current Shot and Location versions and Shot status blocking. A queued request stays pinned to those versions and their checked files; its result names the Shot and Location versions.", True, "preview renderer adapter", RenderPreviewRequest, _call("render_preview"), requires_stages=("blender",), exclude_unset=True),
    Operation("render_still", "POST", "/projects/{project_id}/episodes/{episode_id}/shots/{shot_id}/still", "Queue one photographic still from the built Shot scene; this does not render a video or change Shot lifecycle. Payload is optional. Defaults to Cycles on the selected NVIDIA GPU, 384 samples with adaptive sampling (0.01 threshold), 12 bounces, denoising with OpenImageDenoise then OptiX fallback, AgX/scene look, a 1024 px long edge at the master's display aspect, and 16-bit PNG. Choose EEVEE with samples/ray tracing/denoise options, or Cycles with samples/adaptive_sampling/adaptive_threshold/max_bounces/denoise/denoiser. Set width and height together (each 4..65,536 px, up to 50 million pixels total), optional display_aspect_ratio, one-based frame, view_transform/look/exposure/gamma. Omitted color settings preserve the built scene. Wait for the job; its compact result contains output_id, image_path, and the submitted Shot and Location versions, and the wait response includes the viewable PNG as an image block. Requires a built scene for the current versions at acceptance; later revisions do not alter the queued request. Still jobs do not change Shot lifecycle.", True, "still renderer adapter", RenderStillRequest, _call("render_still"), requires_stages=("blender",), exclude_unset=True),
    Operation("render_master", "POST", "/projects/{project_id}/episodes/{episode_id}/shots/{shot_id}/master", "Render the shot's full master with Blender from the built scene. Omitted dimensions, display aspect and fps follow the CameraProfile; override width/height together (each 4..65,536 px, up to 100 million pixels total), display_aspect_ratio (for example 16:9), fps, engine (Cycles or EEVEE) and samples. Deterministic FFV1 encoding is retained. Payload is optional; resource reservations are also supported. Requires shot status blocking (or building, or failed for a retry), a build_scene output for the current versions at acceptance, and framing approved or not required; moves the current Shot to building. A queued request remains pinned to its accepted Shot and Location versions after later revisions, and its result names both versions. A shot already in review needs a revise_shot successor and a new build before it can be rendered again. Follow it with degrade_media.", True, "master renderer adapter", RenderMasterRequest, _call("render_master"), requires_stages=("blender", "ffmpeg"), exclude_unset=True),
    Operation("register_external_master", "POST", "/projects/{project_id}/episodes/{episode_id}/shots/{shot_id}/masters/register", "Register a contained, hash-verified external Blender master and retain its .blend source as provenance. Provide expected_version as the ShotOutput ledger token (0 when empty), shot_version, project-relative video_path and source_scene_path, their lowercase SHA-256 digests, blender_version, and rights_basis. Rights evidence is always recorded, but publication clearance requires rights_basis to start exactly with `cleared: ` followed by nonblank evidence; arbitrary evidence remains recorded and blocks publication. The video must be one readable MKV, MP4, or MOV video stream. This appends a MASTER receipt without changing Shot lifecycle state.", True, "service.master_import.register_external_master", MasterImportBody, _call("register_external_master"), requires_stages=("ffmpeg",)),
    Operation("generate_media", "POST", "/projects/{project_id}/media/generate", "Generate still media for a Shot. Send shot_id and request with a nonblank prompt and optional run_id, width, and height; or send a full request with models, keeping shot_id at the top level. Omitting request.models uses the pinned default profile (Z-Image Base + RealGen V2 at 0.6); profile may be z_image_realgen or z_image. Optional limits are required_vram_gb, required_ram_gb, required_disk_gb, or resources.", True, "media generation adapter", GenerateMediaRequestBody, _call("generate_media"), requires_stages=("comfyui",), exclude_unset=True),
    Operation("generate_prop_reference", "POST", "/projects/{project_id}/props/references", "Queue one generated prop reference image (about 3-5 min; runs until done or cancelled). subject is limited to 300 characters and the optional prompt to 1000; measurements in the text often give diagrams instead of photographs, so describe what it looks like. Wait with wait_for_job, then inspect it with get_prop_reference before generate_prop_mesh or create_texture_from_reference.", True, "service.props", PropReferenceBody, _call("generate_prop_reference"), requires_stages=("comfyui",)),
    Operation("generate_prop_mesh", "POST", "/projects/{project_id}/props/meshes", "Queue one TRELLIS.2 mesh from a prop reference created by generate_prop_reference (6-27 min observed, often about 12; runs until done or cancelled). Wait with wait_for_job (re-call while progressing) or stop it with cancel_job, then call render_prop_turntable to choose its facing before registration.", True, "service.props", PropMeshBody, _call("generate_prop_mesh"), requires_stages=("trellis",)),
    Operation("render_prop_turntable", "POST", "/projects/{project_id}/props/meshes/{run_id}/turntable", "Queue a new immutable four-view Blender turntable for a completed mesh run (about 20 s; queued in the short class ahead of long jobs). Payload is optional. Call wait_for_job, then call get_prop_turntable; the front is the side facing the camera, so pass the yaw whose cell shows the front to register_prop.", True, "service.props", PropTurntableBody, _call("render_prop_turntable"), requires_stages=("blender",)),
    Operation("register_prop", "POST", "/projects/{project_id}/props/meshes/{run_id}/register", "Register a completed mesh as a model Asset using the selected turntable_run_id, front_yaw_deg and nominal dimensions. Then place the asset in a Location; the worker applies its facing before fitting it to AssetPlacement.dimensions.", True, "service.props", RegisterPropBody, _call("register_prop")),
    Operation("generate_surface_maps", "POST", "/projects/{project_id}/props/surface-maps", "Queue MatFuse material maps as one material Asset (about 1.5 min). prompt is limited to 300 characters. Call wait_for_job, then inspect the labelled maps and approximate side-lit swatch with get_surface_map_preview before assigning surface_detail; it uses the normal and roughness maps.", True, "service.props", SurfaceMapsBody, _call("generate_surface_maps"), requires_stages=("matfuse",)),
    Operation("get_prop_reference", "GET", "/projects/{project_id}/props/references/{asset_id}", "Read and verify one generated prop reference image after generate_prop_reference completes; a queued or running job returns not_finished with its job_id and state, and a failed job is named. Inspect it before generate_prop_mesh or create_texture_from_reference.", False, "service.props", None, _call("get_prop_reference"), returns_images=True),
    Operation("create_texture_from_reference", "POST", "/projects/{project_id}/props/textures", "Create a texture Asset from a generated prop reference inspected with get_prop_reference. Send reference_asset_id, physical_size_m [width, height] in metres, optional asset_id and crop_rect [left, top, right, bottom] in normalized 0..1 image coordinates (top-left origin), optional tiling_intent (single_use, repeat, or seamless; metadata only), and expected_version=0. Returns the registered texture Asset including its asset_id, checksum and source provenance. Use its ID in Location.structure_asset_ids or material_overrides.", True, "service.props", CreateTextureFromReferenceBody, _call("create_texture_from_reference")),
    Operation("get_prop_turntable", "GET", "/projects/{project_id}/props/turntables/{turntable_run_id}", "Read and verify one immutable turntable sheet after render_prop_turntable completes; a queued or running job returns not_finished with its job_id and state, and a failed job is named. The front is the side facing the camera; pass the yaw whose cell shows the front to register_prop.", False, "service.props", None, _call("get_prop_turntable"), returns_images=True),
    Operation("get_surface_map_preview", "GET", "/projects/{project_id}/props/surface-maps/{material_asset_id}/preview", "Read verified material maps as one labelled sheet with an approximate low side-lit swatch. It is not a Blender render. Inspect after generate_surface_maps and before assigning surface_detail.", False, "service.props", None, _call("get_surface_map_preview"), returns_images=True),
    Operation("degrade_media", "POST", "/projects/{project_id}/episodes/{episode_id}/shots/{shot_id}/degrade", "Apply the PostProfile degradation to the shot's latest master. Payload is optional; the request is rebuilt from stored state, with optional record_version, shot_version, request (shot_id, shot_version), required_vram_gb, required_ram_gb, required_disk_gb, or resources. Requires a render_master output for the current shot version and shot status building or post_stale; post_stale moves to building before FFmpeg, reuses the existing master without rendering, and success moves the shot to review. Active analog_artifacts runs the pinned, single-threaded ntsc-rs stage after camera effects and before encode; a missing or mismatched binary fails before the run starts. In-recording overlays fit storage_resolution and pass through tape; on_playback clocks stay crisp and are drawn during assemble_cut at cut resolution. Install a missing default font with install_default_overlay_font." + _NTSC_PIPE_PIN_GUIDANCE, True, "PostProfile adapter", DegradeMediaRequest, _call("degrade_media"), requires_stages=("ffmpeg",), exclude_unset=True),
    Operation("assemble_cut", "POST", "/projects/{project_id}/episodes/{episode_id}/cut/assemble", "Assemble an Episode cut as a queued CPU FFmpeg job. Payload is optional. The cut binds the exact Shot outputs and optional audio Assets by SHA-256. Send audio_tracks as an ordered list of registered project-relative WAV paths aligned to cut time zero. Omit audio_tracks to keep the current Timeline tracks or send an empty list for a video-only cut. Use generate_stable_audio, Freesound (search_freesound/acquire_freesound_sound), or recorded audio (create_asset) for audio; reserve generate_episode_sound only for a faint technical bed under real sound. Send credit_card_duration_sec (positive, default 5.0) and required_disk_gb (default 0). Every Shot must be in review or approved with a degraded output for its current version. The full completed job result includes top-level publication_blockers; use wait_for_job or report_jobs with detail=true to read them. These do not prevent cut assembly. Find the completed cut in list_cuts, inspect it with inspect_output, and approve it with approve_cut." + _PLAYBACK_OVERLAY_GUIDANCE, True, "episode cut assembly adapter", CutAssemblyRequest, _call("assemble_cut"), requires_stages=("ffmpeg",)),
    Operation("create_reference", "POST", "/projects/{project_id}/references", "Add a private hosted-video reference for annotation. Supply a Reference and expected_version=0. Hosted links are stored without fetching.", True, "service.references", ReferenceCreation, _call("create_reference")),
    Operation("upload_reference", "POST", "/projects/{project_id}/references/upload", "Add one private image or video using multipart files and a JSON-encoded reference_json. Use expected_version=0.", True, "service.references", ReferenceUpload, _call("upload_reference"), upload=True),
    Operation("list_references", "GET", "/projects/{project_id}/references", "List active private references and their mutation tokens. Optionally filter by owner_scope.", False, "service.references", ReferenceListQuery, _call("list_references")),
    Operation("get_reference", "GET", "/projects/{project_id}/references/{reference_id}", "Read one private reference. Supply version to read retained history.", False, "service.references", HistoryQuery, _call("get_reference")),
    Operation("revise_reference", "POST", "/projects/{project_id}/references/{reference_id}/revise", "Append a reference annotation version using the current expected_version. Retains the bound media bytes.", True, "service.references", ReferenceRevision, _call("revise_reference")),
    Operation("remove_reference", "POST", "/projects/{project_id}/references/{reference_id}/remove", "Remove a reference from the active board with the current expected_version. Retains its history.", True, "service.references", ReferenceRemoval, _call("remove_reference")),
    Operation("sample_references", "POST", "/projects/{project_id}/references/sample", "Return a bounded sample of frames and measured media traits from a private mood reference. Hosted annotations have no inspected frames.", True, "service.references", ReferenceSampling, _call("sample_references"), returns_images=True),
    Operation("get_style_bible", "GET", "/projects/{project_id}/style-bible", "Read the editable project style bible. Supply version to read retained history.", False, "service.references", HistoryQuery, _call("get_style_bible")),
    Operation("write_style_bible", "POST", "/projects/{project_id}/style-bible", "Create or append an editable style bible and its mood-reference evidence. Supply the current expected_version, or zero for creation.", True, "service.references", StyleBibleWrite, _call("write_style_bible")),
    Operation("approve_style_bible", "POST", "/projects/{project_id}/style-bible/approve", "Creator-only approval of the current style bible. Use record_review with target_kind style_bible, then supply its review_id and the current expected_version.", True, "service.approval.approve_style_bible", StyleBibleApproval, _call("approve_style_bible"), creator_only=True),
    Operation("generate_episode_sound", "POST", "/projects/{project_id}/assets/audio/procedural", "Generate a synthetic procedural audio stem as a registered mono 48 kHz WAV. Procedural audio sounds fake and unrealistic; prefer generate_stable_audio, search_freesound/acquire_freesound_sound, or registered recorded audio (create_asset). Limit this tool to faint technical beds (a quiet noise floor or mains hum) under real sound — never footsteps, breath, wind, voices, impacts, or foreground cues.", True, "service.episode_sound", EpisodeSoundRequest, _call("generate_episode_sound")),
    Operation("generate_h3_candidate", "POST", "/projects/{project_id}/episodes/{episode_id}/shots/{shot_id}/h3-candidates", "Generate an opt-in MiniMax H3 audiovisual candidate", True, "service.minimax_h3", H3GenerateBody, _call("generate_h3_candidate"), requires_stages=("minimax_h3", "ffmpeg")),
    Operation("list_h3_candidates", "GET", "/projects/{project_id}/episodes/{episode_id}/shots/{shot_id}/h3-candidates", "List immutable H3 candidate receipts", False, "store", None, _call("list_h3_candidates")),
    Operation("promote_h3_candidate", "POST", "/projects/{project_id}/episodes/{episode_id}/shots/{shot_id}/h3-candidates/{candidate_id}/promote", "Promote an approved H3 candidate to a production output", True, "service.minimax_h3", H3PromoteBody, _call("promote_h3_candidate")),
    Operation("cancel_h3_candidate", "POST", "/projects/{project_id}/episodes/{episode_id}/shots/{shot_id}/h3-candidates/{job_id}/cancel", "Cancel an H3 candidate job", True, "jobs.queue", H3CancelBody, _call("cancel_h3_candidate")),
    Operation("inspect_h3", "GET", "/models/minimax-h3", "Inspect configured MiniMax H3 runtime", False, "service.minimax_h3", None, _call("inspect_h3")),
    Operation("inspect_tts", "GET", "/models/tts", "Inspect configured text-to-speech runtime (IndexTTS-2)", False, "service.tts", None, _call("inspect_tts")),
    Operation("inspect_stable_audio", "GET", "/models/stable-audio", "Inspect Stable Audio enablement and configured pin file presence/size without hashing weights or launching ComfyUI.", False, "service.stable_audio", None, _call("inspect_stable_audio")),
    Operation("generate_stable_audio", "POST", "/projects/{project_id}/episodes/{episode_id}/shots/{shot_id}/audio/stable-audio", "Queue a deterministic, shot-bound Stable Audio 3 Medium generated WAV take. Send prompt, optional negative_prompt, seconds, seed, optional steps/cfg/sampler and expected_version (the current Shot mutation token). The immutable take does not change Shot status; its rights basis is the Stability AI Community License.", True, "service.stable_audio", StableAudioBody, _call("generate_stable_audio"), requires_stages=("stable_audio", "ffmpeg")),
    Operation("generate_indextts2_speech", "POST", "/projects/{project_id}/episodes/{episode_id}/shots/{shot_id}/speech/indextts2", "Synthesise a diegetic voice take with IndexTTS-2 on the GPU, cloning a consented speaker reference and steering emotion", True, "service.tts", IndexTts2SpeechBody, _call("generate_indextts2_speech"), requires_stages=("indextts2",)),
    Operation("apply_audio_post_profile", "POST", "/projects/{project_id}/episodes/{episode_id}/shots/{shot_id}/speech/post", "Degrade a registered voice take with an AudioPostProfile on the CPU; the result is a new voice Asset with the source take's rights", True, "service.audiopost", AudioPostApplyBody, _call("apply_audio_post_profile"), requires_stages=("ffmpeg",)),
    Operation("inspect_take_pauses", "GET", "/projects/{project_id}/assets/{asset_id}/pauses", "Find the pauses in a registered voice take (read-only, model-free), so an agent can write a performance edit", False, "service.perfedit", PauseDetection, _call("inspect_take_pauses")),
    Operation("apply_performance_edit", "POST", "/projects/{project_id}/episodes/{episode_id}/shots/{shot_id}/speech/edit", "Widen a take's own pauses, add procedural breaths, a gain contour and a false start on the CPU, leaving speech samples bit-identical; the result is a new voice Asset with the source take's rights", True, "service.perfedit", PerformanceEditBody, _call("apply_performance_edit"), requires_stages=("ffmpeg",)),
    Operation("report_jobs", "GET", "/projects/{project_id}/jobs", "List up to 20 newest jobs by default in slim rows: id, type, state, elapsed_sec rounded to 0.01s, times, progress/phase, valued run_id/episode_id/shot_id/target_id identity fields, queued_sec/jobs_ahead/waiting_for queue context, error, outputs and compact warning counts by code. The error field is always present (null when there is no error); failures retain error_kind and error_message, with error_message capped at 250 characters and error.message shown as an 80-character preview. Other null and empty fields are omitted. One output id is returned unless the job reports several; rows keep up to 2 ids and output_ids_omitted counts extras. The full record is available by job_id and detail=true. Use job_id with report_jobs or wait_for_job to read compact detail. include_traceback=true includes tracebacks in listed rows. Filter by state, job_type (one or more known types), or job_id (unique 8+ hex prefixes work); page with limit/offset. Pass a 202 job_id here, to wait_for_job, or to cancel_job. Within a project, queued short jobs (turntables, location/scene builds, stills, previews) go before queued long jobs; submission order holds within each class. Prefer wait_for_job instead of polling.", False, "jobs.queue", JobListQuery, _call("report_jobs")),
    Operation("wait_for_job", "GET", "/projects/{project_id}/jobs/{job_id}/wait", "Wait up to timeout_sec (default 60, max 300) for a job to reach a terminal state without polling. Jobs continue until complete or cancelled. Accepts a full job ID or a unique prefix of at least 8 hex characters. The default result is compact: state, progress, phase, elapsed time, error, output IDs/paths, and deduplicated warning counts with frame ranges. Within a project, queued short jobs (turntables, location/scene builds, stills, previews) go before queued long jobs; submission order holds within each class. Running work is never interrupted, with one project turn and one GPU lane. Short jobs pass long work waiting for the GPU slot, RAM, VRAM or disk before it starts. Agy audio reviews keep their own lane and do not affect project jobs_ahead. elapsed_sec counts only running time; a queued non-AGY project job shows queued_sec, jobs_ahead and, when short of RAM, VRAM or disk, `waiting_for`: it waits (idle Shotwright workers are stopped to make room) until the resource is free; cancel_job ends the wait. Running jobs may report time_in_phase_sec and typical_phase_sec. Set detail=true to include full per-frame result data such as geometry_checks. When render_preview or render_still completes, the response also returns the viewable PNG as an image block.", False, "service.runner.JobRunner.wait_for_job", WaitForJobQuery, _call("wait_for_job"), returns_images=True),
    Operation("record_review", "POST", "/projects/{project_id}/reviews", "Record an immutable creator or agent opinion about an existing target version. Send target_kind, target_id, target_version, optional episode_id, approval_state and comment; the target version must already exist. Returns the dated Review and never changes approval state.", True, "service.approval.record_review", ReviewRecording, _call("record_review")),
    Operation("list_reviews", "GET", "/projects/{project_id}/reviews", "List dated Reviews in a project. Query target_kind, target_id and episode_id as exact-match filters; the project must exist. Returns matching Review records in creation order.", False, "store", ReviewListQuery, _call("list_reviews")),
    Operation("approve_framing", "POST", "/projects/{project_id}/episodes/{episode_id}/shots/{shot_id}/framing/approve", "Creator-only: approve pending framing for a Shot after its preview exists. Send expected_version and optional review_id/comment; framing must be pending and have a current preview. Without review_id, an approving Review is recorded first. Returns the updated Shot. Agent approval requires approvals.agent_may_approve=true; otherwise use the CLI.", True, "service.approval.approve_framing", ApprovalRequest, _call("approve_framing"), creator_only=True),
    Operation("approve_shot", "POST", "/projects/{project_id}/episodes/{episode_id}/shots/{shot_id}/approve", "Creator-only: approve a Shot after its dependencies are current and framing is approved or not required. Send expected_version and optional review_id/comment; the Shot and its exact Review must exist. Without review_id, an approving Review is recorded first. Returns the updated Shot. Agent approval requires approvals.agent_may_approve=true; otherwise use the CLI.", True, "service.approval.approve_shot", ApprovalRequest, _call("approve_shot"), creator_only=True),
    Operation("approve_cut", "POST", "/projects/{project_id}/episodes/{episode_id}/cut/approve", "Creator-only: approve one exact cut from list_cuts after its Timeline is current, its receipt binds the SHA-256 of its Shot-input sidecar, and every Shot in that cut has a current DEGRADED output and is in an approvable state. A cut that predates output binding cannot be approved; reassemble it with assemble_cut. Send expected_version, cut_output_id and optional review_id/comment; without review_id, an approving Review is recorded first. Returns the updated Episode. The creator-only CLI output also lists that cut's publication_blockers. Export can ship only this exact cut. Agent approval requires approvals.agent_may_approve=true; otherwise use the CLI.", True, "service.approval.approve_episode", CutApprovalRequest, _call("approve_cut"), creator_only=True),
    Operation("resume_invalidations", "POST", "/projects/{project_id}/invalidations/resume", "Resume pending dependency invalidation cascades after a partial upstream revision. Payload is optional; pending cascade plans must be valid. Returns the cascade ids resumed (or an empty list when none are pending).", True, "service.dependencies.resume_invalidations", EmptyRequest, _call("resume_invalidations")),
    Operation("revise_camera_profile", "POST", "/projects/{project_id}/camera-profiles/{camera_id}/revise", _REVISE_CAMERA_PROFILE_SUMMARY, True, "service.dependencies.revise_camera_profile_fields", CameraProfileRevision, _call("revise_camera_profile")),
    Operation("cancel_job", "POST", "/projects/{project_id}/jobs/{job_id}/cancel", "Request cancellation of a job pending or active in this JobRunner. Payload is optional; the JobRunner must know the job id. Returns job_id, its current state, and whether cancellation was requested. An active job may remain queued or running until its worker stops and persists terminal receipts; terminal jobs return cancellation_requested=false. A self-owned job this runner lost is recovered from its saved request and returned failed; a recovery failure returns HTTP 409 with its message and leaves the job nonterminal for retry. A dead recorded owner requires reconcile_jobs. A live or ambiguous recorded owner requires cancellation through that process or waiting. A nonterminal job without a complete owner identity cannot be recovered automatically because its complete owner identity was never recorded; it remains protected.", True, "service.runner.JobRunner.cancel", EmptyRequest, _call("cancel_job")),
    Operation("reconcile_jobs", "POST", "/projects/{project_id}/jobs/reconcile", "Reconcile jobs and adapter runtime directories whose recorded owners are provably dead. Jobs with live or unverifiable owners are left unchanged and listed as protected; the response also reports runtime cleanup and stale GPU lease handling. Payload is optional.", True, "service.runner.JobRunner.reconcile_project", EmptyRequest, _call("reconcile_jobs")),
    Operation("list_shot_outputs", "GET", "/projects/{project_id}/episodes/{episode_id}/shots/{shot_id}/outputs", "List verified output receipts for a Shot across its versions. Query optional record_version and kind filters; latest=true returns only the newest matching receipt. The Episode must exist. Default order is oldest to newest.", False, "store", ShotOutputsQuery, _call("list_shot_outputs")),
    Operation("list_cuts", "GET", "/projects/{project_id}/episodes/{episode_id}/cuts", "List verified rendered cut receipts for an Episode. The Episode must exist. Returns its EpisodeOutput records in append order.", False, "store", None, _call("list_cuts")),
    Operation("inspect_output", "GET", "/projects/{project_id}/episodes/{episode_id}/outputs/{output_id}/frame", "Inspect one hash-verified output frame. Query at_sec (finite and non-negative; images ignore it); the output id must exist in the Episode. Preview, still, generated images, masters, degraded videos, generated videos and cuts return a PNG; scene outputs require render_preview.", False, "service.inspect.inspect_output", InspectOutputQuery, _call("inspect_output")),
    Operation("contact_sheet", "GET", "/projects/{project_id}/episodes/{episode_id}/outputs/{output_id}/contact-sheet", "Return a labelled PNG contact sheet from a hash-verified video output. Send frames (2–16), optional ascending times (2–16 seconds values), and mode=frames or difference; the output receipt must exist and identify a supported video. Use with inspect_output to inspect specific times, and record the opinion with record_review.", False, "service.perception.contact_sheet", ContactSheetQuery, _call("contact_sheet"), requires_stages=("ffmpeg",)),
    Operation("measure_output", "GET", "/projects/{project_id}/episodes/{episode_id}/outputs/{output_id}/metrics", "Measure a hash-verified output's container, sampled luma and flicker, saturation, edge energy, active image area, scene changes, and audio loudness (LUFS), range and true peak, or image luma metrics. Send samples (1–60) for video; the output receipt must exist. Returns the metrics; use them alongside contact_sheet or inspect_output before recording an opinion with record_review.", False, "service.perception.measure_output", OutputMetricsQuery, _call("measure_output")),
    Operation("measure_asset", "GET", "/projects/{project_id}/assets/{asset_id}/metrics", "For a model Asset with a local GLB, verify its checksum and return measured native bounds in Location coordinates (including accessor vertex scans when needed), with `up_axis`, `front_axis`, and `forward_axis_convention`. Bounds cannot establish semantic front; if reliable source metadata does not identify it, `front_axis` stays null. The glTF +Z to Location -Y mapping describes import axes only, not which side of the model faces forward. For audio/voice Assets, requires FFmpeg and returns container metrics, loudness (LUFS), range, true peak, and silence intervals. Use these metrics alongside contact_sheet or inspect_output before recording an opinion with record_review. Call this after acquire_asset only when model_geometry is absent.", False, "service.perception.measure_asset", None, _call("measure_asset")),
    Operation("review_audio", "POST", "/projects/{project_id}/audio-reviews", "Queue advisory audio/joint audio-video review with an intent brief. Auto uses ready agy, otherwise Qwen; backend is selectable. Agy takes about 3.5 min per 30 s or 7 min per 3 min. Trust agy for sound timing and realism; verify sound identity, picture claims, text and numbers. Results never grant approval.", True, "service.audio_review", AudioReviewRequest, _call("review_audio"), requires_stages=("ffmpeg",), requires_any_stages=("agy_review", "qwen_review")),
    Operation("get_audio_review", "GET", "/projects/{project_id}/audio-reviews/{audio_review_id}", "Read one audio review record.", False, "service.audio_review", None, _call("get_audio_review")),
    Operation("list_audio_reviews", "GET", "/projects/{project_id}/audio-reviews", "List audio review records newest first, optionally filtered by target_kind and target_id.", False, "service.audio_review", AudioReviewListQuery, _call("list_audio_reviews")),
    Operation("export", "POST", "/projects/{project_id}/export", "Queue a CPU export of an approved episode cut: delivery.mp4 plus a portable project snapshot under exports/{export_id}. Send {episode_id, cut_output_id, expected_version}, using the Episode's mutation token. The selected cut must match the current Timeline, the Episode must carry its exact cut approval, and the receipt must bind the SHA-256 of its Shot-input sidecar. For cuts that predate output binding, reassemble with assemble_cut and approve the new cut. Use the returned job_id with wait_for_job or report_jobs to follow progress, or cancel_job to stop before publication. The compact result includes export_id and package/output/manifest/receipt paths; use wait_for_job or report_jobs with detail=true for the full warnings and publication_blockers. Blockers remain a creator publication decision and do not stop export.", True, "adapters.export.package", ProjectExportRequest, _call("export"), requires_stages=("ffmpeg",)),
)

#: Operations that submit work to the JobQueue and answer 202 with a job record rather
#: than performing the work inline (CONTRACT.md Amendment 5). Declared once, because this
#: set was previously spelled out at three separate call sites: adding `render_master` to
#: the submission gate but not to the two status sites produced a route that queued the
#: job correctly and then reported 200, and only a conformance test caught it.
ASYNC_ADAPTER_OPERATIONS = frozenset({
    "build_location",
    "build_scene",
    "render_preview",
    "render_still",
    "render_master",
    "generate_media",
    "degrade_media",
    "assemble_cut",
    "export",
    "generate_h3_candidate",
    "generate_indextts2_speech",
    "generate_stable_audio",
    "apply_audio_post_profile",
    "apply_performance_edit",
    "review_audio",
    "generate_prop_reference",
    "generate_prop_mesh",
    "render_prop_turntable",
    "generate_surface_maps",
})
