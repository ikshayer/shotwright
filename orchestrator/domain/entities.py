"""The persisted domain model (PRD 10.1).

10.1 is the single normative definition of these fields, so this module mirrors
it directly and deliberately: one module, in the PRD's order, so the
correspondence can be audited by reading them side by side.

Two things here are load-bearing rather than descriptive:

  - `CameraProfile` fields are tagged post-only or rebuild-triggering (4.4).
    The tag lives on the field, so a field cannot be added without classifying
    it, and `invalidation.py` reads the tags back.
  - `Shot.status` is never set directly by an agent pass. `Review` is the only
    writer of approval state (10.1); the shot holds a pointer to the approving
    review, and transitions go through `state.py`.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from datetime import date, datetime
from enum import StrEnum
from fractions import Fraction
from pathlib import PurePosixPath, PureWindowsPath
from typing import Annotated, Any, Literal
from urllib.parse import urlsplit

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    ValidationError,
    ValidationInfo,
    field_serializer,
    field_validator,
    model_serializer,
    model_validator,
)

from .anomaly import AnomalySpec
from .base import (
    Entity,
    EvidenceTier,
    FramingStatus,
    InputKind,
    Invalidation,
    ProductionMethod,
    ReferenceRole,
    ShotStatus,
    VersionedEntity,
    post_only,
    rebuild_triggering,
)

# camera_mode distinguishes fixed-mount ('cctv', never moves) from operated
# ('non_cctv', may move). Camera class and mount are separate axes: a tripod-mounted
# operated camera is 'non_cctv' and should not sway; use a separate mount/motion
# attribute when adding one rather than redefining camera_mode.
CameraMode = Literal["cctv", "non_cctv"]
CAMERA_MOTION_MODEL_SEMVER = "0.1.0"
SUPPORTED_CAMERA_MOTIONS = ("locked", "handheld")
CAMERA_PROFILE_SCHEMA_VERSION = 5
# Defaults that legacy (render semantics v1) profiles were written under; new profiles differ.
LEGACY_V1_RENDER_DEFAULTS: dict[str, Any] = {
    "field_of_view_mm": 12.0,
    "storage_resolution": (640, 480),
    "display_aspect_ratio": "4:3",
    "fps": 12.0,
}
BLENDER_RENDER_MAX_FPS = 240
BLENDER_RENDER_FRAME_LIMIT = 144_000
BLENDER_RENDER_DIMENSION_MIN = 4
BLENDER_RENDER_DIMENSION_MAX = 65_536
BLENDER_RENDER_PIXEL_LIMIT = 100_000_000
BLENDER_IMAGE_INSPECTION_PIXEL_LIMIT = 50_000_000
BLENDER_PREVIEW_PIXEL_LIMIT = BLENDER_IMAGE_INSPECTION_PIXEL_LIMIT
BLENDER_STILL_PIXEL_LIMIT = BLENDER_IMAGE_INSPECTION_PIXEL_LIMIT

_DISPLAY_ASPECT_RATIO = re.compile(
    r"(0|[1-9][0-9]*)(?:\.([0-9]{1,6}))?:"
    r"(0|[1-9][0-9]*)(?:\.([0-9]{1,6}))?"
)


def normalize_display_aspect_ratio(value: str) -> str:
    """Normalize a bounded positive N:D ratio, accepting up to six decimal places."""
    if not isinstance(value, str) or len(value) > 40:
        raise ValueError("display_aspect_ratio must be a positive ratio such as '16:9' or '2.39:1'")
    match = _DISPLAY_ASPECT_RATIO.fullmatch(value.strip())
    if match is None:
        raise ValueError("display_aspect_ratio must be a positive ratio such as '16:9' or '2.39:1'")

    numerator_text = match.group(1) + (f".{match.group(2)}" if match.group(2) else "")
    denominator_text = match.group(3) + (f".{match.group(4)}" if match.group(4) else "")
    try:
        numerator = Fraction(numerator_text)
        denominator = Fraction(denominator_text)
    except (ValueError, ZeroDivisionError) as exc:
        raise ValueError("display_aspect_ratio must be a positive ratio") from exc
    if numerator <= 0 or denominator <= 0:
        raise ValueError("display_aspect_ratio components must be positive")

    ratio = numerator / denominator
    if ratio < Fraction(1, 10) or ratio > 10:
        raise ValueError("display_aspect_ratio must be between 0.1:1 and 10:1")
    if ratio.numerator > 100_000 or ratio.denominator > 100_000:
        raise ValueError("display_aspect_ratio is too precise; normalized components may not exceed 100,000")
    return f"{ratio.numerator}:{ratio.denominator}"


def _safe_clock_format(value: str) -> str:
    """Accept a small strftime grammar safe to embed in drawtext's pts expansion."""
    if not isinstance(value, str):
        raise ValueError("clock_format must be a string")
    allowed = set("YymdHMSpIbaj")
    index = 0
    while index < len(value):
        char = value[index]
        if char == "%":
            if index + 1 >= len(value) or value[index + 1] not in allowed:
                raise ValueError(
                    "clock_format may use only %Y %y %m %d %H %M %S %p %I %b %a %j"
                )
            index += 2
            continue
        if not (char.isascii() and (char.isalnum() or char in " /-:.,[]()")):
            raise ValueError(
                "clock_format may contain only strftime tokens, letters, digits, "
                "spaces and / - : . , [ ] ( )"
            )
        index += 1
    return value


class CameraNoiseModel(BaseModel):
    """Opt-in per-component sensor noise settings for a CameraProfile."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    luma: StrictInt = Field(0, ge=0, le=100, description="Luma noise strength (0-100); neutral 0.")
    chroma: StrictInt = Field(0, ge=0, le=100, description="U/V chroma noise strength (0-100); neutral 0.")
    temporal: StrictBool = Field(True, description="Use temporal noise when either strength is nonzero.")
    uniform: StrictBool = Field(True, description="Use uniform noise when either strength is nonzero.")

    @property
    def active(self) -> bool:
        return self.luma > 0 or self.chroma > 0


class CameraWhiteBalance(BaseModel):
    """Optional color temperature, channel gains and display-level grade."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    temperature_k: StrictInt | None = Field(None, ge=1000, le=40000, description="Color temperature in Kelvin (1000-40000); 6500 is neutral.")
    red_gain: float | None = Field(None, ge=0.25, le=4, strict=True, description="Red diagonal channel gain (0.25-4); 1 is neutral.")
    green_gain: float | None = Field(None, ge=0.25, le=4, strict=True, description="Green diagonal channel gain (0.25-4); 1 is neutral.")
    blue_gain: float | None = Field(None, ge=0.25, le=4, strict=True, description="Blue diagonal channel gain (0.25-4); 1 is neutral.")
    brightness: float | None = Field(None, ge=-1, le=1, strict=True, description="EQ brightness (-1-1); 0 is neutral.")
    contrast: float | None = Field(None, ge=0, le=3, strict=True, description="EQ contrast (0-3); 1 is neutral.")
    saturation: float | None = Field(None, ge=0, le=3, strict=True, description="EQ saturation (0-3); 1 is neutral.")

    @property
    def temperature_active(self) -> bool:
        return self.temperature_k is not None and self.temperature_k != 6500

    @property
    def gains_active(self) -> bool:
        return any(value is not None and value != 1 for value in (self.red_gain, self.green_gain, self.blue_gain))

    @property
    def eq_active(self) -> bool:
        return any(value is not None and value != neutral for value, neutral in (
            (self.brightness, 0), (self.contrast, 1), (self.saturation, 1),
        ))

    @property
    def active(self) -> bool:
        return self.temperature_active or self.gains_active or self.eq_active


class CameraOverlayModel(BaseModel):
    """Partial, typed overrides for a PostProfile clock overlay."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    camera_id_text: str | None = Field(None, description="Optional printable camera label; omitted keeps the PostProfile label.")
    clock_epoch: StrictInt | None = Field(None, ge=0, description="Unix clock epoch in seconds (0 or greater).")
    clock_format: str | None = Field(None, min_length=1, description="Safe strftime clock format; omitted keeps the PostProfile format.")
    fontsize: StrictInt | None = Field(None, ge=6, le=96, description="Drawtext font size (6-96).")
    x: StrictInt | None = Field(None, ge=0, description="Horizontal clock position (0 or greater).")
    y: StrictInt | None = Field(None, ge=0, description="Vertical clock position (0 or greater).")
    placement: Literal["in_recording", "on_playback"] | None = Field(None, description="Which composition stage draws the clock.")

    @field_validator("camera_id_text")
    @classmethod
    def _safe_camera_text(cls, value: str | None) -> str | None:
        if value is not None and (
            not value
            or any(unicodedata.category(char) == "Cc" or char in "\u2028\u2029" for char in value)
        ):
            raise ValueError("camera_id_text must be nonempty printable text without control characters or newlines")
        if value is not None and value != value.strip():
            raise ValueError("camera_id_text must not have leading or trailing whitespace")
        return value

    @field_validator("clock_format")
    @classmethod
    def _valid_clock_format(cls, value: str | None) -> str | None:
        return _safe_clock_format(value) if value is not None else None


class _AnalogArtifactsModel(BaseModel):
    """Shared strict settings for the pinned ntsc-rs v0.9.7 adapter surface."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


class AnalogHeadSwitching(_AnalogArtifactsModel):
    height: StrictInt = Field(8, ge=0, le=24)
    offset: StrictInt = Field(3, ge=0, le=24)
    horizontal_shift: StrictFloat = Field(72.0, ge=-100, le=100)
    position: StrictFloat | None = Field(None, ge=0, le=100)
    jitter: StrictFloat | None = Field(None, ge=0, le=100)


class AnalogTrackingNoise(_AnalogArtifactsModel):
    height: StrictInt = Field(12, ge=0, le=120)
    wave_intensity: StrictFloat = Field(15.0, ge=-50, le=50)
    snow_intensity: StrictFloat = Field(0.025, ge=0, le=1)
    snow_anisotropy: StrictFloat = Field(25.0, ge=0, le=100)
    noise_intensity: StrictFloat = Field(25.0, ge=0, le=100)


class AnalogEdgeWave(_AnalogArtifactsModel):
    intensity: StrictFloat = Field(0.5, ge=0, le=20)
    speed: StrictFloat = Field(4.0, ge=0, le=10)
    frequency: StrictFloat = Field(0.05, ge=0, le=0.5)
    detail: StrictInt = Field(2, ge=1, le=5)


class AnalogVhsSharpen(_AnalogArtifactsModel):
    intensity: StrictFloat = Field(0.25, ge=0, le=5)
    frequency: StrictFloat = Field(1.0, ge=0.5, le=4)


class AnalogVhs(_AnalogArtifactsModel):
    tape_speed: Literal["SP", "LP", "EP", "none"] = "LP"
    # The UI expresses chroma loss as percent; ntsc-rs stores it as a 0-1 ratio.
    chroma_loss: StrictFloat = Field(0.0025, ge=0, le=100)
    edge_wave: AnalogEdgeWave = Field(default_factory=AnalogEdgeWave)
    sharpen: AnalogVhsSharpen | None = None


class AnalogSignal(_AnalogArtifactsModel):
    composite_sharpening: StrictFloat = Field(1.0, ge=-1, le=2)
    luma_smear: StrictFloat = Field(0.5, ge=0, le=1)
    phase_error: StrictFloat = Field(0.0, ge=0, le=100)
    phase_noise: StrictFloat = Field(0.1, ge=0, le=100)
    horizontal_delay: StrictFloat = Field(0.0, ge=-40, le=40)
    vertical_delay: StrictInt = Field(0, ge=-20, le=20)
    chroma_lowpass_in: Literal["None", "Light", "Full"] = "Full"
    chroma_lowpass_out: Literal["None", "Light", "Full"] = "Full"
    chroma_demodulation: Literal[
        "Box", "Notch", "OneLineComb", "TwoLineComb", "TwoD", "TwoDAdaptive"
    ] = "Notch"
    input_luma_filter: Literal["None", "Box", "Notch"] = "Notch"
    field_mode: Literal[
        "Alternating", "Upper", "Lower", "Both", "InterleavedUpper", "InterleavedLower"
    ] = "InterleavedUpper"
    filter_type: Literal["ConstantK", "Butterworth"] = "Butterworth"
    vertical_chroma_blend: StrictBool = False


class AnalogNoiseChannel(_AnalogArtifactsModel):
    intensity: StrictFloat = Field(5.0, ge=0, le=100)
    frequency: StrictFloat = Field(0.5, ge=0, le=1)
    detail: StrictInt = Field(1, ge=1, le=5)


class AnalogChromaNoiseChannel(_AnalogArtifactsModel):
    intensity: StrictFloat = Field(10.0, ge=0, le=100)
    frequency: StrictFloat = Field(0.05, ge=0, le=0.5)
    detail: StrictInt = Field(2, ge=1, le=5)


class AnalogLumaNoiseChannel(_AnalogArtifactsModel):
    intensity: StrictFloat = Field(1.0, ge=0, le=100)
    frequency: StrictFloat = Field(0.5, ge=0, le=1)
    detail: StrictInt = Field(1, ge=1, le=5)


class AnalogNoise(_AnalogArtifactsModel):
    composite: AnalogNoiseChannel | None = None
    luma: AnalogLumaNoiseChannel | None = None
    chroma: AnalogChromaNoiseChannel | None = None
    # This is the crate's 0-100 snow frequency control, not a percentage.
    snow_intensity: StrictFloat = Field(0.00025, ge=0, le=100)
    snow_anisotropy: StrictFloat = Field(50.0, ge=0, le=100)


class AnalogRinging(_AnalogArtifactsModel):
    frequency: StrictFloat = Field(45.0, ge=0, le=100)
    power: StrictFloat = Field(4.0, ge=1, le=10)
    intensity: StrictFloat = Field(4.0, ge=0, le=10)


class AnalogArtifacts(_AnalogArtifactsModel):
    """Typed, opt-in NTSC tape controls; an empty object stays fully inactive."""

    head_switching: AnalogHeadSwitching | None = None
    tracking_noise: AnalogTrackingNoise | None = None
    vhs: AnalogVhs | None = None
    signal: AnalogSignal | None = None
    noise: AnalogNoise | None = None
    ringing: AnalogRinging | None = None
    ntsc_pipe_sha256: str | None = Field(
        None, strict=True, pattern=r"^sha256:[0-9a-f]{64}$", max_length=71,
        description="Optional verified ntsc-pipe executable digest for active tape effects.",
    )

    @model_serializer(mode="wrap")
    def _omit_unset_settings(self, handler: Any) -> dict[str, Any]:
        data = handler(self)
        return {name: value for name, value in data.items() if value is not None}

    @property
    def active(self) -> bool:
        return any(getattr(self, name) is not None for name in (
            "head_switching", "tracking_noise", "vhs", "signal", "noise", "ringing",
        ))

# --------------------------------------------------------------------------
# narrative
# --------------------------------------------------------------------------


class BeatSceneDirection(BaseModel):
    """Structured production direction attached to a narrative beat."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    location_id: str
    camera_profile: str = Field(
        ...,
        min_length=1,
        description=(
            "Required CameraProfile.camera_id (no default; e.g. 'consumer-2002', "
            "'dvr-2005', 'low-light-bw', or a profile created via create_camera_profile)."
        ),
    )
    framing: str = ""
    event_sec: float | None = Field(default=None, ge=0)
    anomaly: AnomalySpec | None = None

    @model_validator(mode="before")
    @classmethod
    def _require_camera_profile(cls, value: Any) -> Any:
        if isinstance(value, dict):
            profile = value.get("camera_profile")
            if profile is None or (isinstance(profile, str) and not profile.strip()):
                raise ValueError(
                    "BeatSceneDirection.camera_profile is required (no default profile is assumed). "
                    "Choose a project CameraProfile ID — create_project seeds 'consumer-2002', "
                    "'dvr-2005', and 'low-light-bw' — or create one with create_camera_profile; "
                    "see shotwright://references/camera-profile-fields and "
                    "shotwright://references/script-fields."
                )
        return value

    @field_validator("location_id")
    @classmethod
    def safe_location_id(cls, value: str) -> str:
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", value):
            raise ValueError("location_id must be a safe id")
        return value

    @model_validator(mode="after")
    def valid_event(self) -> BeatSceneDirection:
        if self.anomaly is not None and self.event_sec is None:
            raise ValueError("anomaly requires event_sec")
        return self


class Beat(Entity):
    beat_id: str
    target_sec: float = Field(gt=0)
    subtlety: int = Field(ge=1, le=5)
    anomaly: str | None = None
    narration_text: str | None = None
    caption_text: str | None = None
    scene_direction: BeatSceneDirection | None = None


class LocationReuseReference(BaseModel):
    """An explicit reference to an existing Location owned outside this Script."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    reuse_location_id: str

    @field_validator("reuse_location_id")
    @classmethod
    def safe_reuse_location_id(cls, value: str) -> str:
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", value):
            raise ValueError("reuse_location_id must be a safe Location id")
        return value


class Script(VersionedEntity):
    script_id: str
    episode_id: str
    logline: str
    beats: list[Beat] = Field(default_factory=list)
    beat_to_shot: dict[str, str] = Field(default_factory=dict)
    # Raw Location values are blueprints owned by this Script. A
    # LocationReuseReference is an explicit, read-only reuse request.
    scenes: list[Location | LocationReuseReference] = Field(default_factory=list)
    approval_review_id: str | None = None

    @model_validator(mode="after")
    def _beat_ids_unique(self) -> Script:
        ids = [b.beat_id for b in self.beats]
        if len(ids) != len(set(ids)):
            raise ValueError("beat_id must be unique within a Script")
        for beat in self.beats:
            direction = beat.scene_direction
            if direction is not None and direction.event_sec is not None and direction.event_sec > beat.target_sec:
                raise ValueError(f"beat {beat.beat_id!r} event_sec must not exceed target_sec")
        scene_ids = [
            scene.location_id if isinstance(scene, Location) else scene.reuse_location_id
            for scene in self.scenes
        ]
        if len(scene_ids) != len(set(scene_ids)):
            raise ValueError("Script.scenes Location IDs must be unique")
        for scene in self.scenes:
            if isinstance(scene, Location) and (
                scene.version != 1 or scene.supersedes is not None
                or scene.approval_review_id is not None
                or scene.owner_script_id is not None or scene.owner_episode_id is not None
            ):
                raise ValueError(
                    "Script Location blueprints must be unowned, unapproved version 1 records"
                )
        return self


class Project(Entity):
    project_id: str
    title: str
    story_brief: str = ""
    style_defaults: dict[str, str] = Field(default_factory=dict)
    default_duration_sec: float = Field(180.0, gt=0)
    location_ids: list[str] = Field(default_factory=list)
    output_profile: str | None = Field(
        None,
        min_length=1,
        description=(
            "Optional PostProfile name for output degradation. Omit for a clean, undegraded "
            "output; no profile is selected implicitly."
        ),
    )

    @field_validator("output_profile")
    @classmethod
    def nonblank_optional_output_profile(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("output_profile must be omitted or a nonblank PostProfile name")
        return value


class Episode(Entity):
    episode_id: str
    project_id: str
    number: int = Field(ge=1)
    #: authoritative duration target; Project's is only a default
    duration_target_sec: float = Field(gt=0)
    shot_ids: list[str] = Field(default_factory=list)
    approved_cut_version: int | None = Field(None, ge=1)
    approved_cut_output_id: str | None = Field(None, min_length=1, pattern=r"^[A-Za-z0-9_-]+$")
    #: 10.1: Shot, Episode and StyleBible store a pointer to the approving
    #: Review. Gate C is recorded here, and any shot entering stale or draft
    #: revokes it (10.2).
    approval_review_id: str | None = None


# --------------------------------------------------------------------------
# production
# --------------------------------------------------------------------------


class ArtifactScheduleEntry(Entity):
    """Emitted by the PostProfile; drives decimation and the overlay clock."""

    type: str  # drop | freeze | timestamp_jump
    start_frame: int = Field(ge=0)
    count: int = Field(ge=1)


class Shot(VersionedEntity):
    shot_id: str
    episode_id: str
    location_id: str | None = None
    camera_id: str | None = None
    camera_profile: str = Field(
        ...,
        min_length=1,
        description="Required CameraProfile.camera_id used for scene rendering and degradation (no default).",
    )
    # FR-29 pins the rebuild-triggering values from this CameraProfile version
    # version whose rebuild-triggering values the creator accepted. Post-only
    # values still resolve from the latest profile for re-derivation.
    camera_profile_version: int | None = Field(None, ge=1)
    post_profile: str | None = None
    camera_motion: Literal["locked", "handheld"] | None = Field(
        None,
        description=(
            "Per-shot camera motion: 'locked' disables drift or 'handheld' enables it on "
            "non_cctv CameraProfiles. 'handheld' is invalid for fixed-mount cctv profiles. "
            "Null preserves the CameraProfile's existing default motion."
        ),
    )
    focus_distance_m: float | None = Field(
        None,
        gt=0,
        allow_inf_nan=False,
        strict=True,
        description=(
            "Per-shot focus distance in metres when depth of field is enabled. "
            "Null follows the CameraProfile's focus distance or camera target."
        ),
    )
    beat_id: str | None = None
    narrative_beat: str = ""
    duration_sec: float = Field(gt=0)
    event_sec: float | None = Field(None, ge=0)
    framing: str = ""
    production_method: ProductionMethod | None = None
    fallback_method: ProductionMethod | None = None
    routing_rationale: str = ""
    figure_params: dict[str, float | str | bool] = Field(default_factory=dict)
    anomaly: AnomalySpec | None = None
    asset_ids: list[str] = Field(default_factory=list)
    audio_refs: list[str] = Field(default_factory=list)
    degrade_seed: int = Field(0, ge=0)
    motion_seed: int = Field(0, ge=0)
    motion_model_semver: str = CAMERA_MOTION_MODEL_SEMVER
    artifact_schedule: list[ArtifactScheduleEntry] = Field(default_factory=list)
    degradation_level: int = Field(0, ge=0)
    dependencies: list[str] = Field(default_factory=list)
    status: ShotStatus = ShotStatus.DRAFT
    approval_review_id: str | None = None
    approval_notes: str = ""
    #: FR-29: field names the creator wrote by hand. No agent pass may overwrite
    #: these; a conflict is reported, never silently resolved.
    creator_authored: set[str] = Field(default_factory=set)
    framing_panel_ref: str | None = None
    framing_status: FramingStatus = FramingStatus.NONE

    @field_validator("camera_motion", mode="before")
    @classmethod
    def _validate_camera_motion(cls, value: Any) -> Any:
        if value is None:
            return None
        if not isinstance(value, str) or value not in SUPPORTED_CAMERA_MOTIONS:
            supported = ", ".join(repr(item) for item in SUPPORTED_CAMERA_MOTIONS)
            raise ValueError(
                f"unsupported camera_motion {value!r}; supported values are {supported} "
                "(or null to follow CameraProfile.camera_mode)"
            )
        return value

    @model_validator(mode="before")
    @classmethod
    def _require_camera_profile(cls, value: Any) -> Any:
        if isinstance(value, dict):
            profile = value.get("camera_profile")
            if profile is None or (isinstance(profile, str) and not profile.strip()):
                raise ValueError(
                    "Shot.camera_profile is required (no default profile is assumed). "
                    "Choose a project CameraProfile ID — create_project seeds 'consumer-2002', "
                    "'dvr-2005', and 'low-light-bw' — or create one with create_camera_profile; "
                    "see shotwright://references/camera-profile-fields and "
                    "shotwright://references/shot-fields."
                )
        return value

    @model_validator(mode="after")
    def _event_within_duration(self) -> Shot:
        if self.event_sec is not None and self.event_sec > self.duration_sec:
            raise ValueError(
                f"event_sec {self.event_sec} falls outside duration_sec {self.duration_sec}"
            )
        if self.anomaly is not None and self.event_sec is None:
            raise ValueError("Shot.event_sec is required when anomaly is specified")
        return self

    @field_validator("motion_model_semver")
    @classmethod
    def _motion_model_semver_shape(cls, value: str) -> str:
        parts = value.split(".")
        if len(parts) != 3 or not all(part.isdigit() for part in parts):
            raise ValueError(
                f"motion_model_semver must be MAJOR.MINOR.PATCH, got {value!r}"
            )
        return value


    @model_validator(mode="after")
    def _approved_shots_cite_a_review(self) -> Shot:
        if self.status is ShotStatus.APPROVED and not self.approval_review_id:
            raise ValueError(
                "an approved Shot must carry approval_review_id - Review is the only "
                "writer of approval state (10.1)"
            )
        return self

    @field_serializer("creator_authored")
    def _stable_creator_authored(self, value: set[str]) -> list[str]:
        """Sort on the way out.

        A set serialises in arbitrary order, so the same record would produce
        different bytes on different runs. The project folder is the portable
        artifact and is checksummed (FR-13, AT-09), so stored JSON must be
        stable. Kept as a set in code because membership is the operation.
        """
        return sorted(value)


class ShotOutputKind(StrEnum):
    """The produced-file categories attached to one Shot content version."""

    SCENE = "scene"
    MASTER = "master"
    PREVIEW = "preview"
    STILL = "still"
    DEGRADED = "degraded"
    #: Produced by a generative model rather than a render or a filter chain.
    GENERATED = "generated"


class ExternalMasterProvenance(BaseModel):
    """Retained Blender source and probed timing for an externally rendered master."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_scene_path: str = Field(min_length=1)
    source_scene_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    rights_basis: str = Field(min_length=1, max_length=4096)
    width: StrictInt = Field(gt=0)
    height: StrictInt = Field(gt=0)
    frame_rate: str = Field(pattern=r"^[1-9][0-9]*/[1-9][0-9]*$")
    duration_sec: float = Field(gt=0, allow_inf_nan=False)
    frame_count: StrictInt | None = Field(None, gt=0)


class ShotOutput(Entity):
    """Immutable receipt binding a retained output file to its source Shot version."""

    output_id: str = Field(min_length=1, pattern=r"^[A-Za-z0-9_-]+$")
    episode_id: str = Field(min_length=1)
    shot_id: str = Field(min_length=1)
    record_version: int = Field(ge=1, strict=True)
    kind: ShotOutputKind
    relative_path: str = Field(min_length=1)
    content_sha256: str
    camera_profile_id: str | None = None
    camera_profile_version: int | None = Field(None, ge=1, strict=True)
    engine_id: str | None = None
    engine_build: str | None = None
    render_settings: dict[str, Any] | None = None
    profile_semver: str | None = None
    filter_graph_hash: str | None = None
    postprofile_spec_sha256: str | None = None
    source_master_output_id: str | None = Field(None, min_length=1, pattern=r"^[A-Za-z0-9_-]+$")
    pinned_binaries: dict[str, str] | None = None
    frame_count: StrictInt | None = Field(None, gt=0)
    output_fps: StrictInt | None = Field(None, gt=0)
    external_master: ExternalMasterProvenance | None = None

    @field_validator("relative_path")
    @classmethod
    def _relative_artifact_path(cls, value: str) -> str:
        if "\x00" in value:
            raise ValueError("relative_path must not contain NUL")
        posix = PurePosixPath(value)
        windows = PureWindowsPath(value)
        if posix.is_absolute() or windows.is_absolute() or windows.drive:
            raise ValueError("relative_path must be project-relative")
        if any(part == ".." for part in value.replace("\\", "/").split("/")):
            raise ValueError("relative_path must not traverse above its project-relative location")
        return value

    @field_validator("content_sha256", "filter_graph_hash", "postprofile_spec_sha256")
    @classmethod
    def _sha256_hex(cls, value: str | None) -> str | None:
        if value is not None and not re.fullmatch(r"[0-9a-f]{64}", value):
            raise ValueError("hash must be 64 lowercase hexadecimal characters")
        return value

    @field_validator("render_settings")
    @classmethod
    def _render_settings_are_json_safe(cls, value: dict[str, Any] | None) -> dict[str, Any] | None:
        if value is not None:
            try:
                json.dumps(value, sort_keys=True, allow_nan=False)
            except (TypeError, ValueError) as exc:
                raise ValueError("render_settings must contain only finite JSON values") from exc
        return value

    @model_validator(mode="after")
    def _provenance_matches_kind(self) -> ShotOutput:
        if not re.fullmatch(r"[0-9a-f]{64}", self.content_sha256):
            raise ValueError("content_sha256 must be 64 lowercase hexadecimal characters")
        if (self.camera_profile_id is None) != (self.camera_profile_version is None):
            raise ValueError("CameraProfile provenance must provide both id and version or neither")
        if (self.frame_count is None) != (self.output_fps is None):
            raise ValueError("degraded output timing must provide both frame_count and output_fps or neither")
        if self.kind is not ShotOutputKind.DEGRADED and (
            self.frame_count is not None
            or self.output_fps is not None
            or self.source_master_output_id is not None
        ):
            raise ValueError(f"{self.kind.value} output may not carry degraded output timing or master binding")
        if self.kind not in {
            ShotOutputKind.SCENE, ShotOutputKind.MASTER, ShotOutputKind.PREVIEW,
            ShotOutputKind.STILL,
        } and self.camera_profile_id is not None:
            raise ValueError(f"{self.kind.value} output may not carry CameraProfile provenance")
        if self.kind not in {
            ShotOutputKind.MASTER, ShotOutputKind.PREVIEW, ShotOutputKind.STILL,
        } and self.render_settings is not None:
            raise ValueError(f"{self.kind.value} output may not carry render settings")
        if self.external_master is not None:
            if self.kind is not ShotOutputKind.MASTER or self.engine_id != "blender-external":
                raise ValueError("external master provenance requires a Blender external MASTER output")
            source_path = self._relative_artifact_path(self.external_master.source_scene_path)
            if PurePosixPath(source_path).suffix.lower() != ".blend":
                raise ValueError("external master source must name a retained .blend")
        elif self.engine_id == "blender-external":
            raise ValueError("external Blender masters require retained source provenance")
        if self.kind is ShotOutputKind.SCENE:
            if (self.engine_id is None) != (self.engine_build is None):
                raise ValueError("scene output must provide both engine_id and engine_build or neither")
            if self.engine_id is not None and (not self.engine_id or not self.engine_build):
                raise ValueError("scene engine provenance fields must be non-empty when provided")
            if any(value is not None for value in
                   (self.profile_semver, self.filter_graph_hash, self.postprofile_spec_sha256,
                    self.pinned_binaries)):
                raise ValueError("scene outputs may not carry degradation provenance")
        elif self.kind is ShotOutputKind.MASTER:
            if not self.engine_id or not self.engine_build:
                raise ValueError(f"{self.kind.value} output requires engine_id and engine_build")
            if any(value is not None for value in
                   (self.profile_semver, self.filter_graph_hash, self.postprofile_spec_sha256,
                    self.pinned_binaries)):
                raise ValueError("render outputs may not carry degradation provenance")
        elif self.kind is ShotOutputKind.PREVIEW:
            if not self.engine_id or not self.engine_build:
                raise ValueError(f"{self.kind.value} output requires engine_id and engine_build")
            if any(value is not None for value in
                   (self.profile_semver, self.filter_graph_hash, self.postprofile_spec_sha256,
                    self.pinned_binaries)):
                raise ValueError("preview outputs may not carry degradation or master conversion provenance")
        elif self.kind is ShotOutputKind.STILL:
            if (self.engine_id is None) != (self.engine_build is None):
                raise ValueError("still output must provide both engine_id and engine_build or neither")
            if self.engine_id is not None and (not self.engine_id or not self.engine_build):
                raise ValueError("still engine provenance fields must be non-empty when provided")
            if any(value is not None for value in
                   (self.profile_semver, self.filter_graph_hash, self.postprofile_spec_sha256,
                    self.pinned_binaries)):
                raise ValueError("still outputs may not carry degradation provenance")
            if self.render_settings is not None:
                required = {"engine", "width", "height", "output_frame", "samples"}
                if not required.issubset(self.render_settings):
                    raise ValueError(
                        "rendered still settings must include engine, width, height, output_frame, and samples"
                    )
                if self.engine_id is None or self.render_settings.get("engine") != self.engine_id:
                    raise ValueError("rendered still settings must match engine provenance")
                for name in ("width", "height", "output_frame", "samples"):
                    item = self.render_settings.get(name)
                    if type(item) is not int or item <= 0:
                        raise ValueError(f"rendered still setting {name!r} must be a positive integer")
        elif self.kind is ShotOutputKind.DEGRADED:
            if not self.profile_semver or not self.filter_graph_hash or not self.pinned_binaries:
                raise ValueError("degraded output requires profile_semver, filter_graph_hash, and pinned_binaries")
            if self.engine_id is not None or self.engine_build is not None:
                raise ValueError("degraded output may not carry render provenance")
            if any(not key or not value for key, value in self.pinned_binaries.items()):
                raise ValueError("pinned_binaries keys and values must be non-empty")
        elif self.kind is ShotOutputKind.GENERATED:
            if not self.engine_id or not self.engine_build:
                raise ValueError(f"{self.kind.value} output requires engine_id and engine_build")
            if any(value is not None for value in
                   (self.profile_semver, self.filter_graph_hash, self.postprofile_spec_sha256,
                    self.pinned_binaries)):
                raise ValueError("generated outputs may not carry degradation provenance")
        elif any(value is not None for value in (
            self.engine_id, self.engine_build, self.profile_semver, self.filter_graph_hash,
            self.postprofile_spec_sha256, self.pinned_binaries,
        )):
            raise ValueError("still output has no additional provenance fields")
        return self


class EnvironmentBinding(BaseModel):
    """A registered HDRI used to illuminate a Location or generated scene."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    asset_id: str
    strength: float = Field(default=1.0, ge=0)
    rotation_rad: float = 0.0

    @field_validator("asset_id")
    @classmethod
    def safe_environment_id(cls, value: str) -> str:
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", value):
            raise ValueError("environment asset_id must be a safe registered asset id")
        return value

    @field_validator("rotation_rad")
    @classmethod
    def finite_rotation(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("rotation_rad must be finite")
        return value


class SurfaceDetail(BaseModel):
    """Generated normal and roughness maps overlaid on a model's own UVs."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    material_asset_id: str
    normal_strength: float = Field(default=0.35, ge=0, le=1)

    @field_validator("material_asset_id")
    @classmethod
    def safe_material_id(cls, value: str) -> str:
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", value):
            raise ValueError("material_asset_id must be a safe registered asset id")
        return value

    @field_validator("normal_strength", mode="before")
    @classmethod
    def finite_strength(cls, value: object) -> object:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError("normal_strength must be a finite number")
        return value


class ShadingOverrides(BaseModel):
    """Constant metallic/roughness values forced onto a placed model's Principled BSDFs."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    metallic: float | None = Field(default=None, ge=0, le=1)
    roughness: float | None = Field(default=None, ge=0, le=1)

    @field_validator("metallic", "roughness", mode="before")
    @classmethod
    def finite_override(cls, value: object) -> object:
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
        ):
            raise ValueError("material override values must be finite numbers")
        return value

    @model_validator(mode="after")
    def at_least_one_override(self) -> ShadingOverrides:
        if self.metallic is None and self.roughness is None:
            raise ValueError("shading_overrides must set metallic or roughness")
        return self


class Weathering(BaseModel):
    """Per-placement procedural wear applied to imported material graphs."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


    dust: float = Field(default=0.0, ge=0, le=1)
    grime: float = Field(default=0.0, ge=0, le=1)
    wear: float = Field(default=0.0, ge=0, le=1)
    rust: float = Field(default=0.0, ge=0, le=1)
    stains: float = Field(default=0.0, ge=0, le=1)
    tint: tuple[float, float, float] | None = Field(
        default=None,
        description="Optional linear RGB multiply tint; each channel is 0..2.",
    )
    saturation: float = Field(default=1.0, ge=0, le=2)
    seed: StrictInt = 0

    @field_validator("dust", "grime", "wear", "rust", "stains", "saturation", mode="before")
    @classmethod
    def finite_weathering_amount(cls, value: object) -> object:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError("weathering amounts must be finite numbers")
        return value

    @field_validator("tint", mode="before")
    @classmethod
    def valid_weathering_tint(cls, value: object) -> object:
        if value is None:
            return None
        if not isinstance(value, (tuple, list)) or len(value) != 3:
            raise ValueError("weathering tint must have three RGB channels")
        if any(
            isinstance(channel, bool) or not isinstance(channel, (int, float))
            or not math.isfinite(channel) or not 0 <= channel <= 2
            for channel in value
        ):
            raise ValueError("weathering tint channels must be finite numbers in [0, 2]")
        return value


class PlacementMaterialBinding(Weathering):
    """Internal worker binding: a placement's weathering plus its shading overrides.

    Built by compose from `AssetPlacement.weathering` and `AssetPlacement.shading_overrides`;
    never accepted from users. `shading_overrides` is left out of the serialised form when
    unset so existing binding fingerprints do not change.
    """

    shading_overrides: ShadingOverrides | None = Field(default=None, exclude_if=lambda v: v is None)


class AssetPlacement(BaseModel):
    """A registered geometry asset's declared metre envelope and Location transform."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    asset_id: str
    position: tuple[float, float, float] = Field(
        description=(
            "Anchor position [x, y, z] in metres in Location coordinates (+Z up). "
            "anchor='bbox_center' (default, preserving legacy projects) places the "
            "post-front-correction native bounding-box centre here; 'base_center' places "
            "its bottom-face centre here; 'origin' places the imported model origin here. "
            "The registered front faces Location -Y when known; otherwise use the asset's "
            "model_geometry.front_axis/provider preview because semantic front may be unknown."
        ),
    )
    dimensions: tuple[float, float, float] = Field(
        description=(
            "Target [width, depth, height] envelope in metres, measured after the acquired GLB's "
            "registered front correction. model_geometry.dimensions_m is measured in native GLB "
            "axes; if front_yaw_deg is 90 or 270, swap its first two values when using exact to "
            "preserve native scale. 'exact' scales each corrected axis independently to fill this "
            "envelope and can distort proportions; 'contain' scales uniformly to fit inside it and "
            "may leave gaps."
        ),
    )
    anchor: Literal["bbox_center", "base_center", "origin"] = Field(
        "bbox_center",
        description=(
            "Meaning of position. bbox_center is the legacy default and keeps existing project "
            "placement unchanged; base_center uses the native fitted bounds' bottom-face centre; "
            "origin uses the imported model origin."
        ),
    )
    rotation: tuple[float, float, float] = Field(
        (0.0, 0.0, 0.0),
        description=(
            "Legacy XYZ Euler rotation in radians, applied after native front correction about "
            "the selected anchor. Axes are Location X, Y, Z (+Z up); semantic front is -Y when "
            "known, otherwise follows the acquired asset metadata/preview. Prefer rotation_degrees "
            "for new requests."
        ),
    )
    rotation_degrees: tuple[float, float, float] | None = Field(
        None,
        description=(
            "Optional XYZ Euler rotation in degrees, applied after native front correction about "
            "the selected anchor (X then Y then Z, Blender XYZ order). Axes are Location X, Y, Z "
            "(+Z up); semantic front is -Y when known, otherwise follows acquired asset metadata. "
            "When set, legacy rotation must remain at its default zero value."
        ),
    )
    fit_mode: Literal["exact", "contain"] = Field(
        "exact",
        description=(
            "'exact' scales each axis independently to fill dimensions and can distort proportions; "
            "'contain' scales uniformly to fit inside dimensions and may leave gaps."
        ),
    )
    surface_detail: SurfaceDetail | None = None
    weathering: Weathering | None = Field(
        default=None,
        description=(
            "Optional per-placement material weathering; downloaded/generated model files are "
            "unchanged. Every colour layer works from the model's own colour. dust (upward-facing "
            "areas) drifts it toward a mid grey film and raises roughness; grime (lower parts "
            "and concavities) and stains (broad discoloration) darken it; wear (exposed edges) "
            "desaturates it and reduces gloss; rust tints metallic areas. Each amount is "
            "0..1; tint multiplies linear RGB channels (0..2), saturation is a 0..2 multiplier "
            "(below 1 mutes toward the colour's luminance), and seed changes the repeatable "
            "pattern. Downloaded assets look new unless this is set."
        ),
    )
    shading_overrides: ShadingOverrides | None = Field(
        default=None,
        exclude_if=lambda v: v is None,
        description=(
            "Optional constant {metallic, roughness} (each 0..1) forced onto this placement's "
            "model materials. TRELLIS often marks painted bodies as bare metal (metallic about "
            "0.9, rendering silver); {metallic: 0} makes them paint. Overrides replace any "
            "texture-driven value for that channel; the model file is unchanged."
        ),
    )

    @field_validator("shading_overrides", mode="before")
    @classmethod
    def empty_shading_overrides_are_absent(cls, value: object) -> object:
        if isinstance(value, dict) and set(value) <= {"metallic", "roughness"}:
            if not value or all(item is None for item in value.values()):
                return None
        if isinstance(value, ShadingOverrides) and value.metallic is None and value.roughness is None:
            return None
        return value

    @field_validator("asset_id")
    @classmethod
    def nonempty_asset_id(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("asset_id must not be empty")
        return value

    @field_validator("position", "dimensions", "rotation", "rotation_degrees")
    @classmethod
    def finite_transform(
        cls, value: tuple[float, float, float] | None, info: Any,
    ) -> tuple[float, float, float] | None:
        if value is None:
            return None
        if any(not math.isfinite(component) for component in value):
            raise ValueError(f"{info.field_name} values must be finite")
        if info.field_name == "dimensions" and any(component <= 0 for component in value):
            raise ValueError("dimensions must be finite and strictly positive")
        return value

    @model_validator(mode="after")
    def unambiguous_rotation_units(self) -> AssetPlacement:
        if self.rotation_degrees is not None and self.rotation != (0.0, 0.0, 0.0):
            raise ValueError("set rotation_degrees or non-zero legacy rotation, not both")
        return self


class PBRTextureSet(BaseModel):
    """Explicit map roles and scalar settings for a named structure material."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    maps: dict[Literal["base_color", "normal_gl", "roughness", "metallic", "arm"], str]
    uv_scale: tuple[float, float] = (1.0, 1.0)
    normal_strength: float = Field(default=1.0, ge=0)
    ao_strength: float = Field(default=0.0, ge=0, le=1)

    @field_validator("maps")
    @classmethod
    def valid_maps(
        cls,
        value: dict[Literal["base_color", "normal_gl", "roughness", "metallic", "arm"], str],
    ) -> dict[Literal["base_color", "normal_gl", "roughness", "metallic", "arm"], str]:
        if "base_color" not in value:
            raise ValueError("maps requires a base_color asset id")
        for role, asset_id in value.items():
            if not isinstance(asset_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", asset_id):
                raise ValueError(f"map {role!r} must reference a safe registered asset id")
        return value

    @field_validator("uv_scale")
    @classmethod
    def valid_uv_scale(cls, value: tuple[float, float]) -> tuple[float, float]:
        if any(not math.isfinite(scale) or scale <= 0 for scale in value):
            raise ValueError("uv_scale values must be finite and strictly positive")
        return value


class LocationSchemaError(ValueError):
    """A persisted Location uses the removed built-in-scene schema."""


class Location(VersionedEntity):
    location_id: str
    build_script: str = rebuild_triggering(...)
    structure_asset_ids: list[str] = rebuild_triggering(default_factory=list)
    owner_script_id: str | None = None
    owner_episode_id: str | None = None
    placements: list[AssetPlacement] = rebuild_triggering(default_factory=list)
    material_overrides: dict[str, PBRTextureSet] = rebuild_triggering(default_factory=dict)
    environment: EnvironmentBinding | None = rebuild_triggering(None)
    camera_rigs: list[str] = Field(default_factory=list)
    approval_review_id: str | None = None

    @model_validator(mode="before")
    @classmethod
    def reject_removed_scene_fields(cls, value: object) -> object:
        if isinstance(value, dict):
            removed = sorted({"base_shell", "scene_look"} & set(value))
            if removed:
                raise LocationSchemaError(
                    "Location uses removed built-in room american_living_room fields "
                    f"{removed}; replace them with build_script and structure_asset_ids. "
                    "For a stored Location, create a new Location ID and relink its "
                    "Script and Shots; legacy Location records are not migrated."
                )
        return value

    @field_validator("location_id")
    @classmethod
    def safe_location_id(cls, value: str) -> str:
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", value):
            raise ValueError("location_id must be a safe id")
        return value

    @field_validator("build_script")
    @classmethod
    def valid_build_script(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("build_script must not be blank")
        if len(value.encode("utf-8")) > 256 * 1024:
            raise ValueError("build_script must be at most 256 KiB encoded as UTF-8")
        return value

    @field_validator("structure_asset_ids")
    @classmethod
    def unique_registered_asset_ids(cls, value: list[str]) -> list[str]:
        if any(not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", asset_id) for asset_id in value):
            raise ValueError("structure_asset_ids must contain safe registered asset ids")
        if len(value) != len(set(value)):
            raise ValueError("structure_asset_ids must be unique")
        return value

    @field_validator("owner_script_id")
    @classmethod
    def safe_owner_script_id(cls, value: str | None) -> str | None:
        if value is not None and not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", value):
            raise ValueError("owner_script_id must be a safe Script id")
        return value

    @field_validator("owner_episode_id")
    @classmethod
    def safe_owner_episode_id(cls, value: str | None) -> str | None:
        if value is not None and not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", value):
            raise ValueError("owner_episode_id must be a safe Episode id")
        return value

    @model_validator(mode="after")
    def validate_material_override_names(self) -> Location:
        if (self.owner_script_id is None) != (self.owner_episode_id is None):
            raise ValueError("owner_script_id and owner_episode_id must be provided together")
        if any(not name.strip() for name in self.material_overrides):
            raise ValueError("material_overrides keys must be nonblank material names")
        return self

class CameraProfile(VersionedEntity):
    """Field tags distinguish post-only settings from values that trigger a rebuild.

    The dependency graph uses those tags to invalidate affected outputs.
    """

    schema_version: int = CAMERA_PROFILE_SCHEMA_VERSION
    camera_id: str
    profile_name: str
    render_semantics_version: StrictInt = rebuild_triggering(
        2,
        ge=1,
        le=2,
        description=(
            "Shotwright-managed master-render interpretation version. Version 1 preserves "
            "the legacy 1280x960, 4:3, 60 fps master defaults and post-only format fields. "
            "Version 2 renders at the profile's storage_resolution, display_aspect_ratio and fps."
        ),
    )
    camera_mode: CameraMode = rebuild_triggering(
        ...,
        description=(
            "Required camera class: 'cctv' (fixed-mount camera that never moves) or "
            "'non_cctv' (operated camera that may move)."
        ),
    )

    @model_validator(mode="before")
    @classmethod
    def _require_camera_mode(cls, value: Any) -> Any:
        if isinstance(value, dict):
            mode = value.get("camera_mode")
            if mode is None or (isinstance(mode, str) and not mode.strip()):
                raise ValueError(
                    "CameraProfile.camera_mode is required (no default is assumed). "
                    "Choose 'cctv' (fixed-mount camera that never moves) or 'non_cctv' "
                    "(operated camera that may move), or clone a seeded base via "
                    "create_camera_profile ('consumer-2002', 'dvr-2005', or 'low-light-bw'); "
                    "see shotwright://references/camera-profile-fields."
                )
            if value.get("render_semantics_version") == 1:
                # Legacy v1 records were written under the old CCTV-era defaults.
                value = {**LEGACY_V1_RENDER_DEFAULTS, **value}
        return value

    # --- rebuild-triggering: requires a Blender re-render ---
    field_of_view_mm: float = rebuild_triggering(
        35.0,
        gt=0,
        description=(
            "Camera focal length in millimetres (not a field-of-view angle). The render uses a "
            "36 mm horizontal sensor, so 35 mm is the default normal full-frame-equivalent lens. "
            "Legacy render-semantics-v1 profiles retain their 12 mm default."
        ),
    )
    barrel_distortion: float = rebuild_triggering(0.0)
    exposure_ev: float = rebuild_triggering(0.0)
    practical_light_color_k: int = rebuild_triggering(3200, gt=0)
    practical_light_intensity: float = rebuild_triggering(1.0, ge=0)
    monochrome_night: bool = rebuild_triggering(False)
    storage_resolution: tuple[int, int] = rebuild_triggering(
        (1920, 1080),
        json_schema_extra={"v1_invalidation": Invalidation.POST_ONLY.value},
        description=(
            "Rendered storage width and height in pixels (default 1920x1080). Each dimension must be between "
            "4 and 65,536 and the total must not exceed 100 million pixels, matching "
            "Blender's 5.2 resolution limits. Changing either dimension requires a new render."
        ),
    )
    display_aspect_ratio: str = rebuild_triggering(
        "16:9",
        json_schema_extra={"v1_invalidation": Invalidation.POST_ONLY.value},
        description=(
            "Rendered display aspect ratio (default 16:9). It determines Blender pixel aspect for the "
            "requested storage resolution; changing it requires a new render."
        ),
    )
    fps: float = rebuild_triggering(
        24.0,
        gt=0,
        json_schema_extra={"v1_invalidation": Invalidation.POST_ONLY.value},
        allow_inf_nan=False,
        description=(
            "Master render frame rate in frames per second (default 24, maximum 240). Changing it changes the "
            "rendered frame timing and requires a new render."
        ),
    )
    camera_position: tuple[float, float, float] | None = rebuild_triggering(
        None,
        description="Camera position [x, y, z] in metres in the Location's coordinates.",
    )
    camera_target: tuple[float, float, float] | None = rebuild_triggering(
        None,
        description=(
            "Optional camera aim target [x, y, z] in metres in the Location's coordinates "
            "(rebuild-triggering like camera_position). When unset, aims at the centre of "
            "the Location's built bounds."
        ),
    )
    camera_mount: str | None = rebuild_triggering(None)
    depth_of_field: float | None = rebuild_triggering(
        None,
        description="Lens aperture f-stop (positive); null disables depth of field.",
    )
    focus_distance_m: float | None = rebuild_triggering(
        None,
        gt=0,
        allow_inf_nan=False,
        strict=True,
        description=(
            "Focus distance in metres. Null focuses on the resolved camera target. "
            "A Shot's focus_distance_m takes precedence when supplied."
        ),
    )

    # --- post-only: re-derived from the existing master ---
    codec: str = post_only("libx264")
    bitrate_kbps: StrictInt | None = post_only(
        None, ge=16, le=20000,
        description="Optional target bitrate in kbps (16-20000); None disables rate control.",
    )
    decimation_pattern: str | None = post_only(
        None,
        description="Optional colon-separated source-frame spans (1-16 positive terms); None uses uniform fps decimation.",
    )
    noise_model: CameraNoiseModel = post_only(
        default_factory=CameraNoiseModel,
        description="Opt-in seeded luma/chroma noise. Neutral: luma=0, chroma=0.",
    )
    chroma_smearing: float = post_only(
        0.0, ge=0, le=16, strict=True, allow_inf_nan=False,
        description="Horizontal-only chroma blur in storage pixels (0-16); neutral 0.",
    )
    block_artifacts: float = post_only(
        0.0, ge=0, le=1, strict=True, allow_inf_nan=False,
        description="Encode quantizer/deblocking artifact strength (0-1); neutral 0.",
    )
    sharpening: float = post_only(
        0.0, ge=0, le=3, strict=True, allow_inf_nan=False,
        description="Luma sharpening amount (0-3); neutral 0.",
    )
    grade_white_balance: CameraWhiteBalance = post_only(
        default_factory=CameraWhiteBalance,
        description="Opt-in temperature, channel gains, brightness, contrast and saturation grade; neutral {}.",
    )
    overlay_model: CameraOverlayModel = post_only(
        default_factory=CameraOverlayModel,
        description="Opt-in clock overlay overrides; neutral {}.",
    )
    analog_artifacts: AnalogArtifacts = post_only(
        default_factory=AnalogArtifacts,
        description=(
            "Opt-in typed NTSC tape controls for the pinned ntsc-rs v0.9.7 processor; "
            "neutral {} keeps the stage inactive."
        ),
    )
    frame_drop_schedule: list[ArtifactScheduleEntry] = post_only(default_factory=list)

    @field_validator("schema_version", mode="before")
    @classmethod
    def _migrate_schema_version(cls, value: Any) -> int:
        if type(value) is not int or value != CAMERA_PROFILE_SCHEMA_VERSION:
            raise ValueError(
                f"CameraProfile schema_version {value!r} is not supported (expected {CAMERA_PROFILE_SCHEMA_VERSION})"
            )
        return CAMERA_PROFILE_SCHEMA_VERSION

    @field_validator("storage_resolution")
    @classmethod
    def _valid_storage_resolution(
        cls, value: tuple[int, int], info: ValidationInfo,
    ) -> tuple[int, int]:
        if info.data.get("render_semantics_version") == 1:
            return value
        width, height = value
        if (
            width < BLENDER_RENDER_DIMENSION_MIN
            or height < BLENDER_RENDER_DIMENSION_MIN
            or width > BLENDER_RENDER_DIMENSION_MAX
            or height > BLENDER_RENDER_DIMENSION_MAX
            or width * height > BLENDER_RENDER_PIXEL_LIMIT
        ):
            raise ValueError(
                "storage_resolution dimensions must each be between 4 and 65,536 pixels "
                "and total at most 100 million pixels (Blender 5.2 limits)"
            )
        return value

    @field_validator("display_aspect_ratio")
    @classmethod
    def _normalize_display_aspect_ratio(cls, value: str, info: ValidationInfo) -> str:
        if info.data.get("render_semantics_version") == 1:
            return value
        return normalize_display_aspect_ratio(value)

    @field_validator("fps")
    @classmethod
    def _valid_render_fps(cls, value: float, info: ValidationInfo) -> float:
        if info.data.get("render_semantics_version") != 1 and value > BLENDER_RENDER_MAX_FPS:
            raise ValueError(f"render fps may not exceed {BLENDER_RENDER_MAX_FPS}")
        return value

    @field_validator("decimation_pattern")
    @classmethod
    def _valid_decimation_pattern(cls, value: str | None) -> str | None:
        if value is None:
            return None
        terms = value.split(":")
        if not 1 <= len(terms) <= 16 or any(not term.isascii() or not term.isdigit() or int(term) <= 0 for term in terms):
            raise ValueError("decimation_pattern must contain 1-16 colon-separated positive integers")
        return value

    @field_validator("analog_artifacts", mode="before")
    @classmethod
    def _reject_flat_analog_artifacts(cls, value: Any) -> Any:
        if isinstance(value, dict) and value and any(
            name != "ntsc_pipe_sha256" and item is not None and not isinstance(item, dict)
            for name, item in value.items()
        ):
            raise ValueError(
                "non-empty legacy analog_artifacts dictionaries cannot be used in current payloads; "
                "replace them with typed head_switching, tracking_noise, vhs, signal, noise or ringing groups"
            )
        return value

    @field_validator("camera_position", "camera_target")
    @classmethod
    def _finite_camera_coordinates(
        cls, value: tuple[float, float, float] | None
    ) -> tuple[float, float, float] | None:
        if value is not None and any(not math.isfinite(coord) for coord in value):
            raise ValueError("camera coordinates must be finite numbers")
        return value

    @model_validator(mode="after")
    def _camera_target_not_equal_position(self) -> CameraProfile:
        if (
            self.camera_position is not None
            and self.camera_target is not None
            and math.dist(self.camera_position, self.camera_target) <= 1e-9
        ):
            raise ValueError("camera_target must not coincide with camera_position")
        return self




class PostStage(Entity):
    """One ordered stage of the deterministic picture degradation chain."""

    name: str
    filter: str
    params: dict[str, float | int | str] = Field(default_factory=dict)
    #: where this stage's randomness comes from; None for deterministic stages
    seed_source: str | None = None
    #: FR-21: overlays declare which side of degradation they sit on
    composite_stage: str | None = None  # in_recording | on_playback


class PostProfileOverlayIndicator(Entity):
    """A second, fixed battery/REC graphic burned into the recording."""

    kind: Literal["battery_rec"] = "battery_rec"
    fontsize: StrictInt = Field(gt=0)
    x: StrictInt | str
    y: StrictInt | str
    placement: Literal["in_recording"] = "in_recording"


class PostProfileOverlay(Entity):
    """Persisted overlay configuration, including its recorded/composited side."""

    camera_id: str
    clock_epoch: int
    fontsize: StrictInt = Field(gt=0)
    # Optional only so existing schema-version-1 profiles remain readable. Degradation
    # composition rejects a missing path with the owning profile name; it never chooses
    # a process-local font. ProjectStore validates any supplied value via ProjectRoot.
    font_relative: str | None = Field(None, min_length=1)
    x: StrictInt | str = 8
    y: StrictInt | str = "h-24"
    placement: Literal["in_recording", "on_playback"] = "in_recording"
    indicator: PostProfileOverlayIndicator | None = None

    @field_validator("font_relative")
    @classmethod
    def _safe_font_relative(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if (
            not re.fullmatch(r"[A-Za-z0-9_./-]+", value)
            or value.startswith("/")
            or any(part in {"", ".."} for part in value.split("/"))
        ):
            raise ValueError(
                "font_relative must use [A-Za-z0-9_./-] path segments without a leading / or .. segment"
            )
        return value


class PostProfileEncode(Entity):
    """Persisted encoder quality settings used to compose the PostProfile adapter request."""

    preset: str = "medium"
    crf: StrictInt = Field(ge=0, le=51)
    pix_fmt: str = Field(min_length=1)
    threads: StrictInt = Field(ge=1)


class PostProfile(Entity):
    name: str
    semver: str
    stages: list[PostStage] = Field(default_factory=list)
    #: pinned identities of the binaries this profile was authored against
    pinned_binaries: dict[str, str] = Field(default_factory=dict)
    filter_graph_hash: str | None = None
    #: Encoder quality and overlay configuration persisted with this ordinary project-local
    #: record; frame rate, resolution, aspect ratio, schedule, and codec live on CameraProfile.
    #: None means an authored record lacks encode quality settings and cannot yet be composed.
    overlay: PostProfileOverlay | None = None
    encode: PostProfileEncode | None = None
    provenance: str = ""

    @field_validator("semver")
    @classmethod
    def _semver_shape(cls, v: str) -> str:
        parts = v.split(".")
        if len(parts) != 3 or not all(p.isdigit() for p in parts):
            raise ValueError(f"semver must be MAJOR.MINOR.PATCH, got {v!r}")
        return v


# --------------------------------------------------------------------------
# audio post-profile (FR-32, first half)
# --------------------------------------------------------------------------


def _finite(*, gt: float | None = None, ge: float | None = None, le: float | None = None) -> Any:
    """A real number that is finite and not a boolean, within the stated bounds."""
    return Annotated[float, Field(strict=True, allow_inf_nan=False, gt=gt, ge=ge, le=le)]


def _whole(ge: int, le: int) -> Any:
    return Annotated[int, Field(strict=True, ge=ge, le=le)]


class _AudioParams(BaseModel):
    """Typed parameters of one allowlisted filter; unknown keys are refused."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class _CutoffParams(_AudioParams):
    f: _whole(20, 20000)
    poles: _whole(1, 2) = 2


class _VolumeParams(_AudioParams):
    gain_db: _finite(ge=-60, le=60)


class _SoftclipParams(_AudioParams):
    type: Literal["hard", "tanh", "atan", "cubic", "exp", "alg", "quintic", "sin", "erf"]
    threshold: _finite(gt=0, le=1)


class _EchoParams(_AudioParams):
    in_gain: _finite(gt=0, le=1)
    out_gain: _finite(gt=0, le=1)
    delays_ms: Annotated[list[_whole(1, 1000)], Field(min_length=1, max_length=4)]
    decays: Annotated[list[_finite(gt=0, le=1)], Field(min_length=1, max_length=4)]

    @model_validator(mode="after")
    def _one_decay_per_delay(self) -> _EchoParams:
        if len(self.decays) != len(self.delays_ms):
            raise ValueError("decays must have the same count as delays_ms")
        return self


class _CompressorParams(_AudioParams):
    threshold: _finite(ge=0.000976563, le=1)
    ratio: _finite(ge=1, le=20)
    attack: _finite(ge=0.01, le=2000)
    release: _finite(ge=0.01, le=9000)
    makeup: _finite(ge=1, le=64)


class _CrusherParams(_AudioParams):
    bits: _finite(ge=1, le=64)
    mode: Literal["lin", "log"]
    aa: _finite(ge=0, le=1)
    samples: _finite(ge=1, le=250) = 1.0
    level_in: _finite(ge=0.015625, le=64) = 1.0
    level_out: _finite(ge=0.015625, le=64) = 1.0


class _ModulationParams(_AudioParams):
    f: _finite(ge=0.1, le=20000)
    d: _finite(ge=0, le=1)


class _ResampleParams(_AudioParams):
    sample_rate: _whole(1000, 192000)


#: The closed allowlist of voice-stage filters (contract 2). The code builds the FFmpeg
#: graph text from these typed values; no caller string is ever interpolated into it.
AUDIO_STAGE_PARAMS: dict[str, type[_AudioParams]] = {
    "highpass": _CutoffParams, "lowpass": _CutoffParams, "volume": _VolumeParams,
    "asoftclip": _SoftclipParams, "aecho": _EchoParams, "acompressor": _CompressorParams,
    "acrusher": _CrusherParams, "vibrato": _ModulationParams, "tremolo": _ModulationParams,
    "aresample": _ResampleParams,
}


class AudioStage(Entity):
    """One ordered filter of the voice chain: an allowlisted filter and its typed params."""

    name: str = Field(pattern=r"^[a-z0-9_]{1,32}$")
    filter: Literal[
        "highpass", "lowpass", "volume", "asoftclip", "aecho", "acompressor", "acrusher",
        "vibrato", "tremolo", "aresample",
    ]
    #: Stored normalised: defaults filled in, so the record states every value used.
    params: dict[str, Any]

    @field_validator("params", mode="after")
    @classmethod
    def _params_match_filter(cls, value: dict[str, Any], info: Any) -> dict[str, Any]:
        stage_filter = info.data.get("filter")
        if stage_filter is None:
            return value  # the filter itself was refused; that error is already recorded
        try:
            return AUDIO_STAGE_PARAMS[stage_filter].model_validate(value).model_dump(mode="python")
        except ValidationError as exc:
            raise ValueError(f"invalid params for {stage_filter!r}: {exc}") from exc


class AudioNoise(Entity):
    color: Literal["white", "pink", "brown"]
    amplitude: _finite(gt=0, le=0.5)


class AudioHumHarmonic(Entity):
    multiple: _whole(2, 10)
    relative: _finite(gt=0, le=1)


class AudioHum(Entity):
    frequency_hz: Literal[50, 60]
    amplitude: _finite(gt=0, le=0.2)
    harmonics: list[AudioHumHarmonic] = Field(default_factory=list, max_length=4)


class AudioEncode(Entity):
    """The delivery encoding. Always mono; loudness is fixed at -18 LUFS and is not configurable here."""

    codec: Literal["pcm_s16le", "pcm_mulaw"]
    sample_rate: Literal[8000, 16000, 22050, 44100, 48000]

    @model_validator(mode="after")
    def _mulaw_is_narrowband(self) -> AudioEncode:
        if self.codec == "pcm_mulaw" and self.sample_rate != 8000:
            raise ValueError("pcm_mulaw requires sample_rate 8000")
        return self


class AudioPostProfile(Entity):
    """A versioned, seeded degradation chain for one voice take.

    Immutable once written: a changed chain is a new name, never an edit.
    """

    name: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{0,63}$")
    semver: str
    #: what source this imitates
    intent: str
    voice_stages: list[AudioStage] = Field(min_length=1, max_length=24)
    noise: AudioNoise | None = None
    hum: AudioHum | None = None
    encode: AudioEncode
    #: Measured by the create operation, never asserted by the caller. None until then, so
    #: a re-validated dump of a create body (which carries the default) is distinguishable
    #: from a body that supplied a value, even an empty one.
    pinned_binaries: dict[str, str] | None = None

    @field_validator("semver")
    @classmethod
    def _semver_shape(cls, v: str) -> str:
        parts = v.split(".")
        if len(parts) != 3 or not all(p.isascii() and p.isdigit() for p in parts):
            raise ValueError(f"semver must be MAJOR.MINOR.PATCH, got {v!r}")
        return v

    @field_validator("intent")
    @classmethod
    def _intent_not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("intent must not be blank")
        return v

    @field_validator("voice_stages")
    @classmethod
    def _stage_names_unique(cls, stages: list[AudioStage]) -> list[AudioStage]:
        names = [stage.name for stage in stages]
        duplicated = sorted({name for name in names if names.count(name) > 1})
        if duplicated:
            raise ValueError(f"stage names must be unique; repeated: {duplicated}")
        return stages


class TimelineEntry(Entity):
    type: str  # shot | card | pause
    ref: str | None = None
    start_sec: float = Field(ge=0)
    duration_sec: float = Field(gt=0)


class Timeline(Entity):
    episode_id: str
    entries: list[TimelineEntry] = Field(default_factory=list)
    audio_tracks: list[str] = Field(default_factory=list)

    @property
    def total_duration_sec(self) -> float:
        """Derived, never stored: a stored total can contradict the entries."""
        return max((e.start_sec + e.duration_sec for e in self.entries), default=0.0)

    @property
    def content_sha256(self) -> str:
        """Stable digest of the declarative cut, independent of store metadata."""
        # EpisodeOutput receipts bind to the schema-1 digest representation.
        payload = json.dumps(
            self.schema_v1_payload(), sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


class EpisodeOutput(Entity):
    """Immutable receipt for a rendered episode cut, separate from per-shot outputs."""

    output_id: str = Field(min_length=1, pattern=r"^[A-Za-z0-9_-]+$")
    episode_id: str = Field(min_length=1)
    kind: Literal["cut"] = "cut"
    timeline_store_version: StrictInt = Field(ge=1)
    timeline_sha256: str
    relative_path: str = Field(min_length=1)
    content_sha256: str
    delivery_profile: str = Field(min_length=1)
    storage_resolution: tuple[StrictInt, StrictInt]
    output_fps: StrictInt = Field(gt=0)
    sample_aspect_ratio: str = Field(min_length=1)
    ffmpeg_identity: str = Field(min_length=1)
    credit_manifest_path: str | None = None
    credit_manifest_sha256: str | None = None
    input_manifest_path: str | None = None
    input_manifest_sha256: str | None = None

    @field_validator("credit_manifest_path")
    @classmethod
    def _relative_credit_manifest_path(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if "\x00" in value:
            raise ValueError("credit_manifest_path must not contain NUL")
        posix, windows = PurePosixPath(value), PureWindowsPath(value)
        if posix.is_absolute() or windows.is_absolute() or windows.drive or any(part == ".." for part in value.replace("\\", "/").split("/")):
            raise ValueError("credit_manifest_path must be project-relative")
        return value

    @field_validator("credit_manifest_sha256")
    @classmethod
    def _credit_sha256_hex(cls, value: str | None) -> str | None:
        if value is not None and not re.fullmatch(r"[0-9a-f]{64}", value):
            raise ValueError("credit_manifest_sha256 must be 64 lowercase hexadecimal characters")
        return value

    @field_validator("input_manifest_path")
    @classmethod
    def _relative_input_manifest_path(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not value:
            raise ValueError("input_manifest_path must not be empty")
        if "\x00" in value:
            raise ValueError("input_manifest_path must not contain NUL")
        posix, windows = PurePosixPath(value), PureWindowsPath(value)
        if (posix.is_absolute() or windows.is_absolute() or windows.drive
                or any(part == ".." for part in value.replace("\\", "/").split("/"))):
            raise ValueError("input_manifest_path must be project-relative")
        return value

    @field_validator("input_manifest_sha256")
    @classmethod
    def _input_manifest_sha256_hex(cls, value: str | None) -> str | None:
        if value is not None and not re.fullmatch(r"[0-9a-f]{64}", value):
            raise ValueError("input_manifest_sha256 must be 64 lowercase hexadecimal characters")
        return value

    @model_validator(mode="after")
    def _paired_manifests(self) -> EpisodeOutput:
        if (self.credit_manifest_path is None) != (self.credit_manifest_sha256 is None):
            raise ValueError("credit manifest path and SHA256 must be supplied together")
        if (self.input_manifest_path is None) != (self.input_manifest_sha256 is None):
            raise ValueError("input manifest path and SHA256 must be supplied together")
        return self

    @field_validator("storage_resolution")
    @classmethod
    def _positive_storage_resolution(cls, value: tuple[int, int]) -> tuple[int, int]:
        if len(value) != 2 or any(dimension <= 0 for dimension in value):
            raise ValueError("storage_resolution must contain two positive dimensions")
        return value

    @field_validator("relative_path")
    @classmethod
    def _relative_artifact_path(cls, value: str) -> str:
        if "\x00" in value:
            raise ValueError("relative_path must not contain NUL")
        posix = PurePosixPath(value)
        windows = PureWindowsPath(value)
        if posix.is_absolute() or windows.is_absolute() or windows.drive:
            raise ValueError("relative_path must be project-relative")
        if any(part == ".." for part in value.replace("\\", "/").split("/")):
            raise ValueError("relative_path must not traverse above its project-relative location")
        return value

    @field_validator("content_sha256", "timeline_sha256")
    @classmethod
    def _sha256_hex(cls, value: str) -> str:
        if not re.fullmatch(r"[0-9a-f]{64}", value):
            raise ValueError("hash must be 64 lowercase hexadecimal characters")
        return value

    @field_validator("sample_aspect_ratio")
    @classmethod
    def _positive_sample_aspect_ratio(cls, value: str) -> str:
        parts = value.replace(":", "/").split("/")
        if (len(parts) != 2 or not all(part.isdigit() for part in parts)
                or any(int(part) <= 0 for part in parts)):
            raise ValueError("sample_aspect_ratio must be a positive N:D ratio")
        return value


# --------------------------------------------------------------------------
# provenance and rights
# --------------------------------------------------------------------------


VoiceConsent = Literal["synthetic", "creator_own_voice", "licensed_for_cloning", "licensed_recording"]
#: Consent values under which a recording may be cloned as a speaker voice. A
#: `licensed_recording` (e.g. an open emotional-speech dataset) was licensed for reuse, not
#: for cloning, so it may only lend its *emotion*, never its voice identity.
CLONABLE_VOICE_CONSENT: frozenset[str] = frozenset({"synthetic", "creator_own_voice", "licensed_for_cloning"})


class ModelFrame(BaseModel):
    """Version-bound facing decision and real-world envelope for a generated prop."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    front_yaw_deg: Literal[0, 90, 180, 270]
    nominal_dimensions_m: tuple[float, float, float]
    turntable_run_id: str
    sheet_sha256: str
    source_run_id: str
    source_reference_asset_id: str

    @field_validator("nominal_dimensions_m", mode="before")
    @classmethod
    def finite_dimensions(cls, value: object) -> object:
        if not isinstance(value, (list, tuple)) or len(value) != 3:
            raise ValueError("nominal_dimensions_m must contain width, depth, and height")
        if any(isinstance(item, bool) or not isinstance(item, (int, float)
               ) or not math.isfinite(item) or item <= 0 or item > 20 for item in value):
            raise ValueError("nominal_dimensions_m values must be finite and in (0, 20]")
        return tuple(float(item) for item in value)

    @field_validator("sheet_sha256")
    @classmethod
    def valid_sheet_hash(cls, value: str) -> str:
        if not re.fullmatch(r"[0-9a-f]{64}", value):
            raise ValueError("sheet_sha256 must be a lowercase SHA-256 digest")
        return value

    @field_validator("turntable_run_id", "source_run_id", "source_reference_asset_id")
    @classmethod
    def safe_source_ids(cls, value: str) -> str:
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", value):
            raise ValueError("model frame source ids must be safe ids")
        return value


class ModelGeometry(BaseModel):
    """Measured native bounds for a downloaded model, expressed in Location axes."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    bounds_min_m: tuple[float, float, float]
    bounds_max_m: tuple[float, float, float]
    dimensions_m: tuple[float, float, float]
    up_axis: Literal["+X", "-X", "+Y", "-Y", "+Z", "-Z"] | None = "+Z"
    front_axis: Literal["+X", "-X", "+Y", "-Y", "+Z", "-Z"] | None = None
    forward_axis_convention: str = (
        "glTF +Z maps to Location -Y by the Blender glTF import convention; semantic front unknown"
    )
    coordinate_system: str = "Shotwright Location axes (Blender Z-up)"
    measurement_source: str = "glTF POSITION accessor bounds"

    @field_validator("bounds_min_m", "bounds_max_m", "dimensions_m", mode="before")
    @classmethod
    def finite_model_vectors(cls, value: object) -> object:
        if not isinstance(value, (tuple, list)) or len(value) != 3:
            raise ValueError("model geometry vectors must contain three values")
        if any(
            isinstance(item, bool) or not isinstance(item, (int, float))
            or not math.isfinite(item)
            for item in value
        ):
            raise ValueError("model geometry vectors must contain only finite numbers")
        return tuple(float(item) for item in value)

    @model_validator(mode="after")
    def ordered_bounds(self) -> ModelGeometry:
        expected = tuple(high - low for low, high in zip(self.bounds_min_m, self.bounds_max_m))
        if any(value < 0 for value in expected) or any(value < 0 for value in self.dimensions_m):
            raise ValueError("model geometry bounds and dimensions must be nonnegative and ordered")
        if not any(value > 0 for value in self.dimensions_m):
            raise ValueError("model geometry must have at least one nonzero dimension")
        if any(abs(actual - bound) > 1e-5 for actual, bound in zip(self.dimensions_m, expected)):
            raise ValueError("model geometry dimensions_m must match its bounds")
        return self


class TextureIntent(BaseModel):
    """Intended size and image framing of a texture surface."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    physical_size_m: tuple[StrictFloat, StrictFloat] = Field(
        description="Intended surface width and height in metres (both positive).",
    )
    crop_rect: tuple[StrictFloat, StrictFloat, StrictFloat, StrictFloat] | None = Field(
        default=None,
        description=(
            "Normalized crop [left, top, right, bottom] in [0, 1], with the origin at "
            "the top-left. Null uses the entire source image."
        ),
    )
    tiling_intent: Literal["single_use", "repeat", "seamless"] = Field(
        default="single_use",
        description="Intended texture use only; does not change pixels or repair seams.",
    )

    @field_validator("physical_size_m")
    @classmethod
    def valid_size(cls, value: tuple[float, float]) -> tuple[float, float]:
        if any(not math.isfinite(item) or item <= 0 for item in value):
            raise ValueError("physical_size_m must contain two finite positive lengths")
        return value

    @field_validator("crop_rect")
    @classmethod
    def valid_crop(
        cls, value: tuple[float, float, float, float] | None,
    ) -> tuple[float, float, float, float] | None:
        if value is not None:
            left, top, right, bottom = value
            if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
                raise ValueError("crop_rect must have positive area within normalized image bounds [0, 1]")
        return value


class TextureMetadata(TextureIntent):
    """Provenance and intended surface scale of a texture derived from a generated image."""

    source_reference_asset_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")
    source_reference_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_generation_run_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")


class Asset(Entity):
    asset_id: str
    type: str
    generated: bool
    source_url: str | None = None
    provider: str | None = None
    license: str
    #: FR-16: the weights' or voice's own licence, not merely the engine's
    model_or_voice_license: str | None = None
    file_path: str | None = None
    checksum: str | None = None
    attribution: str | None = None
    #: Poly Haven's API requires visible credit even though assets are CC0
    attribution_surface_required: bool = False
    reuse_scope: str = "project"
    #: FR-16: voice identity needs consent, recorded separately from the licence above.
    #: `None` on every non-voice asset and on records written before this field existed.
    voice_consent: VoiceConsent | None = None
    #: Who consented, how and when, or which licence permits cloning. Required for every
    #: consent value except `synthetic`, where no person's voice is involved.
    voice_consent_basis: str | None = None
    model_frame: ModelFrame | None = None
    model_geometry: ModelGeometry | None = None
    texture_metadata: TextureMetadata | None = None

    @model_validator(mode="after")
    def _texture_metadata_matches_type(self) -> Asset:
        if self.texture_metadata is not None and self.type != "texture":
            raise ValueError("texture_metadata applies only to a texture asset")
        return self

    @model_validator(mode="after")
    def _human_voice_consent_needs_a_basis(self) -> Asset:
        if self.voice_consent not in (None, "synthetic") and not (self.voice_consent_basis or "").strip():
            raise ValueError(
                f"voice_consent {self.voice_consent!r} requires a non-blank voice_consent_basis "
                "naming who consented and how, or the licence that permits cloning"
            )
        return self


class Attestation(Entity):
    """Tier 3 only (6.2): the creator's explicit, recorded act."""

    authorised_by: str
    method: str
    recorded_at: date


class Reference(VersionedEntity):
    reference_id: str
    input_kind: InputKind
    role: ReferenceRole
    owner_scope: str = "project"
    path_or_url: str
    sha256: str | None = Field(None, pattern=r"^[0-9a-f]{64}$")
    media_duration_sec: float | None = Field(None, gt=0, allow_inf_nan=False)
    removed: bool = False
    start_sec: float | None = Field(None, ge=0)
    end_sec: float | None = Field(None, ge=0)
    tags: list[str] = Field(default_factory=list)
    notes: str = ""
    importance: str = "secondary"
    analysis_status: str = "not_inspected"
    permitted_metadata: dict[str, str] = Field(default_factory=dict)
    fetched_at: date | None = None
    inspection_tier: int = Field(1, ge=1, le=3)
    copy_retained: bool = False
    attestation: Attestation | None = None
    rights_status: str = ""

    @model_validator(mode="after")
    def _tier_three_requires_attestation(self) -> Reference:
        if self.inspection_tier == 2:
            raise ValueError("inspection_tier 2 is disabled until hosted inspection is implemented")
        if self.inspection_tier == 3 and self.attestation is None:
            raise ValueError(
                "inspection_tier 3 requires a recorded attestation (6.2) - it is an "
                "explicit act of the creator, not a setting"
            )
        if (
            self.start_sec is not None
            and self.end_sec is not None
            and self.end_sec <= self.start_sec
        ):
            raise ValueError("end_sec must follow start_sec")
        if self.input_kind is InputKind.HOSTED_URL:
            parsed = urlsplit(self.path_or_url)
            if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
                raise ValueError("hosted references require an https URL with a hostname and no embedded credentials")
            if self.sha256 is not None or self.copy_retained:
                raise ValueError("hosted tier 1 references cannot carry a file digest or retained copy")
        return self


class StyleClaim(Entity):
    claim: str
    evidence_tier: EvidenceTier
    reference_id: str | None = None
    reference_version: int | None = Field(None, ge=1)
    inspection_tier: int | None = Field(None, ge=1, le=3)
    timestamp_sec: float | None = Field(None, ge=0)


class StyleBible(VersionedEntity):
    project_id: str
    camera: list[StyleClaim] = Field(default_factory=list)
    composition: list[StyleClaim] = Field(default_factory=list)
    lighting: list[StyleClaim] = Field(default_factory=list)
    temporal_artifacts: list[StyleClaim] = Field(default_factory=list)
    sound_and_pacing: list[StyleClaim] = Field(default_factory=list)
    desired: list[StyleClaim] = Field(default_factory=list)
    avoided: list[StyleClaim] = Field(default_factory=list)
    approval_review_id: str | None = None


# --------------------------------------------------------------------------
# execution and review
# --------------------------------------------------------------------------


class Job(Entity):
    job_id: str
    type: str
    #: The orchestrator process that submitted this job.  The creation time prevents a
    #: recycled PID from being mistaken for the original owner during restart recovery.
    owner_pid: int | None = None
    owner_create_time: float | None = None
    required_vram_gb: float = Field(0.0, ge=0)
    required_ram_gb: float = Field(0.0, ge=0)
    required_disk_gb: float = Field(0.0, ge=0)
    lease_holder_pid: int | None = None
    gpu_slot_retained: bool = False
    state: str = "queued"
    current_phase: str | None = None
    progress: float = Field(0.0, ge=0, le=1)
    attempts: int = Field(0, ge=0)
    warnings: list[str] = Field(default_factory=list)
    #: Completed jobs can return project-relative receipts via the existing journal.
    result: dict[str, object] | None = None
    error_kind: str | None = None
    error_message: str | None = None
    error_cause: dict[str, str] | None = None
    error_traceback: str | None = None
    error_traceback_truncated: bool = False
    error_origin: str | None = None
    resource_metrics: dict[str, float] = Field(default_factory=dict)
    log_path: str | None = None
    shot_id: str | None = None
    #: FR-26 budgets GPU-minutes per shot AND per episode, so a job must know
    #: which episode it belongs to or the episode ceiling cannot be enforced.
    episode_id: str | None = None
    run_id: str | None = None
    target_id: str | None = None
    created_at: str | None = None
    started_at: str | None = None
    finished_at: str | None = None
    #: Why a queued job is not yet running, e.g. "RAM: 10.5 of 11.0 GB free; waiting for it to clear".
    waiting_for: str | None = None
    #: The job was refused at admission (no work ran), so a retry cannot help.
    admission_refused: bool = False


class GenerationRun(Entity):
    run_id: str
    tool: str
    tool_version: str
    #: prompt/script, or the resolved FFmpeg filter graph for a post pass
    invocation: str
    seed: int | None = None
    settings: dict[str, str | bool | int | float] = Field(default_factory=dict)
    input_paths: list[str] = Field(default_factory=list)
    output_paths: list[str] = Field(default_factory=list)
    log_path: str | None = None
    status: str = "pending"
    resource_metrics: dict[str, float] = Field(default_factory=dict)
    #: Content receipts for `output_paths`, keyed by the same relative path.
    #: A *terminal* run (failed/cancelled) records its report here; the success
    #: path hashes its artifacts onto the tool's own entity (e.g. `H3Candidate`).
    #: Optional because FFmpeg and Blender runs share this entity and may have
    #: nothing to receipt, but never free-form: see the validators below.
    output_hashes: dict[str, str] = Field(default_factory=dict)
    # Optional typed source identity for version-bound project artifact receipts.
    target_kind: Literal["location"] | None = None
    target_id: str | None = None
    target_version: StrictInt | None = Field(None, ge=1)
    input_hashes: dict[str, str] = Field(default_factory=dict)
    #: Persisted monotonic order used when several successful Location builds share
    #: one content version. UUID filenames do not encode completion order.
    completion_order: StrictInt | None = Field(None, ge=1)

    @field_validator("input_hashes")
    @classmethod
    def _run_input_hashes(cls, value: dict[str, str]) -> dict[str, str]:
        for name, digest in value.items():
            if not isinstance(name, str) or not (
                name == "script" or re.fullmatch(r"asset:[A-Za-z0-9_-]{1,64}", name)
            ):
                raise ValueError("GenerationRun input hash keys must be 'script' or 'asset:<safe-id>'")
            if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise ValueError(
                    f"GenerationRun input hash for {name!r} must be 64 lowercase hexadecimal characters"
                )
        return value

    @model_validator(mode="after")
    def _location_target_is_complete(self) -> GenerationRun:
        identity = (self.target_kind, self.target_id, self.target_version)
        present = tuple(value is not None for value in identity)
        if any(present) and not all(present):
            raise ValueError(
                "GenerationRun target_kind, target_id, and target_version must be provided together"
            )
        if not any(present):
            if self.input_hashes:
                raise ValueError("GenerationRun input_hashes require a typed target identity")
            return self
        if self.target_kind != "location":
            raise ValueError("GenerationRun target_kind must be 'location'")
        if not isinstance(self.target_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", self.target_id):
            raise ValueError("GenerationRun target_id must be a safe Location id")
        if self.target_version is None:
            raise ValueError("Location GenerationRun target_version is required")
        if not re.fullmatch(r"[0-9a-f]{64}", self.input_hashes.get("script", "")):
            raise ValueError("Location GenerationRun input_hashes require the script SHA-256 under key 'script'")
        return self

    @field_validator("output_hashes")
    @classmethod
    def _run_output_hashes(cls, value: dict[str, str]) -> dict[str, str]:
        for path, digest in value.items():
            if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise ValueError(
                    f"GenerationRun output hash for {path!r} must be 64 lowercase hexadecimal characters"
                )
        return value

    @model_validator(mode="after")
    def _hashes_reference_declared_outputs(self) -> GenerationRun:
        """A receipt must name a path this run actually declares as an output.

        Without this the two fields drift: a hash could name a path `output_paths`
        never listed, so nothing could resolve it back to a file and the receipt
        would be unverifiable -- a field that looks driven but is not.
        """
        unknown = sorted(set(self.output_hashes) - set(self.output_paths))
        if unknown:
            raise ValueError(f"GenerationRun output hashes name undeclared outputs: {unknown}")
        return self


class H3Candidate(Entity):
    """Immutable generated audiovisual candidate; never a production ShotOutput.

    Promotion does not convert this record. It appends a separate GENERATED
    ShotOutput that references the candidate, leaving the candidate untouched.
    """
    candidate_id: str = Field(min_length=1, pattern=r"^[A-Za-z0-9_-]+$")
    episode_id: str = Field(min_length=1)
    shot_id: str = Field(min_length=1)
    shot_version: StrictInt = Field(ge=1)
    job_id: str = Field(min_length=1)
    run_id: str = Field(min_length=1)
    source_output_id: str = Field(min_length=1)
    source_path: str = Field(min_length=1)
    source_sha256: str
    #: Where in the source recording this clip was taken from, in seconds, relative to the
    #: video stream (`native.py` normalises the first decoded frame to zero before
    #: trimming, so a container or audio stream starting earlier does not shift it).
    #:
    #: H3 resamples time -- a 26.0 s / 10 fps source becomes an 8.0 s / 24 fps candidate --
    #: so the delivery render cannot reconstruct the recording's wall clock without this.
    #: Applying `clock_epoch` directly to the candidate's own timeline yields a timestamp
    #: that is monotonic and WRONG, which is worse than an absent one because it does not
    #: announce itself. See adapters/export/CONTRACT.md D4b.
    #:
    #: Defaulted only so candidates recorded before this field existed remain readable,
    #: the same allowance `PostProfileOverlay.font_relative` makes. 0.0 is correct for
    #: every candidate generated so far, all of which used the default start.
    start_seconds: float = Field(0.0, ge=0)
    prompt_sha256: str
    seed: StrictInt = Field(ge=0)
    av_path: str = Field(min_length=1)
    av_sha256: str
    wav_path: str = Field(min_length=1)
    wav_sha256: str
    report_path: str = Field(min_length=1)
    report_sha256: str
    frame_count: StrictInt = Field(gt=0)
    fps: StrictInt = Field(gt=0)
    audio_sample_rate: StrictInt = Field(gt=0)
    audio_channels: StrictInt = Field(gt=0)
    audio_samples_per_channel: StrictInt = Field(gt=0)
    experimental: bool = False

    @field_validator("source_sha256", "prompt_sha256", "av_sha256", "wav_sha256", "report_sha256")
    @classmethod
    def _h3_hashes(cls, value: str) -> str:
        if not re.fullmatch(r"[0-9a-f]{64}", value):
            raise ValueError("H3 hashes must be 64 lowercase hexadecimal characters")
        return value

    @field_validator("source_path", "av_path", "wav_path", "report_path")
    @classmethod
    def _h3_relative_paths(cls, value: str) -> str:
        posix, windows = PurePosixPath(value), PureWindowsPath(value)
        if "\x00" in value or posix.is_absolute() or windows.is_absolute() or windows.drive or any(p == ".." for p in value.replace("\\", "/").split("/")):
            raise ValueError("H3 artifact paths must be project-relative")
        return value


ReviewTargetKind = Literal["shot", "framing", "episode_cut", "style_bible", "h3_candidate", "location"]


class Review(Entity):
    """The only writer of approval state (10.1)."""

    review_id: str
    target_id: str
    target_version: int = Field(ge=1)
    target_kind: ReviewTargetKind
    episode_id: str | None = Field(None, min_length=1)
    actor: Literal["creator", "agent"]
    created_at: datetime
    comment: str = ""
    approval_state: ShotStatus
    created_revision: int | None = Field(None, ge=1)

    @field_validator("created_at")
    @classmethod
    def _require_aware_created_at(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("Review.created_at must be timezone-aware")
        return value

    @model_validator(mode="after")
    def _only_terminal_opinions(self) -> Review:
        if self.target_kind in {"shot", "framing", "episode_cut", "h3_candidate"}:
            if self.episode_id is None:
                raise ValueError(f"a {self.target_kind} Review requires episode_id")
        elif self.target_kind in {"style_bible", "location"} and self.episode_id is not None:
            raise ValueError(f"a {self.target_kind} Review must not have episode_id")
        if self.target_kind == "episode_cut" and self.episode_id != self.target_id:
            raise ValueError("an episode_cut Review requires episode_id to equal target_id")
        allowed = {ShotStatus.APPROVED, ShotStatus.REJECTED}
        if self.approval_state not in allowed:
            raise ValueError(
                f"a Review records approval or rejection, not {self.approval_state.value}"
            )
        return self


class Export(Entity):
    export_id: str = Field(min_length=1, pattern=r"^[A-Za-z0-9_-]+$")
    output_path: str = Field(min_length=1)
    codec: str
    resolution: tuple[int, int]
    frame_rate: float = Field(gt=0)
    post_profile_version: str
    ffmpeg_version: str
    filter_graph_hash: str
    manifest_checksum: str
    validation_results: dict[str, bool] = Field(default_factory=dict)
    silent_audio_added: bool | None = None


#: Every field of CameraProfile must carry a 4.4 tag. Checked at import so a
#: new untagged field fails loudly rather than defaulting to a silent class.
def _assert_camera_profile_fully_tagged() -> None:
    untagged = []
    inherited = set(VersionedEntity.model_fields) | {"camera_id", "profile_name"}
    for name, info in CameraProfile.model_fields.items():
        if name in inherited:
            continue
        extra = info.json_schema_extra or {}
        if not isinstance(extra, dict) or "invalidation" not in extra:
            untagged.append(name)
    if untagged:
        raise RuntimeError(
            "CameraProfile fields lack a 4.4 invalidation tag: "
            + ", ".join(sorted(untagged))
            + " - use post_only() or rebuild_triggering()"
        )


_assert_camera_profile_fully_tagged()
Script.model_rebuild(_types_namespace={"Location": Location})

__all__ = [
    "ArtifactScheduleEntry",
    "Asset",
    "AssetPlacement",
    "Attestation",
    "AudioEncode",
    "AudioHum",
    "AudioHumHarmonic",
    "AudioNoise",
    "AudioPostProfile",
    "AudioStage",
    "Beat",
    "BeatSceneDirection",
    "CameraMode",
    "CameraProfile",
    "EnvironmentBinding",
    "Episode",
    "EpisodeOutput",
    "Export",
    "GenerationRun",
    "H3Candidate",
    "Invalidation",
    "Job",
    "Location",
    "PostProfile",
    "PostProfileEncode",
    "PostProfileOverlay",
    "PostStage",
    "Project",
    "Reference",
    "Review",
    "Script",
    "Shot",
    "ShotOutput",
    "ShotOutputKind",
    "StyleBible",
    "StyleClaim",
    "TextureIntent",
    "TextureMetadata",
    "Timeline",
    "TimelineEntry",
]
