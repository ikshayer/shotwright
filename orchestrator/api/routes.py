"""The shared, typed operation registry for HTTP, CLI, and agent tools."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
import math
from typing import Annotated, Any, BinaryIO, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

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
from orchestrator.domain.entities import (
    CameraProfile,
    Episode,
    Location,
    PostProfile,
    Project,
    Reference,
    ReviewTargetKind,
    RubricScores,
    Script,
    Shot,
    ShotOutputKind,
    StyleBible,
    VoiceConsent,
)
from orchestrator.adapters.perfedit import PauseDetection
from orchestrator.service.audiopost import AudioPostApplyBody, AudioPostProfileCreation
from orchestrator.service.episode_sound import EpisodeSoundRequest
from orchestrator.service.minimax_h3 import H3CancelBody, H3GenerateBody, H3PromoteBody
from orchestrator.service.master_import import MasterImportBody
from orchestrator.service.perfedit import PerformanceEditBody
from orchestrator.service.props import (
    PropMeshBody,
    PropReferenceBody,
    PropTurntableBody,
    RegisterPropBody,
    SurfaceMapsBody,
)
from orchestrator.service.tts import IndexTts2SpeechBody, PiperSpeechBody
from orchestrator.service.stable_audio import StableAudioBody


class OpenRequest(BaseModel):
    """Typed envelope for operations whose adapters are not implemented yet."""

    model_config = ConfigDict(extra="allow")

    project_id: str | None = None
    episode_id: str | None = None
    shot_id: str | None = None


class ScriptRevision(BaseModel):
    script: Script
    expected_version: int


class ShotRevision(BaseModel):
    shot: Shot
    expected_version: int


class EpisodeCreation(BaseModel):
    episode: Episode


class LocationCreation(BaseModel):
    location: Location


class LocationRevision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    location: Location
    expected_version: int = Field(ge=1)


_NTSC_PIPE_PIN_GUIDANCE = (
    " Active tape effects require an explicit `sha256:<64 lowercase hex>` executable pin in "
    "`CameraProfile.analog_artifacts.ntsc_pipe_sha256` or `PostProfile.pinned_binaries['ntsc-pipe']`. "
    "Get the digest from tools/build_ntsc_pipe.ps1. If both pins are set, they must match."
)

_CAMERA_PROFILE_FIELDS_GUIDANCE = (
    "Each of these nine camera effect fields is opt-in: neutral values keep the stored PostProfile "
    "behavior. bitrate_kbps (int|null, 16-20000, neutral None) selects target-rate encoding "
    "with -b:v and -maxrate at the target, -bufsize twice the target, and no CRF; it is a "
    "rate target rather than a minimum, and block_artifacts can hold actual bitrate well "
    "below it when its quantizer floor limits a dark or static scene; "
    "decimation_pattern (str|null, neutral None) accepts 1-16 positive colon-separated "
    "source-frame spans for an uneven cadence whose mean exactly equals source fps / output fps; noise_model "
    "({luma:0-100,chroma:0-100,temporal:bool=true,uniform:bool=true}, neutral {}) adds seeded "
    "component noise; chroma_smearing (float 0-16 storage pixels, neutral 0) blurs chroma "
    "horizontally only; block_artifacts (float 0-1, neutral 0) raises the libx264 quantizer "
    "floor and weakens deblocking (other codecs are refused); sharpening (float 0-3, neutral 0) "
    "sharpens luma with 5x5 unsharp; grade_white_balance (neutral {}) accepts temperature_k "
    "1000-40000 K (6500 neutral), red_gain/green_gain/blue_gain 0.25-4 (1 neutral), brightness -1..1 "
    "(0 neutral), contrast 0..3 (1 neutral) and saturation 0..3 (1 neutral), using "
    "colortemperature, colorchannelmixer and eq; overlay_model (neutral {}) accepts "
    "camera_id_text (nonempty printable str), clock_epoch int >=0, clock_format using only %Y %y %m %d %H %M %S "
    "%p %I %b %a %j plus digits, letters, spaces and / - : . , [ ] ( ), fontsize int 6-96, "
    "x/y int >=0 and placement "
    "in_recording|on_playback; analog_artifacts (neutral {}) optionally activates the pinned, "
    "single-threaded ntsc-rs (ntscrs core crate) v0.9.7 NTSC composite tape stage. Its typed groups are "
    "head_switching (height/offset 0-24, shift -100..100, optional mid-line position/jitter 0-100%), "
    "tracking_noise (height 0-120, wave -50..50, snow 0-1, anisotropy/noise 0-100%), "
    "vhs (SP/LP/EP/none, chroma loss 0-100%, edge wave intensity 0-20 px, speed 0-10, "
    "frequency 0-0.5, detail 1-5, optional sharpen intensity 0-5/frequency 0.5-4), "
    "signal (composite sharpening -1..2, luma smear 0-1, phase error/noise 0-100%, "
    "horizontal/vertical delay -40..40/-20..20, chroma_lowpass_in/out None|Light|Full, "
    "chroma_demodulation Box|Notch|OneLineComb|TwoLineComb|TwoD|TwoDAdaptive, "
    "input_luma_filter None|Box|Notch, field_mode Alternating|Upper|Lower|Both|InterleavedUpper|InterleavedLower, "
    "filter_type ConstantK|Butterworth, vertical_chroma_blend bool), "
    "noise (composite/luma/chroma intensity 0-100%, frequency 0-1 or 0-0.5, detail 1-5; "
    "snow frequency 0-100 and anisotropy 0-100%), and ringing (frequency 0-100%, power 1-10, "
    "intensity 0-10). These groups stack additively with existing camera effects. "
    "in_recording clocks/REC are tape-processed; on_playback clocks stay crisp at cut assembly. "
    "Edge wave adds horizontal picture waviness, not audio wow/flutter. PAL colour behavior is not implemented."
    + _NTSC_PIPE_PIN_GUIDANCE
    + " Active camera fields override a PostProfile stage of the same family: noise, fps "
    "cadence, colortemperature, colorchannelmixer, eq, gblur, unsharp and clock overlay. "
    "decimation_pattern must average exactly source fps / fps. "
    "Core post fields: codec (str, default 'libx264', selects the output encoder); "
    "storage_resolution (tuple[int,int], both positive, default 640x480, sets output pixels); "
    "display_aspect_ratio (str, default '4:3', determines sample aspect ratio); fps (float >0, "
    "default 12, output rate); frame_drop_schedule (list[ArtifactScheduleEntry], default [], "
    "post-decode drop/freeze windows). Their neutral values are the listed defaults. "
    "Rebuild-triggering fields keep their current types, ranges and defaults and affect the "
    "Blender render: camera_mode "
    "cctv|non_cctv ('cctv'); field_of_view_mm float >0 (12); barrel_distortion float (0); "
    "exposure_ev float (0); practical_light_color_k int >0 (3200); practical_light_intensity "
    "float >=0 (1); monochrome_night bool (false); camera_position tuple[float,float,float] "
    "or None (None); camera_mount str or None (None); depth_of_field float or None (None). "
    "They control render-time camera class/framing, lens distortion, exposure, practical-light "
    "color/intensity, monochrome capture, camera placement/mount and depth-of-field blur."
)

_PLAYBACK_OVERLAY_GUIDANCE = (
    " PostProfile clock_format works for both in_recording and on_playback placement. "
    "DejaVu Sans Mono is the default overlay font; install it in an existing project with "
    "install_default_overlay_font. on_playback clocks are drawn per Shot segment after "
    "conform at cut resolution, and the assembled cut is what gets reviewed."
)


class CameraProfileCreation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    camera_profile: CameraProfile = Field(description=_CAMERA_PROFILE_FIELDS_GUIDANCE)


class PostProfileCreation(BaseModel):
    post_profile: PostProfile


class ScriptDraft(BaseModel):
    script: Script


class ShotProposal(BaseModel):
    shots: list[Shot]


class RubricRequest(BaseModel):
    scores: RubricScores


class ReviewRecording(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target_kind: ReviewTargetKind
    target_id: str
    target_version: int = Field(ge=1)
    episode_id: str | None = None
    approval_state: Literal["approved", "rejected"]
    comment: str = ""
    rubric_scores: list[RubricScores] = Field(default_factory=list)
    waiver_text: str | None = None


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
    model_config = ConfigDict(extra="forbid")


class ForceRecoveryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    confirm_owner_stopped: Literal[True] = Field(
        description="Required explicit confirmation that the recorded job owner has stopped.",
    )


class CutAssemblyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    credit_card_duration_sec: float = Field(5.0, gt=0, allow_inf_nan=False)
    required_disk_gb: float = Field(0.0, ge=0, allow_inf_nan=False)
    audio_tracks: list[str] | None = Field(None, max_length=32)


class DoctorQuery(BaseModel):
    deep: bool = False


class HealthQuery(BaseModel):
    detailed: bool = False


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

    camera_profile: CameraProfile = Field(description=_CAMERA_PROFILE_FIELDS_GUIDANCE)
    expected_version: int = Field(ge=1, description="Current CameraProfile mutation token.")


class ShotOutputsQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")

    record_version: int | None = Field(None, ge=1)
    kind: ShotOutputKind | None = None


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


class AudioReviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target: AudioReviewTarget
    brief: str
    mode: Literal["audio", "joint"] = "audio"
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


class RubricEvaluationEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    index: int = Field(ge=0, strict=True)
    scores: RubricScores


class RubricEvaluationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scores: list[RubricEvaluationEntry]


class ProjectExportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    episode_id: str = Field(min_length=1)
    cut_output_id: str = Field(min_length=1, pattern=r"^[A-Za-z0-9_-]+$")
    expected_version: int = Field(strict=True, gt=0)


class ScriptDerivationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    expected_version: int = Field(ge=1)
    expected_episode_version: int = Field(ge=1)
    expected_shot_versions: dict[str, int]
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
    Operation("health", "GET", "/health", "Check API liveness. Set detailed=true for environment readiness checks.", False, "api", HealthQuery, _call("health")),
    Operation("doctor", "GET", "/doctor", "Check local pipeline binaries, ComfyUI availability and machine resources. Set deep=true for additional diagnostics.", False, "platform.doctor", DoctorQuery, _call("doctor")),
    Operation("setup_status", "GET", "/setup-status", "Inspect per-stage setup readiness (ready, skipped, missing, misconfigured), controlling settings paths, and next steps without starting workers or writing files.", False, "platform.setup", None, _call("setup_status")),
    Operation("create_project", "POST", "/projects", "Create a project. payload is a bare Project, not wrapped: project_id (also its directory name) and title are required; story_brief, style_defaults, default_duration_sec (default 180) and output_profile (default dvr-2005) are optional. Seeds the dvr-2005, low-light-bw and consumer-2002 camera and post profiles, and installs the pinned DejaVu Sans Mono font and licence. Answers 409 if the project already exists." + _PLAYBACK_OVERLAY_GUIDANCE, True, "service.dependencies.create_project / store", Project, _call("create_project")),
    Operation("create_camera_profile", "POST", "/projects/{project_id}/camera-profiles/{camera_id}", "Create a CameraProfile (version 1) for camera_id. payload {camera_profile: CameraProfile}: camera_id must match the path and profile_name is required. " + _CAMERA_PROFILE_FIELDS_GUIDANCE + " Existing Shots using this camera are checked against their PostProfiles when the project overlay font is available; on_playback overlays are measured at cut resolution. The response includes overlay_fit status and undecidable checks. Every project already has dvr-2005, low-light-bw and consumer-2002; an existing camera_id answers 409." + _PLAYBACK_OVERLAY_GUIDANCE, True, "service.dependencies.create_camera_profile", CameraProfileCreation, _call("create_camera_profile")),
    Operation("create_post_profile", "POST", "/projects/{project_id}/post-profiles/{profile_name}", "Create a PostProfile: a versioned CCTV video degradation chain (FFmpeg stages, pinned binaries, output fps and resolution, overlay, encode). payload {post_profile: PostProfile}: name must match profile_name and semver must be MAJOR.MINOR.PATCH. Profiles are never overwritten; an existing name answers 409." + _NTSC_PIPE_PIN_GUIDANCE + _PLAYBACK_OVERLAY_GUIDANCE, True, "service.dependencies.create_post_profile", PostProfileCreation, _call("create_post_profile")),
    Operation("create_audio_post_profile", "POST", "/projects/{project_id}/audio-post-profiles/{profile_name}", "Create an audio post profile: a versioned, seeded voice degradation chain, pinned to the installed FFmpeg", True, "service.audiopost", AudioPostProfileCreation, _call("create_audio_post_profile")),
    Operation("create_episode", "POST", "/projects/{project_id}/episodes", "Create an episode in an existing project. payload {episode: Episode}: episode_id, project_id (must match the path), number (1 or more) and duration_target_sec (the authoritative runtime). Shots are added later by propose_shots or derive_script_scene_plan. An existing episode_id answers 409.", True, "service.dependencies.create_episode", EpisodeCreation, _call("create_episode")),
    Operation("create_location", "POST", "/projects/{project_id}/locations/{location_id}", "Create a project Location (version 1): the room a shot is set in, with its base shell and asset placements. payload {location: Location}: location_id must match the path; base_shell is american_living_room, scene_look is bright or low_key, and placements position assets by asset_id. An existing location_id answers 409. derive_script_scene_plan creates Locations from Script.scenes itself, so use this only for a standalone room.", True, "service.dependencies.create_location", LocationCreation, _call("create_location")),
    Operation("revise_location", "POST", "/projects/{project_id}/locations/{location_id}/revise", "Revise a Location and invalidate the shots built on it. payload {location, expected_version}: location is the full successor (version + 1, supersedes = the current version, no approval), expected_version is the current mutation token (a 409 version_conflict reports it as actual), and every episode in the project is checked. A rebuild-relevant change marks affected approved shots stale and clears the episode's approved cut. Returns the location and the shot_ids invalidated.", True, "service.dependencies.revise_location", LocationRevision, _call("revise_location")),
    Operation("list_projects", "GET", "/projects", "List every project as its full Project record (read-only). Start here to find a project_id.", False, "store", None, _call("list_projects")),
    Operation("load_project", "GET", "/projects/{project_id}", "Load one project's Project record (read-only); answers 404 if it does not exist.", False, "store", None, _call("load_project")),
    Operation("install_default_overlay_font", "POST", "/projects/{project_id}/assets/fonts/install-default", "Install the pinned DejaVu Sans Mono font and licence into an existing project at assets/fonts/overlay.ttf and assets/fonts/LICENSE-DejaVu.txt. Send an empty object. Never overwrites; if a target already exists it refuses and names the existing file's SHA-256. Returns the installed relative paths and font digest. Use this when a project-local overlay font is missing.", True, "service.dependencies.install_default_overlay_font", EmptyRequest, _call("install_default_overlay_font")),
    Operation("draft_script", "POST", "/projects/{project_id}/episodes/{episode_id}/scripts/draft", "Save an agent-written Script as version 1; it generates and invalidates nothing. payload {script: Script}: script_id, episode_id (must match the path), logline, beats (beat_id, target_sec, subtlety 1-5, optional narration_text, caption_text and scene_direction), beat_to_shot and scenes (embedded Location blueprints). The episode must exist. An existing script_id answers 409; use revise_script after the first draft.", True, "service.dependencies.draft_script", ScriptDraft, _call("draft_script")),
    Operation("revise_script", "POST", "/projects/{project_id}/episodes/{episode_id}/scripts/revise", "Append a new Script version. payload {script, expected_version}: script is the full successor (version + 1, supersedes = the current version, no approval) and expected_version is the current mutation token (a 409 version_conflict reports it as actual). Approved shots affected by changed beats, beat_to_shot entries or scenes become stale, and episodes with affected shots lose their approved cut; a change that touches no shot (a logline, say) invalidates nothing. Returns the script and the shot_ids invalidated.", True, "service.dependencies.revise_script", ScriptRevision, _call("revise_script")),
    Operation("derive_script_scene_plan", "POST", "/projects/{project_id}/episodes/{episode_id}/scripts/{script_id}/derive", "Turn a structured Script into production records: a Location for each of Script.scenes and one Shot per beat (duration from target_sec; location_id, camera_profile, framing, event_sec and anomaly from the beat's scene_direction), checking each shot's scene plan without rendering. Missing records are created (new shots are draft Blender shots), changed ones get a new version (shots return to draft), and unchanged ones, including approved shots, are kept as they are. Every beat needs a scene_direction and a beat_to_shot entry. payload {expected_version, expected_episode_version, expected_shot_versions, expected_location_versions}: the script and episode mutation tokens, then maps of tokens covering exactly the beat_to_shot shot ids and the Script.scenes location ids (0 for records that do not exist yet). It proposes and revises shots itself, so there is no need to call propose_shots afterwards. Returns what changed, the new tokens and a timing summary against the episode target.", True, "service.script_authoring.derive_script_scene_plan", ScriptDerivationRequest, _call("derive_script_scene_plan")),
    Operation("list_episode_credits", "GET", "/projects/{project_id}/episodes/{episode_id}/credits", "List the licence credits for every asset in an episode's built scenes, plus publication blockers (a licence other than CC0 or CC-BY-4.0, or an unsuitable reuse scope). Read-only, but it fails unless every shot in the episode already has a build_scene output.", False, "service.credits.collect_episode_credits", None, _call("list_episode_credits")),
    Operation("propose_shots", "POST", "/projects/{project_id}/episodes/{episode_id}/shots/propose", "Append new draft Shots (version 1) to an episode and its shot list; generates nothing. payload {shots: [Shot]}: each needs shot_id, episode_id (must match the path) and duration_sec, plus optional location_id, camera_profile, beat_id, narrative_beat, framing, event_sec and anomaly. If any shot_id already exists it answers 409 and writes nothing. Prefer derive_script_scene_plan when the shots come from a script.", True, "service.dependencies.propose_shots", ShotProposal, _call("propose_shots")),
    Operation("revise_shot", "POST", "/projects/{project_id}/episodes/{episode_id}/shots/{shot_id}/revise", "Append a new Shot version. payload {shot, expected_version}: shot is the full successor (version + 1, supersedes = the current version, status draft, no approval) whose shot_id and episode_id match the path, and expected_version is the current mutation token (a 409 version_conflict reports it as actual). Changing camera_profile requires clearing camera_profile_version.", True, "service.dependencies.revise_shot", ShotRevision, _call("revise_shot")),
    Operation("search_assets", "GET", "/projects/{project_id}/assets/search", "Search Poly Haven (CC0 models, textures and HDRIs) or Sketchfab (downloadable models only, CC0 or CC-BY-4.0 only); writes nothing. Params: q (required), provider (polyhaven or sketchfab), asset_type (model, texture or hdri), limit (1-50), page (1-3) and categories (slugs from list_asset_categories). Each result has a source_asset_id, licence, attribution and thumbnail_url; pass source_asset_id to asset_preview or acquire_asset.", False, "service.sourcing.search_assets", AssetSearchRequest, _call("search_assets")),
    Operation("list_asset_categories", "GET", "/projects/{project_id}/assets/categories", "List the category slugs a provider offers for an asset_type (Sketchfab offers models only), for filtering search_assets. Read-only.", False, "service.sourcing.list_asset_categories", AssetCategoryRequest, _call("list_asset_categories")),
    Operation("asset_preview", "GET", "/projects/{project_id}/assets/preview", "Fetch one search result's thumbnail as an image (JPEG, PNG or WebP, at most 2 MiB and 2048 px) so you can look at it before acquiring. Params: provider and source_asset_id (for Sketchfab, the 32-hex model uid). Read-only.", False, "service.sourcing.preview_asset", AssetPreviewRequest, _call("asset_preview")),
    Operation("acquire_asset", "POST", "/projects/{project_id}/assets/acquire", "Download one provider asset and register it as a project Asset carrying its licence and attribution. payload: provider, source_asset_id (from search_assets), expected_version 0, asset_type matching the search result, an optional asset_id (generated if omitted), and for Poly Haven resolution (1k, 2k or 4k), map and format. Poly Haven models are repacked as GLB; Sketchfab needs the configured API token and refuses any licence but CC0-1.0 or CC-BY-4.0. Returns the Asset record.", True, "service.sourcing.acquire_asset", AssetAcquireRequest, _call("acquire_asset")),
    Operation("asset_browser", "GET", "/projects/{project_id}/assets/browser", "Render an HTML page for a person: provider search results with thumbnails and licences, plus the project's registered assets and credits. Takes the search_assets params, but q is optional; without it the page shows only the saved assets. Use search_assets for structured results.", False, "service.sourcing.search_assets", AssetBrowserRequest, _call("asset_browser")),
    Operation("search_freesound", "GET", "/projects/{project_id}/assets/freesound/search", "Search Freesound for audio effects and ambience. Returns only supported CC0 and CC-BY metadata and a safe preview URL; the search writes nothing. Configure [freesound].api_terms_basis for the applicable API terms.", False, "service.freesound.search_freesound", FreesoundSearchRequest, _call("search_freesound")),
    Operation("acquire_freesound_sound", "POST", "/projects/{project_id}/assets/freesound/acquire", "Fetch fresh Freesound metadata, refuse unsupported licences or channel counts, download and normalize the original to a contained WAV, then register its licence, attribution and source hashes. Send sound_id and expected_version=0; asset_id defaults to freesound-{sound_id}.", True, "service.freesound.acquire_freesound_sound", FreesoundAcquireRequest, _call("acquire_freesound_sound")),
    Operation("create_asset", "POST", "/projects/{project_id}/assets", "Register a project-local asset file", True, "service.assets.register_asset", AssetRegistration, _call("create_asset"), upload=True),
    Operation("build_scene", "POST", "/projects/{project_id}/episodes/{episode_id}/shots/{shot_id}/scene", "Build the shot's Blender scene from its Shot, CameraProfile and Location, without rendering. payload {} (the shot comes from the path). The shot needs a positive duration_sec and a resolvable camera_profile; a draft shot moves to blocking on success (a rebuild of a shot already building stays building). Run this before render_preview, render_master and list_episode_credits.", True, "scene builder adapter", OpenRequest, _call("build_scene")),
    Operation("render_preview", "POST", "/projects/{project_id}/episodes/{episode_id}/shots/{shot_id}/preview", "Render a quick framing preview (Blender Workbench, flat grey) from the built scene, so framing can be checked before the full render. payload {}. Requires a build_scene output for the current shot version and shot status blocking; if registered assets changed since the build, run build_scene again.", True, "preview renderer adapter", OpenRequest, _call("render_preview")),
    Operation("render_master", "POST", "/projects/{project_id}/episodes/{episode_id}/shots/{shot_id}/master", "Render the shot's full master with Blender from the built scene. payload {}. Requires shot status blocking (or building, or failed for a retry), a build_scene output that still matches the shot's Location version, and framing approved or not required; moves the shot to building. A shot already in review needs a revise_shot successor and a new build before it can be rendered again. Follow it with degrade_media.", True, "master renderer adapter", OpenRequest, _call("render_master")),
    Operation("register_external_master", "POST", "/projects/{project_id}/episodes/{episode_id}/shots/{shot_id}/masters/register", "Register a contained, hash-verified external Blender master and retain its .blend source as provenance. Provide expected_version as the ShotOutput ledger token (0 when empty), shot_version, project-relative video_path and source_scene_path, their lowercase SHA-256 digests, blender_version, and rights_basis. The video must be one readable MKV, MP4, or MOV video stream. This appends a MASTER receipt without changing Shot lifecycle state.", True, "service.master_import.register_external_master", MasterImportBody, _call("register_external_master")),
    Operation("generate_media", "POST", "/projects/{project_id}/media/generate", "Generate still media. Omitting request.models uses the pinned default profile (Z-Image Base + RealGen V2 at 0.6); profile may be z_image_realgen, z_image, or flux2_klein (FLUX.2 klein 4B), and request.prompt is required.", True, "media generation adapter", OpenRequest, _call("generate_media")),
    Operation("generate_prop_reference", "POST", "/projects/{project_id}/props/references", "Queue one generated prop reference image. Poll report_jobs for completion, then call get_prop_reference to inspect it before generate_prop_mesh.", True, "service.props", PropReferenceBody, _call("generate_prop_reference")),
    Operation("generate_prop_mesh", "POST", "/projects/{project_id}/props/meshes", "Queue one TRELLIS.2 mesh from a prop reference created by generate_prop_reference. Poll report_jobs, then render_prop_turntable to choose its facing before registration.", True, "service.props", PropMeshBody, _call("generate_prop_mesh")),
    Operation("render_prop_turntable", "POST", "/projects/{project_id}/props/meshes/{run_id}/turntable", "Queue a new immutable four-view Blender turntable for a completed mesh run. Poll report_jobs, then call get_prop_turntable; the front is the side facing the camera, so pass the yaw whose cell shows the front to register_prop.", True, "service.props", PropTurntableBody, _call("render_prop_turntable")),
    Operation("register_prop", "POST", "/projects/{project_id}/props/meshes/{run_id}/register", "Register a completed mesh as a model Asset using the selected turntable_run_id, front_yaw_deg and nominal dimensions. Then place the asset in a Location; the worker applies its facing before fitting it to AssetPlacement.dimensions.", True, "service.props", RegisterPropBody, _call("register_prop")),
    Operation("generate_surface_maps", "POST", "/projects/{project_id}/props/surface-maps", "Queue four MatFuse material maps as one material Asset. Poll report_jobs, then place the material_asset_id in a model placement's surface_detail to apply its normal and roughness maps.", True, "service.props", SurfaceMapsBody, _call("generate_surface_maps")),
    Operation("get_prop_reference", "GET", "/projects/{project_id}/props/references/{asset_id}", "Read and verify one generated prop reference image after generate_prop_reference completes; inspect it before submitting generate_prop_mesh.", False, "service.props", None, _call("get_prop_reference"), returns_images=True),
    Operation("get_prop_turntable", "GET", "/projects/{project_id}/props/turntables/{turntable_run_id}", "Read and verify one immutable turntable sheet after render_prop_turntable completes. The front is the side facing the camera; pass the yaw whose cell shows the front to register_prop.", False, "service.props", None, _call("get_prop_turntable"), returns_images=True),
    Operation("degrade_media", "POST", "/projects/{project_id}/episodes/{episode_id}/shots/{shot_id}/degrade", "Apply the CCTV degradation (an FFmpeg PostProfile composed from the shot and its CameraProfile) to the shot's latest master. payload {}; the request is rebuilt from stored state. Requires a render_master output for the current shot version and shot status building or post_stale; post_stale moves to building before FFmpeg, reuses the existing master without rendering, and success moves the shot to review. Active analog_artifacts runs the pinned, single-threaded ntsc-rs (ntscrs) stage after camera effects and before encode; a missing or mismatched binary fails before the run starts. In-recording overlays fit storage_resolution and pass through tape; on_playback clocks stay crisp and are drawn during assemble_cut at cut resolution. Install a missing default font with install_default_overlay_font." + _NTSC_PIPE_PIN_GUIDANCE, True, "PostProfile adapter", OpenRequest, _call("degrade_media")),
    Operation("assemble_cut", "POST", "/projects/{project_id}/episodes/{episode_id}/cut/assemble", "Assemble an Episode cut as a queued CPU FFmpeg job. The cut binds the exact Shot outputs and optional audio Assets by SHA-256. Send audio_tracks as an ordered list of registered project-relative WAV paths aligned to cut time zero. Omit audio_tracks to keep the current Timeline tracks or send an empty list for a video-only cut. Use generate_episode_sound to prepare ambience or effects. Send credit_card_duration_sec (positive, default 5.0) and required_disk_gb (default 0). Every Shot must be in review or approved with a degraded output for its current version. Returns job_id and state. Find the completed cut in list_cuts, inspect it with inspect_output, and approve it with approve_cut." + _PLAYBACK_OVERLAY_GUIDANCE, True, "episode cut assembly adapter", CutAssemblyRequest, _call("assemble_cut")),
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
    Operation("generate_episode_sound", "POST", "/projects/{project_id}/assets/audio/procedural", "Generate a seeded procedural ambience or effect stem as a registered mono 48 kHz WAV. Add its file_path to assemble_cut audio_tracks.", True, "service.episode_sound", EpisodeSoundRequest, _call("generate_episode_sound")),
    Operation("generate_h3_candidate", "POST", "/projects/{project_id}/episodes/{episode_id}/shots/{shot_id}/h3-candidates", "Generate an opt-in MiniMax H3 audiovisual candidate", True, "service.minimax_h3", H3GenerateBody, _call("generate_h3_candidate")),
    Operation("list_h3_candidates", "GET", "/projects/{project_id}/episodes/{episode_id}/shots/{shot_id}/h3-candidates", "List immutable H3 candidate receipts", False, "store", None, _call("list_h3_candidates")),
    Operation("promote_h3_candidate", "POST", "/projects/{project_id}/episodes/{episode_id}/shots/{shot_id}/h3-candidates/{candidate_id}/promote", "Promote an approved H3 candidate to a production output", True, "service.minimax_h3", H3PromoteBody, _call("promote_h3_candidate")),
    Operation("cancel_h3_candidate", "POST", "/projects/{project_id}/episodes/{episode_id}/shots/{shot_id}/h3-candidates/{job_id}/cancel", "Cancel an H3 candidate job", True, "jobs.queue", H3CancelBody, _call("cancel_h3_candidate")),
    Operation("inspect_h3", "GET", "/models/minimax-h3", "Inspect configured MiniMax H3 runtime", False, "service.minimax_h3", None, _call("inspect_h3")),
    Operation("inspect_tts", "GET", "/models/tts", "Inspect configured text-to-speech runtimes (Piper, IndexTTS-2) and the Piper voice catalog", False, "service.tts", None, _call("inspect_tts")),
    Operation("inspect_stable_audio", "GET", "/models/stable-audio", "Inspect Stable Audio enablement and configured pin file presence/size without hashing weights or launching ComfyUI.", False, "service.stable_audio", None, _call("inspect_stable_audio")),
    Operation("generate_stable_audio", "POST", "/projects/{project_id}/episodes/{episode_id}/shots/{shot_id}/audio/stable-audio", "Queue a deterministic, shot-bound Stable Audio 3 Medium generated WAV take. Send prompt, optional negative_prompt, seconds, seed, optional steps/cfg/sampler and expected_version (the current Shot mutation token). The immutable take does not change Shot status; its rights basis is the Stability AI Community License.", True, "service.stable_audio", StableAudioBody, _call("generate_stable_audio")),
    Operation("generate_piper_speech", "POST", "/projects/{project_id}/episodes/{episode_id}/shots/{shot_id}/speech/piper", "Synthesise a processed-source voice take (PA, answering machine, broadcast) with Piper on the CPU", True, "service.tts", PiperSpeechBody, _call("generate_piper_speech")),
    Operation("generate_indextts2_speech", "POST", "/projects/{project_id}/episodes/{episode_id}/shots/{shot_id}/speech/indextts2", "Synthesise a diegetic voice take with IndexTTS-2 on the GPU, cloning a consented speaker reference and steering emotion", True, "service.tts", IndexTts2SpeechBody, _call("generate_indextts2_speech")),
    Operation("apply_audio_post_profile", "POST", "/projects/{project_id}/episodes/{episode_id}/shots/{shot_id}/speech/post", "Degrade a registered voice take with an AudioPostProfile on the CPU; the result is a new voice Asset with the source take's rights", True, "service.audiopost", AudioPostApplyBody, _call("apply_audio_post_profile")),
    Operation("inspect_take_pauses", "GET", "/projects/{project_id}/assets/{asset_id}/pauses", "Find the pauses in a registered voice take (read-only, model-free), so an agent can write a performance edit", False, "service.perfedit", PauseDetection, _call("inspect_take_pauses")),
    Operation("apply_performance_edit", "POST", "/projects/{project_id}/episodes/{episode_id}/shots/{shot_id}/speech/edit", "Widen a take's own pauses, add procedural breaths, a gain contour and a false start on the CPU, leaving speech samples bit-identical; the result is a new voice Asset with the source take's rights", True, "service.perfedit", PerformanceEditBody, _call("apply_performance_edit")),
    Operation("report_jobs", "GET", "/projects/{project_id}/jobs", "List every job record in the project, sorted by job_id, with its state (no filtering). Poll this after an asynchronous tool answers 202 with a job_id.", False, "jobs.queue", None, _call("report_jobs")),
    Operation("apply_typed_feedback", "POST", "/projects/{project_id}/feedback", "Not implemented yet: always answers 501 missing_adapter. Do not call it; revise the script, shot or location directly instead.", True, "service.apply_typed_feedback", OpenRequest, _call("apply_typed_feedback")),
    Operation("score_rubric", "POST", "/projects/{project_id}/rubric/score", "Score one sample against the five yes/no realism criteria and report whether it passes; nothing is stored. payload {scores: {mount_inferable, plausible_place, no_unmotivated_movement, stable_light_and_geometry, integrated_anomaly}}, all booleans. passed is true when at least 4 of 5 hold and no_unmotivated_movement is one of them.", True, "domain.entities.RubricScores", RubricRequest, _call("score_rubric")),
    Operation("record_review", "POST", "/projects/{project_id}/reviews", "Record an immutable creator or agent opinion about an existing target version. Send target_kind, target_id, target_version, optional episode_id, approval_state, comment, rubric_scores and waiver_text; the target version must already exist. Returns the dated Review and never changes approval state.", True, "service.approval.record_review", ReviewRecording, _call("record_review")),
    Operation("list_reviews", "GET", "/projects/{project_id}/reviews", "List dated Reviews in a project, including legacy unscoped records. Query target_kind, target_id and episode_id as exact-match filters; the project must exist. Returns matching Review records in creation order.", False, "store", ReviewListQuery, _call("list_reviews")),
    Operation("approve_framing", "POST", "/projects/{project_id}/episodes/{episode_id}/shots/{shot_id}/framing/approve", "Creator-only: approve pending framing for a Shot after its preview exists. Send expected_version and optional review_id/comment; framing must be pending and have a current preview. Without review_id, an approving Review is recorded first. Returns the updated Shot. Agent approval requires approvals.agent_may_approve=true; otherwise use the CLI.", True, "service.approval.approve_framing", ApprovalRequest, _call("approve_framing"), creator_only=True),
    Operation("approve_shot", "POST", "/projects/{project_id}/episodes/{episode_id}/shots/{shot_id}/approve", "Creator-only: approve a Shot after its dependencies are current and framing is approved or not required. Send expected_version and optional review_id/comment; the Shot and its exact Review must exist. Without review_id, an approving Review is recorded first. Returns the updated Shot. Agent approval requires approvals.agent_may_approve=true; otherwise use the CLI.", True, "service.approval.approve_shot", ApprovalRequest, _call("approve_shot"), creator_only=True),
    Operation("approve_cut", "POST", "/projects/{project_id}/episodes/{episode_id}/cut/approve", "Creator-only: approve one exact cut from list_cuts after its Timeline is current, its receipt binds the SHA-256 of its Shot-input sidecar, and every Shot in that cut has a current DEGRADED output and is in an approvable state. A cut that predates output binding cannot be approved; reassemble it with assemble_cut. Send expected_version, cut_output_id and optional review_id/comment; without review_id, an approving Review is recorded first. Returns the updated Episode. Export can ship only this exact cut. Agent approval requires approvals.agent_may_approve=true; otherwise use the CLI.", True, "service.approval.approve_episode", CutApprovalRequest, _call("approve_cut"), creator_only=True),
    Operation("resume_invalidations", "POST", "/projects/{project_id}/invalidations/resume", "Resume pending dependency invalidation cascades after a partial upstream revision. Send an empty object; pending cascade plans must be valid. Returns the cascade ids resumed (or an empty list when none are pending).", True, "service.dependencies.resume_invalidations", EmptyRequest, _call("resume_invalidations")),
    Operation("revise_camera_profile", "POST", "/projects/{project_id}/camera-profiles/{camera_id}/revise", "Revise a CameraProfile and check every episode for affected Shots. Send camera_profile and expected_version; camera_id must match the path and expected_version is the current mutation token. " + _CAMERA_PROFILE_FIELDS_GUIDANCE + " Post-only edits are re-derived from the existing master and mark current review/approved Shots post_stale only when their latest degraded receipt's derived-spec hash differs; they do not rerender and they revoke affected episode cut approvals. A mixed change follows rebuild behavior and marks affected approved Shots stale. Overlay fits are checked at storage_resolution for in_recording and cut resolution for on_playback when the project font is available. The HTTP response returns the revised profile and marked shot ids; direct service callers can inspect undecidable fit notes." + _PLAYBACK_OVERLAY_GUIDANCE, True, "service.dependencies.revise_camera_profile", CameraProfileRevision, _call("revise_camera_profile")),
    Operation("cancel_job", "POST", "/projects/{project_id}/jobs/{job_id}/cancel", "Request cancellation of a job pending or active in this JobRunner. Send an empty object; the JobRunner must know the job id. Returns job_id, its current state, and whether cancellation was requested. An active job may remain queued or running until its worker stops and persists terminal receipts; terminal jobs return cancellation_requested=false. A self-owned job this runner lost is recovered from its saved request and returned failed; a recovery failure returns HTTP 409 with its message and leaves the job nonterminal for retry. A dead recorded owner requires reconcile_jobs. A live or ambiguous recorded owner requires cancellation through that process or waiting. A job without a complete owner identity can use creator-only force_recover_job after creator confirmation; that confirmation is the only evidence.", True, "service.runner.JobRunner.cancel", EmptyRequest, _call("cancel_job")),
    Operation("force_recover_job", "POST", "/projects/{project_id}/jobs/{job_id}/force-recover", "Creator-only: recover one nonterminal legacy job whose owner_pid or owner_create_time is missing. Send {confirm_owner_stopped: true}; the creator's confirmation is the only evidence that its owner stopped. Jobs with a recorded owner identity are refused with HTTP 409: dead owners require reconcile_jobs, while live or ambiguous owners require cancellation through that process or waiting. Jobs tracked by this runner are refused; a held per-job lock only indicates a journal write in progress and does not establish owner liveness. Saved recovery hooks replay before the job is failed; a legacy job without a saved request is failed with no receipts invented. Recovery failures return recovery_status=recovery_failed with a separate message and leave the job nonterminal. Agent access to creator-only operations requires approvals.agent_may_approve=true; otherwise use the CLI.", True, "service.runner.JobRunner.force_recover_job", ForceRecoveryRequest, _call("force_recover_job"), creator_only=True),
    Operation("reconcile_jobs", "POST", "/projects/{project_id}/jobs/reconcile", "Reconcile jobs and adapter runtime directories whose recorded owners are provably dead. Jobs with live or unverifiable owners are left unchanged and listed as protected; the response also reports runtime cleanup and stale GPU lease handling. Send an empty object.", True, "service.runner.JobRunner.reconcile_project", EmptyRequest, _call("reconcile_jobs")),
    Operation("list_shot_outputs", "GET", "/projects/{project_id}/episodes/{episode_id}/shots/{shot_id}/outputs", "List verified output receipts for a Shot across its versions. Query optional record_version and kind filters; the Episode must exist. Returns matching ShotOutput records in append order.", False, "store", ShotOutputsQuery, _call("list_shot_outputs")),
    Operation("list_cuts", "GET", "/projects/{project_id}/episodes/{episode_id}/cuts", "List verified rendered cut receipts for an Episode. The Episode must exist. Returns its EpisodeOutput records in append order.", False, "store", None, _call("list_cuts")),
    Operation("inspect_output", "GET", "/projects/{project_id}/episodes/{episode_id}/outputs/{output_id}/frame", "Inspect one hash-verified output frame. Query at_sec (finite and non-negative; images ignore it); the output id must exist in the Episode. Preview, still, generated images, masters, degraded videos, generated videos and cuts return a PNG; scene outputs require render_preview.", False, "service.inspect.inspect_output", InspectOutputQuery, _call("inspect_output")),
    Operation("contact_sheet", "GET", "/projects/{project_id}/episodes/{episode_id}/outputs/{output_id}/contact-sheet", "Return a labelled PNG contact sheet from a hash-verified video output. Send frames (2–16), optional ascending times (2–16 seconds values), and mode=frames or difference; the output receipt must exist and identify a supported video. For rubric review, first call rubric_sample, then pass its sample times here (or inspect_output for each sample); evaluate with evaluate_rubric and record the opinion with record_review.", False, "service.perception.contact_sheet", ContactSheetQuery, _call("contact_sheet")),
    Operation("rubric_sample", "GET", "/projects/{project_id}/episodes/{episode_id}/cuts/{output_id}/rubric-sample", "Return the deterministic FR-22 sample plan for one verified cut, using its pinned Timeline and Shot versions where available. The cut must exist in list_cuts. Use contact_sheet with the returned times (or inspect_output per sample), submit scores to evaluate_rubric, then record the result with record_review.", False, "service.perception.rubric_sample", None, _call("rubric_sample")),
    Operation("evaluate_rubric", "POST", "/projects/{project_id}/episodes/{episode_id}/cuts/{output_id}/rubric-evaluate", "Evaluate one RubricScores object for every index in rubric_sample's plan; extra fields are forbidden and missing or extra indices answer 422. The verified cut must still exist. Returns the pass verdict and per-sample results without storing them; record the outcome with record_review (target_kind=episode_cut, rubric_scores, and creator waiver_text for a failing cut).", True, "service.perception.evaluate_rubric", RubricEvaluationRequest, _call("evaluate_rubric")),
    Operation("measure_output", "GET", "/projects/{project_id}/episodes/{episode_id}/outputs/{output_id}/metrics", "Measure a hash-verified output's container, sampled luma and flicker, saturation, edge energy, active image area, scene changes, and audio loudness (LUFS), range and true peak, or image luma metrics. Send samples (1–60) for video; the output receipt must exist. Returns the metrics. For rubric review, use rubric_sample, then contact_sheet or inspect_output, evaluate_rubric and record_review.", False, "service.perception.measure_output", OutputMetricsQuery, _call("measure_output")),
    Operation("measure_asset", "GET", "/projects/{project_id}/assets/{asset_id}/metrics", "Measure loudness (LUFS), loudness range, true peak and silence intervals for a registered local audio Asset after verifying its checksum. The Asset must be an audio or voice type with a supported local file. Returns container and audio metrics; use them with rubric_sample, contact_sheet or inspect_output, evaluate_rubric and record_review when reviewing a cut.", False, "service.perception.measure_asset", None, _call("measure_asset")),
    Operation("review_audio", "POST", "/projects/{project_id}/audio-reviews", "After measure_asset or measure_output for the numbers, submit a required intent brief for advisory Qwen audio or joint audio/video review. The request is validated and then queued behind GPU work under the production lease; it takes minutes (about 2 minutes for 8 seconds, about 5 minutes for 35 seconds). Wait for the job, then call get_audio_review and form your own opinion with record_review. The result is unverified model output and never an approval.", True, "service.audio_review", AudioReviewRequest, _call("review_audio")),
    Operation("get_audio_review", "GET", "/projects/{project_id}/audio-reviews/{audio_review_id}", "After measure_asset or measure_output for numbers, submit review_audio with an intent brief and wait for its GPU queued job (about 2 minutes for 8 seconds or 5 minutes for 35 seconds). Read this bounded report, check its unverified responses against the measurements and your own listening, then record your own record_review opinion. It never approves a target.", False, "service.audio_review", None, _call("get_audio_review")),
    Operation("list_audio_reviews", "GET", "/projects/{project_id}/audio-reviews", "After measure_asset or measure_output for numbers, submit review_audio with an intent brief and wait for its job, which queues behind GPU work and takes minutes (about 2 minutes for 8 seconds or 5 minutes for 35 seconds). List reports newest first, optionally filter by target_kind=output or asset and target_id (target_id requires target_kind), then use get_audio_review to check unverified responses against the measurements and your own listening before recording your own record_review opinion. It never approves a target.", False, "service.audio_review", AudioReviewListQuery, _call("list_audio_reviews")),
    Operation("export", "POST", "/projects/{project_id}/export", "Export an approved episode cut and its portable project source package: delivery.mp4 plus a project snapshot under exports/{export_id}. payload {episode_id, cut_output_id, expected_version}: cut_output_id is a cut in the Episode's outputs and expected_version is the Episode's mutation token. The selected cut must match the current Timeline, the Episode must carry its exact cut approval, and the receipt must bind the SHA-256 of its Shot-input sidecar. Export refuses a cut that predates output binding, even if the Episode has an older approval; reassemble it with assemble_cut and approve the new cut.", True, "adapters.export.package", ProjectExportRequest, _call("export")),
)

#: Operations that submit work to the JobQueue and answer 202 with a job record rather
#: than performing the work inline (CONTRACT.md Amendment 5). Declared once, because this
#: set was previously spelled out at three separate call sites: adding `render_master` to
#: the submission gate but not to the two status sites produced a route that queued the
#: job correctly and then reported 200, and only a conformance test caught it.
ASYNC_ADAPTER_OPERATIONS = frozenset({
    "build_scene",
    "render_preview",
    "render_master",
    "generate_media",
    "degrade_media",
    "assemble_cut",
    "generate_h3_candidate",
    "generate_piper_speech",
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
